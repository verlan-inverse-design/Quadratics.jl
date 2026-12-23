# The linear algebra pipelines: one interface, four implementations
# (developer notes §8). The types are in src/types.jl.
#
#   FaerBackend    CPU arrays of Float32, Float64, ComplexF32 or ComplexF64:
#                  faer, called from Rust (rust/, wrapped in faer.jl); the
#                  default where its library is built.
#   LapackBackend  the same arrays through Julia's LinearAlgebra, BLAS and
#                  LAPACK (lapack.jl): the parallel route, chosen with
#                  `setCPUBackend!`, and the default where faer's library
#                  is not built (an install without Rust).
#   DeviceBackend  GPU arrays: the vendor libraries through `mul!`, with small
#                  factorizations copied to the host (device.jl).
#   JuliaBackend   everything else, in particular the high-precision tiers
#                  Double64 (double-double) and BigFloat: plain Julia loops,
#                  written independently of faer and of LinearAlgebra's
#                  factorizations, so that they are a reference (julia.jl).
#
# Structure comes first: the quadratic type keeps diagonal and factored parts
# apart, so the dense work handed to these routines is r × n or r × r.
# Elementwise work (diagonal scalings, weighted sums) stays as broadcasts.

# The backend for CPU arrays of machine floats, chosen when the module loads
# (`__init__`, `_cpuBackendFromEnvironment`).
const _cpuBackend = Ref{Union{FaerBackend, LapackBackend}}(FaerBackend())

# -----------------------------------------------------------------------------
# Choosing the backend
# -----------------------------------------------------------------------------

"""
    setCPUBackend!(backend)

Select the backend for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64, [`FaerBackend`](@ref) or [`LapackBackend`](@ref), and return the
previous one. It is a process-wide setting, read by every call: set it once,
before computing, not per task. When the package loads, the environment
variable `QUADRATICS_CPU_BACKEND` (`faer` or `lapack`) sets it; unset, it is
faer where faer's library is built and LAPACK where it is not (an install
without Rust). [`cpuBackend`](@ref) returns the current one. Selecting faer
without its library is allowed: its routines then throw, saying so.
"""
function setCPUBackend!(backend::Union{FaerBackend, LapackBackend}
                        )::Union{FaerBackend, LapackBackend}
    previous = _cpuBackend[]
    _cpuBackend[] = backend
    return previous
end

"""
    cpuBackend()

The backend for CPU arrays of machine floats: `FaerBackend()` or
`LapackBackend()`, as chosen when the package loaded (faer where its library
is built, unless `QUADRATICS_CPU_BACKEND` says otherwise) or set since by
[`setCPUBackend!`](@ref).
"""
cpuBackend()::Union{FaerBackend, LapackBackend} = _cpuBackend[]

"""
    linearAlgebraBackend(arrays...)

The backend for an operation on `arrays`: [`DeviceBackend`](@ref) if any is a
GPU array; the selected CPU backend ([`cpuBackend`](@ref)) if all are strided
CPU arrays (or adjoints and transposes of them) of one of the element types
Float32, Float64, ComplexF32 and ComplexF64; [`JuliaBackend`](@ref)
otherwise.
"""
function linearAlgebraBackend(arrays...)::LinearAlgebraBackend
    storages = map(_storage, arrays)
    any(a -> a isa AnyGPUArray, storages) && return DeviceBackend()
    T = eltype(first(storages))
    if T <: _FaerTypes && all(a -> a isa StridedArray && eltype(a) === T,
                             storages)
        return _cpuBackend[]
    end
    return JuliaBackend()
end

# -----------------------------------------------------------------------------
# Products
# -----------------------------------------------------------------------------

"""
    multiply!(C, A, B, α = true, β = false)
    multiply!(backend, C, A, B, α, β)

`C = α·A·B + β·C` for vectors and matrices, where `A` and `B` may be adjoints
or transposes (`U'`, `transpose(U)`) and `α`, `β` are real. As with `mul!`,
`β = 0` overwrites `C` without reading it.
"""
multiply!(C::AbstractVecOrMat, A::AbstractVecOrMat, B::AbstractVecOrMat,
          α::Real = true, β::Real = false)::AbstractVecOrMat =
    multiply!(linearAlgebraBackend(C, A, B), C, A, B, α, β)

"""
    multiply(A, B)
    multiply(backend, A, B)

The product `A·B` in a new array on the device of `B`; see
[`multiply!`](@ref).
"""
multiply(A::AbstractVecOrMat, B::AbstractVecOrMat)::AbstractVecOrMat =
    multiply(linearAlgebraBackend(A, B), A, B)

function multiply(backend::LinearAlgebraBackend, A::AbstractVecOrMat,
                  B::AbstractVecOrMat)::AbstractVecOrMat
    T = promote_type(eltype(A), eltype(B))
    C = B isa AbstractVector ? similar(_storage(B), T, size(A, 1)) :
                               similar(_storage(B), T, size(A, 1), size(B, 2))
    return multiply!(backend, C, A, B, true, false)
end

"""
    innerProduct(a, b)
    innerProduct(backend, a, b)

`aᴴb`, or `Σᵢⱼ conj(aᵢⱼ) bᵢⱼ` for matrices of the same size.
"""
innerProduct(a::AbstractArray, b::AbstractArray)::Number =
    innerProduct(linearAlgebraBackend(a, b), a, b)

# -----------------------------------------------------------------------------
# Solvers and eigendecompositions
# -----------------------------------------------------------------------------

"""
    solveLU(A, B)
    solveLU(backend, A, B)
    solveLU(F, B)

`A⁻¹B` for a square `A`, by LU factorization with partial pivoting, in a new
array; with a factorization `F` kept by [`factorLU`](@ref), without factoring
again. Throws `SingularException` on an exactly zero pivot, whatever `B` (an
empty one too), or a solution that is not finite; it estimates no condition
number, so a matrix singular only to working precision gives a large,
inaccurate solution. With `F`, the entries of `B` must convert to the
factorization's element type without loss, and a `B` on a device is solved
on the host.
"""
solveLU(A::AbstractMatrix, B::AbstractVecOrMat)::AbstractVecOrMat =
    solveLU(linearAlgebraBackend(A, B), A, B)

# faer and LAPACK alike: the shared checks, then a factorization and its
# substitutions, so that both report a zero pivot as the reference does.
function solveLU(backend::Union{FaerBackend, LapackBackend}, A::AbstractMatrix,
                 B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    isempty(A) && return _solutionLike(A, B)
    return solveLU(factorLU(backend, A), B)
end

function solveLU(F::LUFactorization{T},
                 B::AbstractVecOrMat)::AbstractVecOrMat where {T}
    _checkRightHandSide(F.factors, B)
    promote_type(T, eltype(B)) === T || throw(ArgumentError(
        "a right-hand side of element type $(eltype(B)) does not convert " *
        "to the factorization's, $T; factor the matrix in the wider type"))
    linearAlgebraBackend(B) isa DeviceBackend &&
        return _onDeviceOf(B, solveLU(F, Array(B)))
    F.info == 0 || throw(SingularException(F.info))
    # Each backend's substitutions overwrite a host array of F's element
    # type with the solution.
    return _substitute!(F.backend, F, _solutionLike(F.factors, B))
end

"""
    factorLU(A)
    factorLU(backend, A)

The LU factorization with partial pivoting of a square `A`, kept for the
solves of several right-hand sides: an [`LUFactorization`](@ref) `F`, with
which `solveLU(F, B)` is `solveLU(A, B)` bit for bit for a `B` of `A`'s
element type. `A` is not modified, and a matrix on a device is factored on
the host. A singular `A` does not throw here: the solves do.
"""
factorLU(A::AbstractMatrix)::LUFactorization =
    factorLU(linearAlgebraBackend(A), A)

"""
    choleskySolve(A, B)
    choleskySolve(backend, A, B)

`A⁻¹B` for a Hermitian positive definite `A`, by Cholesky factorization, in a
new array. Only the lower triangle of `A` is read. Throws `PosDefException`
when `A` is not numerically positive definite.
"""
choleskySolve(A::AbstractMatrix, B::AbstractVecOrMat)::AbstractVecOrMat =
    choleskySolve(linearAlgebraBackend(A, B), A, B)

"""
    isPositiveDefinite(A)
    isPositiveDefinite(backend, A)

Whether the Cholesky factorization of the Hermitian matrix `A` (lower triangle
read) succeeds: the numerical test for the interior of the PSD cone.
"""
isPositiveDefinite(A::AbstractMatrix)::Bool =
    isPositiveDefinite(linearAlgebraBackend(A), A)

function isPositiveDefinite(backend::LinearAlgebraBackend,
                            A::AbstractMatrix)::Bool
    n = _checkSquare(A)
    rhs = similar(_storage(A), eltype(A), n)
    fill!(rhs, 0)
    try
        choleskySolve(backend, A, rhs)
        return true
    catch err
        err isa PosDefException || rethrow()
        return false
    end
end

"""
    hermitianEigen(A)
    hermitianEigen(backend, A)

The eigendecomposition of the Hermitian matrix `A` (lower triangle read):
`(values, vectors)`, the real eigenvalues in nondecreasing order and the
orthonormal eigenvectors as the columns of `vectors`, so `values[1]` and
`vectors[:, 1]` are the minimum eigenpair.
"""
hermitianEigen(A::AbstractMatrix)::Tuple{AbstractVector, AbstractMatrix} =
    hermitianEigen(linearAlgebraBackend(A), A)

"""
    hermitianEigenvalues(A)
    hermitianEigenvalues(backend, A)

The eigenvalues of the Hermitian matrix `A` (lower triangle read), real and
in nondecreasing order, without the eigenvectors that
[`hermitianEigen`](@ref) forms, for a quantity that needs only them (‖U‖₂²
from a Gram matrix). In the Julia pipeline they are `hermitianEigen`'s bit
for bit; faer and LAPACK take routines of their own, which agree with it to
rounding.
"""
hermitianEigenvalues(A::AbstractMatrix)::AbstractVector =
    hermitianEigenvalues(linearAlgebraBackend(A), A)

"""
    hermitianInertia(A)
    hermitianInertia(backend, A)

The inertia `(i₊, i₋, i₀)` of the Hermitian matrix `A` (lower triangle read):
the numbers of its positive, negative and zero eigenvalues, from a
factorization PAPᵀ = LBLᴴ with symmetric pivoting (B block diagonal with
1 × 1 and 2 × 2 blocks; Bunch–Kaufman's partial pivoting in LAPACK and the
reference, faer's `PartialDiag`, which also searches the rest of the
diagonal) by Sylvester's law of inertia: each 1 × 1 block counts by its
sign and each 2 × 2 block by the signs of its two eigenvalues. About a ninth
of the work of [`hermitianEigen`](@ref), and as reliable: both are backward
stable, so the inertia is exact for a matrix within a small multiple of
ε‖A‖ of `A`.
"""
hermitianInertia(A::AbstractMatrix)::NTuple{3, Int} =
    hermitianInertia(linearAlgebraBackend(A), A)

# _factorLBLt(A), _factorLBLt(backend, A): the factorization PAPᵀ = LBLᴴ of
# the Hermitian matrix A (lower triangle read) whose inertia
# `hermitianInertia` counts, by the same steps, with its factors
# (`_LBLtFactors`) for the certificate of that inertia
# (`_inertiaCertificate`; developer notes §6, "Certified counts"). A is not
# modified, and a matrix on a device is factored on the host.
_factorLBLt(A::AbstractMatrix)::_LBLtFactors =
    _factorLBLt(linearAlgebraBackend(A), A)

# =============================================================================
# Helpers
# =============================================================================

# The CPU backend when the module loads (`__init__`, at every load and never
# at precompilation, since faer's library may be built after it).
_cpuBackendFromEnvironment()::Union{FaerBackend, LapackBackend} =
    _cpuBackendFor(get(ENV, "QUADRATICS_CPU_BACKEND", ""), _faerLibraryBuilt())

# The choice from the value of QUADRATICS_CPU_BACKEND ("" when it is not set)
# and whether faer's library is built: the backend the variable names, and
# without it faer where the library is built and LAPACK where it is not
# (developer notes §8). A choice of faer stands without the library, so that
# its routines say why they cannot run rather than LAPACK running unasked.
function _cpuBackendFor(choice::AbstractString,
                        faerBuilt::Bool)::Union{FaerBackend, LapackBackend}
    choice = lowercase(choice)
    isempty(choice) && return faerBuilt ? FaerBackend() : LapackBackend()
    choice == "faer" && return FaerBackend()
    choice == "lapack" && return LapackBackend()
    error("QUADRATICS_CPU_BACKEND must be \"faer\" or \"lapack\"; got " *
          "\"$choice\"")
end

# The array that holds the data of a (possibly transposed) operand.
_storage(A::Union{Adjoint, Transpose})::AbstractArray = parent(A)
_storage(A)::AbstractArray = A

# The operands of a product into C, copied where they share memory with C:
# no backend writes into an operand it is reading. Every multiply! takes them
# first, before C is touched.
function _unaliased(C::AbstractVecOrMat, A::AbstractVecOrMat,
                    B::AbstractVecOrMat)::Tuple
    Base.mightalias(C, _storage(A)) && (A = copy(A))
    Base.mightalias(C, _storage(B)) && (B = copy(B))
    return A, B
end

# A strided vector with the entries of a vector or matrix, in column order.
_asColumn(v::StridedVector)::AbstractVector = v
_asColumn(A::AbstractArray)::AbstractVector =
    A isa DenseArray ? vec(A) : vec(collect(A))

# The fill-reducing ordering of the sparse factorization, by the selected CPU
# backend (the two agree; see `_amdOrder` in faer.jl and lapack.jl).
_amdOrder(n::Integer, colPtr::AbstractVector{<:Integer},
          rowIdx::AbstractVector{<:Integer})::Vector{Int} =
    _amdOrder(cpuBackend(), n, colPtr, rowIdx)

function _checkProduct(C, A, B)::Nothing
    (size(A, 1) == size(C, 1) && size(A, 2) == size(B, 1) &&
     size(B, 2) == size(C, 2)) || throw(DimensionMismatch(
        "cannot store the product of a $(size(A, 1))×$(size(A, 2)) and a " *
        "$(size(B, 1))×$(size(B, 2)) array in a $(size(C, 1))×$(size(C, 2)) " *
        "array"))
    return nothing
end

_checkSameSize(a, b)::Bool = size(a) == size(b) || throw(DimensionMismatch(
    "the arrays have sizes $(size(a)) and $(size(b))"))

function _checkSquare(A)::Int
    size(A, 1) == size(A, 2) || throw(DimensionMismatch(
        "the matrix is $(size(A, 1))×$(size(A, 2)), not square"))
    return size(A, 1)
end

function _checkRightHandSide(A, B)::Nothing
    size(B, 1) == size(A, 1) || throw(DimensionMismatch(
        "the right-hand side has $(size(B, 1)) rows; the matrix is " *
        "$(size(A, 1))×$(size(A, 2))"))
    return nothing
end

# The right-hand side, copied into an array of A's element type: what a
# solve overwrites with the solution and returns.
_solutionLike(A, B)::AbstractVecOrMat =
    copyto!(similar(B, eltype(A), size(B)), B)

# The inertia of a block diagonal Hermitian B with real diagonal `d` and
# subdiagonal `s`, a nonzero s[i] marking the 2 × 2 block at (i, i + 1).
# The signs are added one by one rather than counted over a tuple of the
# block's values: `count` on a tuple goes through Base's `mapfoldl`, which
# the compiler took for a recursion of a caller's own `foldl` over a value
# it did not know (developer notes §9, "The script that did not finish
# compiling").
function _blockInertia(d::AbstractVector{<:Real},
                       s::AbstractVector)::NTuple{3, Int}
    positive = negative = 0
    i = 1
    while i <= length(d)
        if i < length(d) && !iszero(s[i])
            μ₁, μ₂ = _eigen2(d[i], d[i+1], conj(s[i]))
            positive += (μ₁ > 0) + (μ₂ > 0)
            negative += (μ₁ < 0) + (μ₂ < 0)
            i += 2
        else
            positive += d[i] > 0
            negative += d[i] < 0
            i += 1
        end
    end
    return positive, negative, length(d) - positive - negative
end

# The certificate of an LBLᴴ factorization's inertia (developer notes §6,
# "Certified counts"). The computed factors are those of PAPᵀ + ΔA, with
# |ΔA| ≤ Γ = γ(|PAPᵀ| + |L||B||Lᴴ|) (Higham, Accuracy and Stability of
# Numerical Algorithms, Theorem 11.3, whose constant is a linear polynomial
# in the order N; `_eliminationConstant`), so B has A's inertia when no
# eigenvalue of LBLᴴ − tΔA = L(B − tL⁻¹ΔAL⁻ᴴ)Lᴴ crosses zero for t in
# [0, 1], which holds when the spectral radius of B⁻¹L⁻¹ΔAL⁻ᴴ is below one.
# With `formation`, a bound E on A's distance to the matrix A* it was formed
# to be (z ↦ Ez, z ≥ 0; developer notes §6, "The bordered matrix's
# formation"), Γ + PEPᵀ takes Γ's place, and the inertia certified is A*'s.
# With |L⁻¹| ≤ M(L)⁻¹ for L's comparison matrix M(L) (unit diagonal, −|lᵢⱼ|
# below it) and the similarity by S, block by block the square root of the
# block's smallest eigenvalue in magnitude (so that a small pivot is weighed
# against what it was formed from, and a large one against its own size),
# that radius is at most
#
#     κ = ‖ |B⁻¹| S M(L)⁻¹ Γ M(L)⁻ᴴ S⁻¹ ‖_∞,
#
# formed from right to left on the ones vector by two triangular
# substitutions and the products with |A|, |L| and |B|, every term
# nonnegative, in O(N²) beside the factorization's N³/3. M(L)⁻¹ can exceed
# |L⁻¹| by orders where L is dense (its products compound along every path
# of the elimination: 10²⁰ at N = 100 for a random Hermitian matrix), so
# with `inverse` the bound takes |L⁻¹| itself, L⁻¹ formed (N³/3 more), its
# rounding of order Nε|L⁻¹||L||L⁻¹| relative, which the half covers too.
# Returns κ (Inf where B has a zero eigenvalue or κ is not finite): κ ≤ 1/2
# certifies the inertia, the half covering the rounding of κ itself.
function _inertiaCertificate(A::AbstractMatrix, F::_LBLtFactors;
                             inverse::Bool = false, formation = nothing)::Real
    (; L, d, s, p) = F
    N = length(d)
    RealT = eltype(d)
    N == 0 && return zero(RealT)
    blocks = _lbltBlocks(F)
    scale = zeros(RealT, N)
    for (k, order) in blocks
        if order == 1
            scale[k] = sqrt(abs(d[k]))
        else
            μ₁, μ₂ = _eigen2(d[k], d[k+1], conj(s[k]))
            scale[k] = scale[k+1] = sqrt(min(abs(μ₁), abs(μ₂)))
        end
    end
    all(>(0), scale) || return RealT(Inf)
    # |L⁻¹| or M(L)⁻¹, and its adjoint, on a nonnegative vector.
    X = inverse ? abs.(_unitLowerInverse(L)) : nothing
    inverseTimes(x)::Vector =
        X === nothing ? _comparisonSolve!(x, L) : X * x
    inverseAdjointTimes(x)::Vector =
        X === nothing ? _comparisonAdjointSolve!(x, L) : transpose(X) * x
    z = inverseAdjointTimes(inv.(scale))                   # |L⁻ᴴ|S⁻¹1
    LBLz = _absLowerTimes(L, _absBlockTimes(F, blocks,
                                            _absLowerAdjointTimes(L, z),
                                            false))
    x = _eliminationConstant(RealT, N) .*
        (_absPermutedTimes(A, p, z) .+ LBLz)
    formation === nothing || (x .+= _permutedBound(formation, p, z))
    y = _absBlockTimes(F, blocks, scale .* inverseTimes(x), true)
    κ = maximum(y)
    return isfinite(κ) ? κ : RealT(Inf)
end

# Bounds on i₋(A) from an LBLᴴ factorization whose inertia is not certified
# (`_inertiaCertificate`): by Weyl's inequality each eigenvalue of A lies
# within ‖ΔA‖₂ ≤ η = ‖Γ‖_∞ of LBLᴴ's, and by Ostrowski's theorem the j-th
# eigenvalue of LBLᴴ is the j-th of B times a factor between σ_min(L)² and
# σ_max(L)², σ_min(L)⁻² = ‖L⁻¹‖₂² ≤ ‖M(L)⁻¹‖₁‖M(L)⁻¹‖_∞. So with
# t = η‖M(L)⁻¹‖₁‖M(L)⁻¹‖_∞, the eigenvalues of B below −t are A's negative
# ones and those above t positive: (#{μ < −t}, #{μ ≤ t}) over B's
# eigenvalues μ. With `formation` (as for `_inertiaCertificate`),
# η = ‖Γ + E‖_∞ and the bounds are those of A*.
function _inertiaBounds(A::AbstractMatrix, F::_LBLtFactors;
                        formation = nothing)::Tuple{Int, Int}
    (; L, d, s, p) = F
    N = length(d)
    RealT = eltype(d)
    N == 0 && return 0, 0
    blocks = _lbltBlocks(F)
    ones₁ = ones(RealT, N)
    LBL1 = _absLowerTimes(L, _absBlockTimes(F, blocks,
                                            _absLowerAdjointTimes(L, ones₁),
                                            false))
    x = _eliminationConstant(RealT, N) .*
        (_absPermutedTimes(A, p, ones₁) .+ LBL1)
    formation === nothing || (x .+= _permutedBound(formation, p, ones₁))
    η = maximum(x)
    t = η * maximum(_comparisonSolve!(ones(RealT, N), L)) *
        maximum(_comparisonAdjointSolve!(ones(RealT, N), L))
    isfinite(t) || return 0, N
    low = high = 0
    for (k, order) in blocks
        μ₁, μ₂ = order == 1 ? (d[k], zero(RealT)) :
                              _eigen2(d[k], d[k+1], conj(s[k]))
        low += (μ₁ < -t) + (order == 2 && μ₂ < -t)
        high += (μ₁ <= t) + (order == 2 && μ₂ <= t)
    end
    return low, high
end

# The constant γ of an LBLᴴ factorization's componentwise backward error,
# |PAPᵀ − LBLᴴ| ≤ γ(|PAPᵀ| + |L||B||Lᴴ|), at order N in the arithmetic of
# RealT: (2N + 40)ε, which covers the three factorizations as they run,
# faer's, LAPACK's sytrf/hetrf (blocked beyond order 64) and the Julia
# reference, in Double64 too (developer notes §6, "The elimination's
# constant"). To first order an entry's sums round it once per pivot in
# real arithmetic and twice per part in complex (a complex product's fused
# multiply–adds), ≈ 1.41Nε, and a 2 × 2 pivot's multipliers, which
# Higham's analysis asks to be solved backward stably componentwise, add up
# to 25ε (faer's complex) given the pivots' |ac| < α²|b|²; in Double64,
# whose sums round by 3u² and ε = 4u², 0.75Nε and 33ε.
_eliminationConstant(::Type{RealT}, N::Integer) where {RealT} =
    ((2N + 40) * eps(RealT))::RealT

# (PEPᵀ)z for a bound E on A's entries (z ↦ Ez) and an LBLᴴ factorization's
# permutation p, (PAPᵀ)ᵢⱼ = A[p[i], p[j]].
function _permutedBound(formation, p::Vector{Int},
                        z::AbstractVector)::Vector
    y = similar(z)
    y[p] .= z
    return formation(y)[p]
end

# The blocks of an LBLᴴ factorization's B, (first row, order).
function _lbltBlocks(F::_LBLtFactors)::Vector{Tuple{Int, Int}}
    N = length(F.d)
    blocks = Tuple{Int, Int}[]
    k = 1
    while k <= N
        order = k < N && !iszero(F.s[k]) ? 2 : 1
        push!(blocks, (k, order))
        k += order
    end
    return blocks
end

# |B|x, or |B⁻¹|x where `inverse`, block by block, for the blocks of an
# LBLᴴ factorization's B (a 2 × 2 block [a conj(b); b c] has
# |B⁻¹| = [|c| |b|; |b| |a|]/|ac − |b|²|, the determinant as the product of
# its eigenvalues).
function _absBlockTimes(F::_LBLtFactors, blocks::Vector{Tuple{Int, Int}},
                        x::AbstractVector, inverse::Bool)::Vector
    (; d, s) = F
    y = similar(x)
    for (k, order) in blocks
        if order == 1
            y[k] = (inverse ? inv(abs(d[k])) : abs(d[k])) * x[k]
            continue
        end
        a, c, b = abs(d[k]), abs(d[k+1]), abs(s[k])
        if inverse
            μ₁, μ₂ = _eigen2(d[k], d[k+1], conj(s[k]))
            δ = abs(μ₁) * abs(μ₂)
            y[k], y[k+1] = (c * x[k] + b * x[k+1]) / δ,
                           (b * x[k] + a * x[k+1]) / δ
        else
            y[k], y[k+1] = a * x[k] + b * x[k+1], b * x[k] + c * x[k+1]
        end
    end
    return y
end

# |L|x and |Lᴴ|x for a unit lower triangular L, into new vectors.
function _absLowerTimes(L::AbstractMatrix, x::AbstractVector)::Vector
    y = copy(x)
    for j in axes(L, 2), i in j+1:size(L, 1)
        y[i] += abs(L[i, j]) * x[j]
    end
    return y
end
function _absLowerAdjointTimes(L::AbstractMatrix, x::AbstractVector)::Vector
    y = copy(x)
    for j in axes(L, 2), i in j+1:size(L, 1)
        y[j] += abs(L[i, j]) * x[i]
    end
    return y
end

# M(L)⁻¹x and M(L)⁻ᴴx in place, for L's comparison matrix M(L) (unit
# diagonal, −|lᵢⱼ| below it): substitutions whose terms are all nonnegative
# for a nonnegative x.
function _comparisonSolve!(x::AbstractVector, L::AbstractMatrix)::Vector
    for j in axes(L, 2), i in j+1:size(L, 1)
        x[i] += abs(L[i, j]) * x[j]
    end
    return x
end
function _comparisonAdjointSolve!(x::AbstractVector,
                                  L::AbstractMatrix)::Vector
    for j in size(L, 2)-1:-1:1, i in j+1:size(L, 1)
        x[j] += abs(L[i, j]) * x[i]
    end
    return x
end

# L⁻¹ for a unit lower triangular L (zero above the diagonal, as
# `_LBLtFactors` holds it): LAPACK's trtri for its types, blocked, and
# otherwise forward substitution column by column.
_unitLowerInverse(L::Matrix{<:LinearAlgebra.BlasFloat})::Matrix =
    LinearAlgebra.LAPACK.trtri!('L', 'U', copy(L))
function _unitLowerInverse(L::AbstractMatrix)::Matrix
    N = size(L, 1)
    X = zeros(eltype(L), N, N)
    @inbounds for j in 1:N
        X[j, j] = 1
        for k in j:N-1
            xk = X[k, j]
            iszero(xk) && continue
            for i in k+1:N
                X[i, j] -= L[i, k] * xk
            end
        end
    end
    return X
end

# |PAPᵀ|z for the Hermitian A that its lower triangle describes, with
# (PAPᵀ)ᵢⱼ = A[p[i], p[j]].
function _absPermutedTimes(A::AbstractMatrix, p::AbstractVector{Int},
                           z::AbstractVector)::Vector
    N = length(z)
    zA = similar(z)
    zA[p] .= z
    t = zeros(eltype(z), N)
    for j in 1:N
        t[j] += abs(A[j, j]) * zA[j]
        for i in j+1:N
            a = abs(A[i, j])
            t[i] += a * zA[j]
            t[j] += a * zA[i]
        end
    end
    return t[p]
end

# x/|x|, a complex phase loses orthogonality there (developer notes §8).
_unitPhase(x::Real)::Real = sign(x)
_unitPhase(z::Complex)::Complex = cis(angle(z))

# Bunch and Kaufman's pivoting constant, (1 + √17)/8: it minimizes the bound
# on element growth per step.
(_bunchKaufmanα(::Type{RealT})::RealT) where {RealT} = (1 + sqrt(RealT(17))) / 8

# The eigendecomposition of the Hermitian [a ξ; conj(ξ) c] (a, c real), as a
# 2 × 2 Jacobi rotation: with ξ = |ξ|φ (|φ| = 1) and τ = (c − a)/(2|ξ|), t the
# smaller root of t² + 2τt − 1 = 0 gives the eigenvalues a − t|ξ| and c + t|ξ|
# (Rutishauser's formulas), and the eigenvectors
# Q = [cs sn; −conj(φ)sn conj(φ)cs], cs = 1/√(1 + t²), sn = t·cs.
# Returns (μ₁, μ₂, cs, sn, φ).
function _eigen2(a::RealT, c::RealT,
                 ξ::T)::Tuple{RealT, RealT, RealT, RealT, T} where {RealT<:Real,
                                                                   T<:Number}
    h = abs(ξ)
    iszero(h) && return (a, c, one(RealT), zero(RealT), one(T))
    # ξ/h is a unit phase to rounding unless ξ is subnormal, where its few
    # significant bits would leave |φ| ≠ 1 and Q not unitary.
    φ = h >= floatmin(RealT) ? ξ / h : _unitPhase(ξ)
    τ = (c - a) / (2h)
    t = (τ >= 0 ? one(RealT) : -one(RealT)) / (abs(τ) + sqrt(1 + τ^2))
    cs = 1 / sqrt(1 + t^2)
    return (a - t * h, c + t * h, cs, t * cs, φ)
end

# A factorization H = QΛQᴴ of a small Hermitian matrix on the host, accurate
# to the sizes of its entries rather than to ε‖H‖, with only the values it
# resolves: Bunch and Parlett's symmetric elimination with complete pivoting,
# H = Σₛ ℓₛδₛℓₛᴴ + S. Each step takes a 1 × 1 pivot, the largest diagonal
# entry of the Schur complement S, when it is at least α times S's largest
# off-diagonal entry, and otherwise the 2 × 2 pivot at that entry,
# diagonalized (`_accurateEigen2`); the last two rows are diagonalized as one
# 2 × 2 block. Every entry of S carries the magnitude of the terms it was
# formed from (the entries of H their own), and an entry at or below
# `tolerance` times its magnitude is zero to its rounding and set to zero:
# the elimination stops where S is zero, and the last block's smaller value
# is kept only when its determinant, formed to relative accuracy
# (`_determinant2`), is resolved the same way. Returns (Λ, Q), the values in
# nondecreasing order and Q m × p (developer notes §6).
function _pivotedFactor(H::AbstractMatrix{T},
                        tolerance::Real)::Tuple{Vector, Matrix{T}} where {T}
    RealT = real(T)
    m = size(H, 1)
    S = Matrix{T}(H)
    M = Matrix{RealT}(abs.(S))           # the magnitudes of S's terms
    α = _bunchKaufmanα(RealT)
    active = collect(1:m)
    values, columns = RealT[], Vector{T}[]
    while length(active) > 2
        _zeroUnresolved!(S, M, active, tolerance)
        k = active[argmax([abs(S[i, i]) for i in active])]
        γ, i, j = zero(RealT), 0, 0           # S's largest off-diagonal entry
        for (position, b) in enumerate(active), a in active[position+1:end]
            abs(S[a, b]) > γ && ((γ, i, j) = (abs(S[a, b]), a, b))
        end
        abs(S[k, k]) == 0 && γ == 0 && break  # S is zero
        if abs(S[k, k]) >= α * γ
            pivots, W, μ = [k], ones(T, 1, 1), [real(S[k, k])]
        else
            μ₁, μ₂, cs, sn, φ = _accurateEigen2(real(S[i, i]), real(S[j, j]),
                                                S[i, j])
            pivots, W, μ = [i, j], [cs sn; -conj(φ)*sn conj(φ)*cs], [μ₁, μ₂]
        end
        rest = setdiff(active, pivots)
        # S = [W; G μ⁻¹] μ [W; G μ⁻¹]ᴴ + S′ on the pivots and the rest, with
        # G = S_rest,pivots W and S′ = S_rest,rest − G μ⁻¹ Gᴴ, whose entries
        # add the magnitudes |G_at||G_bt|/|μ_t| of their terms to M.
        G = multiply(S[rest, pivots], W)
        for t in eachindex(μ)
            ℓ = zeros(T, m)
            ℓ[pivots] .= W[:, t]
            ℓ[rest] .= G[:, t] ./ μ[t]
            push!(values, μ[t])
            push!(columns, ℓ)
        end
        for (y, b) in enumerate(rest), x in y:length(rest)
            a = rest[x]
            S[a, b] -= sum(G[x, t] * conj(G[y, t]) / μ[t] for t in eachindex(μ))
            M[a, b] += sum(abs(G[x, t]) * abs(G[y, t]) / abs(μ[t])
                           for t in eachindex(μ))
            a == b && (S[a, a] = real(S[a, a]))
            S[b, a], M[b, a] = conj(S[a, b]), M[a, b]
        end
        active = rest
    end
    _zeroUnresolved!(S, M, active, tolerance)
    if length(active) == 2
        i, j = active
        a, c, ξ = real(S[i, i]), real(S[j, j]), S[i, j]
        μ₁, μ₂, cs, sn, φ = _accurateEigen2(a, c, ξ)
        # The determinant against its error to first order in the entries'
        # errors, at the scale `_accurateEigen2` forms it at.
        e = iszero(ξ) ? 0 : _scaleExponent(a, c, ξ)
        a′, c′, ξ′ = _atScale(a, e), _atScale(c, e), _atScale(ξ, e)
        if !iszero(ξ) && abs(_determinant2(a′, c′, ξ′)) <=
           tolerance * (abs(c′) * _atScale(M[i, i], e) +
                        abs(a′) * _atScale(M[j, j], e) +
                        2 * abs(ξ′) * _atScale(M[i, j], e))
            abs(μ₁) < abs(μ₂) ? (μ₁ = zero(RealT)) : (μ₂ = zero(RealT))
        end
        for (μ, w) in ((μ₁, (cs, -conj(φ) * sn)), (μ₂, (sn, conj(φ) * cs)))
            ℓ = zeros(T, m)
            ℓ[i], ℓ[j] = w
            push!(values, μ)
            push!(columns, ℓ)
        end
    elseif length(active) == 1
        ℓ = zeros(T, m)
        ℓ[only(active)] = one(T)
        push!(values, real(S[only(active), only(active)]))
        push!(columns, ℓ)
    end
    kept = filter(s -> _invertible(values[s]), eachindex(values))
    kept = kept[sortperm(values[kept])]
    Q = zeros(T, m, length(kept))
    for (column, s) in enumerate(kept)
        Q[:, column] .= columns[s]
    end
    return values[kept], Q
end

# The eigendecomposition of the Hermitian [a ξ; conj(ξ) c] as `_eigen2`'s,
# with both values to relative accuracy: the larger in magnitude from the
# rotation, and the other as det/λ, the determinant ac − |ξ|² formed by
# Kahan's fused multiply–adds (`_determinant2`) at a power-of-two scale where
# it neither overflows nor underflows. The rotation's c + t|ξ| is accurate
# only to ε|c| where it cancels; det/λ, to a few ε of itself.
function _accurateEigen2(a::RealT, c::RealT,
                         ξ::T)::Tuple{RealT, RealT, RealT, RealT,
                                      T} where {RealT<:Real, T<:Number}
    μ₁, μ₂, cs, sn, φ = _eigen2(a, c, ξ)
    iszero(ξ) && return (μ₁, μ₂, cs, sn, φ)            # exact
    e = _scaleExponent(a, c, ξ)
    det = _determinant2(_atScale(a, e), _atScale(c, e), _atScale(ξ, e))
    if abs(μ₁) >= abs(μ₂)
        μ₂ = ldexp(det / _atScale(μ₁, e), e)
    else
        μ₁ = ldexp(det / _atScale(μ₂, e), e)
    end
    return μ₁, μ₂, cs, sn, φ
end

# The exponent of the largest entry of [a ξ; conj(ξ) c] (ξ ≠ 0), and x·2⁻ᵉ,
# exact unless it underflows.
_scaleExponent(a::Real, c::Real, ξ::Number)::Int =
    exponent(max(abs(a), abs(c), abs(ξ)))
_atScale(x::Real, e::Integer)::Real = ldexp(x, -e)
_atScale(z::Complex, e::Integer)::Complex =
    complex(ldexp(real(z), -e), ldexp(imag(z), -e))

# The determinant ac − |ξ|² of the Hermitian [a ξ; conj(ξ) c] by Kahan's
# fused multiply–adds: the rounding error of each square, exact by an fma, is
# added back after ac − |ξ|² is formed with one rounding, so the result is
# accurate to a few ε of itself however much ac and |ξ|² cancel.
function _determinant2(a::RealT, c::RealT, ξ::Real)::RealT where {RealT<:Real}
    w = ξ * ξ
    e = fma(-ξ, ξ, w)                                  # w − ξ², exactly
    return fma(a, c, -w) + e
end

function _determinant2(a::RealT, c::RealT,
                       ξ::Complex)::RealT where {RealT<:Real}
    x, y = real(ξ), imag(ξ)
    wx, wy = x * x, y * y
    ex, ey = fma(-x, x, wx), fma(-y, y, wy)            # wx − x², wy − y²
    large, small = max(wx, wy), min(wx, wy)
    w = large + small
    ew = small - (w - large)                           # wx + wy − w, exactly
    return fma(a, c, -w) + ((ex + ey) - ew)
end

# Set the entries of S on `active` at or below `tolerance` times their
# magnitudes M to zero (`_pivotedFactor`).
function _zeroUnresolved!(S::AbstractMatrix, M::AbstractMatrix,
                          active::AbstractVector,
                          tolerance::Real)::AbstractMatrix
    for b in active, a in active
        abs(S[a, b]) <= tolerance * M[a, b] && (S[a, b] = zero(eltype(S)))
    end
    return S
end

# Whether a core value can be kept: nonzero, with a finite reciprocal, its
# entry −1/Λᵢ in the bordered systems.
_invertible(value::Real)::Bool = !iszero(value) && isfinite(inv(value))

# The Hermitian matrix that the lower triangle of A describes (CPU, Julia).
function _hermitianFromLower(A::AbstractMatrix)::Matrix
    n = _checkSquare(A)
    H = Matrix{eltype(A)}(undef, n, n)
    for j in 1:n
        H[j, j] = real(A[j, j])
        for i in j+1:n
            H[i, j] = A[i, j]
            H[j, i] = conj(A[i, j])
        end
    end
    return H
end
