# The linear algebra pipelines: one interface, four implementations
# (developer notes §8). The types are in src/types/.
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
#   JuliaBackend   everything else, in particular the high-precision tiers,
#                  Float64's extended type (double-double) and BigFloat:
#                  plain Julia loops,
#                  written independently of faer and of LinearAlgebra's
#                  factorizations, so that they are a reference (julia.jl).
#                  It is also what the package computes with in twice the
#                  working precision (the small systems of the counts and
#                  of the solves' rounds), and what an operation on machine
#                  floats falls to where no other backend takes its arrays:
#                  those falls are counted (`_referenceFalls`).
#
# Structure comes first: the quadratic type keeps diagonal and factored parts
# apart, so the dense work handed to these routines is r × n or r × r.
# Elementwise work (diagonal scalings, weighted sums) stays as broadcasts.

# The backend for CPU arrays of machine floats, chosen when the module loads
# (`__init__`, `_cpuBackendFromEnvironment`).
const _cpuBackend = Ref{Union{FaerBackend, LapackBackend}}(FaerBackend())

# The operations on CPU arrays of machine floats that went to the reference
# backend because no other takes their arrays, counted by their cause
# (`_noteFall`), so that a test or a profile can check that a path has
# none: `mixed`, element types that differ; `unstrided`, an array that is
# not strided.
const _referenceFalls = (mixed = Threads.Atomic{Int}(0),
                         unstrided = Threads.Atomic{Int}(0))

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
otherwise. That includes machine floats whose element types differ (a real
factor of a complex product, single beside double precision) and ones that
are not strided (a view through a vector of indices): the reference's loops
take them without a word, several times slower, and
`Quadratics._referenceFalls` counts them by cause, `mixed[]` and
`unstrided[]` (developer notes §8, "The falls to the reference").
"""
function linearAlgebraBackend(arrays...)::LinearAlgebraBackend
    storages = map(_storage, arrays)
    any(a -> a isa AnyGPUArray, storages) && return DeviceBackend()
    T = eltype(first(storages))
    if T <: _FaerTypes && all(a -> a isa StridedArray && eltype(a) === T,
                             storages)
        return _cpuBackend[]
    end
    _noteFall(storages)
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
    factorCholesky(A; upper = false)
    factorCholesky(backend, A; upper)

The Cholesky factor of a Hermitian matrix `A`, of which only the lower
triangle is read: `(L, definite)` with `A = LLᴴ`, `L` lower triangular with
a positive diagonal and zeros above it; or, with `upper = true`,
`(U, definite)` with `U = Lᴴ`, so that `A = UᴴU`. `definite` says whether
the factorization went through, every pivot positive and the factor finite:
where it is false the matrix is not numerically positive definite, and the
array returned is no factor and is not to be read. Nothing is thrown for
such a matrix ([`choleskySolve`](@ref) throws): a caller that keeps the
factor, or falls back to another factorization, asks here.
"""
factorCholesky(A::AbstractMatrix; upper::Bool = false
               )::Tuple{AbstractMatrix, Bool} =
    factorCholesky(linearAlgebraBackend(A), A; upper)

"""
    columnQR(A; full = false)
    columnQR(backend, A; full)

The QR factorization `A = QR` of an m × n matrix by Householder
reflections: `(Q, R)` with `Q` of orthonormal columns, m × min(m, n), and
`R` upper trapezoidal, min(m, n) × n. With `full = true`, `Q` is the whole
unitary factor, m × m, and `R` is m × n, its rows below the n-th zero: the
columns of `Q` past the n-th are then an orthonormal basis of the
complement of `A`'s columns. The diagonal of `R` is real and not negative,
so that the factors of a matrix of full column rank are one pair, whichever
backend made them. No column is pivoted, and no rank is estimated.
"""
columnQR(A::AbstractMatrix; full::Bool = false
         )::Tuple{AbstractMatrix, AbstractMatrix} =
    columnQR(linearAlgebraBackend(A), A; full)

"""
    solveTriangular(A, B; upper = false, adjoint = false, unit = false)
    solveTriangular(backend, A, B; upper, adjoint, unit)

`T⁻¹B` in a new array, by substitution, for the triangular matrix `T` that one
triangle of the square `A` describes: its lower one, or its upper one with
`upper = true`. `adjoint = true` gives `T⁻ᴴB`, and with `unit = true` the
diagonal of `T` is taken for ones. `A`'s other triangle is not read, nor its
diagonal with `unit`, so that a factor stored beside another serves as it
is. Throws `SingularException` at the first exactly zero entry of a diagonal
that is read; it estimates no condition number, and a solution that
overflows comes back as it is.
"""
solveTriangular(A::AbstractMatrix, B::AbstractVecOrMat; upper::Bool = false,
                adjoint::Bool = false,
                unit::Bool = false)::AbstractVecOrMat =
    solveTriangular(linearAlgebraBackend(A, B), A, B; upper, adjoint, unit)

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
    singularDecomposition(A)
    singularDecomposition(backend, A)

The thin singular value decomposition of `A` (m × n): `(U, σ, V)` with
`A = U·Diagonal(σ)·V'`, where `U` (m × k) and `V` (n × k) have orthonormal
columns, k = min(m, n), and the singular values `σ` are real, nonnegative
and in nonincreasing order.
"""
singularDecomposition(A::AbstractMatrix
                      )::Tuple{AbstractMatrix, AbstractVector,
                               AbstractMatrix} =
    singularDecomposition(linearAlgebraBackend(A), A)

"""
    singularValues(A)
    singularValues(backend, A)

The singular values of `A` alone, in nonincreasing order, without the
vectors that [`singularDecomposition`](@ref) forms. In the Julia pipeline
they are its values bit for bit; faer and LAPACK take routines of their own,
which agree with it to rounding.
"""
singularValues(A::AbstractMatrix)::AbstractVector =
    singularValues(linearAlgebraBackend(A), A)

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

# Count a fall to the reference backend (`linearAlgebraBackend`) where every
# array is of a machine float: by its cause, element types that differ or
# an array that is not strided. With an array of another element type the
# reference is the backend asked for, and nothing is counted.
function _noteFall(storages::Tuple)::Nothing
    all(a -> eltype(a) <: _FaerTypes, storages) || return nothing
    strided = all(a -> a isa StridedArray, storages)
    Threads.atomic_add!(strided ? _referenceFalls.mixed :
                                  _referenceFalls.unstrided, 1)
    return nothing
end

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

# The right-hand side of a triangular solve, copied into an array of the
# element type T, after the checks that the backends share: a square A, B's
# rows, and no exact zero on a diagonal that is read.
function _triangularSolution(::Type{T}, A::AbstractMatrix, B::AbstractVecOrMat,
                             unit::Bool)::AbstractVecOrMat where {T}
    n = _checkSquare(A)
    _checkRightHandSide(A, B)
    if !unit
        place = findfirst(k -> iszero(A[k, k]), 1:n)
        place === nothing || throw(SingularException(place))
    end
    return copyto!(similar(B, T, size(B)), B)
end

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

# The factor as the interface returns it: the lower one, or its adjoint.
_choleskyFactor(L::Matrix, upper::Bool)::Matrix = upper ? Matrix(L') : L

# The factors of a QR factorization as the interface returns them, from a
# backend's Q (m × k or m × m) and its upper trapezoidal R (k × n): R with
# zero rows below where Q is the whole factor, and the diagonal of R made
# real and not negative, a column of Q and the row of R taking the phase
# that the entry had (a sign for real numbers, which rounds nothing).
function _qrFactors(Q::Matrix, R::Matrix)::Tuple{Matrix, Matrix}
    k, n = size(R)
    for j in 1:min(k, n)
        r = R[j, j]
        (iszero(r) || (isreal(r) && real(r) > 0)) && continue
        phase = r / abs(r)
        view(Q, :, j) .*= phase
        view(R, j, :) .*= conj(phase)
        R[j, j] = abs(r)
    end
    size(Q, 2) == k && return Q, R
    whole = zeros(eltype(R), size(Q, 2), n)
    copyto!(view(whole, 1:k, :), R)
    return Q, whole
end
