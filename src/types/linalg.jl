# The types of the linear algebra backends (src/linalg/): the backends, the
# views that faer takes, and the factorizations the routines return.

"""
    LinearAlgebraBackend

The implementation that a linear algebra routine runs on: [`FaerBackend`](@ref)
or [`LapackBackend`](@ref) for CPU arrays of machine floats (see
[`setCPUBackend!`](@ref)), [`DeviceBackend`](@ref) for GPU arrays, or
[`JuliaBackend`](@ref). Every routine ([`multiply`](@ref),
[`multiply!`](@ref), [`innerProduct`](@ref), [`solveLU`](@ref),
[`factorLU`](@ref), [`choleskySolve`](@ref), [`isPositiveDefinite`](@ref),
[`hermitianEigen`](@ref), [`hermitianEigenvalues`](@ref),
[`hermitianInertia`](@ref)) picks one with
[`linearAlgebraBackend`](@ref), and also accepts one as its first argument, to
compare pipelines on the same input.
"""
abstract type LinearAlgebraBackend end

"""
    FaerBackend()

faer, called from Rust, for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64: the default for them where its library is built
(`Pkg.build("Quadratics")`, which needs Rust's cargo; developer notes §8).
Arrays and strided views are passed by pointer and strides, without copies,
and faer runs sequentially, so results are reproducible run to run. faer's own
double-double type (`fx128`) is not used: it is broken in faer 0.24.4
(developer notes §8), so double-double runs on [`JuliaBackend`](@ref).
"""
struct FaerBackend <: LinearAlgebraBackend end

"""
    LapackBackend()

Julia's LinearAlgebra for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64: BLAS for the products and LAPACK for the factorizations (`getrf`,
`potrf`, `syevr`/`heevr`, `sytrf`/`hetrf`) through libblastrampoline, so
OpenBLAS by default and MKL when MKL.jl is loaded, and SuiteSparse's AMD for
the orderings of the sparse factorization. The parallel route to
[`FaerBackend`](@ref), with nothing to build: the default where faer's library
is not built (an install without Rust), and otherwise selected with
[`setCPUBackend!`](@ref) or `QUADRATICS_CPU_BACKEND=lapack`; its results agree
with faer's to rounding. BLAS's thread count is process-wide
(`BLAS.set_num_threads`): with several computations running in Julia threads,
set it to 1.
"""
struct LapackBackend <: LinearAlgebraBackend end

"""
    DeviceBackend()

GPU arrays. Products go through `mul!`, which the GPU packages implement with
the vendor libraries (CUBLAS for CUDA). Factorizations are only needed for
small matrices (the r × r systems of the factored parts), so they are copied
to the host, solved there and copied back.
"""
struct DeviceBackend <: LinearAlgebraBackend end

"""
    JuliaBackend()

Plain Julia loops for any element type: the pipeline of the two
high-precision tiers, [`Twice64`](@ref) and its complex type (double-double,
about 32 digits) and BigFloat. Products, LU with partial pivoting, Cholesky,
Bunch–Kaufman inertia and the cyclic Jacobi method for Hermitian
eigendecompositions, written independently of faer and of LinearAlgebra's
factorizations as a reference for testing; it also accepts machine floats,
for comparing pipelines.
"""
struct JuliaBackend <: LinearAlgebraBackend end

# The element types that faer and LAPACK take.
const _FaerTypes = Union{Float32, Float64, ComplexF32, ComplexF64}

# Internal: a strided view for faer, its data pointer, shape, strides in
# elements, and conjugation.
struct _FaerView{T}
    pointer::Ptr{T}
    rows::Int
    cols::Int
    rowStride::Int
    colStride::Int
    conjugate::Bool
end

"""
    LUFactorization

The LU factorization with partial pivoting of a square matrix, PA = LU, kept
by [`factorLU`](@ref) for [`solveLU`](@ref) with several right-hand sides:
the backend that made it, the factors in one matrix (U on and above the
diagonal, L's multipliers below it; L's diagonal is one), the row exchanges
in that backend's form, and `info`, zero or the step whose pivot was exactly
zero.
"""
struct LUFactorization{T, B<:LinearAlgebraBackend, P}
    backend::B
    factors::Matrix{T}
    pivots::P
    info::Int
end

"""
    Twice64

Twice Float64's precision, the double-double tier: a pair of Float64s whose
sum is the number, the first that sum rounded, so that the second is at most
half a unit in the first's last place (about 32 digits; `eps` is 2⁻¹⁰⁴). It
is `extendedType(Float64)`, the type in which the package computes what
Float64's rounding would decide, and a working type of its own:
`Quadratic{Twice64}(q)` is `q` in it, solved by the pure-Julia pipeline.

Its arithmetic on finite numbers is MultiFloats.jl's (`Float64x2`), word for
word, whose sums and products are within 2u²(1 + 2u) and 8u² of the exact
ones (u = 2⁻⁵³), the bounds the certified counts take (developer notes §8,
"The extended type's arithmetic"). Outside them it is IEEE arithmetic's on
the first words, as Float64's is: a sum or a product with an infinity, or
one that overflows, is that infinity; the reciprocal of an infinity is zero
and that of zero an infinity; a zero keeps its sign; and the square root of
a negative number throws. It converts to and from the integers and the other
real types, and has the elementary and the trigonometric functions (the
latter through BigFloat).
"""
struct Twice64 <: AbstractFloat
    value::Float64x2
    Twice64(value::Float64x2) = new(value)
end

# Internal: the factorization PAPᵀ = LBLᴴ of a Hermitian matrix A by
# symmetric pivoting, B block diagonal with 1 × 1 and 2 × 2 blocks, with its
# factors in one form for every backend (`_factorLBLt`,
# src/linalg/backends.jl), for the certificate of its inertia (developer
# notes §6, "Certified counts"): L unit lower triangular (zero above the
# diagonal), B's real diagonal `d` and its subdiagonal `s` (a nonzero s[i]
# marks the 2 × 2 block at (i, i + 1)), the permutation `p`, (PAPᵀ)ᵢⱼ =
# A[p[i], p[j]], and the inertia (i₊, i₋, i₀) of B.
struct _LBLtFactors{T, RealT}
    L::Matrix{T}
    d::Vector{RealT}
    s::Vector{T}
    p::Vector{Int}
    inertia::NTuple{3, Int}
end

# Internal: the rotations of the Jacobi sweeps on a Hermitian matrix
# (`_recordedEigenvalues`, src/linalg/julia.jl), from which its eigenvectors
# are accumulated afterwards where they are asked for
# (`_accumulatedVectors`): the eigenvalues as the sweeps leave them, each
# rotation's pair (p, q), and its entries J₁₁, J₁₂, J₂₁, J₂₂.
struct _JacobiRotations{T, RealT}
    values::Vector{RealT}
    pairs::Vector{Tuple{Int, Int}}
    entries::Vector{NTuple{4, T}}
end
