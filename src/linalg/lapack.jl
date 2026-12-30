# The LAPACK pipeline: CPU arrays of Float32, Float64, ComplexF32 and
# ComplexF64 through Julia's LinearAlgebra, that is BLAS and LAPACK behind
# libblastrampoline (OpenBLAS by default, MKL when MKL.jl is loaded), and
# SuiteSparse's AMD for the orderings of the sparse factorization. The
# parallel route to faer, selected with `setCPUBackend!`: for comparing the
# full stack on real problems, and the default of an install without Rust,
# where faer's library is not built (developer notes §8).

# BLAS reads a matrix with unit stride down its columns; Julia's `mul!` sends
# anything else to its generic loops, much slower, without a word. Such
# operands are copied instead, and counted, so that the tests can check that
# the solvers' own calls never need a copy.
const _blasCopies = Threads.Atomic{Int}(0)

function multiply!(::LapackBackend, C::AbstractVecOrMat, A::AbstractVecOrMat,
                   B::AbstractVecOrMat, α::Real, β::Real)::AbstractVecOrMat
    _checkProduct(C, A, B)
    A, B = _unaliased(C, A, B)
    A, B = _blasOperand(A), _blasOperand(B)
    # A matrix-vector product stays one (gemv): B is a vector exactly when C
    # is.
    C isa AbstractVector && B isa AbstractMatrix && (B = vec(B))
    C isa AbstractMatrix && B isa AbstractVector && (B = reshape(B, :, 1))
    if _blasReady(C)
        mul!(C, A, B, α, β)
    else                              # write through a contiguous copy
        Threads.atomic_add!(_blasCopies, 1)
        out = iszero(β) ? similar(C, eltype(C), size(C)) : copy(C)
        copyto!(C, mul!(out, A, B, α, β))
    end
    return C
end

innerProduct(::LapackBackend, a::AbstractArray, b::AbstractArray)::Number =
    (_checkSameSize(a, b); dot(_asColumn(a), _asColumn(b)))

function factorLU(::LapackBackend, A::AbstractMatrix)::LUFactorization
    _checkSquare(A)
    F = lu(A; check = false)                    # getrf
    return LUFactorization(LapackBackend(), F.factors, F.ipiv, Int(F.info))
end

function _substitute!(::LapackBackend, F::LUFactorization,
                      X::AbstractVecOrMat)::AbstractVecOrMat
    isempty(X) && return X
    LAPACK.getrs!('N', F.factors, F.pivots, X)
    # As for faer: overflow means a singular matrix.
    all(isfinite, X) || throw(SingularException(0))
    return X
end

# LinearAlgebra's substitution on the triangle named: LAPACK's trtrs where
# the columns are contiguous, its own loops otherwise.
function solveTriangular(::LapackBackend, A::AbstractMatrix,
                         B::AbstractVecOrMat; upper::Bool = false,
                         adjoint::Bool = false,
                         unit::Bool = false)::AbstractVecOrMat
    X = _triangularSolution(eltype(A), A, B, unit)
    isempty(X) && return X
    upper && return _substituted!(unit ? UnitUpperTriangular(A) :
                                         UpperTriangular(A), X, adjoint)
    return _substituted!(unit ? UnitLowerTriangular(A) : LowerTriangular(A),
                         X, adjoint)
end

# (Apart from the method above, so that each wrapper's solve is compiled
# for its type.)
_substituted!(triangle::AbstractMatrix, X::AbstractVecOrMat,
              adjoint::Bool)::AbstractVecOrMat =
    ldiv!(adjoint ? triangle' : triangle, X)

# LAPACK's trtri, blocked, on a copy.
_unitLowerInverse(::LapackBackend, L::AbstractMatrix)::Matrix =
    LAPACK.trtri!('L', 'U', Matrix(L))

function choleskySolve(::LapackBackend, A::AbstractMatrix,
                       B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    X = _solutionLike(A, B)
    isempty(A) && return X
    F = cholesky(Hermitian(A, :L); check = false)
    issuccess(F) || throw(PosDefException(F.info))
    return ldiv!(F, X)
end

# LAPACK's potrf on the lower triangle.
function factorCholesky(::LapackBackend, A::AbstractMatrix;
                        upper::Bool = false)::Tuple{Matrix, Bool}
    n = _checkSquare(A)
    n == 0 && return Matrix{eltype(A)}(undef, 0, 0), true
    F = cholesky(Hermitian(A, :L); check = false)
    L = Matrix(F.L)
    return _choleskyFactor(L, upper), issuccess(F) && all(isfinite, L)
end

# LAPACK's blocked Householder QR.
function columnQR(::LapackBackend, A::AbstractMatrix; full::Bool = false
                  )::Tuple{Matrix, Matrix}
    T, (m, n) = eltype(A), size(A)
    k = min(m, n)
    k == 0 && return Matrix{T}(I, m, full ? m : 0), zeros(T, full ? m : 0, n)
    F = qr(Matrix(A))
    Q = full ? Matrix{T}(F.Q * Matrix{T}(I, m, m)) : Matrix{T}(Matrix(F.Q))
    return _qrFactors(Q, Matrix{T}(F.R))
end

function hermitianEigen(::LapackBackend,
                        A::AbstractMatrix)::Tuple{Vector, Matrix}
    n = _checkSquare(A)
    n == 0 && return Vector{real(eltype(A))}(undef, 0),
                     Matrix{eltype(A)}(undef, 0, 0)
    F = eigen(Hermitian(A, :L))                 # syevr / heevr
    return F.values, F.vectors
end

function hermitianEigenvalues(::LapackBackend, A::AbstractMatrix)::Vector
    _checkSquare(A) == 0 && return Vector{real(eltype(A))}(undef, 0)
    return eigvals(Hermitian(A, :L))            # syevr / heevr, no vectors
end

# LAPACK's divide and conquer (gesdd), and its QR iteration (gesvd) where
# that does not converge, as on some matrices a part of whose singular
# values are about 10⁻¹² of the largest (developer notes §8, "Singular
# values").
function singularDecomposition(::LapackBackend, A::AbstractMatrix
                               )::Tuple{Matrix, Vector, Matrix}
    A = Matrix(A)
    T, (m, n) = eltype(A), size(A)
    isempty(A) && return zeros(T, m, 0), zeros(real(T), 0), zeros(T, n, 0)
    F = try
        svd(A)
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        svd(A; alg = LinearAlgebra.QRIteration())
    end
    return F.U, F.S, Matrix(F.V)
end

function singularValues(::LapackBackend, A::AbstractMatrix)::Vector
    isempty(A) && return zeros(real(eltype(A)), 0)
    try
        return LAPACK.gesdd!('N', Matrix(A))[2]
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        return LAPACK.gesvd!('N', 'N', Matrix(A))[2]
    end
end

function hermitianInertia(::LapackBackend, A::AbstractMatrix)::NTuple{3, Int}
    n = _checkSquare(A)
    n == 0 && return (0, 0, 0)
    # sytrf / hetrf; D is block diagonal.
    D = bunchkaufman(Hermitian(A, :L); check = false).D
    return _blockInertia(real.(diag(D)), D.dl)
end

# The same factorization by the same call, with LinearAlgebra's L and
# permutation (A[p, p] = L D Lᴴ) from LAPACK's factors. `rook`: with rook
# pivoting (sytrf_rook / hetrf_rook), which bounds L's entries, where partial
# pivoting bounds the growth of A's alone (`_blockedElimination`).
function _factorLBLt(::LapackBackend, A::AbstractMatrix;
                     rook::Bool = false)::_LBLtFactors
    n = _checkSquare(A)
    T = eltype(A)
    n == 0 && return _LBLtFactors(zeros(T, 0, 0), real(T)[], T[], Int[],
                                  (0, 0, 0))
    F = bunchkaufman(Hermitian(A, :L), rook; check = false)
    D = F.D
    d, s = real.(diag(D)), [D.dl; zero(T)]
    return _LBLtFactors(Matrix(F.L), d, s, F.p, _blockInertia(d, s))
end

# Approximate minimum degree (SuiteSparse's AMD, of which faer's is a port:
# the orderings agreed on every pattern tried) for the pattern of A + Aᵀ, A
# given by 1-based compressed-column arrays. order[k] is the variable
# eliminated k-th.
function _amdOrder(::LapackBackend, n::Integer,
                   colPtr::AbstractVector{<:Integer},
                   rowIdx::AbstractVector{<:Integer})::Vector{Int}
    order = zeros(Int64, n)
    n == 0 && return Int.(order)
    status = ccall((:amd_l_order, libamd), Int64,
                   (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Cdouble},
                    Ptr{Cdouble}),
                   n, Int64.(colPtr) .- 1, Int64.(rowIdx) .- 1, order, C_NULL,
                   C_NULL)
    status >= 0 || error("SuiteSparse's AMD failed (status $status)")
    return Int.(order) .+ 1
end

# =============================================================================
# Helpers
# =============================================================================

# An operand as BLAS reads it: with unit stride down its columns, or else a
# copy (counted in _blasCopies).
_blasOperand(A::Adjoint)::AbstractArray = adjoint(_blasOperand(parent(A)))
_blasOperand(A::Transpose)::AbstractArray =
    transpose(_blasOperand(parent(A)))
_blasOperand(A::AbstractArray)::AbstractArray =
    _blasReady(A) ? A : (Threads.atomic_add!(_blasCopies, 1); copy(A))

_blasReady(v::AbstractVector)::Bool = v isa StridedVector
_blasReady(A::AbstractMatrix)::Bool =
    A isa StridedMatrix &&
    (isempty(A) || (stride(A, 1) == 1 && stride(A, 2) >= max(size(A, 1), 1)))
