# The faer pipeline: CPU arrays of Float32, Float64, ComplexF32 and
# ComplexF64, handed to the Rust library built from rust/ (rust/src/lib.rs;
# developer notes §8). Arrays are passed as a pointer, a shape and row and
# column strides, so any strided array or view goes through without a copy;
# an adjoint or a transpose is the same data with shape and strides swapped.
# Conjugation is a flag of the products only: the factorizations read the
# data as it is stored, so an adjoint of complex data is materialized first.

const _faerLibrary = normpath(joinpath(@__DIR__, "..", "..", "rust", "target",
                                       "release",
                                       (Sys.iswindows() ? "" : "lib") *
                                       "faer_bridge." * Libdl.dlext))

# The status codes the library returns, mirrored from rust/src/lib.rs.
const _faerOk = Cint(0)
const _faerNotPositiveDefinite = Cint(1)
const _faerNoConvergence = Cint(2)
const _faerPanicked = Cint(-1)

const _faerBuilt = Ref(false)

# Every call into the library, counted, so that the tests can check that the
# LAPACK route never reaches faer.
const _faerCalls = Threads.Atomic{Int}(0)

function multiply!(::FaerBackend, C::AbstractVecOrMat, A::AbstractVecOrMat,
                   B::AbstractVecOrMat, α::Real, β::Real)::AbstractVecOrMat
    _checkProduct(C, A, B)
    _requireFaer()
    A, B = _unaliased(C, A, B)
    m, n, k = size(C, 1), size(C, 2), size(A, 2)
    (m == 0 || n == 0) && return C
    if k == 0
        iszero(β) ? fill!(C, 0) : (C .*= β)
        return C
    end
    # faer forms C = αAB or C += αAB, so a general β scales C first.
    accumulate = !iszero(β)
    accumulate && !isone(β) && (C .*= β)
    T = eltype(C)
    GC.@preserve C A B begin
        _faerMatmul!(_faerView(C), _faerView(A), _faerView(B), real(T)(α),
                     accumulate)
    end
    return C
end

function innerProduct(::FaerBackend, a::AbstractArray,
                      b::AbstractArray)::Number
    _checkSameSize(a, b)
    out = zeros(eltype(a), 1, 1)
    multiply!(FaerBackend(), out, _asColumn(a)', _asColumn(b), true, false)
    return out[1]
end

# faer's partial pivoting in storage that Julia owns: the factors, and for
# pivots the row permutation and its inverse, counted from zero. faer does
# not report a zero pivot; it stays on U's diagonal (the multipliers below it
# become NaN), so `info` is the first exactly zero entry there, the step
# LAPACK's getrf reports.
function factorLU(::FaerBackend, A::AbstractMatrix)::LUFactorization
    n = _checkSquare(A)
    _requireFaer()
    factors = copyto!(Matrix{eltype(A)}(undef, n, n), A)
    permutation, inverse = zeros(Csize_t, n), zeros(Csize_t, n)
    if n > 0
        status = GC.@preserve factors _faerFactorLU!(_faerView(factors),
                                                     permutation, inverse)
        _checkFaerStatus(status, "factorLU")
    end
    info = something(findfirst(k -> iszero(factors[k, k]), 1:n), 0)
    return LUFactorization(FaerBackend(), factors, (permutation, inverse),
                           info)
end

function _substitute!(::FaerBackend, F::LUFactorization,
                      X::AbstractVecOrMat)::AbstractVecOrMat
    isempty(X) && return X
    _requireFaer()
    (; factors, pivots) = F
    status = GC.@preserve factors X _faerSolveLU!(_faerView(factors),
                                                  pivots..., _faerView(X))
    _checkFaerStatus(status, "solveLU")
    # faer does not report singularity; it shows up as non-finite entries.
    all(isfinite, X) || throw(SingularException(0))
    return X
end

# faer's substitution on the triangle named, the adjoint as the transposed
# and conjugated view of the same data, whose triangle is the other one.
function solveTriangular(::FaerBackend, A::AbstractMatrix, B::AbstractVecOrMat;
                         upper::Bool = false, adjoint::Bool = false,
                         unit::Bool = false)::AbstractVecOrMat
    X = _triangularSolution(eltype(A), A, B, unit)
    isempty(X) && return X
    _requireFaer()
    status = GC.@preserve A X begin
        triangle = _faerView(A)
        adjoint && (triangle = _transposed(triangle, true))
        _faerTriangularSolve!(triangle, upper == adjoint, unit, _faerView(X))
    end
    _checkFaerStatus(status, "solveTriangular")
    return X
end

# faer's inverse of a unit triangle, written below the identity's diagonal.
function _unitLowerInverse(::FaerBackend, L::AbstractMatrix)::Matrix
    N = _checkSquare(L)
    X = Matrix{eltype(L)}(I, N, N)
    N <= 1 && return X
    _requireFaer()
    L = _factorizable(L)
    status = GC.@preserve L X _faerUnitLowerInverse!(_faerView(L),
                                                     _faerView(X))
    _checkFaerStatus(status, "the inverse of a unit lower triangle")
    return X
end

function choleskySolve(::FaerBackend, A::AbstractMatrix,
                       B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    _requireFaer()
    X = _solutionLike(A, B)
    isempty(X) && return X
    A = _factorizable(A)
    status = GC.@preserve A X _faerCholeskySolve!(_faerView(A), _faerView(X))
    status == _faerNotPositiveDefinite && throw(PosDefException(0))
    _checkFaerStatus(status, "choleskySolve")
    return X
end

function factorCholesky(::FaerBackend, A::AbstractMatrix;
                        upper::Bool = false)::Tuple{Matrix, Bool}
    n = _checkSquare(A)
    L = zeros(eltype(A), n, n)
    n == 0 && return L, true
    _requireFaer()
    A = _factorizable(A)
    status = GC.@preserve A L _faerCholeskyFactor!(_faerView(A),
                                                   _faerView(L))
    status == _faerNotPositiveDefinite && return L, false
    _checkFaerStatus(status, "factorCholesky")
    # (faer leaves a rounding of an imaginary part on the diagonal of a
    # complex factor, which is real)
    for j in 1:n
        L[j, j] = real(L[j, j])
    end
    return _choleskyFactor(L, upper), all(isfinite, L)
end

function columnQR(::FaerBackend, A::AbstractMatrix; full::Bool = false
                  )::Tuple{Matrix, Matrix}
    T, (m, n) = eltype(A), size(A)
    k = min(m, n)
    k == 0 && return Matrix{T}(I, m, full ? m : 0), zeros(T, full ? m : 0, n)
    Q, R = Matrix{T}(undef, m, full ? m : k), Matrix{T}(undef, k, n)
    _requireFaer()
    A = _factorizable(A)
    status = GC.@preserve A Q R _faerQr!(_faerView(A), _faerView(Q),
                                         _faerView(R))
    _checkFaerStatus(status, "columnQR")
    return _qrFactors(Q, R)
end

function hermitianEigen(::FaerBackend, A::AbstractMatrix)::Tuple{Vector, Matrix}
    n = _checkSquare(A)
    _requireFaer()
    T = eltype(A)
    values = Vector{real(T)}(undef, n)
    vectors = Matrix{T}(undef, n, n)
    n == 0 && return values, vectors
    A = _factorizable(A)
    status = GC.@preserve A vectors _faerEigen!(_faerView(A), values,
                                                _faerView(vectors))
    status == _faerNoConvergence &&
        error("faer's Hermitian eigensolver did not converge")
    _checkFaerStatus(status, "hermitianEigen")
    return values, vectors
end

function hermitianEigenvalues(::FaerBackend, A::AbstractMatrix)::Vector
    n = _checkSquare(A)
    _requireFaer()
    values = Vector{real(eltype(A))}(undef, n)
    n == 0 && return values
    A = _factorizable(A)
    status = GC.@preserve A _faerEigenvalues!(_faerView(A), values)
    status == _faerNoConvergence &&
        error("faer's Hermitian eigensolver did not converge")
    _checkFaerStatus(status, "hermitianEigenvalues")
    return issorted(values) ? values : sort!(values)
end

function singularDecomposition(::FaerBackend, A::AbstractMatrix
                               )::Tuple{Matrix, Vector, Matrix}
    m, n = size(A)
    T, k = eltype(A), min(m, n)
    U, σ, V = Matrix{T}(undef, m, k), Vector{real(T)}(undef, k),
              Matrix{T}(undef, n, k)
    k == 0 && return U, σ, V
    _requireFaer()
    A = _factorizable(A)
    status = GC.@preserve A U V _faerSingular!(_faerView(A), σ, _faerView(U),
                                               _faerView(V))
    status == _faerNoConvergence &&
        error("faer's singular value decomposition did not converge")
    _checkFaerStatus(status, "singularDecomposition")
    return U, σ, V
end

function singularValues(::FaerBackend, A::AbstractMatrix)::Vector
    σ = Vector{real(eltype(A))}(undef, min(size(A)...))
    isempty(σ) && return σ
    _requireFaer()
    A = _factorizable(A)
    status = GC.@preserve A _faerSingularValues!(_faerView(A), σ)
    status == _faerNoConvergence &&
        error("faer's singular value decomposition did not converge")
    _checkFaerStatus(status, "singularValues")
    return σ
end

function hermitianInertia(::FaerBackend, A::AbstractMatrix)::NTuple{3, Int}
    n = _checkSquare(A)
    n == 0 && return (0, 0, 0)
    _requireFaer()
    T = eltype(A)
    diagonal, subdiagonal = Vector{real(T)}(undef, n), Vector{T}(undef, n)
    A = _factorizable(A)
    status = GC.@preserve A _faerLblt!(_faerView(A), diagonal, subdiagonal)
    _checkFaerStatus(status, "hermitianInertia")
    return _blockInertia(diagonal, subdiagonal)
end

# The same factorization by the same steps, `a.lblt(Side::Lower)`, with L
# and the permutation copied out of faer's (developer notes §6, "Certified
# counts").
function _factorLBLt(::FaerBackend, A::AbstractMatrix)::_LBLtFactors
    n = _checkSquare(A)
    T = eltype(A)
    L, d, s = zeros(T, n, n), zeros(real(T), n), zeros(T, n)
    permutation = zeros(Csize_t, n)
    if n > 0
        _requireFaer()
        A = _factorizable(A)
        status = GC.@preserve A L _faerLbltFactors!(_faerView(A), d, s,
                                                     _faerView(L),
                                                     permutation)
        _checkFaerStatus(status, "the LBLᴴ factorization")
    end
    return _LBLtFactors(L, d, s, Int.(permutation) .+ 1, _blockInertia(d, s))
end

# Approximate minimum degree ordering (faer) for the pattern of A + Aᵀ, with A
# given by 1-based compressed-column arrays. Returns the elimination order:
# order[k] is the variable eliminated k-th. Only the pattern is read, so it
# serves every element type.
function _amdOrder(::FaerBackend, n::Integer,
                   colPtr::AbstractVector{<:Integer},
                   rowIdx::AbstractVector{<:Integer})::Vector{Int}
    _requireFaer()
    order, inverse = zeros(Csize_t, n), zeros(Csize_t, n)
    zeroBased(v)::Vector{Csize_t} = Csize_t[i - 1 for i in v]
    status = ccall((:faerAmdOrder, _faerLibrary), Cint,
                   (Csize_t, Ptr{Csize_t}, Ptr{Csize_t}, Ptr{Csize_t},
                    Ptr{Csize_t}),
                   n, zeroBased(colPtr), zeroBased(rowIdx), order, inverse)
    _checkFaerStatus(status, "the minimum degree ordering")
    return Int.(order) .+ 1
end

# =============================================================================
# Helpers: the calls into the library
# =============================================================================

function _requireFaer()::Nothing
    Threads.atomic_add!(_faerCalls, 1)
    _faerBuilt[] && return nothing
    _faerBuilt[] = _faerLibraryBuilt()
    _faerBuilt[] || error(
        "The faer library is not built (expected $_faerLibrary), and faer " *
        "was selected. Build it with `using Pkg; Pkg.build(\"Quadratics\")`, " *
        "which needs Rust's cargo, or select LAPACK, which needs nothing " *
        "built: `Quadratics.setCPUBackend!(Quadratics.LapackBackend())`, " *
        "the default without the library unless QUADRATICS_CPU_BACKEND=faer.")
    return nothing
end

# Whether faer's library is built (deps/build.jl): read when the module loads
# and by faer's routines until they find it, never at precompilation.
_faerLibraryBuilt()::Bool = isfile(_faerLibrary)

function _checkFaerStatus(status::Cint, routine::String)::Nothing
    status == _faerOk && return nothing
    status == _faerPanicked &&
        error("faer panicked in $routine; see the message printed above")
    error("faer returned status $status in $routine")
end

# A matrix for faer's factorizations, which read pointer and strides only:
# an adjoint of complex data (conjugation flagged) is materialized.
_factorizable(A::AbstractMatrix)::AbstractMatrix =
    _faerView(A).conjugate ? copy(A) : A

# Strided views (the type _FaerView is in src/types/).
(_faerView(A::StridedMatrix{T})::_FaerView{T}) where {T} =
    _FaerView{T}(pointer(A), size(A, 1), size(A, 2), stride(A, 1),
                 stride(A, 2), false)
(_faerView(v::StridedVector{T})::_FaerView{T}) where {T} =
    _FaerView{T}(pointer(v), length(v), 1, stride(v, 1),
                 stride(v, 1) * max(length(v), 1), false)
_faerView(A::Adjoint)::_FaerView = _transposed(_faerView(parent(A)), true)
_faerView(A::Transpose)::_FaerView = _transposed(_faerView(parent(A)), false)

(_transposed(V::_FaerView{T}, conjugate::Bool)::_FaerView{T}) where {T} =
    _FaerView{T}(V.pointer, V.cols, V.rows, V.colStride, V.rowStride,
                 V.conjugate ⊻ conjugate)

for (T, suffix) in ((Float32, "F32"), (Float64, "F64"), (ComplexF32, "C32"),
                    (ComplexF64, "C64"))
    RealT = real(T)
    matmulName = Symbol("faerMatmul", suffix)
    luFactorName = Symbol("faerLuFactor", suffix)
    luSolveName = Symbol("faerLuFactoredSolve", suffix)
    choleskyName = Symbol("faerCholeskySolve", suffix)
    eigenName = Symbol("faerHermitianEigen", suffix)
    eigenvaluesName = Symbol("faerHermitianEigenvalues", suffix)
    lbltName = Symbol("faerLblt", suffix)
    lbltFactorsName = Symbol("faerLbltFactors", suffix)
    triangularName = Symbol("faerTriangularSolve", suffix)
    unitLowerInverseName = Symbol("faerUnitLowerInverse", suffix)
    singularName = Symbol("faerSingular", suffix)
    singularValuesName = Symbol("faerSingularValues", suffix)
    choleskyFactorName = Symbol("faerCholeskyFactor", suffix)
    qrName = Symbol("faerQr", suffix)
    @eval begin
        function _faerMatmul!(C::_FaerView{$T}, A::_FaerView{$T},
                              B::_FaerView{$T}, α::$RealT,
                              accumulate::Bool)::Nothing
            status = ccall(($(QuoteNode(matmulName)), _faerLibrary), Cint,
                           (Ptr{$T}, Csize_t, Csize_t, Cssize_t, Cssize_t,
                            Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Bool,
                            Ptr{$T}, Cssize_t, Cssize_t, Bool,
                            $RealT, Bool),
                           C.pointer, C.rows, C.cols, C.rowStride,
                           C.colStride,
                           A.pointer, A.cols, A.rowStride, A.colStride,
                           A.conjugate,
                           B.pointer, B.rowStride, B.colStride, B.conjugate,
                           α, accumulate)
            _checkFaerStatus(status, "matmul")
        end

        function _faerFactorLU!(A::_FaerView{$T},
                                permutation::Vector{Csize_t},
                                inverse::Vector{Csize_t})::Cint
            ccall(($(QuoteNode(luFactorName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{Csize_t},
                   Ptr{Csize_t}),
                  A.pointer, A.rows, A.rowStride, A.colStride, permutation,
                  inverse)
        end

        function _faerSolveLU!(A::_FaerView{$T}, permutation::Vector{Csize_t},
                               inverse::Vector{Csize_t},
                               X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(luSolveName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{Csize_t},
                   Ptr{Csize_t}, Ptr{$T}, Csize_t, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride, permutation,
                  inverse, X.pointer, X.cols, X.rowStride, X.colStride)
        end

        function _faerTriangularSolve!(A::_FaerView{$T}, lower::Bool,
                                       unit::Bool, X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(triangularName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Bool, Bool, Bool,
                   Ptr{$T}, Csize_t, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride, lower, unit,
                  A.conjugate, X.pointer, X.cols, X.rowStride, X.colStride)
        end

        function _faerUnitLowerInverse!(L::_FaerView{$T},
                                        X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(unitLowerInverseName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$T}, Cssize_t, Cssize_t),
                  L.pointer, L.rows, L.rowStride, L.colStride,
                  X.pointer, X.rowStride, X.colStride)
        end

        function _faerCholeskyFactor!(A::_FaerView{$T},
                                      L::_FaerView{$T})::Cint
            ccall(($(QuoteNode(choleskyFactorName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$T}, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride,
                  L.pointer, L.rowStride, L.colStride)
        end
        function _faerQr!(A::_FaerView{$T}, Q::_FaerView{$T},
                          R::_FaerView{$T})::Cint
            ccall(($(QuoteNode(qrName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$T}, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.cols, A.rowStride, A.colStride,
                  Q.pointer, Q.cols, Q.rowStride, Q.colStride,
                  R.pointer, R.rowStride, R.colStride)
        end
        function _faerCholeskySolve!(A::_FaerView{$T},
                                     X::_FaerView{$T})::Cint
            ccall(($(QuoteNode(choleskyName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$T}, Csize_t, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride,
                  X.pointer, X.cols, X.rowStride, X.colStride)
        end

        function _faerEigen!(A::_FaerView{$T}, values::Vector{$RealT},
                             V::_FaerView{$T})::Cint
            ccall(($(QuoteNode(eigenName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$RealT}, Ptr{$T}, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.rowStride, A.colStride,
                  values, V.pointer, V.rowStride, V.colStride)
        end

        function _faerEigenvalues!(A::_FaerView{$T},
                                   values::Vector{$RealT})::Cint
            ccall(($(QuoteNode(eigenvaluesName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{$RealT}),
                  A.pointer, A.rows, A.rowStride, A.colStride, values)
        end

        function _faerSingular!(A::_FaerView{$T}, values::Vector{$RealT},
                                U::_FaerView{$T}, V::_FaerView{$T})::Cint
            ccall(($(QuoteNode(singularName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$RealT}, Ptr{$T}, Cssize_t, Cssize_t,
                   Ptr{$T}, Cssize_t, Cssize_t),
                  A.pointer, A.rows, A.cols, A.rowStride, A.colStride,
                  values, U.pointer, U.rowStride, U.colStride,
                  V.pointer, V.rowStride, V.colStride)
        end

        function _faerSingularValues!(A::_FaerView{$T},
                                      values::Vector{$RealT})::Cint
            ccall(($(QuoteNode(singularValuesName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Csize_t, Cssize_t, Cssize_t,
                   Ptr{$RealT}),
                  A.pointer, A.rows, A.cols, A.rowStride, A.colStride,
                  values)
        end

        function _faerLblt!(A::_FaerView{$T}, diagonal::Vector{$RealT},
                            subdiagonal::Vector{$T})::Cint
            ccall(($(QuoteNode(lbltName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{$RealT},
                   Ptr{$T}),
                  A.pointer, A.rows, A.rowStride, A.colStride, diagonal,
                  subdiagonal)
        end

        function _faerLbltFactors!(A::_FaerView{$T}, diagonal::Vector{$RealT},
                                   subdiagonal::Vector{$T}, L::_FaerView{$T},
                                   permutation::Vector{Csize_t})::Cint
            ccall(($(QuoteNode(lbltFactorsName)), _faerLibrary), Cint,
                  (Ptr{$T}, Csize_t, Cssize_t, Cssize_t, Ptr{$RealT},
                   Ptr{$T}, Ptr{$T}, Cssize_t, Cssize_t, Ptr{Csize_t}),
                  A.pointer, A.rows, A.rowStride, A.colStride, diagonal,
                  subdiagonal, L.pointer, L.rowStride, L.colStride,
                  permutation)
        end
    end
end
