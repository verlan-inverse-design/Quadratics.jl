# The pure-Julia pipeline: plain loops for any element type, in particular
# the high-precision tiers, `Twice64` (double-double) and BigFloat
# (developer notes §8). It
# deliberately uses neither faer nor LinearAlgebra's factorizations, so that
# it is an independent reference for testing: each routine is the textbook
# algorithm, written for clarity over speed.
#
# It is in production too. Whatever the package computes in twice the
# working precision runs here: the small systems of the certified counts,
# the walled solves and checks, and the errors that the solves' rounds
# correct. One product has a kernel of its own for that, the matrix in the
# working precision times one in twice it (`_addTwiceTimes!`, below);
# the rest is these loops. And an operation on machine floats that no other
# backend takes (element types that differ, an array that is not strided)
# falls here without a word: `linearAlgebraBackend` counts those falls
# (`_referenceFalls`, backends.jl).

function multiply!(::JuliaBackend, C::AbstractVecOrMat, A::AbstractVecOrMat,
                   B::AbstractVecOrMat, α::Real, β::Real)::AbstractVecOrMat
    _checkProduct(C, A, B)
    A, B = _unaliased(C, A, B)
    T = eltype(C)
    for j in 1:size(C, 2), i in 1:size(C, 1)
        s = zero(T)
        for l in 1:size(A, 2)
            s += A[i, l] * B[l, j]
        end
        C[i, j] = iszero(β) ? α * s : α * s + β * C[i, j]
    end
    return C
end

# Of a real factor in double precision and columns in twice it, as the
# errors of a refinement and the projections beside a wall's span take them,
# by the sums' own kernel. (The kernel reads arrays as they are stored, a
# matrix or a view of one's rows and columns by ranges, `_isStridedHost`:
# the factor is never copied for it, which is of another element type than
# what is written, and the columns only where they may be what is written.
# The adjoint of a stored factor, a group's measurement U_gᴴX, is taken
# from the factor as it is stored, `_addTwiceAdjoint!`.)
function multiply!(::JuliaBackend, C::AbstractMatrix{Twice64},
                   A::AbstractMatrix{Float64}, B::AbstractMatrix{Twice64},
                   α::Real, β::Real)::AbstractMatrix{Twice64}
    _checkProduct(C, A, B)
    B = !isone(α) ? α .* B :
        _isStridedHost(B) && !Base.mightalias(C, B) ? B : Matrix(B)
    iszero(β) ? fill!(C, 0) : isone(β) || (C .*= β)
    stored = _storedFactor(A)
    stored === nothing || return _addTwiceAdjoint!(C, stored, B)
    return _addTwiceTimes!(C, _isStridedHost(A) ? A : Matrix(A), B)
end

# An adjoint or a transpose of a matrix of element type T.
const _AdjointOf{T} = Union{Adjoint{T, <:AbstractMatrix{T}},
                            Transpose{T, <:AbstractMatrix{T}}}

# Of an adjoint and columns both in twice the working precision: the Gram
# matrix VᴴX of a span's columns with others (the wall's S̃, `_wideGram`).
# V is the sum of its two words, each an array in the working precision, so
# that VᴴX = V₁ᴴX + V₂ᴴX: the sums of `_addTwiceAdjoint!` for both words in
# the same three, rounded once (developer notes §9, "A Gram matrix in twice
# the precision"). An adjoint of more than `_TWICE_ROWS` rows, or of an
# array that the sums cannot read as it is stored, goes by the loops above.
function multiply!(backend::JuliaBackend, C::AbstractMatrix{Twice64},
                   A::_AdjointOf{Twice64}, B::AbstractMatrix{Twice64},
                   α::Real, β::Real)::AbstractMatrix{Twice64}
    V = parent(A)
    (_isStridedHost(V) && size(V, 2) <= _TWICE_ROWS) ||
        return invoke(multiply!, Tuple{JuliaBackend, AbstractVecOrMat,
                                       AbstractVecOrMat, AbstractVecOrMat,
                                       Real, Real}, backend, C, A, B, α, β)
    _checkProduct(C, A, B)
    # (C is scaled before the sums read V and B: neither may be C's memory.)
    V = Base.mightalias(C, V) ? copy(V) : V
    B = !isone(α) ? α .* B :
        _isStridedHost(B) && !Base.mightalias(C, B) ? B : Matrix(B)
    iszero(β) ? fill!(C, 0) : isone(β) || (C .*= β)
    return _addTwiceAdjoint!(C, V, B)
end

# The same for complex arrays, by their real and imaginary parts: each part
# of VᴴX is two products of real parts, whose sums are added to the same
# three words and rounded once,
#
#     Re VᴴX = V_rᵀX_r + V_iᵀX_i,   Im VᴴX = V_rᵀX_i − V_iᵀX_r,
#
# and for a transpose, VᵀX, with the other sign on V_i's products.
function multiply!(backend::JuliaBackend,
                   C::AbstractMatrix{Complex{Twice64}},
                   A::_AdjointOf{Complex{Twice64}},
                   B::AbstractMatrix{Complex{Twice64}}, α::Real, β::Real
                   )::AbstractMatrix{Complex{Twice64}}
    V = parent(A)
    (_isStridedHost(V) && size(V, 2) <= _TWICE_ROWS) ||
        return invoke(multiply!, Tuple{JuliaBackend, AbstractVecOrMat,
                                       AbstractVecOrMat, AbstractVecOrMat,
                                       Real, Real}, backend, C, A, B, α, β)
    _checkProduct(C, A, B)
    # (The parts are read from matrices, which are not C's memory.)
    V = V isa Matrix && !Base.mightalias(C, V) ? V : Matrix(V)
    B = !isone(α) ? α .* B :
        B isa Matrix && !Base.mightalias(C, B) ? B : Matrix(B)
    iszero(β) ? fill!(C, 0) : isone(β) || (C .*= β)
    (Vr, Vi), (Xr, Xi) = _complexParts(V), _complexParts(B)
    # (The sign of V_i in the factor: −1 conjugated, +1 transposed.)
    ofVi = A isa Adjoint ? -1.0 : 1.0
    realPart = _inThreeWords!(real.(C)) do high, low, rest
        _addAdjointWords!(high, low, rest, Vr, Xr)
        _addAdjointWords!(high, low, rest, Vi, Xi, -ofVi)
    end
    imaginaryPart = _inThreeWords!(imag.(C)) do high, low, rest
        _addAdjointWords!(high, low, rest, Vr, Xi)
        _addAdjointWords!(high, low, rest, Vi, Xr, ofVi)
    end
    C .= complex.(realPart, imaginaryPart)
    return C
end

# The real and the imaginary parts of a complex matrix in twice the working
# precision, as they are stored: views by strides, which the sums read.
function _complexParts(M::Matrix{Complex{Twice64}}
                       )::NTuple{2, StridedMatrix{Twice64}}
    parts = reinterpret(reshape, Twice64, M)
    return view(parts, 1, :, :), view(parts, 2, :, :)
end

# The factor whose adjoint A is, where the sums can read it as it is stored
# (`_isStridedHost`) and the adjoint has at most `_TWICE_ROWS` rows, which
# `_addTwiceTimes!` takes in one piece; nothing otherwise.
function _storedFactor(A::AbstractMatrix{Float64}
                       )::Union{Nothing, StridedMatrix{Float64}}
    A isa Union{Adjoint{Float64}, Transpose{Float64}} || return nothing
    M = parent(A)
    return _isStridedHost(M) && size(M, 2) <= _TWICE_ROWS ? M : nothing
end

# Whether the sums' loops can index X as it is: a matrix, or a view of one
# by ranges, on the host.
_isStridedHost(X::AbstractMatrix)::Bool =
    X isa StridedMatrix && !_isOnDevice(X)

# Y += MX for real M in the working precision and Y and X in twice it. The
# sums are of three words, what every operation on the first two rounds off
# kept in the third, so that a sum rounds once, at its end. One of two words
# rounds at every step at the size of its terms, which a dual solve at the
# arithmetic's floor shows in the projections beside its wall's span. The
# innermost loop is over the sums, which are independent, so that it is
# compiled to vector instructions (developer notes §6, "The revision: B
# formed again"). A product of `_TWICE_TERMS` terms or more takes its rows in
# pieces of `_TWICE_ROWS`, all of a piece's sums before the next piece, on
# Julia's threads where there are several: a row's sum takes its terms in
# the same order whichever piece and thread it is on, so that the bits are
# those of one pass (§9, "The product in twice the precision in pieces").
function _addTwiceTimes!(Y::AbstractMatrix{Twice64},
                         M::StridedMatrix{Float64},
                         X::StridedMatrix{Twice64}
                         )::AbstractMatrix{Twice64}
    return _inThreeWords!(Y) do high, low, rest
        _addTwiceWords!(high, low, rest, M, X)
    end
end

# Y, in twice the working precision, as three words while `add!(high, low,
# rest)` adds to it, and rounded once at the end.
function _inThreeWords!(add!, Y::AbstractMatrix{Twice64}
                        )::AbstractMatrix{Twice64}
    high, low = [_words(y)[1] for y in Y], [_words(y)[2] for y in Y]
    rest = zeros(size(Y))
    add!(high, low, rest)
    # The first sum is exact, and the second rounds once.
    Y .= Twice64.(high) .+ low .+ rest
    return Y
end

# Y += MᴴX for real M in the working precision, stored by its columns, and Y
# and X in twice it: the sums of `_addTwiceTimes!` on Mᴴ laid out, bit for
# bit, without laying it out whole. A block of M's rows at a time is
# transposed into an array of `_ADJOINT_ENTRIES` entries, which stays in a
# core's cache, and the sums take its columns as they take a matrix's
# (`_addTwiceRows!`): each sum has its terms in the order of M's rows, as in
# one pass over the adjoint. (Laid out whole, in a new array at every call,
# the adjoint of 4096 rows took a quarter to a third of a product's time at
# one right-hand side: developer notes §9, "The product in twice the
# precision without its copies".)
#
# For M in twice the working precision too, the same with each block laid
# out twice, its first words and then its second: M is their sum, and the
# sums of both are added to the same three words.
function _addTwiceAdjoint!(Y::AbstractMatrix{Twice64},
                           M::StridedMatrix{<:Union{Float64, Twice64}},
                           X::StridedMatrix{Twice64}
                           )::AbstractMatrix{Twice64}
    size(Y) == (size(M, 2), size(X, 2)) && size(X, 1) == size(M, 1) ||
        throw(DimensionMismatch("the sizes of a product differ"))
    return _inThreeWords!(Y) do high, low, rest
        _addAdjointWords!(high, low, rest, M, X)
    end
end

# The sums of `_addTwiceAdjoint!` on their three words: ±MᴴX added to
# (high + low) + rest, by the blocks of M's rows and, for M in twice the
# working precision, its two words in turn. (`ofM`: the sign, ±1, that M's
# entries are laid out with, which changes no bit of them.)
function _addAdjointWords!(high::Matrix{Float64}, low::Matrix{Float64},
                           rest::Matrix{Float64},
                           M::StridedMatrix{<:Union{Float64, Twice64}},
                           X::StridedMatrix{Twice64},
                           ofM::Float64 = 1.0)::Nothing
    n, p = size(M)
    block = max(_ADJOINT_ENTRIES ÷ max(p, 1), 1)
    laidOut = Matrix{Float64}(undef, p, min(block, n))
    for from in 0:block:n-1, word in 1:_wordCount(eltype(M))
        columns = 1:min(block, n - from)
        @inbounds for k in 1:p, j in columns
            laidOut[k, j] = ofM * _word(M[from + j, k], word)
        end
        _addTwiceRows!(high, low, rest, laidOut, X, 1:p, columns, from)
    end
    return nothing
end

# The words that an entry of a factor is the sum of, for the sums that take
# them one at a time (`_addTwiceAdjoint!`): a number in the working
# precision is its own one, one in twice it has two.
_wordCount(::Type{Float64})::Int = 1
_wordCount(::Type{Twice64})::Int = 2
@inline _word(x::Float64, ::Int)::Float64 = x
@inline _word(x::Twice64, word::Int)::Float64 = _words(x)[word]

# How many entries of a factor's adjoint are laid out at a time
# (`_addTwiceAdjoint!`): 32 kB of them, a first-level cache.
const _ADJOINT_ENTRIES = 4096

# The sums of `_addTwiceTimes!` on their three words, which a caller that
# has the words keeps apart (the merged solve's rounds, whose arrays over
# the rows are a workspace's: src/linalg/rows.jl): MX added to
# (high + low) + rest, in the pieces and on the threads above.
function _addTwiceWords!(high::Matrix{Float64}, low::Matrix{Float64},
                         rest::Matrix{Float64}, M::StridedMatrix{Float64},
                         X::StridedMatrix{Twice64})::Nothing
    size(high) == size(low) == size(rest) == (size(M, 1), size(X, 2)) &&
        size(M, 2) == size(X, 1) ||
        throw(DimensionMismatch("the sizes of a product differ"))
    n = size(M, 1)
    piece = length(M) * size(X, 2) < _TWICE_TERMS ? max(n, 1) : _TWICE_ROWS
    _forEachChunk(cld(n, piece)) do c
        _addTwiceRows!(high, low, rest, M, X, (c-1)*piece+1:min(c * piece, n))
    end
    return nothing
end

# How many rows of a product in twice the precision are taken at a time
# (`_addTwiceTimes!`): a piece of them, with its sums' three words, stays in
# a core's cache for all of its columns. And the terms from which a product
# is taken in pieces: about a millisecond of them, under which the threads
# do not pay.
const _TWICE_ROWS = 1024
const _TWICE_TERMS = 2^20

# The sums of `_addTwiceTimes!` on the rows `rows`, in their three words:
# of M's `columns` (all of them) with X's rows `from` + `columns`.
function _addTwiceRows!(high::Matrix{Float64}, low::Matrix{Float64},
                        rest::Matrix{Float64}, M::StridedMatrix{Float64},
                        X::StridedMatrix{Twice64}, rows::UnitRange{Int},
                        columns::AbstractUnitRange{Int} = axes(M, 2),
                        from::Int = 0)::Nothing
    @inbounds for c in axes(X, 2), l in columns
        t, tₗ = _words(X[from + l, c])
        @simd ivdep for k in rows
            u = M[k, l]
            q, qₗ = u * t, u * tₗ
            high[k, c], e = _twoSum(high[k, c], q)
            s, e₁ = _twoSum(low[k, c], fma(u, t, -q))
            s, e₂ = _twoSum(s, qₗ)
            low[k, c], e₃ = _twoSum(s, e)
            rest[k, c] += (e₁ + e₂) + (e₃ + fma(u, tₗ, -qₗ))
        end
    end
    return nothing
end

# a + b as it rounds, and what that leaves of it, exactly.
@inline function _twoSum(a::Float64, b::Float64)::Tuple{Float64, Float64}
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)
end

function innerProduct(::JuliaBackend, a::AbstractArray,
                      b::AbstractArray)::Number
    _checkSameSize(a, b)
    s = zero(promote_type(eltype(a), eltype(b)))
    for (x, y) in zip(a, b)
        s += conj(x) * y
    end
    return s
end

# LU with partial pivoting, in the promoted element type of A and B.
function solveLU(::JuliaBackend, A::AbstractMatrix,
                 B::AbstractVecOrMat)::AbstractVecOrMat
    _checkSquare(A)
    _checkRightHandSide(A, B)
    T = promote_type(eltype(A), eltype(B))
    return solveLU(factorLU(JuliaBackend(), eltype(A) === T ? A : Matrix{T}(A)),
                   B)
end

# At step k, swap the row with the largest entry in column k (on and below
# the diagonal) to the pivot position, then eliminate, each row's multiplier
# kept in place of the entry it removes. The pivots are the rows swapped,
# and the multipliers stay in the rows they were formed in: a solve replays
# the steps on its right-hand side (`_substitute!`).
function factorLU(::JuliaBackend, A::AbstractMatrix)::LUFactorization
    n = _checkSquare(A)
    M = copyto!(Matrix{eltype(A)}(undef, n, n), A)
    pivots = collect(1:n)
    for k in 1:n
        p = k - 1 + argmax([abs(M[i, k]) for i in k:n])
        iszero(M[p, k]) && return LUFactorization(JuliaBackend(), M, pivots, k)
        pivots[k] = p
        if p != k
            for j in k:n
                M[k, j], M[p, j] = M[p, j], M[k, j]
            end
        end
        for i in k+1:n
            factor = M[i, k] / M[k, k]
            M[i, k] = factor
            for j in k+1:n
                M[i, j] -= factor * M[k, j]
            end
        end
    end
    return LUFactorization(JuliaBackend(), M, pivots, 0)
end

function _substitute!(::JuliaBackend, F::LUFactorization,
                      X::AbstractVecOrMat)::AbstractVecOrMat
    M, n = F.factors, size(F.factors, 1)
    for k in 1:n                                     # the elimination's steps
        p = F.pivots[k]
        if p != k
            for j in 1:size(X, 2)
                X[k, j], X[p, j] = X[p, j], X[k, j]
            end
        end
        for i in k+1:n, j in 1:size(X, 2)
            X[i, j] -= M[i, k] * X[k, j]
        end
    end
    for j in 1:size(X, 2), i in n:-1:1               # back substitution
        s = X[i, j]
        for l in i+1:n
            s -= M[i, l] * X[l, j]
        end
        X[i, j] = s / M[i, i]
    end
    # A solution that is not finite is a singular system, as faer's and
    # LAPACK's substitutions say (the docstring of solveLU).
    all(isfinite, X) || throw(SingularException(0))
    return X
end

# Substitution in the promoted element type of A and B, a column of the
# right-hand side at a time, by the stored columns of the triangle in both
# cases. With T, each unknown found takes its multiples of T's column off
# those still to find; with Tᴴ, whose rows T's columns are, each unknown is
# what the ones found leave of its entry (the orders of LinearAlgebra's
# substitutions: developer notes §8, "Triangular solves").
function solveTriangular(::JuliaBackend, A::AbstractMatrix,
                         B::AbstractVecOrMat; upper::Bool = false,
                         adjoint::Bool = false,
                         unit::Bool = false)::AbstractVecOrMat
    T = promote_type(eltype(A), eltype(B))
    solution = _triangularSolution(T, A, B, unit)
    isempty(solution) && return solution
    n = size(A, 1)
    X = reshape(solution, n, :)
    # The unknowns in the order found: downward for the lower triangular of
    # T and Tᴴ, and the rows beside the diagonal in the triangle's column.
    found = upper == adjoint ? (1:1:n) : (n:-1:1)
    for c in axes(X, 2), k in found
        beside = upper ? (1:k-1) : (k+1:n)
        if adjoint
            x = X[k, c]
            for i in beside
                x -= conj(A[i, k]) * X[i, c]
            end
            X[k, c] = unit ? x : x / conj(A[k, k])
        else
            x = unit ? X[k, c] : X[k, c] / A[k, k]
            X[k, c] = x
            iszero(x) && continue
            for i in beside
                X[i, c] -= A[i, k] * x
            end
        end
    end
    return solution
end

# The substitution on the identity's columns, whose zeros it passes over.
_unitLowerInverse(::JuliaBackend, L::AbstractMatrix)::Matrix =
    solveTriangular(JuliaBackend(), L, Matrix{eltype(L)}(I, size(L)...);
                    unit = true)

# Cholesky A = LLᴴ from the lower triangle, then forward and back
# substitution.
function choleskySolve(::JuliaBackend, A::AbstractMatrix,
                       B::AbstractVecOrMat)::AbstractVecOrMat
    n = _checkSquare(A)
    _checkRightHandSide(A, B)
    T = promote_type(eltype(A), eltype(B))
    L, failed = _choleskyLower(T, A)
    failed == 0 || throw(PosDefException(failed))
    X = Array{T}(B)
    for j in 1:size(X, 2)
        for i in 1:n                                 # L y = b
            s = X[i, j]
            for l in 1:i-1
                s -= L[i, l] * X[l, j]
            end
            X[i, j] = s / L[i, i]
        end
        for i in n:-1:1                              # Lᴴ x = y
            s = X[i, j]
            for l in i+1:n
                s -= conj(L[l, i]) * X[l, j]
            end
            X[i, j] = s / conj(L[i, i])
        end
    end
    return X
end

function factorCholesky(::JuliaBackend, A::AbstractMatrix;
                        upper::Bool = false)::Tuple{Matrix, Bool}
    _checkSquare(A)
    L, failed = _choleskyLower(eltype(A), A)
    return _choleskyFactor(L, upper), failed == 0 && all(isfinite, L)
end

# The lower Cholesky factor of A (its lower triangle read) in the element
# type T, column by column, and the first column whose pivot is not
# positive, 0 for none: the columns before that one are the factor's, the
# others zero.
function _choleskyLower(::Type{T}, A::AbstractMatrix
                        )::Tuple{Matrix{T}, Int} where {T}
    n = size(A, 1)
    L = zeros(T, n, n)
    for j in 1:n
        d = real(A[j, j])
        for l in 1:j-1
            d -= abs2(L[j, l])
        end
        d > 0 || return L, j
        L[j, j] = sqrt(d)
        for i in j+1:n
            s = T(A[i, j])
            for l in 1:j-1
                s -= L[i, l] * conj(L[j, l])
            end
            L[i, j] = s / L[j, j]
        end
    end
    return L, 0
end

# Householder's reflections Hⱼ = I − 2vⱼvⱼᴴ, one a column: Hₖ ⋯ H₁A = R, and
# Q is H₁ ⋯ Hₖ on the identity's columns. vⱼ is the column's part from its
# diagonal entry down with its length added to that entry, along the
# entry's phase, so that nothing cancels.
function columnQR(::JuliaBackend, A::AbstractMatrix; full::Bool = false
                  )::Tuple{Matrix, Matrix}
    T, (m, n) = eltype(A), size(A)
    k = min(m, n)
    R = Matrix{T}(A)
    reflectors = Vector{Vector{T}}(undef, k)
    for j in 1:k
        v = R[j:m, j]
        length² = real(sum(abs2, v))
        if iszero(length²)                    # nothing to reflect
            reflectors[j] = v
            continue
        end
        phase = iszero(v[1]) ? one(T) : v[1] / abs(v[1])
        v[1] += phase * sqrt(length²)
        v ./= sqrt(real(sum(abs2, v)))
        reflectors[j] = v
        block = view(R, j:m, j:n)
        block .-= 2 .* v .* (v' * block)
        view(R, j+1:m, j) .= 0
    end
    Q = Matrix{T}(I, m, full ? m : k)
    for j in k:-1:1
        v = reflectors[j]
        block = view(Q, j:m, :)
        block .-= 2 .* v .* (v' * block)
    end
    return _qrFactors(Q, R[1:k, :])
end

"""
    hermitianEigen(::JuliaBackend, A; maxSweeps = 100)

Cyclic Jacobi method for a Hermitian matrix (lower triangle read).

Each rotation zeroes one off-diagonal pair (p, q). The pair's phase
`e = cis(angle(a_pq))` is removed first, which reduces the 2 × 2 block to a
real symmetric one; that block is diagonalized by the rotation with
`t = tan θ` the smaller root of `t² + 2τt − 1 = 0`,
`τ = (a_qq − a_pp) / (2|a_pq|)`. The combined unitary is
`J = [c s; −s·ē c·ē]` on coordinates (p, q).

A pair is skipped when it is negligible relative to its diagonal,
`|a_pq| ≤ eps · √|a_pp a_qq|` (Demmel and Veselić's criterion, which keeps
small eigenvalues accurate relative to their own size), or when it is so
small that rotating on it would only add rounding error. The phase is
computed with `cis(angle(·))` so that it has unit modulus even for subnormal
entries. Sweeps stop when one makes no rotation, or after `maxSweeps`.
"""
function hermitianEigen(::JuliaBackend, A::AbstractMatrix;
                        maxSweeps::Integer = 100)::Tuple{Vector, Matrix}
    n = _checkSquare(A)
    H = _hermitianFromLower(A)
    V = Matrix{eltype(H)}(I, n, n)
    _jacobi!(H, V, maxSweeps)
    values = [real(H[i, i]) for i in 1:n]
    order = sortperm(values)
    return values[order], V[:, order]
end

# The eigenvalues alone: the same sweeps without accumulating V, so that
# they are `hermitianEigen`'s bit for bit.
function hermitianEigenvalues(::JuliaBackend, A::AbstractMatrix;
                              maxSweeps::Integer = 100)::Vector
    n = _checkSquare(A)
    H = _hermitianFromLower(A)
    _jacobi!(H, nothing, maxSweeps)
    return sort!([real(H[i, i]) for i in 1:n])
end

# The eigenvalues alone, with the rotations that gave them: for a caller
# that needs the eigenvectors of some of its matrices only, and learns which
# from the eigenvalues. The vectors are the rotations' product
# (`_accumulatedVectors`), `hermitianEigen`'s bit for bit, at the cost that
# they add to the sweeps and without a second run of them.
function _recordedEigenvalues(A::AbstractMatrix; maxSweeps::Integer = 100
                              )::Tuple{Vector, _JacobiRotations}
    n = _checkSquare(A)
    H = _hermitianFromLower(A)
    T = eltype(H)
    rotations = _JacobiRotations(real(T)[], Tuple{Int, Int}[],
                                 NTuple{4, T}[])
    _jacobi!(H, nothing, maxSweeps, rotations)
    append!(rotations.values, (real(H[i, i]) for i in 1:n))
    return sort(rotations.values), rotations
end

# The eigenvectors that recorded rotations accumulate, in the order of the
# sorted eigenvalues: each rotation on the columns (p, q) of the identity,
# in the sweeps' order and with their operations.
function _accumulatedVectors(rotations::_JacobiRotations{T}
                             )::Matrix{T} where {T}
    n = length(rotations.values)
    V = Matrix{T}(I, n, n)
    for ((p, q), (J11, J12, J21, J22)) in
            zip(rotations.pairs, rotations.entries)
        for k in 1:n
            vp, vq = V[k, p], V[k, q]
            V[k, p], V[k, q] = vp * J11 + vq * J21, vp * J12 + vq * J22
        end
    end
    return V[:, sortperm(rotations.values)]
end

# The cyclic Jacobi sweeps of `hermitianEigen` (its docstring) on H in place,
# with the rotations accumulated into V unless V is nothing, and recorded in
# `rotations` where given, until a sweep makes no rotation.
function _jacobi!(H::AbstractMatrix, V::Union{Nothing, AbstractMatrix},
                  maxSweeps::Integer,
                  rotations::Union{Nothing, _JacobiRotations} = nothing
                  )::Nothing
    n = size(H, 1)
    T = eltype(H)
    RealT = real(T)
    tiny = floatmin(RealT) / eps(RealT)       # below this, a rotation is noise
    converged = false
    for sweep in 1:maxSweeps
        rotated = false
        for p in 1:n-1, q in p+1:n
            magnitude = abs(H[p, q])
            # √(|a_pp||a_qq|), from the factors where the product overflows
            # (an infinite threshold would skip every pair).
            diagonals = abs(real(H[p, p])) * abs(real(H[q, q]))
            scale = isfinite(diagonals) ? sqrt(diagonals) :
                    sqrt(abs(real(H[p, p]))) * sqrt(abs(real(H[q, q])))
            if magnitude <= eps(RealT) * scale || magnitude < tiny
                continue
            end
            rotated = true
            e = _unitPhase(H[p, q])                  # ±1 when real
            τ = (real(H[q, q]) - real(H[p, p])) / (2 * magnitude)
            t = abs(τ) > inv(sqrt(eps(RealT))) ? inv(2τ) :
                (τ >= 0 ? one(RealT) : -one(RealT)) /
                (abs(τ) + sqrt(1 + τ^2))
            c = inv(sqrt(1 + t^2))
            s = t * c
            J11, J12, J21, J22 = T(c), T(s), -s * conj(e), c * conj(e)
            if rotations !== nothing
                push!(rotations.pairs, (p, q))
                push!(rotations.entries, (J11, J12, J21, J22))
            end
            for k in 1:n                             # columns p, q of H and V
                hp, hq = H[k, p], H[k, q]
                H[k, p], H[k, q] = hp * J11 + hq * J21, hp * J12 + hq * J22
                V === nothing && continue
                vp, vq = V[k, p], V[k, q]
                V[k, p], V[k, q] = vp * J11 + vq * J21, vp * J12 + vq * J22
            end
            for k in 1:n                             # rows p, q of H
                hp, hq = H[p, k], H[q, k]
                H[p, k], H[q, k] = conj(J11) * hp + conj(J21) * hq,
                                   conj(J12) * hp + conj(J22) * hq
            end
            H[p, q] = H[q, p] = zero(T)
            H[p, p], H[q, q] = real(H[p, p]), real(H[q, q])
        end
        if !rotated
            converged = true
            break
        end
    end
    converged || error(
        "the Jacobi eigenvalue method did not converge in $maxSweeps sweeps")
    return nothing
end

# One-sided Jacobi (Hestenes 1958): the columns of A, or those of Aᴴ where
# A has more columns than rows, rotated in pairs until they are orthogonal
# to the type's resolution relative to their norms (`_hyperbolicJacobi!`
# with equal signs, the rotations accumulated). The columns' norms are then
# the singular values and their directions the vectors of that side; a
# column that is zero gets a unit vector made orthogonal to the others.
function singularDecomposition(::JuliaBackend, A::AbstractMatrix;
                               maxSweeps::Integer = 100
                               )::Tuple{Matrix, Vector, Matrix}
    if size(A, 1) < size(A, 2)
        V, σ, U = singularDecomposition(JuliaBackend(), Matrix(A'); maxSweeps)
        return U, σ, V
    end
    G = Matrix(A)
    V = Matrix{eltype(G)}(I, size(G, 2), size(G, 2))
    σ = _rotatedNorms!(G, V, maxSweeps)
    order = sortperm(σ; rev = true)
    σ, U, V = σ[order], G[:, order], V[:, order]
    for (j, norm) in enumerate(σ)
        iszero(norm) || (view(U, :, j) ./= norm)
    end
    # The zero columns come last: each takes the unit vector that the
    # columns before it leave most of.
    for j in findall(iszero, σ)
        Q = U[:, 1:j-1]
        left = 1 .- vec(sum(abs2, Q; dims = 2))
        e = zeros(eltype(U), size(U, 1), 1)
        e[argmax(left)] = 1
        e = _projectOut(e, Q)
        view(U, :, j) .= e ./ sqrt(real(sum(abs2, e)))
    end
    return U, σ, V
end

# The singular values alone: the same rotations without their product, so
# that they are `singularDecomposition`'s bit for bit.
function singularValues(::JuliaBackend, A::AbstractMatrix;
                        maxSweeps::Integer = 100)::Vector
    G = size(A, 1) < size(A, 2) ? Matrix(A') : Matrix(A)
    return sort!(_rotatedNorms!(G, nothing, maxSweeps); rev = true)
end

# The norms of G's columns once they are rotated to be orthogonal, in place,
# with the rotations' product in V where one is given.
function _rotatedNorms!(G::Matrix, V::Union{Nothing, Matrix},
                        maxSweeps::Integer)::Vector
    p = size(G, 2)
    swept = _hyperbolicJacobi!(G, ones(Int, p); sweeps = maxSweeps, V)
    (swept < maxSweeps || p <= 1) || error(
        "the Jacobi singular value method did not converge in " *
        "$maxSweeps sweeps")
    return [sqrt(real(sum(abs2, view(G, :, j)))) for j in 1:p]
end

# Bunch–Kaufman with partial pivoting (Bunch and Kaufman 1977), eliminating
# in place on a full copy of the Hermitian matrix that the lower triangle of
# A describes (`_bunchKaufman`); the inertia reads B alone. At step k,
# with γ = maxᵢ₍ᵢ>ₖ₎ |aᵢₖ| attained at row r, γᵣ the largest |aᵣⱼ| off the
# diagonal of row r in the active part, and α = (1 + √17)/8, the pivot is
#   - aₖₖ (1 × 1) if |aₖₖ| ≥ αγ, or if |aₖₖ|γᵣ ≥ αγ²;
#   - aᵣᵣ (1 × 1, k and r swapped) if |aᵣᵣ| ≥ αγᵣ;
#   - [aₖₖ aₖᵣ; aᵣₖ aᵣᵣ] (2 × 2, k + 1 and r swapped) otherwise,
# which bounds the growth of the entries per step; a 2 × 2 pivot has
# determinant below −(1 − α²)γ², so one eigenvalue of each sign. Each step
# forms the lower triangle of the Schur complement and mirrors it, so that
# the active part stays exactly Hermitian (developer notes §8).
hermitianInertia(::JuliaBackend, A::AbstractMatrix)::NTuple{3, Int} =
    _blockInertia(_bunchKaufmanBlocks(A)...)

# The same elimination with its factors (developer notes §6, "Certified
# counts"): a swap exchanges whole rows and columns, the multipliers already
# formed included, so the factors are those of PAPᵀ = LBLᴴ for the product
# of the swaps in their order, `order` (A[order, order] = LBLᴴ); L's columns
# are the multipliers below the diagonal, a 1 × 1 pivot's divided by it
# after the elimination: the quotients that its step took as multipliers.
function _factorLBLt(::JuliaBackend, A::AbstractMatrix)::_LBLtFactors
    H, d, s, order = _bunchKaufman(A)
    n = length(d)
    L = zeros(eltype(H), n, n)
    k = 1
    while k <= n
        step = k < n && !iszero(s[k]) ? 2 : 1
        for j in k:k+step-1
            L[j, j] = 1
            for i in k+step:n            # (a zero pivot has a zero column)
                L[i, j] = step == 2 ? H[i, j] :
                          iszero(d[k]) ? zero(eltype(L)) : H[i, j] / d[k]
            end
        end
        k += step
    end
    return _LBLtFactors(L, d, s, order, _blockInertia(d, s))
end

# B's diagonal d and subdiagonal s (nonzero at the first row of each 2 × 2
# block) of the elimination above, for the inertia and the tests.
_bunchKaufmanBlocks(A::AbstractMatrix)::Tuple{Vector, Vector} =
    _bunchKaufman(A)[2:3]

# The elimination: the matrix it leaves (a 1 × 1 pivot's column below it the
# Schur complement's, a 2 × 2 pivot's its multipliers), d, s, and the
# product of the swaps, `order`. A step works on the rows that its pivot
# reaches, those with an entry below it that is not zero: the others have
# zero multipliers, and their rows and columns of the Schur complement stay
# as they are. So a matrix of separate blocks costs the sum of its blocks'
# eliminations, where taking every row costs the cube of its order.
function _bunchKaufman(A::AbstractMatrix)::Tuple{Matrix, Vector, Vector,
                                                  Vector{Int}}
    n = _checkSquare(A)
    H = _hermitianFromLower(A)
    T, RealT = eltype(H), real(eltype(H))
    α = _bunchKaufmanα(RealT)
    d, s = zeros(RealT, n), zeros(T, n)      # the diagonal and subdiagonal of B
    order = collect(1:n)
    reached = Int[]                          # a step's rows, ascending
    swap!(i, j)::Nothing = (_swapRowsColumns!(H, i, j);
                            (order[i], order[j]) = (order[j], order[i]);
                            nothing)
    k = 1
    while k <= n
        γ, r = zero(RealT), k
        for i in k+1:n
            abs(H[i, k]) > γ && ((γ, r) = (abs(H[i, k]), i))
        end
        step = 1
        if abs(real(H[k, k])) < α * γ
            γᵣ = maximum(j -> j == r ? zero(RealT) : abs(H[r, j]), k:n)
            if abs(real(H[k, k])) * γᵣ < α * γ^2
                abs(real(H[r, r])) >= α * γᵣ ? swap!(k, r) :
                                                (swap!(k + 1, r); step = 2)
            end
        end
        empty!(reached)
        for i in k+step:n
            (iszero(H[i, k]) && (step == 1 || iszero(H[i, k+1]))) ||
                push!(reached, i)
        end
        if step == 1           # a 1 × 1 pivot p: Hᵢⱼ −= Hᵢₖ conj(lⱼ)
            p = d[k] = real(H[k, k])
            iszero(p) && empty!(reached)     # (a zero pivot has a zero column)
            for (at, j) in enumerate(reached)
                # The multiplier lⱼ = Hⱼₖ/p, conjugated: one division a
                # column, and the quotient that L holds (`_factorLBLt`), so
                # that the Schur complement is formed with the factor that
                # its certificate reads.
                l = conj(H[j, k]) / p
                for i in view(reached, at:length(reached))
                    H[i, j] -= H[i, k] * l
                end
            end
        else                   # a 2 × 2 pivot P = [a conj(b); b c]
            a, c, b = real(H[k, k]), real(H[k+1, k+1]), H[k+1, k]
            d[k], d[k+1], s[k] = a, c, b
            det = a * c - abs2(b)
            # The multipliers [lᵢ₁ lᵢ₂] = [Hᵢₖ Hᵢ,ₖ₊₁] P⁻¹.
            for i in reached
                w₁, w₂ = H[i, k], H[i, k+1]
                H[i, k], H[i, k+1] = (w₁ * c - w₂ * b) / det,
                                     (w₂ * a - w₁ * conj(b)) / det
            end
            # Hᵢⱼ −= lᵢ₁ conj(Hⱼₖ) + lᵢ₂ conj(Hⱼ,ₖ₊₁), the conjugates of
            # the columns before the multipliers replaced them, which rows k
            # and k + 1 hold.
            for (at, j) in enumerate(reached)
                for i in view(reached, at:length(reached))
                    H[i, j] -= H[i, k] * H[k, j] + H[i, k+1] * H[k+1, j]
                end
            end
        end
        # The Schur complement's upper triangle, the mirror of the lower one
        # where the step changed it, which the next pivot's search and a
        # 2 × 2 pivot's update read. (The triangles were updated apart until
        # 2026-12-13, and a 2 × 2 pivot's two updates are not conjugates of
        # each other bit for bit, so they drifted apart, by 10⁴ε at n = 150.)
        for (at, j) in enumerate(reached)
            H[j, j] = real(H[j, j])
            for i in view(reached, at+1:length(reached))
                H[j, i] = conj(H[i, j])
            end
        end
        k += step
    end
    return H, d, s, order
end

# =============================================================================
# Helpers
# =============================================================================

# Swap rows and columns i and j of a matrix in full storage.
function _swapRowsColumns!(H, i, j)::AbstractMatrix
    i == j && return H
    for col in axes(H, 2)
        H[i, col], H[j, col] = H[j, col], H[i, col]
    end
    for row in axes(H, 1)
        H[row, i], H[row, j] = H[row, j], H[row, i]
    end
    return H
end
