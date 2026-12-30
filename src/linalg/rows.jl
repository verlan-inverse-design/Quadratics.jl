# The arrays over the rows are the quadratic's own kind, a host Array or a
# device's: the columns and their factor Q_E, the right-hand sides and the
# solutions, and the guard's vectors (the diagonal as given and as raised,
# the leverages, what each row is amplified by). Everything of the columns'
# order is on the host, in the wide type where the solve needs it, and so
# are the few rows that the guard reads or raises, which are gathered
# (`_entriesAt`, `_gatheredRows`) and written back (`_writeEntries!`). The package's
# helpers carry between the two: `_movedTo` (an array where another is,
# itself where it is there already), `_onHost`, `_indexSet` (host indices
# for a gather or a scatter there), `_deviceRow`.

# AB for arrays over the rows. On the host it is LinearAlgebra's product,
# by which every record of this folder was made; on a device the package's
# (`multiply`: the device's product, and column by column where cuBLAS
# takes a thin right factor slowly, with the two factors of a Gram matrix
# kept apart from cuBLAS's slow symmetric update).
_rowsProduct(A::AbstractVecOrMat, B::AbstractVecOrMat)::AbstractVecOrMat =
    _isOnDevice(A) || _isOnDevice(B) ? multiply(A, B) : A * B

# The rows `rows` of a matrix over the rows, on the host.
_gatheredRows(X::AbstractMatrix, rows::AbstractVector{Int})::Matrix =
    _onHost(X[_indexSet(X, rows), :])

# The entries `rows` of a vector over the rows, on the host; values written
# at them; and the rows at which a mask over the rows holds, on the host.
_entriesAt(v::AbstractVector, rows::AbstractVector{Int})::Vector =
    _isOnDevice(v) ? _onHost(v[_indexSet(v, rows)]) : v[rows]
function _writeEntries!(v::AbstractVector, rows::AbstractVector{Int},
                     values)::AbstractVector
    isempty(rows) && return v
    if _isOnDevice(v)
        v[_indexSet(v, rows)] =
            values isa AbstractVector ? _movedTo(v, values) :
            _movedTo(v, fill(convert(eltype(v), values), length(rows)))
    else
        v[rows] .= values
    end
    return v
end
_hostIndices(mask::AbstractVector{Bool})::Vector{Int} =
    _isOnDevice(mask) ? Vector{Int}(_onHost(findall(mask))) : findall(mask)

# M with its columns scaled by the host vector v.
_scaledColumns(M::AbstractMatrix, v::AbstractVector)::AbstractMatrix =
    M isa Array ? M .* transpose(v) : M .* _deviceRow(M, v)

# Columns on the rows `rows` of n as columns on every row, zeros elsewhere;
# the columns themselves where their rows are all of them.
function _onAllRows(columns::AbstractMatrix{T}, rows::Vector{Int}, n::Int
                   )::AbstractMatrix{T} where {T}
    rows == 1:n && return columns
    U = fill!(similar(columns, T, n, size(columns, 2)), 0)
    U[_indexSet(U, rows), :] = columns
    return U
end

# The rows `rows` of a matrix over the rows set to the host matrix M.
function _writeRows!(B::AbstractMatrix, rows::Vector{Int},
                  M::Matrix)::AbstractMatrix
    if _isOnDevice(B)
        B[_indexSet(B, rows), :] = _movedTo(B, M)
    else
        B[rows, :] .= M
    end
    return B
end

# B M⁻¹ for B over the rows and a small Hermitian M on the host: the
# host's solve there, and on a device the product with M's inverse.
_rightDivided(B::AbstractMatrix, M::Hermitian)::AbstractMatrix =
    _isOnDevice(B) ? _rowsProduct(B, _movedTo(B, Matrix(inv(M)))) : B / M

# X R⁻¹ for R upper triangular m × m (host): LAPACK's triangular solve on
# the host; elsewhere the same substitution by blocks of columns: a block
# less the multiples of the columns before it, one product of the device's,
# then column by column within it, each a thin product with the block's
# columns before it. Each entry of the result is still its column's entry
# less a sum of products, divided by the diagonal's, so that a row is
# backward stable as by any order of the substitution (Higham, Lemma 8.4
# and Theorem 8.5: the bound that `_certifiedPointCount` of
# experimental/mergedFactor reads); a block's own part by its inverse, or
# the whole by R's, would be faster still and has no such bound. On an RTX
# 3090 Ti, against a column at a time over all the columns before it: 32 ms
# for 47 at 10⁶ rows of 100 columns in Float64, and 8.8 ms for 24 in
# Float32, where the device's products are fast and the thin ones are not
# (experimental/mergedFactor/results/device-kernels.txt). The blocks are of
# 32 columns in double precision and 16 in single, by those timings.
function _rightSolve(X::AbstractMatrix, R::AbstractMatrix)::AbstractMatrix
    X isa Array && return X / UpperTriangular(R)
    Q = copy(X)
    Rd = _onDeviceOf(X, R)
    m = size(X, 2)
    block = sizeof(real(eltype(X))) >= 8 ? 32 : 16
    for start in 1:block:m
        J = start:min(start + block - 1, m)
        start > 1 && multiply!(view(Q, :, J), view(Q, :, 1:start-1),
                                    view(Rd, 1:start-1, J), -1, true)
        for j in J
            column = view(Q, :, j)
            j > start && multiply!(column, view(Q, :, start:j-1),
                                        view(Rd, start:j-1, j), -1, true)
            column ./= R[j, j]
        end
    end
    return Q
end

# The powers of two that bring X's columns to norms in [1/2, 1) (exact
# scalings: they change no rounding), on the host.
function _columnUnits(X::AbstractMatrix)::Vector
    ν = _onHost(sqrt.(vec(sum(abs2, X; dims = 1))))
    return [iszero(v) ? one(v) : ldexp(one(v), -exponent(v) - 1) for v in ν]
end

# QᴴD⁻¹Q on the host, for Q and the diagonal d over the rows (`roots`: its
# square roots). On the host the Gram matrix of D^(-1/2)Q, by which every
# record of this folder was made. On a device Qᴴ(D⁻¹Q), a product of two
# arrays: the Gram matrix of one array is a slow symmetric update there, or
# a product with a copy of it (the package's `_apartFrom`); on an RTX 3090
# Ti the product without the copy is 4 % to 29 % the shorter (4.2 to 3.3 ms
# at 10⁶ rows of 100 columns in Float32; results/device-kernels.txt).
(_weightedColumnsGram(Q::AbstractMatrix{T}, d::AbstractVector, roots::AbstractVector
              )::Matrix{T}) where {T} =
    _isOnDevice(Q) ? _onHost(_rowsProduct(Q', Q ./ d)) :
                  (scaled = Q ./ roots; scaled' * scaled)

# MX in the wide type for M in the working precision, by the package's
# products of the two (`_addTimes!`: for Float64 its kernel of three-word
# sums).
function _wideTimes(M::Matrix{T}, X::AbstractVecOrMat{TW}
                   )::Matrix{TW} where {T, TW}
    Y = zeros(TW, size(M, 1), size(X, 2))
    isempty(M) && return Y
    _addTimes!(Y, M, Matrix(reshape(X, size(X, 1), :)))
    return Y
end

# The two products of a round over the rows in the wide type, for a matrix
# M over the rows in the working precision. On the host the package's
# kernel (`_wideTimes`), with M's adjoint laid out for the second (`Mt`). On
# a device each is a pass in that type's own arithmetic, which runs in a
# device's kernels as it does on the host (the package's double words for
# Float64, Float64 for Float32, their complex numbers). A row's sum of
# products is one kernel, a row a thread. The columns' sums are, for a
# wide type that the device has (Float64), one reduction of their terms'
# broadcast (the package's `_columnSums`, which forms no array of the
# terms); for double words, sums over runs of `_WIDE_RUN` rows, a thread a run
# and a column, and the runs' sums the same way, level after level, since
# a device's own reduction takes each of those sums far slower than a
# kernel's thread does (63 ms for 11 at 10⁶ rows of 100 columns on an RTX
# 3090 Ti, where the rows' kernel takes 11; results/device-kernels.txt).
const _WIDE_RUN = 16

# Mc over the rows, for c on the host.
function _timesWide(M::AbstractMatrix{T}, c::AbstractVector{TW}
                   )::AbstractVector{TW} where {T, TW}
    _isOnDevice(M) || return vec(_wideTimes(M, c))
    rows = similar(M, TW, size(M, 1))
    isempty(c) && return fill!(rows, 0)
    rows .= _rowTimes.(Ref(M), Ref(_movedTo(M, c)), axes(M, 1))
    return rows
end
@inline function _rowTimes(M, c, i::Integer)
    total = zero(eltype(c))
    @inbounds for j in eachindex(c)
        total += M[i, j] * c[j]
    end
    return total
end

# Mᴴx on the host, for x over the rows in the working precision or the wide
# type.
function _adjointWide(M::AbstractMatrix{T}, Mt::Union{Nothing, Matrix{T}},
                     x::AbstractVector, ::Type{TW})::Vector{TW} where {T, TW}
    _isOnDevice(M) || return vec(_wideTimes(Mt, TW.(x)))
    isempty(M) && return zeros(TW, size(M, 2))
    term = _WideTerm{TW}()
    real(TW) <: Base.IEEEFloat &&
        return vec(_onHost(_columnSums(term, M, x)))
    sums = similar(M, TW, cld(size(M, 1), _WIDE_RUN), size(M, 2))
    sums .= _runSum.(Ref(term), Ref(M), Ref(x), axes(sums, 1),
                    transpose(axes(sums, 2)))
    while size(sums, 1) > 1
        next = similar(M, TW, cld(size(sums, 1), _WIDE_RUN), size(M, 2))
        next .= _runSum.(Ref(sums), axes(next, 1), transpose(axes(next, 2)))
        sums = next
    end
    return vec(_onHost(sums))
end

@inline (::_WideTerm{TW})(u, x) where {TW} = TW(conj(u)) * x

# The sum of term(M[i, j], x[i]) over the rows i of a run, and of M[i, j]
# itself.
@inline function _runSum(term, M, x, run::Integer, j::Integer)
    first = (run - 1) * _WIDE_RUN + 1
    @inbounds total = term(M[first, j], x[first])
    @inbounds for i in first+1:min(run * _WIDE_RUN, size(M, 1))
        total += term(M[i, j], x[i])
    end
    return total
end
@inline function _runSum(M, run::Integer, j::Integer)
    first = (run - 1) * _WIDE_RUN + 1
    @inbounds total = M[first, j]
    @inbounds for i in first+1:min(run * _WIDE_RUN, size(M, 1))
        total += M[i, j]
    end
    return total
end
