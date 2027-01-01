# Arrays over the rows of a quadratic, on the host or a device, for the
# merged solve (src/solve/merged/): what is over the rows is the
# quadratic's own kind of array, a host Array or a device's (the columns and
# their factor Q_E, the right-hand sides and the solutions, the guard's
# vectors), and stays where it is; everything of the columns' order is on
# the host, in the wide type where the solve needs it, and so are the few
# rows that the guard reads or raises, which are gathered (`_entriesAt`,
# `_gatheredRows`) and written back (`_writeEntries!`, `_writeRows!`).
# Here: those gathers and scatters, the triangular solve over the rows
# (`_rightSolve`), the Gram matrix of a point (`_weightedColumnsGram`), and
# the products of a round in the wide type (`_timesWide`, `_adjointWide`,
# `_lessTimes!`), with the arrays over the rows that a solve's rounds keep
# in its workspace (`_roundArrays`).
# They stand on the helpers of device.jl (`_movedTo`, `_onHost`,
# `_indexSet`, `_deviceRow`) and on the interface's products.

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

# B M⁻¹ for B over the rows and a small Hermitian M on the host: on the
# host by M's LU factorization, (M⁻¹Bᴴ)ᴴ, and on a device the product with
# M's inverse. Not finite where M is singular.
function _rightDivided(B::AbstractMatrix, M::Matrix)::AbstractMatrix
    F = factorLU(M)
    _isOnDevice(B) ||
        return Matrix(_luSolution(F, Matrix(B'))')
    inverse = _luSolution(F, Matrix{eltype(M)}(I, size(M)...))
    return multiply(B, _movedTo(B, inverse))
end

# X R⁻¹ for X over the rows and R upper triangular, m × m, on the host: the
# substitution by blocks of columns, on the host as on a device. A block
# less the multiples of the columns before it is one product of the
# interface's; then column by column within it, each a thin product with
# the block's columns before it. Each entry of the result is still its
# column's entry less a sum of products, divided by the diagonal's, so
# that a row is backward stable as by any order of the substitution
# (Higham, Accuracy and Stability, Lemma 8.4 and Theorem 8.5: the bound
# that the count's certificate reads, `_countModel`); a block's
# own part by its inverse, or the whole by R's, would be faster still and
# has no such bound. On an RTX 3090 Ti, against a column at a time over
# all the columns before it: 32 ms for 47 at 10⁶ rows of 100 columns in
# Float64, and 8.8 ms for 24 in Float32, where the device's products are
# fast and the thin ones are not (developer notes §6, "The merged solve",
# *On a device*). The blocks are of 32 columns in double precision and 16
# in single, by those timings.
function _rightSolve(X::AbstractMatrix, R::AbstractMatrix)::AbstractMatrix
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
_columnUnits(X::AbstractMatrix)::Vector =
    inv.(2 .* _powerOfTwo.(_columnNorms(X)))

# QᴴD⁻¹Q on the host, for Q and the diagonal d over the rows (`roots`: its
# square roots). On the host the Gram matrix of D^(-1/2)Q. On a device
# Qᴴ(D⁻¹Q), a product of two arrays: the Gram matrix of one array is a slow
# symmetric update there, or a product with a copy of it (`_apartFrom`); on
# an RTX 3090 Ti the product without the copy is 4 % to 29 % the shorter
# (4.2 to 3.3 ms at 10⁶ rows of 100 columns in Float32).
(_weightedColumnsGram(Q::AbstractMatrix{T}, d::AbstractVector,
                      roots::AbstractVector)::Matrix{T}) where {T} =
    _isOnDevice(Q) ? _onHost(multiply(Q', Q ./ d)) :
                     (scaled = Q ./ roots; multiply(scaled', scaled))

# MX in the wide type for M in the working precision, by the package's
# products of the two (`_addTimes!`: for Float64 its kernel of three-word
# sums).
function _wideTimes(M::Matrix{T}, X::AbstractVecOrMat{TW}
                    )::Matrix{TW} where {T, TW}
    Y = zeros(TW, size(M, 1), size(X, 2))
    isempty(M) && return Y
    # (An array's columns as a matrix share its memory: no copy of them.)
    columns = reshape(X, size(X, 1), :)
    _addTimes!(Y, M, columns isa Matrix{TW} ? columns : Matrix(columns))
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
# terms); for double words, sums over runs of `_WIDE_RUN` rows, a thread a
# run and a column, and the runs' sums the same way, level after level,
# since a device's own reduction takes each of those sums far slower than
# a kernel's thread does (63 ms for 11 at 10⁶ rows of 100 columns on an RTX
# 3090 Ti, where the rows' kernel takes 11).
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
@inline function _rowTimes(M, c, i::Integer)::Number
    total = zero(eltype(c))
    @inbounds for j in eachindex(c)
        total += M[i, j] * c[j]
    end
    return total
end

# The arrays over the rows that a point's solve and its rounds work in,
# kept in the solve's workspace and looked up once a solve: of the working
# precision T and the wide type TW, where `like` is, an array over the rows.
# What they hold is the last use's. (A fresh array of the rows' size costs
# more than the arithmetic that fills it, and a solve's rounds asked for a
# hundred of them: src/workspace.jl.) In the working precision: `scaled`,
# `coarse`, `rounded` and `remainder` (a right-hand side over its diagonal,
# errors rounded, an iterate of the wide type rounded for its length, the
# errors' part off the columns), `iterate` and `moved` (a round's solution
# and the one moved by its correction, which change places where a round
# is kept), and `answers`, two corrections (a kind's own and, beside it,
# the first of the kind that follows: `_refinedRounds`). In the wide type:
# `errors`, and `wide`, `wideMoved` and `wideAt` (the stored rounds'
# solution, the one moved, and a solution of the working precision
# brought to the type). `sizes`: three real columns. On the host, where
# the wide products are the package's: a column of the wide type for a
# vector of the working precision (`column`, and `side` for a right-hand
# side), the stored errors' (`stored`), and in double precision the three
# words of a product (`words`); nothing on a device. Without `rounds`, the
# two that a solve alone works in.
function _roundArrays(workspace::Workspace, like::AbstractVecOrMat{T},
                      ::Type{TW}; rounds::Bool = true
                      )::NamedTuple where {T, TW}
    n = size(like, 1)
    (over(role::Symbol, ::Type{S}, columns::Integer...)::AbstractArray{S}
     ) where {S} =
        _scratch(workspace, (:merged, role), like, S, n, columns...)
    rounds || return (; scaled = over(:scaled, T),
                      answers = (over(:answer, T),))
    host = !_isOnDevice(like)
    hosted(role::Symbol)::Union{Nothing, Matrix{TW}} =
        host ? over(role, TW, 1) : nothing
    return (; scaled = over(:scaled, T), coarse = over(:coarse, T),
            rounded = over(:rounded, T), remainder = over(:remainder, T),
            iterate = over(:iterate, T), moved = over(:moved, T),
            answers = (over(:answer, T), over(:other, T)),
            errors = over(:errors, TW), wide = over(:wide, TW),
            wideMoved = over(:wideMoved, TW), wideAt = over(:wideAt, TW),
            sizes = over(:sizes, real(T), 3), column = hosted(:column),
            side = hosted(:side), stored = hosted(:stored),
            words = host && T === Float64 ?
                    (over(:high, Float64, 1), over(:low, Float64, 1),
                     over(:rest, Float64, 1)) : nothing)
end

# r − Mc over the rows, into r: for r over the rows and c on the host, both
# in the wide type (a round's remainder off its columns). In double
# precision on the host, with `words` (three columns over the rows,
# `_roundArrays`), the product's three words stay apart in them
# (`_addTwiceWords!`), and their sum and the difference are one pass over
# the rows: each entry is that of `r .- _timesWide(M, c)` to the bit, with
# no array of the wide type made for the product.
function _lessTimes!(r::AbstractVector{TW}, M::AbstractMatrix{T},
                     c::AbstractVector{TW}, words = nothing
                     )::AbstractVector{TW} where {T, TW}
    r .= r .- _timesWide(M, c)
    return r
end
function _lessTimes!(r::Vector{Twice64}, M::Matrix{Float64},
                     c::Vector{Twice64}, words::NTuple{3, Matrix{Float64}}
                     )::Vector{Twice64}
    high, low, rest = words
    fill!(high, 0)
    fill!(low, 0)
    fill!(rest, 0)
    _addTwiceWords!(high, low, rest, M, reshape(c, :, 1))
    r .= r .- ((Twice64.(view(high, :, 1)) .+ view(low, :, 1)) .+
               view(rest, :, 1))
    return r
end

# x over the rows on the host as one column in the wide type, for the
# package's products: its own memory where it is of that type, and else
# converted, into `column` where there is one.
function _wideColumn(x::AbstractVector, ::Type{TW},
                     column::Union{Nothing, Matrix{TW}} = nothing
                     )::Matrix{TW} where {TW}
    x isa Vector{TW} && return reshape(x, :, 1)
    column === nothing && return reshape(TW.(x), :, 1)
    column .= TW.(x)
    return column
end

# Mᴴ laid out for the host's products in the wide type (`_adjointWide`).
# In double precision with rows of zeros below it, to a multiple of four:
# the kernel's innermost loop is over those rows, four at a time, and what
# is left of a number that four does not divide goes one row at a time
# (six rows: 1.5 ns a term as they are, 1.1 with two rows of zeros). The
# sums of M's own columns are the same to the bit, each being its own.
_laidAdjoint(M::AbstractMatrix)::Matrix = Matrix(M')
function _laidAdjoint(M::Matrix{Float64})::Matrix{Float64}
    n, k = size(M)
    Mt = zeros(4 * cld(k, 4), n)
    @inbounds for j in 1:k, i in 1:n
        Mt[j, i] = M[i, j]
    end
    return Mt
end

# Mᴴx on the host, for x over the rows in the working precision or the wide
# type (`column`: where a vector of the working precision is converted,
# `_wideColumn`), with `Mt` as `_laidAdjoint` makes it (the sums of its
# rows of zeros are left out).
function _adjointWide(M::AbstractMatrix{T}, Mt::Union{Nothing, Matrix{T}},
                      x::AbstractVector, ::Type{TW},
                      column::Union{Nothing, Matrix{TW}} = nothing
                      )::Vector{TW} where {T, TW}
    if !_isOnDevice(M)
        sums = vec(_wideTimes(Mt, _wideColumn(x, TW, column)))
        return length(sums) == size(M, 2) ? sums : sums[1:size(M, 2)]
    end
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

@inline ((::_WideTerm{TW})(u, x)::TW) where {TW} = TW(conj(u)) * x

# The sum of term(M[i, j], x[i]) over the rows i of a run, and of M[i, j]
# itself.
@inline function _runSum(term, M, x, run::Integer, j::Integer)::Number
    first = (run - 1) * _WIDE_RUN + 1
    @inbounds total = term(M[first, j], x[first])
    @inbounds for i in first+1:min(run * _WIDE_RUN, size(M, 1))
        total += term(M[i, j], x[i])
    end
    return total
end
@inline function _runSum(M, run::Integer, j::Integer)::Number
    first = (run - 1) * _WIDE_RUN + 1
    @inbounds total = M[first, j]
    @inbounds for i in first+1:min(run * _WIDE_RUN, size(M, 1))
        total += M[i, j]
    end
    return total
end
