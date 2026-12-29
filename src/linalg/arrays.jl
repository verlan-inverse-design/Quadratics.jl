# Array helpers shared across the package: copies in an element type and onto
# a device, the largest magnitude, and sums of broadcasts that form no
# temporaries (developer notes §9). All are broadcasts and reductions, so they
# run on GPU arrays.

# The entries of the broadcast that `_columnSums` forms at a time on the host
# where it forms the array, under 17 rows: the temporary's size only, the
# sums being the same bits for any block of columns (Base sums each column
# of an array on its own).
const _COLUMN_SUM_ENTRIES = 2^20

# -----------------------------------------------------------------------------
# Copies and magnitudes
# -----------------------------------------------------------------------------

# A copy of `a` with element type T, on the same device as `a`. Broadcasting
# converts the element type and materializes wrappers such as `Hermitian`.
function _copyAs(::Type{T}, a::AbstractArray)::AbstractArray{T} where {T}
    out = similar(a, T, size(a))
    out .= a
    return out
end

# The same on the device of `like` (that of `a` when `like` is nothing):
# converted where `a` lives, then copied over if it must be.
(_copyAs(::Type{T}, a::AbstractArray, like)::AbstractArray{T}) where {T} =
    _movedTo(like, _copyAs(T, a))

"""
    hermitianPart(H)

(H + Hᴴ)/2, the Hermitian part of a square matrix, on its device: what a
product that is Hermitian but for its rounding is taken as before its
eigenvalues or its factorization.
"""
hermitianPart(H::AbstractMatrix)::AbstractMatrix = (H .+ H') ./ 2

# The largest magnitude of the entries of v, zero when v is empty.
_maxAbs(v)::Real = isempty(v) ? zero(real(eltype(v))) : maximum(abs, v)

# -----------------------------------------------------------------------------
# Many small arrays to the host at once
# -----------------------------------------------------------------------------
#
# A read of a device array on the host waits for the device, 10 to 20 µs
# however small the array (developer notes §9, "The GPU's cost model"): the
# cores, offsets and magnitudes of hundreds of factor groups, read one by
# one, cost milliseconds. These read them all with one transfer, their
# entries gathered on the device first; host arrays are read as they are.

# The arrays on the host, for reading: host arrays themselves (not copies),
# and device arrays as copies of their shapes and element types, gathered
# per element type into one array on their device and brought over once (a
# wrapped one through a dense copy there, `_reducible`).
function _allOnHost(arrays::AbstractVector)::Vector{Array}
    hosts = Vector{Array}(undef, length(arrays))
    gathered = Int[]
    for (i, array) in enumerate(arrays)
        _isOnDevice(array) ? push!(gathered, i) : (hosts[i] = _onHost(array))
    end
    for T in unique(eltype(arrays[i]) for i in gathered)
        members = [i for i in gathered if eltype(arrays[i]) === T]
        if length(members) == 1          # one array: read as it is
            hosts[only(members)] = Array(_reducible(arrays[only(members)]))
            continue
        end
        ranges = _consecutiveRanges([length(arrays[i]) for i in members])
        buffer = similar(_dataArray(arrays[first(members)]), T,
                         last(last(ranges)))
        for (i, range) in zip(members, ranges)
            isempty(range) ||
                (view(buffer, range) .= vec(_reducible(arrays[i])))
        end
        host = Array(buffer)
        for (i, range) in zip(members, ranges)
            hosts[i] = reshape(host[range], size(arrays[i]))
        end
    end
    return hosts
end

# The exponents of the largest entries of each of the `arrays` and of each
# column of each of the `matrices` (`_largerPart`): nothing for zero, and 0
# where one is not finite. For device arrays by reductions kept on their
# device (of a dense copy of a wrapped one, `_reducible`) and brought over
# once.
function _exponentsOf(arrays::AbstractVector, matrices::AbstractVector)::Tuple
    of(x)::AbstractArray =
        isempty(x) ? [zero(real(eltype(x)))] :
        _isOnDevice(x) ? maximum(_largerPart, _reducible(x);
                                 dims = ntuple(identity, ndims(x))) :
        [maximum(_largerPart, x)]
    maxima = _allOnHost(AbstractArray[[of(x) for x in arrays];
                                      [_columnMaxima(_largerPart, U)
                                       for U in matrices]])
    exponentOf(x)::Union{Nothing, Int} =
        iszero(x) ? nothing : isfinite(x) ? exponent(x) : 0
    exponents = [Union{Nothing, Int}[exponentOf(x) for x in vec(found)]
                 for found in maxima]
    k = length(arrays)
    return only.(exponents[1:k]), exponents[k+1:end]
end

# The larger of a number's real and imaginary parts in magnitude: |z| to a
# factor of √2, at a third of the cost.
_largerPart(x::Real)::Real = abs(x)
_largerPart(z::Complex)::Real = max(abs(real(z)), abs(imag(z)))

# Consecutive ranges of the given lengths, from 1.
function _consecutiveRanges(lengths::AbstractVector{<:Integer}
                            )::Vector{UnitRange{Int}}
    ends = cumsum(lengths)
    return [end_-length_+1:end_ for (length_, end_) in zip(lengths, ends)]
end

# -----------------------------------------------------------------------------
# Sums of broadcasts, without their temporaries
# -----------------------------------------------------------------------------
#
# The pairings reduce broadcasts such as dᵢ|yᵢₖ|², which formed as arrays
# would be n × K temporaries (developer notes §9, lazy sums). `_sumOf`
# reduces the broadcast itself: on a device in one reduction; on the host a
# vector pairwise, as Base reduces an array, and a matrix column by column,
# each pairwise, then the columns' sums, since Base reduces a matrix's
# broadcast in sequence, with an error that grows with nK. The order of the
# sums is not the materialized array's, so results move within rounding (§9).

# Σ f(args…) over the entries of their broadcast, a vector or a matrix (an
# argument of one row or one column repeats, as the broadcast repeats it);
# zero when it is empty. The arguments are a Vararg{Any, N} so that the
# method is specialized on them: Julia does not specialize on varargs that it
# only passes on, and the dispatch that follows would cost more than a small
# sum.
function _sumOf(f::F, args::Vararg{Any, N})::Number where {F, N}
    broadcast = _lazy(f, args...)
    length(broadcast) == 0 && return zero(f(map(_zeroEntry, args)...))
    (ndims(broadcast) == 1 || _isDeviceBroadcast(broadcast)) &&
        return sum(broadcast)
    return sum(j -> sum(_lazy(f, map(arg -> _columnOf(arg, j), args)...)),
               axes(broadcast, 2))
end

# The sums of f(args…) over the columns of their broadcast, as a 1 × m
# array on the arguments' device. On a device one reduction of the broadcast
# along its first dimension, which forms no n × m array; the device's order
# along the columns is not the formed array's for every shape, so its
# results move within rounding (developer notes §9). On the host the sums
# of the array formed, Base's along `dims = 1`, to the bit: from 17 rows on
# without forming it, a column at a time (`_columnSumsByColumn`), where the
# array formed would be an Array (Base's default style: numbers, arrays and
# their views, not a structured matrix, whose broadcast forms its own kind);
# otherwise, and under 17 rows, where Base orders a column's sum otherwise,
# the array is formed, a block of columns at a time (at most
# `_COLUMN_SUM_ENTRIES` entries, or one column).
function _columnSums(f::F,
                     args::Vararg{Any, N})::AbstractMatrix where {F, N}
    broadcast = _lazy(f, args...)
    _isDeviceBroadcast(broadcast) && return sum(broadcast; dims = 1)
    n, m = length(axes(broadcast, 1)), length(axes(broadcast, 2))
    T = Broadcast.combine_eltypes(broadcast.f, broadcast.args)
    n > 16 && _formsMatrix(broadcast) && isconcretetype(T) &&
        return _columnSumsByColumn(T, broadcast, args...)
    width = max(1, _COLUMN_SUM_ENTRIES ÷ max(n, 1))
    width >= m && return sum(f.(args...); dims = 1)
    return reduce(hcat, [sum(f.(map(arg -> _columnsOf(arg, block), args)...);
                             dims = 1)
                         for block in Iterators.partition(1:m, width)])
end

# Base's sums along `dims = 1` of a broadcast's array of n > 16 rows and
# element type T (the type Base forms it in), without the array: Base sums
# each of its columns on its own, `mapreduce_impl` over the column (pairwise,
# in blocks of 1024) added to zero, its result's start. Each column is
# formed in turn into one vector and summed there as a vector, which is the
# same reduction (the same on Julia 1.10 to 1.13, whose sources agree), and
# its loop is vectorized as the array's: a lazy sum of the column's
# broadcast, which would form nothing, is vectorized otherwise and moves a
# third of the sums (developer notes §9, "Host column sums").
function _columnSumsByColumn(::Type{T}, broadcast::Broadcast.Broadcasted,
                             args::Vararg{Any, N})::Matrix{T} where {T, N}
    column = Vector{T}(undef, length(axes(broadcast, 1)))
    sums = Matrix{T}(undef, 1, length(axes(broadcast, 2)))
    for j in axes(broadcast, 2)
        column .= _lazy(broadcast.f, map(arg -> _columnOf(arg, j), args)...)
        s = sum(column)
        sums[1, j] = zero(s) + s
    end
    return sums
end

# The largest values of f(args…) over the columns of their broadcast, as a
# 1 × m array on the arguments' device: on a device one reduction of the
# broadcast along its first dimension, on the host a lazy reduction per
# column; neither forms the n × m array. A maximum is exact in any order.
function _columnMaxima(f::F,
                       args::Vararg{Any, N})::AbstractMatrix where {F, N}
    broadcast = _lazy(f, args...)
    _isDeviceBroadcast(broadcast) && return maximum(broadcast; dims = 1)
    ndims(broadcast) == 1 && return fill(maximum(broadcast), 1, 1)
    return reshape([maximum(_lazy(f, map(arg -> _columnOf(arg, j), args)...))
                    for j in axes(broadcast, 2)], 1, :)
end

# The broadcast of f over args, not materialized: what a reduction reads.
(_lazy(f::F, args::Vararg{Any, N})::Broadcast.Broadcasted) where {F, N} =
    Broadcast.instantiate(Broadcast.broadcasted(f, args...))

# Whether a broadcast runs on a device (its style is a GPU array's), by
# dispatch: `isa` against the parametric type would build that type at every
# call.
_isDeviceBroadcast(::Broadcast.Broadcasted{<:AbstractGPUArrayStyle})::Bool =
    true
_isDeviceBroadcast(::Broadcast.Broadcasted)::Bool = false

# Whether a broadcast forms a Matrix when it is materialized (Base's default
# style in two dimensions), by dispatch as above.
_formsMatrix(::Broadcast.Broadcasted{Broadcast.DefaultArrayStyle{2}})::Bool =
    true
_formsMatrix(::Broadcast.Broadcasted)::Bool = false

_zeroEntry(argument)::Number = zero(eltype(argument))

# Column j of a matrix argument (its only column when it has one, which the
# broadcast repeats), or the argument itself for a vector or a number. A view
# of rows gives a view of its parent: a view of the view would copy the row
# indices.
_columnOf(argument, ::Integer)::Any = argument
_columnOf(argument::AbstractMatrix, j::Integer)::AbstractVector =
    view(argument, :, size(argument, 2) == 1 ? 1 : j)
function _columnOf(argument::SubArray{<:Any, 2, <:AbstractMatrix},
                   j::Integer)::AbstractVector
    rows, columns = parentindices(argument)
    return view(parent(argument), rows,
                columns[size(argument, 2) == 1 ? 1 : j])
end

# Columns `block` of a matrix argument (itself when it has one column, which
# the broadcast repeats), or the argument itself for a vector or a number.
_columnsOf(argument, ::AbstractUnitRange)::Any = argument
_columnsOf(argument::AbstractMatrix, block::AbstractUnitRange)::AbstractMatrix =
    size(argument, 2) == 1 ? argument : view(argument, :, block)

# The summand of an inner product of arrays, conj(a) b, and of its
# magnitudes, |a||b|.
_innerTerm(a::Number, b::Number)::Number = conj(a) * b
_absTerm(a::Number, b::Number)::Real = abs(a) * abs(b)

(_zerosLike(proto, ::Type{T}, dims...)::AbstractArray{T}) where {T} =
    fill!(similar(proto, T, dims...), 0)

_asMatrix(V::AbstractVector)::AbstractMatrix = reshape(V, :, 1)
_asMatrix(V::AbstractMatrix)::AbstractMatrix = V

# Column norms and column inner products, one scalar per column on the host.
_columnNorms(X::AbstractMatrix)::Vector{<:Real} =
    vec(Array(sqrt.(sum(abs2, _reducible(X); dims = 1))))
_columnDots(X::AbstractMatrix, Y::AbstractMatrix)::Vector =
    vec(Array(_columnSums(_innerTerm, X, Y)))

# A host vector as a 1 × m row on the device of `like`, for scaling columns.
_deviceRow(like, v::AbstractVector)::AbstractMatrix =
    _onDeviceOf(like, reshape(collect(v), 1, :))

# Random starting vectors: drawn on the host (in Float64, then converted, so
# that every precision sees the same numbers) and copied to the device.
(_randomBlock(rng, proto, ::Type{T}, n, k)::AbstractMatrix{T}) where {T} =
    _onDeviceOf(proto, T.(randn(rng, T <: Complex ? ComplexF64 : Float64,
                                n, k)))
