# The factored part of a quadratic (developer notes §2): factor groups
# (`LowRank`), the equalities a quadratic is held to (`Equalities`), outer
# products as groups, and the groups' products by block.

# -----------------------------------------------------------------------------
# The factored part
# -----------------------------------------------------------------------------

"""
    LowRank{T}(U, β, C; support = nothing)
    LowRank(U, β, C; support = nothing)
    LowRank(U, C; support = nothing)                 # no offsets (β = 0)
    LowRank(u::AbstractVector, β = 0, α = 1; support = nothing)  # α |uᴴx + β|²
    LowRank(pairs; weights = nothing, blockSizes = nothing)      # see below

A factored part of a quadratic, entering as `−(Uᴴx + β)ᴴ C (Uᴴx + β)`:

- `U` (n × r): the directions; the measurements `ζ = Uᴴx + β` are r affine
  functions of x.
- `β` (length r): one offset per direction, so that each term is centred along
  its own directions.
- `C` (r × r, Hermitian): the core. Scaling the term scales `C` only, so
  arithmetic never touches `U` or `β`.
- `support`: the blocks of x that the directions live on, a strictly
  increasing list, or `nothing` for every block. `U` then holds only the rows
  of those blocks, stacked in block order, and is zero elsewhere; the support
  is checked when the part is placed in a quadratic.

Give squares with their offsets: the subset-sum objective `−(sᵀx − v)²` is
`LowRank(s, -v)`, which never forms v² (developer notes §2). The constructor
copies its arguments, keeping their device (parts on different devices meet
on the GPU, with a warning), and checks that `C` is exactly Hermitian; wrap a
computed core in `Hermitian(C)`. A quadratic stores its factored part as a
vector of these, its *factor groups*, one per distinct support (developer
notes §3).
"""
LowRank(U::AbstractMatrix, β::AbstractVector, C::AbstractMatrix;
        support = nothing)::LowRank =
    LowRank{float(promote_type(eltype(U), eltype(β), eltype(C)))}(
        U, β, C; support)

function LowRank(U::AbstractMatrix, C::AbstractMatrix;
                 support = nothing)::LowRank
    β = similar(U, eltype(U), size(U, 2))
    fill!(β, 0)
    return LowRank(U, β, C; support)
end

function LowRank(u::AbstractVector{<:Number}, β::Number = 0, α::Real = 1;
                 support = nothing)::LowRank
    T = float(promote_type(eltype(u), typeof(β), typeof(α)))
    βs = similar(u, T, 1)
    fill!(βs, β)
    C = similar(u, T, 1, 1)
    fill!(C, α)
    return LowRank{T}(reshape(u, :, 1), βs, C; support)
end

"""
    LowRank(pairs; weights = nothing, blockSizes = nothing)
    LowRank{T}(pairs; weights = nothing, blockSizes = nothing)

The factored part of a weighted sum of outer products. `pairs` is a vector of
pairs `(uₖ, vₖ)` of affine forms, each side given as

- a vector `u`, for the linear form `uᴴx` over all of x;
- a tuple `(u, β)`, for `uᴴx + β`;
- `k => u`, for `uᴴxₖ` with `u` on block k only;
- a tuple `(k => u, β)`, for `uᴴxₖ + β`.

With weights αₖ (all 1 by default), the result satisfies

    (Uᴴx + β)ᴴ C (Uᴴx + β) = Σₖ αₖ Re[ conj(uₖᴴx + βᵤ) (vₖᴴx + βᵥ) ],

the Hermitian part of Σₖ αₖ ûₖv̂ₖᴴ in homogeneous coordinates. The element
type is promoted from the sides and weights, or given as `T`.

The support is the union of the blocks of the sides: every block when a side
is a full vector, and otherwise the blocks the sides name, whose sizes are
read off the vectors; `blockSizes` is needed only to split full vectors when
they are mixed with block sides. Sides that are the same array (`===`) on the
same block with the same offset share one column of `U`: a square `(u, u)`
costs one column, and K products `(rₖ, 1)` with a common factor K + 1 columns
rather than 2K. The result lives where the sides do, built with broadcasts
and copies only; sides on different devices meet on the GPU, with a warning,
and the weights are read on the host.

For example, the interval constraint `(rᵀx)(1ᵀx − l) ≥ 0` is `q(x) ≥ 0` with
(the factored part enters q with a minus sign)

    q = Quadratic(n; lowRank = LowRank([(r, (ones(n), -l))]; weights = [-1]))

and the product `(1ᵀx)(1ᵀy)` of a block x (block 1) and an auxiliary y
(block 2) is `LowRank([(1 => ones(n₁), 2 => ones(n₂))])`, on the support
`[1, 2]`.
"""
LowRank(pairs::AbstractVector; weights = nothing,
        blockSizes = nothing)::LowRank =
    _outerProducts(nothing, pairs, weights, blockSizes)

(LowRank{T}(pairs::AbstractVector; weights = nothing,
            blockSizes = nothing)::LowRank{T}) where {T<:Number} =
    _outerProducts(T, pairs, weights, blockSizes)

(Base.eltype(::LowRank{T})::Type{T}) where {T} = T

function Adapt.adapt_structure(to, lowRank::LowRank)::LowRank
    U, β, C = adapt(to, lowRank.U), adapt(to, lowRank.β), adapt(to, lowRank.C)
    T = float(promote_type(eltype(U), eltype(β), eltype(C)))
    return _groupLike(T, lowRank, U, β, C, lowRank.support)
end

"""
    Equalities(F, φ = zeros; support = nothing)
    Equalities(f::AbstractVector, φ::Number = 0; support = nothing)

Linear equalities that a quadratic is held to, `Fᴴx + φ = 0`: one per column
of `F`, with the offsets `φ` (zero by default), on the blocks of `support`
as the directions of a [`LowRank`](@ref) are (`F` then holds the rows of
those blocks). Returns an *equality group*: a factor group whose core is
infinite, stored as a `LowRank` with the mark `hard` and a zero core, so
that nothing large is stored. Give it among a quadratic's factor groups,

    Quadratic(n; D, lowRank = [LowRank(s, -v), Equalities(F, φ)])

The group adds nothing to the quadratic as a function: [`evaluate`](@ref),
the products, the norms and the homogeneous matrix are those of the
quadratic without it. What it changes is where the quadratic is maximized
and tested, the affine subspace S = {x : Fᴴx + φ = 0}: a solve gives the
maximizer over S, a definiteness check the least eigenvalue of A on the
directions of S, {v : Fᴴv = 0}, and their certificates are stated there
(developer notes §2, "Equalities"). A solve or check method holds a
quadratic's equalities or refuses the quadratic, by name; none ignores
them.

The columns of a quadratic's equality groups, all together, are linearly
independent: an identity is stated once, which is its builder's to see to.
A method that holds them refuses a set that is not, and so does a
[`Lagrangian`](@ref) whose objective states one. [`equalityErrors`](@ref)
gives `Fᴴx + φ` at a point, and [`equalityCount`](@ref) their number.
"""
function Equalities(F::AbstractMatrix,
                    φ::AbstractVector = fill!(similar(F, size(F, 2)), 0);
                    support = nothing)::LowRank
    T = float(promote_type(eltype(F), eltype(φ)))
    C = fill!(similar(F, T, size(F, 2), size(F, 2)), 0)
    (; U, β, C, support) = _lowRankParts(T, F, φ, C, support)
    return LowRank{T}(_GivenParts(), U, β, C, support, true)
end

function Equalities(f::AbstractVector{<:Number}, φ::Number = 0;
                    support = nothing)::LowRank
    T = float(promote_type(eltype(f), typeof(φ)))
    return Equalities(reshape(f, :, 1), fill!(similar(f, T, 1), φ); support)
end

"""
    isEquality(group::LowRank)

Whether a factor group is an equality group ([`Equalities`](@ref)).
"""
isEquality(group::LowRank)::Bool = group.hard

"""
    equalityCount(q)

The equalities a quadratic is held to, counted by field: `(; real,
complex)`, the columns of its equality groups ([`Equalities`](@ref)) of
real and of complex element type. A real quadratic's are real and a complex
one's complex; a mixed quadratic may hold both, and a complex equality is
two real ones there, of its real and imaginary parts, in the real
dimensions that a mixed quadratic counts in. Both are 0 without any, and
`sum(equalityCount(q))` is the number as they are stated.
"""
function equalityCount(q::Quadratic
                       )::NamedTuple{(:real, :complex), Tuple{Int, Int}}
    count(field) = sum(group -> group.hard && eltype(group) <: field ?
                                _rank(group) : 0,
                       something(q.lowRank, ()); init = 0)
    return (real = count(Real), complex = count(Complex))
end

"""
    equalityErrors(q, x)
    equalityErrors(q, F̂::Lifted)

The errors `Fᴴx + φ` of a quadratic's equalities at `x`, stacked over its
equality groups in their order (a vector with an entry per equality,
real or complex, on q's device); for a lifted array the
homogeneous forms `Fᴴbody + φ·top`, a column per column of `F̂`, so that a
field's column (top 0) reads `Fᴴy`. Zero exactly on S. A complex group of a
mixed quadratic gives complex errors.
"""
function equalityErrors(q::Quadratic, x::AbstractVector)::AbstractVector
    _checkRules(q, "equalityErrors")
    _checkLength(q, x)
    x = _matchDevice(_deviceArray(q), x, "equalityErrors", "x")
    groups = _equalityGroups(q)
    isempty(groups) &&
        return fill!(similar(_prototype(q), real(eltype(q)), 0), 0)
    return reduce(vcat, [_measure(q.layout, group, x) .+ group.β
                         for group in groups])
end

function equalityErrors(q::Quadratic, F̂::Lifted)::AbstractMatrix
    _checkRules(q, "equalityErrors")
    _checkLifted(q, F̂)
    F̂ = _matchDevice(_deviceArray(q), F̂, "equalityErrors", "F̂")
    groups = _equalityGroups(q)
    isempty(groups) &&
        return fill!(similar(_prototype(q), real(eltype(q)), 0,
                             length(F̂.top)), 0)
    return reduce(vcat, [_measurements(q.layout, group, F̂)
                         for group in groups])
end

"""
    equalityProjector(q; tolerance = 100ε)
    equalityProjector(L; tolerance = 100ε)

The projector onto the directions of S = {x : Fᴴx + φ = 0} for a quadratic
held to equalities ([`Equalities`](@ref)), P = I − F(FᴴF)⁻¹Fᴴ, as an
[`EqualityProjector`](@ref) for [`ontoEqualities!`](@ref): the Gram matrix
of the equalities' columns is formed over the groups that share blocks and
factored once, on the host, at the cost of m² inner products and an m × m
factorization for m equalities, and their offsets φ are read there once.
`nothing` for a quadratic without equalities, which `ontoEqualities!` takes
for the identity. A Lagrangian's is its objective's (the equalities of
every evaluation slot's quadratic), which it forms once and keeps.

The columns must be independent: a set whose Gram matrix, columns scaled to
unit norm, has an eigenvalue within `tolerance` of zero is refused, as the
direct methods refuse it. A mixed quadratic's projector is its
realification's, on its rows, where a complex equality is the two real
ones of its real and imaginary parts: it takes real arrays of n rows, as
the quadratic's vectors are.
"""
function equalityProjector(q::Quadratic{T};
                           tolerance::Real = 100 * eps(real(T))
                           )::Union{Nothing, EqualityProjector} where {T}
    _checkRules(q, "equalityProjector")
    _checkNonnegative(; tolerance)
    _hasEqualities(q) || return nothing
    projector = _rowsProjector(q)
    _checkIndependent(projector.gram, projector.columns, tolerance)
    return projector
end

"""
    ontoEqualities!(X, projector; offsets = false)
    ontoEqualities!(X, q; offsets = false)

Take the columns of `X` (a vector, or a matrix with n rows, on the
quadratic's device) onto the directions of S, in place: each column v
becomes Pv = v − F(FᴴF)⁻¹Fᴴv, the part of a field, a step or a residual
that the equalities leave free. With `offsets = true`, onto S itself: each
column becomes its nearest point there, v − F(FᴴF)⁻¹(Fᴴv + φ), as for a
point. `projector` is an [`EqualityProjector`](@ref)
([`equalityProjector`](@ref), to make once for many calls) or `nothing`,
for which `X` is returned as it is; with the quadratic in its place the
projector is made for the call. The element type of `X` must hold the
products (a complex `X` for complex equalities). Returns `X`.
"""
function ontoEqualities!(X::AbstractVecOrMat,
                         projector::Union{Nothing, EqualityProjector};
                         offsets::Bool = false)::AbstractVecOrMat
    projector === nothing && return X
    n = _dimension(projector.layout)
    size(X, 1) == n || throw(DimensionMismatch(
        "X has $(size(X, 1)) rows; the equalities are on n = $n"))
    T = mapreduce(eltype, promote_type, projector.groups)
    T <: Complex && !(eltype(X) <: Complex) && throw(ArgumentError(
        "ontoEqualities!: the equalities are complex and X is real " *
        "($(eltype(X))); use a complex X"))
    _sameDevice(X, first(projector.groups).U) || throw(ArgumentError(
        "ontoEqualities!: X is on $(_deviceName(X)) and the equalities " *
        "on $(_deviceName(first(projector.groups).U)); move X there"))
    _ontoEqualities!(_asMatrix(X), projector, offsets)
    return X
end
ontoEqualities!(X::AbstractVecOrMat, q::Quadratic;
                offsets::Bool = false)::AbstractVecOrMat =
    ontoEqualities!(X, equalityProjector(q); offsets)

# The dimension of S's directions, n less the equalities' own: n without
# any. A complex equality takes one of a complex quadratic's n, and two of a
# mixed one's, whose n is in real dimensions. What a set of orthonormal
# directions there holds at most (a barrier model's memory).
function _directionCount(q::Quadratic)::Int
    held = equalityCount(q)
    return q.n - held.real - (isMixed(q) ? 2 : 1) * held.complex
end

# A quadratic's equalities in words, for its printing and for errors: their
# number, and on a mixed layout the number of each field.
function _equalitiesName(q::Quadratic)::String
    held = equalityCount(q)
    counts = isMixed(q) ? ["$count $field" for (field, count) in pairs(held)
                           if count > 0] : [string(sum(held))]
    return join(counts, " and ") *
           (sum(held) == 1 ? " equality" : " equalities")
end

# A quadratic's equality groups, in their order among its factor groups, and
# whether it has any.
_equalityGroups(q::Quadratic)::Vector =
    [group for group in something(q.lowRank, ()) if group.hard]
_hasEqualities(q::Quadratic)::Bool =
    q.lowRank !== nothing && any(group -> group.hard, q.lowRank)

# A group of element type T with the parts given, checked and copied as the
# constructor does, and the mark of `group`: what makes a group from another
# keeps what kind it is.
function _groupLike(::Type{T}, group::LowRank, U::AbstractMatrix,
                    β::AbstractVector, C::AbstractMatrix,
                    support)::LowRank{T} where {T<:Number}
    parts = _lowRankParts(T, U, β, C, support)
    return LowRank{T}(_GivenParts(), parts.U, parts.β, parts.C,
                      parts.support, group.hard)
end

"""
    liftedFactor(lowRank::LowRank)

The factor `Û = [βᴴ; U]` as a [`Lifted`](@ref), so that the factored part of
`Q̂` is `−Û C Ûᴴ`.
"""
liftedFactor(lowRank::LowRank)::Lifted =
    Lifted(conj.(lowRank.β), lowRank.U)

# -----------------------------------------------------------------------------
# Outer products
# -----------------------------------------------------------------------------

# The factored part of Σₖ αₖ Re[conj(uₖᴴx + βᵤ)(vₖᴴx + βᵥ)]
# (`LowRank(pairs; …)`), of element type T, or promoted from the sides and
# weights when T is nothing. Distinct sides become the columns of U, each pair
# adds to two entries of C, and U is filled on the device where the sides
# meet.
function _outerProducts(T::Union{Nothing, Type}, pairs::AbstractVector,
                        weights, blockSizes)::LowRank
    isempty(pairs) && throw(ArgumentError("need at least one pair"))
    # The weights, on the host (read one by one).
    αs = weights === nothing ? ones(Int, length(pairs)) : collect(weights)
    length(αs) == length(pairs) || throw(DimensionMismatch(
        "$(length(pairs)) pairs but $(length(αs)) weights"))
    all(isreal, αs) || throw(ArgumentError(
        "the weights must be real (the form is Hermitian)"))

    columns = _AffineForm[]          # the distinct sides: the columns of U
    entries = Tuple{Int, Int, Real}[] # what each pair adds to C
    for (pair, α) in zip(pairs, αs)
        (pair isa Tuple && length(pair) == 2) || throw(ArgumentError(
            "each pair must be a tuple (u, v) of two sides; got " *
            "$(typeof(pair))"))
        i = _columnIndex!(columns, _affineForm(pair[1]))
        j = _columnIndex!(columns, _affineForm(pair[2]))
        push!(entries, (i, j, real(α)))
    end

    blocks = [column[1] for column in columns]
    vectors = [column[2] for column in columns]
    T = something(T, float(promote_type(map(eltype, vectors)...,
                                        map(typeof ∘ last, columns)...,
                                        eltype(αs))))
    r = length(columns)
    support, rowsOf, rows = _outerProductRows(blocks, vectors, blockSizes)
    like = _meetingArray("LowRank", vectors...)   # where the sides meet
    U = similar(like, T, rows, r)
    support === nothing || fill!(U, 0)
    for (j, (block, u)) in enumerate(zip(blocks, vectors))
        view(U, rowsOf(block), j) .= _movedTo(like, u)
    end
    CHost = zeros(T, r, r)           # small: built on the host, then copied
    for (i, j, α) in entries
        if i == j
            CHost[i, i] += α
        else
            CHost[i, j] += α / 2
            CHost[j, i] += α / 2
        end
    end
    β = _onDeviceOf(U, T[last(column) for column in columns])
    return LowRank{T}(U, β, _onDeviceOf(U, CHost); support)
end

# The support of an outer-product factored part, the rows of U that each
# side's vector fills (`rowsOf(block)`, with block === nothing for a full
# vector), and the number of rows of U.
function _outerProductRows(blocks, vectors, blockSizes)::Tuple
    if all(isnothing, blocks)                # full vectors only: every block
        n = length(first(vectors))
        all(length(u) == n for u in vectors) || throw(DimensionMismatch(
            "all vectors must have the same length"))
        blockSizes === nothing || sum(blockSizes; init = 0) == n ||
            throw(DimensionMismatch(
                "the vectors have length $n, but the block sizes " *
                "$(collect(blockSizes)) sum to $(sum(blockSizes))"))
        return nothing, block -> Colon(), n
    end
    # The size of every block named by a side, read off its vectors.
    sizes = Dict{Int, Int}()
    for (block, u) in zip(blocks, vectors)
        block === nothing && continue
        size = get!(sizes, block, length(u))
        size == length(u) || throw(DimensionMismatch(
            "the vectors on block $block have different lengths, $size and " *
            "$(length(u))"))
    end
    if blockSizes !== nothing
        layout = BlockLayout(blockSizes)
        for (block, size) in sizes
            block <= blockCount(layout) || throw(ArgumentError(
                "a side is on block $block, but there are " *
                "$(blockCount(layout)) blocks"))
            layout.sizes[block] == size || throw(DimensionMismatch(
                "block $block has size $(layout.sizes[block]), but a vector " *
                "on it has length $size"))
        end
    end
    if any(isnothing, blocks)                # full vectors too: every block
        blockSizes === nothing && throw(ArgumentError(
            "full vectors and block sides (k => u) are mixed; pass " *
            "blockSizes to split the full vectors"))
        support = collect(1:blockCount(layout))
        sizeOf = layout.sizes
        n = _dimension(layout)
        all(length(u) == n for (block, u) in zip(blocks, vectors)
            if block === nothing) || throw(DimensionMismatch(
            "the full vectors must have length n = $n"))
    else
        support = sort(collect(keys(sizes)))
        sizeOf = sizes
    end
    # Block k of the support fills rows start[k]+1 : start[k]+nₖ of U.
    start, rows = _stackingStarts(sizeOf, support)
    rowsOf(block)::Union{Colon, UnitRange{Int}} =
        block === nothing ? Colon() :
                            (start[block]+1:start[block]+sizeOf[block])
    return support, rowsOf, rows
end

_affineForm(side::AbstractVector)::_AffineForm = (nothing, side, 0)
_affineForm(side::Tuple{AbstractVector, Number})::_AffineForm =
    (nothing, side[1], side[2])
_affineForm(side::Pair{<:Integer, <:AbstractVector})::_AffineForm =
    (Int(side.first), side.second, 0)
_affineForm(side::Tuple{Pair{<:Integer, <:AbstractVector}, Number}
            )::_AffineForm =
    (Int(side[1].first), side[1].second, side[2])
_affineForm(side)::_AffineForm = throw(ArgumentError(
    "each side of a pair must be a vector u, a tuple (u, β), k => u or " *
    "(k => u, β); got $(typeof(side))"))

function _columnIndex!(columns, (block, u, β))::Int
    block === nothing || block >= 1 || throw(ArgumentError(
        "blocks are numbered from 1; got $block"))
    for (j, (other, w, γ)) in enumerate(columns)
        (other == block && w === u && γ == β) && return j
    end
    push!(columns, (block, u, β))
    return length(columns)
end

# -----------------------------------------------------------------------------
# Factor groups: products by block
# -----------------------------------------------------------------------------
#
# Group g stores U_g on the rows of its support only. Every product with it
# runs over the rows it shares with the other operand, the flat x (every
# block) or another group (`_crossGram`): one product per run of shared
# blocks (`_sharedRuns`). A group on every block against the flat x is a
# single product with the whole arrays, which is the code of a quadratic
# with one block, rounding included.

# How many rows of a group one product of its measurement takes on the host
# (`_measure`). A backend's inner product keeps a few partial sums over all
# of its rows, whose roundings grow with their length, and a measurement that
# an offset cancels is needed to its last places: in pieces of this length,
# their sums added in pairs, it is right to them however many the rows
# (developer notes §6, "A measurement in pieces").
const _MEASURED_ROWS = 4096

# U_gᴴX: the measurements of the columns of X (a vector or a matrix over the
# flat x), r × m, or r for a vector. On the host a group of more than
# `_MEASURED_ROWS` rows is measured in pieces of that many, whose sums are
# added in pairs (`_measuredPieces`, `_addedInPairs`); a shorter one, and on
# a device any, whose reductions sum in short runs of their own, by one
# product a run of shared blocks.
function _measure(layout::BlockLayout, group,
                  X::AbstractVecOrMat)::AbstractVecOrMat
    # A complex group of a mixed quadratic, on coordinates (src/mixed.jl).
    _onCoordinates(layout, group) &&
        return _measureCoordinates(layout, group, X)
    U = group.U
    runs = _sharedRuns(layout, group.support, _allBlocks(layout))
    pieces = _measuredPieces(U, runs)
    length(pieces) > 1 &&
        return _addedInPairs(piece -> _measuredRuns(U, X, piece), pieces)
    _coversAll(runs, axes(U, 1), axes(X, 1)) && return multiply(U', X)
    return _measuredRuns(U, X, runs)
end

# Σ U[rows, :]ᴴX[rows′] over the runs (rows of U, rows′ of X), summed run
# after run into one array: r × m, or r for a vector X.
function _measuredRuns(U::AbstractMatrix, X::AbstractVecOrMat,
                       runs::_RangePairs)::AbstractVecOrMat
    T = promote_type(eltype(U), eltype(X))
    Z = fill!(X isa AbstractVector ? similar(X, T, size(U, 2)) :
                                     similar(X, T, size(U, 2), size(X, 2)), 0)
    for (rowsU, rowsX) in runs
        multiply!(Z, view(U, rowsU, :)', _rowView(X, rowsX), true, true)
    end
    return Z
end

# The runs of a group's measurement as pieces of at most `_MEASURED_ROWS`
# rows, in their order, a run cut where a piece is full: one piece of them
# all for a group of no more rows, and on a device.
function _measuredPieces(U::AbstractMatrix,
                         runs::_RangePairs)::Vector{_RangePairs}
    rows = sum(run -> length(first(run)), runs; init = 0)
    (rows <= _MEASURED_ROWS || _isOnDevice(U)) && return [runs]
    pieces, room = [empty(runs)], _MEASURED_ROWS
    for (rowsU, rowsX) in runs
        taken = 0
        while taken < length(rowsU)
            if room == 0
                push!(pieces, empty(runs))
                room = _MEASURED_ROWS
            end
            more = min(room, length(rowsU) - taken)
            push!(last(pieces), (rowsU[taken+1:taken+more],
                                 rowsX[taken+1:taken+more]))
            taken += more
            room -= more
        end
    end
    return pieces
end

# Σᵢ f(itemsᵢ) with the sums added in pairs: that of the first half of the
# items and that of the rest, each made the same way, so that the rounding
# of the whole grows with the logarithm of their number and not with it.
function _addedInPairs(f, items::AbstractVector,
                       range::UnitRange{Int} = 1:length(items)
                       )::AbstractVecOrMat
    length(range) == 1 && return f(items[first(range)])
    middle = first(range) + (length(range) - 1) ÷ 2
    return _addedInPairs(f, items, first(range):middle) .+
           _addedInPairs(f, items, middle+1:last(range))
end

# The measurements Ûᴴf̂ⱼ = β tⱼ + Uᴴbodyⱼ of every column of a lifted array
# (r × m).
_measurements(layout::BlockLayout, group, F̂::Lifted)::AbstractMatrix =
    _measure(layout, group, F̂.body) .+ group.β .* transpose(F̂.top)

# out += α U_g W on the rows of out (over the flat x) that the group's
# support holds.
function _addFactorProduct!(out::AbstractVecOrMat, layout::BlockLayout, group,
                            W::AbstractVecOrMat, α::Real)::AbstractVecOrMat
    _onCoordinates(layout, group) &&                       # (src/mixed.jl)
        return _addCoordinateProduct!(out, layout, group, W, α)
    U = group.U
    runs = _sharedRuns(layout, group.support, _allBlocks(layout))
    _coversAll(runs, axes(U, 1), axes(out, 1)) &&
        return multiply!(out, U, W, α, true)
    for (rowsU, rowsOut) in runs
        multiply!(_rowView(out, rowsOut), view(U, rowsU, :), W, α, true)
    end
    return out
end

# U_aᴴU_b over the rows two groups share (r_a × r_b, on the device), zero
# when their supports are disjoint.
function _crossGram(layout::BlockLayout, a, b)::AbstractMatrix
    # A mixed quadratic's structure is its realification's.
    (_onCoordinates(layout, a) || _onCoordinates(layout, b)) &&
        _restrictedMixed("_crossGram")
    runs = _sharedRuns(layout, a.support, b.support)
    _coversAll(runs, axes(a.U, 1), axes(b.U, 1)) && return multiply(a.U', b.U)
    G = fill!(similar(a.U, promote_type(eltype(a.U), eltype(b.U)),
                      size(a.U, 2), size(b.U, 2)), 0)
    for (rowsA, rowsB) in runs
        multiply!(G, view(a.U, rowsA, :)', view(b.U, rowsB, :), true, true)
    end
    return G
end

# The Gram matrix UᴴU of the stacked U = [E₁U₁ E₂U₂ …] on the host, built from
# the blocks U_gᴴU_h over shared supports (zero otherwise), for the pairs
# (g, h), g ≤ h, that `pairs` lists: every pair of groups that share a
# block, and possibly others (a block plan's pairs, which share blocks of
# their closures). The columns of group g are the range
# `_groupColumns(groups)[g]`. The blocks are assembled on the groups' device
# and brought to the host in one transfer, where one per pair of groups
# would make O(G²) synchronizations.
_stackedGram(layout::BlockLayout, groups,
             pairs = _groupPairs(layout, [group.support for group in groups])
             )::Matrix = Array(_deviceGram(layout, groups, pairs))
function _deviceGram(layout::BlockLayout, groups,
                     pairs = _groupPairs(layout, [group.support
                                                  for group in groups])
                     )::AbstractMatrix
    length(groups) == 1 &&
        return _crossGram(layout, only(groups), only(groups))
    columns = _groupColumns(groups)
    T = mapreduce(group -> eltype(group.U), promote_type, groups)
    p = last(last(columns))
    G = fill!(similar(first(groups).U, T, p, p), 0)
    for (g, h) in pairs
        isempty(_sharedRuns(layout, groups[g].support, groups[h].support)) &&
            continue
        block = _crossGram(layout, groups[g], groups[h])
        view(G, columns[g], columns[h]) .= block
        g == h || (view(G, columns[h], columns[g]) .= block')
    end
    return G
end

# The columns of each group in the stacked U.
function _groupColumns(groups)::Vector{UnitRange{Int}}
    ends = cumsum([size(group.U, 2) for group in groups])
    return [end_-size(group.U, 2)+1:end_
            for (group, end_) in zip(groups, ends)]
end

# ‖U‖₂² from the Gram matrix UᴴU of a stacked U (its lower triangle read):
# its largest eigenvalue, from the eigenvalues alone, and at least zero; zero
# for no columns. Past the order `_PROVEN_ORDER` it is a bound on that
# eigenvalue, within a few thousand ε of it and proven by a factorization
# (`_provenLargest`, src/linalg/largestEigenvalue.jl), where one is proven:
# all the eigenvalues of a long chain's Gram matrix were most of its solve.
# `_factoredScale` takes it of S UᴴU S, which normBound(q) and the direct
# methods' ‖A‖ share, so they agree bit for bit.
function _gramNorm²(gram::AbstractMatrix)::Real
    RealT = real(eltype(gram))
    isempty(gram) && return zero(RealT)
    if size(gram, 1) > _PROVEN_ORDER
        proven = _provenLargest(gram)
        proven === nothing || return RealT(proven)
    end
    return max(RealT(last(hermitianEigenvalues(gram))), zero(RealT))
end
