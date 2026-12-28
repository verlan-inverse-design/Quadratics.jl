# Retraction (developer notes §4): a quadratic on some of its blocks, the
# others fixed at given values or left out, with the parts that are kept
# copied as placement copies them (src/placement.jl).

"""
    retract(q, blocks; at = nothing, equalities = :held)

The quadratic `q` on the blocks `blocks` alone, the other blocks fixed at
zero, or with `at` (a vector over the rows of `q`, whose entries on `blocks`
are not read) at their values in `at`: block k of the result is block
`blocks[k]` of `q`, the blocks distinct, in any order and each with its
field. The inverse of [`embed`](@ref): `retract(embed(q, blockSizes, into),
into)` is, bit for bit, `q` as a sum stores it (`embed` of `q` onto its own
blocks). With E the other blocks and v their values, the parts are:

- c: c plus the value at v of the parts on E alone (its rows of b and of the
  diagonal, the couplings between its blocks, its rule terms and the factor
  groups on E alone), formed as [`evaluate`](@ref) forms a value; at zero,
  −Σₜ oₜᴴDₜoₜ − Σ_g β_gᴴC_gβ_g over those parts.
- b, D and the diagonal's parts: their rows on `blocks`, copied; a part on E
  alone is dropped, and parts whose offsets come to agree on `blocks` merge,
  as the constructor merges them. With `at`, b less the products with v of
  the couplings between `blocks` and E, those on a rule's port through the
  rule's port products. A result with no part left holds a zero b, on q's
  device.
- Factor groups: each group's rows on `blocks`, its support and row blocks
  mapped as [`place`](@ref) maps them, and with `at` its offsets
  β + U_Eᴴv; a group on E alone is dropped, its value being in c, and groups
  whose supports become one merge (copies only).
- Couplings between two of `blocks`, moved as placement moves them, and the
  rule terms on `blocks`, each rule shared and its parameter copied. A rule
  over variable fields keeps the fields on `blocks` (adjacent and in order
  in the result), its parameter their ports' rows and columns; with `at`,
  its cross terms with the fields that leave go into b with the couplings'
  products, and the fields that leave give c their part of its value.
- Equality groups ([`Equalities`](@ref)): with `equalities = :held`, the
  default, as the factor groups, so that an equality that reaches E holds
  on `blocks` with E at its values, F_Bᴴx_B + (φ + F_Eᴴv) = 0; with
  `equalities = :within`, only the equalities on `blocks` alone stay, and
  one that reaches E leaves with it, as when a moment leaves a lifted
  program (an identity that names the moment gone says nothing of the
  others). One on E alone is dropped either way: whether the values fixed
  satisfy it is the caller's to see ([`equalityErrors`](@ref)).

Without `at` the parts are copies, but for c where E holds offsets or a group
of its own and for parts of the diagonal that merge; with `at` each value
formed (c, b, the offsets β) is rounded at the scale of its terms (developer
notes §4, "Retraction").
"""
function retract(q::Quadratic{T}, blocks::AbstractVector{<:Integer};
                 at::Union{Nothing, AbstractVector} = nothing,
                 equalities::Symbol = :held)::Quadratic{T} where {T}
    _checkRules(q, "retract")
    equalities in (:held, :within) || throw(ArgumentError(
        "equalities is :held or :within; got :$equalities"))
    K, kept = blockCount(q), collect(Int, blocks)
    (!isempty(kept) && all(k -> 1 <= k <= K, kept) && allunique(kept)) ||
        throw(ArgumentError(
            "blocks = $kept are not distinct blocks among the $K of q " *
            "(retract keeps at least one; evaluate gives a value)"))
    at === nothing || length(at) == q.n || throw(DimensionMismatch(
        "at has $(length(at)) entries; q has $(q.n) rows"))
    like = _deviceArray(q)
    # Values to fix where a block is left out (with every block kept, `at`
    # fixes nothing and the result is a copy).
    v = (at === nothing || length(kept) == K) ? nothing :
        _fixedValues(q, kept, at, like)
    parts = _retractedParts(q, kept, v, false;
                            equalitiesWithin = equalities === :within)
    # What the blocks left out add to c, where it is not zero: c is otherwise
    # a copy, the sign of a zero included.
    fixed = _fixedValue(q, setdiff(_allBlocks(q.layout), kept), v, like)
    c = iszero(fixed) ? q.c : q.c + fixed
    b = _fixedLinear(q, parts, v, kept)
    # A result with no part left holds a zero b on q's device, which keeps
    # it there (a Lagrangian takes its device from its objective).
    if like !== nothing && b === nothing &&
       all(part -> getfield(parts, part) === nothing,
           (:D, :offsets, :lowRank, :couplings, :rules))
        b = fill!(similar(like, T, _dimension(parts.layout)), 0)
    end
    labels = _checkLabels(nothing, length(kept))
    (; pointwise, ruleStructure) = _quadraticStructures(
        parts.layout, labels, parts.lowRank, parts.couplings, parts.rules,
        like)
    # Compiled for the parts that arrive (src/types/).
    build = Base.inferencebarrier(Quadratic{T})
    return build(_GivenParts(), parts.layout, labels, c, b, parts.D,
                 parts.offsets, parts.lowRank, parts.couplings, pointwise,
                 parts.rules, ruleStructure)
end

# The parts of q on the blocks `kept` (block k of them is kept[k]): the layout
# they make, the runs of rows that take a vector there (`_placedRuns`), and b,
# D, the diagonal's parts, the factor groups, the couplings between kept
# blocks and the rule terms on them, copied as `retract` describes. A group
# that reaches the other blocks keeps its rows on `kept`, its offsets moved by
# the fixed values v (zero on `kept`) where they are given; with `within` it
# is left out, so that the parts are those on `kept` alone, and with
# `equalitiesWithin` the equality groups that reach the others are.
function _retractedParts(q::Quadratic, kept::Vector{Int}, v,
                         within::Bool;
                         equalitiesWithin::Bool = false)::NamedTuple
    old = q.layout
    layout = BlockLayout(_Rows(), old.sizes[kept],
                         isMixed(old) ? old.fields[kept] : nothing)
    map = zeros(Int, blockCount(old))
    map[kept] = eachindex(kept)
    runs = _placedRuns(old, layout, map, kept)
    n = _dimension(layout)
    b = q.b === nothing ? nothing : _keptRows(q.b, runs, n)
    D = q.D === nothing ? nothing : Diagonal(_keptRows(q.D.diag, runs, n))
    rules = q.rules === nothing ? RuleTerm[] :
            [_keptTerm(map, term) for term in q.rules
             if any(>(0), map[term.blocks])]
    sort!(rules; by = term -> first(term.blocks))
    return (; layout, runs, b, D,
            offsets = _keptOffsets(q, layout, map, runs),
            lowRank = _keptGroups(q, layout, map, v, within,
                                  equalitiesWithin),
            couplings = _keptCouplings(q, layout, map),
            rules = isempty(rules) ? nothing : _vectorLike(q.rules, rules))
end

# `items` in a vector of `source`'s element type where they all have it (the
# parts of a retraction have their sources' types), so that the parts of a
# retraction are typed as q's; otherwise of their own common type.
_vectorLike(source::AbstractVector, items::AbstractVector)::AbstractVector =
    all(item -> item isa eltype(source), items) ?
        convert(Vector{eltype(source)}, items) : [item for item in items]

# The rows of x that `runs` take, in a new vector of n rows.
function _keptRows(x::AbstractVector, runs::_RangePairs,
                   n::Integer)::AbstractVector
    out = similar(x, n)
    for (from, to) in runs
        view(out, to) .= view(x, from)
    end
    return out
end

# The diagonal's parts on the kept blocks, their supports mapped, those with
# none of them dropped, and those whose offsets come to agree there merged
# as the constructor and sums merge them (`_mergeOffsets!`: a quadratic keeps
# its parts distinct); nothing where none is left or the one left has no
# offset (D is then the whole diagonal part, as a quadratic stores it).
function _keptOffsets(q::Quadratic, layout::BlockLayout, map::Vector{Int},
                      runs::_RangePairs)::Union{Nothing, Vector}
    q.offsets === nothing && return nothing
    n, K = _dimension(layout), blockCount(layout)
    parts = OffsetDiagonal[]
    for part in q.offsets
        support = something(part.support, _allBlocks(q.layout))
        blocks = sort!([map[k] for k in support if map[k] > 0])
        isempty(blocks) && continue
        _mergeOffsets!(parts,
                       OffsetDiagonal(_keptRows(part.d, runs, n),
                                      _keptRows(part.o, runs, n),
                                      length(blocks) == K ? nothing : blocks),
                       layout)
    end
    (isempty(parts) || (length(parts) == 1 && all(iszero, only(parts).o))) &&
        return nothing
    return _vectorLike(q.offsets, parts)
end

# The factor groups on the kept blocks (`_keptGroup`), those whose supports
# became one merged, by support, field and kind, in order of first
# appearance; with `equalitiesWithin` an equality group that reaches the
# other blocks is left out, as every group is with `within`.
function _keptGroups(q::Quadratic, layout::BlockLayout, map::Vector{Int}, v,
                     within::Bool, equalitiesWithin::Bool = false
                     )::Union{Nothing, Vector{<:LowRank}}
    q.lowRank === nothing && return nothing
    groups = LowRank[]
    for group in q.lowRank
        kept = _keptGroup(q, layout, map, group, v,
                          within || (equalitiesWithin && group.hard))
        kept === nothing || push!(groups, kept)
    end
    isempty(groups) && return nothing
    keys = [(group.support, _onCoordinates(layout, group), group.hard)
            for group in groups]
    distinct = unique(keys)
    length(distinct) == length(groups) &&
        return _vectorLike(q.lowRank, groups)
    return _vectorLike(q.lowRank,
                       [_concatenateGroups(groups[findall(==(key), keys)])
                        for key in distinct])
end

# One factor group on the kept blocks: its rows there, re-sorted as placement
# re-sorts them (`_placedRows`), and its offsets β + U_Eᴴv where it reaches
# the other blocks E and fixed values v are given (v is zero on the kept
# blocks, so the measurement reads E alone). Nothing where it has no kept
# block, or, with `within`, where it reaches another.
function _keptGroup(q::Quadratic, layout::BlockLayout, map::Vector{Int},
                    group::LowRank, v,
                    within::Bool)::Union{Nothing, LowRank}
    support = something(group.support, collect(_allBlocks(q.layout)))
    blocks = filter(k -> map[k] > 0, support)
    reaches = length(blocks) < length(support)
    (isempty(blocks) || (within && reaches)) && return nothing
    # A complex group of a mixed quadratic is on its blocks' coordinates.
    sizes = _onCoordinates(q.layout, group) ? _coordinateSizes(q.layout) :
                                              q.layout.sizes
    targets = sort(map[blocks])
    start, rows = _stackingStarts(Dict(map[k] => sizes[k] for k in blocks),
                                  targets)
    source, _ = _stackingStarts(sizes, support)
    copies = Tuple{UnitRange{Int}, UnitRange{Int}}[]
    for k in blocks
        _extendRuns!(copies, source[k]+1:source[k]+sizes[k],
                     start[map[k]]+1:start[map[k]]+sizes[k])
    end
    U = similar(group.U, rows, size(group.U, 2))
    for (from, to) in copies
        view(U, to, :) .= view(group.U, from, :)
    end
    β = copy(group.β)
    (v === nothing || !reaches) || (β .+= _measure(q.layout, group, v))
    return LowRank{eltype(group)}(_GivenParts(), U, β, copy(group.C),
                                  targets, group.hard)
end

# The couplings between two kept blocks, moved to them as placement moves a
# coupling: where the new order reverses its blocks, its maps and ports
# swapped and ξ conjugated as a sum adds it, into zeros (`_addCouplingValues!`),
# so that retraction after embedding gives a sum's values bit for bit, the
# signs of zeros included.
function _keptCouplings(q::Quadratic, layout::BlockLayout,
                        map::Vector{Int}
                        )::Union{Nothing, Vector{<:PointwiseCoupling}}
    q.couplings === nothing && return nothing
    # The blocks' starts: rows, or a mixed layout's coordinates.
    starts = isMixed(layout) ? _coordinateStarts(layout) : layout.offsets
    couplings = PointwiseCoupling[]
    for x in q.couplings
        k, l = map[x.k], map[x.l]
        (k > 0 && l > 0) || continue
        rows, cols, ξ, ports = k < l ?
            (x.rows, x.cols, copy(x.ξ), x.ports) :
            (x.cols, x.rows,
             _addCouplingValues!(fill!(similar(x.ξ), 0), 1, x.ξ, true),
             reverse(x.ports))
        k, l = minmax(k, l)
        push!(couplings,
              _coupling(k, l, rows, cols, ξ,
                        _globalIndices(starts, k, l, rows, cols, ξ)...,
                        ports))
    end
    return isempty(couplings) ? nothing : _vectorLike(q.couplings, couplings)
end

# The values `at` fixes, copied in q's element type to its device, zero on
# the kept blocks.
function _fixedValues(q::Quadratic{T}, kept::Vector{Int}, at::AbstractVector,
                      like)::AbstractVector where {T}
    v = _copyAs(T, at, like)
    foreach(k -> (view(v, blockRange(q, k)) .= 0), kept)
    return v
end

# The value at v (zero where v is nothing) of the parts of q on the blocks
# `others` alone (`_retractedParts` with `within`): what retract adds to c.
# Zero, without a product, where they hold no part.
function _fixedValue(q::Quadratic{T}, others::Vector{Int}, v,
                     like)::real(T) where {T}
    isempty(others) && return zero(real(T))
    parts = _retractedParts(q, others, nothing, true)
    all(part -> getfield(parts, part) === nothing,
        (:b, :D, :offsets, :lowRank, :couplings, :rules)) &&
        return zero(real(T))
    labels = _checkLabels(nothing, length(others))
    (; pointwise, ruleStructure) = _quadraticStructures(
        parts.layout, labels, parts.lowRank, parts.couplings, parts.rules,
        like)
    build = Base.inferencebarrier(Quadratic{T})
    alone = build(_GivenParts(), parts.layout, labels, 0, parts.b, parts.D,
                  parts.offsets, parts.lowRank, parts.couplings, pointwise,
                  parts.rules, ruleStructure)
    n = _dimension(parts.layout)
    x = v === nothing ?
        (like === nothing ? zeros(T, n) : fill!(similar(like, T, n), 0)) :
        _keptRows(v, parts.runs, n)
    return evaluate(alone, x)
end

# b on the kept blocks, less, with fixed values v, the products with v of
# the couplings between the kept blocks and the others: the couplings and
# rule terms of q alone applied to v (`_couplingsAlone`), whose rows on the
# kept blocks, where v is zero, only those couplings reach.
function _fixedLinear(q::Quadratic, parts::NamedTuple, v,
                      kept::Vector{Int})::Union{Nothing, AbstractVector}
    (v === nothing || (q.couplings === nothing && !_splitsFields(q, kept))) &&
        return parts.b
    y = _keptRows(applyA(_couplingsAlone(q), v), parts.runs,
                  _dimension(parts.layout))
    return parts.b === nothing ? (y .= zero(eltype(y)) .- y) :
                                 (parts.b .-= y)
end

# Whether retracting q onto `kept` leaves a rule over variable fields with
# some of its fields, its cross terms with the others through the rule then
# going into b (`_fixedLinear`).
_splitsFields(q::Quadratic, kept::Vector{Int})::Bool =
    q.rules !== nothing &&
    any(term -> 0 < count(in(kept), term.blocks) < length(term.blocks),
        q.rules)

# q's couplings and rule terms alone, on its layout (its parts shared): the
# quadratic whose product with fixed values gives the couplings' products.
# Without rule terms, on a layout of one field, the couplings' structure is
# q's own and is not planned again (`_withCouplingsOf`): the plan's search
# was most of a retraction at fixed values (developer notes §9, "Nothing
# computed twice").
function _couplingsAlone(q::Quadratic{T})::Quadratic{T} where {T}
    q.rules === nothing && !isMixed(q.layout) &&
        q.pointwise isa PointwiseStructure && return _withCouplingsOf(q)
    labels = _checkLabels(nothing, blockCount(q))
    (; pointwise, ruleStructure) = _quadraticStructures(
        q.layout, labels, nothing, q.couplings, q.rules, _deviceArray(q))
    build = Base.inferencebarrier(Quadratic{T})
    return build(_GivenParts(), q.layout, labels, 0, nothing, nothing,
                 nothing, nothing, q.couplings, pointwise, q.rules,
                 ruleStructure)
end
