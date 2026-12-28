# Placement and linear combinations of quadratics (developer notes §4). The
# types (PlacedQuadratic and SumPlan) are in src/types.jl.
#
# A Lagrangian is assembled from smaller quadratics, each built on the blocks
# it involves and placed into the Lagrangian's container: block k of a term
# becomes block into[k] of the container. Placement relabels blocks and
# re-sorts row blocks by copying, so it never pads with zeros and never rounds
# U or β.

# -----------------------------------------------------------------------------
# Placement
# -----------------------------------------------------------------------------

"""
    place(q, into)

The term `q` placed into a container with more (or reordered) blocks: block k
of `q` becomes block `into[k]` of the container. `into` is injective and may
reorder blocks; every target block must have the size (and in a mixed
container the field) of its source block, which [`weightedSum`](@ref)
checks. Placement is lazy: nothing is copied until
`weightedSum` (or [`embed`](@ref)) forms the sum, where a factor group's
support maps through `into` and its row blocks are re-sorted by copying, and a
coupling between blocks (k, l) moves to (into[k], into[l]), its maps swapped
and ξ conjugated if that reverses their order.
"""
function place(q::Quadratic, into::AbstractVector{<:Integer})::PlacedQuadratic
    targets = collect(Int, into)
    length(targets) == blockCount(q) || throw(DimensionMismatch(
        "into has $(length(targets)) entries; the quadratic has " *
        "$(blockCount(q)) blocks"))
    all(>=(1), targets) || throw(ArgumentError(
        "blocks are numbered from 1; got into = $targets"))
    allunique(targets) || throw(ArgumentError(
        "into must be injective (one target block per block); got $targets"))
    return PlacedQuadratic(q, targets)
end

Base.show(io::IO, term::PlacedQuadratic)::Nothing =
    print(io, "place(", term.q, ", ", term.into, ")")

"""
    embed(q, blockSizes, into; fields = nothing)

`q` as a quadratic on the layout `blockSizes` (with `fields`, a mixed one's,
[`BlockLayout`](@ref)), with block k of `q` as block `into[k]`:
`weightedSum([1], [place(q, into)]; blockSizes, fields)`. Exact (copies
only).
"""
embed(q::Quadratic, blockSizes::AbstractVector{<:Integer},
      into::AbstractVector{<:Integer}; fields = nothing)::Quadratic =
    weightedSum([1], [place(q, into)]; blockSizes, fields)

# -----------------------------------------------------------------------------
# Weighted sums
# -----------------------------------------------------------------------------

"""
    weightedSum(α, terms; blockSizes = nothing, fields = nothing)

A new quadratic `Σₜ αₜ qₜ`, formed in one pass. `α` holds one real scalar per
term (on the host), so the result stays Hermitian. A term is a `Quadratic` on
the container's layout or a placed one, [`place`](@ref)`(q, into)`; the
container is `blockSizes` if given (with `fields`, a mixed layout,
[`BlockLayout`](@ref)), and otherwise the common layout of the terms that
are not placed (required when every term is placed). In a mixed container
each term's blocks go onto blocks of their fields: a mixed term's by its
fields, a real term's onto real blocks and a pure complex term's onto
complex blocks, where it adds what [`realified`](@ref)`(q)` would. The parts
combine as follows:

- c: Σₜ αₜcₜ.
- b and D: each term's blocks are added into their target ranges. A part is
  present in the result if any term has it, zero elsewhere.
- Factor groups: a placed group's support maps through `into` and its row
  blocks are re-sorted by copying. Groups with equal supports merge in order
  of first appearance, with their columns in term order,

      U = [U₁ U₂ …],   β = [β₁; β₂; …],   C = blockdiag(α₁C₁, α₂C₂, …),

  so ranks add and the weights touch only the cores: U and β are copied, never
  rounded, and a term on one auxiliary block costs only that block's rows. In
  a mixed sum groups merge by support and field: a complex group, on the
  coordinates of its support, and a real one, on its rows, stay apart.
- Couplings: a coupling between (k, l) moves to (into[k], into[l]), its maps
  swapped and ξ conjugated if that reverses their order. Couplings with equal
  patterns merge, ξ = Σₜ αₜξₜ, so a Lagrangian over many constraints that
  share a pattern stores one coupling; the others are appended in order of
  first appearance.
- Rule terms: a rule term on block k moves to block into[k], and one over
  variable fields to the blocks its own go to, which stay in order; the
  blocks between two of them are fields of the rule too, of its pixels,
  which the term's parameter does not reach. Terms on one container block
  must share their rule (the same object or an equal one, `===` or `==`),
  and their parameters combine, ϑ = Σₜ αₜϑₜ (R is linear in ϑ); the rule
  itself is shared, not copied. Terms whose blocks overlap meet in one
  rule over the blocks of them all, each parameter at its own fields'
  ports and zero elsewhere: x's rule beside a rule over x and a variable
  field is the rule over both, which is how a field enters, and a lifted
  copy between x and the second field takes its place beside the first
  (developer notes §11, "The rule over variable fields").
- Equality groups ([`Equalities`](@ref)): every term's are the sum's,
  whatever its weight (they hold the variable and are no part of the
  function). They merge by support as the factor groups do, among
  themselves and apart from those, their columns in term order and their
  cores zero; all together the sum's must be independent, as any
  quadratic's, so that an equality is stated by one term.

Every term keeps its columns and couplings even when its weight is zero, so
the structure of the sum depends only on the structure of the terms, which is
what [`weightedSum!`](@ref) relies on. A term with an undefined rule (a
`:rule` label without a rule term) throws [`RuleUndefinedError`](@ref). The
sum lives where the terms do; terms on different devices meet on the GPU,
with a warning.
"""
function weightedSum(α::AbstractVector{<:Real}, terms;
                     blockSizes = nothing, fields = nothing)::Quadratic
    # On a GPU if any term is there.
    terms = _termsOnDeviceOf(_meetingArray("weightedSum", terms), terms)
    return _weightedSum(α, _sumPlan(α, terms, blockSizes, "weightedSum";
                                    fields))
end

"""
    weightedSum(α, plan::SumPlan)

The sum `Σₜ αₜ qₜ` of a plan's terms with the weights `α`, as a new quadratic:
the structure that [`weightedSum!`](@ref)`(dest, α, plan)` needs in `dest`.
"""
function weightedSum(α::AbstractVector{<:Real}, plan::SumPlan)::Quadratic
    _checkWeights(α, plan)
    return _weightedSum(α, plan)
end

"""
    weightedSum!(dest, α, terms)

Overwrite `dest` with `Σₜ αₜ qₜ`, reusing its storage: the in-place version of
[`weightedSum`](@ref), for reassembling a Lagrangian at new multipliers. `dest`
provides the container layout and must have the structure that `weightedSum`
produces: a linear part if any term has one, a diagonal if any has one, the same
factor groups (supports and ranks, in order), the same coupling patterns in
order, and the same rule terms (blocks and rules), with a parameter that has an
improper part ([`ImproperParameter`](@ref)) wherever a term's on that block has
one; parts that no term has are zero-filled. `dest` may be one of the terms.
Every check runs before anything is written, so a failed call leaves `dest`
unchanged. The result is `weightedSum`'s rounded once to `dest`'s element type:
a part that `dest` holds in another type, or in storage a term shares, is summed
in fresh storage first. Terms on another device than `dest` are copied to its
device, with a warning.
"""
function weightedSum!(dest::Quadratic, α::AbstractVector{<:Real},
                      terms)::Quadratic
    _checkRules(dest, "weightedSum!")
    like = _deviceArray(dest)
    _allOnDeviceOf(like, terms) || _warnDeviceCopy(
        "weightedSum!",
        "some terms are on another device than dest, so they are copied to " *
        _deviceName(like))
    terms = _termsOnDeviceOf(like, terms)
    return _weightedSum!(dest, α,
                         _sumPlan(α, terms, dest.layout, "weightedSum!"))
end

"""
    weightedSum!(dest, α, plan::SumPlan)

[`weightedSum!`](@ref) with the structure of the sum taken from a plan built
once by [`sumPlan`](@ref), so that reassembling at new weights rebuilds
nothing: the terms are those the plan refers to, with the values they hold at
the call. `dest` must have the plan's structure, merged columns counted once
([`weightedSum`](@ref)`(α, plan)` builds one), and is checked as for a list
of terms before anything is written. On another device than the plan's
terms, `dest` receives the sum formed with copies of them, with a warning.
"""
function weightedSum!(dest::Quadratic, α::AbstractVector{<:Real},
                      plan::SumPlan)::Quadratic
    _checkRules(dest, "weightedSum!")
    _checkWeights(α, plan)
    like = _deviceArray(dest)
    if !_allOnDeviceOf(like, plan.terms)
        _warnDeviceCopy(
            "weightedSum!",
            "the plan's terms are on another device than dest, so they are " *
            "copied to " * _deviceName(like))
        plan = _withParts(plan;
                          terms = Quadratic[_movedTo(like, q)
                                            for q in plan.terms])
    end
    return _weightedSum!(dest, α, plan)
end

"""
    sumPlan(terms; blockSizes = nothing, fields = nothing,
            fixedColumns = nothing)

The structure of the weighted sums of `terms` (quadratics, or placed ones,
[`place`](@ref)), worked out once: [`weightedSum!`](@ref)`(dest, α, plan)` then
reassembles at any weights without rebuilding it, and
[`weightedSum`](@ref)`(α, plan)` builds the destination. The container is
`blockSizes` (with `fields`) if given, and otherwise the common layout of the
terms that are not placed. The plan refers to the terms themselves, so the
sums read the values the terms hold when the sums are formed; terms on
different devices meet on the GPU, with a warning, and the plan then refers
to the copies.

`fixedColumns`, one entry per term, names the columns of the term's factor
groups that its owner promises never to write: `nothing` for none, `:all` for
a term that never changes (an objective), a list of columns of the term's
only group, or one list per group. Fixed columns of one container group that
are equal entry for entry, offsets included, merge into one column, in the
place of its first occurrence, and their cores are summed,

    C = Pᵀ blockdiag(α₁C₁, α₂C₂, …) P,

with P the 0/1 map from the stacked columns to the merged ones; U and β are
copied, never rounded. Summing the weights of equal columns in the core is
exact in the factored part, and more accurate than carrying every copy into a
solve, where cancelling weights would make a nearly singular block. The
comparison runs here, once: a column not declared fixed never merges, so
values written later cannot invalidate the plan, and the promise itself is
not checked at run time. Without `fixedColumns` nothing merges, and the sums
are those of `weightedSum(α, terms)`.

The diagonal's parts with offsets ([`OffsetDiagonal`](@ref)) merge the same
way, always: when some term has offsets, every term's diagonal parts (a
diagonal without offsets being a part with zero offsets) merge into the first
part whose offsets agree with theirs, entry for entry, on the blocks both
cover, and parts that differ stay apart. A sum's part then has its members'
entries, weighted and added, and their offsets, copied: nothing is divided,
as merging two different offsets would need Σαₜdₜoₜ/Σαₜdₜ. As with fixed
columns, the offsets are compared once, here, and must not change afterwards.
"""
function sumPlan(terms; blockSizes = nothing, fields = nothing,
                 fixedColumns = nothing)::SumPlan
    terms = _termsOnDeviceOf(_meetingArray("sumPlan", terms), terms)
    plan = _sumPlan(nothing, terms, blockSizes, "sumPlan"; fields)
    fixedColumns === nothing && return plan
    length(fixedColumns) == length(plan.terms) || throw(DimensionMismatch(
        "fixedColumns has $(length(fixedColumns)) entries for " *
        "$(length(plan.terms)) terms"))
    fixed = [_fixedColumns(q, entry, t)
             for (t, (q, entry)) in enumerate(zip(plan.terms, fixedColumns))]
    merges = Union{Nothing, _ColumnMerge}[
        _columnMerge(plan, support, members, fixed)
        for (support, members) in plan.groups]
    return _withParts(plan; merges)
end

function Base.show(io::IO, plan::SumPlan)::Nothing
    merged = count(!isnothing, plan.merges)
    groups, couplings, parts =
        length(plan.groups), length(plan.couplings), length(plan.offsets)
    print(io, "SumPlan(", length(plan.terms), " terms on blocks of sizes ",
          plan.layout.sizes, ", ", groups, " factor group",
          groups == 1 ? "" : "s", " of ranks ",
          [_planRank(plan, g) for g in eachindex(plan.groups)])
    merged > 0 && print(io, " (", merged, " with merged columns)")
    print(io, ", ", couplings, " coupling pattern", couplings == 1 ? "" : "s")
    parts == 0 || print(io, ", ", parts, " diagonal part",
                        parts == 1 ? "" : "s", " with offsets")
    isempty(plan.rules) || print(io, ", rule terms on blocks ",
                                 [length(blocks) == 1 ? first(blocks) :
                                  blocks for (blocks, _) in plan.rules])
    print(io, ")")
end

# -----------------------------------------------------------------------------
# Scaling and operators
# -----------------------------------------------------------------------------

"""
    scale!(α, q)
    scale(α, q)

Multiply `q` by the real scalar `α`, in place or into a copy. The factored
part is scaled through its cores `C_g` only, a diagonal with offsets through
its parts' entries, the offsets staying, and a rule term through its
parameter.
"""
function scale!(α::Real, q::Quadratic)::Quadratic
    _checkRules(q, "scale!")
    q.c *= α
    q.b === nothing || (q.b .*= α)
    if q.offsets === nothing
        q.D === nothing || (q.D.diag .*= α)
    else                          # the parts' entries; the offsets stay
        foreach(part -> (part.d .*= α), q.offsets)
        _sumEntries!(q.D.diag, q.offsets)
    end
    q.lowRank === nothing || foreach(group -> group.C .*= α, q.lowRank)
    q.couplings === nothing || foreach(x -> x.ξ .*= α, q.couplings)
    for term in something(q.rules, ())
        combineParameters!(term.ϑ, [α], [term.ϑ])
    end
    return q
end

scale(α::Real, q::Quadratic)::Quadratic = scale!(α, copy(q))

@doc (@doc scale!) scale

# One layout only: quadratics on different layouts combine through place and
# weightedSum, which say where each block goes.
Base.:+(q1::Quadratic, q2::Quadratic)::Quadratic =
    weightedSum([1, 1], [q1, q2])
Base.:-(q1::Quadratic, q2::Quadratic)::Quadratic =
    weightedSum([1, -1], [q1, q2])
Base.:-(q::Quadratic)::Quadratic = scale(-1, q)
Base.:*(α::Real, q::Quadratic)::Quadratic = scale(α, q)
Base.:*(q::Quadratic, α::Real)::Quadratic = scale(α, q)

# =============================================================================
# Helpers
# =============================================================================

# -----------------------------------------------------------------------------
# The structure of a sum
# -----------------------------------------------------------------------------

# The terms of a weighted sum on the device of `like` (as they are when it is
# nothing, or when one is not a quadratic, which _sumPlan refuses): those
# elsewhere are copied there by adapt (`_movedTo`), structures included.
_termsOnDeviceOf(::Nothing, terms)::Union{AbstractVector, Tuple} = terms
function _termsOnDeviceOf(like::AbstractArray,
                          terms)::Union{AbstractVector, Tuple}
    all(term -> term isa Union{Quadratic, PlacedQuadratic}, terms) ||
        return terms
    return [_termOnDeviceOf(like, term) for term in terms]
end
_termOnDeviceOf(like::AbstractArray, q::Quadratic)::Quadratic =
    _movedTo(like, q)
_termOnDeviceOf(like::AbstractArray,
                term::PlacedQuadratic)::PlacedQuadratic =
    place(_movedTo(like, term.q), term.into)

_termQuadratic(term::Quadratic)::Quadratic = term
_termQuadratic(term::PlacedQuadratic)::Quadratic = term.q

# The plan of a sum, without merged columns; α, when given, only for the
# check that there is one weight per term.
function _sumPlan(α, terms, blockSizes, operation::String;
                  fields = nothing)::SumPlan
    terms = collect(terms)        # a tuple or a generator of terms, too
    isempty(terms) && throw(ArgumentError("need at least one quadratic"))
    α === nothing || length(α) == length(terms) || throw(DimensionMismatch(
        "$(length(α)) weights for $(length(terms)) quadratics"))
    all(term -> term isa Union{Quadratic, PlacedQuadratic}, terms) ||
        throw(ArgumentError(
            "every term must be a Quadratic or a placed one (see place)"))
    quadratics = Quadratic[_termQuadratic(term) for term in terms]
    foreach(q -> _checkRules(q, operation), quadratics)
    layout = _containerLayout(terms, blockSizes, fields)
    foreach(q -> _checkTermKind(q, layout), quadratics)
    K = blockCount(layout)
    maps = map(terms) do term
        term isa Quadratic && return collect(1:K)
        for (k, target) in enumerate(term.into)
            target <= K || throw(ArgumentError(
                "block $k of a placed term goes to block $target, but the " *
                "container has $K blocks"))
            # Coordinates: a pure complex term's block fills twice its
            # size in rows of a mixed container (the fields are checked
            # below).
            blockSize(term.q, k) == blockSize(layout, target) ||
                throw(DimensionMismatch(
                    "block $k of a placed term has size " *
                    "$(blockSize(term.q, k)), but container block " *
                    "$target has size $(blockSize(layout, target))"))
        end
        return term.into
    end
    foreach(((q, map),) -> _checkTermFields(q, map, layout),
            zip(quadratics, maps))
    onContainer = [q.layout == layout && maps[t] == 1:K
                   for (t, q) in enumerate(quadratics)]

    groups = Tuple{Vector{Int}, Vector{_GroupMember}}[]
    couplings = Tuple{_CouplingPattern, Vector{Tuple{Int, Int, Bool}}}[]
    # Positions in the lists, by support (and, in a mixed sum, by whether
    # the group is complex, on coordinates; equality groups apart from the
    # others) and by pattern.
    groupOf = Dict{Tuple{Vector{Int}, Bool, Bool}, Int}()
    couplingOf = Dict{_CouplingPattern, Int}()
    for (t, q) in enumerate(quadratics)
        for (g, group) in enumerate(something(q.lowRank, ()))
            onCoordinates = _onCoordinates(layout, group)
            # A complex group's rows are coordinates.
            source, target = onCoordinates ?
                (_coordinateLayout(q.layout), _coordinateLayout(layout)) :
                (q.layout, layout)
            support, copies = _placedRows(source, target, group.support,
                                          maps[t])
            i = get!(groupOf, (support, onCoordinates, group.hard)) do
                push!(groups, (support, _GroupMember[]))
                length(groups)
            end
            push!(groups[i][2], (t, g, copies))
        end
        for (j, x) in enumerate(something(q.couplings, ()))
            k, l = maps[t][x.k], maps[t][x.l]
            pattern, reversed =
                k < l ? ((k, l, x.rows, x.cols, x.ports), false) :
                        ((l, k, x.cols, x.rows, reverse(x.ports)), true)
            i = get!(couplingOf, pattern) do
                push!(couplings, (pattern, Tuple{Int, Int, Bool}[]))
                length(couplings)
            end
            push!(couplings[i][2], (t, j, reversed))
        end
    end
    merges = Union{Nothing, _ColumnMerge}[nothing for _ in groups]
    offsets = _offsetPlan(quadratics, layout, maps)
    return SumPlan(layout, quadratics, maps, onContainer,
                   any(q -> q.b !== nothing, quadratics),
                   any(q -> q.D !== nothing, quadratics), groups, merges,
                   couplings, offsets,
                   _rulePlan(quadratics, maps, layout))
end

_checkWeights(α, plan::SumPlan)::Nothing =
    length(α) == length(plan.terms) ? nothing : throw(DimensionMismatch(
        "$(length(α)) weights for a plan of $(length(plan.terms)) terms"))

# The plan with other terms (the same terms on another device) or merges.
_withParts(plan::SumPlan; terms = plan.terms, merges = plan.merges)::SumPlan =
    SumPlan(plan.layout, terms, plan.maps, plan.onContainer, plan.hasLinear,
            plan.hasDiagonal, plan.groups, merges, plan.couplings,
            plan.offsets, plan.rules)

# The rank of group g of the sum: its members' columns, merged columns once.
function _planRank(plan::SumPlan, g::Integer)::Int
    merge = plan.merges[g]
    merge === nothing || return length(merge.sources)
    return sum(member -> _rank(plan.terms[member[1]].lowRank[member[2]]),
               plan.groups[g][2])
end

# The fixed columns of each factor group of term t, from its entry of
# fixedColumns (see sumPlan), checked against its groups.
function _fixedColumns(q::Quadratic, entry, t::Integer)::Vector{Vector{Int}}
    groups = something(q.lowRank, ())
    entry === nothing && return [Int[] for _ in groups]
    entry === :all && return [collect(1:_rank(group)) for group in groups]
    entry isa AbstractVector || throw(ArgumentError(
        "fixedColumns[$t] must be nothing, :all, a list of columns or one " *
        "list per factor group; got $(repr(entry))"))
    if entry isa AbstractVector{<:Integer}
        isempty(entry) && return [Int[] for _ in groups]
        length(groups) == 1 || throw(ArgumentError(
            "term $t has $(length(groups)) factor groups, so " *
            "fixedColumns[$t] needs one list of columns per group"))
        lists = [entry]
    else
        length(entry) == length(groups) || throw(ArgumentError(
            "term $t has $(length(groups)) factor groups, but " *
            "fixedColumns[$t] has $(length(entry)) lists"))
        lists = entry
    end
    return map(zip(groups, lists)) do (group, list)
        list isa AbstractVector{<:Integer} || throw(ArgumentError(
            "fixedColumns[$t] must list column numbers; got $(repr(list))"))
        columns = collect(Int, list)
        (all(j -> 1 <= j <= _rank(group), columns) && allunique(columns)) ||
            throw(ArgumentError(
                "fixedColumns[$t] names the columns $columns of a factor " *
                "group of rank $(_rank(group))"))
        columns
    end
end

# How the stacked columns of one group of the sum merge: fixed columns that
# are equal entry for entry in the stacking of the container support, offsets
# included, become one, in the place of the first; nothing when no two merge.
# Compared once, on the device of the terms (the offsets on the host).
function _columnMerge(plan::SumPlan, support, members,
                      fixed)::Union{Nothing, _ColumnMerge}
    rows = _groupRows(plan, support, members)
    # (merged column, offset, values) of the fixed columns.
    candidates = Tuple{Int, Number, AbstractVector}[]
    columns = Vector{Int}[]
    sources = Tuple{Int, Int}[]
    for (m, (t, g, copies)) in enumerate(members)
        group = plan.terms[t].lowRank[g]
        offsets = _onHost(group.β)
        map = Int[]
        for j in 1:_rank(group)
            k = 0
            if j in fixed[t][g]
                values = _containerColumn(group, j, copies, rows)
                for (merged, offset, other) in candidates
                    if offset == offsets[j] && all(values .== other)
                        k = merged
                        break
                    end
                end
                k == 0 && push!(candidates,
                                (length(sources) + 1, offsets[j], values))
            end
            if k == 0
                push!(sources, (m, j))
                k = length(sources)
            end
            push!(map, k)
        end
        push!(columns, map)
    end
    length(sources) == sum(length, columns; init = 0) && return nothing
    return _ColumnMerge(columns, sources)
end

# Column j of a group in the stacking of the container support of its group
# in the sum.
function _containerColumn(group, j::Integer, copies,
                          rows::Integer)::AbstractVector
    column = fill!(similar(group.U, eltype(group.U), rows), 0)
    for (from, to) in copies
        view(column, to) .= view(group.U, from, j)
    end
    return column
end

# The container: blockSizes (with fields) if given, or a layout given as
# such (an in-place sum's dest's), and otherwise the common layout of the
# terms that are not placed. Unplaced terms must be on the container.
function _containerLayout(terms, blockSizes, fields = nothing)::BlockLayout
    plain = [term.layout for term in terms if term isa Quadratic]
    if blockSizes isa BlockLayout
        layout = blockSizes
    elseif blockSizes !== nothing
        layout = BlockLayout(blockSizes; fields)
    else
        isempty(plain) && throw(ArgumentError(
            "every term is placed, so the container is unknown; pass " *
            "blockSizes"))
        fields === nothing || throw(ArgumentError(
            "fields come with blockSizes, the container they describe"))
        layout = first(plain)
    end
    all(==(layout), plain) || throw(DimensionMismatch(
        "the quadratics have different block layouts (" *
        join(unique(string(l) for l in plain), ", ") *
        (blockSizes === nothing ? "" : ", and the container $layout") *
        "); place them into one container with place and weightedSum"))
    return layout
end

# The fields of a term against the container's: a mixed term goes into a
# mixed container (`_checkTermKind`), each block onto a block of its field; a
# real term onto real blocks, and a pure complex one onto complex blocks,
# where it adds what its realification would (`_complexTerm`).
function _checkTermKind(q::Quadratic, layout::BlockLayout)::Nothing
    isMixed(q) && !isMixed(layout) && throw(ArgumentError(
        "a mixed quadratic is summed into a container without fields; give " *
        "the container's fields"))
    return nothing
end

function _checkTermFields(q::Quadratic, map, layout::BlockLayout)::Nothing
    isMixed(layout) || return nothing
    for (k, target) in enumerate(map)
        blockField(q, k) === blockField(layout, target) ||
            throw(ArgumentError(
                "block $k of a term is $(blockField(q, k)), but container " *
                "block $target is $(blockField(layout, target))"))
    end
    return nothing
end

# Whether q is a pure complex term of a mixed sum: its vectors are complex
# coordinates, each on two rows of the container, so its parts over x go
# there realified (`_addPlaced!`), its groups and couplings as they are,
# complex on coordinates as the container keeps them.
_complexTerm(layout::BlockLayout, q::Quadratic)::Bool =
    isMixed(layout) && !isMixed(q) && eltype(q) <: Complex

# The element type of a sum: the terms' promoted, real for a mixed one.
function _sumEltype(plan::SumPlan)::Type
    T = mapreduce(eltype, promote_type, plan.terms)
    return isMixed(plan.layout) ? real(T) : T
end

# α times term t's part v over x (b, D's entries, an offset part's weights
# or centres), on its blocks `blocks`, added into the container's rows (or
# copied, `add = false`), run by run. A pure complex term of a mixed sum puts
# each coordinate on its two rows: a complex value as its real and
# imaginary parts, a real weight on both.
function _addPlaced!(out::AbstractVector, α::Real, v::AbstractVector,
                     plan::SumPlan, t::Integer, blocks;
                     add::Bool = true)::AbstractVector
    q = plan.terms[t]
    if !_complexTerm(plan.layout, q)
        for (from, to) in _placedRuns(q.layout, plan.layout, plan.maps[t],
                                      blocks)
            add ? (view(out, to) .+= α .* view(v, from)) :
                  copyto!(view(out, to), view(v, from))
        end
        return out
    end
    rows = BlockLayout(_Rows(), 2 .* q.layout.sizes, nothing)
    for (from, to) in _placedRuns(rows, plan.layout, plan.maps[t], blocks)
        w = view(v, (first(from) + 1) ÷ 2 : last(from) ÷ 2)
        reRows, imRows = view(out, to[1:2:end]), view(out, to[2:2:end])
        if eltype(v) <: Complex && add
            reRows .+= α .* real.(w)
            imRows .+= α .* imag.(w)
        elseif eltype(v) <: Complex
            reRows .= real.(w)
            imRows .= imag.(w)
        elseif add
            reRows .+= α .* w
            imRows .+= α .* w
        else
            reRows .= w
            imRows .= w
        end
    end
    return out
end

# Whether the members of a group of the sum are complex groups of a mixed
# sum, on coordinates, and the rows of the group: the coordinates of its
# support then, and otherwise its rows.
function _onCoordinates(plan::SumPlan, members)::Bool
    t, g, _ = first(members)
    return _onCoordinates(plan.layout, plan.terms[t].lowRank[g])
end
_groupRows(plan::SumPlan, support, members)::Int =
    _onCoordinates(plan, members) ?
        sum(k -> blockSize(plan.layout, k), support; init = 0) :
        _supportSize(plan.layout, support)

# A group's support in the container, sorted, and the row copies that
# re-sort its row blocks: pairs (rows of U_g, rows of the stacked target
# support), one per run of blocks that stay adjacent and in order.
function _placedRows(source::BlockLayout, target::BlockLayout, support,
                     map)::Tuple{Vector{Int}, _RangePairs}
    targets = map[support]
    sorted = sort(targets)
    start, _ = _stackingStarts(target.sizes, sorted)
    copies = Tuple{UnitRange{Int}, UnitRange{Int}}[]
    sourceRow = 0
    for (k, t) in zip(support, targets)
        size = source.sizes[k]
        _extendRuns!(copies, sourceRow+1:sourceRow+size,
                     start[t]+1:start[t]+size)
        sourceRow += size
    end
    return sorted, copies
end

# The rows of a term's blocks `blocks` (in order) in its flat x and in the
# container's, placed by `map`: pairs of ranges, one per run of blocks that
# stay adjacent and in order (one pair for a term on the container), so that
# a part over the flat x is summed or copied one run at a time, not one block
# at a time.
function _placedRuns(source::BlockLayout, target::BlockLayout, map,
                     blocks)::_RangePairs
    runs = Tuple{UnitRange{Int}, UnitRange{Int}}[]
    foreach(k -> _extendRuns!(runs, blockRange(source, k),
                              blockRange(target, map[k])), blocks)
    return runs
end

# Rows `from` going to rows `to`, added to `runs`: the last run extended when
# both follow on from it, a new run otherwise.
function _extendRuns!(runs::_RangePairs, from::UnitRange{Int},
                      to::UnitRange{Int})::_RangePairs
    if !isempty(runs) && first(from) == last(runs[end][1]) + 1 &&
       first(to) == last(runs[end][2]) + 1
        runs[end] = (first(runs[end][1]):last(from),
                     first(runs[end][2]):last(to))
    else
        push!(runs, (from, to))
    end
    return runs
end

# -----------------------------------------------------------------------------
# The values of a sum
# -----------------------------------------------------------------------------

# The sum of a plan's terms as a new quadratic, and into dest after checking
# its structure against the plan (every check before anything is written).
# A new sum forms each part once, in the element type of the terms that have
# it, then converts it to the sum's T where that differs (as the constructor
# converts given parts), and gives the parts to the quadratic as they are: it
# builds only the labels and structures, and keeps the terms' parts as they
# are summed (no completed squares). Until 2026-12-12 the parts went through
# the keyword constructor, which copied each again (developer notes §4).
function _weightedSum(α, plan::SumPlan)::Quadratic
    α = collect(α)
    T = _sumEltype(plan)
    RealT = real(T)
    c = _sumConstant(α, plan)
    b = _sumVectors(α, plan, _linearPart)
    b === nothing || eltype(b) === T || (b = _copyAs(T, b))
    if isempty(plan.offsets)
        d = _sumVectors(α, plan, _diagonalPart)
        d === nothing || eltype(d) === RealT || (d = _copyAs(RealT, d))
        D, offsets = d === nothing ? nothing : Diagonal(d), nothing
    else                             # the parts with offsets, merged as planned
        everyBlock = blockCount(plan.layout)
        D, offsets = _mergedDiagonal(
            plan.layout,
            [OffsetDiagonal(_sumOffsetPart(α, plan, members, T)...,
                            length(support) == everyBlock ? nothing : support)
             for (support, members) in plan.offsets])
    end
    lowRank = _sumGroups(α, plan, T)
    couplings = _sumCouplings(α, plan, T)
    rules = _sumRules(α, plan, T)
    labels = _checkLabels(nothing, blockCount(plan.layout))
    (; pointwise, ruleStructure) = _quadraticStructures(
        plan.layout, labels, lowRank, couplings, rules,
        _meetingArray("weightedSum", b, D, lowRank, couplings, rules))
    # Compiled for the parts that arrive (src/types.jl).
    build = Base.inferencebarrier(Quadratic{T})
    return build(_GivenParts(), plan.layout, labels, c, b, D, offsets,
                 lowRank, couplings, pointwise, rules, ruleStructure)
end

function _weightedSum!(dest::Quadratic, α, plan::SumPlan)::Quadratic
    α = collect(α)
    _checkDestination(dest, plan)

    # Every part is summed in the element type `_weightedSum` forms it in,
    # directly into dest where dest has that type and shares no storage
    # with a term, and otherwise in fresh storage copied over (`_freshSum`):
    # the result is then weightedSum's, rounded once to dest's type.
    T = _sumEltype(plan)
    aliased = any(q -> q === dest, plan.terms)
    c = _sumConstant(α, plan)
    _sumVectors!(dest.b, α, plan, _linearPart)
    if isempty(plan.offsets)
        _sumVectors!(dest.D === nothing ? nothing : dest.D.diag, α, plan,
                     _diagonalPart)
    else                                 # each part, then D as their sum
        fresh = aliased || eltype(dest) != T
        sums = [fresh ? _sumOffsetPart(α, plan, members, T) :
                        _sumOffsetPart!(part.d, part.o, α, plan, members)
                for (part, (_, members)) in zip(dest.offsets, plan.offsets)]
        if fresh
            foreach(((part, (d, o)),) -> (copyto!(part.d, d);
                                          copyto!(part.o, o)),
                    zip(dest.offsets, sums))
        end
        _sumEntries!(dest.D.diag, dest.offsets)
    end
    _sumGroups!(dest.lowRank, α, plan, aliased)
    _sumCouplings!(dest.couplings, α, plan)
    for (term, (blocks, members)) in zip(something(dest.rules, ()),
                                         plan.rules)
        # A complex block of a mixed sum keeps its parameter in Complex{T}.
        Tb = _isComplexBlock(dest.layout, first(term.blocks)) ? complex(T) :
                                                                 T
        if _freshParameter(term.ϑ, Tb)
            ϑ = _sumParameter(Tb, plan, members, blocks)
            _copyParameter!(term.ϑ,
                            _combineMembers!(ϑ, α, plan, members, blocks))
        else
            _combineMembers!(term.ϑ, α, plan, members, blocks) === term.ϑ ||
                error("internal: the sum's parameter on " *
                      "$(_blocksName(term)) is not dest's")
        end
    end
    dest.c = c
    return dest
end

# Whether dest has the structure of the plan's sum, and can hold it: every
# check of weightedSum! before anything is written.
function _checkDestination(dest::Quadratic, plan::SumPlan)::Nothing
    dest.layout == plan.layout || throw(DimensionMismatch(
        "dest has block sizes $(dest.layout.sizes); the sum has " *
        "$(plan.layout.sizes)"))
    dest.b === nothing && plan.hasLinear && throw(ArgumentError(
        "dest has no linear part, but the sum does"))
    dest.D === nothing && plan.hasDiagonal && throw(ArgumentError(
        "dest has no diagonal, but the sum does"))
    parts = [part.support === nothing ? collect(1:blockCount(dest.layout)) :
                                        part.support
             for part in something(dest.offsets, ())]
    parts == [support for (support, _) in plan.offsets] ||
        throw(ArgumentError(
            "dest's diagonal parts with offsets (by support) are $parts; " *
            "the sum has $([s for (s, _) in plan.offsets])"))
    groups = Pair{Vector{Int}, Int}[group.support => _rank(group)
                                    for group in something(dest.lowRank, ())]
    sumGroups = Pair{Vector{Int}, Int}[
        support => _planRank(plan, g)
        for (g, (support, _)) in enumerate(plan.groups)]
    groups == sumGroups || throw(ArgumentError(
        "dest's factor groups (support => rank) are $groups; the sum has " *
        "$sumGroups"))
    [_onCoordinates(dest.layout, group)
     for group in something(dest.lowRank, ())] ==
        [_onCoordinates(plan, members) for (_, members) in plan.groups] ||
        throw(ArgumentError(
            "dest's factor groups have other fields than the sum's"))
    [group.hard for group in something(dest.lowRank, ())] ==
        [plan.terms[first(members)[1]].lowRank[first(members)[2]].hard
         for (_, members) in plan.groups] ||
        throw(ArgumentError(
            "dest's equality groups are not the sum's"))
    patterns = [_pattern(x) for x in something(dest.couplings, ())]
    sumPatterns = [pattern for (pattern, _) in plan.couplings]
    patterns == sumPatterns || throw(ArgumentError(
        "dest's coupling patterns differ from the sum's (blocks, rows, " *
        "columns and ports, in order of first appearance)"))
    destRules = [(term.blocks, term.rule)
                 for term in something(dest.rules, ())]
    sumRules = [(blocks, _ruleTerm(plan.terms, first(members)).rule)
                for (blocks, members) in plan.rules]
    (length(destRules) == length(sumRules) &&
     all(((a, b),) -> a[1] == b[1] && _sameRule(a[2], b[2]),
         zip(destRules, sumRules))) || throw(ArgumentError(
        "dest's rule terms (blocks and rules) differ from the sum's"))
    # A parameter without an improper part cannot hold a sum with one.
    for (term, (block, members)) in zip(something(dest.rules, ()),
                                        plan.rules)
        term.ϑ isa ImproperParameter && continue
        any(member -> _ruleTerm(plan.terms, member).ϑ isa ImproperParameter,
            members) && throw(ArgumentError(
            "dest's rule parameter on block $block has no improper part, " *
            "but a term's has one (a K stored on a complex rule block); " *
            "use a dest whose parameter there has one, such as a new sum " *
            "of these terms (weightedSum)"))
    end
    eltype(dest) <: Real && _sumEltype(plan) <: Complex &&
        throw(ArgumentError(
            "dest is real, but the sum is complex; use a complex dest"))
    return nothing
end

# The constant of the sum, Σₜ αₜcₜ.
_sumConstant(α, plan::SumPlan)::Real =
    sum(α[t] * plan.terms[t].c for t in eachindex(plan.terms))

# Whether an in-place sum forms a part in fresh storage of the element type
# T in which a new sum forms it, and copies it over: when dest's array has
# another element type (the copy rounds once, where summing in place would
# round at every term) or may share memory with one of the terms' arrays.
(_freshSum(dst::AbstractArray, ::Type{T}, sources)::Bool) where {T} =
    eltype(dst) != T || any(v -> Base.mightalias(dst, v), sources)

# Σₜ αₜ partₜ for a part over the flat x (b, or the entries of D), each term's
# blocks added into their target ranges; nothing if no term has the part.
function _sumVectors(α, plan::SumPlan, part)::Union{Nothing, AbstractVector}
    present = [t for (t, q) in enumerate(plan.terms) if part(q) !== nothing]
    isempty(present) && return nothing
    T = mapreduce(t -> eltype(part(plan.terms[t])), promote_type, present)
    isMixed(plan.layout) && (T = real(T))         # a mixed sum's rows
    out = similar(part(plan.terms[first(present)]), T,
                  _dimension(plan.layout))
    return _accumulate!(out, α, plan, part)
end

function _accumulate!(out, α, plan::SumPlan, part)::AbstractVector
    fill!(out, 0)
    for (t, q) in enumerate(plan.terms)
        v = part(q)
        v === nothing && continue
        if _complexTerm(plan.layout, q)
            _addPlaced!(out, α[t], v, plan, t, _allBlocks(q.layout))
        elseif plan.onContainer[t]
            out .+= α[t] .* v
        else
            for (from, to) in _placedRuns(q.layout, plan.layout,
                                          plan.maps[t], _allBlocks(q.layout))
                view(out, to) .+= α[t] .* view(v, from)
            end
        end
    end
    return out
end

# The same, into existing storage: summed there directly, unless `dst` is a
# term's (then into a fresh array, copied over) or has another element type
# than the sum (then it is rounded once, at the end).
function _sumVectors!(dst, α, plan::SumPlan,
                      part)::Union{Nothing, AbstractVector}
    dst === nothing && return nothing
    parts = [v for v in (part(q) for q in plan.terms) if v !== nothing]
    T = mapreduce(eltype, promote_type, parts; init = Bool)
    isMixed(plan.layout) && (T = real(T))         # a mixed sum's rows
    _freshSum(dst, T, parts) || return _accumulate!(dst, α, plan, part)
    total = _sumVectors(α, plan, part)
    total === nothing ? fill!(dst, 0) : copyto!(dst, total)
    return dst
end

_linearPart(q::Quadratic)::Union{Nothing, AbstractVector} = q.b
_diagonalPart(q::Quadratic)::Union{Nothing, AbstractVector} =
    q.D === nothing ? nothing : q.D.diag

# The parts with offsets of a sum (SumPlan's `offsets`): when some term has
# offsets, every term's diagonal parts, part 0 being a term's whole diagonal
# without offsets, placed into the container and merged as the constructor
# merges them, into the first part whose offsets agree on the blocks both
# cover. Empty when no term has offsets, so that such sums are as before.
function _offsetPlan(quadratics, layout::BlockLayout,
                     maps)::Vector{Tuple{Vector{Int}, Vector{Tuple{Int, Int}}}}
    plan = Tuple{Vector{Int}, Vector{Tuple{Int, Int}}}[]
    any(q -> q.offsets !== nothing, quadratics) || return plan
    placed = AbstractVector[]    # each part's offsets so far, in the container
    for (t, q) in enumerate(quadratics)
        q.D === nothing && continue
        for (p, part) in (q.offsets === nothing ? ((0, nothing),) :
                                                  enumerate(q.offsets))
            blocks = _partBlocks(q, part)
            support = sort(maps[t][blocks])
            # A mixed sum's centres are rows, a pure complex term's realified.
            S = isMixed(layout) ? real(eltype(q)) : eltype(q)
            o = fill!(similar(_prototype(q), S, _dimension(layout)), 0)
            for k in (part === nothing ? () : blocks)
                target = blockRange(layout, maps[t][k])
                centre = view(part.o, blockRange(q.layout, k))
                if _complexTerm(layout, q)
                    view(o, target[1:2:end]) .= real.(centre)
                    view(o, target[2:2:end]) .= imag.(centre)
                else
                    copyto!(view(o, target), centre)
                end
            end
            agree(j)::Bool =
                all(k -> view(placed[j], blockRange(layout, k)) ==
                         view(o, blockRange(layout, k)),
                    intersect(plan[j][1], support))
            i = findfirst(agree, eachindex(plan))
            if i === nothing
                push!(plan, (support, [(t, p)]))
                push!(placed, o)
            else
                foreach(k -> copyto!(view(placed[i], blockRange(layout, k)),
                                     view(o, blockRange(layout, k))),
                        setdiff(support, plan[i][1]))
                plan[i] = (sort(union(plan[i][1], support)),
                           push!(plan[i][2], (t, p)))
            end
        end
    end
    return plan
end

# The blocks of a term's diagonal part (all of them for part 0, the whole
# diagonal without offsets, or a part on every block).
_partBlocks(q::Quadratic, part)::Vector{Int} =
    part === nothing || part.support === nothing ?
        collect(1:blockCount(q.layout)) : part.support

# One part with offsets of a sum: its members' entries weighted and added
# into their target blocks, and their offsets copied there (they agree where
# members overlap); into d and o, or new vectors of element type T.
function _sumOffsetPart(α, plan::SumPlan, members, ::Type{T})::Tuple where {T}
    like = _prototype(plan.terms[first(first(members))])
    n = _dimension(plan.layout)
    return _sumOffsetPart!(similar(like, real(T), n), similar(like, T, n), α,
                           plan, members)
end

function _sumOffsetPart!(d::AbstractVector, o::AbstractVector, α,
                         plan::SumPlan, members)::Tuple
    fill!(d, 0)
    fill!(o, 0)
    for (t, p) in members
        q = plan.terms[t]
        part = p == 0 ? nothing : q.offsets[p]
        entries = part === nothing ? q.D.diag : part.d
        if _complexTerm(plan.layout, q)
            blocks = _partBlocks(q, part)
            _addPlaced!(d, α[t], entries, plan, t, blocks)
            part === nothing ||
                _addPlaced!(o, α[t], part.o, plan, t, blocks; add = false)
            continue
        end
        for (source, target) in _placedRuns(q.layout, plan.layout,
                                            plan.maps[t], _partBlocks(q, part))
            view(d, target) .+= α[t] .* view(entries, source)
            part === nothing || copyto!(view(o, target), view(part.o, source))
        end
    end
    return d, o
end

# The factor groups of the sum: U = [U₁ U₂ …] and β = [β₁; β₂; …] copied with
# their row blocks re-sorted, C = blockdiag(αₜCₜ), each in its members'
# element type S and converted to the sum's T where that differs.
function _sumGroups(α, plan::SumPlan,
                    ::Type{T})::Union{Nothing, Vector{<:LowRank}} where {T}
    isempty(plan.groups) && return nothing
    return map(enumerate(plan.groups)) do (i, (support, members))
        factors = [plan.terms[t].lowRank[g] for (t, g, _) in members]
        S = mapreduce(eltype, promote_type, factors)
        r = _planRank(plan, i)
        lead = first(factors)
        rows = _groupRows(plan, support, members)
        U = similar(lead.U, S, rows, r)
        β = similar(lead.β, S, r)
        C = similar(lead.C, S, r, r)
        _fillGroup!(U, β, C, α, plan, members, plan.merges[i])
        # A complex group of a mixed sum stays complex, and a group of
        # equality groups (they merge among themselves, `_sumPlan`) is one.
        R = _onCoordinates(plan, members) ? complex(T) : T
        S === R && return LowRank{R}(_GivenParts(), U, β, C, copy(support),
                                     lead.hard)
        LowRank{R}(_GivenParts(), _copyAs(R, U), _copyAs(R, β),
                   _copyAs(R, C), copy(support), lead.hard)
    end
end

# U, β and C of one group of the sum. Without merged columns, the members'
# columns side by side and C = blockdiag(αₜCₜ). With them, every merged column
# copied once from its source and C = Pᵀ blockdiag(αₜCₜ) P, accumulated on the
# host in term order (the cores are small).
function _fillGroup!(U, β, C, α, plan::SumPlan, members, merge::_ColumnMerge
                     )::Tuple{AbstractMatrix, AbstractVector, AbstractMatrix}
    core = zeros(eltype(C), size(C)...)
    for (m, (t, g, _)) in enumerate(members)
        group = plan.terms[t].lowRank[g]
        Cₜ, map = _onHost(group.C), merge.columns[m]
        for j in axes(Cₜ, 2), i in axes(Cₜ, 1)
            core[map[i], map[j]] += α[t] * Cₜ[i, j]
        end
    end
    copyto!(C, core)
    # Each merged column from its source, a run of consecutive columns of
    # one member at a time.
    sources, k = merge.sources, 1
    while k <= length(sources)
        m, j = sources[k]
        count = 1
        while k + count <= length(sources) &&
              sources[k+count] == (m, j + count)
            count += 1
        end
        t, g, copies = members[m]
        group = plan.terms[t].lowRank[g]
        columns, from = k:k+count-1, j:j+count-1
        for (rows, to) in copies
            view(U, to, columns) .= view(group.U, rows, from)
        end
        view(β, columns) .= view(group.β, from)
        k += count
    end
    return U, β, C
end

function _fillGroup!(U, β, C, α, plan::SumPlan, members, ::Nothing = nothing
                     )::Tuple{AbstractMatrix, AbstractVector, AbstractMatrix}
    fill!(C, 0)
    offset = 0
    for (t, g, copies) in members
        group = plan.terms[t].lowRank[g]
        cols = offset+1:offset+_rank(group)
        for (from, to) in copies
            view(U, to, cols) .= view(group.U, from, :)
        end
        view(β, cols) .= group.β
        view(C, cols, cols) .= α[t] .* group.C
        offset += _rank(group)
    end
    return U, β, C
end

# The same, into the groups of dest (whose structure the caller has checked).
# A core of dest that may be one of the terms' or has another element type
# than the sum's is built first, in an array of the sum's type (`_freshSum`),
# and when dest is itself a term U and β are built fresh too; otherwise the
# sum is written where it goes (an evaluation slot's quadratic shares
# nothing with its terms, and a core is r × r: n × n for an objective stored
# by its eigendecomposition).
function _sumGroups!(groups, α, plan::SumPlan,
                     aliased::Bool)::Union{Nothing, Vector{<:LowRank}}
    groups === nothing && return nothing
    for (group, (_, members), merge) in zip(groups, plan.groups, plan.merges)
        cores = [plan.terms[t].lowRank[g].C for (t, g, _) in members]
        T = mapreduce(eltype, promote_type, cores)
        shared = aliased || _freshSum(group.C, T, cores)
        C = shared ? similar(group.C, T) : group.C
        if aliased
            U, β = similar(group.U), similar(group.β)
            _fillGroup!(U, β, C, α, plan, members, merge)
            copyto!(group.U, U)
            copyto!(group.β, β)
        else
            _fillGroup!(group.U, group.β, C, α, plan, members, merge)
        end
        shared && copyto!(group.C, C)
    end
    return groups
end

# The values Σₜ αₜ ξₜ of one coupling pattern (conj(ξₜ) where placement
# reversed the blocks), in a fresh array of element type S (`_patternTypes`),
# or in `ξ`.
function _sumCouplingValues(α, plan::SumPlan, members,
                            ::Type{S})::AbstractVector where {S}
    t, j, _ = first(members)
    return _sumCouplingValues!(similar(plan.terms[t].couplings[j].ξ, S), α,
                               plan, members)
end

function _sumCouplingValues!(ξ, α, plan::SumPlan, members)::AbstractVector
    fill!(ξ, 0)
    for (t, j, reversed) in members
        _addCouplingValues!(ξ, α[t], plan.terms[t].couplings[j].ξ, reversed)
    end
    return ξ
end

# The storage of a term's couplings' values, added to `storage`.
function _couplingStorage!(storage::Set{UInt}, q::Quadratic)::Set{UInt}
    for x in something(q.couplings, ())
        union!(storage, Base.dataids(x.ξ))
    end
    return storage
end

# ξ += α ξₜ, or α conj(ξₜ) where placement reversed the blocks: compiled for
# the term's values, which a plan's abstractly typed terms do not give.
_addCouplingValues!(ξ, α, ξₜ, reversed::Bool)::AbstractVector =
    reversed ? (ξ .+= α .* conj.(ξₜ)) : (ξ .+= α .* ξₜ)

# The element type in which each coupling pattern's sum is formed: its
# members' quadratics' (a coupling has its quadratic's type), the terms'
# common type when they share one, read from the terms once (a sum at level
# two has thousands of patterns).
function _patternTypes(plan::SumPlan)::Vector{Type}
    # In a mixed sum, each pattern's values in their field.
    isMixed(plan.layout) &&
        return Type[mapreduce(((t, j, _),) -> eltype(
                                  plan.terms[t].couplings[j].ξ),
                              promote_type, members)
                    for (_, members) in plan.couplings]
    types = Type[eltype(q) for q in plan.terms]
    allequal(types) && return Type[first(types) for _ in plan.couplings]
    return Type[mapreduce(((t, _, _),) -> types[t], promote_type, members)
                for (_, members) in plan.couplings]
end

# The couplings of a new sum: each pattern's values formed in its type and
# converted to the sum's T where that differs, and placed: the pattern's maps
# (the terms', shared as `copy` shares them: nothing writes a pattern) and
# their global indices on the container.
function _sumCouplings(α, plan::SumPlan, ::Type{T}
                       )::Union{Nothing,
                                Vector{<:PointwiseCoupling}} where {T}
    isempty(plan.couplings) && return nothing
    types = _patternTypes(plan)
    # The blocks' starts: rows, or a mixed sum's coordinates.
    starts = isMixed(plan.layout) ? _coordinateStarts(plan.layout) :
                                    plan.layout.offsets
    return map(eachindex(plan.couplings)) do i
        pattern, members = plan.couplings[i]
        t, j, _ = first(members)
        _sumCoupling(α, plan, pattern, members, types[i], T,
                     plan.terms[t].couplings[j].ξ, starts)
    end
end

# One coupling of a new sum, compiled for the array type of its first
# member's values (`like`), which a plan's abstractly typed terms do not
# give: at level two a sum has thousands.
function _sumCoupling(α, plan::SumPlan, pattern::_CouplingPattern, members,
                      ::Type{S}, ::Type{T}, like::AbstractVector,
                      starts::Vector{Int})::PointwiseCoupling where {S, T}
    k, l, rows, cols, ports = pattern
    ξ = _sumCouplingValues!(similar(like, S), α, plan, members)
    # A mixed sum's coupling is complex where a block is complex.
    R = isMixed(plan.layout) && (_isComplexBlock(plan.layout, k) ||
                                 _isComplexBlock(plan.layout, l)) ?
        complex(T) : T
    S === R || (ξ = _copyAs(R, ξ))
    return _coupling(k, l, rows, cols, ξ,
                     _globalIndices(starts, k, l, rows, cols, ξ)..., ports)
end

# Into the couplings of dest, directly where no term's values share storage
# with them and each has the element type its pattern's sum is formed in
# (otherwise through fresh arrays, all summed before anything is written).
function _sumCouplings!(couplings, α,
                        plan::SumPlan)::Union{Nothing,
                                              Vector{<:PointwiseCoupling}}
    couplings === nothing && return nothing
    # `_freshSum`'s test, with the terms' storage gathered once (a sum at
    # level two has thousands of patterns), and each pattern's type read
    # from the terms once (`_patternTypes`).
    storage = Set{UInt}()
    foreach(q -> _couplingStorage!(storage, q), plan.terms)
    types = _patternTypes(plan)
    direct = all(eachindex(couplings)) do i
        x = couplings[i]
        eltype(x.ξ) === types[i] && !any(in(storage), Base.dataids(x.ξ))
    end
    if direct
        foreach(((x, (_, members)),) ->
                    _sumCouplingValues!(x.ξ, α, plan, members),
                zip(couplings, plan.couplings))
        return couplings
    end
    sums = [_sumCouplingValues(α, plan, members, S)
            for ((_, members), S) in zip(plan.couplings, types)]
    for (x, ξ) in zip(couplings, sums)
        copyto!(x.ξ, ξ)
    end
    return couplings
end
