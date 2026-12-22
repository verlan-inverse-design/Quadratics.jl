# Mixed real and complex quadratics (developer notes §3, with their
# mathematics): quadratics of x ∈ V = ⊕ₖ 𝔽ₖ^{nₖ}, each block
# with a field of its own (`BlockLayout(sizes; fields)`, src/blocks.jl), whose
# vectors are real, the real and imaginary parts of each coordinate of a
# complex block side by side. The element type T of a mixed quadratic is
# real, and each part is stored in its field:
#
# - the linear part b, the diagonal D and its parts with offsets on the
#   realified rows, real (an offset's centre has real and imaginary parts
#   there; the weight of |zᵢ|² fills both rows of a coordinate);
# - a complex factor group on the coordinates of its support, Complex{T}, and
#   a real one on the realified rows of its support, T;
# - a coupling on the coordinates it joins, Complex{T} when either block is
#   complex, its global indices those of the coordinates.
#
# The pairings and products act on the parts as they are (src/quadratic.jl).
# Every method that reads the structure rather than products runs on the
# quadratic's realification, the plain real quadratic of the same form on
# the realified rows (`_realification`), made per call from the stored
# values: a complex group becomes its 2r realified columns, a coupling the
# real couplings between the rows it joins. The patterns of those couplings
# and the pointwise structure of the realification are built with the
# quadratic (`_MixedStructure`, its `pointwise`), the pairs with a complex
# coordinate phase-normalized, so that they factor in closed form
# (`_phasePairs`, the plan's §1.5), where the diagonal allows it at a call.

# =============================================================================
# The complex-path oracle: a pure complex quadratic as a mixed one
# =============================================================================

"""
    realified(q)

The mixed quadratic of a pure complex quadratic's form with every block
complex ([`isMixed`](@ref)): its vectors are q's realified (`realified(q, x)`
of q's vector x, [`coordinates`](@ref) back), and its parts are q's, the
linear part interleaved, the diagonal on both rows of each coordinate, the
factor groups and couplings as they are (copies). For a quadratic whose
vectors are real already, a real or a mixed one, q itself. What a complex
quadratic adds to a mixed sum, placed onto complex blocks, and the tests'
oracle for the mixed path.
"""
function realified(q::Quadratic{T})::Quadratic where {T}
    (T <: Real || isMixed(q)) && return q
    RealT = real(T)
    layout = _fieldLayout(q)
    b = q.b === nothing ? nothing :
        _rowsFromCoordinates(RealT, layout, q.b, "b")
    D = q.D === nothing ? nothing :
        Diagonal(_rowsFromWeights(RealT, layout, q.D.diag))
    offsets = q.offsets === nothing ? nothing :
              [OffsetDiagonal(_rowsFromWeights(RealT, layout, part.d),
                              _rowsFromCoordinates(RealT, layout, part.o,
                                                   "an offset"),
                              part.support)
               for part in q.offsets]
    groups = q.lowRank === nothing ? nothing :
             [LowRank{T}(_GivenParts(), copy(group.U), copy(group.β),
                         copy(group.C), copy(group.support), group.hard)
              for group in q.lowRank]
    # The coordinates' global indices are q's: the blocks start at the same
    # coordinates.
    couplings = q.couplings === nothing ? nothing :
                [_coupling(x.k, x.l, x.rows, x.cols, copy(x.ξ), x.globalRows,
                           x.globalCols, x.ports) for x in q.couplings]
    # The rules are shared, their parameters copied (complex blocks keep
    # them in Complex{RealT}).
    rules = q.rules === nothing ? nothing :
            [RuleTerm(term.blocks, term.rule, copy(term.ϑ))
             for term in q.rules]
    labels = copy(q.labels)
    (; pointwise, ruleStructure) = _quadraticStructures(
        layout, labels, groups, couplings, rules, _deviceArray(q))
    return Quadratic{RealT}(_GivenParts(), layout, labels, q.c, b, D,
                            offsets, groups, couplings, pointwise, rules,
                            ruleStructure)
end

# =============================================================================
# Construction
# =============================================================================

# The parts of a new mixed quadratic (`Quadratic{T}(n; fields, …)`,
# src/types.jl), checked against each other and stored in their fields, on
# one device, as `_quadraticParts` stores those of a quadratic of one field:
# a vector or diagonal part given per coordinate or on the realified rows,
# which its length tells apart (they coincide only without complex blocks,
# where the two readings agree); factor groups and couplings in the fields
# of their data and blocks (`_mixedGroups`, `_placeMixedCoupling`).
function _mixedParts(::Type{T}, n::Integer, b, D, lowRank, blockSizes, fields,
                     couplings, labels, rules)::NamedTuple where {T}
    T <: Real || throw(ArgumentError(
        "a mixed quadratic has a real element type, its vectors being " *
        "realified; got $T (give $(real(T)))"))
    n >= 0 || throw(ArgumentError("the dimension n must be nonnegative"))
    layout = _mixedLayout(n, blockSizes, fields)
    labels = _checkLabels(labels, blockCount(layout))
    like = _meetingArray("Quadratic", b, D, lowRank, couplings, rules)
    b === nothing || (b = _rowsVector(T, layout, b, like, "b"))
    D, offsets = _mixedDiagonal(T, layout, D, like)
    lowRank = _mixedGroups(T, layout, lowRank, like)
    couplings = _resolveCouplings(T, layout, couplings, like;
                                  place = _placeMixedCoupling)
    rules = _resolveRules(T, layout, rules, like)
    (; pointwise, ruleStructure) =
        _quadraticStructures(layout, labels, lowRank, couplings, rules, like)
    return (; layout, labels, b, D, offsets, lowRank, couplings, pointwise,
            rules, ruleStructure)
end

# =============================================================================
# The realification
# =============================================================================

# The realification of a mixed quadratic: the plain real quadratic of the
# same form on its realified rows, whose layout has the same blocks without
# fields. Its b, D and parts with offsets are the quadratic's own (shared);
# a complex factor group becomes its 2r realified columns, and the groups
# on one support merge, as a constructor merges them; a coupling becomes
# the real couplings between the rows it joins, their values made from ξ
# and their patterns and the pointwise structure those of the quadratic's
# `_MixedStructure`, its pairs phase-normalized where D allows
# (`_realifiedPointwise`; with `phases = false` the plain structure, which
# the tests and measurements compare with); a rule term on a complex block
# becomes the realified rule (src/rules/realified.jl) with its parameter as
# an ImproperParameter (shared, its improper part empty unless the term has
# one), real ones stay as they are, and the rule structure is the
# realification's, with no proper pixels at a call whose diagonal is
# improper on a complex coordinate, nor at one that takes the plain
# structure where complex pairs are phase-normalized (developer notes §11).
# Any other quadratic is its own.
function _realification(q::Quadratic{T}; phases::Bool = true
                        )::Quadratic{T} where {T}
    isMixed(q) || return q
    couplings, pointwise = _realifiedCouplings(q; phases)
    rules, ruleStructure = _realifiedRules(q; phases)
    return Quadratic{T}(_GivenParts(), _rowsLayout(q.layout), q.labels, q.c,
                        q.b, q.D, q.offsets, _realifiedGroups(q), couplings,
                        pointwise, rules, ruleStructure)
end

# =============================================================================
# Helpers
# =============================================================================

# -----------------------------------------------------------------------------
# The layout and the vector and diagonal parts
# -----------------------------------------------------------------------------

# The layout of a mixed quadratic: the blocks' coordinates and fields, their
# rows summing to n; without block sizes, one block of n rows (n even for a
# complex one), or none for n = 0.
function _mixedLayout(n::Integer, blockSizes, fields)::BlockLayout
    if blockSizes === nothing
        fields = _checkFields(fields, n == 0 ? 0 : 1)
        complexBlock = n > 0 && only(fields) === :complex
        complexBlock && isodd(n) && throw(DimensionMismatch(
            "one complex block of n = $n rows: n must be even, two rows " *
            "per coordinate"))
        blockSizes = n == 0 ? Int[] : [complexBlock ? n ÷ 2 : Int(n)]
    end
    layout = BlockLayout(blockSizes; fields)
    _dimension(layout) == n || throw(DimensionMismatch(
        "the blocks occupy $(_dimension(layout)) rows " *
        "($(_coordinateCount(layout)) coordinates, two rows each on a " *
        "complex block); expected n = $n, the length of the realified " *
        "vectors"))
    return layout
end

# A vector part (b, or an offset's centre) on the realified rows, as T on the
# device of `like`: given per coordinate, complex values on complex blocks and
# real ones on real blocks, or on the realified rows, real.
function _rowsVector(::Type{T}, layout::BlockLayout, v::AbstractVector, like,
                     name::String)::AbstractVector where {T}
    v = _movedTo(like, v)
    n, count = _dimension(layout), _coordinateCount(layout)
    length(v) == count && return _rowsFromCoordinates(T, layout, v, name)
    length(v) == n || throw(DimensionMismatch(
        "$name has length $(length(v)); expected $count, one entry per " *
        "coordinate, or n = $n on the realified rows"))
    eltype(v) <: Real || throw(ArgumentError(
        "$name is given on the realified rows (length n = $n) but is " *
        "complex; give it per coordinate ($count entries), complex on " *
        "complex blocks"))
    return _copyAs(T, v)
end

# Diagonal weights on the realified rows, as T on the device of `like`: given
# per coordinate, each the weight of |zᵢ|² and so on both rows of a complex
# coordinate, or on the realified rows (unequal entries on the rows of a
# coordinate are an improper part, developer notes §3).
function _rowsWeights(::Type{T}, layout::BlockLayout, d::AbstractVector, like,
                      name::String)::AbstractVector where {T}
    all(isreal, d) || throw(ArgumentError(
        "$name must be real (the form is Hermitian)"))
    d = _movedTo(like, d)
    n, count = _dimension(layout), _coordinateCount(layout)
    length(d) == count && return _rowsFromWeights(T, layout, d)
    length(d) == n || throw(DimensionMismatch(
        "$name has $(length(d)) entries; expected $count, one per " *
        "coordinate, or n = $n on the realified rows"))
    return _copyAs(T, real.(d))
end

# The diagonal part of a mixed quadratic, as (D, offsets) are stored for one
# field: a real vector or Diagonal, or OffsetDiagonals, whose entries and
# offsets are each given per coordinate (offsets complex on complex blocks)
# or on the realified rows, then checked and merged as for one field.
function _mixedDiagonal(::Type{T}, layout::BlockLayout, D,
                        like)::Tuple where {T}
    D === nothing && return nothing, nothing
    D isa AbstractVector{<:OffsetDiagonal} && isempty(D) &&
        return nothing, nothing
    if D isa OffsetDiagonal || D isa AbstractVector{<:OffsetDiagonal}
        parts = [OffsetDiagonal(
                     _rowsWeights(T, layout, part.d, like,
                                  "an OffsetDiagonal's entries"),
                     _rowsVector(T, layout, part.o, like,
                                 "an OffsetDiagonal's offsets"),
                     part.support)
                 for part in (D isa OffsetDiagonal ? [D] : D)]
        return _diagonalParts(T, layout, parts, like)
    end
    d = D isa Diagonal ? D.diag : D
    d isa AbstractVector || throw(ArgumentError(
        "D must be the vector of the diagonal entries, a Diagonal, or " *
        "OffsetDiagonals; got a $(typeof(D))"))
    return Diagonal(_rowsWeights(T, layout, d, like, "D")), nothing
end

# -----------------------------------------------------------------------------
# Factor groups and couplings in their fields
# -----------------------------------------------------------------------------

# The factor groups of a mixed quadratic, each in a field: complex data are a
# complex group on the coordinates of their support, and so are real data
# given there when the support has a complex block (a proper group with real
# coefficients); real data on the realified rows of their support are a real
# group there (improper on its complex blocks). Converted (copies, on the
# device of `like`), groups without columns dropped, and groups with one
# support and one field merged, in order of first appearance.
function _mixedGroups(::Type{T}, layout::BlockLayout, lowRank, like
                      )::Union{Nothing, Vector{<:LowRank}} where {T}
    lowRank === nothing && return nothing
    _eltype(lowRank, LowRank, "lowRank")           # checks the argument
    terms = lowRank isa LowRank ? [lowRank] : lowRank
    K = blockCount(layout)
    groups = map(terms) do group
        support = group.support === nothing ? collect(1:K) : group.support
        isempty(support) || last(support) <= K || throw(ArgumentError(
            "a factor group has the support $support, but there are only " *
            "$K blocks"))
        S = _groupField(T, layout, group, support)
        _groupLike(S, group, _movedTo(like, group.U), _movedTo(like, group.β),
                   _movedTo(like, group.C), support)
    end
    filter!(group -> _rank(group) > 0, groups)
    isempty(groups) && return nothing
    keys = unique((group.support, eltype(group), group.hard)
                  for group in groups)
    length(keys) == length(groups) && return _groupVector(groups)
    return _groupVector([_concatenateGroups(
                             filter(g -> (g.support, eltype(g), g.hard) == key,
                                    groups))
                         for key in keys])
end

# The element type of a mixed quadratic's factor group: Complex{T} on the
# coordinates of its support, for complex data or a support with a complex
# block, and T on its realified rows; the rows of U tell them apart.
function _groupField(::Type{T}, layout::BlockLayout, group::LowRank,
                     support::Vector{Int})::Type where {T}
    m = size(group.U, 1)
    coordinates = sum(k -> blockSize(layout, k), support; init = 0)
    rows = _supportSize(layout, support)
    complexData = eltype(group) <: Complex
    m == coordinates && (complexData || rows != coordinates) &&
        return Complex{T}
    m == rows || throw(DimensionMismatch(
        "a factor group on blocks $support has $m rows; expected " *
        "$coordinates, one per coordinate of its blocks, or $rows on their " *
        "realified rows"))
    complexData && throw(ArgumentError(
        "a factor group on blocks $support is given on the realified rows " *
        "($rows) but is complex; give it per coordinate ($coordinates " *
        "rows), complex on complex blocks"))
    return T
end

# Groups as a vector whose element type is their one type, or the union of
# their types (two, a mixed quadratic's real and complex groups), so that a
# loop over them splits on the union rather than dispatching at each group.
function _groupVector(groups::Vector)::Vector{<:LowRank}
    types = unique(map(typeof, groups))
    return length(types) == 1 ? Vector{only(types)}(groups) :
                                Vector{Union{types...}}(groups)
end

# A coupling placed in a mixed quadratic (the couplings': `_resolveCouplings`
# of src/quadratic.jl, equal patterns merged as for one field): checked
# against the coordinates of its blocks, ξ copied in its field, complex
# when either block is complex (real values converted) and real between
# real blocks (where an imaginary part is refused), and the global indices
# those of the coordinates, on the device of ξ.
function _placeMixedCoupling(::Type{T}, layout::BlockLayout,
                             x::PointwiseCoupling)::PointwiseCoupling where {T}
    (x.k < x.l) || throw(ArgumentError(
        "a stored coupling has k < l; got ($(x.k), $(x.l))"))
    _checkCouplingMaps(x.rows, x.cols, length(x.ξ))
    K = blockCount(layout)
    x.l <= K || throw(ArgumentError(
        "a coupling joins blocks $(x.k) and $(x.l), but there are only " *
        "$K blocks"))
    for (indices, block, side) in ((x.rows, x.k, "rows"),
                                   (x.cols, x.l, "columns"))
        all(<=(blockSize(layout, block)), indices) || throw(ArgumentError(
            "the $side of a coupling go up to $(maximum(indices)), beyond " *
            "block $block of $(blockSize(layout, block)) coordinates"))
    end
    complexCoupling = _isComplexBlock(layout, x.k) ||
                      _isComplexBlock(layout, x.l)
    complexCoupling || all(isreal, x.ξ) || throw(ArgumentError(
        "a coupling between the real blocks $(x.k) and $(x.l) must be real"))
    S = complexCoupling ? Complex{T} : T
    ξ = _copyAs(S, complexCoupling ? x.ξ : real.(x.ξ))
    return _coupling(x.k, x.l, copy(x.rows), copy(x.cols), ξ,
                     _globalIndices(_coordinateStarts(layout), x.k, x.l,
                                    x.rows, x.cols, ξ)...,
                     x.ports)
end

# -----------------------------------------------------------------------------
# The realification's structure
# -----------------------------------------------------------------------------

# The structure of the realification of a mixed quadratic with couplings or
# rule parts (nothing without): the patterns of the realified couplings,
# each from the coupling it comes from (split by rows where a coupling
# reaches a complex rule, so that each has one of its pixels' rows); the
# pointwise structure of the realification's package side, for its
# couplings and the supports of its factor groups (one group per support,
# `_realifiedSupports`), its pairs with a complex coordinate
# phase-normalized (`_phasePairs`), and the plain structure, the same where
# there are no such pairs; and the rule structure of the realification, its
# complex rules realified (`_realifiedTerms`), with the rows whose
# eliminations are proper (`_pairedRows`). Built from patterns alone; `like`
# is a device array for the rule structure's index arrays.
function _mixedStructure(layout::BlockLayout, groups, couplings,
                         rules = nothing,
                         like = nothing)::Union{Nothing, _MixedStructure}
    couplings === nothing && rules === nothing && return nothing
    rowsLayout = _rowsLayout(layout)
    ruleOf = zeros(Int, blockCount(layout))
    foreach(((r, term),) -> (ruleOf[term.blocks] .= r),
            enumerate(something(rules, ())))
    patterns = _RealifiedCoupling[]
    firstPatterns = Int[]          # each coupling's first realified pattern
    for (source, x) in enumerate(something(couplings, ()))
        push!(firstPatterns, length(patterns) + 1)
        reachesRule = ruleOf[x.k] > 0 || ruleOf[x.l] > 0
        for (r, c, part) in _realifiedPatterns(layout, x; split = reachesRule)
            push!(patterns,
                  _RealifiedCoupling(source, part, x.k, x.l, r, c,
                                     _globalIndices(rowsLayout, x.k, x.l, r,
                                                    c, first(couplings).ξ)...,
                                     x.ports))
        end
    end
    supports = [(; support) for support in _realifiedSupports(groups)]
    phases = couplings === nothing ? nothing :
             _phasePairs(layout, couplings, ruleOf, firstPatterns,
                         length(patterns))
    pointwise = couplings === nothing ? nothing :
                _realifiedPackagePointwise(rowsLayout, patterns, supports,
                                           ruleOf, first(couplings).ξ;
                                           phases)
    plain = Ref{Union{Nothing, typeof(pointwise)}}(
        phases === nothing ? pointwise : nothing)
    ruleStructure = rules === nothing ? nothing :
        _ruleStructure(rowsLayout, patterns, _realifiedTerms(layout, rules),
                       like === nothing ? Int[] : like;
                       pairedRows = _pairedRows(layout, couplings, ruleOf,
                                                phases))
    return _MixedStructure(patterns, pointwise, plain, ruleStructure)
end

# The pointwise structure of a realification's package side: of every
# realified coupling without rule parts; with them, of the couplings between
# package blocks, the others standing in with empty maps so that every index
# still names a coupling of the realification (as `_packagePointwise`);
# nothing without package couplings. `phases` as `_pointwiseStructure`
# takes them (`_phasePairs`), or nothing for the plain structure.
function _realifiedPackagePointwise(rowsLayout::BlockLayout, patterns,
                                    supports, ruleOf::Vector{Int}, like;
                                    phases::Union{Nothing, NamedTuple} =
                                        nothing
                                    )::Union{Nothing, PointwiseStructure}
    all(iszero, ruleOf) &&
        return _pointwiseStructure(rowsLayout, patterns, supports, like;
                                   phases)
    package = [ruleOf[t.k] == 0 && ruleOf[t.l] == 0 for t in patterns]
    any(package) || return nothing
    standIns = [package[c] ? t : (k = t.k, l = t.l, rows = Int[],
                                  cols = Int[])
                for (c, t) in enumerate(patterns)]
    return _pointwiseStructure(rowsLayout, standIns, supports, like; phases)
end

# The rule terms of a realification as its rule structure sees them: a
# complex rule on a complex block realified (two rows per pixel), its
# parameter as it is (the structure reads only which ports it absorbs).
_realifiedTerms(layout::BlockLayout, rules::Vector)::Vector{RuleTerm} =
    [_isComplexBlock(layout, _termBlock(term, "a mixed quadratic")) ?
     RuleTerm(term.blocks, _RealifiedRule(term.rule), term.ϑ) : term
     for term in rules]

# The realified rows whose component's pivots are paired, with proper
# eliminations into a rule (developer notes §11): the rows of complex
# coordinates of package blocks that no package coupling touches, and those
# of the complex–complex pairs that the phases make two real pairs of one
# closed form (`phases.paired`, their rows Re).
function _pairedRows(layout::BlockLayout, couplings, ruleOf::Vector{Int},
                     phases = nothing)::BitVector
    paired = falses(_dimension(layout))
    for k in _allBlocks(layout)
        (_isComplexBlock(layout, k) && ruleOf[k] == 0) &&
            (paired[blockRange(layout, k)] .= true)
    end
    for x in something(couplings, ())
        (ruleOf[x.k] == 0 && ruleOf[x.l] == 0) || continue
        for (block, coordinates) in ((x.k, x.rows), (x.l, x.cols))
            _isComplexBlock(layout, block) || continue
            first₀ = layout.offsets[block]
            paired[first₀ .+ 2 .* coordinates .- 1] .= false
            paired[first₀ .+ 2 .* coordinates] .= false
        end
    end
    if phases !== nothing
        paired[phases.paired] .= true
        paired[phases.paired .+ 1] .= true
    end
    return paired
end

# The phase-normalized pairs of a mixed quadratic's realification (the plan's
# §1.5, developer notes §5), as `_pointwiseStructure` takes them, or nothing
# when there are none: the pairs of coordinates (two coordinates joined by the
# package couplings, those between blocks without a rule part (`ruleOf`), and by
# nothing else, so a component of two of the package side) with a complex
# coordinate. The phase goes to the coordinate z of block l when block l is
# complex, and to that of block k otherwise (k < l, as couplings are stored); on
# the rows, ξ joins the other coordinate's first row to Re z and Im z by its
# coupling's first and second realified patterns at the same entry
# (`_realifiedPatterns`), whose values are a and β (a, −b between complex blocks
# and from a real block, a, b to a real one). The description: for each
# realified pattern the entries that join the pairs (`excluded`, all of them
# between complex blocks: both halves of :reRe and :twist) and those that hold a
# and β, with their phases; the real pairs the pairs become, as rows
# (Re zᵢ, Re zⱼ) and (Im zᵢ, Im zⱼ) between complex coordinates, and (r, Re z)
# or (Re z, r) with a real r; each phase's rows Re z and Im z; the rows Re of
# the complex coordinates of the pairs, which the realification checks
# (`_realifiedPointwise`); and those of the complex–complex pairs, whose pivots
# pair (`paired`). Phases are numbered in the order of their pairs' first
# coordinates.
function _phasePairs(layout::BlockLayout, couplings, ruleOf::Vector{Int},
                     firstPatterns,
                     patternCount::Integer)::Union{Nothing, NamedTuple}
    starts = _coordinateStarts(layout)
    N = _coordinateCount(layout)
    package = [ruleOf[x.k] == 0 && ruleOf[x.l] == 0 for x in couplings]
    entryRows = [package[s] ? starts[x.k] .+ x.rows : Int[]
                 for (s, x) in enumerate(couplings)]
    entryCols = [package[s] ? starts[x.l] .+ x.cols : Int[]
                 for (s, x) in enumerate(couplings)]
    root = _componentRoots(N, entryRows, entryCols)
    sizes = zeros(Int, N)                  # of each component, at its root
    for r in root
        r > 0 && (sizes[r] += 1)
    end
    # Whether each coupling is a package one joining a complex block: only
    # its pairs take phases.
    complexCoupling = [package[s] && (_isComplexBlock(layout, x.k) ||
                                      _isComplexBlock(layout, x.l))
                       for (s, x) in enumerate(couplings)]
    # The phase of each such pair, at its root (its first coordinate, the
    # row of its entries), numbered in their order.
    phaseOf = zeros(Int, N)
    for (s, rows) in enumerate(entryRows), r in rows
        complexCoupling[s] && sizes[root[r]] == 2 && (phaseOf[r] = 1)
    end
    P = 0
    for r in 1:N
        phaseOf[r] > 0 && (phaseOf[r] = (P += 1))
    end
    P == 0 && return nothing
    # A complex coordinate's row Re (Im follows it); a real one's row.
    reRow(k, i)::Int = layout.offsets[k] + 2i - 1
    row(k, i)::Int = _isComplexBlock(layout, k) ? reRow(k, i) :
                                                  layout.offsets[k] + i
    excluded = [Int[] for _ in 1:patternCount]
    aEntries = [(Int[], Int[]) for _ in 1:patternCount]
    βEntries = [(Int[], Int[]) for _ in 1:patternCount]
    re, pairs = zeros(Int, P), Tuple{Int, Int}[]
    check, paired = Int[], Int[]
    for (s, x) in enumerate(couplings)
        complexCoupling[s] || continue
        complexK = _isComplexBlock(layout, x.k)
        complexL = _isComplexBlock(layout, x.l)
        tₐ, t_β, m = firstPatterns[s], firstPatterns[s] + 1, length(x.rows)
        for e in eachindex(x.rows)
            p = phaseOf[entryRows[s][e]]
            p == 0 && continue
            # Its realified entries, both halves between complex blocks.
            for t in (tₐ, t_β)
                push!(excluded[t], e)
                complexK && complexL && push!(excluded[t], m + e)
            end
            push!(aEntries[tₐ][1], e)
            push!(aEntries[tₐ][2], p)
            push!(βEntries[t_β][1], e)
            push!(βEntries[t_β][2], p)
            re[p] == 0 || continue                # a pair met before
            i, j = x.rows[e], x.cols[e]
            z, other = complexL ? ((x.l, j), (x.k, i)) : ((x.k, i), (x.l, j))
            re[p] = reRow(z...)
            push!(check, re[p])
            if complexK && complexL
                push!(pairs, (reRow(other...), re[p]),
                      (reRow(other...) + 1, re[p] + 1))
                push!(check, reRow(other...))
                push!(paired, reRow(other...), re[p])
            else
                push!(pairs, minmax(row(other...), re[p]))
            end
        end
    end
    return (; excluded = map(sort!, excluded), a = aEntries, β = βEntries,
            pairs, re, im = re .+ 1, check = sort!(check),
            paired = sort!(paired))
end

# The real couplings that a coupling of a mixed quadratic becomes on the
# rows (plan §1): ξ = a + ib between coordinate i of block k and j of block l
# enters as −2 Re(conj(xᵢ) ξ xⱼ), which on the rows of complex coordinates,
# Re and Im, is
#
# - between complex blocks, a on (Re i, Re j) and (Im i, Im j), −b on
#   (Re i, Im j) and b on (Im i, Re j): two one-to-one couplings, the parts
#   that pair real with real and imaginary with imaginary (:reRe) and the
#   twist (:twist);
# - from a real block to a complex one, a on (i, Re j) and −b on (i, Im j);
# - from a complex block to a real one, a on (Re i, j) and b on (Im i, j);
# - between real blocks, the coupling itself (:same).
#
# Each as (rows, columns, part) within the blocks' rows. With `split` (a
# coupling that reaches a complex rule), the two between complex blocks are
# split by rows, four couplings of one row of the pixels each on either
# side.
function _realifiedPatterns(layout::BlockLayout, x::PointwiseCoupling;
                            split::Bool = false
                            )::Vector{Tuple{Vector{Int}, Vector{Int}, Symbol}}
    re(i)::Vector{Int} = 2 .* i .- 1
    im(i)::Vector{Int} = 2 .* i
    r, c = x.rows, x.cols
    complexK, complexL = _isComplexBlock(layout, x.k),
                         _isComplexBlock(layout, x.l)
    complexK && complexL && split &&
        return [(re(r), re(c), :re), (im(r), im(c), :re),
                (re(r), im(c), :negIm), (im(r), re(c), :im)]
    complexK && complexL &&
        return [(vcat(re(r), im(r)), vcat(re(c), im(c)), :reRe),
                (vcat(re(r), im(r)), vcat(im(c), re(c)), :twist)]
    complexL && return [(r, re(c), :re), (r, im(c), :negIm)]
    complexK && return [(re(r), c, :re), (im(r), c, :im)]
    return [(r, c, :same)]
end

# The values of a realified coupling, from the ξ of the coupling it comes
# from (`_realifiedPatterns`): ξ itself for :same (shared, as the
# realification shares the quadratic's arrays), and otherwise a new real
# vector on ξ's device.
function _realifiedValues(ξ::AbstractVector, part::Symbol)::AbstractVector
    part === :same && return ξ
    part === :re && return real.(ξ)
    part === :im && return imag.(ξ)
    part === :negIm && return .-imag.(ξ)
    m = length(ξ)
    values = similar(ξ, real(eltype(ξ)), 2m)
    if part === :reRe
        view(values, 1:m) .= real.(ξ)
        view(values, m+1:2m) .= real.(ξ)
    else                                                           # :twist
        view(values, 1:m) .= .-imag.(ξ)
        view(values, m+1:2m) .= imag.(ξ)
    end
    return values
end

# Whether the values of a coupling's two realified couplings between
# complex blocks, :reRe and :twist, have the realified form exactly (the
# halves of :reRe equal, those of :twist opposite), and the coupling's
# values read back from them (new, on their device).
function _isRealifiedTwin(reRe::AbstractVector, twist::AbstractVector)::Bool
    m = length(reRe) ÷ 2
    return all(view(reRe, 1:m) .== view(reRe, m+1:2m)) &&
           all(view(twist, 1:m) .== .-view(twist, m+1:2m))
end
function _complexValues(reRe::AbstractVector,
                        twist::AbstractVector)::AbstractVector
    m = length(reRe) ÷ 2
    return complex.(view(reRe, 1:m), view(twist, m+1:2m))
end

# The realification's factor groups by kind, (support, equality group or
# not): one group per kind, in order of first appearance among the
# quadratic's. Their supports, one per group (a support with groups of both
# kinds is listed twice).
_realifiedKinds(::Nothing)::Vector{Tuple{Vector{Int}, Bool}} =
    Tuple{Vector{Int}, Bool}[]
_realifiedKinds(groups::AbstractVector)::Vector{Tuple{Vector{Int}, Bool}} =
    unique(Tuple{Vector{Int}, Bool}[(group.support, group.hard)
                                    for group in groups])
_realifiedSupports(groups)::Vector{Vector{Int}} =
    Vector{Int}[support for (support, _) in _realifiedKinds(groups)]

# -----------------------------------------------------------------------------
# The realification's parts
# -----------------------------------------------------------------------------

# The factor groups of the realification: each complex group realified,
# each real one as it is, and the groups of one support and kind merged
# (columns concatenated, cores joined block-diagonally), in the order of
# `_realifiedKinds`.
function _realifiedGroups(q::Quadratic{T}
                          )::Union{Nothing, Vector{<:LowRank{T}}} where {T}
    q.lowRank === nothing && return nothing
    groups = [_realifiedGroup(q.layout, group) for group in q.lowRank]
    kinds = _realifiedKinds(groups)
    length(kinds) == length(groups) && return _groupVector(groups)
    return _groupVector([_concatenateGroups(
                             filter(g -> (g.support, g.hard) == kind, groups))
                         for kind in kinds])
end

# A factor group of a mixed quadratic on the realified rows of its support:
# a real group as it is; a complex one, −(Uᴴx + β)ᴴC(Uᴴx + β), with its 2r
# realified columns [Π(U) Π(iU)], the real and imaginary parts of Uᴴx, the
# offsets (Re β, Im β), and the real symmetric core
# [Re C  −Im C; Im C  Re C], so that the form is the same on V. A complex
# equality group is the equality group of its real and imaginary parts.
function _realifiedGroup(layout::BlockLayout, group::LowRank)::LowRank
    T = real(eltype(group))
    eltype(group) <: Real && return group
    U, β, C = group.U, group.β, group.C
    r = size(U, 2)
    stacking = _supportLayout(layout, group.support)
    W = similar(U, eltype(U), size(U, 1), 2r)            # [U  iU]
    view(W, :, 1:r) .= U
    view(W, :, r+1:2r) .= im .* U
    UR = fill!(similar(U, T, _dimension(stacking), 2r), 0)
    _addRealified!(UR, stacking, nothing, W, one(T))
    βR = similar(β, T, 2r)
    view(βR, 1:r) .= real.(β)
    view(βR, r+1:2r) .= imag.(β)
    CR = similar(C, T, 2r, 2r)
    view(CR, 1:r, 1:r) .= real.(C)
    view(CR, 1:r, r+1:2r) .= .-imag.(C)
    view(CR, r+1:2r, 1:r) .= imag.(C)
    view(CR, r+1:2r, r+1:2r) .= real.(C)
    return LowRank{T}(_GivenParts(), UR, βR, CR, group.support, group.hard)
end

# Whether a real factor group has the form of a complex group on complex
# blocks realified (`_realifiedGroup`), exactly: 2r columns on interleaved
# rows, the last r those of iU where the first r are U's, and the core
# [Re C  −Im C; Im C  Re C]. A block plan's proper chunk reads such a group
# back into its field (`_complexGroup`, src/blockPlan.jl).
function _isRealifiedGroup(group::LowRank)::Bool
    U, C = group.U, group.C
    n, columns = size(U)
    (iseven(n) && iseven(columns)) || return false
    r = columns ÷ 2
    reRows, imRows = 1:2:n, 2:2:n
    return all(view(U, reRows, r+1:columns) .== .-view(U, imRows, 1:r)) &&
           all(view(U, imRows, r+1:columns) .== view(U, reRows, 1:r)) &&
           all(view(C, r+1:columns, r+1:columns) .== view(C, 1:r, 1:r)) &&
           all(view(C, 1:r, r+1:columns) .== .-view(C, r+1:columns, 1:r))
end

# The complex group whose realification a realified group is
# (`_isRealifiedGroup`), on `support`: U from the rows Re and Im of the
# first r columns, β and C from their halves (new arrays, on the group's
# device).
function _complexGroup(group::LowRank{T},
                       support::Vector{Int})::LowRank{Complex{T}} where {T}
    U, β, C = group.U, group.β, group.C
    n, r = size(U, 1), size(U, 2) ÷ 2
    return LowRank{Complex{T}}(
        _GivenParts(), complex.(view(U, 1:2:n, 1:r), view(U, 2:2:n, 1:r)),
        complex.(view(β, 1:r), view(β, r+1:2r)),
        complex.(view(C, 1:r, 1:r), view(C, r+1:2r, 1:r)), support,
        group.hard)
end

# The couplings of the realification, their values made from the
# quadratic's, and its pointwise structure at this call
# (`_realifiedPointwise`): (nothing, nothing) without couplings.
function _realifiedCouplings(q::Quadratic; phases::Bool = true)::Tuple
    q.couplings === nothing && return nothing, nothing
    structure = q.pointwise::_MixedStructure
    couplings = [_coupling(t.k, t.l, t.rows, t.cols,
                           _realifiedValues(q.couplings[t.source].ξ, t.part),
                           t.globalRows, t.globalCols, t.ports)
                 for t in structure.couplings]
    return couplings, _realifiedPointwise(q, structure; phases)
end

# The rule terms of the realification and its rule structure: (nothing,
# nothing) without rule parts. A term on a complex block becomes the
# realified rule with its parameter as an ImproperParameter, the term's own
# shared; the structure has no proper pixels at a call whose diagonal is
# improper on a complex coordinate (`_properDiagonal`), nor at one that
# takes the plain structure (`phases = false`) where the phases pair the
# pivots of complex–complex pairs, which the plain one does not.
function _realifiedRules(q::Quadratic; phases::Bool = true)::Tuple
    q.rules === nothing && return nothing, nothing
    structure = q.pointwise::_MixedStructure
    like = _typedPrototype(q)
    terms = [_isComplexBlock(q.layout,
                             _termBlock(term, "a mixed quadratic")) ?
             RuleTerm(term.blocks, _RealifiedRule(term.rule),
                      term.ϑ isa ImproperParameter ? term.ϑ :
                      _withoutImproper(term.ϑ,
                                       _complexArrayLike(term.ϑ, like))) :
             term
             for term in q.rules]
    proper = _properDiagonal(q) && (phases || !_pairsPhased(structure))
    ruleStructure = proper ? structure.rules :
                    _withoutProperPixels(structure.rules)
    return terms, ruleStructure
end

# Whether the diagonal is equal on the two rows of every complex coordinate
# (a weight of |z|², proper): what the proper eliminations into a realified
# rule need (developer notes §11, "Properness is structural").
function _properDiagonal(q::Quadratic)::Bool
    q.D === nothing && return true
    d = q.D.diag
    for (_, rows, isComplex) in _fieldRuns(q.layout, nothing)
        isComplex || continue
        any(_rowView(d, rows[1:2:end]) .!= _rowView(d, rows[2:2:end])) &&
            return false
    end
    return true
end

# Whether the package side's phases pair the pivots of complex–complex
# pairs (`_Phases.paired`), which `_pairedRows` counts as proper.
_pairsPhased(structure::_MixedStructure)::Bool =
    structure.pointwise !== nothing &&
    structure.pointwise.phases !== nothing &&
    !isempty(structure.pointwise.phases.paired)

# The pointwise structure of a call's realification (its package side's,
# nothing without package couplings): the one with phase-normalized pairs,
# unless D differs on the two rows of a complex coordinate of those pairs
# (improper data, which the phases would get wrong: D's entry there weights
# |z|², and a phase keeps it only when it is the same on both rows),
# checked here, once per realification, or unless `phases` is false. Then
# the plain structure of the realified couplings, built when first needed
# and kept (developer notes §5).
function _realifiedPointwise(q::Quadratic, structure::_MixedStructure;
                             phases::Bool = true
                             )::Union{Nothing, PointwiseStructure}
    phased = structure.pointwise
    (phased === nothing || phased.phases === nothing ||
     (phases && _phasesHold(phased.phases, q.D))) && return phased
    plain = structure.plain[]
    plain === nothing || return plain
    ruleOf = zeros(Int, blockCount(q.layout))
    foreach(((r, term),) -> (ruleOf[term.blocks] .= r),
            enumerate(something(q.rules, ())))
    plain = _realifiedPackagePointwise(
        _rowsLayout(q.layout), structure.couplings,
        [(; support) for support in _realifiedSupports(q.lowRank)], ruleOf,
        first(q.couplings).ξ)
    structure.plain[] = plain
    return plain
end

# Whether the phases hold for the diagonal D: equal entries on the rows Re
# and Im of every complex coordinate of the phase-normalized pairs (a
# broadcast and a reduction).
_phasesHold(phases::_Phases, D::Nothing)::Bool = true
_phasesHold(phases::_Phases, D::Diagonal)::Bool =
    isempty(phases.checkRe) ||
    all(view(D.diag, phases.checkRe) .== view(D.diag, phases.checkIm))

# Whether the realification R of a mixed quadratic factors its pointwise part
# with phase-normalized pairs at its call: false without such pairs, and
# where D made it take the plain structure (`_realifiedPointwise`). With it,
# R.pointwise.phases.paired gives the complex coordinates (their rows Re)
# whose pivots the factorization pairs, from which a rule's proper pixels
# are read (developer notes §11, "Properness is structural").
_phaseNormalized(R::Quadratic)::Bool =
    R.pointwise isa PointwiseStructure && R.pointwise.phases !== nothing

# The border of a block plan (`blockPlan(q; border)`) as the realification's
# groups: each of q's groups is part of the realification's group on its
# support.
_realifiedBorder(q::Quadratic, border::Symbol)::Symbol = border
function _realifiedBorder(q::Quadratic,
                          border::AbstractVector{<:Integer})::Vector{Int}
    groups = something(q.lowRank, LowRank[])
    all(g -> 1 <= g <= length(groups), border) ||
        throw(ArgumentError("the border names factor groups that q lacks"))
    kinds = _realifiedKinds(groups)
    return unique(Int[findfirst(==((groups[g].support, groups[g].hard)), kinds)
                      for g in border])
end

# -----------------------------------------------------------------------------
# Products on complex coordinates
# -----------------------------------------------------------------------------
#
# The pairings and products of a mixed quadratic act on its parts as they are
# stored (src/quadratic.jl): its real parts on the rows, as for one field,
# and a complex group or the couplings on the coordinates of their blocks,
# gathered from the rows and written back with Π, the real part alone on real
# blocks and on the homogeneous row. These helpers are the coordinate side.
# They act on every block: a method that works on some blocks reads the
# structure, and runs on the realification.

# Whether a factor group lives on the coordinates of its support: a complex
# group of a mixed quadratic.
_onCoordinates(layout::BlockLayout, group)::Bool =
    isMixed(layout) && eltype(group) <: Complex

# U_gᴴZ for the coordinates Z of the group's support, gathered from the rows
# X of every block: r × m, or r for a vector.
function _measureCoordinates(layout::BlockLayout, group, X::AbstractVecOrMat,
                             support)::AbstractVecOrMat
    support == _allBlocks(layout) || _restrictedMixed("_measure")
    return multiply(group.U', _gatherCoordinates(X, layout, group.support))
end

# out += α Π(U_g W) on the rows of every block.
function _addCoordinateProduct!(out::AbstractVecOrMat, layout::BlockLayout,
                                group, W::AbstractVecOrMat, α::Real,
                                support)::AbstractVecOrMat
    support == _allBlocks(layout) || _restrictedMixed("_addFactorProduct!")
    _addRealified!(out, layout, group.support, multiply(group.U, W), α)
    return out
end

# out += α Π(ΞV) for the couplings of a mixed quadratic: V's coordinates
# gathered, the couplings applied to them as for one field, and the result
# written back to the rows.
function _applyMixedCouplings!(out::AbstractVecOrMat, q::Quadratic,
                               V::AbstractVecOrMat,
                               α::Real)::AbstractVecOrMat
    Z = _gatherCoordinates(V, q.layout, nothing)
    W = fill!(similar(Z), 0)
    _applyCouplings!(W, _couplingsOn(q), Z, α)
    _addRealified!(out, q.layout, nothing, W, true)
    return out
end

# The error of an internal call that would act on some blocks of a mixed
# quadratic, whose methods on blocks run on its realification.
_restrictedMixed(operation::String)::Nothing = throw(ArgumentError(
    "$operation on some blocks of a mixed quadratic: the methods that read " *
    "its structure run on its realification"))

# -----------------------------------------------------------------------------
# Devices and printing
# -----------------------------------------------------------------------------

# The pointwise structure of a quadratic's couplings: its own, or for a mixed
# quadratic its realification's.
_pointwiseOf(q::Quadratic)::Union{Nothing, PointwiseStructure} =
    _pointwiseOf(q.pointwise)
_pointwiseOf(structure::Union{Nothing, PointwiseStructure}
             )::Union{Nothing, PointwiseStructure} = structure
_pointwiseOf(structure::_MixedStructure
             )::Union{Nothing, PointwiseStructure} = structure.pointwise

# Index sets move to the device of the values, as a PointwiseStructure's do.
Adapt.adapt_structure(to, t::_RealifiedCoupling)::_RealifiedCoupling =
    _RealifiedCoupling(t.source, t.part, t.k, t.l, t.rows, t.cols,
                       adapt(to, t.globalRows), adapt(to, t.globalCols),
                       t.ports)
function Adapt.adapt_structure(to, structure::_MixedStructure
                               )::_MixedStructure
    pointwise = adapt(to, structure.pointwise)
    plain = structure.plain[]
    plain = plain === structure.pointwise ? pointwise :
            plain === nothing ? nothing : adapt(to, plain)
    return _MixedStructure(_RealifiedCoupling[adapt(to, t)
                                              for t in structure.couplings],
                           pointwise,
                           Ref{Union{Nothing, typeof(pointwise)}}(plain),
                           adapt(to, structure.rules))
end
