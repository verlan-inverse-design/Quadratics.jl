# The types of the weighted sums (src/placement.jl): a quadratic placed into
# a larger one, and the plan of a sum.

"""
    PlacedQuadratic

A quadratic placed into a container with more (or reordered) blocks: block k
of `q` becomes block `into[k]`. Made by [`place`](@ref), and turned into a
quadratic of the container by [`weightedSum`](@ref) or [`embed`](@ref).
"""
struct PlacedQuadratic{Q<:Quadratic}
    q::Q
    into::Vector{Int}
end

# Internal: the exact merging of a factor group's fixed columns in a sum
# (src/placement.jl). Stacked column j of member m of the group becomes merged
# column columns[m][j]; merged column k is copied from column sources[k][2] of
# member sources[k][1], so the merged rank is length(sources). The merged core
# is Pᵀ blockdiag(αₜCₜ) P, P the 0/1 map from stacked to merged columns.
struct _ColumnMerge
    columns::Vector{Vector{Int}}
    sources::Vector{Tuple{Int, Int}}
end

# Pairs of row ranges, rows of one stacking against rows of another: the runs
# of blocks that two supports share (`_sharedRuns`, src/blocks.jl), and the
# row copies that re-sort a placed group's row blocks or place a term's
# blocks in a sum (`_placedRows`, `_placedRuns`, src/placement.jl).
const _RangePairs = Vector{Tuple{UnitRange{Int}, UnitRange{Int}}}

# A member of a sum plan's factor group, (term, group, row copies), and a
# coupling pattern, (k, l, rows, cols, ports) (src/placement.jl).
const _GroupMember = Tuple{Int, Int, _RangePairs}
const _CouplingPattern = Tuple{Int, Int, Vector{Int}, Vector{Int},
                               Tuple{Int, Int}}

"""
    SumPlan

The structure of a weighted sum Σₜ αₜqₜ of given terms, worked out once on the
host from the structures of the terms alone, never from the weights or the
values: what [`weightedSum`](@ref) and [`weightedSum!`](@ref) need to form the
sum, and what lets `weightedSum!` check its destination before writing
anything. Made by [`sumPlan`](@ref), which documents it; the methods of
`weightedSum` and `weightedSum!` that take terms make one per call.
"""
struct SumPlan
    layout::BlockLayout          # the container
    terms::Vector{Quadratic}     # the terms' quadratics (placed or not)
    maps::Vector{Vector{Int}}    # where each term's blocks go
    onContainer::Vector{Bool}    # the term is on the container's layout
    hasLinear::Bool
    hasDiagonal::Bool
    # The groups, one per distinct container support in order of first
    # appearance, each with its members in term order; a member's row copies
    # re-sort its row blocks when placement reorders them.
    groups::Vector{Tuple{Vector{Int}, Vector{_GroupMember}}}
    # For each group, how its stacked columns merge (nothing: none do).
    merges::Vector{Union{Nothing, _ColumnMerge}}
    # The coupling patterns in order of first appearance, each with its
    # members (term, coupling, reversed), reversed meaning that placement
    # swapped the blocks, so ξ enters conjugated.
    couplings::Vector{Tuple{_CouplingPattern, Vector{Tuple{Int, Int, Bool}}}}
    # The diagonal's parts with offsets when some term has offsets (empty
    # otherwise, the diagonal then summed whole): one per set of offsets that
    # agree wherever their supports overlap, in order of first appearance,
    # each with its support (container blocks) and members (term, part). The
    # offsets are compared when the plan is built and copied at every sum,
    # like fixed columns, so they must not change in between.
    offsets::Vector{Tuple{Vector{Int}, Vector{Tuple{Int, Int}}}}
    # The rule parts, one per container block that has one (or range of
    # blocks, for a rule over variable fields), in block order: the blocks
    # and the members (term, rule term), which share one rule, so that the
    # sum's parameter is Σₜ αₜϑₜ.
    rules::Vector{Tuple{UnitRange{Int}, Vector{Tuple{Int, Int}}}}
end
