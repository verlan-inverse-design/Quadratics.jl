# Block plans: how the direct methods split a quadratic's structure into
# chunks (developer notes §6, "Block plans", with the design and its
# reasons). The types are in src/types/.
#
# A plan is made once from the structure alone, like a SumPlan or a
# PointwiseStructure one level up: its nodes are the blocks and the factor
# groups. Two groups meet in the direct methods' bordered system only
# through the rows they share in the factor basis, the blocks of their
# closures; the plan lists those pairs once, so that the loops over pairs of
# groups run over them instead of over every pair. Blocks joined by a
# group's closure or by a coupling form the chunks, the connected components
# of the sharing graph. On the block path each chunk is a quadratic of its
# own, solved and checked by today's code with the whole quadratic's scales,
# in concurrent tasks, and the results compose: the solutions side by side
# (refined against the whole quadratic), the counts summed, λ_min the
# smallest of the chunks'.

"""
    blockPlan(q; path = :auto, border = :auto)

The [`BlockPlan`](@ref) of the quadratic `q`: from its structure alone (the
blocks, the factor groups' supports, the couplings' patterns), the pairs of
factor groups that share rows in the factor basis of the pointwise part,
and the chunks, the connected components of the blocks that the groups and
the couplings join (the blocks that neither joins form one chunk), each with
the path that the direct methods take on it. It stays valid for every
quadratic of the same structure (the same layout, supports and coupling
patterns, whatever the values): every multiplier point of a Lagrangian can
share one.

`path` is

- `:whole`: the whole quadratic as one chunk, the direct methods as they
  were before plans;
- `:blocks`: each chunk a quadratic of its own, made at each call from q's
  parts (sharing their arrays) and solved and checked with q's scales, the
  chunks in concurrent tasks; the solutions are refined and every
  certificate is computed against q (developer notes §6, "Block plans").
  Where the structure has a border, factor groups that join chunks which
  would otherwise be apart (a group over many blocks, the groups on a block
  that many share), they are set aside first and composed with the chunks
  through the border's own bordered system (§6, "The border"), when that is
  the cheaper split. A quadratic of one chunk and no border has nothing to
  split and takes `:whole`, and one with rule parts cannot take `:blocks`
  (refused);
- `:grouped`: `:blocks` with the small components merged, consecutive ones
  sharing a chunk up to the order of core at which a call costs least per
  column (§6, "Many small chunks"), so that many small components do not
  each pay a call;
- `:auto`: the cheapest of `:whole` and the splits of `:grouped` (without
  the border and with it) by a cost model of the structure (§6, "Who
  decides the path"), and `:whole` with rule parts. Small quadratics stay
  on `:whole`, as they were before plans, and the estimate does not depend
  on the threads, so that a plan, and every result through it, is the same
  on every machine.

`border` is `:auto` (the groups the structure offers: those whose closures
reach three blocks or more, and those that join to other blocks a block that
more than two such groups meet) or the factor groups to set aside, by their
indices in q's groups, used as given wherever they split the structure (an
empty vector: no border). A mixed quadratic's plan is its realification's
(developer notes §3): `border` names q's groups, and the plan's are the
realification's, one per support. Its chunks keep their phase-normalized
pairs, and a chunk whose blocks are complex and whose groups are complex
runs as the complex quadratic it realifies, its counts doubled (developer
notes §6, "Mixed chunks"); such a plan serves real quadratics.

A quadratic held to equalities ([`Equalities`](@ref)) takes the block path
with its equality groups in the border, whose system holds their columns
as the whole quadratic's does; no chunk holds one (developer notes §6,
"Equalities on the block path"). `border` then names the factor groups to
set aside beside them (an empty vector: the equality groups alone), and
the plan is the whole path's where that leaves no split. `:auto` keeps
such a quadratic on `:whole`.

Pass the plan to [`solve`](@ref), [`solve!`](@ref) and
[`definiteCheck`](@ref) as `plan`; a call without one makes one with
`:auto`. A plan is never replaced by the methods, and the methods are what
they are on any plan: the plan says how the structure splits, the method
what is computed and to which tolerances. The iterative checks ignore it.
Conjugate gradients take it for ‖A‖, and where they hold columns of the
factored part, the stiff ones or with `complement` every one, they solve
chunk by chunk where the plan has several chunks and no border (without a
plan, by the chunks of `:grouped` without a border; developer notes §7,
"Held columns by the chunks").
"""
function blockPlan(q::Quadratic; path::Symbol = :auto,
                   border::Union{Symbol, AbstractVector{<:Integer}} = :auto
                   )::BlockPlan
    path in (:auto, :whole, :blocks, :grouped) || throw(ArgumentError(
        "path must be :auto, :whole, :blocks or :grouped; got :$path"))
    # A mixed quadratic's plan is its realification's, whose groups are one
    # per support (src/mixed.jl), each chunk of the block path with its lens
    # (`_mixedBlockPlan`).
    isMixed(q) && return _mixedBlockPlan(q, _realification(q); path, border)
    path in (:blocks, :grouped) && q.rules !== nothing && throw(ArgumentError(
        "a quadratic with rule parts cannot take the block path: its " *
        "chunks would need the rule's couplings across them; use :whole"))
    border isa Symbol && border !== :auto && throw(ArgumentError(
        "border must be :auto or a vector of factor groups; got :$border"))
    # Equalities on the block path are the border's, whose system holds
    # their columns as the whole quadratic's does (`heldBorder`); no chunk
    # holds one. `:auto` keeps the whole path for a quadratic held to
    # equalities, as before the border held them (developer notes §6,
    # "Equalities on the block path").
    held = _hasEqualities(q)
    held && path === :auto && (path = :whole)
    return _structurePlan(q, path, border; heldBorder = held)
end

# The block path's plan of a quadratic held to equalities, which its border
# carries (the quadratic's own, `blockPlan(q; path = :blocks)`, and the
# wall's span, src/solve/wall.jl): the chunks of its structure without the
# equality groups, those in the border beside the groups the structure
# offers; the whole path where that leaves no split. The border's system
# holds equality columns as the whole quadratic's does, its core's
# reciprocal zero there (`_borderSystem`).
_heldPlan(q::Quadratic)::BlockPlan =
    _structurePlan(q, :blocks, :auto; heldBorder = true)

# The plan of `q`'s structure by `path` and `border`, as `blockPlan` makes
# it once its arguments are checked. With `heldBorder`, for a quadratic
# held to equalities on the block path: its equality groups go to the
# border, beside the groups the structure offers or those the caller
# names (none, for an empty vector), and the chunks without a border,
# which would hold them, are no option.
function _structurePlan(q::Quadratic, path::Symbol,
                        border::Union{Symbol, AbstractVector{<:Integer}};
                        heldBorder::Bool = false)::BlockPlan
    layout = q.layout
    supports = q.lowRank === nothing ? Vector{Int}[] :
               [_supportBlocks(layout, group.support) for group in q.lowRank]
    border isa AbstractVector &&
        !all(g -> 1 <= g <= length(supports), border) &&
        throw(ArgumentError("the border names factor groups that q lacks"))
    closures = q.pointwise === nothing ? supports :
               [closure.support for closure in q.pointwise.closures]
    pairs = _groupPairs(layout, closures)
    whole = [_wholeChunk(q, supports)]
    plan(chunks, border = Int[], loose = Int[])::BlockPlan =
        BlockPlan(layout, supports, closures, pairs, chunks,
                  _chunkRuns(chunks), border, loose)
    # The components decide only between the paths, so :whole skips them.
    (path === :whole || q.rules !== nothing) && return plan(whole)
    # :blocks takes each component for a chunk; :grouped and :auto merge
    # the small ones (`_mergedComponents`).
    merge = path !== :blocks
    components = _blockComponents(q, closures)
    merge && (components = _mergedComponents(q, components, supports))
    blocks = length(components) == 1 ? nothing :
             _blockChunks(q, components, supports)
    held = heldBorder ? findall(isEquality, something(q.lowRank, LowRank[])) :
                        Int[]
    given = border isa AbstractVector && !(isempty(border) && isempty(held))
    isempty(held) || (blocks = nothing)
    bordered = border === :auto ?
               _borderedChunks(q, closures, supports,
                               sort!(union(_borderCandidates(q, closures),
                                           held)); merge, keep = held) :
               given ? _borderedChunks(q, closures, supports,
                                       sort!(unique!([collect(Int, border);
                                                      held]));
                                       exact = true, merge) : nothing
    # (Every equality group in the border, or the whole path.)
    bordered === nothing || issubset(held, bordered[2]) || (bordered = nothing)
    # The options by their estimated cost (`_planCost`), the first of the
    # cheapest taken: the whole path first for :auto, so that it keeps a
    # tie; the chunks without a border unless a border is given and splits.
    options = Tuple{Float64, BlockPlan}[]
    path === :auto && push!(options, (_planCost(q, pairs, whole), plan(whole)))
    (blocks === nothing || (given && bordered !== nothing)) ||
        push!(options, (_planCost(q, pairs, blocks), plan(blocks)))
    bordered === nothing ||
        push!(options, (_planCost(q, pairs, bordered...),
                        plan(bordered...)))
    isempty(options) && return plan(whole)
    return last(options[argmin(first.(options))])
end

BlockPlan(layout::BlockLayout, supports::Vector{Vector{Int}},
          closures::Vector{Vector{Int}}, pairs::Vector{Tuple{Int, Int}},
          chunks::Vector{_PlanChunk}, runs::Vector{UnitRange{Int}}
          )::BlockPlan =
    BlockPlan(layout, supports, closures, pairs, chunks, runs, Int[], Int[])

Base.show(io::IO, plan::BlockPlan)::Nothing =
    print(io, "BlockPlan(", blockCount(plan.layout), " blocks, ",
          length(plan.supports), " groups, ", length(plan.pairs),
          " pairs, ", length(plan.chunks), " chunk",
          length(plan.chunks) == 1 ? "" : "s", " in ", length(plan.runs),
          " run", length(plan.runs) == 1 ? "" : "s",
          isempty(plan.border) ? "" :
          ", a border of $(length(plan.border)) group" *
          (length(plan.border) == 1 ? "" : "s"), ": ",
          _isChunked(plan) ? "blocks" : "whole", ")")

# =============================================================================
# Helpers
# =============================================================================

# Whether a plan splits its quadratic into chunks.
_isChunked(plan::BlockPlan)::Bool =
    length(plan.chunks) > 1 || first(plan.chunks).path === :blocks ||
    !isempty(plan.border)

# A support as a sorted list of blocks (`nothing`: every block).
_supportBlocks(layout::BlockLayout, support)::Vector{Int} =
    support === nothing ? collect(_allBlocks(layout)) : collect(support)

# The pairs (g, h), g ≤ h, of supports that share a block, sorted: through
# the lists of the supports on each block, so that the cost is the number of
# pairs that share a block (and the supports' sizes), not that of every pair.
function _groupPairs(layout::BlockLayout,
                     supports)::Vector{Tuple{Int, Int}}
    onBlock = [Int[] for _ in _allBlocks(layout)]
    for (g, support) in enumerate(supports), k in support
        push!(onBlock[k], g)                 # in increasing g on every block
    end
    pairs = Tuple{Int, Int}[]
    for groups in onBlock, (a, g) in enumerate(groups)
        for h in view(groups, a:length(groups))
            push!(pairs, (g, h))
        end
    end
    return unique!(sort!(pairs))
end

# The pairs of groups (anything with a field support) that share a block,
# for a call without a plan; none without groups.
_defaultPairs(layout::BlockLayout, ::Nothing)::Vector{Tuple{Int, Int}} =
    Tuple{Int, Int}[]
_defaultPairs(layout::BlockLayout, groups)::Vector{Tuple{Int, Int}} =
    _groupPairs(layout, [_supportBlocks(layout, group.support)
                         for group in groups])

# The connected components of the blocks that the groups' closures and the
# couplings join, each a sorted list of blocks, in the order of their first
# blocks; the blocks that neither joins form one component of their own
# (the first where they come first), since apart they would be chunks of
# a diagonal each. With `loose = false` those blocks are left out, and
# returned apart: (components, loose blocks).
function _blockComponents(q::Quadratic, closures::Vector{Vector{Int}};
                          loose::Bool = true)::Union{Vector{Vector{Int}},
                                                     Tuple}
    K = blockCount(q.layout)
    root = collect(1:K)
    function find(k::Int)::Int             # halving paths
        while root[k] != k
            root[k] = root[root[k]]
            k = root[k]
        end
        return k
    end
    function join(k::Int, l::Int)::Nothing # the smaller root survives
        a, b = find(k), find(l)
        root[max(a, b)] = min(a, b)
        return nothing
    end
    joined = falses(K)
    for closure in closures, k in closure
        joined[k] = true
        join(first(closure), k)
    end
    for x in something(q.couplings, ())
        joined[x.k] = joined[x.l] = true
        join(x.k, x.l)
    end
    looseBlocks = findall(!, joined)
    if loose
        for k in looseBlocks
            join(first(looseBlocks), k)
        end
    end
    # Each component's blocks, in one pass over them.
    position = zeros(Int, K)                 # each root's component
    components = Vector{Int}[]
    for k in 1:K
        loose || joined[k] || continue
        r = find(k)
        position[r] == 0 && (push!(components, Int[]);
                             position[r] = length(components))
        push!(components[position[r]], k)
    end
    return loose ? components : (components, looseBlocks)
end

# The factor groups that the structure offers for a border (developer notes
# §6, "Who decides the border"): those whose closures reach at least
# `_SPANNING_BLOCKS` blocks (an objective over every item, a knapsack's
# capacity), and those that join a shared block to others, a block that more
# than `_SHARED_GROUPS` of the groups reaching several blocks meet (level
# two's x): the shared block's rows cast as a border of groups.
function _borderCandidates(q::Quadratic,
                           closures::Vector{Vector{Int}})::Vector{Int}
    wide = [length(closure) >= _SPANNING_BLOCKS for closure in closures]
    meeting = zeros(Int, blockCount(q.layout))
    for (g, closure) in enumerate(closures)
        (wide[g] || length(closure) < 2) && continue
        for k in closure
            meeting[k] += 1
        end
    end
    return [g for (g, closure) in enumerate(closures)
            if wide[g] || (length(closure) >= 2 &&
                           any(k -> meeting[k] > _SHARED_GROUPS, closure))]
end

const _SPANNING_BLOCKS = 3
const _SHARED_GROUPS = 2

# The chunks with the groups `candidates` set aside as a border, as (chunks,
# border, loose blocks): the components of the blocks that the other groups'
# closures and the couplings join, each a chunk, and the blocks that neither
# joins apart, for the border's system. A candidate whose closure lies in
# one component joins nothing and stays with its chunk, unless the border is
# the caller's (`exact`) or the candidate is one to `keep` (an equality
# group, which no chunk holds). Nothing where no group is left in the border, or
# where it leaves no chunk, or fewer than two parts (the loose blocks
# counting as one) for a border of the structure's. With `merge`, the small
# components share chunks (`_mergedComponents`).
function _borderedChunks(q::Quadratic, closures::Vector{Vector{Int}},
                         supports::Vector{Vector{Int}},
                         candidates::Vector{Int}; exact::Bool = false,
                         merge::Bool = false,
                         keep::Vector{Int} = Int[])::Union{Nothing, Tuple}
    isempty(candidates) && return nothing
    inBorder = falses(length(closures))
    inBorder[candidates] .= true
    rest = [inBorder[g] ? Int[] : closure
            for (g, closure) in enumerate(closures)]
    components, loose = _blockComponents(q, rest; loose = false)
    component = zeros(Int, blockCount(q.layout))
    for (c, blocks) in enumerate(components)
        component[blocks] .= c
    end
    for g in candidates
        exact && break
        g in keep && continue
        closure = closures[g]
        c = component[first(closure)]
        c > 0 && all(k -> component[k] == c, closure) && (inBorder[g] = false)
    end
    border = findall(inBorder)
    (isempty(border) || isempty(components) ||
     (!exact && length(components) + !isempty(loose) < 2)) && return nothing
    merge && (components = _mergedComponents(q, components, supports;
                                             skip = inBorder))
    return _blockChunks(q, components, supports; skip = inBorder), border,
           loose
end

# The components merged into chunks (the grouped path, developer notes §6,
# "Many small chunks"): consecutive components share a chunk while their
# columns (of the groups not in `skip`) stay within `_MERGED_COLUMNS`, the
# order at which a call's fixed cost and its dense algebra cost least per
# column; a component with more stays alone. Merging within that order
# lowers the estimated cost (`_planCost`), whatever the components' sizes,
# since their passes over coordinates and groups add either way. The merged
# blocks are sorted, as a chunk's are.
function _mergedComponents(q::Quadratic, components::Vector{Vector{Int}},
                           supports::Vector{Vector{Int}};
                           skip::AbstractVector{Bool} =
                               falses(length(supports))
                           )::Vector{Vector{Int}}
    component = zeros(Int, blockCount(q.layout))
    for (c, blocks) in enumerate(components)
        component[blocks] .= c
    end
    columns = zeros(Int, length(components))
    for (g, support) in enumerate(supports)
        (isempty(support) || skip[g]) && continue
        c = component[first(support)]
        c > 0 && (columns[c] += size(q.lowRank[g].U, 2))
    end
    merged, current, held = Vector{Int}[], Int[], 0
    for (c, blocks) in enumerate(components)
        if !isempty(current) && held + columns[c] > _MERGED_COLUMNS
            push!(merged, sort!(current))
            current, held = Int[], 0
        end
        append!(current, blocks)
        held += columns[c]
    end
    isempty(current) || push!(merged, sort!(current))
    return merged
end

# An estimate of the time of a direct solve with its count on a plan's
# chunks, in about nanoseconds of one thread (developer notes §6, "Who
# decides the path"): the features of `_planFeatures` weighed by the
# constants `_PLAN_COSTS` measured for them. It depends on the structure
# alone and not on the threads, so that a plan, and the results through it,
# are the same on every machine.
_planCost(q::Quadratic, pairs::Vector{Tuple{Int, Int}},
          chunks::Vector{_PlanChunk}, border::Vector{Int} = Int[],
          loose::Vector{Int} = Int[])::Float64 =
    sum(_planFeatures(q, pairs, chunks, border, loose) .* _PLAN_COSTS)

# The features of a plan's cost, summed over its direct calls (each chunk's,
# and with a border the border's own system over the loose blocks and the
# border's columns): the calls; their coordinates n; the entries of their
# groups' rows, Σ n_g r_g; the square and the cube of their columns p (the
# dense algebra of the core); and their pairs of groups (of the plan's
# `pairs`). With a border, the chunks it reaches (whose systems are formed
# for solving at every shift) and their solves of the border's r_b,c columns
# that reach them, r_b,c (n_c + Σ n_g r_g). And whether the plan splits at
# all: the chunks' quadratics, scales, workspaces and tasks. Each border
# group's blocks are walked once, so that the cost is the size of the
# supports.
function _planFeatures(q::Quadratic, pairs::Vector{Tuple{Int, Int}},
                       chunks::Vector{_PlanChunk},
                       border::Vector{Int} = Int[],
                       loose::Vector{Int} = Int[])::Vector{Float64}
    layout = q.layout
    groups = something(q.lowRank, LowRank[])
    ranks = [size(group.U, 2) for group in groups]
    blocksOf = [_supportBlocks(layout, group.support) for group in groups]
    rows(blocks)::Int = sum(k -> layout.sizes[k], blocks; init = 0)
    entries = [rows(blocksOf[g]) * ranks[g] for g in eachindex(groups)]
    # Each group's chunk (0 in the border), and the pairs within each.
    chunkOfGroup = zeros(Int, length(groups))
    for (c, chunk) in enumerate(chunks), g in chunk.groups
        chunkOfGroup[g] = c
    end
    within = zeros(Int, length(chunks) + 1)  # the last: the border's
    for (g, h) in pairs
        c = chunkOfGroup[g]
        c == chunkOfGroup[h] && (within[c == 0 ? end : c] += 1)
    end
    # The border's columns that reach each chunk.
    chunkOfBlock = zeros(Int, blockCount(layout))
    for (c, chunk) in enumerate(chunks)
        chunkOfBlock[chunk.blocks] .= c
    end
    reach, seen = zeros(Int, length(chunks)), zeros(Int, length(chunks))
    for g in border, k in blocksOf[g]
        c = chunkOfBlock[k]
        (c > 0 && seen[c] != g) || continue
        seen[c] = g
        reach[c] += ranks[g]
    end
    features = zeros(9)
    features[9] = length(chunks) > 1 || !isempty(border)
    function call!(n, groupEntries, p, callPairs)::Nothing
        features[1:6] .+= (1, n, groupEntries, Float64(p)^2, Float64(p)^3,
                           callPairs)
        return nothing
    end
    for (c, chunk) in enumerate(chunks)
        n = rows(chunk.blocks)
        groupEntries = sum(g -> entries[g], chunk.groups; init = 0)
        call!(n, groupEntries, sum(g -> ranks[g], chunk.groups; init = 0),
              within[c])
        reach[c] > 0 || continue
        features[7] += 1
        features[8] += reach[c] * (n + groupEntries)
    end
    isempty(border) ||
        call!(rows(loose), sum(g -> entries[g], border; init = 0),
              sum(g -> ranks[g], border; init = 0), within[end])
    return features
end

# The cost of each feature of `_planFeatures`, in nanoseconds of one thread:
# fitted by least squares on the relative error of solve and InertiaCount on
# one thread, over 293 plans of 118 quadratics (developer notes §9, "The
# border, the grouped path and `:auto`"), but the split's own, which the
# fit puts at 15 µs and the choices near the crossover at 25 to 150 µs.
# Every plan of a quadratic passes over each coordinate once, so that their
# cost, fitted as zero, cannot tell its plans apart.
const _PLAN_COSTS = [2.7e4, 0.0, 15.0, 83.0, 0.016, 2.4e3, 3.5e4, 11.0,
                     5.0e4]

# The order p of a call's core at which its fixed cost and its dense algebra,
# a + bp² + cp³ of `_PLAN_COSTS`, cost least per column: the most columns
# the grouped path merges into one chunk (`_mergedComponents`).
const _MERGED_COLUMNS = argmin(
    p -> (_PLAN_COSTS[1] + _PLAN_COSTS[4] * p^2 + _PLAN_COSTS[5] * p^3) / p,
    1:4096)

# The chunk of every block, for the path :whole.
_wholeChunk(q::Quadratic, supports)::_PlanChunk =
    _PlanChunk(collect(_allBlocks(q.layout)), collect(eachindex(supports)),
               q.couplings === nothing ? Int[] :
               collect(eachindex(q.couplings)),
               _chunkWork(q.n, q.lowRank === nothing ? 0 :
                                    sum(g -> size(g.U, 2), q.lowRank)),
               :whole, nothing, nothing, nothing)

# The chunks of the components for the block path: each block's place in
# its component, and the groups and couplings of each component, in one pass
# over each, so that a chunk costs its own size and not the whole's.
function _blockChunks(q::Quadratic, components::Vector{Vector{Int}},
                      supports::Vector{Vector{Int}};
                      skip::AbstractVector{Bool} = falses(length(supports))
                      )::Vector{_PlanChunk}
    K = blockCount(q.layout)
    component = zeros(Int, K)                # each block's component
    local₀ = zeros(Int, K)                   # and its place in it
    for (c, blocks) in enumerate(components)
        component[blocks] .= c
        local₀[blocks] .= eachindex(blocks)
    end
    groups = [Int[] for _ in components]     # in increasing g, as couplings
    for (g, support) in enumerate(supports)
        (isempty(support) || skip[g]) && continue
        push!(groups[component[first(support)]], g)
    end
    couplings = [Int[] for _ in components]
    for (i, x) in enumerate(something(q.couplings, ()))
        push!(couplings[component[x.k]], i)
    end
    return [_blockChunk(q, blocks, groups[c], couplings[c], local₀, supports)
            for (c, blocks) in enumerate(components)]
end

# The chunk of the blocks `blocks` for the block path, with its groups and
# couplings and each block's place in its component (`local₀`): the
# template of its quadratic, made from q's parts on those blocks (the values
# are q's at the plan's making, and only the structure is used: its layout,
# labels and pointwise structure). The template's groups and couplings are
# q's in q's order, which the constructor keeps (checked).
function _blockChunk(q::Quadratic{T}, blocks::Vector{Int},
                     groups::Vector{Int}, couplings::Vector{Int},
                     local₀::Vector{Int},
                     supports::Vector{Vector{Int}})::_PlanChunk where {T}
    layout = q.layout
    rows = _globalRows(layout, blocks)
    lowRank = isempty(groups) ? nothing :
              [LowRank{T}(_GivenParts(), q.lowRank[g].U, q.lowRank[g].β,
                          q.lowRank[g].C, local₀[supports[g]],
                          q.lowRank[g].hard)
               for g in groups]
    pointwise = isempty(couplings) ? nothing :
                [PointwiseCoupling(local₀[x.k], local₀[x.l], x.rows, x.cols,
                                   x.ξ; ports = x.ports)
                 for x in q.couplings[couplings]]
    D = q.D === nothing ? nothing : Diagonal(q.D.diag[_indexSet(_prototype(q),
                                                                 rows)])
    template = Quadratic{T}(length(rows); D, lowRank,
                            blockSizes = layout.sizes[blocks],
                            couplings = pointwise, completeSquares = false)
    lowRank === nothing ||
        [group.support for group in template.lowRank] ==
        [group.support for group in lowRank] ||
        error("internal: a chunk's template reordered its groups")
    pointwise === nothing ||
        [(x.k, x.l, x.rows, x.cols) for x in template.couplings] ==
        [(x.k, x.l, x.rows, x.cols) for x in pointwise] ||
        error("internal: a chunk's template reordered its couplings")
    rank = isempty(groups) ? 0 : sum(g -> size(q.lowRank[g].U, 2), groups)
    return _PlanChunk(blocks, groups, couplings,
                      _chunkWork(length(rows), rank), :blocks, template,
                      _indexSet(_prototype(q), rows), nothing)
end

# An estimate of a chunk's work in a direct call, in units of about a
# nanosecond: a pass over its coordinates for each column, the core's dense
# algebra, and the call's fixed cost (25 to 40 µs measured, developer notes
# §6, "Block plans").
_chunkWork(n::Integer, p::Integer)::Float64 =
    Float64(n) * (1 + p) + Float64(p + 1)^3 + 2.5e4

# The chunks in runs of consecutive chunks of about equal work, one run per
# concurrent task: as many as the threads allow, four per thread, while a
# run keeps at least `_RUN_WORK` of work (below about 0.15 ms a task does not
# pay for itself, measured by hand on 2026-12-11).
const _RUN_WORK = 1.5e5

function _chunkRuns(chunks::Vector{_PlanChunk})::Vector{UnitRange{Int}}
    total = sum(chunk -> chunk.work, chunks)
    count = clamp(floor(Int, total / _RUN_WORK), 1,
                  min(4 * Threads.nthreads(), length(chunks)))
    count == 1 && return [1:length(chunks)]
    ends = cumsum([chunk.work for chunk in chunks])
    bounds = [0; [searchsortedfirst(ends, total * r / count)
                  for r in 1:count-1]; length(chunks)]
    unique!(bounds)
    return [bounds[r]+1:bounds[r+1] for r in 1:length(bounds)-1]
end

# The plan of a mixed quadratic q with realification R: R's plan, each chunk
# of the block path with its lens where it has one (`_chunkLens`).
# The plan of a mixed quadratic q (`blockPlan(q)`) from its realification R:
# R's plan, each chunk of the block path with its lens (`_withLenses`).
_mixedBlockPlan(q::Quadratic, R::Quadratic; path::Symbol = :auto,
                border::Union{Symbol, AbstractVector{<:Integer}} = :auto
                )::BlockPlan =
    _withLenses(blockPlan(R; path, border = _realifiedBorder(q, border)), q, R)

# The plan of a call on a mixed quadratic q that runs on its realification
# R: the plan given, and for the methods that read one (the direct
# methods) the plan `blockPlan(q)` makes where none is, with its chunks'
# lenses; nothing for the others, which ignore it.
_mixedPlan(q::Quadratic, R::Quadratic, plan::Union{Nothing, BlockPlan},
           method)::Union{Nothing, BlockPlan} =
    plan !== nothing ||
    !(method isa Union{DirectSolve, DirectEigen, InertiaCount}) ? plan :
    _mixedBlockPlan(q, R)

function _withLenses(plan::BlockPlan, q::Quadratic, R::Quadratic)::BlockPlan
    chunks = [chunk.path === :blocks ?
              _PlanChunk(chunk.blocks, chunk.groups, chunk.couplings,
                         chunk.work, chunk.path, chunk.template, chunk.rows,
                         _chunkLens(q, R, chunk)) : chunk
              for chunk in plan.chunks]
    return BlockPlan(plan.layout, plan.supports, plan.closures, plan.pairs,
                     chunks, plan.runs, plan.border, plan.loose)
end

# The lens of a chunk of the block path of R's plan, R the realification of
# the mixed quadratic q (developer notes §6, "Mixed chunks"): the places of
# the twins among its couplings, from the realification's patterns; the
# pointwise structure of its realified couplings with their
# phase-normalized pairs, made as q's own is (`_mixedStructure`) from q's
# couplings on the chunk, whose realified patterns are the template's in
# the template's order (checked); and, where every block of the chunk is
# complex and each of its groups is one complex group of q's, realified,
# the template of the complex quadratic whose realification the chunk is
# (`_complexTemplate`). Nothing for a chunk with neither.
function _chunkLens(q::Quadratic{T}, R::Quadratic{T},
                    chunk::_PlanChunk)::Union{Nothing, _ChunkLens} where {T}
    layout, blocks, template = q.layout, chunk.blocks, chunk.template
    structure = q.pointwise isa _MixedStructure ? q.pointwise : nothing
    patterns = structure === nothing ? _RealifiedCoupling[] :
               structure.couplings[chunk.couplings]
    twins = [p for (p, t) in enumerate(patterns) if t.part === :reRe]
    all(p -> patterns[p+1].part === :twist &&
             patterns[p+1].source == patterns[p].source, twins) ||
        error("internal: a coupling's realified twins are not adjacent")
    local₀ = zeros(Int, blockCount(layout))
    local₀[blocks] .= eachindex(blocks)
    sources = unique(t.source for t in patterns)
    phased = nothing
    if !isempty(sources)
        couplings = [_coupling(local₀[x.k], local₀[x.l], x.rows, x.cols, x.ξ,
                               nothing, nothing, x.ports)
                     for x in q.couplings[sources]]
        mixed = _mixedStructure(
            BlockLayout([blockSize(layout, k) for k in blocks];
                        fields = layout.fields[blocks]),
            template.lowRank, couplings)
        [(t.k, t.l, t.rows, t.cols) for t in mixed.couplings] ==
            [(x.k, x.l, x.rows, x.cols) for x in template.couplings] ||
            error("internal: a chunk's realified couplings are not its " *
                  "template's")
        pointwise = mixed.pointwise
        pointwise !== nothing && pointwise.phases !== nothing &&
            (phased = pointwise)
    end
    proper = all(k -> _isComplexBlock(layout, k), blocks) &&
             2 * length(twins) == length(patterns) &&
             all(g -> _isComplexSupport(q, R.lowRank[g].support), chunk.groups)
    phased === nothing && !proper && return nothing
    rows = _globalRows(R.layout, blocks)
    reRows, imRows = proper ?
        (_indexSet(_prototype(R), rows[1:2:end]),
         _indexSet(_prototype(R), rows[2:2:end])) : (nothing, nothing)
    lens = _ChunkLens(phased, nothing, reRows, imRows, twins)
    proper || return lens
    return _ChunkLens(phased, _complexTemplate(q, R, chunk, lens), reRows,
                      imRows, twins)
end

# Whether q's groups on a support are one complex group: what a proper
# chunk's realified group must come from (a real group on a complex block,
# alone or merged with a complex one there, is improper).
function _isComplexSupport(q::Quadratic, support)::Bool
    groups = filter(group -> group.support == support, q.lowRank)
    return length(groups) == 1 && eltype(only(groups)) <: Complex
end

# The template of a proper chunk's complex quadratic (`_chunkLens`): made as
# each call makes the chunk's quadratic (`_properChunk`), from R's values at
# the plan's making, on the chunk's blocks of their coordinates, with the
# coordinates of q's couplings in the order of the lens's twins; its groups
# and couplings kept in that order by the constructor (checked). Only its
# structure is used.
function _complexTemplate(q::Quadratic{T}, R::Quadratic{T},
                          chunk::_PlanChunk,
                          lens::_ChunkLens)::Quadratic where {T}
    layout, blocks, template = q.layout, chunk.blocks, chunk.template
    structure = q.pointwise isa _MixedStructure ? q.pointwise : nothing
    local₀ = zeros(Int, blockCount(layout))
    local₀[blocks] .= eachindex(blocks)
    lowRank = template.lowRank === nothing ? nothing :
              [_complexGroup(R.lowRank[g], planned.support)
               for (g, planned) in zip(chunk.groups, template.lowRank)]
    couplings = isempty(lens.twins) ? nothing :
        map(lens.twins) do p
            i = chunk.couplings[p]
            x = q.couplings[structure.couplings[i].source]
            PointwiseCoupling(local₀[x.k], local₀[x.l], x.rows, x.cols,
                              _complexValues(R.couplings[i].ξ,
                                             R.couplings[i+1].ξ);
                              ports = x.ports)
        end
    D = R.D === nothing ? nothing : Diagonal(R.D.diag[lens.reRows])
    complexQ = Quadratic{Complex{T}}(
        sum(k -> blockSize(layout, k), blocks); D, lowRank,
        blockSizes = [blockSize(layout, k) for k in blocks], couplings,
        completeSquares = false)
    lowRank === nothing ||
        [group.support for group in complexQ.lowRank] ==
        [group.support for group in lowRank] ||
        error("internal: a proper chunk's template reordered its groups")
    couplings === nothing ||
        [(x.k, x.l, x.rows, x.cols) for x in complexQ.couplings] ==
        [(x.k, x.l, x.rows, x.cols) for x in couplings] ||
        error("internal: a proper chunk's template reordered its couplings")
    return complexQ
end

# The plan of q: the one given, checked against q's structure, or a new one.
function _planOf(q::Quadratic, plan::Union{Nothing, BlockPlan})::BlockPlan
    plan === nothing && return blockPlan(q)
    _checkPlan(plan, q)
    return plan
end

# A plan must have been made from a quadratic of q's structure: its layout,
# its groups' supports and closures, and its couplings' patterns (their
# blocks, coordinates and ports).
function _checkPlan(plan::BlockPlan, q::Quadratic)::Nothing
    layout = q.layout
    groups = q.lowRank === nothing ? () : q.lowRank
    couplings = something(q.couplings, ())
    agrees = plan.layout.sizes == layout.sizes &&
             length(plan.supports) == length(groups) &&
             all(_supportBlocks(layout, group.support) == support
                 for (group, support) in zip(groups, plan.supports)) &&
             (q.pointwise === nothing ? plan.closures == plan.supports :
              all(closure.support == planned
                  for (closure, planned) in zip(q.pointwise.closures,
                                                plan.closures))) &&
             sum(chunk -> length(chunk.couplings), plan.chunks) ==
             length(couplings) &&
             all(chunk -> _couplingsAgree(chunk, couplings), plan.chunks)
    agrees || throw(ArgumentError(
        "the block plan was made for a quadratic of another structure " *
        "(its layout, its factor groups' supports or its couplings); make " *
        "one for this quadratic with blockPlan(q)"))
    plan.chunks[1].path === :blocks && q.rules !== nothing &&
        throw(ArgumentError("a block plan's chunks cannot hold rule parts"))
    eltype(q) <: Complex &&
        any(chunk -> chunk.lens !== nothing, plan.chunks) &&
        throw(ArgumentError(
            "the block plan was made for a mixed quadratic, whose " *
            "realification is real; make one for this quadratic with " *
            "blockPlan(q)"))
    return nothing
end

# Whether q's couplings are those a chunk's template was made from, on the
# same blocks, coordinates and ports: a chunk applies its template's pattern
# to q's values (`_chunkQuadratic`), so a coupling moved since the plan was
# made would be applied where the plan put it, a wrong A and a false
# certificate.
function _couplingsAgree(chunk::_PlanChunk, couplings)::Bool
    template = chunk.template
    (template === nothing || template.couplings === nothing) && return true
    return all((chunk.blocks[planned.k], chunk.blocks[planned.l],
                planned.rows, planned.cols, planned.ports) ==
               (couplings[i].k, couplings[i].l, couplings[i].rows,
                couplings[i].cols, couplings[i].ports)
               for (i, planned) in zip(chunk.couplings, template.couplings))
end
