# Block plans: how the direct methods split a quadratic's structure into
# chunks (developer notes §6, "Block plans", with the design and its
# reasons). The types are in src/types.jl.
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
what is computed and to which tolerances. The iterative checks ignore it,
and conjugate gradients take it for ‖A‖ alone.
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
# The block path: a direct solve's setup
# =============================================================================

# The setup of a direct solve by the chunks of `plan`: each chunk's quadratic
# and its setup at σ = 0 with the whole quadratic's scales, in a workspace of
# its own, the chunks in concurrent tasks. The count of negative eigenvalues
# is the sum of the chunks'. The status composes from theirs, since counts
# grow with the shift: with negative eigenvalues, a chunk that has some
# counts below −window, and the others count none there; without, every
# chunk counts below +window. With a border, the chunks' setups count at 0
# only, the composition at 0 (`_borderedShift`) adds the border's count, and
# the status takes one more composed count, as for the whole quadratic
# (`_directSetup`); where the composition cannot be trusted at 0 (a chunk
# nearly singular there, in a direction the border reaches) the setup is
# the whole quadratic's.
function _chunkedSetup(method::DirectSolve, q::Quadratic{T},
                       workspace::Workspace, plan::BlockPlan
                       )::Union{_ChunkedSetup, _DirectSetup} where {T}
    RealT = real(T)
    quadratics, scales = _chunkQuadratics(q, plan)
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(plan.chunks)]
    bordered = !isempty(plan.border)
    chunkMethod = bordered ? _withoutStatusCounts(method) : method
    setups = _inRuns(plan) do c
        _directSetup(chunkMethod, quadratics[c], workspaces[c],
                     blockPlan(quadratics[c]; path = :whole); scales)
    end
    if !bordered
        # A chunk's count is nothing where it is not certified (developer
        # notes §6, "Certified counts"), and so is the sum. The statuses
        # compose as the counts do: a chunk with an eigenvalue below −window
        # makes A's :notConcave, else one with an eigenvalue in the window,
        # or a count not certified, :singular.
        negativeCount = 0
        for c in eachindex(setups)
            count = setups[c].negativeCount
            count === nothing && (negativeCount = nothing; break)
            negativeCount += _realDimension(plan.chunks[c], quadratics[c]) *
                             count
        end
        statuses = [setup.status for setup in setups]
        status = !method.statusCounts ? :converged :
                 any(==(:notConcave), statuses) ? :notConcave :
                 any(==(:singular), statuses) ? :singular : :converged
        return _ChunkedSetup{RealT}(plan, quadratics, setups, workspaces,
                                    scales, negativeCount, status, nothing,
                                    nothing,
                                    sum(setup -> _setupReformations(setup),
                                        setups; init = 0))
    end
    border = _borderParts(q, plan, method, scales, quadratics)
    shift = _borderedShift(border, quadratics, plan, method, scales,
                           zero(RealT), c -> setups[c].systems,
                           _subWorkspace(workspace, :border), workspaces;
                           at = c -> (setups[c].factor, setups[c].compressed,
                                      setups[c].system))
    shift === nothing &&
        return _directSetup(method, q, workspace, blockPlan(q; path = :whole);
                            scales)
    window = RealT(method.singularTolerance) * scales.dMax
    # The counts' bordered systems formed again: the composed counts' and
    # the chunks' own.
    reformations = Ref(shift.count.reformed +
                       sum(setup -> _setupReformations(setup), setups;
                           init = 0))
    function countAt(σ)::_Count
        c = _composedCount(border, quadratics, plan, method, scales, σ,
                           c -> setups[c].systems,
                           _subWorkspace(workspace, :borderCount), q)
        reformations[] += c.reformed
        return c
    end
    negativeCount, status =
        method.statusCounts ? _solveStatus(shift.count, countAt, window) :
                              (_certainValue(shift.count), :converged)
    return _ChunkedSetup{RealT}(plan, quadratics, setups, workspaces, scales,
                                negativeCount, status, border, shift,
                                reformations[])
end

# What _directSolve! reads of a chunked setup (src/solve/direct/solve.jl,
# `_setupNormA` and the others): the whole quadratic's ‖A‖, and from the
# chunks the largest backward error, the summed rank (the border's columns
# included) and the promoted element type; and the solve, chunk by chunk on
# the chunk's rows, in tasks, through the border's system where there is one.
_setupNormA(setup::_ChunkedSetup)::Real = setup.scales.normA
_setupReformations(setup::_ChunkedSetup)::Int = setup.reformations
# (A border's system is formed with the chunks' solves, whose roundings its
# inverse alone does not show.)
_isResolved(setup::_ChunkedSetup)::Bool =
    setup.border === nothing && all(_isResolved, setup.setups)
_setupFactorizationError(setup::_ChunkedSetup)::Float64 =
    maximum(_setupFactorizationError, setup.setups; init = 0.0)
_setupCoreRank(setup::_ChunkedSetup)::Int =
    sum(c -> _realDimension(setup.plan.chunks[c], setup.quadratics[c]) *
             _setupCoreRank(setup.setups[c]), eachindex(setup.setups);
        init = 0) +
    (setup.border === nothing ? 0 :
     length(setup.border.compressed.Λhost))
_setupInexact(setup::_ChunkedSetup)::Bool = false
_setupEltype(setup::_ChunkedSetup, E::AbstractArray)::Type =
    mapreduce(c -> _chunkEltype(setup, c, E), promote_type,
              eachindex(setup.setups);
              init = setup.border === nothing ? eltype(E) :
                     _solveEltype(setup.border.compressed, E))

# What a Lagrangian's evaluation slot reads of a chunked setup (as of a
# setup, src/solve/direct/solve.jl): the chunks' method, the largest of their
# backward errors at σ = 0, and for a direct check the setup itself, from
# whose chunks' systems the chunks' checks start (`_chunkedCheck`), where
# every chunk's compression is shared; its solve of a caller's columns goes
# through `_splitSolve!` (below).
_setupMethod(setup::_ChunkedSetup)::DirectSolve =
    _setupMethod(first(setup.setups))
_setupZeroShiftError(setup::_ChunkedSetup)::Float64 =
    maximum(_setupZeroShiftError, setup.setups; init = 0.0)
_setupCheckStart(setup::_ChunkedSetup, method,
                 workspace::Workspace)::Union{Nothing, _ChunkedSetup} =
    all(chunk -> _sharesCompression(chunk.systems, method), setup.setups) ?
    setup : nothing

function _setupSolve!(X::AbstractMatrix, setup::_ChunkedSetup, q::Quadratic,
                      rhs::AbstractMatrix, offsets::Bool,
                      workspace::Workspace;
                      again::Bool = false)::AbstractMatrix
    (; plan, quadratics, setups, workspaces) = setup
    # A proper chunk takes real columns (`_chunkIn`): complex ones of a real
    # quadratic are solved as their real and imaginary parts (the offsets of
    # solve(q) come with q's linear part, real).
    eltype(rhs) <: Complex && eltype(q) <: Real && _hasProperChunk(setup) &&
        return _complexColumnsSolve!(X, setup, q, rhs, offsets, workspace;
                                     again)
    setup.border === nothing ||
        return _composedSolve!(X, setup.shift, setup.border, quadratics, plan,
                               q, rhs, offsets, workspaces, workspace; again)
    _inRuns(plan) do c
        chunk, chunkSetup, chunkWorkspace = plan.chunks[c], setups[c],
                                            workspaces[c]
        chunkRhs = _chunkIn(chunkWorkspace, :chunkRhs, rhs, chunk,
                            quadratics[c])
        chunkX = _scratch(chunkWorkspace, :chunkSolution, chunkRhs,
                          _setupEltype(chunkSetup, chunkRhs), size(chunkRhs)...)
        _setupSolve!(chunkX, chunkSetup, quadratics[c], chunkRhs, offsets,
                     chunkWorkspace; again)
        _chunkOut!(X, chunk, quadratics[c], chunkX)
        nothing
    end
    return X
end

# The solve of complex columns through a chunked setup of a real quadratic
# with proper chunks: their real parts (with the offsets, which are real)
# and their imaginary parts, each as real columns, recombined into X.
function _complexColumnsSolve!(X::AbstractMatrix, setup::_ChunkedSetup,
                               q::Quadratic, rhs::AbstractMatrix,
                               offsets::Bool, workspace::Workspace;
                               again::Bool = false)::AbstractMatrix
    re, imaginary = real.(rhs), imag.(rhs)
    Xre = similar(re, _setupEltype(setup, re), size(re)...)
    Xim = similar(re, _setupEltype(setup, re), size(re)...)
    _setupSolve!(Xre, setup, q, re, offsets, workspace; again)
    _setupSolve!(Xim, setup, q, imaginary, false, workspace; again)
    X .= complex.(Xre, Xim)
    return X
end

# The same for the split solve: Z = A⁻¹C for complex columns C of a real
# quadratic, as their real and imaginary parts (`_splitSolve!`).
function _complexColumnsSplitSolve!(Z::AbstractMatrix, setup::_ChunkedSetup,
                                    q::Quadratic, C::AbstractMatrix,
                                    workspace::Workspace)::AbstractMatrix
    re, imaginary = real.(C), imag.(C)
    Zre = similar(re, real(eltype(Z)), size(re)...)
    Zim = similar(re, real(eltype(Z)), size(re)...)
    _splitSolve!(Zre, setup, q, re, workspace; overwrite = true)
    _splitSolve!(Zim, setup, q, imaginary, workspace; overwrite = true)
    Z .= complex.(Zre, Zim)
    return Z
end

# Whether a chunked setup has a proper chunk (`_runsComplex`), which takes
# real columns only.
_hasProperChunk(setup::_ChunkedSetup)::Bool =
    any(c -> _runsComplex(setup.plan.chunks[c], setup.quadratics[c]),
        eachindex(setup.quadratics))

# =============================================================================
# The block path: the definite checks
# =============================================================================

# InertiaCount by chunks: each count is the sum of the chunks' counts at the
# same shift, one of the whole quadratic's (`_countShifts`). A chunk with no
# eigenvalue below the upper shift has none below the lower one either
# (counts grow with the shift), so each chunk counts below the lower only
# where it counts some below the upper, in one pass: a chunk's systems are
# built and used in its run, whose workspace the run's chunks share. `kept`,
# a chunked setup of q's (a Lagrangian's evaluation slot's, `_keptSystems`),
# gives the chunks' quadratics, the scales and the systems to start from
# (`_chunkSystems`).
function _chunkedCheck(method::InertiaCount, q::Quadratic{T}, plan::BlockPlan,
                       rng::AbstractRNG, workspace::Workspace,
                       kept::Union{Nothing, _ChunkedSetup} = nothing
                       )::EigenResult where {T}
    isempty(plan.border) ||
        return _borderedCheck(method, q, plan, rng, workspace, kept)
    RealT = real(T)
    quadratics, scales = _chunkParts(q, plan, kept)
    shifts = upper, lower = _countShifts(method, scales.dMax)
    runWorkspace = _runWorkspaces(plan, workspace)
    chunks = _inRuns(plan) do c
        systems = _chunkSystems(method, quadratics, scales, runWorkspace[c], c,
                                kept)
        # A proper chunk counts in complex dimensions, each two real ones.
        dimension = _realDimension(plan.chunks[c], quadratics[c])
        # A = 0 counts nothing (below); a window of zero, asked with
        # singularTolerance = 0, still counts.
        above = iszero(scales.dMax) ? _Count(0) :
                dimension * _countBelow(systems, upper)
        below = _noneBelow(above) ? _Count(0) :
                dimension * _countBelow(systems, lower)
        (; above, below, error = systems.factorizationError[],
         rank = dimension * max(systems.coreRank[], 0))
    end
    factorizationError = maximum(chunk -> chunk.error, chunks)
    coreRank = sum(chunk -> chunk.rank, chunks)
    if iszero(scales.dMax)               # A = 0: every eigenvalue is zero
        return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                           factorizationError, coreRank,
                           (zero(RealT), zero(RealT)))
    end
    # The sums, named apart from the chunks' own: a name assigned here as
    # well would be one variable with theirs, shared by the runs' tasks.
    totalAbove, totalBelow = _Count(0), _Count(0)
    for chunk in chunks                  # (loops: see `_CountBracket`)
        totalAbove += chunk.above
        totalBelow += chunk.below
    end
    if _noneBelow(totalAbove)
        counts, negativeCount = 1, 0
        status, bracket = :definite, (upper, RealT(Inf))
    else
        counts = 2
        status, bracket, negativeCount =
            _windowVerdict(totalAbove, totalBelow, shifts)
    end
    return EigenResult(nothing, nothing, NaN, status, counts, 0,
                       negativeCount, factorizationError, coreRank, bracket,
                       (;), totalAbove.reformed + totalBelow.reformed)
end

# DirectEigen by chunks: λ_min is the smallest of the chunks' λ_min, and the
# eigenvector that chunk's, zero elsewhere. Every chunk's initial bracket is
# found first; a chunk whose lower end lies above the smallest upper end
# cannot hold λ_min and is not bisected, only counted at 0 when its lower end
# does not already say its count there is zero. The others are checked as
# whole quadratics with the whole quadratic's scales, each from a random
# start of its own (drawn from `rng` in chunk order, so that the results do
# not depend on the tasks). The bracket is the smallest of the lower ends and
# of the upper ends, the residual is the whole quadratic's, and the counts
# and products add. A chunk's systems are built in its run for each pass
# (the brackets, then the checks), so that the run's chunks share its
# workspace; from a kept setup's as for InertiaCount.
function _chunkedCheck(method::DirectEigen, q::Quadratic{T}, plan::BlockPlan,
                       rng::AbstractRNG, workspace::Workspace,
                       kept::Union{Nothing, _ChunkedSetup} = nothing
                       )::EigenResult where {T}
    isempty(plan.border) ||
        return _borderedCheck(method, q, plan, rng, workspace, kept)
    RealT = real(T)
    quadratics, scales = _chunkParts(q, plan, kept)
    seeds = rand(rng, UInt64, length(quadratics))
    runWorkspace = _runWorkspaces(plan, workspace)
    systemsOf(c) = _chunkSystems(method, quadratics, scales, runWorkspace[c],
                                 c, kept)
    # A proper chunk's counts and ranks are in complex dimensions.
    dimension = [_realDimension(plan.chunks[c], quadratics[c])
                 for c in eachindex(quadratics)]
    first₀ = _inRuns(plan) do c
        systems = systemsOf(c)
        bracket = _initialBracket(systems)
        (; bracket, error = systems.factorizationError[],
         rank = dimension[c] * max(systems.coreRank[], 0),
         reformations = systems.reformations[])
    end
    brackets = [chunk.bracket for chunk in first₀]
    tolerance = RealT(method.tolerance)
    highest = minimum(last, brackets)
    margin = 2 * tolerance * max(abs(highest), scales.dMax)
    candidate = [first(bracket) <= highest + margin for bracket in brackets]
    step = tolerance * scales.dMax
    # A chunk not bisected gives its count at 0, and its rank and backward
    # error read after the count, which factors and compresses where the
    # bracket did not.
    results = _inRuns(plan) do c
        !candidate[c] && first(brackets[c]) - step > 0 &&
            return (; count = 0, rank = first₀[c].rank,
                    error = first₀[c].error, reformations = 0)
        systems = systemsOf(c)
        if !candidate[c]
            # (Nothing where the count is not certified.)
            count = _certainValue(_countBelow(systems, zero(RealT)))
            return (; count, rank = dimension[c] * max(systems.coreRank[], 0),
                    error = systems.factorizationError[],
                    reformations = systems.reformations[])
        end
        return _definiteCheck(method, quadratics[c], nothing,
                              Xoshiro(seeds[c]), runWorkspace[c], systems)
    end
    checked = findall(candidate)
    best = checked[argmin([results[c].λ for c in checked])]
    chosen = results[best]
    # (Real for a proper chunk's complex eigenvector, realified.)
    w = fill!(similar(_prototype(q), eltype(q) <: Real ?
                                     real(eltype(chosen.w)) :
                                     eltype(chosen.w), q.n), 0)
    _chunkOut!(w, plan.chunks[best], quadratics[best], chosen.w)
    lo = min(minimum(c -> results[c].bracket[1], checked),
             minimum(c -> first(brackets[c]), findall(!, candidate);
                     init = RealT(Inf)))
    hi = minimum(c -> results[c].bracket[2], checked)
    negativeCount = 0
    for c in eachindex(results)
        count = candidate[c] ? results[c].negativeCount : results[c].count
        count === nothing && (negativeCount = nothing; break)
        negativeCount += dimension[c] * count
    end
    status = all(c -> results[c].status === :converged, checked) ?
             :converged : :maxIterations
    factorizationError = max(maximum(chunk -> chunk.error, first₀),
                             maximum(c -> candidate[c] ?
                                          results[c].factorizationError :
                                          results[c].error,
                                     eachindex(results)))
    coreRank = sum(c -> candidate[c] ? dimension[c] * results[c].coreRank :
                                       results[c].rank, eachindex(results))
    residual = _eigenResidual(q, w, chosen.λ, scales.normA)
    reformations = sum(chunk -> chunk.reformations, first₀) +
                   sum(result -> result.reformations, results)
    return EigenResult(chosen.λ, w, residual, status,
                       sum(c -> results[c].iterations, checked),
                       sum(c -> results[c].products, checked), negativeCount,
                       factorizationError, coreRank, (RealT(lo), RealT(hi)),
                       (;), reformations)
end

# =============================================================================
# The block path: a Lagrangian's evaluation slots
# =============================================================================

# What a Lagrangian's evaluation slot solves with its chunked setup
# (src/qcqp/evalSlots.jl), chunk by chunk on the chunk's rows, in tasks: A⁻¹C
# by the energy split's bordered system (`_splitSolve!`). A is block
# diagonal over the chunks, so the solve of a column is its chunks' side by
# side. Each chunk's rows of C are copied into its run's workspace
# (`_runWorkspaces`), and C is not changed.
function _splitSolve!(Z::AbstractMatrix, setup::_ChunkedSetup, q::Quadratic,
                      C::AbstractMatrix, workspace::Workspace;
                      overwrite::Bool = false)::AbstractMatrix
    # Complex columns of a real quadratic as their real and imaginary parts,
    # as in `_setupSolve!` (a slot's solve!(Z, L, k, G) takes any columns).
    eltype(C) <: Complex && eltype(q) <: Real && _hasProperChunk(setup) &&
        return _complexColumnsSplitSolve!(Z, setup, q, C, workspace)
    setup.border === nothing ||
        return _composedSplitSolve!(Z, setup, q, C, workspace)
    (; plan, quadratics, setups) = setup
    runWorkspace = _runWorkspaces(plan, workspace)
    _inRuns(plan) do c
        chunk, chunkWorkspace = plan.chunks[c], runWorkspace[c]
        chunkC = _chunkIn(chunkWorkspace, :splitRows, C, chunk, quadratics[c])
        chunkZ = _scratch(chunkWorkspace, :splitSolution, chunkC,
                          _chunkSide(chunk, quadratics[c], eltype(Z)),
                          size(chunkC)...)
        _splitSolve!(chunkZ, setups[c], quadratics[c], chunkC, chunkWorkspace;
                     overwrite = true)
        _chunkOut!(Z, chunk, quadratics[c], chunkZ)
        nothing
    end
    return Z
end

# The chunks' quadratics and the whole quadratic's scales: made at this call
# (`_chunkQuadratics`), or those of a chunked setup of q's kept since (by a
# Lagrangian's evaluation slot, while q stays as it was).
_chunkParts(q::Quadratic, plan::BlockPlan, ::Nothing)::Tuple =
    _chunkQuadratics(q, plan)
_chunkParts(q::Quadratic, plan::BlockPlan, kept::_ChunkedSetup)::Tuple =
    (kept.quadratics, kept.scales)

# Chunk c's shifted systems for `method` in `workspace`: new, with the whole
# quadratic's scales, or from the kept setup's chunk, sharing what the
# systems of a later call share with an earlier one's
# (`_ShiftedSystems(systems, method, workspace)`), with the same results bit
# for bit.
_chunkSystems(method, quadratics, scales, workspace::Workspace, c::Integer,
              ::Nothing)::_ShiftedSystems =
    _ShiftedSystems(quadratics[c], method, workspace,
                    blockPlan(quadratics[c]; path = :whole); scales)
_chunkSystems(method, quadratics, scales, workspace::Workspace, c::Integer,
              kept::_ChunkedSetup)::_ShiftedSystems =
    _ShiftedSystems(kept.setups[c].systems, method, workspace)

# The workspace of each chunk's run, made here (a workspace's table is not
# for concurrent tasks to add to): each run's chunks share one, one after
# another, where what a chunk keeps there is not needed after it.
function _runWorkspaces(plan::BlockPlan,
                        workspace::Workspace)::Vector{Workspace}
    byRun = [_subWorkspace(workspace, (:chunkRun, r))
             for r in eachindex(plan.runs)]
    return [byRun[r] for (r, run) in enumerate(plan.runs) for _ in run]
end

# The initial bracket of a chunk's λ_min (`_bracket`), or for the trivial
# structures that DirectEigen takes apart (no factored part, no diagonal)
# the whole real line, so that such a chunk is always checked.
function _initialBracket(systems::_ShiftedSystems)::Tuple{Real, Real}
    RealT = real(eltype(systems.q))
    q = systems.q
    trivial = systems.fixed !== nothing &&
              (isempty(last(systems.fixed).Λhost) ||
               (q.couplings === nothing &&
                (q.D === nothing || !any(!iszero, q.D.diag))))
    trivial && return (RealT(-Inf), RealT(Inf))
    return _bracket(systems)
end

# =============================================================================
# The border
# =============================================================================
#
# With the border groups set aside, A − σ = A₀ − σ + Ũ_bΛ_bŨ_bᴴ, the border
# compressed as every group is (§6) and A₀ block diagonal over the chunks and
# the loose coordinates (developer notes §6, "The border"). The bordered
# matrix [A₀ − σ, Ũ_b; Ũ_bᴴ, −Λ_b⁻¹] has A − σ for one Schur complement and,
# eliminating the chunks first, the border's system for the other: over the
# loose coordinates of the small set S_L and the border's columns,
#
#     [ D_S_L − σ   Ũ_b,S_L                                              ]
#     [ Ũ_b,S_Lᴴ    −Λ_b⁻¹ − Ũ_b,S̄_Lᴴ(D_S̄_L − σ)⁻¹Ũ_b,S̄_L − Σ_c Ũ_b,cᴴX_c ],
#
# X_c = (A_c − σ)⁻¹Ũ_b,c from each chunk's solve with the border's rows on it,
# the loose S̄_L eliminated through the diagonal as the whole quadratic's
# bordered system does. By Haynsworth's additivity the count of A's
# eigenvalues below σ is the chunks' counts, #{i ∈ S̄_L: dᵢ < σ}, i₋ of the
# border's system, less i₊(Λ_b); a solve is the block substitution through
# it. Each chunk's elimination comes first and pivots only within the chunk,
# so a chunk nearly singular at σ in a direction the border reaches would put
# its rounding, amplified, into the border's system: where a column of X_c
# grows past 1/(smallDiagonal·d_max) times its column of Ũ_b,c, which the
# whole quadratic's small set never divides by, or a chunk is singular, the
# shift is the whole quadratic's (`_borderedShift` returns nothing).

# The border at this call: the border groups compressed in x, where they
# cross the chunks (whose factor bases are their own), with the whole
# quadratic's scales; for each chunk the compressed border groups that reach
# it, their columns in Λ_b and their rows on its coordinates (on the device;
# a proper chunk's quadratic of `quadratics` at this call takes them as
# complex coordinates, `_onChunkSide`); and the mask of the loose
# coordinates. The groups' blocks are walked once, each to its chunk, so
# that a group over every block costs its blocks and not the blocks for
# every chunk.
function _borderParts(q::Quadratic{T}, plan::BlockPlan, method,
                      scales::NamedTuple, quadratics)::_Border where {T}
    RealT = real(T)
    layout = q.layout
    groups = q.lowRank[plan.border]
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) : q.D.diag
    pairs = _groupPairs(layout, [group.support for group in groups])
    compressed = _compress(layout, d, groups, zero(RealT),
                           method.coreTolerance,
                           _zerosLike(first(groups).U, T, q.n, 0);
                           normA = scales.normA, dMax = scales.dMax,
                           bracket = false, pairs)
    chunkOf = zeros(Int, blockCount(layout))
    for (c, chunk) in enumerate(plan.chunks)
        chunkOf[chunk.blocks] .= c
    end
    # Each chunk's (group, block, the group's rows before the block), in
    # increasing group and block.
    meetings = [NTuple{3, Int}[] for _ in plan.chunks]
    for (j, group) in enumerate(compressed.groups)
        row = 0
        for k in group.support
            chunkOf[k] > 0 && push!(meetings[chunkOf[k]], (j, k, row))
            row += layout.sizes[k]
        end
    end
    reaching, columns, rows = Vector{Int}[], Vector{Int}[], Any[]
    for (c, chunk) in enumerate(plan.chunks)
        reach = unique!([first(meeting) for meeting in meetings[c]])
        cols = reduce(vcat, (collect(compressed.groups[j].columns)
                             for j in reach); init = Int[])
        push!(reaching, reach)
        push!(columns, cols)
        push!(rows, isempty(reach) ? nothing :
                    _onChunkSide(_borderRows(layout, compressed, reach,
                                             meetings[c], chunk.blocks),
                                 chunk, quadratics[c]))
    end
    loose = fill!(similar(_prototype(q), Bool, q.n), false)
    for k in plan.loose
        view(loose, blockRange(layout, k)) .= true
    end
    return _Border(compressed, reaching, columns, rows, loose)
end

# The rows of the compressed border groups `reach` on a chunk's blocks, in
# the chunk's stacking (n_c × their columns, on the groups' device), from
# the chunk's `meetings` (`_borderParts`), copied in runs of consecutive
# blocks.
function _borderRows(layout::BlockLayout, compressed::_Compressed,
                     reach::Vector{Int}, meetings::Vector{NTuple{3, Int}},
                     blocks::Vector{Int})::AbstractMatrix
    groups = compressed.groups[reach]
    U = first(groups).U
    out = fill!(similar(U, promote_type(map(g -> eltype(g.U), groups)...),
                        _supportSize(layout, blocks),
                        sum(g -> size(g.U, 2), groups)), 0)
    # The chunk's rows before each of its blocks, and each group's first
    # column.
    chunkStart = cumsum([0; layout.sizes[blocks]])
    firstColumn = Dict(zip(reach,
                           cumsum([0; [size(g.U, 2) for g in groups]])))
    function copyRun(j, groupRows, chunkRows)::Nothing
        Uj = compressed.groups[j].U
        columns = firstColumn[j]+1:firstColumn[j]+size(Uj, 2)
        view(out, chunkRows, columns) .= view(Uj, groupRows, :)
        return nothing
    end
    run = nothing                            # (j, last block, rows, rows)
    for (j, k, row) in meetings
        place = searchsortedfirst(blocks, k)
        groupRows = row+1:row+layout.sizes[k]
        chunkRows = chunkStart[place]+1:chunkStart[place+1]
        if run !== nothing && run[1] == j && run[2] == k - 1
            run = (j, k, first(run[3]):last(groupRows),
                   first(run[4]):last(chunkRows))
        else
            run === nothing || copyRun(run[1], run[3], run[4])
            run = (j, k, groupRows, chunkRows)
        end
    end
    run === nothing || copyRun(run[1], run[3], run[4])
    return out
end

# The composition at the shift σ (`_BorderedShift`): each chunk's structure
# at σ, from its shifted systems `systemsOf(c)` in their workspace, or given
# by `at(c)` (a solve's setup at 0), with the border's columns on it
# (`_borderColumns!`), in tasks; the border's system in `workspace`; and the
# count (`_arrowCount`), taken again in the extended precision where the
# working precision leaves it open (`_arrowCountAgain`) and no bordered
# matrix that is formed again for it is above `_REFORMED_ORDER`: the
# border's own, and those of chunks the working precision did not certify.
# Nothing where a chunk is singular at σ, or nearly so in a direction the
# border reaches (above), or where the count stays open and the whole
# quadratic's bordered matrix is small enough to be formed again itself: the
# caller takes the whole quadratic's systems there.
function _borderedShift(border::_Border, quadratics, plan::BlockPlan, method,
                        scales::NamedTuple, σ::Real, systemsOf,
                        workspace::Workspace, workspaces = nothing;
                        at = nothing)::Union{Nothing, _BorderedShift}
    RealT = typeof(scales.normA)
    σ = RealT(σ)
    limit = RealT(method.smallDiagonal) * scales.dMax
    parts = _inRuns(plan) do c
        systems = systemsOf(c)
        structure = if at === nothing
            factor, compressed, σᵦ = _shifted(systems, σ)
            (factor, compressed,
             _solvingSystem(systems, factor, compressed, σᵦ, σ))
        else
            at(c)
        end
        rows = border.rows[c]
        rows === nothing &&
            return (; structure, X = nothing, columns = nothing,
                    count = _inertiaCount(structure[2:3]...), ok = true)
        ws = workspaces === nothing ? systems.workspace : workspaces[c]
        X = _scratch(ws, :borderSolution, rows,
                     _shiftedEltype(structure[1:2]..., rows), size(rows)...)
        columns = nothing
        ok = try
            columns = _borderColumns!(X, structure..., quadratics[c], rows,
                                      ws)
            norms, scale = _columnNorms(X), _columnNorms(rows)
            all(isfinite, norms) && all(norms .* limit .<= scale)
        catch err
            err isa SingularException || rethrow()
            false
        end
        (; structure, X, columns, count = nothing, ok)
    end
    all(part -> part.ok, parts) || return nothing
    # (A proper chunk's Ũ_b,cᴴX_c in complex coordinates, whose real part is
    # the realified one.)
    terms = [part.X === nothing ? nothing :
             _asBorder(plan.chunks[c], quadratics[c],
                       Array(multiply(border.rows[c]', part.X)))
             for (c, part) in enumerate(parts)]
    system, own = _borderSystem(border, σ, limit, terms, workspace;
                                pivot = method.smallPivot)
    arrow = _inRuns(c -> _arrowBlock(parts[c], border.columns[c], system),
                    plan)
    count = _arrowCount(border, system, own, arrow, quadratics, plan, false)
    if !_isCertain(count) && size(own.K, 1) <= _REFORMED_ORDER &&
       all(_goesAgain, arrow)
        # Compiled when a count first comes to it, as `_refineCancelled!`'s
        # refinement.
        again = Base.inferencebarrier(_arrowCountAgain)
        count = _extended(RealT) do
            again(border, system, own, arrow, quadratics, plan)
        end::_Count
    end
    if !_isCertain(count)
        whole = sum(part -> length(part.structure[2].Λhost), parts) +
                length(border.compressed.Λhost)
        whole <= _REFORMED_ORDER && return nothing
    end
    return _BorderedShift{RealT, typeof(system)}(
        σ, Any[part.structure for part in parts], Any[part.X for part in parts],
        system, count)
end

# The border's columns `rows` on a chunk at its structure's shift: the solve
# X = (A_c − σ)⁻¹·rows, into X (as `_shiftedSolve!`), and what the count takes
# of them (`_arrowBlock`): the columns Z in the chunk's factor basis, and
# with Y = (D − σ)⁻¹Z on the coordinates eliminated through the diagonal,
# zero on the others, the right-hand side G of the chunk's small system and
# P = ZᴴY.
function _borderColumns!(X::AbstractMatrix, factor, compressed::_Compressed,
                         system::_BorderedSystem, q::Quadratic,
                         rows::AbstractMatrix, workspace::Workspace
                         )::NamedTuple
    Z, Y = rows, X
    if factor !== nothing
        Z = _transform!(_scratch(workspace, :factorBasisRhs, rows,
                                 _transformEltype(factor, rows),
                                 size(rows)...),
                        factor, q.pointwise, rows, :inverse, workspace)
        Y = _scratch(workspace, :factorBasisSolution, Z,
                     _solveEltype(compressed, Z), size(Z)...)
    end
    Y .= system.inverseDiagonal .* Z
    G = _smallRightHandSide(Y, compressed, system.S, eltype(system.B), Z,
                            false)
    P = Array(multiply(Z', Y))
    _fromSmallSolution!(Y, compressed, system,
                        isempty(G) ? G : _smallSolve(system, G), workspace)
    factor === nothing ||
        _transform!(X, factor, q.pointwise, Y, :inverseAdjoint, workspace)
    return (; Z, G, P, workspace)
end

# A chunk's term as the border takes it: its real part from a proper chunk,
# whose complex coordinates stand for real ones (`_realDimension`).
_asBorder(chunk::_PlanChunk, Q::Quadratic, term::Matrix)::Matrix =
    _runsComplex(chunk, Q) ? real.(term) : term

# -----------------------------------------------------------------------------
# The count of the composition
# -----------------------------------------------------------------------------
#
# The whole quadratic's bordered matrix at σ, over the chunks' small sets and
# columns and the border's, has the shape of an arrow: a chunk's block B_c
# meets the border's alone. With the border's columns on it, Z_c in its factor
# basis, the chunk's part is
#
#     K_c = [ B_c   G_c ]     G_c = [ Z_c,S ; −U_S̄ᴴ(D_S̄ − σ)⁻¹Z_c,S̄ ],
#           [ G_cᴴ −P_c ],    P_c = Z_c,S̄ᴴ(D_S̄ − σ)⁻¹Z_c,S̄,
#
# which is the bordered matrix of the chunk with Z_c among its columns, as
# columns that add nothing to A_c (Λ = ∞, as an equality's are). So it is
# formed and bounded as every bordered matrix is ("The bordered matrix's
# formation", src/solve/bordered.jl), and i₋ of the whole is the chunks'
# i₋(B_c) and that of the border's block, less the terms P_c + G_cᴴB_c⁻¹G_c
# that eliminating the chunks takes off it (`_eliminated`). X_c, from which
# the solves form the same terms, does not enter: what a solve loses its own
# result need not show. Where the working precision leaves the count open,
# the border's block is formed again in the extended type and the terms are
# taken in it by the chunks' factors as they are (`_eliminatedAgain`).

# A chunk's block of the arrow, for the border's `columns` it meets, in the
# scaling of the chunk's `system` and the border's: K_c as the working
# precision formed it, on the host, B_c's N rows first; its place `at` in the
# border's matrix, its pieces (`_Formation`) and its scaling; what takes
# i₋(B_c) to the chunk's count; and the chunk eliminated (`_eliminated`). Of a
# chunk that the border does not reach, its count.
function _arrowBlock(part::NamedTuple, columns, border::_BorderedSystem
                     )::Union{_Count, NamedTuple}
    part.X === nothing && return part.count
    _, compressed, system = part.structure
    (; Z, G, P, workspace) = part.columns
    (; σ, small, S, dS) = system.formation
    at = length(border.S) .+ columns
    N, r = size(system.B, 1), size(Z, 2)
    e, f = system.equilibration, border.equilibration[at]
    K = zeros(promote_type(eltype(system.B), eltype(G), eltype(P)), N + r,
              N + r)
    K[1:N, 1:N] .= system.B
    K[1:N, N+1:N+r] .= e .* G .* transpose(f)
    K[N+1:N+r, 1:N] .= view(K, 1:N, N+1:N+r)'
    K[N+1:N+r, N+1:N+r] .= .-f .* (P .+ P') .* transpose(f) ./ 2
    formation = _formation(_withColumns(compressed, Z), σ, small, S, dS,
                           nothing, workspace)
    block = (; K, N, at, formation, equilibration = [e; f],
             offset = _countOffset(compressed, system))
    return merge(block, _eliminated(_formedIn(block, false)..., N))
end

# A compressed structure with the columns Z (on all of its coordinates) after
# its own, of Λ = ∞: what `_formation` and its bounds read of one.
function _withColumns(compressed::_Compressed, Z::AbstractMatrix)::_Compressed
    (; layout, d, prototype, groups, pairs, Λhost, normA, dMax) = compressed
    p, r, g = length(Λhost), size(Z, 2), length(groups) + 1
    added = _CompressedGroup(collect(_allBlocks(layout)), Z, nothing,
                             p+1:p+r)
    return _Compressed(
        layout, d, similar(Z, promote_type(eltype(prototype), eltype(Z)),
                           length(d), 0),
        [groups; added], [pairs; [(h, g) for h in 1:g]], nothing,
        [Λhost; fill(eltype(Λhost)(Inf), r)], nothing, normA, dMax, nothing)
end

# A block of the arrow with the bound of its rounding (`_formationBound`): as
# the working precision formed it, or formed again in the `extended` type.
function _formedIn((; K, formation, equilibration)::NamedTuple,
                   extended::Bool)::Tuple{Matrix, Function}
    rows = collect(axes(K, 1))
    T = extended ? _extendedType(eltype(K)) : eltype(K)
    return extended ? _formedAgain(formation, equilibration, rows, T) : K,
           _formationBound(formation, equilibration, rows, T)
end

# The count of A − σ from the arrow (above): the chunks' counts, and i₋ of
# what they leave of the border's block, `own`, which is off by its formation,
# the chunks' terms and the rounding of their sum (`_countWithin`). All of it
# as the working precision has it, or in the `extended` type. Where a chunk's
# own block is not certified there is no term to take off, and the border's
# rows may be any of the count (Cauchy's interlacing).
function _arrowCount(border::_Border, system::_BorderedSystem,
                     own::NamedTuple, arrow::Vector, quadratics,
                     plan::BlockPlan, extended::Bool)::_Count
    B, within = _formedIn(own, extended)
    B = copy(B)
    magnitudes = abs.(B)
    total, open = _Count(0, 0, 0, Int(extended)), false
    terms = Tuple{Vector{Int}, Function}[]
    for (c, block) in enumerate(arrow)
        chunk, Q = plan.chunks[c], quadratics[c]
        count = block isa _Count ? block :
                _offsetCount(block.negative, block.offset)
        total += _realDimension(chunk, Q) * count
        block isa _Count && continue
        open |= block.term === nothing
        open && continue
        (; at) = block
        view(B, at, at) .-= _asBorder(chunk, Q, block.term)
        view(magnitudes, at, at) .+= abs.(block.term)
        push!(terms, (at, block.bound))
    end
    rounding = (length(terms) + 2) * eps(eltype(magnitudes))
    function withinAll(z::AbstractVector)::Vector
        x = within(z) .+ rounding .* (magnitudes * z)
        for (at, bound) in terms
            x[at] .+= bound(z[at])
        end
        return x
    end
    count = open ? _Count(0, 0, size(B, 1)) : _countWithin(B, withinAll)
    return total + _offsetCount(count, _countOffset(border.compressed, system))
end

# The count again in the extended type, the chunks' terms in tasks
# (`_eliminatedAgain`); and whether a block of the arrow goes that way.
_arrowCountAgain(border::_Border, system::_BorderedSystem, own::NamedTuple,
                 arrow::Vector, quadratics, plan::BlockPlan)::_Count =
    _arrowCount(border, system, own,
                _inRuns(c -> _eliminatedAgain(arrow[c]), plan), quadratics,
                plan, true)
_goesAgain(block::Union{_Count, NamedTuple})::Bool =
    block isa _Count || block.term !== nothing ||
    size(block.K, 1) <= _REFORMED_ORDER

# A chunk eliminated from the arrow, from its block K = [B G; Gᴴ −P], B of
# order N, which lies within E of its pieces' own, K* (`within`, z ↦ Ez for
# z ≥ 0): i₋(B*), `negative`; the `term` P + GᴴB⁻¹G that it takes off the
# border's block; and `bound`, z ↦ what the term may differ by from K*'s,
# times z ≥ 0. With W what B's factorization solves for B⁻¹G and V = [−W; I],
# the term is −VᴴKV, since for K* and any W at all
#
#     −VᴴK*V = P* + G*ᴴB*⁻¹G* − ρᴴB*⁻¹ρ,     ρ = G* − B*W,
#
# where the solve's own error counts in its square alone (`_takenOff`). Where
# B's inertia is not certified, its bounds and no term. `V` and the `inverse`
# with its bound (`_certifiedInverse`) are what the term is taken again by.
function _eliminated(K::Matrix{T}, within, N::Int)::NamedTuple where {T}
    own, r = 1:N, size(K, 1) - N
    V = [zeros(T, N, r); Matrix{T}(I, r, r)]
    negative, inverse = _Count(0), nothing
    if N > 0
        B = K[own, own]
        F = _factorLBLt(B)
        formation(z::AbstractVector)::Vector =
            within([z; zeros(eltype(z), r)])[own]
        inverse = _certifiedInverse(B, F, formation)
        inverse === nothing &&
            return (; negative = _Count(F.inertia[2],
                                        _inertiaBounds(B, F; formation)...),
                    term = nothing, bound = nothing, V, inverse)
        negative = _Count(F.inertia[2])
        V[own, :] .= .-inverse.times(K[own, N+1:N+r])
    end
    a, b = _formationUnits(T)
    absV = abs.(V)
    off = within(absV) .+
          (a * (N + r) + b) * eps(real(T)) .* (abs.(K) * absV)
    return (; negative, _takenOff(V, multiply(K, V), off, inverse, N)..., V,
            inverse)
end

# The `term` −VᴴK*V that eliminating a chunk takes off the border's block,
# from V = [−W; I] and K*V as it is known, within `off` entrywise; and
# `bound`, z ↦ |Δ|z for z ≥ 0 and Δ what lies between it and
# P* + G*ᴴB*⁻¹G* (`_eliminated`): at most |V|ᴴoff, the rounding of the
# product with Vᴴ, and |ρ|ᴴ|B*⁻¹||ρ| for ρ the first N rows of K*V.
function _takenOff(V::Matrix{T}, KV::Matrix, off::Matrix{R}, inverse, N::Int
                   )::NamedTuple where {T, R}
    term = multiply(V', KV)
    a, b = _formationUnits(T)
    absKV = R.(abs.(KV))
    direct = transpose(R.(abs.(V))) *
             (off .+ R((a * size(V, 1) + b) * eps(real(T))) .* absKV)
    direct = (direct .+ transpose(direct)) ./ 2             # (as the term)
    ρ = absKV[1:N, :] .+ off[1:N, :]
    function bound(z::AbstractVector)::Vector
        x = R.(z)
        return N == 0 ? direct * x :
               direct * x .+ transpose(ρ) * inverse.bound(ρ * x)
    end
    return (; term = .-(term .+ term') ./ 2, bound)
end

# A chunk of the arrow eliminated again, its term in the extended type. Where
# the working precision certified B, its inverse and the bound of B*⁻¹ hold
# for the pieces' own matrix, and only K*V is taken again, from the pieces
# and without K* (`_formedTimes`); W is corrected by what the product shows
# it left, until the square that counts in is below the working precision's
# rounding of the border's block, whose scaling makes its entries of order
# one. A block the working precision did not certify is formed again whole.
_eliminatedAgain(count::_Count)::_Count = count
function _eliminatedAgain(block::NamedTuple)::NamedTuple
    (; K, N, formation, equilibration, inverse) = block
    block.term === nothing &&
        return merge(block, _eliminated(_formedIn(block, true)..., N))
    T = eltype(K)
    TE = _extendedType(T)
    # The bounds are formed in Double64 or below: their own rounding is what
    # the certificates' halves cover.
    R = promote_type(Float64, real(T))
    V, KV = TE.(block.V), _formedTimes(formation, equilibration, block.V, TE)
    absV = R.(abs.(block.V))             # what K*V is summed of
    left(ρ::Matrix)::R = maximum(transpose(ρ) *
                                 inverse.bound(ρ * ones(R, size(ρ, 2))))
    for _ in 1:_CORRECTIONS
        N > 0 && left(R.(abs.(KV[1:N, :]))) > eps(real(T)) / 2^10 || break
        δ = zero(block.V)
        δ[1:N, :] .= .-inverse.times(T.(KV[1:N, :]))
        V .+= δ
        absV .+= abs.(δ)
        KV .+= _formedTimes(formation, equilibration, δ, TE)
    end
    # K*V as `_formedTimes` rounds it: the weighted Gram's sums run over the
    # columns too and beside the rows of S, whose entries of K are exact but
    # for their products; the fixed part twice for V's own rounding.
    a, b = _formationUnits(TE)
    terms = formation.terms + size(K, 1)
    within = _formationBound(formation, equilibration, collect(axes(K, 1)),
                             TE, terms)
    off = within(absV) .+ R((a * terms + 2b) * eps(real(TE))) .*
                          (R.(abs.(K)) * absV)
    return merge(block, _takenOff(V, KV, off, inverse, N))
end
# At most so many corrections of a chunk's W in the extended type. Each
# leaves of the error what the working precision's solve does of a
# right-hand side: at most a quarter of it, by the certificate, and as a rule
# far less.
const _CORRECTIONS = 8

# The border's bordered system at σ: over the loose coordinates of its small
# set S_L (|dᵢ − σ| ≤ threshold, or failing the pivot test at `pivot`:
# `_smallPivots`) and the border's columns, those of S̄_L
# eliminated through the diagonal, with each chunk's Schur complement
# `terms[c]` = Ũ_b,cᴴX_c (on the host, Hermitian to rounding, so taken as
# its Hermitian part) taken off the core block at the chunk's columns; its
# inverse diagonal is (dᵢ − σ)⁻¹ on S̄_L and zero elsewhere, so that the
# chunks' rows keep their own solutions (`_composedSolve!`). Equilibrated as
# every bordered system (`_equilibration`). It is what the solves go through;
# with it, equilibrated as it is, the border's own block of the arrow
# (`_arrowCount`), its matrix without the chunks' terms.
function _borderSystem(border::_Border, σ::Real, threshold::Real, terms,
                       workspace::Workspace; pivot::Real = 0
                       )::Tuple{_BorderedSystem, NamedTuple}
    compressed = border.compressed
    (; layout, d, groups, Λhost) = compressed
    RealT = eltype(d)
    T = eltype(compressed.prototype)
    σ = RealT(σ)
    loose = border.loose
    small = loose .& (abs.(d .- σ) .<= threshold)
    pivot > 0 && (small .|= loose .& _smallPivots(compressed, σ, pivot))
    inverseDiagonal = _scratch(workspace, :inverseDiagonal, d, RealT,
                               length(d))
    inverseDiagonal .= ifelse.(loose .& .!small, inv.(d .- σ), zero(RealT))
    S = findall(small)
    dS = Array(d[S])
    negativeRest = count(loose .& .!small .& (d .< σ))
    m, p = length(S), length(Λhost)
    TB = mapreduce(term -> term === nothing ? T : eltype(term), promote_type,
                   terms; init = T)
    B = zeros(TB, m + p, m + p)
    for i in 1:m
        B[i, i] = dS[i] - σ
    end
    if p > 0
        if m > 0
            US = _factorRows(compressed, S)
            B[1:m, m+1:m+p] .= US
            B[m+1:m+p, 1:m] .= US'
        end
        work = [_scratch(workspace, (:weightedGroup, g), group.U,
                         eltype(group.U), size(group.U)...)
                for (g, group) in enumerate(groups)]
        for (group, scratch) in zip(groups, work)
            scratch .= _supportRows(inverseDiagonal, layout, group.support) .*
                       group.U
        end
        _coreBlock!(view(B, m+1:m+p, m+1:m+p), compressed, work)
    end
    own = copy(B)
    for (columns, term) in zip(border.columns, terms)
        term === nothing && continue
        view(B, m .+ columns, m .+ columns) .-= (term .+ term') ./ 2
    end
    equilibration = _equilibration(B, m)
    B .= equilibration .* B .* transpose(equilibration)
    own .= equilibration .* own .* transpose(equilibration)
    formation = _formation(compressed, σ, small, S, dS, loose, workspace)
    return _BorderedSystem(inverseDiagonal, S, B, equilibration, negativeRest,
                           formation, _noFactorization()),
           (; K = own, formation, equilibration)
end

# (A − σ)X = rhs through the composition at σ, with the groups' offsets β
# when `offsets` (solve(q), σ = 0): each chunk's rows solved by the chunk
# (its own groups' offsets with them), the loose ones of S̄_L through the
# diagonal, then the border's system for η_b and the loose small set, and
# the block substitution X ← X − X_cη_b on each chunk's rows and
# −(D − σ)⁻¹Ũ_bη_b on S̄_L. `workspaces[c]` holds chunk c's solves. With
# `again` (without offsets) a second time, as `_borderedSolve!` has it: the
# border's forces taken off the right-hand side, and each chunk's solve
# with its own forces taken off.
function _composedSolve!(X::AbstractMatrix, shift::_BorderedShift,
                         border::_Border, quadratics, plan::BlockPlan,
                         q::Quadratic, rhs::AbstractMatrix, offsets::Bool,
                         workspaces, workspace::Workspace;
                         again::Bool = false)::AbstractMatrix
    compressed = border.compressed
    system = shift.system
    S = system.S
    m, p = length(S), length(compressed.Λhost)
    function small!(rhs::AbstractMatrix,
                    offsets::Union{Bool, AbstractMatrix})::Matrix
        # The loose rows through their diagonal first, zero on S_L and on the
        # chunks' rows, which the chunks' solves then write: no row of X is
        # read before it is written (a new X of BigFloat holds undefined
        # entries).
        X .= system.inverseDiagonal .* rhs
        _inRuns(plan) do c
            chunk, ws = plan.chunks[c], workspaces[c]
            factor, chunkCompressed, chunkSystem = shift.chunks[c]
            chunkRhs = _chunkIn(ws, :chunkRhs, rhs, chunk, quadratics[c])
            chunkX = _scratch(ws, :chunkSolution, chunkRhs,
                              _shiftedEltype(factor, chunkCompressed,
                                             chunkRhs), size(chunkRhs)...)
            _shiftedSolve!(chunkX, factor, chunkCompressed, chunkSystem,
                           quadratics[c], chunkRhs, offsets === true, ws;
                           again)
            _chunkOut!(X, chunk, quadratics[c], chunkX)
            nothing
        end
        smallRhs = _smallRightHandSide(
            X, compressed, S, promote_type(eltype(X), eltype(system.B)), rhs,
            offsets)
        return isempty(smallRhs) ? smallRhs : _smallSolve(system, smallRhs)
    end
    rhs = _lessRemainder(rhs, compressed, offsets, workspace)
    solution = small!(rhs, offsets)
    again && p > 0 && (solution = small!(
        _lessForces!(X, compressed, rhs, solution, workspace)...))
    if p > 0
        η = solution[m+1:m+p, :]
        correction = _scratch(workspace, :borderTimes, X,
                              promote_type(eltype(compressed.prototype),
                                           eltype(η)), size(X)...)
        X .= X .- system.inverseDiagonal .*
                  _factorTimes!(correction, compressed, η)
        for (c, chunk) in enumerate(plan.chunks)
            Xc = shift.X[c]
            Xc === nothing && continue
            ηc = η[border.columns[c], :]
            _runsComplex(chunk, quadratics[c]) ||
                (view(X, chunk.rows, :) .-= multiply(Xc, _onDeviceOf(Xc, ηc));
                 continue)
            _chunkOut!(X, chunk, quadratics[c],
                       multiply(Xc, _onDeviceOf(Xc, eltype(Xc).(ηc)));
                       subtract = true)
        end
    end
    m > 0 && (view(X, S, :) .+= _onDeviceOf(X, solution[1:m, :]))
    return X
end

# The border's part of the energy split of the columns C (developer notes
# §10, "By the Lagrangian's block plan"): A⁻¹C = A₀⁻¹C′ with C′ = C − Ũ_bη_b,
# η_b and the loose small set's x_S from the border's system at σ = 0, whose
# right-hand side reads each chunk's rows through X_cᴴC_c = Ũ_b,cᴴA_c⁻¹C_c
# (A_c Hermitian) and the loose ones of S̄_L through the diagonal, so that
# the chunks are solved once, with C′. C′ is formed in workspace storage
# with fused multiply-adds for each border group of one column, as the
# energy split's g′ is (`_subtractGroupProduct!`). Returns (C′, x_S), the
# second on the host.
function _composedSplit(setup::_ChunkedSetup, C::AbstractMatrix,
                        workspace::Workspace)::NamedTuple
    (; plan, border, shift) = setup
    compressed = border.compressed
    (; layout, groups, Λhost) = compressed
    system = shift.system
    S = system.S
    m, p = length(S), length(Λhost)
    T = promote_type(eltype(C), eltype(compressed.prototype))
    loosePart = _scratch(workspace, (:borderSplit, :loose), C, T, size(C)...)
    loosePart .= system.inverseDiagonal .* C
    rhs = zeros(promote_type(T, eltype(system.B)), m + p, size(C, 2))
    m > 0 && (rhs[1:m, :] .= Array(C[S, :]))
    for group in groups
        rhs[m .+ group.columns, :] .=
            .-Array(_measure(layout, group, loosePart))
    end
    for (c, chunk) in enumerate(plan.chunks)
        Xc = shift.X[c]
        Xc === nothing && continue
        # (A proper chunk's in complex coordinates, X_cᴴC_c's real part the
        # realified product.)
        _runsComplex(chunk, setup.quadratics[c]) ||
            (rhs[m .+ border.columns[c], :] .-=
                 Array(multiply(Xc', view(C, chunk.rows, :)));
             continue)
        Cc = _chunkIn(workspace, (:borderSplit, :chunkRows), C, chunk,
                      setup.quadratics[c])
        rhs[m .+ border.columns[c], :] .-= real.(Array(multiply(Xc', Cc)))
    end
    solution = m + p == 0 ? rhs : _smallSolve(system, rhs)
    xS, η = solution[1:m, :], solution[m+1:m+p, :]
    C′ = copyto!(_scratch(workspace, (:borderSplit, :rest), C, T, size(C)...),
                 C)
    for group in groups
        _subtractGroupProduct!(C′, layout, group, η[group.columns, :])
    end
    return (; C′, xS)
end

# A⁻¹C into Z through a bordered setup, for a Lagrangian's slot
# (`_splitSolve!`): the border's part of the split (`_composedSplit`), each
# chunk's split solve of its rows of C′, and on the loose coordinates
# (D_S̄_L)⁻¹C′ and the small set's x_S.
function _composedSplitSolve!(Z::AbstractMatrix, setup::_ChunkedSetup,
                              q::Quadratic, C::AbstractMatrix,
                              workspace::Workspace)::AbstractMatrix
    (; plan, quadratics, setups, border, shift) = setup
    (; C′, xS) = _composedSplit(setup, C, workspace)
    # The loose rows first, as in `_composedSolve!`.
    Z .= shift.system.inverseDiagonal .* C′
    runWorkspace = _runWorkspaces(plan, workspace)
    _inRuns(plan) do c
        chunk, chunkWorkspace = plan.chunks[c], runWorkspace[c]
        chunkC = _chunkIn(chunkWorkspace, :splitRows, C′, chunk, quadratics[c])
        chunkZ = _scratch(chunkWorkspace, :splitSolution, chunkC,
                          _chunkSide(chunk, quadratics[c], eltype(Z)),
                          size(chunkC)...)
        _splitSolve!(chunkZ, setups[c], quadratics[c], chunkC, chunkWorkspace;
                     overwrite = true)
        _chunkOut!(Z, chunk, quadratics[c], chunkZ)
        nothing
    end
    isempty(shift.system.S) ||
        (view(Z, shift.system.S, :) .= _onDeviceOf(Z, xS))
    return Z
end

# The count of A's eigenvalues below σ through the composition, each chunk's
# structure built from `systemsOf(c)` in a workspace of its own under
# `workspace`; through the whole quadratic's systems, made here, where the
# composition cannot be trusted at σ.
function _composedCount(border::_Border, quadratics, plan::BlockPlan, method,
                        scales::NamedTuple, σ::Real, systemsOf,
                        workspace::Workspace, q::Quadratic)::_Count
    shifted = [_ShiftedSystems(systemsOf(c), method,
                               _subWorkspace(workspace, (:chunk, c)))
               for c in eachindex(plan.chunks)]
    shift = _borderedShift(border, quadratics, plan, method, scales, σ,
                           c -> shifted[c], workspace)
    shift === nothing || return shift.count
    whole = _ShiftedSystems(q, method, _subWorkspace(workspace, :whole),
                            blockPlan(q; path = :whole); scales)
    return _countBelow(whole, σ)
end

# InertiaCount and DirectEigen with a border: the counts composed at each
# shift (`_borderedShift`), and where a shift cannot be composed, the whole
# quadratic's at that shift (its systems made at the first such shift, with
# the same scales). InertiaCount counts at its two shifts as for the whole
# quadratic. DirectEigen bisects on the composed counts from a bracket of
# the whole quadratic (`_borderBracket`), as the whole path does, and finds
# the eigenvector by inverse iteration through the composition
# (`_composedInverseIteration`). `kept`, a chunked setup of q's, gives the
# chunks' quadratics, the scales, the border and the chunks' systems to
# start from, as for the chunks without a border.
function _borderedCheck(method::Union{DirectEigen, InertiaCount},
                        q::Quadratic{T}, plan::BlockPlan, rng::AbstractRNG,
                        workspace::Workspace,
                        kept::Union{Nothing, _ChunkedSetup}
                        )::EigenResult where {T}
    RealT = real(T)
    quadratics, scales = _chunkParts(q, plan, kept)
    border = kept === nothing || kept.border === nothing ?
             _borderParts(q, plan, method, scales, quadratics) : kept.border
    workspaces = [_subWorkspace(workspace, (:borderChunk, c))
                  for c in eachindex(plan.chunks)]
    systems = _inRuns(plan) do c
        kept === nothing ?
            _ShiftedSystems(quadratics[c], method, workspaces[c],
                            blockPlan(quadratics[c]; path = :whole); scales) :
            _ShiftedSystems(kept.setups[c].systems, method, workspaces[c])
    end
    borderWorkspace = _subWorkspace(workspace, :border)
    whole = Ref{Union{Nothing, _ShiftedSystems}}(nothing)
    function wholeSystems()::_ShiftedSystems
        whole[] === nothing && (whole[] = _ShiftedSystems(
            q, method, _subWorkspace(workspace, :borderWhole),
            blockPlan(q; path = :whole); scales))
        return whole[]
    end
    shiftAt(σ)::Union{Nothing, _BorderedShift} =
        _borderedShift(border, quadratics, plan, method, scales, σ,
                       c -> systems[c], borderWorkspace)
    reformations = Ref(0)      # of the counts below, as each is taken
    function below(σ)::_Count
        shift = shiftAt(σ)
        c = shift === nothing ? _countBelow(wholeSystems(), σ) : shift.count
        reformations[] += c.reformed
        return c
    end
    factorizationError()::Float64 = max(
        maximum(s -> s.factorizationError[], systems; init = 0.0),
        whole[] === nothing ? 0.0 : whole[].factorizationError[])
    coreRank()::Int = sum(c -> _realDimension(plan.chunks[c], quadratics[c]) *
                               max(systems[c].coreRank[], 0),
                          eachindex(systems); init = 0) +
                      length(border.compressed.Λhost)
    if method isa InertiaCount
        if iszero(scales.dMax)               # A = 0: every eigenvalue is zero
            return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                               factorizationError(), coreRank(),
                               (zero(RealT), zero(RealT)))
        end
        counts, status, bracket, negativeCount =
            _inertiaVerdict(below, _countShifts(method, scales.dMax))
        return EigenResult(nothing, nothing, NaN, status, counts, 0,
                           negativeCount, factorizationError(), coreRank(),
                           bracket, (;), reformations[])
    end
    tolerance = RealT(method.tolerance)
    countAtZero = Ref{Union{Nothing, _Count}}(nothing)
    counted(σ)::_Count = !iszero(σ) ? below(σ) :
                         countAtZero[] !== nothing ? countAtZero[] :
                         (countAtZero[] = below(σ))
    resolution(x...)::Real = tolerance * max(maximum(abs, x), scales.dMax)
    solveAt(rhs, shift)::AbstractMatrix =
        _composedSolve!(similar(rhs, T, size(rhs)...), shift, border,
                        quadratics, plan, q, rhs, false, workspaces,
                        borderWorkspace)
    lo, hi = _borderBracket(q, scales)
    step = max(tolerance * scales.dMax, floatmin(RealT))
    lo = _widen(lo, -step, σ -> !_noneBelow(counted(σ)))
    hi = _widen(hi, step, σ -> !_someBelow(counted(σ)))
    # The bisection accelerated as where every count refactors
    # (`_acceleratedBisection`, by its search, `_acceleratedSearch`): every
    # composed count refactors every chunk, and its solve of the current
    # vector gives the next, and the next shift, its Rayleigh quotient;
    # once that settles, two counts around it close the bracket. A shift
    # that cannot be composed takes the whole quadratic's count, without a
    # solve: the search bisects on. A count that is not certified moves
    # neither end, and the search bisects the parts of the bracket beside
    # such shifts (`_nextShift`; developer notes §6, "Certified counts").
    function structureAt(σ)::Tuple
        shift = shiftAt(σ)
        c = shift === nothing ? _countBelow(wholeSystems(), σ) : shift.count
        reformations[] += c.reformed
        return c, shift === nothing ? nothing : rhs -> solveAt(rhs, shift)
    end
    w = _randomBlock(rng, _prototype(q), T, q.n, 1)
    w ./= norm(w)
    lo, hi, bisections, w, settled =
        _acceleratedSearch(RealT, structureAt, counted, resolution, lo, hi,
                           w, method.maxBisections)
    status = settled ? :converged : :maxIterations
    λ = (lo + hi) / 2
    negativeCount = _negativeCount(counted(zero(RealT)), lo)
    # With equalities, the eigenvector is a direction of S and its residual
    # is taken there, as on the whole path (`_inverseIteration`).
    projector = _equalityProjector(q)
    w, residual, products = _composedInverseIteration(
        q, method, scales, λ, lo, hi, rng, shiftAt, solveAt, wholeSystems;
        start = w, projector)
    details = projector === nothing ? (;) :
              (; equalityError = _equalityError(reshape(w, :, 1), projector,
                                                false))
    return EigenResult(λ, w, residual, status, bisections, products,
                       negativeCount, factorizationError(), coreRank(),
                       (lo, hi), details, reformations[])
end

# Inverse iteration with the shift σ just below the bracket, through the
# composition at σ (`shiftAt`, `solveAt(rhs, shift)`), on the ladder of
# shifts of `_inverseIteration` (`_ladderIteration`), from `start` (the
# bisection's last vector); where the composition cannot be trusted at a
# shift, the whole quadratic's iteration takes over (`wholeSystems`), from
# the same start. With equalities (`projector`, that of q's, in the
# border): the iterate on S's directions, where the composed solves leave
# it to rounding, and the residual projected onto them, as
# `_inverseIteration` has them.
function _composedInverseIteration(q::Quadratic, method::DirectEigen,
                                   scales::NamedTuple, λ, lo, hi, rng,
                                   shiftAt, solveAt, wholeSystems;
                                   start::AbstractMatrix,
                                   projector = _equalityProjector(q)
                                   )::Tuple{AbstractVector, Float64, Int}
    function solverAt(σ)::Union{Nothing, Function}
        shift = shiftAt(σ)
        return shift === nothing ? nothing : w -> solveAt(w, shift)
    end
    return _ladderIteration(
        q, method, scales.dMax, scales.normA, λ, lo, hi, start, projector;
        solverAt, product = w -> applyA(q, w),
        otherwise = () -> _inverseIteration(wholeSystems(), λ, lo, hi, rng;
                                            start, projector))
end

# A bracket of λ_min of the whole quadratic from its structure: below, the
# Gershgorin bound of D + Ξ less the factored part's bound
# ‖U|C|Uᴴ‖ ≤ ‖A‖ − ‖D + Ξ‖ of the scales, which is not needed where every
# core is positive semidefinite (Weyl); above, the smallest diagonal entry of
# A, the Rayleigh quotient of a coordinate vector. With equalities the lower
# end stands for A on S's directions, and the upper is a first guess, a
# coordinate vector being no direction of S: the caller moves each end by
# certified counts before it bisects (`_widen`), which makes them ends.
function _borderBracket(q::Quadratic{T},
                        scales::NamedTuple)::Tuple{Real, Real} where {T}
    RealT = real(T)
    lower, _ = _pointwiseBounds(q)
    semidefinite = all(group -> minimum(hermitianEigenvalues(
                                    Array(group.C))) >= 0, q.lowRank)
    pointwise = q.D === nothing && q.couplings === nothing ? zero(RealT) :
                _pointwiseNorm(q)
    lo = semidefinite ? RealT(lower) :
         RealT(lower) - (scales.normA - pointwise)
    diagonal = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) :
               copy(real.(q.D.diag))
    for group in q.lowRank
        part = vec(sum(real.(multiply(group.U, _onDeviceOf(group.U,
                                                           Array(group.C))) .*
                             conj.(group.U)); dims = 2))
        for (rowsGroup, rowsX) in _sharedRuns(q.layout, group.support,
                                              _allBlocks(q.layout))
            view(diagonal, rowsX) .+= view(part, rowsGroup)
        end
    end
    return lo, RealT(minimum(diagonal))
end

# =============================================================================
# Helpers
# =============================================================================

# Whether a plan splits its quadratic into chunks.
_isChunked(plan::BlockPlan)::Bool =
    length(plan.chunks) > 1 || first(plan.chunks).path === :blocks ||
    !isempty(plan.border)

# The rows `rows` of A (a chunk's, as a device index set) in workspace
# storage under `role`.
function _chunkRows(workspace::Workspace, role, A::AbstractMatrix,
                    rows)::AbstractMatrix
    out = _scratch(workspace, role, A, eltype(A), length(rows), size(A, 2))
    out .= view(A, rows, :)
    return out
end

# -----------------------------------------------------------------------------
# Proper chunks at a call (developer notes §6, "Mixed chunks")
# -----------------------------------------------------------------------------
#
# A proper chunk's quadratic Q at a call is complex (`_properChunk`), and the
# whole quadratic, its realification, real: its arrays cross between the
# whole's rows and Q's coordinates (`_chunkIn`, `_chunkOut!`), and its
# counts and ranks are in complex dimensions, each two real ones (R3,
# `_realDimension`). A plan with lenses serves real quadratics
# (`_checkPlan`), so a chunk with a lens whose quadratic is complex is a
# proper one.

# Whether Q, the quadratic of `chunk` at this call, is a proper chunk's.
_runsComplex(chunk::_PlanChunk, Q::Quadratic)::Bool =
    chunk.lens !== nothing && eltype(Q) <: Complex

# The real dimensions of each of a chunk's coordinates at this call: two for
# a proper chunk's, one otherwise.
_realDimension(chunk::_PlanChunk, Q::Quadratic)::Int =
    _runsComplex(chunk, Q) ? 2 : 1

# The rows of A (on the whole quadratic's rows) on a chunk, as its quadratic
# Q at this call takes them, in workspace storage under `role`: a proper
# chunk's complex coordinates, from the rows Re and Im of each (A real,
# `_setupSolve!` splits complex columns), and otherwise the rows
# (`_chunkRows`).
function _chunkIn(workspace::Workspace, role, A::AbstractMatrix,
                  chunk::_PlanChunk, Q::Quadratic)::AbstractMatrix
    _runsComplex(chunk, Q) || return _chunkRows(workspace, role, A, chunk.rows)
    eltype(A) <: Real ||
        error("internal: a proper chunk takes real columns")
    (; reRows, imRows) = chunk.lens
    out = _scratch(workspace, role, A, Complex{eltype(A)}, length(reRows),
                   size(A, 2))
    out .= complex.(view(A, reRows, :), view(A, imRows, :))
    return out
end

# X's rows on a chunk from Y, an array of the chunk's quadratic Q at this
# call (`_chunkIn`'s inverse): a proper chunk's complex coordinates
# realified, and otherwise Y on the rows; subtracted with `subtract`.
function _chunkOut!(X::AbstractVecOrMat, chunk::_PlanChunk, Q::Quadratic,
                    Y::AbstractVecOrMat; subtract::Bool = false)::Nothing
    if !_runsComplex(chunk, Q)
        subtract ? (_rowView(X, chunk.rows) .-= Y) :
                   (_rowView(X, chunk.rows) .= Y)
        return nothing
    end
    (; reRows, imRows) = chunk.lens
    re, imaginary = real.(Y), imag.(Y)
    if subtract
        _rowView(X, reRows) .-= re
        _rowView(X, imRows) .-= imaginary
    else
        _rowView(X, reRows) .= re
        _rowView(X, imRows) .= imaginary
    end
    return nothing
end

# An array in a chunk's stacking (the rows of its blocks in order) as the
# chunk's quadratic Q at this call takes it: a proper chunk's complex
# coordinates (its rows Re and Im interleaved), and otherwise itself.
_onChunkSide(B::AbstractMatrix, chunk::_PlanChunk,
             Q::Quadratic)::AbstractMatrix =
    !_runsComplex(chunk, Q) ? B :
    complex.(view(B, 1:2:size(B, 1), :), view(B, 2:2:size(B, 1), :))

# The element type on a chunk's side of an array of element type T on the
# whole quadratic's rows: complex for a proper chunk's coordinates.
(_chunkSide(chunk::_PlanChunk, Q::Quadratic, ::Type{T})::Type) where {T} =
    _runsComplex(chunk, Q) ? Complex{real(T)} : T

# The element type on the whole quadratic's rows of chunk c's solve with the
# right-hand side E: a proper chunk's complex solve, realified, is real
# there.
function _chunkEltype(setup::_ChunkedSetup, c::Integer,
                      E::AbstractArray)::Type
    chunk, Q, chunkSetup = setup.plan.chunks[c], setup.quadratics[c],
                           setup.setups[c]
    _runsComplex(chunk, Q) || return _setupEltype(chunkSetup, E)
    S = _shiftedEltype(chunkSetup.factor, chunkSetup.compressed,
                       Complex{real(eltype(E))})
    return promote_type(real(S), eltype(E))
end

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

# `work(c)` for every chunk c, the runs of the plan in concurrent tasks (or
# here, for one run), each run's chunks one after another; the results in
# chunk order. An exception in a task is rethrown as itself, so that a
# caller's catch (a singular system) sees it as it would without tasks.
function _inRuns(work, plan::BlockPlan)::Vector
    length(plan.runs) == 1 && return [work(c) for c in only(plan.runs)]
    tasks = [Threads.@spawn([work(c) for c in run]) for run in plan.runs]
    results = Vector{Any}(undef, length(plan.chunks))
    failure = nothing
    for (run, task) in zip(plan.runs, tasks)
        try
            results[run] .= fetch(task)
        catch err
            failure === nothing &&
                (failure = err isa TaskFailedException ?
                           err.task.exception : err)
        end
    end
    failure === nothing || throw(failure)
    return [result for result in results]
end

# The quadratic of each chunk of the plan at this call, in the plan's runs,
# and the whole quadratic's scales from them (`_chunkScales`), with the
# border's factored norm where there is a border.
function _chunkQuadratics(q::Quadratic, plan::BlockPlan)::Tuple
    pointwiseNorm = _pointwiseNorm(q)
    made = _inRuns(plan) do c
        chunk = _chunkQuadratic(q, plan.chunks[c])
        (chunk, _wholeFactoredNorm(chunk))
    end
    quadratics = Quadratic[first(made_c) for made_c in made]
    border = isempty(plan.border) ? 0 : _borderNorm(q, plan.border)
    return quadratics, _chunkScales(q, pointwiseNorm,
                                    [last(made_c) for made_c in made], border)
end

# The factored part's term of normBound(q) by the chunks of `plan`
# (`_factoredNorm`), each chunk's from its own groups' Gram matrix: as the
# direct methods take it on the block path (`_chunkScales`).
function _plannedFactoredNorm(q::Quadratic{T},
                              plan::BlockPlan)::real(T) where {T}
    norms = _inRuns(plan) do c
        _wholeFactoredNorm(_chunkQuadratic(q, plan.chunks[c]))
    end
    border = isempty(plan.border) ? 0 : _borderNorm(q, plan.border)
    return _chunkFactored(real(T), norms, border)
end

# The factored part's term from the chunks' and the border's: the largest
# chunk's, the chunks' groups sharing no block, plus the border's (the
# triangle inequality); at most twice the whole's ‖U|C|Uᴴ‖, each term being
# at most that (a sum of semidefinite parts).
_chunkFactored(::Type{RealT}, factoredNorms, border::Real) where {RealT} =
    RealT(maximum(factoredNorms; init = zero(RealT)) + RealT(border))

# The border groups' term of normBound, ‖U_b|C_b|U_bᴴ‖ (`_factoredScale`).
function _borderNorm(q::Quadratic{T}, border::Vector{Int})::real(T) where {T}
    groups = q.lowRank[border]
    pairs = _groupPairs(q.layout, [group.support for group in groups])
    return real(T)(_factoredScale(groups,
                                  _stackedGram(q.layout, groups, pairs)))
end

# The quadratic of a chunk at this call: the template's structure with q's
# values on the chunk, sharing q's arrays (the groups' U, β and C, the
# couplings' ξ) and gathering its diagonal. Without linear part, offsets or
# constant: the solves take their right-hand sides from q. A chunk with a
# lens (that of a mixed quadratic's plan, q its realification) is the
# complex quadratic whose realification it is where it is proper and q's
# values on it have the realified form exactly (`_properChunk`), and
# otherwise takes the structure of its phase-normalized pairs where the
# diagonal holds them and its complex couplings are realified exactly
# (developer notes §6, "Mixed chunks").
function _chunkQuadratic(q::Quadratic{T},
                         chunk::_PlanChunk)::Quadratic where {T}
    lens = chunk.lens
    lens === nothing || lens.complex === nothing ||
        !_isRealifiedChunk(q, chunk) || return _properChunk(q, chunk)
    template = chunk.template
    D = q.D === nothing ? nothing : Diagonal(q.D.diag[chunk.rows])
    lowRank = template.lowRank === nothing ? nothing :
              [LowRank{T}(_GivenParts(), q.lowRank[g].U, q.lowRank[g].β,
                          q.lowRank[g].C, planned.support, q.lowRank[g].hard)
               for (g, planned) in zip(chunk.groups, template.lowRank)]
    couplings = template.couplings === nothing ? nothing :
                [_coupling(planned.k, planned.l, planned.rows, planned.cols,
                           q.couplings[i].ξ, planned.globalRows,
                           planned.globalCols, planned.ports)
                 for (i, planned) in zip(chunk.couplings, template.couplings)]
    phased = lens === nothing ? nothing : lens.phased
    pointwise = phased !== nothing && _phasesHold(phased.phases, D) &&
                _twinsRealified(q, chunk) ? phased : template.pointwise
    return Quadratic{T}(template, zero(real(T)), nothing, D, lowRank,
                        couplings, nothing, nothing; pointwise)
end

# A proper chunk's quadratic at this call: the complex quadratic whose
# realification q is on the chunk (`_isRealifiedChunk`), the lens's
# template with q's values read back into their field (`_complexGroup`,
# `_complexValues`), its diagonal from the rows Re.
function _properChunk(q::Quadratic{T},
                      chunk::_PlanChunk)::Quadratic where {T}
    lens = chunk.lens
    template = lens.complex
    D = q.D === nothing ? nothing : Diagonal(q.D.diag[lens.reRows])
    lowRank = template.lowRank === nothing ? nothing :
              [_complexGroup(q.lowRank[g], planned.support)
               for (g, planned) in zip(chunk.groups, template.lowRank)]
    couplings = template.couplings === nothing ? nothing :
                [_coupling(planned.k, planned.l, planned.rows, planned.cols,
                           _complexValues(q.couplings[chunk.couplings[p]].ξ,
                                          q.couplings[chunk.couplings[p+1]].ξ),
                           planned.globalRows, planned.globalCols,
                           planned.ports)
                 for (p, planned) in zip(lens.twins, template.couplings)]
    return Quadratic{Complex{T}}(template, zero(T), nothing, D, lowRank,
                                 couplings, nothing, nothing)
end

# Whether q's values on a proper chunk are the realification of complex
# ones, exactly: its diagonal equal on the rows Re and Im of each
# coordinate, each factor group a realified complex one
# (`_isRealifiedGroup`), and each pair of realified couplings the twins of
# a complex coupling (`_isRealifiedTwin`). Always so for a realification;
# the checks keep the lens from a real quadratic of the same pattern that
# is not one.
function _isRealifiedChunk(q::Quadratic, chunk::_PlanChunk)::Bool
    lens = chunk.lens
    q.D === nothing ||
        all(view(q.D.diag, lens.reRows) .== view(q.D.diag, lens.imRows)) ||
        return false
    all(g -> _isRealifiedGroup(q.lowRank[g]), chunk.groups) || return false
    return _twinsRealified(q, chunk)
end

# Whether each pair of the chunk's realified couplings that comes from one
# complex coupling (`lens.twins`) has the realified form exactly.
_twinsRealified(q::Quadratic, chunk::_PlanChunk)::Bool =
    all(p -> _isRealifiedTwin(q.couplings[chunk.couplings[p]].ξ,
                              q.couplings[chunk.couplings[p+1]].ξ),
        chunk.lens.twins)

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

# The whole quadratic's scales from its chunks' factored norms, for every
# chunk's methods: normBound(q) = ‖P‖ + ‖U|C|Uᴴ‖ with ‖U|C|Uᴴ‖ the largest of
# the chunks' (the Gram matrix of the stacked U and the cores' S are block
# diagonal over the chunks), the scale of D + Ξ, and d_max, as
# `_ShiftedSystems` and the compression take them. A border's term `border`
# adds to the chunks' largest: their sum bounds ‖U|C|Uᴴ‖ (by the triangle
# inequality, the chunks' part being block diagonal), which normBound(q)
# takes from the whole stacked Gram matrix, of the order of all the columns,
# and so exceeds it by at most a factor of two (developer notes §6, "The
# border").
function _chunkScales(q::Quadratic{T}, pointwiseNorm::Real, factoredNorms,
                      border::Real = 0)::NamedTuple where {T}
    RealT = real(T)
    factored = _chunkFactored(RealT, factoredNorms, border)
    normA = _checkFinite(pointwiseNorm + factored)
    scale = q.pointwise === nothing ? zero(RealT) : RealT(pointwiseNorm)
    dMax = pointwiseNorm > 0 ? RealT(pointwiseNorm) : factored
    return (; normA, scale, dMax)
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
