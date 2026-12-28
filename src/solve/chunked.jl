# The direct methods by the chunks of a block plan (developer notes §6,
# "Block plans"): a solve's setup, the definite checks, and what a
# Lagrangian's evaluation slot solves, each chunk a quadratic of its own in
# concurrent tasks and the results composed. With a border the composition
# is in border.jl, borderCount.jl and borderCheck.jl.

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
                           at = c -> _Structure(setups[c].factor,
                                                setups[c].compressed,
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
    solutionType(c, rows)::Type = _setupEltype(setups[c], rows)
    return _onChunks!(X, plan, quadratics, rhs, workspaces,
                      (:chunkRhs, :chunkSolution),
                      solutionType) do chunkX, c, chunkRhs, chunkWorkspace
        _setupSolve!(chunkX, setups[c], quadratics[c], chunkRhs, offsets,
                     chunkWorkspace; again)
    end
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
# (src/qcqp/slots.jl), chunk by chunk on the chunk's rows, in tasks: A⁻¹C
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
    return _chunksSplitSolve!(Z, setup, C, workspace)
end

# Each chunk's split solve of its rows of C into its rows of Z, in its
# run's workspace (`_runWorkspaces`): the chunks' part of a chunked setup's
# split solve, without a border and with one (`_composedSplitSolve!`,
# src/solve/border.jl).
function _chunksSplitSolve!(Z::AbstractMatrix, setup::_ChunkedSetup,
                            C::AbstractMatrix,
                            workspace::Workspace)::AbstractMatrix
    (; plan, quadratics, setups) = setup
    solutionType(c, rows)::Type = _chunkSide(plan.chunks[c], quadratics[c],
                                             eltype(Z))
    return _onChunks!(Z, plan, quadratics, C, _runWorkspaces(plan, workspace),
                      (:splitRows, :splitSolution),
                      solutionType) do chunkZ, c, chunkC, chunkWorkspace
        _splitSolve!(chunkZ, setups[c], quadratics[c], chunkC, chunkWorkspace;
                     overwrite = true)
    end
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
