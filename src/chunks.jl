# The chunks of a block plan at a call (developer notes §6, "Block plans"):
# each chunk's quadratic with the whole quadratic's scales, the arrays that
# cross between the whole's rows and a chunk's coordinates, and the chunks'
# work in the plan's runs. The plan is made in src/blockPlan.jl; the solves
# and checks by chunks are in src/solve/chunked.jl.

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

# An operation on columns, chunk by chunk in the plan's runs: for each chunk
# c its rows of A as its quadratic takes them (`_chunkIn`, in
# `workspaces[c]` under `roles[1]`), `work!(out, c, rows, workspaces[c])`
# into an array of theirs of element type `outType(c, rows)` (under
# `roles[2]`), and that array into the chunk's rows of X (`_chunkOut!`).
# A and X are on the whole quadratic's rows, and A is not changed; the rows
# outside the chunks are the caller's.
function _onChunks!(work!, X::AbstractMatrix, plan::BlockPlan, quadratics,
                    A::AbstractMatrix, workspaces, roles::Tuple{Any, Any},
                    outType)::AbstractMatrix
    _inRuns(plan) do c
        chunk, workspace = plan.chunks[c], workspaces[c]
        rows = _chunkIn(workspace, roles[1], A, chunk, quadratics[c])
        out = _scratch(workspace, roles[2], rows, outType(c, rows),
                       size(rows)...)
        work!(out, c, rows, workspace)
        _chunkOut!(X, chunk, quadratics[c], out)
        nothing
    end
    return X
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

# The factored part's extreme eigenvalues by the chunks of `plan`, a plan
# with no group set aside (`_factorBounds`), each chunk's from its own
# groups' Gram matrix (`_wholeFactorBounds`): the chunks' groups share no
# block, so that their sum's extremes are the least of the chunks' lower
# ends and the greatest of their upper ends, the whole's but for the
# rounding, each chunk's widening by its own columns. The border of such a
# plan holds the equality groups of a quadratic held to equalities and no
# other, whose cores are zero: they add nothing.
function _plannedFactorBounds(q::Quadratic{T}, plan::BlockPlan
                              )::Tuple{real(T), real(T)} where {T}
    RealT = real(T)
    bounds = _inRuns(plan) do c
        _wholeFactorBounds(_chunkQuadratic(q, plan.chunks[c]))
    end
    return RealT(minimum(first, bounds; init = zero(RealT))),
           RealT(maximum(last, bounds; init = zero(RealT)))
end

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
# constant: the solves take their right-hand sides from q. With `linear`, for
# a chunk that is solved as a quadratic of its own, with q's linear part and
# the diagonal's offsets on its rows (`_partQuadratic`,
# src/solve/merged/solve.jl, which adds them to the quadratic made here;
# `covered`, the blocks of q's diagonal parts, from a caller with many
# chunks), still without constant. A chunk with a
# lens (that of a mixed quadratic's plan, q its realification) is the
# complex quadratic whose realification it is where it is proper and q's
# values on it have the realified form exactly (`_properChunk`), and
# otherwise takes the structure of its phase-normalized pairs where the
# diagonal holds them and its complex couplings are realified exactly
# (developer notes §6, "Mixed chunks").
function _chunkQuadratic(q::Quadratic{T}, chunk::_PlanChunk;
                         linear::Bool = false,
                         covered = linear ? _offsetBlocks(q) : nothing
                         )::Quadratic where {T}
    linear && return _partQuadratic(q, chunk, covered)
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
