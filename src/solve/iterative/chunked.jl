# Conjugate gradients chunk by chunk (developer notes §7, "Held columns by
# the chunks"): a solve that holds columns, the stiff ones (stiff.jl) or with
# `complement` every one (complement.jl), on a quadratic whose blocks fall
# into chunks that nothing joins. Each chunk is a quadratic of its own, with
# its own linear part, solved by the same entries; the solutions stand side
# by side, and the certificates are the whole quadratic's. The held columns,
# dense over the rows that they are formed on, then cost each chunk its own
# size, where over every row they cost the square of the number of blocks.

# x⊛ into x and the fields of W into Y, either of them nothing for no such
# solve (as `_complementSolves!` takes them), chunk by chunk in the plan's
# runs, by `method` as the caller has it: a chunk that the complement form
# declines goes on without it, as a whole quadratic does. Returns the two
# results, each composed of the chunks' (`_composedResult`). `q`: the solved
# form; `normA`: its bound on ‖A‖, from a caller that has it.
function _chunkedSolves!(x, Y, chunks::_ProductChunks,
                         method::ConjugateGradient, q::Quadratic, W,
                         workspace::Workspace;
                         normA::Real = _cgNorm(q, chunks.plan))::Tuple
    (; plan, solved, given) = chunks
    Wmatrix = _columns(q, W)
    # A right-hand side that is not finite is not solved (nothing for its
    # norms).
    pointNorms = x === nothing ? nothing :
                 _finiteNorms(q, nothing, workspace)
    fieldNorms = Y === nothing ? nothing :
                 _finiteNorms(q, Wmatrix, workspace)
    X = pointNorms === nothing ? nothing : _asMatrix(x)
    Z = fieldNorms === nothing ? nothing : _asMatrix(Y)
    # (Made here: a workspace's table is not for concurrent tasks to add to.)
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(plan.chunks)]
    results = X === nothing && Z === nothing ? [] : _inRuns(plan) do c
        chunk, Q, ws = plan.chunks[c], solved[c], workspaces[c]
        options = (; plan = blockPlan(Q; path = :whole), given = given[c])
        Xc = X === nothing ? nothing :
             _scratch(ws, :chunkPoint, X, eltype(X), Q.n, 1)
        Zc = Z === nothing ? nothing :
             _scratch(ws, :chunkFields, Z, eltype(Z), Q.n, size(Z, 2))
        Wc = Z === nothing ? nothing :
             _chunkIn(ws, :chunkRhs, Wmatrix, chunk, Q)
        point, fields =
            Z === nothing ?
            (_solve!(method, Q, Xc, nothing, ws; options...), nothing) :
            X === nothing ?
            (nothing, _solve!(method, Q, Zc, Wc, ws; options...)) :
            _solveBoth!(method, Q, Xc, Zc, Wc, ws; options...)
        X === nothing || _chunkOut!(X, chunk, Q, Xc)
        Z === nothing || _chunkOut!(Z, chunk, Q, Zc)
        (point, fields)
    end
    composed(out, made, columns, norms)::SolveResult =
        norms === nothing ? _nonFiniteSolve(out, nothing) :
        _composedResult(out, chunks, made, q, columns, normA, norms,
                        workspace)
    return x === nothing ? nothing :
           composed(x, first.(results), nothing, pointNorms),
           Y === nothing ? nothing :
           composed(Y, last.(results), Wmatrix, fieldNorms)
end

# The chunks of q, the solved form of `given`, for such a solve: those of
# the plan given, or without one the structure's components with the small
# ones merged and no group set aside (`_structurePlan`'s :grouped). Nothing
# where the solve stays whole: a plan of one chunk or with a border, and a
# quadratic that chunks do not serve, without factor groups, held to
# equalities (whose certificates need the projector of them all), mixed,
# with rule parts, or with two groups of one support (`_splitsByChunks`).
function _productChunks(q::Quadratic, given::Quadratic,
                        plan::Union{Nothing, BlockPlan}
                        )::Union{Nothing, _ProductChunks}
    (q.lowRank !== nothing && !_hasEqualities(q) && _splitsByChunks(q) &&
     _splitsByChunks(given)) || return nothing
    if plan === nothing
        blockCount(q.layout) > 1 || return nothing
        plan = _structurePlan(q, :grouped, Int[])
    else
        _checkPlan(plan, q)
    end
    (length(plan.chunks) > 1 && isempty(plan.border) &&
     all(chunk -> chunk.lens === nothing, plan.chunks)) || return nothing
    function made(whole::Quadratic)::Vector{Quadratic}
        covered = _offsetBlocks(whole)
        return _inRuns(plan) do c
            _chunkQuadratic(whole, plan.chunks[c]; linear = true, covered)
        end
    end
    solved = made(q)
    return _ProductChunks(plan, solved, given === q ? solved : made(given))
end

# =============================================================================
# Helpers
# =============================================================================

# The norms of a solve's right-hand sides (`Wmatrix`, or nothing for q's
# own), the scale of its residuals, or nothing where one is not finite.
function _finiteNorms(q::Quadratic{T}, Wmatrix, workspace::Workspace
                      )::Union{Nothing, Vector{<:Real}} where {T}
    rhs = Wmatrix === nothing ?
          _asMatrix(_stationaryRightHandSide!(
              _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n),
              q)) : Wmatrix
    norms = _columnNorms(rhs)
    return _finiteRightHandSide(norms, rhs) ? norms : nothing
end

# The result of a solve whose chunks' solutions are in Xout, from the
# chunks' `results`: the residual is that of the true errors in the whole
# quadratic (`_cgResult`, whose product it counts), and the rest composes:
#
# - the status: a direction of negative curvature in one chunk is one of
#   A's, whatever the others say; otherwise the first that did not converge;
# - the direction: that chunk's on its rows and zero elsewhere, a unit
#   direction as it is, since the chunks share no row;
# - the iterations: the most of any chunk, since the chunks run side by side;
# - the products: the most of any chunk, since one product of every chunk
#   with its own rows is one of the whole's;
# - the factorization error: the largest;
# - the details: `_composedDetails`.
function _composedResult(Xout::AbstractVecOrMat, chunks::_ProductChunks,
                         results::Vector, q::Quadratic, Wmatrix, normA::Real,
                         rhsNorms, workspace::Workspace)::SolveResult
    X = _asMatrix(Xout)
    curved = findfirst(result -> result.direction !== nothing, results)
    open = findfirst(result -> result.status !== :converged, results)
    status = curved !== nothing ? :negativeCurvature :
             open !== nothing ? results[open].status : :converged
    direction = nothing
    if curved !== nothing
        d = results[curved].direction
        direction = fill!(similar(d, eltype(d), q.n), 0)
        _chunkOut!(direction, chunks.plan.chunks[curved],
                   chunks.solved[curved], d)
    end
    composed = _cgResult(Xout, X, q, Wmatrix, normA, rhsNorms, status,
                         maximum(result -> result.iterations, results),
                         maximum(result -> result.products, results),
                         direction, nothing, workspace,
                         _composedDetails(results))
    return _withFields(composed; factorizationError = maximum(
        result -> result.factorizationError, results))
end

# What a solve by chunks reports beside its fields: `chunks`, how many; and
# what its chunks report, each from those that report it:
#
# - `stiffColumns`: the sum, the columns held in all;
# - `complement`: the columns and the set-ups' products summed, the least
#   rounds and the largest estimate, as over a solve's columns
#   (`_complementSolve!`), and `chunks`, how many the form took;
# - `preconditioner = :refused` where one chunk ran without one;
# - `preconditionerColumns`: the columns kept and the negative eigenvalues
#   counted, summed over the `chunks` whose preconditioner has them, and
#   :refused where none has;
# - `refinement`: that of the chunk whose terms cancel the most.
function _composedDetails(results::Vector)::NamedTuple
    reported(key::Symbol)::Vector =
        [result.details[key] for result in results
         if haskey(result.details, key)]
    details = (; chunks = length(results))
    stiff = reported(:stiffColumns)
    isempty(stiff) || (details = merge(details, (; stiffColumns = sum(stiff))))
    taken = reported(:complement)
    isempty(taken) || (details = merge(details, (; complement = (;
        columns = sum(form -> form.columns, taken), named = 0,
        products = sum(form -> form.products, taken),
        rounds = minimum(form -> form.rounds, taken),
        estimate = maximum(form -> form.estimate, taken),
        chunks = length(taken)))))
    isempty(reported(:preconditioner)) ||
        (details = merge(details, (; preconditioner = :refused)))
    asked = reported(:preconditionerColumns)
    kept = filter(columns -> columns isa NamedTuple, asked)
    isempty(asked) || (details = merge(details, (; preconditionerColumns =
        isempty(kept) ? :refused :
        (; kept = sum(columns -> columns.kept, kept),
         negativeCount = sum(columns -> columns.negativeCount, kept),
         chunks = length(kept)))))
    refined = reported(:refinement)
    isempty(refined) || (details = merge(details, (; refinement =
        refined[argmax([record.cancellation for record in refined])])))
    return details
end
