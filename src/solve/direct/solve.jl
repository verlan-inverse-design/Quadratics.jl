# The direct solve (developer notes §6): one setup for every right-hand
# side, the solves through its bordered system with a step of refinement,
# and what they read of a setup. The compression and the bordered systems
# are in ../compression.jl and ../bordered.jl, the shifted systems in
# shifts.jl.

# One right-hand side (x⊛ for W = nothing, or the fields of W) into X, the
# solution in the shape the caller asked for; or both, from one setup
# (`_directSolves!`). (A deflation space is a hint for the iterative methods:
# ignored here.) `norms`: the rules' kept norms (`_ShiftedSystems`), or
# nothing. `given`: the quadratic whose solved form q is.
function _solve!(method::DirectSolve, q::Quadratic, X, W,
                 workspace::Workspace; deflation = nothing,
                 plan::Union{Nothing, BlockPlan} = nothing,
                 norms = nothing, wall = nothing,
                 given::Quadratic = q)::SolveResult
    x, Y = W === nothing ? (X, nothing) : (nothing, X)
    stationary, fields, _ = _directSolves!(x, Y, q, W, method, workspace,
                                           workspace, plan; norms, wall, given)
    return something(stationary, fields)
end

function _solveBoth!(method::DirectSolve, q::Quadratic, x, Y, W,
                     workspace::Workspace; deflation = nothing,
                     plan::Union{Nothing, BlockPlan} = nothing,
                     wall = nothing, given::Quadratic = q
                     )::Tuple{SolveResult, SolveResult}
    stationary, fields, _ = _directSolves!(x, Y, q, W, method, workspace,
                                           workspace, plan; wall, given)
    return stationary, fields
end

# solve!(x, q), and with wall sources solve!(x, Y, q, W), by the direct method
# with its setup built in `setupWorkspace` and returned with the results, for
# a caller that keeps it: the solve of a Lagrangian's evaluation slot, whose
# caller holds it (`SolveSetup`) for the slot's solves of right-hand sides
# and its definite checks. The arrays must live on
# the quadratic's device (no copy is made), and the results are those of
# solve! bit for bit. The slot's solves and checks read the whole
# quadratic's setup as it is, unscaled,
# with `plan` its whole quadratic's. `norms`, `keptGram` and `projector`
# (that of q's equalities): what the caller keeps (`_ShiftedSystems`,
# `_directSolves!`), or nothing (missing for a projector formed here).
# `wall`: the wall's span, checked (`_checkWall`), for a setup with the span
# eliminated (src/solve/wall.jl), which takes none of the three. `given`: the
# quadratic whose solved form q is (`_directSolves!`).
function _solveKeepingSetup!(x::AbstractVector, Y, q::Quadratic, W,
                             method::DirectSolve, workspace::Workspace,
                             setupWorkspace::Workspace;
                             plan::BlockPlan = blockPlan(q; path = :whole),
                             norms = nothing, keptGram = nothing,
                             projector = missing, wall = nothing,
                             given::Quadratic = q)::Tuple
    _checkRules(q, "solve!")
    _checkSolution(q, x, nothing, "x")
    Y === nothing || _checkSolution(q, Y, W, "Y")
    _checkUnaliased(q, W, (Y === nothing ? (x,) : (x, Y))...)
    return _directSolves!(x, Y, q, W, method, workspace, setupWorkspace,
                          plan; rescale = false, norms, keptGram, projector,
                          wall, given)
end

# The direct solves of one call from one setup, built in `setupWorkspace`:
# x⊛ into x and the fields of W into Y, either of them nothing for no such
# solve, x⊛ first. Returns their results (nothing for the solve not asked
# for) and the setup. A quadratic beyond the direct methods' range is solved
# rescaled by a power of two (`_rangeExponent`), with W, which leaves the
# solutions as they are; with `rescale = false`, for a caller that keeps the
# setup, it is refused instead (developer notes §6, "The range by powers of
# two"). `norms` and `keptGram` (`_ShiftedSystems`) are q's own, and are
# not used when q is rescaled (with rule parts it never is); so is the
# projector of its equalities, which both solves share, formed here unless
# the caller keeps it (`projector`, an `EqualityProjector` or nothing).
# `given`: the quadratic as it was given, whose solved form q is, from which
# the span's part is formed (`_wallSpan`) and a solution whose terms cancel
# is refined (`_refineCancelled!`, src/solve/refinement.jl), to the working
# precision or to the `accuracy` that is asked for.
function _directSolves!(x, Y, q::Quadratic, W, method::DirectSolve,
                        workspace::Workspace, setupWorkspace::Workspace,
                        plan::Union{Nothing, BlockPlan};
                        rescale::Bool = true, norms = nothing,
                        keptGram = nothing, projector = missing,
                        wall = nothing, given::Quadratic = q,
                        accuracy::Union{Nothing, Real} = nothing)::Tuple
    a = _rangeExponent(given; light = rescale)
    if a !== nothing
        rescale || throw(ArgumentError(
            "the quadratic's scales lie beyond what the direct methods hold " *
            "unscaled in $(real(eltype(q))): rescale the objective and the " *
            "constraints"))
        given = _rescaled(given, a)
        q = _solvedForm(given)
        W = _rescaledRightHandSide(W, a)
        norms = keptGram = nothing
        projector = missing
    end
    # The merged solve, on the quadratic as given
    # (src/solve/merged/setup.jl), unless a block plan splits the quadratic
    # into chunks with a border (`_mergedTakes`); where it declines, the
    # bordered systems, on the solved form, which the entries leave to be
    # made here (`_solveEntry`): but for a wall's span beside rule parts,
    # which they do not take (`_declinedSpan`).
    if method.merged
        merged = :chunks
        _mergedTakes(given, plan) &&
            (merged = _mergedSolves!(x, Y, given, W, method, workspace;
                                     wall))
        merged isa Symbol || return merged
        _declinedSpan(given, wall, merged, "solve")
        if q === given
            q = _solvedForm(given)
            plan = _solvedPlan(given, q, plan, method)
        end
    end
    projector === missing && (projector = _equalityProjector(q))
    # With the wall's span: the setup of q held to the span's complement
    # and the span's Schur complement (src/solve/wall.jl).
    setup = wall === nothing ?
            _directSetup(method, q, setupWorkspace, plan; norms, keptGram) :
            _wallSetup(method, q, wall, setupWorkspace, _planOf(q, plan);
                       projector, given)
    stationary = x === nothing ? nothing :
                 _directSolve!(x, setup, method, q, nothing, workspace;
                               projector, given, accuracy)
    fields = Y === nothing ? nothing :
             _directSolve!(Y, setup, method, q, W, workspace; projector,
                           given, accuracy)
    return stationary, fields, setup
end

# A wall's span beside rule parts is the merged solve's alone among the
# direct solves (`_ruleSpanPoint`): where it declines such a quadratic
# (`declined`: why, as `_mergedSolves!` says it) the solve is refused, by
# name and with the reason, as the bordered systems refuse the span there
# (`_checkSpanRules`). Whatever else it declines the bordered systems
# take: equalities beside rule parts too, which their systems hold with the
# other columns of the compressed core (developer notes §6, "The merged
# solve", *The parts*: measured with the entry's refusal passed by, which
# stands for the method without the option).
function _declinedSpan(q::Quadratic, wall, declined::Symbol,
                       operation::String)::Nothing
    (q.rules !== nothing && wall !== nothing) || return nothing
    throw(ArgumentError(
        "$operation: the merged solve does not take this quadratic " *
        "($(_declineName(q, declined))), and the bordered systems do not " *
        "eliminate the wall's span with rule parts; ConjugateGradient and " *
        "WallComplement do, by products"))
end
# What the merged solve declines, for a refusal's message.
_declineName(q::Quadratic, declined::Symbol)::String =
    declined === :eltype ?
        "the element type $(eltype(q)) is beyond the machine's floats" :
    declined === :columns ?
        "columns of a wider element type than the quadratic's" :
    declined === :chunks ? "a block plan's chunks" :
    declined === :rules ?
        "the direct solve of the quadratic without its factor groups " *
        "does not solve it" :
    declined === :singular ? "a singular system" :
    declined === :equalities ?
        "equalities beside columns whose basis has no factor" :
    declined === :raised ? "more rows to raise than a point takes" :
    declined === :parts ?
        "equalities over parts that would be apart without them" :
    "no entry of the diagonal is positive"

# What every right-hand side of a direct solve shares, at σ = 0 (with
# couplings, in the factor basis of P = T D_T Tᴴ): the shifted systems, the
# factorization and compression, the partition and the bordered system that
# the solves use, the count of negative eigenvalues and the status from the
# counts.
# `scales`, when given, are a larger quadratic's (a block plan's chunk takes
# the whole quadratic's), and `norms` and `keptGram` what a caller keeps
# (`_ShiftedSystems`).
function _directSetup(method::DirectSolve, q::Quadratic{T},
                      workspace::Workspace,
                      plan::Union{Nothing, BlockPlan} = nothing;
                      scales::Union{Nothing, NamedTuple} = nothing,
                      norms = nothing, keptGram = nothing
                      )::Union{_DirectSetup, _ChunkedSetup} where {T}
    RealT = real(T)
    plan = _planOf(q, plan)
    _isChunked(plan) && return _chunkedSetup(method, q, workspace, plan)
    systems = _ShiftedSystems(q, method, workspace, plan; scales, norms,
                              keptGram)
    factor, compressed, _ = _shifted(systems, zero(RealT))
    systems.rules === nothing ||
        return _ruleDirectSetup(method, systems, factor, compressed)
    threshold, pivot = _threshold(systems), _pivot(systems)
    part = _partition(compressed, zero(RealT), threshold; pivot)
    system = _borderedSystem(compressed, zero(RealT), part, workspace)

    # Definiteness from inertia counts, which grow with the shift: besides
    # the count at 0, one count decides the status (`_solveStatus`). The
    # partition at 0 serves ±window too while window < threshold (then
    # |dᵢ ∓ window| > 0 on S̄), and so does the compression when it holds at
    # every shift; otherwise the count factors P − σ anew.
    atZero = _tallied(systems, _inertiaCount(compressed, system))
    window = RealT(method.singularTolerance) * compressed.dMax
    countAt(σ)::_Count =
        systems.fixed === nothing ? _countBelow(systems, σ) :
        _tallied(systems,
                 _inertiaCount(compressed,
                               _borderedSystem(compressed, σ,
                                               window < threshold ? part :
                                               _partition(compressed, σ,
                                                          threshold; pivot),
                                               workspace;
                                               forSolving = false)))
    negativeCount, status =
        method.statusCounts ? _solveStatus(atZero, countAt, window) :
                              (_certainValue(atZero), :converged)
    return _DirectSetup(systems, factor, compressed, part, system,
                        negativeCount, status)
end

# The solve of one right-hand side from the setup, into Xout (a vector for x⊛
# or a vector W, otherwise a matrix), with its own refinement. `projector`:
# that of q's equalities, and `given` and `accuracy` as `_directSolves!`
# takes them.
function _directSolve!(Xout::AbstractVecOrMat,
                       setup::Union{_DirectSetup, _ChunkedSetup, _WallSetup},
                       method::DirectSolve, q::Quadratic{T}, W,
                       workspace::Workspace;
                       projector = _equalityProjector(q),
                       given::Quadratic = q,
                       accuracy::Union{Nothing, Real} = nothing
                       )::SolveResult where {T}
    RealT = real(T)
    (; negativeCount) = setup
    normA = _setupNormA(setup)
    status = setup.status
    Wmatrix = _columns(q, W)
    # With equalities the solve is on S: the solution is moved onto it (the
    # solve leaves it there to rounding), every error is projected onto its
    # directions, and the equalities' own error is reported beside the
    # residual (developer notes §6, "Equalities"). Nothing without them.
    if W === nothing                     # rhs b, the offsets β kept apart
        b = _explicitLinear(q)           # b, the diagonal's offsets as D_t o_t
        rhs = _asMatrix(b === nothing ?
                        fill!(_scratch(workspace, :zeroRhs, _prototype(q), T,
                                       q.n), 0) : b)
        offsets = true
        rhsNorms = _rhsNorms(q, nothing, workspace, b)
    else
        rhs, offsets, rhsNorms = Wmatrix, false, _columnNorms(Wmatrix)
    end

    X = _asMatrix(Xout)          # the caller's array, the only one returned
    # What the refinement in twice the working precision did (below).
    refined = nothing
    try
        _setupSolve!(X, setup, q, rhs, offsets, workspace)
    catch err
        err isa SingularException || rethrow()
        # Where the certified counts find A itself not singular, the solution
        # is the extended type's, if there is one.
        refined = _solveBrokenDown!(X, setup, method, q, given, rhs, Wmatrix)
        if refined === nothing
            fill!(X, NaN)
            return SolveResult(Xout, :singular, Inf, 0, 0, nothing,
                               negativeCount, _setupFactorizationError(setup),
                               _setupCoreRank(setup),
                               projector === nothing ? 0.0 : Inf,
                               _setupReformations(setup))
        end
    end
    brokenDown = refined !== nothing
    _ontoEqualities!(X, projector, offsets)

    # Iterative refinement, column by column, keeping only improvements. The
    # errors come from the raw q in x, so refinement also corrects the
    # rounding of the factorization. A rule block solved by MINRES (no
    # factorization) takes the rule's steps of refinement.
    inexact = _setupInexact(setup)
    E = _trueErrors(q, X, Wmatrix, projector, workspace)
    residuals = _residuals(E, X, normA, rhsNorms)
    products = size(X, 2)
    steps = 0
    for step in 1:(brokenDown ? 0 : inexact ? method.ruleRefinementSteps :
                                              method.refinementSteps)
        _largest(residuals) <= eps(RealT) && break  # at the rounding level
        correction = _scratch(workspace, :correction, E,
                              _setupEltype(setup, E), size(E)...)
        try                                         # A·correction = E
            _setupCorrection!(correction, setup, q, E, workspace)
        catch err
            err isa SingularException || rethrow()
            break                                   # keep the solution we have
        end
        candidate = _scratch(workspace, :candidate, X,
                             promote_type(eltype(X), eltype(correction)),
                             size(X)...)
        candidate .= X .+ correction
        _ontoEqualities!(candidate, projector, offsets)
        candidateE = _trueErrors(q, candidate, Wmatrix, projector, workspace,
                                 :candidateErrors; like = X)
        candidateResiduals = _residuals(candidateE, candidate, normA,
                                        rhsNorms)
        products += size(X, 2)
        steps += 1
        better = candidateResiduals .< residuals
        any(better) || break
        betterRow = _deviceRow(X, better)
        X .= ifelse.(betterRow, candidate, X)
        E .= ifelse.(betterRow, candidateE, E)
        residuals = min.(residuals, candidateResiduals)
    end
    # Solutions whose terms cancel, and those that the residual still shows
    # to be lost, refined in twice the working precision.
    if !brokenDown && !inexact && method.refinementSteps > 0 &&
       all(isfinite, residuals)
        refined = _refineCancelled!(X, setup, method, q, given, rhs, Wmatrix,
                                    workspace, accuracy, residuals)
    end
    refined === nothing || refined.counted === nothing ||
        ((; negativeCount, status) = refined.counted)
    if refined !== nothing && !brokenDown
        residuals = _residuals(_trueErrors(q, X, Wmatrix, projector,
                                           workspace), X, normA, rhsNorms)
        steps += refined.rounds
        products += refined.products + size(X, 2)
    end
    any(!isfinite, residuals) && (status = :singular)
    inexact && status !== :singular &&
        (status = _inexactStatus(_largest(residuals), method))
    details = refined === nothing ? (;) : refined.details
    status === :converged && _leftUnsettled(details) && (status = :unsettled)
    return SolveResult(Xout, status, Float64(_largest(residuals)), steps,
                       products, nothing, negativeCount,
                       _setupFactorizationError(setup), _setupCoreRank(setup),
                       _equalityError(X, projector, offsets),
                       _setupReformations(setup), details)
end

# What _directSolve! reads of a setup: ‖A‖, the largest backward error of the
# pointwise factorizations, the rank of the compressed core, whether a rule
# block is solved inexactly (by MINRES), the element type of a solve with
# the right-hand side E, and the solve (A − 0)X = rhs itself (with the
# offsets β for solve(q); `again`, without them, a second time with the
# columns' forces taken off rhs, `_borderedSolve!`). A block plan's chunked
# setup has its own (src/solve/chunked.jl).
_setupNormA(setup::_DirectSetup)::Real = setup.compressed.normA
_setupFactorizationError(setup::_DirectSetup)::Float64 =
    setup.systems.factorizationError[]
_setupCoreRank(setup::_DirectSetup)::Int = length(setup.compressed.Λhost)
_setupReformations(setup::_DirectSetup)::Int = setup.systems.reformations[]
_isResolved(setup::_DirectSetup)::Bool = _isResolved(setup.system)
_setupInexact(setup::_DirectSetup)::Bool =
    setup.system isa _CoupledSystem && !setup.system.counted
# The status of a solve whose rule block is solved by iterations, from its
# largest residual: there is no count to give one.
_inexactStatus(residual::Real, method::DirectSolve)::Symbol =
    residual <= method.ruleTolerance ? :converged : :maxIterations
_setupEltype(setup::_DirectSetup, E::AbstractArray)::Type =
    _shiftedEltype(setup.factor, setup.compressed, E)
_setupSolve!(X::AbstractMatrix, setup::_DirectSetup, q::Quadratic,
             rhs::AbstractMatrix, offsets::Bool,
             workspace::Workspace; again::Bool = false)::AbstractMatrix =
    _shiftedSolve!(X, setup.factor, setup.compressed, setup.system, q, rhs,
                   offsets, workspace; again)
# A setup without a system (with rule parts, a rule block singular at 0:
# `_ruleDirectSetup`) solves nothing: the breakdown that a solve reports as
# `:singular`.
_setupSolve!(::AbstractMatrix,
             ::_DirectSetup{<:_ShiftedSystems, <:Any, <:_Compressed,
                            <:_Partition, Nothing},
             ::Quadratic, ::AbstractMatrix, ::Bool,
             ::Workspace; again::Bool = false)::AbstractMatrix =
    throw(SingularException(0))
# A refinement's correction, the solve AΔ = E for the errors E of the
# solutions: the setup's solve of E; a setup with the wall's span has its
# own (src/solve/wall.jl).
_setupCorrection!(Δ::AbstractMatrix, setup::Union{_DirectSetup, _ChunkedSetup},
                  q::Quadratic, E::AbstractMatrix,
                  workspace::Workspace)::AbstractMatrix =
    _setupSolve!(Δ, setup, q, E, false, workspace)

# What a Lagrangian's evaluation slot reads of the setup its solve kept
# (src/qcqp/slots.jl): the method it was made with; the backward error
# of its factorization of the pointwise part at σ = 0, which its solves use
# (zero without couplings); and what a direct definite check of the same
# quadratic with `method` starts from, the systems of a later call
# (`_ShiftedSystems(systems, method, workspace)`) where the compression is
# shared, else nothing. Its solve of a caller's columns goes through
# `_splitSolve!` (src/solve/splitSolve.jl). A block plan's chunked setup has
# its own (src/solve/chunked.jl).
_setupMethod(setup::_DirectSetup)::DirectSolve = setup.systems.method
_setupZeroShiftError(setup::_DirectSetup)::Float64 =
    setup.factor === nothing ? 0.0 : setup.factor.backwardError
_setupCheckStart(setup::_DirectSetup, method,
                 workspace::Workspace)::Union{Nothing, _ShiftedSystems} =
    _sharesCompression(setup.systems, method) ?
    _ShiftedSystems(setup.systems, method, workspace) : nothing
