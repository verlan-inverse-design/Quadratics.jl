# The direct methods (developer notes §6): the solve, the minimum
# eigenvalue by bisection on exact counts and inverse iteration, the
# definite check by counts alone, and the shifted systems they share.
# The compression and the bordered systems are in compression.jl and
# bordered.jl.

# =============================================================================
# The direct solve
# =============================================================================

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
        (status = _largest(residuals) <= method.ruleTolerance ? :converged :
                                                                :maxIterations)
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
# setup has its own (src/blockPlan.jl).
_setupNormA(setup::_DirectSetup)::Real = setup.compressed.normA
_setupFactorizationError(setup::_DirectSetup)::Float64 =
    setup.systems.factorizationError[]
_setupCoreRank(setup::_DirectSetup)::Int = length(setup.compressed.Λhost)
_setupReformations(setup::_DirectSetup)::Int = setup.systems.reformations[]
_isResolved(setup::_DirectSetup)::Bool = _isResolved(setup.system)
_setupInexact(setup::_DirectSetup)::Bool =
    setup.system isa _CoupledSystem && !setup.system.counted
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
# (src/qcqp/evalSlots.jl): the method it was made with; the backward error
# of its factorization of the pointwise part at σ = 0, which its solves use
# (zero without couplings); and what a direct definite check of the same
# quadratic with `method` starts from, the systems of a later call
# (`_ShiftedSystems(systems, method, workspace)`) where the compression is
# shared, else nothing. Its solve of a caller's columns goes through
# `_splitSolve!` (src/solve/hessian.jl). A block plan's chunked setup has
# its own (src/blockPlan.jl).
_setupMethod(setup::_DirectSetup)::DirectSolve = setup.systems.method
_setupZeroShiftError(setup::_DirectSetup)::Float64 =
    setup.factor === nothing ? 0.0 : setup.factor.backwardError
_setupCheckStart(setup::_DirectSetup, method,
                 workspace::Workspace)::Union{Nothing, _ShiftedSystems} =
    _sharesCompression(setup.systems, method) ?
    _ShiftedSystems(setup.systems, method, workspace) : nothing

# =============================================================================
# The direct eigenvalue method
# =============================================================================

# Bisection on the counts for λ_min, then inverse iteration for its
# eigenvector. With couplings every count runs in the factor basis of
# P − σ = T D_T Tᴴ at its shift (and factors P − σ anew unless the components
# are all pairs), and the largest backward error of the factorizations is
# reported. `systems` may come from an earlier call at the same quadratic
# (`_ShiftedSystems(systems, method, workspace)`).
function _definiteCheck(method::DirectEigen, q::Quadratic{T}, warmStart, rng,
                        workspace::Workspace,
                        systems::_ShiftedSystems =
                            _ShiftedSystems(q, method, workspace)
                        )::EigenResult where {T}
    RealT = real(T)
    if systems.fixed !== nothing                 # the trivial structures
        factor, compressed = systems.fixed
        isempty(compressed.Λhost) &&
            return _diagonalEigen(q, compressed, factor,
                                  systems.factorizationError[])
        # A diagonal that is identically zero is no diagonal: on the general
        # path it would leave the bisection no scale but normBound(q), which
        # can exceed ‖A‖ by orders (a large core value on a short column).
        # (With equalities the general path: the factored form's
        # eigenvalues are A's, not those of A on S.)
        (q.couplings === nothing && !_hasHardColumns(compressed) &&
         (q.D === nothing || !any(!iszero, q.D.diag))) &&
            return _factoredEigen(q, compressed, method, rng)
    end
    _directionCount(q) > 0 || throw(ArgumentError(
        "the quadratic's $(_equalitiesName(q)) leave no direction among " *
        "its n = $(q.n): A on S has no eigenvalue"))
    # A = 0 (held to equalities, or parts that are all zero): no shift has
    # a scale to stand on, and a count at a subnormal one would form its
    # reciprocal.
    iszero(systems.normA) && return _zeroEigen(systems, rng)
    tolerance = RealT(method.tolerance)
    # The count at 0, which bisection takes first when the bracket holds 0
    # and negativeCount reads at the end, is taken once.
    countAtZero = Ref{Union{Nothing, _Count}}(nothing)
    below(σ)::_Count = !iszero(σ) ? _countBelow(systems, σ) :
                       countAtZero[] !== nothing ? countAtZero[] :
                       (countAtZero[] = _countBelow(systems, σ))
    # The bracket is resolved when it is below tolerance·max(|λ|, d_max):
    # relative accuracy for λ, with the diagonal scale as the floor near zero.
    resolved(lo, hi)::Bool =
        hi - lo <= tolerance * max(abs(lo), abs(hi), systems.dMax)

    # The bracket, widened where rounding in the counts disagrees (lo must
    # certainly have no eigenvalue below it and hi at least one).
    lo, hi = _bracket(systems)
    step = max(tolerance * systems.dMax, floatmin(RealT))
    lo = _widen(lo, -step, σ -> !_noneBelow(below(σ)))
    hi = _widen(hi, step, σ -> !_someBelow(below(σ)))

    if systems.fixed === nothing         # every count factors P − σ: accelerate
        lo, hi, bisections, start, settled =
            _acceleratedBisection(systems, lo, hi, rng)
    else
        # Bisection on the certified counts, closing on the shifts whose
        # counts are not certified where there are such (`_nextShift`).
        bracket = _CountBracket{RealT}(lo, hi, RealT[])
        bisections, start = 0, nothing
        while bisections < method.maxBisections
            σ = _nextShift(bracket, resolved)
            σ === nothing && break
            _record!(bracket, σ, below(σ))
            bisections += 1
        end
        lo, hi = bracket.lo, bracket.hi
        settled = _nextShift(bracket, resolved) === nothing
    end
    status = settled ? :converged : :maxIterations
    λ = (lo + hi) / 2
    # With count 0 at lo ≥ 0 no eigenvalue is negative (and P − σ need not be
    # factored at 0); where the count at 0 is not certified, the bracket
    # says so where it can.
    negativeCount = (systems.fixed === nothing && lo >= 0) ? 0 :
                    _negativeCount(below(zero(RealT)), lo)

    projector = _equalityProjector(q)
    w, residual, products = _inverseIteration(systems, λ, lo, hi, rng; start,
                                              projector)
    projector === nothing ||
        return EigenResult(λ, w, residual, status, bisections, products,
                           negativeCount, systems.factorizationError[],
                           systems.coreRank[], (lo, hi),
                           (; equalityError = _equalityError(
                                  reshape(w, :, 1), projector, false)),
                           systems.reformations[])
    return EigenResult(λ, w, residual, status, bisections, products,
                       negativeCount, systems.factorizationError[],
                       systems.coreRank[], (lo, hi), (;),
                       systems.reformations[])
end

# =============================================================================
# The definite check by inertia counts
# =============================================================================

# One count below the upper shift, and a second below the lower one when the
# first finds eigenvalues (`_countShifts`). `systems` as for DirectEigen.
function _definiteCheck(method::InertiaCount, q::Quadratic{T}, warmStart, rng,
                        workspace::Workspace,
                        systems::_ShiftedSystems =
                            _ShiftedSystems(q, method, workspace)
                        )::EigenResult where {T}
    RealT = real(T)
    if iszero(systems.dMax)              # A = 0: every eigenvalue is zero
        return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                           systems.factorizationError[],
                           max(systems.coreRank[], 0),
                           (zero(RealT), zero(RealT)))
    end
    counts, status, bracket, negativeCount =
        _inertiaVerdict(σ -> _countBelow(systems, σ),
                        _countShifts(method, systems.dMax))
    return EigenResult(nothing, nothing, NaN, status, counts, 0,
                       negativeCount, systems.factorizationError[],
                       systems.coreRank[], bracket, (;),
                       systems.reformations[])
end

# The shifts below which InertiaCount counts, for the scale d_max: the upper
# one +window, window = singularTolerance·d_max, or `above` where that is
# more, and the lower one −window.
function _countShifts(method::InertiaCount,
                      dMax::RealT)::NTuple{2, RealT} where {RealT<:Real}
    window = RealT(method.singularTolerance) * dMax
    return max(window, _upperBound(RealT, method.above)), -window
end

# InertiaCount's verdict from `countAt(σ)`, the count of eigenvalues below a
# shift: one count below the upper shift, which certifies that λ_min reaches
# it, and so A ≻ 0, where it finds none (:definite), and a second below the
# lower one where it does not (`_windowVerdict`). Returns the number of
# counts taken, the status, the bracket and the count of negative
# eigenvalues (nothing where not certified).
function _inertiaVerdict(countAt, (upper, lower)::NTuple{2, RealT}
                         )::Tuple where {RealT<:Real}
    above = countAt(upper)
    _noneBelow(above) && return 1, :definite, (upper, RealT(Inf)), 0
    return (2, _windowVerdict(above, countAt(lower), (upper, lower))...)
end

# InertiaCount's verdict where its count below the upper shift, `above`, does
# not certify A ≻ 0, from that count and the count below the lower one,
# `below`: :notConcave where some eigenvalue certainly lies below the lower
# shift; otherwise :singular, with the ends its counts certify (the lower
# shift where none lies below it, the upper one where some lie below that,
# ±Inf where a count is not certified: developer notes §6, "Certified
# counts"). Returns the status, the bracket and the count below the lower
# shift where it is certified (nothing where not).
function _windowVerdict(above::_Count, below::_Count,
                        (upper, lower)::NTuple{2, RealT}
                        )::Tuple where {RealT<:Real}
    _someBelow(below) &&
        return :notConcave, (RealT(-Inf), lower), _certainValue(below)
    return :singular, (_noneBelow(below) ? lower : RealT(-Inf),
                       _someBelow(above) ? upper : RealT(Inf)),
           _certainValue(below)
end

# A direct solve's count of negative eigenvalues and its status, from its
# count at 0 and, by `countAt(σ)`, one count more, since counts grow with
# the shift: with a negative eigenvalue the count below −window says whether
# one lies below the window (:notConcave) or all lie in it (:singular);
# without, the count below +window whether one lies in it (:singular) or
# none does (:converged). Where the count at 0 is not certified (developer
# notes §6, "Certified counts"), the two counts decide what they certify,
# :notConcave below −window or :converged with none below +window, and
# otherwise the status is :singular; the count of negative eigenvalues is
# then nothing, unless none lies below +window. (One call of countAt for
# each shift: where the compiler does not cache a caller's frames, it infers
# countAt again at each call.)
function _solveStatus(atZero::_Count, countAt, window::Real)::Tuple
    if !_noneBelow(atZero)              # a negative eigenvalue, or uncertain
        _someBelow(countAt(-window)) &&
            return _certainValue(atZero), :notConcave
        _someBelow(atZero) && return _certainValue(atZero), :singular
    end
    _noneBelow(countAt(window)) && return 0, :converged
    return _noneBelow(atZero) ? 0 : nothing, :singular
end

# =============================================================================
# The shifted systems of the direct methods
# =============================================================================

# The shifted systems A − σ of one call of a direct method, from which its
# counts, brackets and solves come. What does not depend on the shift is
# computed once: the compression, the scales, and with couplings what the
# factorizations share (`_pairEigen`, a `_PointwiseOnce`: the pairs'
# eigendecompositions and the sparse part's inputs on the host) and the
# groups' rows rotated on the pairs. Three cases, by the pointwise part
# P = D + Ξ:
#
# - no couplings: q's compression holds at every shift, the bordered systems
#   take the shift σ, and T is the identity (no factorization);
# - pairs only: the factorization at 0 gives P − σ = T(D_T − σ)Tᴴ at every
#   shift, so q is compressed once, in its factor basis, and the bordered
#   systems take σ;
# - larger components: P − σ is factored at each shift and q compressed in
#   that factor basis, where the bordered systems take 0 (D_T is already
#   shifted).
#
# In the first two cases `fixed` holds the factorization (nothing without
# couplings) and the compression. `method` is a DirectSolve, DirectEigen or
# InertiaCount, for smallDiagonal, coreTolerance and pointwise; `workspace`
# holds the storage of the bordered systems and solves. `norms`, with rule
# parts, are their norms that no parameter changes from a caller that holds
# them (a Lagrangian's, `_keptNorms`), which spare their estimates; and
# `keptGram`, without couplings, the factor groups' stacked Gram matrix over
# `plan.pairs` and its factored term from a caller that keeps them (a
# `SolveSetup` of a Lagrangian's evaluation slot, `_keptGram!`), which spare
# forming them.
function _ShiftedSystems(q::Quadratic{T}, method, workspace::Workspace,
                         plan::BlockPlan = blockPlan(q; path = :whole);
                         scales::Union{Nothing, NamedTuple} = nothing,
                         norms = nothing, keptGram = nothing
                         )::_ShiftedSystems where {T}
    RealT = real(T)
    # With rule parts: the coupled systems (src/rules/coupled.jl).
    q.rules === nothing ||
        return _checkFinite(_ruleShiftedSystems(q, method, workspace, plan;
                                                norms))
    if q.pointwise === nothing
        compressed = scales === nothing ?
                     _compress(q, method.coreTolerance; pairs = plan.pairs,
                               keptGram) :
                     _compress(q, method.coreTolerance; pairs = plan.pairs,
                               scales.normA, scales.dMax)
        _checkFinite(compressed.normA)
        return _ShiftedSystems(q, method, workspace, nothing, nothing,
                               (nothing, compressed), compressed.normA,
                               zero(RealT), compressed.dMax, Ref(0.0),
                               Ref(length(compressed.Λhost)), nothing, plan)
    end
    pairs = _pairEigen(q, workspace)
    onPairs = _groupsOnPairs(q, pairs, workspace)
    scale = scales === nothing ? _pointwiseNorm(q) : scales.scale
    normA = scales === nothing ? _normBound(q, scale; plan) : scales.normA
    _checkFinite(normA)
    factorizationError = Ref(0.0)
    fixed = nothing
    coreRank = Ref(-1)                     # known at the first compression
    if _shiftInvariant(q)
        factor = _factorPointwise(q, zero(RealT), method.pointwise; pairs,
                                  workspace)
        factorizationError[] = factor.backwardError
        fixed = (factor, _compress(q, method.coreTolerance, factor, normA,
                                   scale, onPairs, workspace;
                                   pairs = plan.pairs))
        coreRank[] = length(last(fixed).Λhost)
    end
    dMax = scales === nothing ? (scale > 0 ? scale : normA) : scales.dMax
    return _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA,
                           scale, dMax, factorizationError, coreRank, nothing,
                           plan)
end

# Shifted systems that have formed no bordered system again yet
# (`reformations`, which `_countBelow` adds to).
_ShiftedSystems(q, method, workspace::Workspace, pairs, onPairs, fixed, normA,
                scale, dMax, factorizationError, coreRank, rules,
                plan::BlockPlan)::_ShiftedSystems =
    _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA, scale,
                    dMax, factorizationError, coreRank, rules, plan, Ref(0))

# The shifted systems of a later direct call at the same quadratic, from those
# of an earlier one (a solve's, kept by a Lagrangian's evaluation slot): what
# depends on neither the shift nor the method's options is shared, read only
# (what the factorizations share, the groups' rows rotated on the pairs and
# the scales), and so is what `fixed` holds at every shift (the factorization
# at 0 and the compression) when the two methods compress with the same
# coreTolerance (`_sharesCompression`); the method, the workspace and the
# certificates are the later call's, the certificates starting as
# _ShiftedSystems(q, method, workspace) would start them. Its results are that
# call's, bit for bit.
function _ShiftedSystems(systems::_ShiftedSystems, method,
                         workspace::Workspace)::_ShiftedSystems
    _sharesCompression(systems, method) || throw(ArgumentError(
        "the shifted systems were compressed with another coreTolerance"))
    (; q, pairs, onPairs, fixed, normA, scale, dMax, rules, plan) = systems
    # A solve's systems hold a rule without a factorization by MINRES,
    # which counts nothing: refused as from the quadratic.
    rules === nothing || _checkCountable(q, method, rules)
    held = fixed !== nothing ? fixed :
           rules !== nothing ? rules.fixedPackage : nothing
    factorizationError, coreRank =
        held === nothing ? (0.0, -1) :
        (first(held) === nothing ? 0.0 : first(held).backwardError,
         length(last(held).Λhost))
    return _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA,
                           scale, dMax, Ref(factorizationError),
                           Ref(coreRank), rules, plan)
end

# Whether `method` compresses as `systems` did where the compression is shared
# (with a fixed one, at every shift; with rules, the package's).
_sharesCompression(systems::_ShiftedSystems, method)::Bool =
    (systems.fixed === nothing &&
     (systems.rules === nothing || systems.rules.fixedPackage === nothing)) ||
    systems.method.coreTolerance == method.coreTolerance

# Coordinates with |dᵢ − σ| below this stay in the bordered systems (S).
_threshold(systems::_ShiftedSystems)::Real =
    systems.method.smallDiagonal * systems.dMax

# And those that fail the pivot test at this ratio (`_smallPivots`).
_pivot(systems::_ShiftedSystems)::Float64 = systems.method.smallPivot

# The structure at the shift σ: the factorization (nothing without
# couplings), the compression in its factor basis, and the shift its bordered
# systems take. Where P − σ is factored at every shift, both live in
# `workspace` until the next shift that uses it: the systems' own for the
# shifts that are solved with, a workspace of its own for the counts
# (`_countBelow`), which happen while such a shift is still in use.
function _shifted(systems::_ShiftedSystems, σ,
                  workspace::Workspace = systems.workspace
                  )::Tuple{Union{Nothing, _PointwiseFactor}, _Compressed, Real}
    systems.rules === nothing || return _shiftedRules(systems, σ, workspace)
    systems.fixed === nothing || return (systems.fixed..., σ)
    (; q, method) = systems
    factor = _factorPointwise(q, σ, method.pointwise; pairs = systems.pairs,
                              workspace)
    systems.factorizationError[] = max(systems.factorizationError[],
                                       factor.backwardError)
    compressed = _compress(q, method.coreTolerance, factor, systems.normA,
                           systems.scale, systems.onPairs, workspace;
                           bracket = false, pairs = systems.plan.pairs)
    systems.coreRank[] = length(compressed.Λhost)
    return factor, compressed, zero(σ)
end

# The number of eigenvalues of A below σ, certified where it can be
# (`_inertiaCount`). Compiled for the systems that arrive and never
# inferred for a caller's (as `Quadratic{T}`'s constructor, developer notes
# §9, "Compile time"): its factorizations and compressions, inferred again
# at every call site of a caller whose frames the compiler does not cache,
# took a direct solve's setup from 19 to 100 s to infer for a quadratic of
# a type not known (§6, "Certified counts").
function _countBelow(systems::_ShiftedSystems, σ)::_Count
    count = Base.inferencebarrier(_countBelowAt)
    return _tallied(systems, count(systems, σ)::_Count)
end

# A count of `systems`, its bordered matrices formed again added to theirs.
function _tallied(systems::_ShiftedSystems, c::_Count)::_Count
    systems.reformations[] += c.reformed
    return c
end

function _countBelowAt(systems::_ShiftedSystems, σ)::_Count
    systems.rules === nothing || return _ruleCountBelow(systems, σ)
    _, compressed, σᵦ = _shifted(systems, σ,
                                 _subWorkspace(systems.workspace, :count))
    return _inertiaCount(compressed, σᵦ, _threshold(systems),
                         systems.workspace; pivot = _pivot(systems))
end

# The bordered system of `compressed` (from the factorization `factor`) at
# the shift σᵦ, for solving at the shift σ; with rule parts, the coupled
# system (src/rules/coupled.jl).
function _solvingSystem(systems::_ShiftedSystems, factor, compressed, σᵦ,
                        σ)::Union{_BorderedSystem, _CoupledSystem}
    systems.rules === nothing ||
        return _coupledSystem(systems, factor, compressed, σᵦ, σ,
                              systems.workspace)
    return _borderedSystem(compressed, σᵦ, _threshold(systems),
                           systems.workspace; pivot = _pivot(systems))
end

# (A − σ)X = rhs into X (which must not alias rhs) through the bordered
# system of `compressed` at the shift, with the groups' offsets β when
# `offsets` (solve(q)): right-hand sides go into the factor basis by T⁻¹ and
# solutions come back by T⁻ᴴ, both in workspace storage. (`again`: see
# `_borderedSolve!`.)
function _shiftedSolve!(X, factor, compressed, system, q, rhs, offsets::Bool,
                        workspace::Workspace; again...)::AbstractMatrix
    factor === nothing &&
        return _borderedSolve!(X, compressed, system, rhs, offsets, workspace;
                               again...)
    Z = _transform!(_scratch(workspace, :factorBasisRhs, rhs,
                             _transformEltype(factor, rhs), size(rhs)...),
                    factor, q.pointwise, rhs, :inverse, workspace)
    Zsolution = _scratch(workspace, :factorBasisSolution, Z,
                         _solveEltype(compressed, Z), size(Z)...)
    return _transform!(X, factor, q.pointwise,
                       _borderedSolve!(Zsolution, compressed, system, Z,
                                       offsets, workspace; again...),
                       :inverseAdjoint, workspace)
end

# The element types of a bordered solve and of a shifted solve with the
# right-hand side `rhs`.
_solveEltype(compressed::_Compressed, T::Type)::Type =
    promote_type(T, eltype(compressed.prototype))
_solveEltype(compressed::_Compressed, rhs::AbstractArray)::Type =
    _solveEltype(compressed, eltype(rhs))
_shiftedEltype(factor, compressed, rhs)::Type =
    factor === nothing ? _solveEltype(compressed, rhs) :
    _transformEltype(factor,
                     _solveEltype(compressed, _transformEltype(factor, rhs)))

# The initial bracket of λ_min. Below: Weyl, min dᵢ − max(0, −min Λ)·‖U‖²
# (`_reachBelow`), with Gershgorin for D + Ξ in place of min dᵢ where P is
# factored at each shift. Above: the smallest Rayleigh quotient of a
# coordinate vector, dᵢ + (UΛUᴴ)ᵢᵢ (Ξ has no diagonal), and, where the
# compression holds at every shift, by interlacing the (1 + p₊)-th smallest
# dᵢ, p₊ the number of positive Λᵢ. With equalities the bracket is that of A
# on S's directions: the lower end stands (a restriction's least eigenvalue
# is no smaller), a coordinate vector is no direction of S, and the
# interlacing bound holds with the equalities' columns among the positive
# ones, as they are (Λ = ∞); where the compression does not hold at every
# shift, ‖A‖'s bound is the upper end.
function _bracket(systems::_ShiftedSystems)::Tuple{Real, Real}
    q = systems.q
    RealT = real(eltype(q))
    systems.rules === nothing || return _ruleBracket(systems)
    if systems.fixed !== nothing
        compressed = last(systems.fixed)
        (; d, Λhost) = compressed
        lo = minimum(d) - _reachBelow(compressed)
        hi = _hasHardColumns(compressed) ? systems.normA :
             minimum(d .+ _factorDiagonal(compressed))
        positiveCore = count(>(0), Λhost)
        positiveCore < q.n && (hi = min(hi, _kthSmallest(d, positiveCore + 1)))
        return lo, hi
    end
    raw = _compress(q, systems.method.coreTolerance)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) : q.D.diag
    lo = minimum(d .- _couplingRadii(q)) - _reachBelow(raw)
    hi = _hasHardColumns(raw) ? systems.normA :
         minimum(d .+ _factorDiagonal(raw))
    return lo, hi
end

# How far a compression's factored part may reach below zero:
# max(0, −min Λ)·‖U‖² (zero, whatever ‖U‖, for a part that is not negative).
function _reachBelow(compressed::_Compressed{RealT})::RealT where {RealT}
    least = minimum(compressed.Λhost; init = zero(RealT))
    return iszero(least) ? least : -least * _normU²(compressed)
end

# =============================================================================
# Helpers of the direct eigenvalue method: bisection, inverse iteration
# =============================================================================

# How many more counts at Rayleigh quotients and beside them than at
# bisection points `_acceleratedSearch` takes before it takes no more.
const _QUOTIENT_LEAD = 8

# Bisection where every count factors P − σ (components larger than pairs),
# accelerated by Rayleigh quotient iteration (developer notes §6). Each
# factorization serves twice: its count moves the bracket [lo, hi] (count 0
# at lo, at least 1 at hi), and a solve with it, y = (A − σ)⁻¹w, gives the
# next vector w ← y/‖y‖ and the next shift, the Rayleigh quotient
# ρ = σ + Re(yᴴw)/‖y‖² of y. That quotient comes from the structured solve,
# since (A − σ)y = w, rather than from a product with A, which rounds at
# ε‖A‖. ρ is the next shift when it lies inside the bracket, and the
# bisection point otherwise. Once ρ settles, two counts at ρ ∓ δ, 2δ within
# the resolution, close the bracket bisection would end with; if either
# disagrees, the search carries on from the bracket they leave. Solves that
# are off can give quotients that creep along the bracket or settle where
# there is no eigenvalue, so once the counts at the quotients and beside
# them are `_QUOTIENT_LEAD` more than those at bisection points, the search
# bisects: it stays within two more than that of twice bisection's counts.
# The certificate is bisection's: count 0 below and at least 1 above,
# within the resolution, each count certified; where a count is not
# (developer notes §6, "Certified counts"), the search bisects the parts of
# the bracket below and above such shifts (`_nextShift`). Returns the
# bracket, the number of counts, the last vector, a start for inverse
# iteration, and whether the search settled (false where it ran out of
# counts).
function _acceleratedBisection(systems::_ShiftedSystems, lo, hi,
                               rng)::Tuple{Real, Real, Int, AbstractMatrix,
                                           Bool}
    (; q, method, workspace) = systems
    T, RealT = eltype(q), real(eltype(q))
    tolerance = RealT(method.tolerance)
    resolution(x...)::Real = tolerance * max(maximum(abs, x), systems.dMax)
    # The structure at σ: its count, and its solve of the current vector
    # into the other of two workspace arrays. Nothing where a rule block is
    # singular at σ, exactly, and this elimination has no system there
    # (developer notes §11, "A rule block singular at the shift": one
    # coupled to nothing, say, whose eigenvalue the Rayleigh quotient
    # reached to the last bit).
    function structureAt(σ)::Union{Nothing, Tuple}
        factor, compressed, σᵦ = _shifted(systems, σ)
        system = _systemOrNothing(systems, factor, compressed, σᵦ, σ)
        system === nothing && return nothing
        solve(w)::AbstractMatrix = _shiftedSolve!(
            _otherIterate(workspace, :rayleighIterate, w,
                          _shiftedEltype(factor, compressed, w)),
            factor, compressed, system, q, w, false, workspace)
        return _tallied(systems, _inertiaCount(compressed, system)), solve
    end
    w = _randomBlock(rng, _prototype(q), T, q.n, 1)
    w ./= norm(w)
    return _acceleratedSearch(RealT, structureAt,
                              σ -> _countBelow(systems, σ), resolution, lo,
                              hi, w, method.maxBisections)
end

# The search of `_acceleratedBisection`, on the bracket [lo, hi] from the
# unit column w, for whoever builds A's structure at a shift (the whole
# quadratic's shifted systems; a block plan's composition,
# `_borderedCheck` of src/blockPlan.jl). `structureAt(σ)` gives the count at
# σ and the solve of that structure, w ↦ (A − σ)⁻¹w (a SingularException
# from it is σ an eigenvalue to rounding), or nothing in the solve's place
# for a count that comes without one, after which the search bisects; or
# nothing at all where there is no structure at σ: the counts on either
# side of σ then move the bracket, as when the quotient settles, and with
# neither inside it the bracket is as narrow as the counts resolve.
# `countAt(σ)` is the count alone, for those and for the counts that close
# on a settled quotient; `resolution(x…)` the resolution at x; at most
# `maxCounts` counts. Returns what `_acceleratedBisection` returns.
function _acceleratedSearch(::Type{RealT}, structureAt, countAt, resolution,
                            lo, hi, w::AbstractMatrix, maxCounts::Integer
                            )::Tuple{Real, Real, Int, AbstractMatrix,
                                     Bool} where {RealT<:Real}
    resolved(a, b)::Bool = b - a <= resolution(a, b)
    ρ = nothing
    counts = 0
    lead = 0         # of the counts elsewhere over those at bisection points
    bracket = _CountBracket{RealT}(lo, hi, RealT[])
    while counts < maxCounts
        point = _nextShift(bracket, resolved)
        point === nothing && break
        quotient = ρ !== nothing && lead < _QUOTIENT_LEAD &&
                   isempty(bracket.uncertain) &&
                   bracket.lo < ρ < bracket.hi
        σ = quotient ? ρ : point
        lead += quotient ? 1 : -1
        ρ = nothing
        structure = structureAt(σ)
        if structure === nothing
            tried = _countsAround!(bracket, countAt, σ,
                                   RealT(0.45) * resolution(σ))
            tried == 0 && break
            counts += tried
            lead += tried - 1                    # (in place of σ's own)
            continue
        end
        count, solve = structure
        _record!(bracket, σ, count)
        counts += 1
        solve === nothing && continue
        y = try
            solve(w)
        catch err
            err isa SingularException || rethrow()
            nothing                          # σ is an eigenvalue to rounding
        end
        ρ = _unitStep!(y, w, σ)
        ρ === nothing && continue
        w = y
        δ = RealT(0.45) * resolution(ρ)
        (abs(ρ - σ) <= δ && lead <= _QUOTIENT_LEAD) || continue
        tried = _countsAround!(bracket, countAt, ρ, δ)      # settled
        counts += tried
        lead += tried
    end
    return bracket.lo, bracket.hi, counts, w,
           _nextShift(bracket, resolved) === nothing
end

# The counts at σ − δ and σ + δ (`countAt`), each where it lies inside the
# bracket, recorded in it (`_record!`). Returns the number of counts taken.
function _countsAround!(bracket::_CountBracket, countAt, σ, δ)::Int
    taken = 0
    for σc in (σ - δ, σ + δ)
        bracket.lo < σc < bracket.hi || continue
        _record!(bracket, σc, countAt(σc))
        taken += 1
    end
    return taken
end

# A count at the shift σ, inside the bracket, recorded in it: a count that
# certainly finds no eigenvalue below σ raises lo to σ, one that certainly
# finds some lowers hi to σ, and one that is not certified (developer notes
# §6, "Certified counts") moves neither, σ joining the shifts whose counts
# were not; those that a new end leaves outside the bracket are dropped.
function _record!(bracket::_CountBracket, σ, c::_Count)::Nothing
    if _noneBelow(c)
        bracket.lo = σ
    elseif _someBelow(c)
        bracket.hi = σ
    else
        push!(bracket.uncertain, σ)
    end
    filter!(u -> bracket.lo < u < bracket.hi, bracket.uncertain)
    return nothing
end

# The next shift of a bisection on counts, nothing once it is done: while
# no count in the bracket was uncertain, its bisection point
# (`_bisectionPoint`) until the bracket is resolved; otherwise the
# bisection point of the part below the shifts whose counts were not
# certified, and then of the part above them, until each is resolved, so
# that the bracket closes on the shifts that the counts cannot decide.
# Nothing as well where no representable point lies inside the part to
# bisect.
function _nextShift(bracket::_CountBracket{RealT},
                    resolved)::Union{Nothing, RealT} where {RealT}
    (; lo, hi, uncertain) = bracket
    isempty(uncertain) && return _pointInside(lo, hi, resolved)
    σ = _pointInside(lo, minimum(uncertain), resolved)
    return σ === nothing ? _pointInside(maximum(uncertain), hi, resolved) : σ
end

# The bisection point of (a, b), nothing where the part is resolved or no
# representable point lies inside it.
function _pointInside(a::RealT, b::RealT,
                      resolved)::Union{Nothing, RealT} where {RealT}
    resolved(a, b) && return nothing
    σ = _bisectionPoint(a, b)
    return a < σ < b ? σ : nothing
end

# The count of negative eigenvalues of a bisection on counts: the count at
# 0 where it is certified, 0 where the bracket's lower end lies at or above
# 0 (a certified count of none there), and nothing otherwise.
_negativeCount(atZero::_Count, lo::Real)::Union{Int, Nothing} =
    _isCertain(atZero) ? atZero.value : lo >= 0 ? 0 : nothing

# The system for solving at the shift σ (`_solvingSystem`), or nothing where
# it has none: with rule parts, where a rule block is singular at σ and its
# factorization's solve throws a SingularException.
function _systemOrNothing(systems::_ShiftedSystems, factor, compressed, σᵦ,
                          σ)::Union{Nothing, _BorderedSystem, _CoupledSystem}
    try
        return _solvingSystem(systems, factor, compressed, σᵦ, σ)
    catch err
        err isa SingularException || rethrow()
        return nothing
    end
end

# A step of inverse iteration read from its solve y = (A − σ)⁻¹w of a unit
# column w: y is scaled to a unit column, in place, and its Rayleigh
# quotient σ + Re(yᴴw)/‖y‖² returned, from the solve rather than a product
# with A (‖y‖ first: ‖y‖² can underflow or overflow). Nothing, y left as it
# is, where y is nothing (σ an eigenvalue to rounding: a solve that failed)
# or its norm is zero or not finite.
function _unitStep!(y, w::AbstractMatrix,
                    σ::RealT)::Union{Nothing, RealT} where {RealT<:Real}
    y === nothing && return nothing
    yNorm = RealT(norm(y))
    (isfinite(yNorm) && yNorm > 0) || return nothing
    y ./= yNorm
    return σ + real(only(_columnDots(y, w))) / yNorm
end

# Of the two workspace arrays that `role` alternates between for the
# iterates of a method, the one that is not `current`: the next iterate is
# solved from the current one into it.
function _otherIterate(workspace::Workspace, role, current,
                       ::Type{T})::AbstractArray{T} where {T}
    first = _scratch(workspace, (role, 1), current, T, size(current)...)
    return first === current ?
           _scratch(workspace, (role, 2), current, T, size(current)...) : first
end

# Move x by step, doubling the step, while `wrong(x)` holds. For a finite A
# the counts change before x overflows, so a non-finite x means non-finite
# data (which `_ShiftedSystems` refuses) or counts that cannot be trusted.
function _widen(x, step, wrong)::Real
    while wrong(x)
        isfinite(x) || throw(ArgumentError(
            "the eigenvalue bracket could not be widened (the shift reached " *
            "$x): are the quadratic's parts finite?"))
        x += step
        step *= 2
    end
    return x
end

# The direct methods' scale ‖A‖ (or the systems holding it), checked: a
# non-finite part of A would make the counts meaningless and the bisection
# endless.
function _checkFinite(normA::Real)::Real
    isfinite(normA) || throw(ArgumentError(
        "A has a non-finite part (normBound(q) = $normA): the direct " *
        "methods need finite D, couplings, cores and directions"))
    return normA
end
_checkFinite(systems::_ShiftedSystems)::_ShiftedSystems =
    (_checkFinite(systems.normA); systems)

# The next point to test in the bracket [lo, hi]: zero first when the bracket
# contains it (the sign of λ_min is what matters most), geometric midpoints
# while the bracket spans more than a factor of two (so eigenvalues of any
# magnitude take a similar number of steps), and arithmetic midpoints after.
function _bisectionPoint(lo, hi)::Real
    lo < 0 < hi && return zero(lo)
    0 < lo && 2lo < hi && return sqrt(lo) * sqrt(hi)
    hi < 0 && 2hi > lo && return -(sqrt(-lo) * sqrt(-hi))
    return (lo + hi) / 2
end

# The k-th smallest entry of a real vector (counting multiplicity), by k
# masked minima: reductions only, so it runs on the device.
function _kthSmallest(d::AbstractVector{RealT}, k::Integer)::RealT where {RealT}
    value = minimum(d)
    while count(<=(value), d) < k
        value = _smallestAbove(d, value)
    end
    return value
end

# The smallest entry of d above `bound` (Inf when there is none), by one
# reduction over the masked entries, which are not formed.
(_smallestAbove(d::AbstractVector{RealT}, bound::RealT)::RealT) where {RealT} =
    minimum(entry -> ifelse(entry > bound, entry, RealT(Inf)), d)

# Inverse iteration with the shift σ just below the bracket, through the
# bordered system of A − σI (so a σ close to some dᵢ is handled like a small
# diagonal entry), from `start` or a random vector. After the first step the
# contamination by other eigenvectors is about (λ − σ)/(λ₂ − σ), which can be
# well above ε for close eigenvalues; each further step multiplies it by the
# same factor. The shift is lowered further if the system is exactly
# singular, from ε‖A‖ once the bracket's own scale is spent. With couplings
# each step solves in the factor basis at the shift,
# w′ = T⁻ᴴ(bordered solve)(T⁻¹w), and the residual is taken on the raw q.
function _inverseIteration(systems::_ShiftedSystems, λ, lo, hi, rng;
                           start = nothing,
                           projector = _equalityProjector(systems.q)
                           )::Tuple{AbstractVector, Float64, Int}
    (; q, method, workspace) = systems
    T = eltype(q)
    if start === nothing                     # a random unit start
        start = _randomBlock(rng, _prototype(q), T, q.n, 1)
        start ./= norm(start)
    end
    # The solve at σ, into the other of two workspace arrays; nothing
    # where a rule block is singular at σ, and the ladder goes on.
    function solverAt(σ)::Union{Nothing, Function}
        factor, compressed, σᵦ = _shifted(systems, σ)
        system = _systemOrNothing(systems, factor, compressed, σᵦ, σ)
        system === nothing && return nothing
        return w -> _shiftedSolve!(
            _otherIterate(workspace, :inverseIterate, w,
                          _shiftedEltype(factor, compressed, w)),
            factor, compressed, system, q, w, false, workspace)
    end
    product(w)::AbstractMatrix =
        applyA!(_scratch(workspace, :product, w, promote_type(T, eltype(w)),
                         size(w)...), q, w)
    return _ladderIteration(q, method, systems.dMax, systems.normA, λ, lo,
                            hi, start, projector; solverAt, product)
end

# The ladder of `_inverseIteration`, from the unit column `start`, for
# whoever solves with A − σ (the whole quadratic's shifted systems; a
# block plan's composition, `_composedInverseIteration` of
# src/blockPlan.jl). `solverAt(σ)` gives the solve w ↦ (A − σ)⁻¹w at σ, or
# nothing where there is none: `otherwise()` then gives nothing, and the
# ladder goes on to the next shift, or the result of another iteration,
# which ends this one, its products added. `product(w)` is A·w; `dMax` and
# `normA` are the scales of the resolution and of the residual. With
# equalities (`projector`, that of q's): the iterate on S's directions,
# where the solves leave it to rounding, and the residual projected onto
# them.
function _ladderIteration(q::Quadratic{T}, method::DirectEigen, dMax::Real,
                          normA::Real, λ, lo, hi, start::AbstractMatrix,
                          projector; solverAt, product,
                          otherwise = () -> nothing
                          )::Tuple{AbstractVector, Float64, Int} where {T}
    RealT = real(T)
    target = RealT(method.tolerance) * max(abs(λ), dMax)
    gap = max(hi - lo, target, floatmin(RealT))
    products = 0
    # Shifts 4ᵏ widths of the bracket below it (k ≤ 20); where d_max, which
    # sets the width, is far below ‖A‖, these can all lie within rounding of
    # a matrix singular to working precision, so the ladder goes on from
    # ε‖A‖, where A − σ is distinguishable from singular (developer notes §6).
    offsets = [gap * RealT(4)^k for k in 0:20]
    append!(offsets, filter(>(last(offsets)),
                            [eps(RealT) * normA * RealT(4)^k for k in 0:10]))
    for offset in offsets
        solve = solverAt(lo - offset)
        if solve === nothing
            other = otherwise()
            other === nothing && continue
            w, residual, more = other
            return w, residual, products + more
        end
        w = start
        residual = RealT(Inf)
        try
            for step in 1:max(method.inverseIterations, 1)
                w = solve(w)
                w ./= norm(w)
                all(isfinite, w) || throw(SingularException(0))
                if projector !== nothing
                    _ontoEqualities!(w, projector, false)
                    w ./= norm(w)
                end
                Aw = product(w)
                Aw .= Aw .- λ .* w
                _ontoEqualities!(Aw, projector, false)
                residual = norm(Aw)                          # ‖Aw − λw‖
                products += 1
                residual <= target && break
            end
        catch err
            err isa SingularException || rethrow()
            continue
        end
        # The last iterate: inverse iteration does not get worse, and on
        # graded problems every residual sits at the ε‖A‖ floor of applyA, so
        # residuals cannot rank the iterates. (Copied out of the workspace.)
        return copy(vec(w)), Float64(residual / normA), products
    end
    error("inverse iteration failed: the shifted systems stayed singular")
end

# No factored part: A = D, so λ = min dᵢ with the coordinate vector δᵢ; or,
# with pairs only, A = P = T D_T Tᴴ with T unitary, so λ = min of D_T with
# T⁻ᴴδᵢ.
function _diagonalEigen(q::Quadratic{T}, compressed::_Compressed{RealT},
                        factor = nothing,
                        factorizationError = 0.0)::EigenResult where {T, RealT}
    (; d, normA) = compressed
    λ, i = findmin(d)
    w = _zerosLike(_prototype(q), T, q.n)
    fill!(view(w, i:i), 1)
    if factor !== nothing            # the eigenvector of the pair: T⁻ᴴδᵢ = Qδᵢ
        w = _applyTInverseAdjoint(factor, q, w)
        w ./= norm(w)
    end
    return EigenResult(λ, w, _eigenResidual(q, w, λ, normA), :converged, 0, 1,
                       count(<(0), d), factorizationError, 0, (λ, λ))
end

# A = 0: every eigenvalue of A is zero, and of A on S with equalities,
# with any unit vector, or any direction of S, for its vector: a random
# one, moved onto the directions.
function _zeroEigen(systems::_ShiftedSystems, rng)::EigenResult
    q = systems.q
    T, RealT = eltype(q), real(eltype(q))
    projector = _equalityProjector(q)
    w = vec(_randomBlock(rng, _prototype(q), T, q.n, 1))
    w ./= norm(w)
    _onDirections(w, projector)
    details = projector === nothing ? (;) :
              (; equalityError = _equalityError(reshape(w, :, 1), projector,
                                                false))
    return EigenResult(zero(RealT), w, 0.0, :converged, 0, 0, 0,
                       systems.factorizationError[],
                       max(systems.coreRank[], 0),
                       (zero(RealT), zero(RealT)), details,
                       systems.reformations[])
end

# No diagonal: A = UΛUᴴ has rank at most p (developer notes §6, "Without a
# diagonal"). With G = U|Λ|^½ and J = sign Λ, A = GJGᴴ; U = QR by classical
# Gram–Schmidt twice (`_columnQR`), each column of R to the rounding of its
# own norm, and A = Q(BJBᴴ)Qᴴ with B = R|Λ|^½, G's own R. A column that
# depends on those before it to the type's resolution gives Q a zero column
# and B a zero row, and A = Q̂M̂Q̂ᴴ on the r columns of Q that remain, M̂ =
# B̂JB̂ᴴ from B's other rows: its eigenvalues are A's nonzero ones, to λ ∓
# 100ε‖B‖₂² (`_dependenceThreshold`; ‖B‖₂² = ‖U|Λ|Uᴴ‖ ≥ ‖A‖, the scale of what
# the cores' signs cancel), or λ ∓ 300ε‖B‖²_F where columns were dropped (200ε
# of it for what the test drops, a residual of up to 100ε of its column).
# Where that does not resolve λ_min relative to itself, as for a small
# eigenvalue beside a large one of the other sign, one-sided hyperbolic Jacobi
# (Veselić; Slapničar; `_hyperbolicJacobi!`) on B with independent columns
# rotates them, keeping BJBᴴ, until they are orthogonal: the eigenvalues are
# J_i‖b_i‖² with eigenvectors Qb_i/‖b_i‖, each to about ε times the condition
# κ_s of B with its columns scaled to one, relative to itself, and the bracket
# is λ ∓ 2κ_s(n + 30p)ε|λ|, taken where it is the narrower. If r < n, zero is
# an eigenvalue too, with eigenvectors orthogonal to the range of U. The count
# of negative eigenvalues is exact for independent columns: by Sylvester's law
# A has the inertia of Λ.
function _factoredEigen(q::Quadratic{T}, compressed::_Compressed{RealT},
                        method::DirectEigen,
                        rng)::EigenResult where {T, RealT}
    (; Λhost, normA) = compressed
    p = length(Λhost)
    TU = eltype(compressed.prototype)
    U = _factorTimes!(similar(compressed.prototype, q.n, p), compressed,
                      Matrix{TU}(I, p, p))
    # U = ÛN with Û's columns at unit size by powers of two and Λ̃ = NΛN,
    # exactly, so that no square overflows or underflows and a short column
    # with a large value counts for what it adds to A.
    N = _powerOfTwo.(RealT.(vec(Array(_columnMaxima(abs, U)))))
    Q, R = _columnQR(U ./ _deviceRow(U, N))
    B = R .* transpose(sqrt.(abs.(N .* Λhost .* N)))
    if all(iszero, B)                      # A = 0, to the type's range
        w = _zerosLike(_prototype(q), T, q.n)
        fill!(view(w, 1:1), 1)
        return EigenResult(zero(RealT), w, _eigenResidual(q, w, 0, normA),
                           :converged, 0, 1, 0, 0.0, p,
                           (zero(RealT), zero(RealT)))
    end
    J = sign.(Λhost)
    rows = findall(!iszero, diag(R))       # Q's nonzero columns
    independent = length(rows) == p
    B̂ = independent ? B : B[rows, :]
    M = multiply(B̂, J .* B̂')
    values, vectors = hermitianEigen((M + M') / 2)
    basis = independent ? Q : Q[:, rows]
    if independent
        G = multiply(B', B)
        normwise = _dependenceThreshold(RealT) *
                   RealT(_gramNorm²((G + G') / 2))
        negativeCount = count(<(0), Λhost)
    else
        normwise = 3 * _dependenceThreshold(RealT) * RealT(sum(abs2, B))
        negativeCount = count(<(-normwise), values)
    end
    rounding = fill(normwise, length(values))
    nullSpace = length(rows) < q.n && negativeCount == 0
    sweeps = 0
    # Relative accuracy where it is the narrower bracket (κ_s ≥ 1).
    scale = 2 * (q.n + 30p) * eps(RealT)
    if independent && !nullSpace && normwise > scale * abs(minimum(values))
        relative = scale * _scaledCondition(B)
        if relative < RealT(1e-2) &&
           relative * abs(minimum(values)) < normwise
            sweeps = _hyperbolicJacobi!(B, J)
            values = J .* vec(real.(sum(abs2, B; dims = 1)))
            vectors = B
            rounding = relative .* abs.(values)
        end
    end
    if nullSpace
        # A ⪰ 0 with a null space: λ_min = 0, exactly so for independent
        # columns.
        λ = zero(RealT)
        w = _projectOut(_randomBlock(rng, _prototype(q), T, q.n, 1), basis)
        bracket = (independent ? λ : -normwise, λ)
    else
        λ, i = findmin(values)
        w = multiply(basis, _onDeviceOf(basis, vectors[:, i:i]))
        bracket = (λ - rounding[i], λ + rounding[i])
    end
    w = vec(w ./ norm(w))
    return EigenResult(λ, w, _eigenResidual(q, w, λ, normA), :converged,
                       sweeps, 1, negativeCount, 0.0, p, bracket)
end

# G = QR by classical Gram–Schmidt with a second pass: Q with orthonormal
# columns on G's device, R upper triangular on the host, each column of R
# exact for G's column perturbed by about ε of its own norm (where an
# orthonormalization through the Gram matrix GᴴG is accurate only to ε‖G‖,
# which loses a short column beside a long one). A column within the type's
# resolution (`_dependenceThreshold`) of the span of those before it gives Q
# a zero column and R a zero diagonal entry, its coefficients kept above it.
function _columnQR(G::AbstractMatrix)::Tuple{AbstractMatrix, Matrix}
    n, p = size(G)
    RealT = real(eltype(G))
    Q = fill!(similar(G), 0)
    R = zeros(eltype(G), p, p)
    threshold = _dependenceThreshold(RealT)
    for j in 1:p
        v = G[:, j:j]
        original = only(_columnNorms(v))
        for pass in 1:(j > 1 ? 2 : 0)
            basis = view(Q, :, 1:j-1)
            r = Array(multiply(basis', v))
            v = v .- multiply(basis, _onDeviceOf(v, r))
            R[1:j-1, j] .+= vec(r)
        end
        ν = only(_columnNorms(v))
        if ν > threshold * original
            R[j, j] = ν
            view(Q, :, j:j) .= v ./ ν
        end
    end
    return Q, R
end

# One-sided J-orthogonal Jacobi on the columns of the host matrix B with the
# signs J (Veselić 1993; Slapničar 1998): each pair whose columns are not
# orthogonal to the type's resolution, relative to their norms, is rotated,
# trigonometrically where the signs agree and hyperbolically where they
# differ, by a transformation T with TJTᴴ = J, so that BJBᴴ stays; in place.
# A pair of opposite signs on equal columns (isotropic: it adds nothing to
# BJBᴴ, and its hyperbolic rotation would be infinite) becomes two zero
# columns. Returns the number of sweeps, at most `sweeps`.
function _hyperbolicJacobi!(B::Matrix, J::AbstractVector;
                            sweeps::Integer = 30)::Int
    p = size(B, 2)
    RealT = real(eltype(B))
    tolerance = p * eps(RealT)
    for sweep in 1:sweeps
        rotated = false
        for i in 1:p-1, j in i+1:p
            bi, bj = view(B, :, i), view(B, :, j)
            a, b = real(dot(bi, bi)), real(dot(bj, bj))
            c = dot(bi, bj)
            κ = abs(c)
            (a > 0 && b > 0 && κ > tolerance * sqrt(a) * sqrt(b)) || continue
            rotated = true
            # With bj's phase taken out, the pair's inner product is κ > 0.
            x, y = B[:, i], B[:, j] .* conj(c / κ)
            if J[i] == J[j]
                ζ = (b - a) / (2κ)
                t = (ζ < 0 ? -one(RealT) : one(RealT)) /
                    (abs(ζ) + sqrt(1 + ζ^2))
                cs = inv(sqrt(1 + t^2))
                bi .= cs .* x .- (cs * t) .* y
                bj .= (cs * t) .* x .+ cs .* y
            else
                # ζ = (a + b)/2κ ≥ 1, with ζ − 1 = ‖x − y‖²/2κ from the
                # difference itself, which a + b − 2κ would lose to
                # cancellation; the rotation's tanh is −1/(ζ + √(ζ² − 1)).
                d² = real(sum(abs2, x .- y))
                if iszero(d²)
                    fill!(bi, 0)
                    fill!(bj, 0)
                    continue
                end
                ζ₋ = d² / (2κ)
                ζ = 1 + ζ₋
                s = sqrt(ζ₋ * (ζ + 1))
                ch = sqrt((ζ + s) / (2s))
                sh = -ch / (ζ + s)
                bi .= ch .* x .+ sh .* y
                bj .= sh .* x .+ ch .* y
            end
        end
        rotated || return sweep
    end
    return sweeps
end

# The condition number of the upper triangular B with its columns scaled to
# unit norm, σ_max/σ_min, from the largest eigenvalues of the Gram matrices
# of it and of its inverse (by substitution, accurate for any condition
# short of 1/ε, where the smallest eigenvalue of the Gram matrix itself,
# which squares the condition, would stop at 1/√ε); infinite for a zero
# column or an inverse that is not finite.
function _scaledCondition(B::Matrix)::Real
    RealT = real(eltype(B))
    norms = vec(sqrt.(real.(sum(abs2, B; dims = 1))))
    all(>(0), norms) || return RealT(Inf)
    scaled = B ./ transpose(norms)
    inverse = solveLU(scaled, Matrix{eltype(B)}(I, size(B)...))
    all(isfinite, inverse) || return RealT(Inf)
    G, H = multiply(scaled', scaled), multiply(inverse', inverse)
    return RealT(sqrt(_gramNorm²((G + G') / 2) * _gramNorm²((H + H') / 2)))
end

# The power of two at or below a positive magnitude; one for zero and for
# values that are not finite.
(_powerOfTwo(x::RealT)::RealT) where {RealT<:Real} =
    x > 0 && isfinite(x) ? ldexp(one(RealT), exponent(x)) : one(RealT)

# =============================================================================
# The range: even columns, and rescaling by powers of two
# =============================================================================

# q with the columns of its factor groups even, each brought to one by its own
# power of two (`_rescaled`), where one of them lies beyond 2^±p, for the p
# digits of the type, or two of them lie further apart; q itself, bit for bit,
# where none does (developer notes §6, "The range by powers of two"). What
# the methods form of columns are squares, of what a basis leaves of one too,
# down to ε of it: of even columns they stay in the type's range. And the
# rows of the small systems, whose scales are those of the columns, tell the
# one group's columns from the rounding of the other's.
function _evenColumns(q::Quadratic)::Quadratic
    q.lowRank === nothing && return q
    exponents = _columnExponents(q)
    found = Int[k for ks in exponents for k in ks if k !== nothing]
    isempty(found) && return q
    p = precision(real(eltype(q)))
    least, largest = extrema(found)
    -p <= least && largest <= p && largest - least <= p && return q
    return _rescaled(q, 0, exponents)
end

# For each factor group of q the exponents of its columns' largest entries,
# which bring them to one: nothing for a zero column.
_columnExponents(q::Quadratic)::Vector{Vector{Union{Nothing, Int}}} =
    last(_exponentsOf(AbstractArray[],
                      [group.U for group in something(q.lowRank, ())]))

# The power of two that brings q into the direct methods' range (developer
# notes §6, "The range by powers of two"): a, the quadratic solved being
# A·2⁻ᵃ (`_rescaled`), or nothing where q is within it. The methods form
# squares of A's parts (the products of a core's pivots, the certificates'
# squared norms) and the bordered system's |u|²/d, with d down to √ε (the
# default smallDiagonal) times the largest. For even columns (`_evenColumns`)
# all of these stay in the range where the squares of A's own scales do, by
# exponents: the largest entry of the pointwise part, and of each factor
# group the largest |C_ij| on columns brought to one. So q is within the
# range where these lie within 2^±(half the type's limit), as it always is
# with rule parts. Otherwise a, even, centres them, and each of those
# quantities lies within half their spread; where it is zero, q is as near
# the range as it can be. Without `light` only the largest of the scales is
# asked: what is lost of the squares of a part that is light against it is
# below the others' rounding by far.
function _rangeExponent(q::Quadratic{T}; light::Bool = true
                        )::Union{Nothing, Int} where {T}
    q.rules === nothing || return nothing
    limit = _rangeLimit(real(T)) ÷ 2
    groups = something(q.lowRank, ())
    parts = AbstractArray[x.ξ for x in something(q.couplings, ())]
    q.D === nothing || pushfirst!(parts, q.D.diag)
    pointwise, columns = _exponentsOf(parts, [group.U for group in groups])
    scales = [maximum(k for k in pointwise if k !== nothing;
                      init = typemin(Int));
              map(_coreExponent, _allOnHost([group.C for group in groups]),
                  columns)]
    filter!(>(typemin(Int)), scales)
    isempty(scales) && return nothing
    least, largest = extrema(scales)
    max(abs(largest), light ? abs(least) : 0) <= limit && return nothing
    a = 2 * fld(least + largest, 4)
    return iszero(a) ? nothing : a
end

# The exponent of the largest entry of a group's core on columns brought to
# one, those of `exponents`; typemin(Int) for none.
function _coreExponent(C::AbstractMatrix, exponents::Vector)::Int
    largest = typemin(Int)
    for j in axes(C, 2), i in axes(C, 1)
        size_, kᵢ, kⱼ = _largerPart(C[i, j]), exponents[i], exponents[j]
        (kᵢ === nothing || kⱼ === nothing || iszero(size_) ||
         !isfinite(size_)) && continue
        largest = max(largest, exponent(size_) + kᵢ + kⱼ)
    end
    return largest
end

# The exponent beyond which the quantities the direct methods form leave a
# type's range, less room for the dimensions' sums: 960 in Float64 and
# Double64 (they failed from products of 2^±520), 120 in Float32; BigFloat's
# range is beyond any data.
function _rangeLimit(::Type{RealT})::Int where {RealT<:Real}
    e = exponent(floatmax(RealT))
    return e > 2^20 ? typemax(Int) ÷ 4 : e - e ÷ 16
end

# q as A·2⁻ᵃ with the columns of its factor groups brought to one: D·2⁻ᵃ, the
# couplings' ξ·2⁻ᵃ and the linear part b·2⁻ᵃ, and with 2^kⱼ the scale of a
# group's column j (`_columnExponents`), uⱼ·2^(−kⱼ) with its core and offset
# (`_scaledCore`), whose force on x is in the other columns' offsets where
# they cannot hold it, and in the linear part where the core does not reach.
# x⊛ and the eigenvectors are as they were and the eigenvalues divided by 2ᵃ:
# exact, for entries that stay normal, with q's structures, but for such a
# force, which the constant is not kept up with either. (Each entry
# x·2⁻ᵉ by `_atScale`, as a product with 2⁻ᵉ would overflow where the scales
# of U and C lie far apart; each column by its own, since those of one group
# may lie as far apart, and the lighter one's squares would underflow at the
# heavier one's.)
function _rescaled(q::Quadratic{T}, a::Integer,
                   exponents::Vector = _columnExponents(q)
                   )::Quadratic{T} where {T}
    scaled(x)::AbstractArray = iszero(a) ? x : _atScale.(x, a)
    groups, b = q.lowRank, q.b === nothing ? nothing : scaled(q.b)
    if groups !== nothing
        cores = map(_scaledCore, _allOnHost([group.C for group in groups]),
                    _allOnHost([group.β for group in groups]), exponents,
                    fill(a, length(groups)), [group.hard for group in groups])
        groups = map(groups, exponents, cores) do group, k, (; C, β)
            row = _deviceRow(group.U, something.(k, 0))
            _groupLike(eltype(group), group, _atScale.(group.U, row),
                       _onDeviceOf(group.U, β), _onDeviceOf(group.U, C),
                       group.support)
        end
        for (group, (; force)) in zip(groups, cores)
            force === nothing && continue
            b = b === nothing ? fill!(similar(_prototype(q), T, q.n), 0) :
                                copy(b)
            _addFactorProduct!(b, q.layout, group,
                               _onDeviceOf(group.U, force), -1)
        end
    end
    couplings = q.couplings === nothing ? nothing :
                [_coupling(x.k, x.l, x.rows, x.cols, scaled(x.ξ),
                           x.globalRows, x.globalCols, x.ports)
                 for x in q.couplings]
    offsets = q.offsets === nothing ? nothing :
              [OffsetDiagonal(scaled(part.d), copy(part.o), part.support)
               for part in q.offsets]
    return Quadratic{T}(q, _atScale(q.c, a), b,
                        q.D === nothing ? nothing : Diagonal(scaled(q.D.diag)),
                        groups, couplings, offsets, q.rules)
end

# A group's core and offsets, on the host, for its columns uⱼ·2^(−kⱼ) in
# A·2⁻ᵃ: Cᵢⱼ·2^(kᵢ + kⱼ − a) and βⱼ·2^(−kⱼ), k nothing for a zero column, whose
# core is left out. An offset's force on x, ΣᵢuᵢCᵢⱼβⱼ, would be lost there
# where the type cannot hold one of the two, the core below its normal numbers
# or the offset above its largest, and with a zero column: it goes into the
# other columns' offsets (`_offsetsFor`), and `force` has what the core does
# not reach of it, by its coefficients on the scaled columns (nothing for
# none, as for the offset of a column without a core, or an equality's,
# `hard`).
function _scaledCore(C::AbstractMatrix{T}, β::AbstractVector{T}, k::Vector,
                     a::Integer, hard::Bool)::NamedTuple where {T}
    columns = eachindex(β)
    core = T[k[i] === nothing || k[j] === nothing ? zero(T) :
             _atScale(C[i, j], a - k[i] - k[j]) for i in columns, j in columns]
    offsets = T[_atScale(β[j], something(k[j], 0)) for j in columns]
    least = floatmin(real(T)) / eps(real(T))
    held(j)::Bool = k[j] !== nothing && isfinite(offsets[j]) &&
                    maximum(_largerPart, view(core, :, j)) >= least
    lost = [j for j in columns if !hard && !iszero(β[j]) && !held(j)]
    isempty(lost) && return (; C = core, β = offsets, force = nothing)
    offsets[lost] .= 0
    force = T[k[i] === nothing ? zero(T) :
              sum(j -> _scaledProduct(C[i, j], β[j], a - k[i]), lost)
              for i in columns]
    others, force = _offsetsFor(core, force)
    return (; C = core, β = offsets .+ others, force)
end

# The offsets Δβ of a group's columns that have the force c with its core C,
# and what C does not reach of it, ρ, or nothing for none: c = CΔβ + ρ. Of
# each component of C that c reaches, QΛQᴴ with c = Qz + ρ
# (`_pivotedFactor`), the least with QᴴΔβ = z/Λ, or none beyond the range.
function _offsetsFor(C::Matrix{T}, c::Vector{T}
                     )::Tuple{Vector{T}, Union{Nothing, Vector{T}}} where {T}
    Δβ, ρ = zeros(T, length(c)), copy(c)
    for K in _coreComponents(C)
        all(iszero, view(c, K)) && continue
        Λ, Q, z, left = _pivotedFactor(C[K, K], c[K], 100 * eps(real(T)))
        isempty(Λ) && continue
        found = multiply(Q, choleskySolve(multiply(Q', Q), z ./ Λ))
        all(isfinite, found) || continue
        Δβ[K], ρ[K] = found, left
    end
    return Δβ, any(!iszero, ρ) ? ρ : nothing
end

# xy·2⁻ᵉ, where neither xy nor the scaled factors need be in the range.
function _scaledProduct(x::T, y::T, e::Integer)::T where {T<:Number}
    (iszero(x) || iszero(y) || !isfinite(x) || !isfinite(y)) && return x * y
    eˣ, eʸ = exponent(_largerPart(x)), exponent(_largerPart(y))
    return _atScale(_atScale(x, eˣ) * _atScale(y, eʸ), e - eˣ - eʸ)
end

# A check's method for the quadratic rescaled by 2⁻ᵃ: `InertiaCount`'s
# shift scaled with it, the only option that is not relative.
_rescaled(method::EigenMethod, ::Integer)::EigenMethod = method
_rescaled(method::InertiaCount, a::Integer)::InertiaCount =
    _withFields(method; above = ldexp(method.above, -a))

# An eigenvalue result of the quadratic rescaled by 2⁻ᵃ, in q's scale.
_unscaled(r::EigenResult, a::Integer)::EigenResult =
    _withFields(r; λ = r.λ === nothing ? nothing : ldexp(r.λ, a),
                bracket = ldexp.(r.bracket, a))

# Right-hand sides for the quadratic rescaled by 2⁻ᵃ: W·2⁻ᵃ, a copy (nothing
# for none, and W itself for a = 0).
_rescaledRightHandSide(W::AbstractVecOrMat, a::Integer)::AbstractVecOrMat =
    iszero(a) ? W : _atScale.(W, a)
_rescaledRightHandSide(::Nothing, a::Integer)::Nothing = nothing
