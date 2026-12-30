# The merged solve as a solve's setup (src/solve/setups.jl): what every
# right-hand side of a call shares, made on the quadratic as given, the
# solves from it with what a result reports, and what it answers of a
# setup's questions.

# The merged solves of one call from one setup: x⊛ into x and the fields of
# W into Y, either of them nothing for no such solve, as `_directSolves!`
# takes them, with the setup. Nothing where the merged solve declines the
# quadratic, for the bordered systems to take it. `q`: the quadratic as it
# was given (the merged solve makes its own form on the columns' basis, so
# that no solved form is made for it); `wall`: the wall's span, checked, or
# nothing; `held`: what a caller keeps of the columns' factor from point to
# point, or nothing.
function _mergedSolves!(x, Y, q::Quadratic, W, method::DirectSolve,
                        workspace::Workspace; wall = nothing,
                        held::Union{Nothing, _HeldFactor} = nothing
                        )::Union{Nothing, Tuple}
    setup = _mergedSetup(method, q; wall, held)
    setup === nothing && return nothing
    stationary = x === nothing ? nothing :
                 _directSolve!(x, setup, method, q, nothing, workspace)
    fields = Y === nothing ? nothing :
             _directSolve!(Y, setup, method, q, W, workspace)
    return stationary, fields, setup
end

# The merged solve's setup of q: its point (`_mergedPoint`) with the count
# and the status that it gives; nothing where the merged solve declines,
# and for an element type beyond the machine's floats (the small systems
# are solved in twice the working precision, which is a type of the
# hardware's or the package's double words only for those).
function _mergedSetup(method::DirectSolve, q::Quadratic; wall = nothing,
                      held::Union{Nothing, _HeldFactor} = nothing
                      )::Union{Nothing, _MergedSetup}
    eltype(q) <: _FaerTypes || return nothing
    # (The point's kind is known when it is made: what follows is compiled
    # for the point that arrives.)
    point = Base.inferencebarrier(_mergedPoint)(
        q; held, wall, amplification = method.amplification, method)
    point isa Symbol && return nothing
    working = _workingQuadratic(q)
    negativeCount, status, reformations =
        _mergedStatus(point, working, method)
    # (The span as it was named, in a copy, as a wall's setup keeps its
    # own: a caller's array may be written since, a slot's wall direction
    # by a check.)
    return _MergedSetup(point, working, method,
                        Float64(_pointNormBound(point, working)),
                        _equalityProjector(working),
                        wall === nothing ? nothing : copy(wall),
                        negativeCount, status, reformations)
end

# The solve of one right-hand side from a merged setup, into Xout (a vector
# for x⊛ or a vector W, otherwise a matrix): the solve at the point with the
# method's rounds (`refinementSteps`), and the certificates of what it
# returns, taken as every solve's are, from the quadratic's own parts
# (`_solutionCertificates`). The status is the setup's, from its count;
# where a rule block is solved by iterations it is the residual's, as the
# bordered systems' is (`_residualStatus`); and :singular where the
# solution is not finite. `q`: the quadratic as given.
function _directSolve!(Xout::AbstractVecOrMat, setup::_MergedSetup,
                       method::DirectSolve, q::Quadratic, W,
                       workspace::Workspace; projector = nothing,
                       given::Quadratic = q,
                       accuracy::Union{Nothing, Real} = nothing
                       )::SolveResult
    (; point, quadratic, negativeCount) = setup
    Wmatrix = _columns(quadratic, W)
    X = _asMatrix(Xout)
    solved, taken = _pointSolve(point, quadratic, Wmatrix;
                                rounds = method.refinementSteps)
    X .= _asMatrix(solved)
    residuals, residual, equalityError = _solutionCertificates(
        quadratic, X, Wmatrix, setup.projector, setup.normA, workspace,
        :mergedErrors)
    status = _residualStatus(setup, method, residual, setup.status)
    kept = taken.rounds + taken.stored
    return SolveResult(Xout, status, residual, kept,
                       size(X, 2) * (1 + 2 * kept), nothing, negativeCount,
                       _setupFactorizationError(setup),
                       _setupCoreRank(setup), equalityError,
                       _setupReformations(setup),
                       (; merged = merge(point.done, taken)))
end

# The solve of a caller's columns from a merged setup, AZ = G (a Lagrangian's
# evaluation slot's, src/qcqp/slots.jl), reported as the split solve of the
# bordered systems reports its own (`_splitSolveCertified!`): the status
# :converged (the residual's where a rule block is solved by iterations,
# `_residualStatus`), or :singular where the solution is not finite, and
# no count, the setup's being its own solve's. For a refinement's
# `correction`, G the errors of solutions, no round is taken, and with the
# wall's span the complement's part alone is solved (`_pointSolve`'s
# `complement`), as the bordered systems' correction is; its residual is
# then not that of a solve, and its status is :converged where it is
# finite.
function _mergedColumns!(Z::AbstractMatrix, setup::_MergedSetup,
                         method::DirectSolve, G::AbstractMatrix,
                         workspace::Workspace; correction::Bool = false
                         )::SolveResult
    (; point, quadratic) = setup
    columns = _columns(quadratic, G)
    solved, taken = correction ?
        _pointSolve(point, quadratic, columns; rounds = 0,
                    complement = true) :
        _pointSolve(point, quadratic, columns;
                    rounds = method.refinementSteps)
    Z .= _asMatrix(solved)
    _, residual, equalityError = _solutionCertificates(
        quadratic, Z, columns, setup.projector, setup.normA, workspace,
        :mergedErrors)
    kept = taken.rounds + taken.stored
    status = correction ? (isfinite(residual) ? :converged : :singular) :
             _residualStatus(setup, method, residual, :converged)
    return SolveResult(Z, status, residual, kept,
                       size(Z, 2) * (1 + 2 * kept), nothing,
                       nothing, _setupZeroShiftError(setup), nothing,
                       equalityError, 0,
                       (; merged = merge(point.done, taken)))
end

# The status of a solve from a merged setup whose largest residual is
# `residual`: :singular where that is not finite; where the setup's solves
# are inexact, a rule block being solved by iterations, :converged for a
# residual of at most the method's `ruleTolerance` and :maxIterations
# beyond it, as the direct solve of the bordered systems reports such a
# solve (`_directSolve!`, src/solve/direct/solve.jl); `otherwise` for any
# other setup.
function _residualStatus(setup::_MergedSetup, method::DirectSolve,
                         residual::Real, otherwise::Symbol)::Symbol
    isfinite(residual) || return :singular
    _setupInexact(setup) || return otherwise
    return _inexactStatus(residual, method)
end

# The count of A's negative eigenvalues (on the equalities' subspace) that
# a merged setup reports, and its status. With the method's `statusCounts`
# they are the direct solve's own, by its rule (`_solveStatus`) on the
# point's certified counts (`_pointCounter`): the count below zero, and
# one more below the window's end, ∓`singularTolerance` times the
# diagonal's scale, that says whether an eigenvalue lies within the window
# (:singular), below it (:notConcave) or none below its upper end
# (:converged); where the count below zero is not certified, what the two
# others certify. Without, the status is :converged, which then says
# nothing of definiteness, and the count is taken only where it costs
# little or where it matters: the dense solve's certified count, and for
# any other point the certified count where the small systems' inertias
# find a negative eigenvalue; nothing otherwise.
#
# With rule parts no count is certified: with `statusCounts` the count is
# the one read from the border's small matrices and the rule's own count
# (`_pointCount`; nothing where the rule gives products alone), the status
# what it says, :converged for none or no count and :notConcave for some,
# and the window is not taken.
#
# Third, how many of the counts the dense solve in the wide type took over
# from the point's own certificate (`_tallied`): the merged solve's
# `reformations`.
function _mergedStatus(point, working::Quadratic, method::DirectSolve
                       )::Tuple{Union{Nothing, Int}, Symbol, Int}
    if _holdsRules(point)
        method.statusCounts || return nothing, :converged, 0
        found = _pointCount(point)
        return found, found === nothing || found == 0 ? :converged :
                                                         :notConcave, 0
    end
    if method.statusCounts
        counted, taken = _tallied(_pointCounter(
            point, working; amplification = method.amplification))
        window = real(eltype(working))(method.singularTolerance) *
                 _windowScale(working)
        return _solveStatus(counted(0), counted, window)..., taken[]
    end
    if !_countsCheaply(point)
        found = _pointCount(point)
        (found === nothing || found == 0) && return nothing, :converged, 0
    end
    return _certainValue(_pointCounter(point, working)(0)), :converged, 0
end
# A point's counter with the tally of the counts that it took again in the
# wide type (`_Count.reformed`, as the bordered systems' counts carry
# theirs).
function _tallied(counted)::Tuple{Function, Base.RefValue{Int}}
    taken = Ref(0)
    function tallying(σ::Real)::_Count
        count = counted(σ)
        taken[] += count.reformed
        return count
    end
    return tallying, taken
end
_countsCheaply(point)::Bool = false
_countsCheaply(::_DensePoint)::Bool = true
_countsCheaply(point::_HostPoint)::Bool = _countsCheaply(point.point)

# Whether a point is of a quadratic with rule parts, or has one in it.
_holdsRules(point)::Bool = false
_holdsRules(::_RulePoint)::Bool = true
_holdsRules(point::_HostPoint)::Bool = _holdsRules(point.point)
_holdsRules(point::_SpanPoint)::Bool = _holdsRules(point.inner)
_holdsRules(point::_SplitPoint)::Bool =
    any(part -> _holdsRules(part.point), point.parts)

# The scale d_max of a status's window, as the direct methods take it: the
# pointwise part's norm (the largest entry of a diagonal alone), and the
# factored part's where there is none.
function _windowScale(q::Quadratic{T})::real(T) where {T}
    pointwise = _pointwiseNorm(q)
    return real(T)(pointwise > 0 ? pointwise : normBound(q))
end

# A bound of ‖A‖ at a point, the scale of a solution's residual. For a
# point in factored form it is the pointwise part's bound and the factored
# part's on its basis: the unit columns are Q_E's products with T_E's
# columns that are not the equalities', Q_E orthonormal, so that
# ‖U′WU′ᴴ‖ = ‖T_E WT_Eᴴ‖ on those columns, bounded by its largest
# absolute row sum, with nothing formed over the rows. A quadratic in parts
# has its parts' largest, and any other point the package's bound
# (`normBound`), which forms the columns' Gram matrix.
function _pointNormBound(point::_FactoredPoint{T}, q::Quadratic
                         )::Real where {T}
    (; setup, small) = point
    lo = setup.p+1:size(setup.TE, 2)
    isempty(lo) && return _pointwiseNorm(q)
    onColumns = setup.TE[:, lo]
    held = multiply(multiply(onColumns, T.(small.W)), onColumns')
    return _pointwiseNorm(q) + opnorm(held, Inf)
end
_pointNormBound(point::_SplitPoint, q::Quadratic)::Real =
    maximum(_pointNormBound(part.point, part.quadratic)
            for part in point.parts)
_pointNormBound(point::_HostPoint, q::Quadratic)::Real =
    _pointNormBound(point.point, point.quadratic)
_pointNormBound(point, q::Quadratic)::Real = normBound(q)

# -----------------------------------------------------------------------------
# What a merged setup answers (src/solve/setups.jl)
# -----------------------------------------------------------------------------

_setupNormA(setup::_MergedSetup)::Real = setup.normA
_setupMethod(setup::_MergedSetup)::DirectSolve = setup.method
_setupInexact(setup::_MergedSetup)::Bool = _isInexact(setup.point)
_isResolved(setup::_MergedSetup)::Bool = true
_setupReformations(setup::_MergedSetup)::Int = setup.reformations
# (With couplings, the backward error of the pointwise part's
# factorization, in whose basis the point is made.)
_setupFactorizationError(setup::_MergedSetup)::Float64 =
    _pointwiseError(setup.point)
_setupZeroShiftError(setup::_MergedSetup)::Float64 =
    _pointwiseError(setup.point)
_pointwiseError(point::_FactoredPoint)::Float64 =
    point.pointwise === nothing ? 0.0 :
    Float64(point.pointwise.factor.backwardError)
_pointwiseError(point::_HostPoint)::Float64 = _pointwiseError(point.point)
_pointwiseError(point::_SplitPoint)::Float64 =
    maximum(_pointwiseError(part.point) for part in point.parts)
_pointwiseError(point::_SpanPoint)::Float64 = _pointwiseError(point.inner)
_pointwiseError(point)::Float64 = 0.0
# (The columns of the factor that are not the equalities': the order of
# the small system. Nothing for a point that has no factor of its own.)
_setupCoreRank(setup::_MergedSetup)::Union{Int, Nothing} =
    _factorColumns(setup.point)
_factorColumns(point::_FactoredPoint)::Int =
    size(point.setup.QE, 2) - point.setup.p
_factorColumns(point::_HostPoint)::Union{Int, Nothing} =
    _factorColumns(point.point)
_factorColumns(point)::Nothing = nothing
# (`_setupCheckStart`: src/solve/merged/check.jl.)
_setupSpan(setup::_MergedSetup)::Union{Nothing, AbstractMatrix} = setup.span
_sameSpan(setup::_MergedSetup, wall)::Bool =
    setup.span === nothing ? wall === nothing :
    wall !== nothing && size(setup.span) == size(wall) &&
    isequal(setup.span, wall)
