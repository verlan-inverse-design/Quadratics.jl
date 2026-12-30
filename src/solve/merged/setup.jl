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
    point = _mergedPoint(q; held, wall,
                         amplification = method.amplification)
    point isa Symbol && return nothing
    working = _workingQuadratic(q)
    negativeCount, status = _mergedStatus(point, working, method)
    return _MergedSetup(point, working, method,
                        Float64(_pointNormBound(point, working)),
                        _equalityProjector(working), wall, negativeCount,
                        status)
end

# The solve of one right-hand side from a merged setup, into Xout (a vector
# for x⊛ or a vector W, otherwise a matrix): the solve at the point with the
# method's rounds (`refinementSteps`), and the certificates of what it
# returns, taken as every solve's are, from the quadratic's own parts
# (`_solutionCertificates`). The status is the setup's, from its count, and
# :singular where the solution is not finite. `q`: the quadratic as given.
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
    status = isfinite(residual) ? setup.status : :singular
    kept = taken.rounds + taken.stored
    return SolveResult(Xout, status, residual, kept,
                       size(X, 2) * (1 + 2 * kept), nothing, negativeCount,
                       _setupFactorizationError(setup),
                       _setupCoreRank(setup), equalityError, 0,
                       (; merged = merge(point.done, taken)))
end

# The count of A's negative eigenvalues (on the equalities' subspace) that
# a merged setup reports, and its status. With the method's `statusCounts`
# the count is the point's certified one (`_certifiedPointCount`) and the
# status what it says: :converged for none, :notConcave for some, and
# :singular with no count where it is not certified. Without, the status
# is :converged, which then says nothing of definiteness, and the count is
# taken only where it costs little or where it matters: the dense solve's
# certified count, and for any other point the certified count where the
# small systems' inertias find a negative eigenvalue; nothing otherwise.
function _mergedStatus(point, working::Quadratic, method::DirectSolve
                       )::Tuple{Union{Nothing, Int}, Symbol}
    if method.statusCounts
        counted = first(_certifiedPointCount(point, working))
        return counted, counted === nothing ? :singular :
                        counted == 0 ? :converged : :notConcave
    end
    if !_countsCheaply(point)
        found = _pointCount(point)
        (found === nothing || found == 0) && return nothing, :converged
    end
    return first(_certifiedPointCount(point, working)), :converged
end
_countsCheaply(point)::Bool = false
_countsCheaply(::_DensePoint)::Bool = true
_countsCheaply(point::_HostPoint)::Bool = _countsCheaply(point.point)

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
_setupInexact(setup::_MergedSetup)::Bool = false
_isResolved(setup::_MergedSetup)::Bool = true
_setupReformations(setup::_MergedSetup)::Int = 0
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
# (A direct check of the same quadratic shares nothing with the setup.)
_setupCheckStart(::_MergedSetup, method, workspace::Workspace)::Nothing =
    nothing
_setupSpan(setup::_MergedSetup)::Union{Nothing, AbstractMatrix} = setup.span
_sameSpan(setup::_MergedSetup, wall)::Bool =
    setup.span === nothing ? wall === nothing :
    wall !== nothing && size(setup.span) == size(wall) &&
    isequal(setup.span, wall)
