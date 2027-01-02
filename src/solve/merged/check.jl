# The definite check by inertia counts through the merged solve's counts
# (developer notes §6, "The merged solve", *The counts*).

# InertiaCount's verdict from a point's certified counts, for a method with
# `merged`: σ ↦ the count of A's eigenvalues below σ on the equalities'
# directions, for the quadratic as given (`_pointCounter`), at the method's
# two shifts (`_countShifts`, on the scale of the direct methods' window,
# `_windowScale`), by the rule of every such check (`_inertiaVerdict`).
#
# `kept`: the merged setup that a caller holds of a solve of the same
# quadratic with the same span (a Lagrangian's slot, `_keptSystems`), whose
# point serves: within the window its counts come from the point's model
# with no pass over the rows, so that the check costs nothing beside the
# solve. Without one the point is made here, with the wall's span `wall`
# where the caller names one, on `held` where the caller keeps the columns'
# factor from point to point.
#
# Nothing where these counts do not decide, for the bordered systems to
# take the check: what the merged solve declines (`_mergedPoint`), an
# element type beyond the machine's floats, rule parts (no point certifies a
# count beside them), a block plan's chunks, A = 0, a quadratic beyond the
# direct methods' range (`_rangeExponent`), and a verdict that a count which
# is not certified leaves open, which the bordered systems may still decide
# by forming their matrix again in the extended precision.
function _mergedCheck(method::InertiaCount, q::Quadratic,
                      kept::Union{Nothing, _MergedSetup} = nothing;
                      wall = nothing,
                      plan::Union{Nothing, BlockPlan} = nothing,
                      held::Union{Nothing, _HeldFactor} = nothing
                      )::Union{Nothing, EigenResult}
    (eltype(q) <: _FaerTypes && q.n >= 1 && q.rules === nothing) ||
        return nothing
    _mergedTakes(q, plan) || return nothing
    _rangeExponent(q) === nothing || return nothing
    kept === nothing ||
        return _countedVerdict(method, kept.point, kept.quadratic)
    # (A part that is not finite is refused as by the bordered systems,
    # and so is a span that they refuse: `_mergedSetup`.)
    _checkFinite(_pointwiseNorm(q))
    _checkSpan(q, wall)
    # (The point's kind is known when it is made: what follows is compiled
    # for the point that arrives, `_mergedSetup`.)
    point = Base.inferencebarrier(_mergedPoint)(
        q; held, wall, amplification = method.amplification, method)
    point isa Symbol && return nothing
    return _countedVerdict(method, point, _workingQuadratic(q))
end

# The verdict of `_mergedCheck` at a point of the working quadratic, or
# nothing where its counts leave it open; the result as InertiaCount's by
# the bordered systems is, without an eigenpair, with what the point took
# in its details (`merged`).
function _countedVerdict(method::InertiaCount, point,
                         working::Quadratic{T}
                         )::Union{Nothing, EigenResult} where {T}
    scale = _windowScale(working)
    iszero(scale) && return nothing
    counted, taken = _tallied(_pointCounter(
        point, working; amplification = method.amplification,
        limits = _mergedLimits(method)))
    counts, status, bracket, negativeCount =
        _inertiaVerdict(counted, _countShifts(method, scale))
    status === :singular && !all(isfinite, bracket) && return nothing
    return EigenResult(nothing, nothing, NaN, status, counts, 0,
                       negativeCount,
                       _pointwiseError(point, _setupFactorizationError),
                       _factorColumns(point, working), bracket,
                       (; merged = point.done), taken[])
end

# What a direct definite check of the same quadratic starts from: the setup
# itself for a check by the merged counts whose point would be the setup's
# (the same factorization of the pointwise part, the same bound on a row's
# amplification and the same limits, as a bordered setup is shared for the
# same compression), which reads that point (`_mergedCheck`), and nothing
# for any other, which shares nothing with it.
_setupCheckStart(setup::_MergedSetup, method::InertiaCount,
                 workspace::Workspace)::Union{Nothing, _MergedSetup} =
    method.merged && setup.method.pointwise == method.pointwise &&
    setup.method.amplification == method.amplification &&
    _mergedLimits(setup.method) == _mergedLimits(method) ? setup : nothing
_setupCheckStart(::_MergedSetup, method, workspace::Workspace)::Nothing =
    nothing
