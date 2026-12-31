# The Davidson methods' solves and counts at a shift by merged points
# (docs/plans/plan.md, §5.12, W34): a prototype on the package's own
# functions and on the least eigenvalue's prototype
# (experimental/mergedEigen/). The methods run as they are in
# src/rules/davidson.jl and src/rules/shiftInvert.jl. What they ask of a
# shifted quadratic they ask of a `_ShiftedSystems`, and this file gives
# them one that holds merged points: `_shifted` makes the point at σ, and
# the counts and the solves read it.
#
# Comments marked MISFIT say where a function of the package did not serve
# as it is, and what is done here instead.
module MergedDavidson

using LinearAlgebra, Random
using Quadratics: Quadratics, DirectEigen, Quadratic, Workspace,
    TwoPathDavidson, ShiftInvertDavidson, _ShiftedSystems, _Count,
    blockPlan
include(joinpath(@__DIR__, "..", "mergedEigen", "mergedEigen.jl"))
using .MergedEigen: MergedEigen, mergedEigen

# How the merged points are made and used.
#   amplification: the bound of a point's guard (`_factoredPoint`); Inf
#     raises only the entries that are not positive or not told from zero;
#   rounds: the refinement rounds of a solve;
#   eliminated: whether an open count is taken by the diagonal first
#     (`MergedEigen._eliminatedCount!`), before the dense solve's;
#   escalate: whether an open count goes to the dense solve in the wide type;
#   eigen: whether the package side's DirectEigen calls (its least
#     eigenvalue and the lower bound of it) go to `mergedEigen` too.
Base.@kwdef struct MergedOptions
    amplification::Float64 = 16.0
    rounds::Int = 0
    eliminated::Bool = true
    escalate::Bool = true
    eigen::Bool = true
end

# The options in force; nothing: the package as it is. MISFIT: both drivers
# make their shifted systems themselves (`_twoPathCheck`, `_packageBottom`,
# ShiftInvertDavidson's `_definiteCheck`), so that the choice cannot be
# handed in with the method.
const _OPTIONS = Ref{Union{Nothing, MergedOptions}}(nothing)

# f() with the Davidson methods on merged points.
function onMergedPoints(f; options...)::Any
    before = _OPTIONS[]
    _OPTIONS[] = MergedOptions(; options...)
    try
        return f()
    finally
        _OPTIONS[] = before
    end
end

# The points of one quadratic (`MergedEigen._Points`), or why there are
# none, in the place that `_ShiftedSystems` has for what its
# factorizations share at every shift (`pairs`). `last`: the last point,
# which a count and then a solve at the same shift share.
mutable struct _MergedPairs{P}
    const points::P
    const options::MergedOptions
    last::Any
    solves::Int                      # solves, and their right-hand sides
    columns::Int
    dense::Int                       # points that the dense solve made
end

# A point at the shift σ, as the methods hold it in place of a compression
# and a bordered system: `point`, or why there is none, and its certified
# count, taken when it is first asked for.
mutable struct _PointAt{P<:_MergedPairs}
    const pairs::P
    const σ::Float64
    const point::Any
    count::Union{Nothing, _Count}
end

const _MergedSystems =
    _ShiftedSystems{Q, M, P} where {Q, M, P<:_MergedPairs}

# =============================================================================
# The shifted systems on merged points
# =============================================================================

# The systems that the Davidson methods make of a quadratic without rule
# parts: on merged points while options are in force, and the package's
# otherwise. (The element types that the merged solve takes; the method of
# the package with its plan is called for the rest.)
function Quadratics._ShiftedSystems(
        q::Quadratic{T}, method::Union{TwoPathDavidson, ShiftInvertDavidson},
        workspace::Workspace)::_ShiftedSystems where {T<:Quadratics._FaerTypes}
    options = _OPTIONS[]
    plan = blockPlan(q; path = :whole)
    (options === nothing || q.rules !== nothing) &&
        return _ShiftedSystems(q, method, workspace, plan)
    return _mergedSystems(q, method, workspace, plan, options)
end

function _mergedSystems(q::Quadratic{T}, method, workspace::Workspace, plan,
                        options::MergedOptions)::_ShiftedSystems where {T}
    RealT = real(T)
    working = Quadratics._workingQuadratic(q)
    points = MergedEigen._pointsOf(working, nothing, options.amplification,
                                   options.escalate; options.eliminated)
    pairs = _MergedPairs(points, options, nothing, 0, 0, 0)
    # (The scales as `_ShiftedSystems` has them: ‖A‖'s bound, the pointwise
    # part's norm and the diagonal's scale. They need no compression.)
    normA = Quadratics._checkFinite(RealT(Quadratics.normBound(working)))
    scale = RealT(Quadratics._pointwiseNorm(working))
    dMax = RealT(Quadratics._windowScale(working))
    return _ShiftedSystems(q, method, workspace, pairs, nothing, nothing,
                           normA, scale, dMax, Ref(0.0), Ref(-1), nothing,
                           plan)
end

# The structure at σ: the point there in the compression's place, and no
# shift left to apply. (`workspace` is not used: a point is an object of
# its own, so that a count at another shift does not overwrite it.)
function Quadratics._shifted(systems::_MergedSystems, σ,
                             workspace::Workspace = systems.workspace)::Tuple
    pairs = systems.pairs
    last = pairs.last
    at = last !== nothing && last.σ == σ ? last : _makePoint!(pairs, σ)
    pairs.last = at
    at.point isa Symbol || (systems.factorizationError[] = max(
        systems.factorizationError[], Float64(Quadratics._pointwiseError(
            at.point, Quadratics._setupFactorizationError))))
    return nothing, at, zero(σ)
end
Quadratics._solvingSystem(::_MergedSystems, factor, at::_PointAt, σᵦ,
                          σ)::_PointAt = at

# The count below the point's shift, and below any: the method solves next at
# the shift that it counted at, as a rule, and finds the point there.
Quadratics._countBelowAt(systems::_MergedSystems, σ)::_Count =
    _countOf!(Quadratics._shifted(systems, σ)[2])
Quadratics._inertiaCount(at::_PointAt, ::_PointAt)::_Count = _countOf!(at)
function _countOf!(at::_PointAt)::_Count
    at.count === nothing || return at.count
    points = at.pairs.points
    # (A point that the dense solve made is no point of `_Points`: its
    # count is `_countAt!`'s further steps.)
    point = _isDense(at) ? :dense : at.point
    return at.count = MergedEigen._countAt!(points, point, at.σ)
end

# (X = (A − σ)⁻¹rhs. A solution that is not finite is a singular shift, as
# the bordered systems' SingularException is.)
Quadratics._shiftedEltype(::Nothing, at::_PointAt, rhs)::Type =
    promote_type(eltype(at.pairs.points.quadratic), eltype(rhs))
function Quadratics._shiftedSolve!(X, ::Nothing, at::_PointAt, ::_PointAt, q,
                                   rhs, offsets::Bool, workspace::Workspace;
                                   again...)::AbstractMatrix
    at.point isa Symbol && throw(SingularException(0))
    pairs = at.pairs
    quadratic = pairs.options.rounds == 0 ? pairs.points.quadratic :
                Quadratics._shiftedBy(pairs.points.quadratic, at.σ)
    # MISFIT: `MergedEigen._solverAt` weighs the last solution for the reach
    # of a search, and takes no rounds; the point's solve is the package's.
    X .= first(Quadratics._pointSolve(at.point, quadratic, rhs;
                                      pairs.options.rounds))
    pairs.solves += 1
    pairs.columns += size(rhs, 2)
    all(isfinite, X) || throw(SingularException(0))
    return X
end
Quadratics._innerCounts(::_PointAt)::Tuple{Int, Int} = (0, 0)

# =============================================================================
# The point at a shift
# =============================================================================

# The point at σ (`MergedEigen._pointAt!`); where the factored form has none
# (no entry of d − σ positive, too many rows raised) the dense solve in the
# wide type, up to `_DENSE_ROWS` free rows, as `_mergedPoint` goes on to it;
# or why there is none. MISFIT: `_pointAt!` returns the reason alone where it
# makes its points on the held columns: the least eigenvalue's search needs
# no solve there.
function _makePoint!(pairs::_MergedPairs, σ::Real)::_PointAt
    points = pairs.points
    points isa Symbol && return _PointAt(pairs, Float64(σ), points, nothing)
    point = MergedEigen._pointAt!(points, σ)
    q = points.quadratic
    if point isa Symbol &&
       Quadratics._directionCount(q) <= Quadratics._DENSE_ROWS
        shifted = Quadratics._shiftedBy(q, σ)
        made = Quadratics._isOnDevice(q) ?
               Quadratics._hostPoint(shifted, Quadratics._densePoint) :
               Quadratics._densePoint(shifted)
        made === nothing || (point = made; pairs.dense += 1)
    end
    return _PointAt(pairs, Float64(σ), point, nothing)
end

# Whether the dense solve made a point of points that are factored on held
# columns, whose counts do not read it.
_isDense(at::_PointAt)::Bool =
    at.pairs.points.columns !== nothing &&
    !(at.point isa Quadratics._FactoredPoint)

# =============================================================================
# The package side's own least eigenvalue
# =============================================================================

# DirectEigen on the package side (`_packageEigen`, `_packageLowerBound`)
# by the search on merged points, with the caller's tolerance; the
# package's own where the points do not take the quadratic, and where it has
# no factor group (then DirectEigen reads its factorized pointwise part, and
# there is no bordered system). This is what the option of DirectEigen that
# W30 builds would do, and nothing of the Davidson methods.
function Quadratics._checkedDefiniteCheck(
        q::Quadratic{T}, method::DirectEigen, warmStart, rng::AbstractRNG,
        workspace::Workspace, systems::Nothing; given::Quadratic = q,
        wall = nothing, others...
        )::Quadratics.EigenResult where {T<:Quadratics._FaerTypes}
    options = _OPTIONS[]
    if options !== nothing && options.eigen && given.rules === nothing &&
       given.lowRank !== nothing && wall === nothing
        result = mergedEigen(given; method, options.amplification,
                             options.escalate, options.eliminated)
        result isa Symbol || return result
    end
    return invoke(Quadratics._checkedDefiniteCheck,
                  Tuple{Quadratic, Quadratics.EigenMethod, Any, AbstractRNG,
                        Workspace, Any},
                  q, method, warmStart, rng, workspace, systems;
                  given, wall, others...)
end

end
