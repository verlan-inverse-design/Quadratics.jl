# The least eigenvalue by a few merged points (docs/plans/plan.md, §5.12,
# W30), and its enclosure below the working precision (W31): prototypes on
# the package's own functions. The search is the package's
# (`_acceleratedSearch`, src/solve/direct/check.jl), and this file is its
# third caller: the structure at a shift σ is the merged solve's point at
# d − σ on the held factor of the columns, whose certified count is the
# search's count and whose solve is the search's solve.
#
# Comments marked MISFIT say where a function of the package did not serve
# as it is, and what is done here instead.
module MergedEigen

using LinearAlgebra, Random
using Quadratics: Quadratics, DirectEigen, EigenResult, Quadratic

# What the points of one call share. `quadratic`: the working quadratic
# (`_workingQuadratic`). `columns`: the setup of the columns' factor with
# the core, the force and the form (`_factoredColumns`), on which a shift is
# a point at d − σ; nothing where the points are made by `_mergedPoint` of
# the shifted quadratic (blocks apart, couplings, a wall's span, the dense
# solve). `held`: what the package keeps of the factor between those.
# `last`: the last point made. `dense`: the counts of the dense solve in the
# wide type, made when a count first asks. `reach`: how near a shift the
# last certificate decides an eigenvalue. `escalate`: whether a count that
# a point's own certificate leaves open goes to the dense solve.
# `eliminated`: whether it goes to the count by the diagonal first
# (`_eliminatedCount`), before the dense solve.
mutable struct _Points{TQ<:Quadratic}
    const quadratic::TQ
    const columns::Union{Nothing, NamedTuple}
    const held::Quadratics._HeldFactor
    const wall::Any
    const amplification::Float64
    const escalate::Bool
    const eliminated::Bool
    last::Any
    dense::Any
    reach::Float64
    made::Int            # points made
    grams::Int           # Gram matrices over the rows that they took
    denseCounts::Int     # counts taken again in the wide type
    eliminations::Int    # counts taken by the diagonal first
    open::Int            # counts that no certificate decided
    raised::Int          # the most rows raised at a point
    declined::Vector{Pair{Float64, Symbol}}    # shifts without a point
end

# =============================================================================
# The least eigenvalue (W30)
# =============================================================================

# The least eigenvalue of A (on the equalities' directions) with a unit
# eigenvector, as DirectEigen returns them (`EigenResult`; `details.merged`
# says what the points took), or why the merged points do not take the
# quadratic: :eltype, :rules, :range, :uncertified (no count is certified,
# however far below the spectrum), or what `_columnFactor` says.
#   method: DirectEigen's tolerance, most counts and inverse iterations;
#   wall: the wall's span (a vector or n × K), eliminated at every point;
#   reach: whether the resolution of the search is no finer than what the
#     certificates resolve (false: DirectEigen's own, whatever n);
#   escalate: whether an open count goes to the dense solve in the wide
#     type (up to `_DENSE_ROWS` free rows);
#   eliminated: whether an open count goes to the count that eliminates the
#     rows through their diagonal first, in the wide type, at any number of
#     rows (`_eliminatedCount`: the remedy that README.md measures).
function mergedEigen(q::Quadratic{T}; method::DirectEigen = DirectEigen(T),
                     wall = nothing, amplification::Real = 16,
                     rng::AbstractRNG = Xoshiro(0), reach::Bool = true,
                     escalate::Bool = true, eliminated::Bool = false
                     )::Union{Symbol, EigenResult} where {T}
    # (What `_mergedCheck` declines, by name. MISFIT: with rule parts no
    # point certifies a count, so that there is nothing to search on.)
    T <: Quadratics._FaerTypes || return :eltype
    q.rules === nothing || return :rules
    Quadratics._rangeExponent(q) === nothing || return :range
    Quadratics._checkFinite(Quadratics._pointwiseNorm(q))
    Quadratics._directionCount(q) > 0 || throw(ArgumentError(
        "the equalities leave no direction: A on S has no eigenvalue"))
    working = Quadratics._workingQuadratic(q)
    points = _pointsOf(working, wall, amplification, escalate; eliminated)
    points isa Symbol && return points
    RealT = real(eltype(working))
    dMax = RealT(Quadratics._windowScale(working))
    normA = RealT(Quadratics.normBound(working))
    tolerance = RealT(method.tolerance)
    # DirectEigen's resolution, and no finer than the last certificate
    # resolves. MISFIT: `_acceleratedSearch` takes the resolution as a
    # function of the shift alone, which suits the bordered systems' counts,
    # certified after the fact; the merged counts' interval is a priori and
    # grows with n, and a bracket asked to close further is bisected on open
    # counts to the end (`reach = false` measures that).
    finest(x...)::RealT = tolerance * max(maximum(abs, x), dMax)
    # (Where the dense solve stands behind them, only once it too has left a
    # count open, which it does where ‖A‖ is beyond 10¹⁴ of the diagonal: it
    # rounds at ε_w‖A‖, and the factored form each part at its own size.)
    resolution(x...)::RealT =
        reach && (!(_takesDense(points) || eliminated) || points.open > 0) ?
        max(finest(x...), RealT(points.reach)) : finest(x...)
    taken = Dict{RealT, Quadratics._Count}()
    function structureAt(σ)::Tuple
        point = _pointAt!(points, σ)
        count = taken[σ] = _countAt!(points, point, σ)
        point isa Symbol && return count, nothing
        return count, _solverAt(points, point, σ)
    end
    countAt(σ)::Quadratics._Count =
        get!(() -> _countAt!(points, _pointAt!(points, σ), σ), taken, σ)

    lo, hi, known = _bracket(working, normA)
    step(x)::RealT = max(resolution(x), floatmin(RealT))
    # A count that says nothing below ‖A‖'s bound says nothing anywhere: no
    # certificate, and `_widen` would go on to the end of the range.
    if !Quadratics._noneBelow(countAt(lo))
        far = -(1 + sqrt(eps(RealT))) * max(normA, dMax) - dMax
        Quadratics._noneBelow(countAt(far)) || return :uncertified
    end
    lo = Quadratics._widen(lo, -step(lo),
                           σ -> !Quadratics._noneBelow(countAt(σ)))
    # MISFIT: with no entry of d − σ positive there is no point
    # (:unsupported), and further up there is none either: an end that is not
    # known by the parts cannot be widened there.
    if !known
        Quadratics._someBelow(countAt(hi)) || _supports(points, hi) ||
            return :unsupported
        hi = Quadratics._widen(hi, step(hi),
                               σ -> !Quadratics._someBelow(countAt(σ)))
    end
    ends = points.made
    w = _start(working, wall, rng)
    lo, hi, counts, w, settled = Quadratics._acceleratedSearch(
        RealT, structureAt, countAt, resolution, lo, hi, w,
        method.maxBisections)
    λ = (lo + hi) / 2
    negativeCount = lo >= 0 ? 0 :
                    Quadratics._negativeCount(countAt(zero(RealT)), lo)
    # The eigenvector by the package's ladder of inverse iterations just
    # below the bracket, each shift's solve a merged point's.
    projector = Quadratics._equalityProjector(working)
    function solverAt(σ)::Union{Nothing, Function}
        point = _pointAt!(points, σ)
        return point isa Symbol ? nothing : _solverAt(points, point, σ)
    end
    w, residual, products = Quadratics._ladderIteration(
        working, method, dMax, normA, λ, lo, hi, w, projector; solverAt,
        product = v -> Quadratics.applyA(working, v))
    merged = (; points = points.made, ends, grams = points.grams,
              denseCounts = points.denseCounts,
              eliminations = points.eliminations, open = points.open,
              raised = points.raised, reach = points.reach,
              resolved = hi - lo <= finest(lo, hi),
              declined = points.declined,
              one = _largestOne(taken))
    details = projector === nothing ? (; merged) :
              (; merged, equalityError = Quadratics._equalityError(
                  reshape(w, :, 1), projector, false))
    return EigenResult(λ, w, residual, settled ? :converged : :maxIterations,
                       counts, products, negativeCount,
                       Quadratics._pointwiseError(
                           points.last, Quadratics._setupFactorizationError),
                       Quadratics._factorColumns(points.last, working),
                       (lo, hi), details, points.denseCounts)
end

# The largest shift whose certified count was exactly one (nothing where no
# count was): the enclosure's margin, at no point more.
function _largestOne(taken::Dict)::Union{Nothing, Real}
    ones = [σ for (σ, c) in taken if c.low == c.high == 1]
    return isempty(ones) ? nothing : maximum(ones)
end

# =============================================================================
# The enclosure below the working precision (W31)
# =============================================================================

# An interval that holds the least eigenvalue of A as stored (on the
# equalities' directions), from a unit vector w near its eigenvector, by
# Kato and Temple: θ − ρ²/(β − θ) ≤ λ_min ≤ θ, with θ = wᴴAw, ρ = ‖r‖ and
# r = Aw − θw projected, all in the wide type, and β a shift below which a
# certified count finds exactly one eigenvalue; widened by the bound of
# θ's rounding. From a block W of K columns, whose span is near that of the
# K least eigenvectors, the same with a count of exactly K and the
# Rayleigh–Ritz values θ₁ ≤ … ≤ θ_K of an orthonormal basis V of the span:
#
#     θ₁ − ρ²/(β − θ_K) ≤ λ_min ≤ θ₁,   ρ = ‖AV − V(VᴴAV)‖_F,
#
# from Lehmann's bound: with G = β − VᴴAV ≻ 0, β − λ_min is at most the
# largest eigenvalue of G + G^(-1/2)rᴴrG^(-1/2), so at most
# ‖G‖ + ‖r‖²‖G⁻¹‖. Where no margin has a count of one, a block of as many
# columns as the least count found takes w's place, once (`_blockNear`).
#   one: a shift below which one eigenvalue is known to lie (a search's,
#     `details.merged.one`), or nothing.
# Returns (; lo, hi, θ, ρ, β, columns, allowance, tries, misses, status):
# the counts taken for β and how many of them did not find `columns`
# eigenvalues; status :enclosed, or :open (λ_min ≤ hi stands alone) where
# no margin served.
function enclosure(q::Quadratic{T}, w::AbstractVecOrMat; one = nothing,
                   amplification::Real = 16)::NamedTuple where {T}
    working = Quadratics._workingQuadratic(q)
    RealT = real(eltype(working))
    ritz = _ritz(working, w)
    points = _pointsOf(working, nothing, amplification, true)
    β = one !== nothing && one > last(ritz.θ) ? RealT(one) : nothing
    points isa Symbol && return _enclosed(ritz, β, 0, 0)
    # Down the package's ladder of gaps from a quarter of the scale, to the
    # first margin that holds as many eigenvalues as there are columns, or
    # that is no wider than the one at hand.
    K, tries, misses = length(ritz.θ), 0, 0
    least = nothing                  # the least count above K, and its shift
    scale = Quadratics._windowScale(working)
    gap = Quadratics._GAP_LADDER.widest * scale
    while gap > eps(RealT) * scale
        σ = RealT(last(ritz.θ)) + RealT(gap)
        β !== nothing && σ <= β && break
        count = _countAt!(points, _pointAt!(points, σ), σ)
        tries += 1
        if Quadratics._isCertain(count)
            count.low == K && (β = σ; break)
            count.low > K && (least === nothing || count.low < last(least)) &&
                (least = (σ, count.low))
        end
        misses += 1
        gap *= Quadratics._GAP_LADDER.step
    end
    (β === nothing && K == 1 && least !== nothing &&
     last(least) <= _MOST_CLUSTERED) || return _enclosed(ritz, β, tries,
                                                         misses)
    σ, K = least
    W = _blockNear(points, RealT(first(ritz.θ)), w, K)
    W === nothing && return _enclosed(ritz, nothing, tries, misses)
    ritz = _ritz(working, W)
    return _enclosed(ritz, σ > last(ritz.θ) ? σ : nothing, tries, misses)
end

# The most columns of a block that takes a cluster (`enclosure`).
const _MOST_CLUSTERED = 8

# The Rayleigh–Ritz values of A on the span of w's columns, the residual's
# norm off that span and a bound of the values' rounding, from the stored
# parts in the wide type, on the equalities' directions. MISFIT:
# `_storedErrors`, which W31 names, returns a solution's errors split into
# the rows' part and the columns' forces, for the point's own solve; θ and
# ‖r‖ want r itself. The package's span of w's columns has them
# (`_wallSpan`, `_wallParts`: VᴴAV and r = P⊥AV of the quadratic as given)
# with their rounding by the terms that A's products are summed of
# (`_termsRounding`); it is the host's.
function _ritz(q::Quadratic{T}, w::AbstractVecOrMat)::NamedTuple where {T}
    span = Quadratics._wallSpan(q, reshape(w, size(w, 1), :), nothing;
                                normA = Quadratics.normBound(q), gram = false)
    return Quadratics._extended(real(T)) do
        V = first(Quadratics.columnQR(span.basis))
        parts = Quadratics._wallParts(span, V, 0; eigen = false)
        θ = Quadratics.hermitianEigenvalues(Quadratics.JuliaBackend(),
                                            parts.S)
        unit = 8 * (q.n + size(span.complement.gram, 1) + 10) *
               eps(real(eltype(V)))
        (; θ = sort(θ), ρ = sqrt(parts.ρ²),
         allowance = Quadratics._termsRounding(span.host, V, unit))
    end
end

# The enclosure from the Rayleigh–Ritz values and the margin β (nothing
# where there is none). (r's own rounding is within the allowance.)
function _enclosed(ritz::NamedTuple, β, tries::Int, misses::Int)::NamedTuple
    (; θ, ρ, allowance) = ritz
    hi = first(θ) + allowance
    gap = β === nothing ? nothing : β - (last(θ) + allowance)
    enclosed = gap !== nothing && gap > 0
    lo = enclosed ? first(θ) - allowance - (ρ + allowance)^2 / gap :
         oftype(hi, -Inf)
    return (; lo, hi, θ = first(θ), ρ, β, columns = length(θ), allowance,
            tries, misses, status = enclosed ? :enclosed : :open)
end

# A block of K columns near the span of the K least eigenvectors: w with
# random columns, after inverse iteration (DirectEigen's three steps) at
# the point four roundings of the scale below θ; nothing without a point
# there.
function _blockNear(points::_Points, θ::Real, w::AbstractVector, K::Int
                    )::Union{Nothing, AbstractMatrix}
    q = points.quadratic
    T = eltype(q)
    σ = θ - 4 * eps(real(T)) * Quadratics._windowScale(q)
    point = _pointAt!(points, σ)
    point isa Symbol && return nothing
    solve = _solverAt(points, point, σ)
    W = hcat(w, Quadratics._randomBlock(Xoshiro(0), Quadratics._prototype(q),
                                        T, q.n, K - 1))
    for _ in 1:DirectEigen(T).inverseIterations
        W = Quadratics._orthonormalColumns(solve(W))
        (W === nothing || size(W, 2) < K || !all(isfinite, W)) &&
            return nothing
    end
    return W
end

# =============================================================================
# The points at the shifts
# =============================================================================

# What the points of a quadratic share, or why there are none.
function _pointsOf(q::Quadratic, wall, amplification::Real, escalate::Bool;
                   eliminated::Bool = false)::Union{Symbol, _Points}
    held = Quadratics._HeldFactor()
    columns = _factoredColumns(q, held, wall)
    columns isa Symbol && return columns
    return _Points{typeof(q)}(q, columns, held, wall, Float64(amplification),
                              escalate, eliminated, nothing, nothing, 0.0,
                              0, 0, 0, 0, 0, 0,
                              Pair{Float64, Symbol}[])
end

# The columns' factor with the core, the force and the form, as
# `_mergedPoint` makes them, where a shift is a point at d − σ on them; or
# nothing where it is not (blocks apart, couplings, a wall's span, a
# subspace so small that the dense solve takes it first); or why there is
# no factor. MISFIT: `_mergedPoint` makes these and the point at d in one,
# and gives no point (:unsupported, :dense) where d itself has none, though
# d − σ below the spectrum has one: an indefinite A with no positive entry.
function _factoredColumns(q::Quadratic{T}, held::Quadratics._HeldFactor, wall
                          )::Union{Nothing, Symbol, NamedTuple} where {T}
    free = Quadratics._directionCount(q)
    (wall === nothing && q.couplings === nothing &&
     length(Quadratics._solveComponents(q)) == 1 &&
     !(free <= Quadratics._DENSE_FIRST &&
       free <= Quadratics._storedColumns(q))) || return nothing
    form, single = Quadratics._basisForm(q, held)
    setup = Quadratics._columnFactor(held, form, single)
    setup isa Symbol && return setup
    W, f = Quadratics._factorCore(form, setup, T)
    return (; setup, W, f, form, d = Quadratics._rowsDiagonal(q),
            weight = Ref{Union{Nothing, Float64}}(nothing))
end

# The point of A − σ, or why there is none. MISFIT: `_shiftedCount` makes
# this point for its count alone and drops it, and makes none with
# couplings; and it takes half the rows raised for the most
# (`_factoredPoint`'s default), where `_mergedPoint` goes on to all: at 10⁵
# rows either is a dense system of more than memory holds.
function _pointAt!(points::_Points, σ::Real)::Any
    (; quadratic, columns, amplification) = points
    if columns === nothing
        point = Base.inferencebarrier(Quadratics._mergedPoint)(
            Quadratics._shiftedBy(quadratic, σ); points.held, points.wall,
            amplification)
    else
        (; setup, W, f, form, d) = columns
        shifted = d .- eltype(d)(σ)
        point = Quadratics._factoredPoint(
            setup, shifted, W, f; amplification, from = points.last, form,
            most = min(quadratic.n, _MOST_RAISED))
    end
    if point isa Symbol
        push!(points.declined, Float64(σ) => point)
        return point
    end
    points.last = point
    points.made += 1
    points.grams += point.done.grams
    points.raised = max(points.raised, point.done.raised)
    return point
end

# The most rows that a shift's point raises (:dense beyond): their system
# is dense in the wide type, some seconds at this many.
const _MOST_RAISED = 1024

# The certified count of A's eigenvalues below σ from the point there
# (`_Count`): what the parts say, the point's own certificate, and where
# that leaves it open the dense solve's in the wide type.
function _countAt!(points::_Points, point, σ::Real)::Quadratics._Count
    count = point isa Symbol ? nothing :
            points.columns === nothing ? _generalCount(points, point, σ) :
            _factoredCount!(points, point)
    for further in (_eliminatedCount!, _denseCount!)
        count !== nothing && Quadratics._isCertain(count) && break
        wide = further(points, σ)
        # (Each holds the count: so does what they share.)
        wide === nothing || (count = count === nothing ? wide :
                             Quadratics._Count(wide.value,
                                               max(count.low, wide.low),
                                               min(count.high, wide.high)))
    end
    count === nothing &&
        (count = Quadratics._Count(
             0, 0, Quadratics._directionCount(points.quadratic)))
    Quadratics._isCertain(count) || (points.open += 1)
    return count
end

# The count of a point at d − σ, as `_shiftedCount` takes it from the point
# that it makes, and none below zero where the shifted parts say so
# (`_definiteFloor`). The certificate's interval c is a change of the
# quadratic scaled by D̂: as a change of the eigenvalue of a unit vector y
# it is c·yᴴD̂y (`_solverAt` completes it).
function _factoredCount!(points::_Points, point
                         )::Union{Nothing, Quadratics._Count}
    Quadratics._definiteFloor(point, points.quadratic) === nothing ||
        return Quadratics._Count(0)
    RealT = eltype(point.d)
    rounding = Quadratics._unitRoundoff(RealT) * (1 + 1e-6) *
               Float64(maximum(abs.(point.d) ./ point.d̂))
    model = Quadratics._countModel(point; extra = rounding)
    model === nothing && return nothing
    points.reach = _REACH * model.c * _weight(points, point)
    return Quadratics._modelCount(model, 0)
end

# The count of a point of the shifted quadratic, below zero, for the
# quadratic as given: its counts below zero less and more than the shifted
# diagonal's rounding. MISFIT: `_pointCounter` certifies for the quadratic
# it is given, here the one whose diagonal d − σ was rounded; and a span
# point's counter at q itself does not serve in place of a point at each
# shift: its gaps are certified by the inner point's model alone
# (`escalate = false`), which says nothing of a shift far from zero.
function _generalCount(points::_Points, point, σ::Real)::Quadratics._Count
    shifted = Quadratics._shiftedBy(points.quadratic, σ)
    RealT = real(eltype(shifted))
    by = RealT((1 + 1e-6) * Quadratics._unitRoundoff(RealT) *
               maximum(abs, Quadratics._rowsDiagonal(shifted)))
    counted = Quadratics._pointCounter(point, shifted; points.amplification)
    low, high = counted(-by).low, counted(by).high
    return Quadratics._Count(low, low, max(low, high))
end

# The count below σ by the dense solve in the wide type, for a subspace of
# at most `_DENSE_ROWS` directions; nothing beyond. MISFIT: this step is a
# closure inside `_pointCounter`, out of a caller's reach.
function _denseCount!(points::_Points, σ::Real
                      )::Union{Nothing, Quadratics._Count}
    _takesDense(points) || return nothing
    q = points.quadratic
    if points.dense === nothing
        host = Quadratics._isOnDevice(q) ?
               Quadratics._movedTo(eltype(q)[], q) : q
        made = Quadratics._densePoint(host; conditioned = false)
        made === nothing && return nothing
        points.dense = Quadratics._pointCounter(made, host)
    end
    points.denseCounts += 1
    return points.dense(σ)
end

# The count below σ with every row eliminated through its own entry of the
# diagonal first, D and the columns never added: with S the rows whose entry
# is σ itself, U the m factor columns, C their cores, F the p equalities'
# columns, δ = d − σ (exact in the wide type) and B = [U F],
#
#     #{λ < σ} = #{i ∉ S: δᵢ < 0} + i₋(K) − m − p,
#
#         [ C  −I  0     0    ]
#     K = [ −I               ] ,   G = B_S̄ᴴ diag(1/δ_S̄)B_S̄
#         [ 0    −G     B_Sᴴ ]
#         [ 0           0    ]
#
# (Haynsworth, as `exactCounts` of references.jl has it; C stays as it is
# stored and may be singular). G alone is rounded: one weighted Gram matrix
# over the rows in the wide type, entry by entry within γ of its terms'
# magnitudes, and the count is the package's certified one of every matrix
# within that (`_countWithin`). MISFIT: the package's own form of this is
# `_borderedSystem` with `_Formation` and its bound, which read the
# compression, Λ's inverse and a small set by a threshold.
function _eliminatedCount!(points::_Points, σ::Real
                           )::Union{Nothing, Quadratics._Count}
    q = points.quadratic
    (points.eliminated && q.couplings === nothing) || return nothing
    T = eltype(q)
    TW = Quadratics._extendedType(T)
    n, groups = q.n, something(q.lowRank, ())
    cores = [TW.(Array(g.C)) for g in groups if !g.hard]
    m = sum(C -> size(C, 1), cores; init = 0)
    B = zeros(T, n, sum(g -> size(g.U, 2), groups; init = 0))
    at = 0
    for g in [filter(g -> !g.hard, collect(groups));
              filter(g -> g.hard, collect(groups))]
        rows = Quadratics._supportRows(collect(1:n), q.layout, g.support)
        B[rows, at+1:at+size(g.U, 2)] .= Array(g.U)
        at += size(g.U, 2)
    end
    δ = real(TW).(Quadratics._hostDiagonal(q)) .- real(TW)(σ)
    S, rest = findall(iszero, δ), findall(!iszero, δ)
    k, s, uw = size(B, 2), length(S), Quadratics._boundRoundoff(TW)
    G = Quadratics._wideTimes(Matrix(B[rest, :]'), B[rest, :] ./ δ[rest])
    absB = Quadratics._magnitudes(B[rest, :])
    sizes = Quadratics.multiply(absB', absB ./ abs.(Float64.(δ[rest])))
    K, E = zeros(TW, m + k + s, m + k + s), zeros(m + k + s, m + k + s)
    K[1:m, 1:m] .= Quadratics._blockDiagonal(TW, cores)
    ys, xs = m+1:m+k, m+k+1:m+k+s
    for a in 1:m
        K[a, m+a] = K[m+a, a] = -1
    end
    K[ys, ys] .= .-(G .+ G') ./ 2
    K[ys, xs] .= B[S, :]'
    K[xs, ys] .= B[S, :]
    # (The sum's length, the quotient, the products and a complex one's.)
    E[ys, ys] .= (1 + 1e-6) * Quadratics._γ(n + 10, uw) .* sizes
    # Scaled by powers of two, which round nothing.
    e = ones(m + k + s)
    for a in 1:k
        top = max(sizes[a, a], floatmin(Float64))
        e[m+a] = exp2(-round(log2(top) / 2))
        a <= m && (e[a] = inv(e[m+a]))
        a <= m && !iszero(K[a, a]) &&
            (e[a] = min(e[a], exp2(-round(log2(abs(Float64(real(K[a, a]))))
                                          / 2))))
    end
    counted = Quadratics._countWithin(
        real(TW).(e) .* K .* transpose(real(TW).(e)),
        z -> e .* Quadratics.multiply(E, e .* z))
    points.eliminations += 1
    offset, free = count(<(0), δ[rest]) - k, Quadratics._directionCount(q)
    return Quadratics._Count(clamp.((counted.value, counted.low, counted.high)
                                    .+ offset, 0, free)...)
end

_takesDense(points::_Points)::Bool =
    points.escalate &&
    Quadratics._directionCount(points.quadratic) <= Quadratics._DENSE_ROWS

# Whether d − σ has a positive entry, which a point is factored about.
_supports(points::_Points, σ::Real)::Bool =
    maximum(Quadratics._rowsDiagonal(points.quadratic)) > σ

# The solve w ↦ (A − σ)⁻¹w of a point there, for a unit column w, without
# rounds: inverse iteration wants the direction. MISFIT: with `rounds` the
# point's solve would take the errors of the quadratic that it is handed,
# which has to be the shifted one.
function _solverAt(points::_Points, point, σ::Real)::Function
    quadratic = points.columns === nothing ?
                Quadratics._shiftedBy(points.quadratic, σ) : points.quadratic
    function solve(w::AbstractMatrix)::AbstractMatrix
        y = first(Quadratics._pointSolve(point, quadratic, w))
        points.columns === nothing || _weigh!(points, point, y)
        return y
    end
    return solve
end

# How far beside an eigenvalue the search counts, in what the certificate
# leaves undecided there: 0.45 of the resolution (`_acceleratedSearch`) is
# then 1.125 times it.
const _REACH = 2.5

# yᴴD̂y / ‖y‖² for the last solution y, which turns the certificate's
# interval into one of the eigenvalue; the least of D̂'s entries before
# there is a solution (the sharpest that it may be).
_weight(points::_Points, point)::Float64 =
    points.columns.weight[] === nothing ? Float64(minimum(point.d̂)) :
    points.columns.weight[]
function _weigh!(points::_Points, point, y::AbstractMatrix)::Nothing
    size(y, 2) == 1 || return nothing             # (a block's: `_blockNear`)
    lengths = sum(abs2, y)
    (isfinite(lengths) && lengths > 0) || return nothing
    before = _weight(points, point)
    after = Float64(sum(point.d̂ .* abs2.(vec(y))) / lengths)
    points.columns.weight[] = after
    points.reach *= after / before
    return nothing
end

# =============================================================================
# The search's ends and start
# =============================================================================

# A bracket of the least eigenvalue to start from, and whether its upper
# end is known by the parts, without a count. MISFIT: `_bracket` reads the
# bordered systems' compression; `_borderBracket` reads the quadratic and
# ‖A‖'s bound alone and serves (where there is a group: it does not ask),
# but without interlacing. With p₊ positive eigenvalues of the cores and p
# equalities, λ_min is at most the diagonal's (p₊ + p + 1)-th least entry,
# as `_bracket` has it: no shift in the bracket has more than p₊ + p entries
# of the diagonal below it, and that end, an entry as it is stored, takes no
# count, where a constant diagonal has no point.
function _bracket(q::Quadratic, normA::Real)::Tuple{Real, Real, Bool}
    d = Quadratics._rowsDiagonal(q)
    lo, hi = q.lowRank === nothing ?
             (first(Quadratics._pointwiseBounds(q)), minimum(d)) :
             Quadratics._borderBracket(q, (; normA))
    q.couplings === nothing || return lo, hi, false
    above = sum(something(q.lowRank, ()); init = 0) do g
        g.hard ? size(g.U, 2) :
        count(>(0), Quadratics.hermitianEigenvalues(Array(g.C)))
    end
    above < q.n || return lo, hi, false
    entry = Quadratics._kthSmallest(d, above + 1)
    # (With equalities a coordinate vector is no direction of S, and the
    # interlacing bound alone holds.)
    held = Quadratics._equalityProjector(q) !== nothing
    return held || entry <= hi ? (lo, entry, true) : (lo, hi, false)
end

# A unit column to start from, on the equalities' directions to rounding:
# random, or along the wall's columns where a caller names them.
function _start(q::Quadratic{T}, wall, rng::AbstractRNG
                )::AbstractMatrix where {T}
    like = Quadratics._prototype(q)
    w = wall === nothing ? Quadratics._randomBlock(rng, like, T, q.n, 1) :
        sum(T.(reshape(wall, q.n, :)); dims = 2)
    Quadratics._ontoEqualities!(w, Quadratics._equalityProjector(q), false)
    return w ./ norm(w)
end

end
