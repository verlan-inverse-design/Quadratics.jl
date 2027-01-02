# The least eigenvalue by merged points (developer notes §6, "The least
# eigenvalue by merged points"), for a DirectEigen with `merged`, and its
# enclosure below the working precision.

# DirectEigen's result by the search on merged points: the least eigenvalue
# of A, as given, on the equalities' directions, with a unit eigenvector.
# The search is the direct methods' (`_acceleratedSearch`): its structure at
# a shift σ is the merged solve's point at d − σ on the columns' held
# factor, whose certified count is the search's count and whose solve is the
# search's step; the eigenvector is the direct methods' ladder's
# (`_ladderIteration`), by the same points. A count that a point's
# certificate leaves open is taken again in the wide type (`_countAt!`).
# `details.merged` says what the points took.
#
# `kept` is nothing here (a kept solve's point is at σ = 0, and
# `_setupCheckStart` hands none); `wall`, `plan` and `held` are as for
# InertiaCount's check, and `rng` draws the start, last of all, so that a
# check which is declined leaves it as it was.
#
# Nothing where the merged points do not serve, for the bordered systems to
# take the check: what InertiaCount's check declines (an element type
# beyond the machine's floats, rule parts, a block plan's chunks, a
# quadratic beyond the direct methods' range, equalities over parts that
# would be apart without them, beyond a size); no factor columns, or a
# diagonal of zeros with nothing beside the columns, which the direct
# methods read off without a search; A = 0, and equalities that leave no
# direction, which they refuse; columns that have no factor; and a
# quadratic none of whose counts is certified, however far below the
# spectrum (couplings beyond the dense solve's rows).
function _mergedCheck(method::DirectEigen, q::Quadratic,
                      kept::Nothing = nothing; wall = nothing,
                      plan::Union{Nothing, BlockPlan} = nothing,
                      held::Union{Nothing, _HeldFactor} = nothing,
                      rng::AbstractRNG = Xoshiro(0)
                      )::Union{Nothing, EigenResult}
    (eltype(q) <: _FaerTypes && q.n >= 1 && q.rules === nothing) ||
        return nothing
    (plan === nothing || !_isChunked(plan)) || return nothing
    _rangeExponent(q) === nothing || return nothing
    _checkFinite(_pointwiseNorm(q))
    working = _workingQuadratic(q)
    _searchesColumns(working) || return nothing
    _checkSpan(q, wall)
    # (The columns' factor is of a type known when it is made: the search is
    # compiled for the points that arrive.)
    points = Base.inferencebarrier(_eigenPoints)(working, method, wall, held)
    points === nothing && return nothing
    return Base.inferencebarrier(_mergedSearch)(method, points, rng)
end

# The search of `_mergedCheck` on its points; nothing where no count is
# certified, or where the bracket has no upper end.
function _mergedSearch(method::DirectEigen, points::_EigenPoints,
                       rng::AbstractRNG)::Union{Nothing, EigenResult}
    q = points.quadratic
    RealT = real(eltype(q))
    dMax, normA = _windowScale(q), RealT(normBound(q))
    tolerance = RealT(method.tolerance)
    # DirectEigen's resolution; and once a count has stayed open, no finer
    # than the last point's certificate resolves (`_reach`), where further
    # counts would be open too.
    finest(x...)::RealT = tolerance * max(maximum(abs, x), dMax)
    resolution(x...)::RealT =
        points.open == 0 ? finest(x...) :
        max(finest(x...), RealT(_reach(points)))
    taken = Dict{RealT, _Count}()
    function structureAt(σ)::Tuple
        point = _pointAt!(points, σ)
        count = taken[σ] = _countAt!(points, point, σ)
        return count, point isa Symbol ? nothing : _solverAt(points, point, σ)
    end
    countAt(σ)::_Count =
        get!(() -> _countAt!(points, _pointAt!(points, σ), σ), taken, σ)

    # The bracket, its ends moved until counts certify them. A count that is
    # open below −‖A‖ is open everywhere, and there is no search; nor is
    # there a point to start the ladder from where none is made down there.
    lo, hi, known = _eigenBracket(q, normA)
    step(x)::RealT = max(finest(x), floatmin(RealT))
    # (What a point's making declines by the quadratic's structure, it
    # declines at every shift: equalities over parts that would be apart
    # without them, `_heldApart`. The check is the bordered systems' then,
    # before a count of the whole is taken in the wide type.)
    lowest = _pointAt!(points, lo)
    lowest === :parts && return nothing
    taken[lo] = _countAt!(points, lowest, lo)
    if !_noneBelow(countAt(lo))
        far = -(1 + sqrt(eps(RealT))) * max(normA, dMax) - dMax
        _noneBelow(countAt(far)) || return nothing
    end
    points.last === nothing && return nothing
    lo = _widen(lo, -step(lo), σ -> !_noneBelow(countAt(σ)))
    if !known
        # (No point is made where no entry of d − σ is positive, nor further
        # up: an upper end that is open there cannot be moved.)
        _someBelow(countAt(hi)) || maximum(_rowsDiagonal(q)) > hi ||
            return nothing
        hi = _widen(hi, step(hi), σ -> !_someBelow(countAt(σ)))
    end

    lo, hi, counts, w, settled = _acceleratedSearch(
        RealT, structureAt, countAt, resolution, lo, hi,
        _eigenStart(q, points.wall, rng), method.maxBisections)
    λ = (lo + hi) / 2
    negativeCount = lo >= 0 ? 0 : _negativeCount(countAt(zero(RealT)), lo)
    projector = _equalityProjector(q)
    function solverAt(σ)::Union{Nothing, Function}
        point = _pointAt!(points, σ)
        return point isa Symbol ? nothing : _solverAt(points, point, σ)
    end
    w, residual, products = _ladderIteration(
        q, method, dMax, normA, λ, lo, hi, w, projector; solverAt,
        product = v -> applyA(q, v))
    # (`one`: the largest shift below which a count found exactly one
    # eigenvalue, the margin that `_enclosure` asks for.)
    single = [σ for (σ, count) in taken if count.low == count.high == 1]
    merged = (; points = points.made, points.grams, points.eliminations,
              points.denseCounts, points.open, points.raised,
              points.declined, reach = _reach(points),
              resolved = hi - lo <= finest(lo, hi),
              one = isempty(single) ? nothing : maximum(single))
    details = projector === nothing ? (; merged) :
              (; merged, equalityError = _equalityError(
                  reshape(w, :, 1), projector, false))
    return EigenResult(λ, w, residual, settled ? :converged : :maxIterations,
                       counts, products, negativeCount,
                       _pointwiseError(points.last, _setupFactorizationError),
                       _factorColumns(points.last, q), (lo, hi), details,
                       points.eliminations + points.denseCounts)
end

# =============================================================================
# The enclosure below the working precision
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
# On the host. Returns (; lo, hi, θ, ρ, β, columns, allowance, tries,
# misses, status): the counts taken for β and how many of them did not find
# `columns` eigenvalues; status :enclosed, or :open (λ_min ≤ hi stands
# alone) where no margin served, as where the merged points do not take the
# quadratic.
function _enclosure(q::Quadratic{T}, w::AbstractVecOrMat;
                    method::DirectEigen = DirectEigen(T; merged = true),
                    one::Union{Nothing, Real} = nothing
                    )::NamedTuple where {T}
    _isOnDevice(q) && (q = _movedTo(T[], q))
    q = _workingQuadratic(q)
    RealT = real(eltype(q))
    ritz = _ritzValues(q, _onHost(w))
    β = one !== nothing && one > last(ritz.θ) ? RealT(one) : nothing
    points = T <: _FaerTypes && q.rules === nothing ?
             _eigenPoints(q, method, nothing, nothing) : nothing
    points === nothing && return _enclosed(ritz, β, 0, 0)
    # Down the ladder of gaps from its widest, to the first margin that
    # holds as many eigenvalues as there are columns, or that is no wider
    # than the one at hand.
    K, tries, misses = length(ritz.θ), 0, 0
    least = nothing                  # the least count above K, and its shift
    scale = _windowScale(q)
    gap = _GAP_LADDER.widest * scale
    while gap > eps(RealT) * scale
        σ = RealT(last(ritz.θ)) + RealT(gap)
        β !== nothing && σ <= β && break
        count = _countAt!(points, _pointAt!(points, σ), σ)
        tries += 1
        if _isCertain(count)
            count.low == K && (β = σ; break)
            count.low > K && (least === nothing || count.low < last(least)) &&
                (least = (σ, count.low))
        end
        misses += 1
        gap *= _GAP_LADDER.step
    end
    (β === nothing && K == 1 && least !== nothing &&
     last(least) <= method.clusterColumns) ||
        return _enclosed(ritz, β, tries, misses)
    σ, K = least
    W = _blockNear(points, method, RealT(first(ritz.θ)), K)
    W === nothing && return _enclosed(ritz, nothing, tries, misses)
    ritz = _ritzValues(q, W)
    return _enclosed(ritz, σ > last(ritz.θ) ? σ : nothing, tries, misses)
end

# The Rayleigh–Ritz values of A on the span of w's columns, the residual's
# norm off that span and a bound of the values' rounding, from the stored
# parts in the wide type, on the equalities' directions: by the wall's span
# (`_wallSpan`, `_wallParts`: VᴴAV and r = P⊥AV), with the rounding by the
# terms that A's products are summed of (`_termsRounding`). Beside rule
# parts the span is in the working precision, which is all that a rule's
# products give (`_spanArithmetic`), and the rules' terms round at their
# norm's bound (`_rulesNormBound`).
function _ritzValues(q::Quadratic{T}, w::AbstractVecOrMat
                     )::NamedTuple where {T}
    span = _wallSpan(q, reshape(w, size(w, 1), :), nothing;
                     normA = normBound(q), gram = false)
    return _extended(real(T)) do
        V = first(columnQR(span.basis))
        parts = _wallParts(span, V, 0; eigen = false)
        θ = hermitianEigenvalues(JuliaBackend(), parts.S)
        # (One sum's rounding, as `_wallParts` has it.)
        unit = 8 * (q.n + size(span.complement.gram, 1) + 10) *
               eps(real(eltype(V)))
        rules = q.rules === nothing ? zero(unit) :
                unit * _rulesNormBound(q) * sum(abs2, V)
        (; θ = sort(θ), ρ = sqrt(parts.ρ²),
         allowance = _termsRounding(span.host, V, unit) + rules)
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

# A block of K columns near the span of the K least eigenvectors: random
# columns after the method's steps of inverse iteration at the point its
# tolerance below θ; nothing without a point there. (All of them drawn, and
# none the vector at hand: a search that started from the same generator's
# first column has that column's direction already, and beside it the
# column adds nothing.)
function _blockNear(points::_EigenPoints, method::DirectEigen, θ::Real,
                    K::Int)::Union{Nothing, AbstractMatrix}
    q = points.quadratic
    σ = θ - real(eltype(q))(method.tolerance) * _windowScale(q)
    point = _pointAt!(points, σ)
    point isa Symbol && return nothing
    solve = _solverAt(points, point, σ)
    W = _randomBlock(Xoshiro(0), _prototype(q), eltype(q), q.n, K)
    for _ in 1:max(method.inverseIterations, 1)
        W = _orthonormalColumns(solve(W))
        (W === nothing || size(W, 2) < K || !all(isfinite, W)) &&
            return nothing
    end
    return W
end

# =============================================================================
# The points at the shifts
# =============================================================================

# What the points of a working quadratic share, or nothing where its
# columns have no factor.
function _eigenPoints(q::Quadratic{T}, method::DirectEigen, wall,
                      held::Union{Nothing, _HeldFactor}
                      )::Union{Nothing, _EigenPoints} where {T}
    # (No bound on a row's amplification: a solve has to keep a row's
    # digits, a search wants a count and a direction, and the bound's raises
    # are dense over the rows; developer notes §6, *The limits*.)
    # (Its limits are the method's, but for the rows that a point made by
    # itself may raise, which stay the merged solve's own: `raisedRows` is
    # the limit of the points on one factor of the columns, `_pointAt!`.)
    counting = InertiaCount(T; merged = true, method.pointwise,
                            amplification = Inf, method.denseFirst,
                            method.denseRows, method.heldTerms,
                            method.heldEntries)
    # (The points of shifted quadratics keep the last one in what is held,
    # `_mergedPoint`: a caller's own is for its solves' points.)
    _sharesColumns(q, wall, _mergedLimits(counting)) ||
        return _EigenPoints(q, nothing, _HeldFactor(), wall, counting,
                            method)
    held = something(held, _HeldFactor())
    columns = _shiftColumns(q, held)
    columns === nothing && return nothing
    return _EigenPoints(q, columns, held, wall, counting, method)
end

# Whether a search is the way to the least eigenvalue: with factor columns
# or equalities beside a diagonal or couplings (the direct methods read it
# off a diagonal alone, and off the columns alone), a direction left, and
# A ≠ 0.
function _searchesColumns(q::Quadratic)::Bool
    q.lowRank === nothing && return false
    bare = q.couplings === nothing && all(iszero, _rowsDiagonal(q))
    return !(bare && !any(g -> g.hard, q.lowRank)) &&
           _directionCount(q) > 0 && !iszero(_windowScale(q))
end

# Whether the points at all shifts are on one factor of the columns, each
# at d − σ: not with a wall's span or couplings, for blocks that nothing
# joins, for a subspace so small that the dense solve takes it first, or
# for equalities over parts that would be apart without them, which a
# point's making declines (`_mergedPoint`, `_heldApart`), by the merged
# solve's `limits`.
function _sharesColumns(q::Quadratic, wall, limits::NamedTuple)::Bool
    free = _directionCount(q)
    return wall === nothing && q.couplings === nothing &&
           length(_solveComponents(q)) == 1 && !_heldApart(q, limits) &&
           !(free <= limits.denseFirst && free <= _storedColumns(q))
end

# The columns' factor with the core, the force, the form and the diagonal,
# as `_mergedPoint` makes them, without the point at d itself, which there
# may not be (an indefinite A with no positive entry); or nothing where the
# columns have no factor.
function _shiftColumns(q::Quadratic{T}, held::_HeldFactor
                       )::Union{Nothing, NamedTuple} where {T}
    form, single = _basisForm(q, held)
    setup = _columnFactor(held, form, single)
    setup isa Symbol && return nothing
    W, f = _factorCore(form, setup, T)
    return (; setup, W, f, form, d = _rowsDiagonal(q))
end

# The point of A − σ, or why there is none. (More rows raised than the
# merged solve's half where there are few, and fewer where there are many:
# the method's `raisedRows`.)
function _pointAt!(points::_EigenPoints, σ::Real)::Any
    (; quadratic, columns, held, wall, counting) = points
    (; amplification) = counting
    if columns === nothing
        point = Base.inferencebarrier(_mergedPoint)(
            _shiftedBy(quadratic, σ); held, wall, amplification,
            method = counting)
    else
        (; setup, W, f, form, d) = columns
        point = _factoredPoint(setup, d .- eltype(d)(σ), W, f; amplification,
                               from = points.last, form,
                               most = min(quadratic.n, points.raisedRows))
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

# The solve w ↦ (A − σ)⁻¹w of a point there, for a unit column w (a block's:
# `_blockNear`), without rounds: inverse iteration wants the direction. The
# solution of one column weighs the certificate's interval (`_reach`).
function _solverAt(points::_EigenPoints, point, σ::Real)::Function
    points.columns === nothing || return w -> _weighed!(
        points, point, first(_pointSolve(point, points.quadratic, w)))
    shifted = _shiftedBy(points.quadratic, σ)
    return w -> first(_pointSolve(point, shifted, w))
end
function _weighed!(points::_EigenPoints, point, y::AbstractMatrix
                   )::AbstractMatrix
    size(y, 2) == 1 || return y
    lengths = Float64(sum(abs2, y))
    (isfinite(lengths) && lengths > 0) || return y
    points.weight = Float64(sum(point.d̂ .* abs2.(vec(y)))) / lengths
    points.weighed = true
    return y
end

# How near a shift the last certificate decides an eigenvalue, with the
# margin of the method's `openReach`. A change of norm c of the quadratic
# scaled by D̂ is one of c·yᴴD̂y of a unit vector y's eigenvalue.
_reach(points::_EigenPoints)::Float64 =
    points.openReach * points.interval * points.weight

# =============================================================================
# The counts at the shifts
# =============================================================================

# The certified count of A's eigenvalues below σ from the point there
# (`_Count`): the point's own certificate, and while that leaves it open the
# count by the diagonal first and then the dense solve's, both in the wide
# type. Each holds the count, so that what they share does.
function _countAt!(points::_EigenPoints, point, σ::Real)::_Count
    count = _Count(0, 0, _directionCount(points.quadratic))
    counters = (points.columns === nothing ? _shiftedPointCount :
                                             _factoredCount!,
                _eliminatedCount!, _denseCount!)
    for counter in counters
        found = counter(points, point, σ)
        found === nothing && continue
        count = _boundedCount(found.value, max(count.low, found.low),
                              min(count.high, found.high))
        _isCertain(count) && return count
    end
    points.open += 1
    return count
end

# The count of a point at d − σ on the held factor, below zero: none where
# the shifted parts say so (`_definiteFloor`), else the certificate's, with
# the rounding of the shifted entries as `_shiftedCount` has it.
function _factoredCount!(points::_EigenPoints, point, ::Real
                         )::Union{Nothing, _Count}
    point isa Symbol && return nothing
    _definiteFloor(point, points.quadratic) === nothing || return _Count(0)
    rounding = _unitRoundoff(eltype(point.d)) * (1 + 1e-6) *
               Float64(maximum(abs.(point.d) ./ point.d̂))
    model = _countModel(point; extra = rounding)
    model === nothing && return nothing
    points.interval = model.c
    points.weighed || (points.weight = Float64(minimum(point.d̂)))
    return _modelCount(model, 0)
end

# The count of a point of the shifted quadratic, for the quadratic as
# given: its counts below zero less and more than the rounding of the
# shifted diagonal.
function _shiftedPointCount(points::_EigenPoints, point, σ::Real
                            )::Union{Nothing, _Count}
    point isa Symbol && return nothing
    shifted = _shiftedBy(points.quadratic, σ)
    RealT = real(eltype(shifted))
    by = RealT((1 + 1e-6) * _unitRoundoff(RealT) *
               maximum(abs, _rowsDiagonal(shifted)))
    counted = _pointCounter(point, shifted; points.counting.amplification,
                            limits = _mergedLimits(points.counting))
    low, high = counted(-by).low, counted(by).high
    return low <= high ? _Count(low, low, high) : nothing
end

# The count below σ with every row eliminated through its own entry of the
# diagonal first, D and the columns never added: with S the rows whose entry
# is σ itself, U the m factor columns, C their cores, F the p equalities'
# columns, δ = d − σ in the wide type and B = [U F],
#
#     #{λ < σ} = #{i ∉ S: δᵢ < 0} + i₋(K) − m − p,
#
#         [ C  −I  0     0    ]
#     K = [ −I               ] ,   G = B_S̄ᴴ diag(1/δ_S̄)B_S̄
#         [ 0    −G     B_Sᴴ ]
#         [ 0           0    ]
#
# (Haynsworth; C stays as it is stored and may be singular). G alone is
# rounded: one weighted Gram matrix over the rows in the wide type, entry by
# entry within γ of its terms' magnitudes, and the count is the certified
# one of every matrix within that (`_countWithin`). So it resolves relative
# to d_max, whatever ‖A‖. Nothing with couplings, or where a quotient leaves
# the numbers' range. On the host, for a quadratic on a device too: the
# columns come over once.
function _eliminatedCount!(points::_EigenPoints, point, σ::Real
                           )::Union{Nothing, _Count}
    q = points.quadratic
    q.couplings === nothing || return nothing
    points.stacked === nothing && (points.stacked = _stackedColumns(q))
    points.eliminations += 1
    count = _eliminatedCount(points.stacked, σ)
    count === nothing && return nothing
    free = _directionCount(q)
    return _boundedCount(count.value, clamp(count.low, 0, free),
                         clamp(count.high, 0, free))
end
function _eliminatedCount(stacked::NamedTuple, σ::Real
                          )::Union{Nothing, _Count}
    (; B, Bt, sizesB, C, d) = stacked
    TW = eltype(C)
    δ = d .- real(TW)(σ)
    # (A quotient by S's zeros is left out as a zero.)
    G = _wideTimes(Bt, ifelse.(iszero.(δ), zero(TW), B ./ δ))
    sizes = multiply(sizesB', ifelse.(iszero.(δ), 0.0,
                                      sizesB ./ abs.(Float64.(δ))))
    all(isfinite, G) && all(isfinite, sizes) || return nothing
    S = findall(iszero, δ)
    m, k, s = size(C, 1), size(B, 2), length(S)
    K, E = zeros(TW, m + k + s, m + k + s), zeros(m + k + s, m + k + s)
    ys, xs = m+1:m+k, m+k+1:m+k+s
    K[1:m, 1:m] .= C
    for a in 1:m
        K[a, m+a] = K[m+a, a] = -1
    end
    K[ys, ys] .= .-(G .+ G') ./ 2
    K[ys, xs] .= B[S, :]'
    K[xs, ys] .= B[S, :]
    # (The sum's length, the shift, the quotient, the product and a complex
    # one's parts.)
    E[ys, ys] .= (1 + 1e-6) * _γ(length(d) + 10, _boundRoundoff(TW)) .* sizes
    # Scaled by powers of two, which round nothing.
    unit(x)::Float64 = exp2(-round(log2(max(x, floatmin(Float64))) / 2))
    e = ones(m + k + s)
    e[ys] .= unit.(diag(sizes))
    for a in 1:m
        e[a] = inv(e[m+a])
        core = abs(Float64(real(C[a, a])))
        iszero(core) || (e[a] = min(e[a], unit(core)))
    end
    negativeK = _countWithin(real(TW).(e) .* K .* transpose(real(TW).(e)),
                             z -> e .* multiply(E, e .* z))
    return _offsetCount(negativeK, count(<(0), δ) - k)
end

# What the count by the diagonal first reads of a quadratic, on the host:
# B = [U F], its adjoint laid out and its entries' magnitudes, the cores as
# one in the wide type, and the diagonal there.
function _stackedColumns(q::Quadratic{T})::NamedTuple where {T}
    TW = _extendedType(T)
    m = _storedColumns(q)
    groups = something(q.lowRank, LowRank[])
    U, _, C = _stackedGroups(
        q, [filter(g -> !g.hard, groups); filter(g -> g.hard, groups)], q.n,
        g -> _supportRows(collect(1:q.n), q.layout, g.support))
    B = _onHost(U)
    return (; B, Bt = Matrix(B'), sizesB = _magnitudes(B),
            C = TW.(_onHost(C)[1:m, 1:m]), d = real(TW).(_hostDiagonal(q)))
end

# The count below σ by the dense solve in the wide type, on the host, for a
# subspace of at most the method's `denseRows` directions; nothing beyond,
# or where it has no matrix.
function _denseCount!(points::_EigenPoints, point, σ::Real
                      )::Union{Nothing, _Count}
    q = points.quadratic
    _directionCount(q) <= points.counting.denseRows || return nothing
    if points.dense === nothing
        host = _isOnDevice(q) ? _movedTo(eltype(q)[], q) : q
        made = _densePoint(host; conditioned = false)
        made === nothing && return nothing
        points.dense = _pointCounter(made, host)
    end
    points.denseCounts += 1
    return points.dense(σ)
end

# =============================================================================
# The search's ends and start
# =============================================================================

# A bracket of the least eigenvalue to start from, and whether its upper
# end stands without a count: the bracket of the quadratic's structure
# (`_borderBracket`), its upper end no higher than interlacing's, as the
# bordered systems' `_bracket` has it: with p₊ positive eigenvalues of the
# cores and p equalities, λ_min is at most the diagonal's (p₊ + p + 1)-th
# least entry. No shift in the bracket then has more than p₊ + p entries
# below it, and that end takes no count, where a constant diagonal has no
# point.
function _eigenBracket(q::Quadratic, normA::Real)::Tuple{Real, Real, Bool}
    lo, hi = _borderBracket(q, (; normA))
    q.couplings === nothing || return lo, hi, false
    above = sum(q.lowRank) do g
        g.hard ? size(g.U, 2) :
        count(>(0), hermitianEigenvalues(Array(g.C)))
    end
    above < q.n || return lo, hi, false
    entry = _kthSmallest(_rowsDiagonal(q), above + 1)
    # (With equalities the other end, a coordinate vector's quotient, is a
    # guess: the vector is no direction of S.)
    held = any(g -> g.hard, q.lowRank)
    return held || entry <= hi ? (lo, entry, true) : (lo, hi, false)
end

# A unit column to start from, on the equalities' directions to rounding:
# random, or a random one of the wall's span where a caller names it.
function _eigenStart(q::Quadratic{T}, wall, rng::AbstractRNG
                     )::AbstractMatrix where {T}
    like = _prototype(q)
    w = wall === nothing ? _randomBlock(rng, like, T, q.n, 1) :
        multiply(_onDeviceOf(like, T.(reshape(wall, q.n, :))),
                 _randomBlock(rng, like, T, size(wall, 2), 1))
    _ontoEqualities!(w, _equalityProjector(q), false)
    return w ./ norm(w)
end
