# =============================================================================
# The wall's span eliminated
# =============================================================================

# The direct methods with the near-null space of A named by a caller (the
# keyword `wall` of solve and definiteCheck; developer notes §6, "The wall's
# span eliminated"; the plan's W17). With Z an orthonormal basis of its
# columns, W = AZ and Π = I − ZZᴴ, the structured path runs on
#
#     A′ = ΠAΠ + sZZᴴ = A + [Z W] [ZᴴW + sI  −I; −I  0] [Z W]ᴴ,
#
# A with one factor group of rank 2K on every block (`_wallQuadratic`),
# whose block on Z's complement, B = ΠAΠ, keeps A's spectrum but the wall's.
# With X_W = B⁺ΠW and Ṽ = Z − X_W, AṼ = ZS lies in the span, S = ṼᴴAṼ its
# K × K Schur complement, and
#
#     A⁻¹ = B⁺ + ṼS⁻¹Ṽᴴ = B⁺ + VΘ⁻¹Vᴴ,        V = ṼQ, S = QΘQᴴ:
#
# a solve is x = X_R + VΘ⁻¹VᴴR with X_R = B⁺ΠR, the complement's part from
# A′'s structure and the span's from S, which is formed and diagonalized in
# the extended precision (`_extendedType`, `_wallInverse`). A count below μ
# is #neg(B − μ) + #neg(S(μ)) (Haynsworth), S's inertia certified with the
# error of the solve it takes (`_wallCount`).

# The span of `wall`'s columns (n × K, on q's device): its orthonormal basis
# and what the direct methods read of it (`_WallSpan`), with a copy of the
# columns as given. The bound on ‖A‖ is the one q's own setup takes by
# `plan`'s path: on a block plan from the chunks' factored norms and the
# border's (`_chunkScales`, at most twice normBound(q)), which spares the
# Gram matrix of all of q's columns. M = (ZᴴW + WᴴZ)/2 + sI is the block of
# the span's core on Z (`_wallQuadratic`).
function _wallSpan(q::Quadratic{T}, wall::AbstractMatrix,
                   plan::Union{Nothing, BlockPlan})::_WallSpan where {T}
    RealT = real(T)
    Z = _wallBasis(q, wall)
    W = applyA!(similar(Z), q, Z)
    ΠW = W .- multiply(Z, multiply(Z', W))
    host = adapt(Array, q)
    plan = _planOf(q, plan)
    normA = RealT(_isChunked(plan) ? last(_chunkQuadratics(q, plan)).normA :
                                     normBound(q))
    s = 2 * normA
    ZW = Array(multiply(Z', W))
    M = (ZW .+ ZW') ./ 2 .+ s .* Matrix{T}(I, size(ZW)...)
    ZAZ, sZ, coupling² = _wallParts(host, Array(Z), Array(W), M, s)
    return _WallSpan(Z, W, ΠW, ZAZ, M, s, sZ, coupling², normA, host,
                     copy(wall))
end

# A with the span's factor group, [Z W] with the core [M  −I; −I  0],
# M = ZᴴW + sI (its Hermitian part, `_wallSpan`), on every block:
# A′ = ΠAΠ + sZZᴴ for an orthonormal Z and W = AZ. Merged
# into q's group on every block where it has one (a quadratic keeps one
# group per support), which leaves q's structures as they are; else a group
# after q's, and beside couplings the pointwise structure with its closure
# (`_withGroupClosure`), q's own holding one for each of q's groups.
#
# The group's offsets are (0, −ZᴴR) for R the right-hand side of solve(q)
# (`_stationaryRightHandSide!`), which adds ZZᴴR's negative to the linear
# part: A′'s stationary point then solves A′x = ΠR, the complement's part
# of solve(q) itself, and the flux of the span's columns at it,
# Zᴴ(Ax − R), stays of the size of the other parts' where R has a term
# far above them along the span (an objective's column with a large
# offset, u·cβ, for a span not orthogonal to u), which would otherwise
# round at ε|Zᴴu|c|β| into every coordinate (developer notes §6, "A stiff
# direction beside the span"). An error of these offsets moves A′'s
# stationary point along the span alone, where the solve does not read it.
function _wallQuadratic(q::Quadratic{T},
                        span::_WallSpan)::Quadratic{T} where {T}
    (; Z, W, M) = span
    K = size(Z, 2)
    identity = Matrix{T}(I, K, K)
    C = [M          -identity;
         -identity  zeros(T, K, K)]
    R = _stationaryRightHandSide!(similar(Z, T, size(Z, 1)), q)
    U, β = hcat(Z, W), vcat(fill!(similar(Z, T, K), 0), -multiply(Z', R))
    blocks = collect(1:blockCount(q))
    groups = something(q.lowRank, LowRank{T}[])
    every = findfirst(group -> group.support == blocks && !group.hard, groups)
    pointwise = q.pointwise
    added = if every === nothing
        pointwise === nothing ||
            (pointwise = _withGroupClosure(pointwise, q.layout, blocks, U))
        [groups; LowRank(U, β, _onDeviceOf(U, C); support = blocks)]
    else
        g = groups[every]
        r = size(g.U, 2)
        core = zeros(T, r + 2K, r + 2K)
        core[1:r, 1:r] .= Array(g.C)
        core[r+1:end, r+1:end] .= C
        merged = _groupLike(T, g, hcat(g.U, U), vcat(g.β, β),
                            _onDeviceOf(g.U, core), blocks)
        [i == every ? merged : groups[i] for i in eachindex(groups)]
    end
    return Quadratic{T}(q, q.c, q.b, q.D, added, q.couplings, q.offsets,
                        q.rules; pointwise)
end

# The direct solves' setup with the span eliminated (`_WallSetup`): the
# setup of A′ (by `plan`'s path, a block plan of A′'s own), the span's part
# of A⁻¹ (`_wallInverse`), and the count of negative eigenvalues and the
# status from the counts at 0 and ±window as the plain setup takes them
# (`_solveStatus`).
function _wallSetup(method::DirectSolve, q::Quadratic{T}, span::_WallSpan,
                    workspace::Workspace,
                    plan::Union{Nothing, BlockPlan})::_WallSetup where {T}
    RealT = real(T)
    quadratic = _wallQuadratic(q, span)
    inner = _directSetup(_withoutStatusCounts(method), quadratic,
                         _subWorkspace(workspace, :wallInner),
                         _wallPlan(quadratic, plan))
    V, θ, offsets = _wallInverse(inner, quadratic, span,
                                 _subWorkspace(workspace, :wallSolve))
    shifts = _wallShifts(inner, quadratic, method,
                         _subWorkspace(workspace, :wallShifts))
    window = RealT(method.singularTolerance) * shifts.dMax
    countAt(σ)::_Count = _wallCount(shifts, span, σ)
    atZero = countAt(zero(RealT))
    negativeCount, status =
        method.statusCounts ? _solveStatus(atZero, countAt, window) :
                              (_certainValue(atZero), :converged)
    return _WallSetup(inner, quadratic, span, V, θ, offsets, shifts,
                      negativeCount, status)
end

# The span's part of A⁻¹ = B⁺ + VΘ⁻¹Vᴴ, from A′'s setup `inner`: V (n × K,
# on the device) and Θ's diagonal θ, in the working precision. X_W = B⁺ΠW is
# solved by A′'s structure and corrected from its residual
# r = P⊥A(Z − P⊥X_W), taken in the extended precision (`_wallSchur`,
# `_wallRefined`): one step of refinement, which leaves the coupling of the
# span to its complement, r, at the square of the solve's error, and where
# that step contracts r poorly, the residual's parts along A's stiff
# directions as well (`_wallPolish`). The corrected X_W stays in the
# extended precision, the sum of the solve and its corrections, and
# Ṽ = Z − P⊥X_W is formed from it there:
# rounded into the working precision first, X_W would leave Ṽ with that
# rounding wherever the two cancel, as on the blocks of a quadratic that
# the wall does not reach, and VᴴG would read a column there as a part
# along the wall, divided by Θ (developer notes §10, "With the wall's
# span"). S = ṼᴴAṼ and its eigendecomposition S = QΘQᴴ are formed in the
# extended precision too, and V = ṼQ. Each column of V then meets A's part
# on the span alone, VᴴAV = Θ, so that the wall's eigenvalues keep their
# own precision whatever basis of the span the caller named, and nothing is
# solved with S in the working precision. Where A′'s bordered system is
# singular, or its solves are not finite: θ not a number, which the solves
# read as a singular A (`_spanValues`). Returns V, θ and V's measure of the
# offsets' part of solve(q)'s right-hand side (`_offsetsMeasure`), taken
# from V before it is rounded.
function _wallInverse(inner, quadratic::Quadratic{T}, span::_WallSpan,
                      workspace::Workspace)::Tuple where {T}
    RealT = real(T)
    (; Z, ΠW) = span
    K = size(Z, 2)
    singular()::Tuple = (Z, fill(RealT(NaN), K), zeros(T, K))
    XW = similar(ΠW, _setupEltype(inner, ΠW), size(ΠW))
    function solve(rhs::AbstractMatrix)::Union{Nothing, AbstractMatrix}
        X = rhs === ΠW ? XW : similar(XW)
        try
            _setupSolve!(X, inner, quadratic, rhs, false, workspace)
        catch err
            err isa SingularException || rethrow()
            return nothing
        end
        return all(isfinite, _columnNorms(X)) ? X : nothing
    end
    solve(ΠW) === nothing && return singular()
    # Corrected until ‖r‖ is ε of S̃'s least eigenvalue in magnitude, or
    # within the extended precision's own rounding of it (the allowance of
    # S̃'s, over ‖Ṽ‖): Ṽ is off by B⁺r, which S(0) = S̃ − rᴴB⁺r sees at
    # second order and V's measures of right-hand sides at first, over Θ.
    settled(schur::NamedTuple)::Bool =
        schur.ρ² <= max((eps(RealT) * minimum(abs, schur.λ))^2,
                        schur.allowance^2 / sum(abs2, schur.V))
    schur = _wallRefined(span, solve, XW, _wallSchur(span, XW, zero(RealT)),
                         zero(RealT), settled)
    schur === nothing && return singular()
    (; S, V) = schur
    θ, VQ, offsets = _extended(RealT) do
        values, vectors = hermitianEigen(JuliaBackend(), S)
        VQ = V * vectors
        values, VQ, _offsetsMeasure(span.host, VQ)
    end
    return _onDeviceOf(Z, eltype(XW).(VQ)), RealT.(θ), eltype(XW).(offsets)
end

# What V (n × K, in the extended precision on the host) reads of the
# offsets' part of solve(q)'s right-hand side, b − Σ_g U_gC_gβ_g
# (`_stationaryRightHandSide!`): −VᴴΣ_g U_gC_gβ_g, the products in V's
# type. An objective's column with a large offset, (uᴴx + β)² with ‖u‖|β|
# far above the rest of the right-hand side, is a term that the wall's
# vectors are orthogonal to: formed in the working precision it rounds at
# ε‖u‖|β| in every measure VᴴR, which Θ⁻¹ then multiplies, where the
# bordered systems of the plain solve never form it (developer notes §6,
# "A stiff direction beside the span").
function _offsetsMeasure(host::Quadratic, VQ::Matrix)::Vector
    TE = eltype(VQ)
    part = zeros(TE, size(VQ, 1))
    for group in something(host.lowRank, ())
        _addFactorProduct!(part, host.layout, group,
                           TE.(Array(group.C)) * TE.(Array(group.β)), -1)
    end
    return VQ' * part
end

# What _directSolve! reads of a setup with the span (src/solve/direct.jl):
# A's bound, A′'s factorizations' backward error and core rank (the span's
# group among its columns), and the solve x = X_R + VΘ⁻¹VᴴR, X_R from A′
# and projected onto range(Π): A′⁻¹ maps range(Z) to itself, so the
# projection of the solution is the solution of the projection. For solve(q)
# (`offsets`; `rhs` its explicit linear part, b + Σₜ Dₜoₜ), VᴴR adds the
# measure of the groups' offsets that the setup keeps, taken in the
# extended precision (`_offsetsMeasure`). (The span's coefficients are read
# from R, not from the
# residual that the computed X_R leaves along the span, which would zero
# that residual and put X_R's error, divided by Θ, into the solution: at
# the reproducer's slot, forward errors of 4 × 10⁻¹⁴ against 10⁻¹⁵ at the
# same backward error; developer notes §6.)
_setupNormA(setup::_WallSetup)::Real = setup.span.normA
_setupFactorizationError(setup::_WallSetup)::Float64 =
    _setupFactorizationError(setup.inner)
_setupCoreRank(setup::_WallSetup)::Int = _setupCoreRank(setup.inner)
_setupReformations(setup::_WallSetup)::Int =
    _setupReformations(setup.inner)
_setupInexact(setup::_WallSetup)::Bool = _setupInexact(setup.inner)
_setupEltype(setup::_WallSetup, E::AbstractArray)::Type =
    promote_type(_setupEltype(setup.inner, E), eltype(setup.span.Z))
function _setupSolve!(X::AbstractMatrix, setup::_WallSetup, q::Quadratic,
                      rhs::AbstractMatrix, offsets::Bool,
                      workspace::Workspace)::AbstractMatrix
    (; inner, quadratic, span, V) = setup
    θ = _spanValues(setup)
    XR = _setupSolve!(_scratch(workspace, :wallRhsSolve, X, eltype(X),
                               size(X)...), inner, quadratic, rhs, offsets,
                      workspace)
    _offSpan!(XR, span.Z)
    c = _spanMeasure(setup, rhs)
    offsets && (c .+= setup.offsets)
    X .= XR .+ multiply(V, _onDeviceOf(X, c ./ θ))
    return X
end

# A refinement's correction through a setup with the span, for the errors
# E = R − AX of its solutions: the complement's part, B⁺ΠE, alone. In the
# working precision E's part along the span is θ times the solution's
# error there, under the rounding of E's own products, about ε‖A‖‖x‖:
# divided by θ that rounding is εκ(A) of the solution, along the wall,
# where the solve's coefficients, read from its right-hand side, are right
# to ε of themselves. The span's term would undo what the elimination
# gains, and the residual, which hardly sees the wall, would accept it
# (developer notes §6, "Refinement leaves the span alone").
function _setupCorrection!(Δ::AbstractMatrix, setup::_WallSetup, q::Quadratic,
                           E::AbstractMatrix,
                           workspace::Workspace)::AbstractMatrix
    _setupSolve!(Δ, setup.inner, setup.quadratic, E, false, workspace)
    return _offSpan!(Δ, setup.span.Z)
end

# What a Lagrangian's evaluation slot reads of a setup with the span that
# its solve kept (src/qcqp/evalSlots.jl): the method of A′'s setup (the
# solve's, its status counts aside); the backward error of A′'s
# factorization of the pointwise part at 0; whether a later call names the
# setup's span (`_sameSpan`: the same columns, bit for bit, and for a setup
# without a span no columns); and what a direct definite check with that
# span starts from (`_WallStart`): the span and A′'s structure at the shifts
# for the check's method, from the setup of A′ where the two compress alike
# (`_wallShifts`), else nothing. Its Hessian reads it through `_energySums`
# and `_splitSolve!` (below, "The span in a Lagrangian's Hessian").
_setupMethod(setup::_WallSetup)::DirectSolve = _setupMethod(setup.inner)
_setupZeroShiftError(setup::_WallSetup)::Float64 =
    _setupZeroShiftError(setup.inner)
_sameSpan(setup::_WallSetup, wall)::Bool =
    wall !== nothing && size(setup.span.columns) == size(wall) &&
    isequal(setup.span.columns, wall)
_sameSpan(setup::Union{_DirectSetup, _ChunkedSetup}, wall)::Bool =
    wall === nothing
# The columns that a kept setup's span was named with, or nothing: what an
# operation of the slot's own names to solve through that setup again (the
# refinement of recombined fields, `_refineFields!` of src/qcqp/walls.jl).
_setupSpan(setup::_WallSetup)::AbstractMatrix = setup.span.columns
_setupSpan(::Union{Nothing, _DirectSetup, _ChunkedSetup})::Nothing = nothing
function _setupCheckStart(setup::_WallSetup, method, workspace::Workspace
                          )::Union{Nothing, _WallStart}
    inner = setup.inner
    shared = inner isa _ChunkedSetup ?
             all(chunk -> _sharesCompression(chunk.systems, method),
                 inner.setups) :
             _sharesCompression(inner.systems, method)
    shared || return nothing
    return _WallStart(setup.span,
                      _wallShifts(inner, setup.quadratic, method,
                                  _subWorkspace(workspace, :wallShifts)))
end

# =============================================================================
# The counts and the check
# =============================================================================

# A direct definite check with the span eliminated: DirectEigen bisects on
# the counts of `_wallCount` from the span's Rayleigh quotient, and its
# vector is Ṽu, u S̃(λ)'s eigenvector of its eigenvalue nearest zero, the
# eigenvector of A where S(λ)u = 0 (`_wallSchur`); InertiaCount counts at
# ±window. `plan` is q's: A′ takes a plan of its own by its path. (`rng`:
# the check draws nothing.)
function _wallCheck(method::Union{DirectEigen, InertiaCount},
                    q::Quadratic, wall::AbstractMatrix, rng::AbstractRNG,
                    workspace::Workspace,
                    plan::Union{Nothing, BlockPlan})::EigenResult
    span = _wallSpan(q, wall, plan)
    quadratic = _wallQuadratic(q, span)
    shifts = _wallShifts(nothing, quadratic, method,
                         _subWorkspace(workspace, :wallShifts),
                         _wallPlan(quadratic, plan))
    return _wallCheck(method, q, _WallStart(span, shifts))
end

# The check from a span and A′'s structure at the shifts (`_WallStart`):
# those made above, or a kept setup's (`_setupCheckStart`), whose results
# are those of the check made afresh, bit for bit.
function _wallCheck(method::Union{DirectEigen, InertiaCount},
                    q::Quadratic{T}, start::_WallStart)::EigenResult where {T}
    RealT = real(T)
    (; span, shifts) = start
    # The counts, and for each shift whose count the extended precision's
    # rounding alone left undecided, the bound that did (`_wallCount`).
    widths = Dict{RealT, RealT}()
    function below(σ)::_Count
        width = Ref(zero(RealT))
        count = _wallCount(shifts, span, σ, width)
        width[] > 0 && (widths[σ] = width[])
        return count
    end
    if method isa InertiaCount
        window = RealT(method.singularTolerance) * shifts.dMax
        above = below(window)
        counts, (status, bracket, negativeCount) =
            _noneBelow(above) ? (1, (:definite, (window, RealT(Inf)), 0)) :
            (2, _windowVerdict(above, below(-window), window))
        return EigenResult(nothing, nothing, NaN, status, counts, 0,
                           negativeCount, _wallError(shifts),
                           _wallRank(shifts), bracket)
    end
    tolerance = RealT(method.tolerance)
    # Resolved to the tolerance, or to what the counts themselves resolve:
    # the bisection closes on the shifts they cannot decide (`_nextShift`),
    # and beside one that the extended precision's rounding left undecided
    # no further than twice its bound, within which the eigenvalue lies.
    resolved(lo, hi)::Bool =
        hi - lo <= max(tolerance * max(abs(lo), abs(hi), shifts.dMax),
                       2 * max(get(widths, lo, zero(RealT)),
                               get(widths, hi, zero(RealT))))
    # λ_min ≤ the least eigenvalue of ZᴴAZ (Rayleigh–Ritz), and the lower end
    # widened below it until a count finds none.
    top = RealT(minimum(hermitianEigenvalues(JuliaBackend(), T.(span.ZAZ))))
    step = max(tolerance * shifts.dMax, floatmin(RealT))
    lo = _widen(top, -step, σ -> !_noneBelow(below(σ)))
    hi = _widen(top, step, σ -> !_someBelow(below(σ)))
    bracket = _CountBracket{RealT}(lo, hi, RealT[])
    bisections = 0
    while bisections < method.maxBisections
        σ = _nextShift(bracket, resolved)
        σ === nothing && break
        _record!(bracket, σ, below(σ))
        bisections += 1
    end
    lo, hi = bracket.lo, bracket.hi
    status = _nextShift(bracket, resolved) === nothing ? :converged :
                                                       :maxIterations
    λ = (lo + hi) / 2
    negativeCount = _negativeCount(below(zero(RealT)), lo)
    w = _wallVector(shifts, span, λ)
    Aw = applyA!(similar(w), q, w)
    residual = Float64(norm(Aw .- λ .* w) / span.normA)
    return EigenResult(λ, w, residual, status, bisections, 1, negativeCount,
                       _wallError(shifts), _wallRank(shifts), (lo, hi))
end

# The number of A's eigenvalues below μ (`_Count`). With δ the direct
# methods' resolution at μ (`_wallOffset`), A′'s structure at ν = μ + δ
# gives the count of B's below ν and Y = B⁺ΠW there (`_wallShifted`), and
# S(μ) comes from Y (`_wallSchur`): S = S̃ − rᴴ(B − μ)⁺r. Where none of B's
# lies below ν, B − μ ⪰ δ and S ⪯ S̃ ⪯ S + (‖r‖²/δ)I; where the counts at
# μ ± δ agree, no eigenvalue of B lies within δ of μ and
# |S − S̃| ⪯ ‖r‖²/δ: S's inertia is certified outside those intervals, with
# the extended precision's own rounding. Otherwise the count is bounded by
# interlacing, B's count below μ and K more. A′'s counts are B's to within
# what the stored W couples the span to its complement by,
# η = coupling²/(sZ − ν) (`_wallParts`): #{λ(B) < ν} ≤ #{λ(A′) < ν} ≤
# #{λ(B) < ν + η}, so the count that finds none needs nothing, and the
# lower count is taken at μ − δ − 2η, which certifies the gap below μ down
# to that shift less η. A shift at or above sZ returns no bound (none is
# taken: the shifts of a check lie below ‖A‖ ≤ s/2).
#
# ‖r‖ is first order in Y's error, the working precision's solve of columns
# as long as the span is far from invariant (a span turned from the wall,
# or with a column that the wall does not need): where ‖r‖²/δ leaves an
# eigenvalue of S̃ undecided, Y is corrected, any correction keeping the
# identity above (`_wallRefined`; developer notes §6, "The wall's span
# eliminated" and "A stiff direction beside the span"), and S̃ formed
# again. `width`, where given, takes the bound, ‖r‖²/δ and the allowance,
# of a count that the extended precision's rounding alone leaves undecided
# (‖r‖²/δ within the allowance): an eigenvalue of A then lies within that
# bound of μ, S̃'s eigenvalues moving with μ at least as fast as μ.
function _wallCount(shifts::_WallShifts, span::_WallSpan, μ::Real,
                    width::Union{Nothing, Base.RefValue} = nothing)::_Count
    RealT = typeof(span.s)
    n, K = size(span.Z)
    ν = μ + _wallOffset(shifts, μ)
    ν < span.sZ || return _Count(n, 0, n)
    above, solve = _wallShifted(shifts, ν, true)
    none = above.low == above.high == 0
    # The gap that the counts certify around μ, less its own rounding: up to
    # ν where none of B's lies below it, and otherwise down to the lower
    # count's shift as well, less η.
    η = span.coupling² / (span.sZ - ν)
    lowerShift = μ - (ν - μ) - 2η
    below = none ? above : first(_wallShifted(shifts, lowerShift, false))
    δ = (none ? ν - μ : min(ν - μ, μ - lowerShift - η)) * (1 - 4 * eps(RealT))
    Y₀ = solve(span.ΠW)
    Y₀ === nothing &&
        return _boundedCount(above.value, below.low, above.high + K)
    schur = _wallSchur(span, Y₀, μ)
    (none || (above.low == above.high == below.low == below.high && δ > 0)) ||
        return _boundedCount(above.value + count(<(0), schur.λ), below.low,
                             above.high + K)
    function counted(schur::NamedTuple)::_Count
        (; λ, ρ², allowance) = schur
        negative = count(<(0), λ)
        none && return _Count(negative, count(<(-allowance), λ),
                              count(<(ρ² / δ + allowance), λ))
        e = ρ² / δ + allowance
        b = above.value
        return _Count(b + negative, b + count(<(-e), λ), b + count(<(e), λ))
    end
    settled(schur::NamedTuple)::Bool =
        (c = counted(schur); c.low == c.high) ||
        schur.ρ² / δ <= schur.allowance
    settled(schur) && return counted(schur)
    corrected = _wallRefined(span, solve, Y₀, schur, μ, settled)
    schur = something(corrected, schur)
    result = counted(schur)
    (width === nothing || result.low == result.high ||
     schur.ρ² / δ > schur.allowance) ||
        (width[] = _upperBound(RealT, schur.ρ² / δ + schur.allowance))
    return result
end

# The offset δ of a count's shift ν = μ + δ: the direct methods' resolution
# at μ, ε·max(|μ|, d_max), the least distance at which their counts tell
# two shifts apart. The bound ‖r‖²/δ of `_wallCount` holds ‖r‖ ≈ δ‖Y‖ for
# the offset itself, and the solve's own error squared over δ: it is least
# where δ is the solve's residual per unit of Y, which is this resolution
# (developer notes §6, "The wall's span eliminated").
function _wallOffset(shifts::_WallShifts, μ::Real)::Real
    RealT = typeof(shifts.dMax)
    return max(eps(RealT) * max(abs(RealT(μ)), shifts.dMax), floatmin(RealT))
end

# A count with bounds, its value moved into them.
_boundedCount(value::Integer, low::Integer, high::Integer)::_Count =
    _Count(clamp(value, low, high), low, high)

# S̃ = Ṽᴴ(A − μ)Ṽ in the extended precision on the host, Ṽ = Z − P⊥Y with
# P⊥ = I − ZG⁻¹Zᴴ, G = ZᴴZ, the projector onto the complement of the stored
# Z: with V = Z − B_μ⁺P⊥(A − μ)Z, for which (A − μ)V lies in range(Z),
# S(μ) = Vᴴ(A − μ)V, and Ṽ − V lies in range(P⊥), so that
# S(μ) = S̃ − rᴴB_μ⁺r with r = P⊥(A − μ)Ṽ: second order in Y's error.
# Returns S̃'s eigenvalues, ‖r‖²_F, an allowance for the extended
# precision's rounding, S̃ and Ṽ.
function _wallSchur(span::_WallSpan, Y::AbstractMatrix, μ::Real)::NamedTuple
    (; Z, host, normA) = span
    T = eltype(Z)
    TE = _extendedType(T)
    return _extended(real(T)) do
        RE = real(TE)
        Ze = TE.(Array(Z))
        G = Ze' * Ze
        project(X) = X .- Ze * (G \ (Ze' * X))
        V = Ze .- project(TE.(Array(Y)))
        AV = applyA!(zeros(TE, size(V)...), host, V) .- RE(μ) .* V
        St = V' * AV
        St = (St .+ St') ./ 2
        r = project(AV)
        n, K = size(V)
        allowance = 8 * (n + K + 10) * eps(RE) *
                    (RE(normA) + abs(RE(μ))) * sum(abs2, V)
        return (; λ = hermitianEigenvalues(JuliaBackend(), St),
                ρ² = sum(abs2, r), allowance, S = St, V, r)
    end
end

# The parts of `_wallSchur` for Y corrected from its residual
# r = P⊥(A − μ)Ṽ, Y₀ = B_ν⁺ΠW being `solve`'s first solution (in the
# working precision, on the device) and `schur` its parts. A round is one
# step of refinement through the structure, Y + B_ν⁺r kept in the extended
# precision, which squares the solve's error where the structure resolves
# r, and is kept where it brings ‖r‖ down; where it brings ‖r‖² down by
# less than ε, r has parts that the structure does not resolve, those along
# A's stiff directions, which conjugate residuals in the extended precision
# remove (`_wallPolish`), and another round refines what they leave. Ends
# once `settled(parts)` holds, a refinement contracts as one does, the
# polish finds nothing to remove, or after `_WALL_ROUNDS` rounds. Returns
# the parts of the last Y, or nothing where the first refinement's solve
# fails (A′ − ν singular).
function _wallRefined(span::_WallSpan, solve, Y₀::AbstractMatrix,
                      schur::NamedTuple, μ::Real,
                      settled)::Union{Nothing, NamedTuple}
    RealT = typeof(span.s)
    Y = Y₀
    for round in 1:_WALL_ROUNDS
        before = schur.ρ²
        ΔY = solve(_onDeviceOf(Y₀, eltype(Y₀).(schur.r)))
        ΔY === nothing && return round == 1 ? nothing : schur
        candidate = _extendedSum(Y₀, Y, ΔY)
        refined = _wallSchur(span, candidate, μ)
        refined.ρ² < before && ((Y, schur) = (candidate, refined))
        (settled(schur) || schur.ρ² <= eps(RealT) * before) && break
        polished = _wallPolish(span, Y, schur.r, μ)
        polished === nothing && break
        Y = polished
        schur = _wallSchur(span, Y, μ)
        settled(schur) && break
    end
    return schur
end

# The most rounds of `_wallRefined`: a refinement and the polish of its
# residual's stiff parts, each round squaring what the last left.
const _WALL_ROUNDS = 3

# Y with the parts of its residual r = P⊥(A − μ)Ṽ (`_wallSchur`) along A's
# stiff directions removed: Y + y, y from conjugate residuals on
# (B − μ)y = r, column by column, in the extended precision on the host;
# nothing where they do not bring ‖r‖_F to half of what it was. A solve in
# the working precision leaves ε‖A‖‖Y‖ of residual along a direction that
# is stiff against the rest of A (a column's weight ‖u‖²|c| far above the
# other parts': its component of Y is small, and rounds at ε‖Y‖), where
# the refinement through the same structure gains nothing, its right-hand
# side cancelling there; in a Krylov space of r each such direction is an
# isolated eigenvalue, which one step removes. The steps go on while each
# brings ‖r‖_F to half or less, at most `_WALL_POLISH_STEPS` of them, one
# product with A apiece and one more.
function _wallPolish(span::_WallSpan, Y::AbstractMatrix, r::Matrix,
                     μ::Real)::Union{Nothing, Matrix}
    (; Z, host) = span
    T = eltype(Z)
    TE = _extendedType(T)
    return _extended(real(T)) do
        RE = real(TE)
        Ze = TE.(Array(Z))
        G = Ze' * Ze
        # (B − μ)X for columns in the complement of range(Z).
        function times(X::Matrix)::Matrix
            BX = applyA!(zeros(TE, size(X)...), host, X) .- RE(μ) .* X
            return BX .- Ze * (G \ (Ze' * BX))
        end
        columnDots(X, V)::Vector = [real(dot(view(X, :, k), view(V, :, k)))
                                    for k in axes(X, 2)]
        ratio(a, b)::Real = iszero(b) || !isfinite(a / b) ? zero(RE) : a / b
        y = zeros(TE, size(r))
        ρ, p = copy(r), copy(r)
        Bρ = times(ρ)
        Bp = copy(Bρ)
        ρBρ = columnDots(ρ, Bρ)
        initial = previous = sum(abs2, ρ)
        for step in 1:_WALL_POLISH_STEPS
            α = ratio.(ρBρ, columnDots(Bp, Bp))
            y .+= p .* transpose(α)
            ρ .-= Bp .* transpose(α)
            current = sum(abs2, ρ)
            progress = 4 * current <= previous
            previous = current
            (progress && step < _WALL_POLISH_STEPS) || break
            Bρ = times(ρ)
            next = columnDots(ρ, Bρ)
            β = ratio.(next, ρBρ)
            ρBρ = next
            p .= ρ .+ p .* transpose(β)
            Bp .= Bρ .+ Bp .* transpose(β)
        end
        4 * previous <= initial ? TE.(Array(Y)) .+ y : nothing
    end
end

# The most steps of conjugate residuals that `_wallPolish` takes: one for
# each level of stiffness in A, of which a quadratic has few (an objective's
# column above its constraints' multipliers).
const _WALL_POLISH_STEPS = 6

# The eigenvector of λ (on q's device, of unit norm): Ṽu, u S̃(λ)'s
# eigenvector of its eigenvalue nearest zero (`_wallSchur`); from Z alone
# where A′ − λ does not solve.
function _wallVector(shifts::_WallShifts, span::_WallSpan,
                     λ::Real)::AbstractVector
    (; Z) = span
    Y = last(_wallShifted(shifts, λ + _wallOffset(shifts, λ), true))(span.ΠW)
    Y === nothing && (Y = zero(Z))
    (; S, V) = _wallSchur(span, Y, λ)
    values, vectors = hermitianEigen(JuliaBackend(), S)
    w = eltype(Z).(V * vectors[:, argmin(abs.(values))])
    return _onDeviceOf(Z, w ./ norm(w))
end

# =============================================================================
# The span in a Lagrangian's Hessian
# =============================================================================
#
# With A⁻¹ = B⁺ + VΘ⁻¹Vᴴ and B⁺ = ΠA′⁻¹Π, the energies of columns G, which
# the Hessian of a Lagrangian's dual reads (developer notes §10), split
# along the complement and the span:
#
#     GᴴA⁻¹G = (ΠG)ᴴA′⁻¹(ΠG) + (VᴴG)ᴴΘ⁻¹(VᴴG).
#
# The first term is the energy split of A′'s setup (three Gram matrices of
# its bordered system, which the wall does not condition), and the second a
# fourth Gram matrix, the columns measured along V and weighted by Θ⁻¹: the
# part that grows as λ_min⁻¹ at the wall, from the eigenvalues that resolve
# it. Neither subtracts where A ≻ 0.

# Θ's diagonal for a solve: SingularException where an entry is zero, or
# not a number (A′'s bordered system singular, `_wallInverse`).
function _spanValues(setup::_WallSetup)::Vector
    θ = setup.θ
    all(x -> isfinite(x) && !iszero(x), θ) || throw(SingularException(0))
    return θ
end

# VᴴC for columns C (n × N), on the host: what the span reads of them.
_spanMeasure(setup::_WallSetup, C::AbstractMatrix)::Matrix =
    Array(multiply(setup.V', C))

# C less its part along the span, C ← ΠC, in place.
function _offSpan!(C::AbstractMatrix, Z::AbstractMatrix)::AbstractMatrix
    C .-= multiply(Z, multiply(Z', C))
    return C
end

# A⁻¹C into X through a setup with the span, for a Lagrangian's slot
# (`_splitSolve!`, src/solve/hessian.jl): the split solve of A′'s setup for
# ΠC, projected, and VΘ⁻¹VᴴC; for a refinement's `correction`, C the errors
# of solutions, the first alone (`_setupCorrection!`). C is lost when
# `overwrite`. Throws SingularException where the span's part or A′'s
# bordered system is singular.
function _splitSolve!(X::AbstractMatrix, setup::_WallSetup, q::Quadratic,
                      C::AbstractMatrix, workspace::Workspace;
                      overwrite::Bool = false,
                      correction::Bool = false)::AbstractMatrix
    (; inner, quadratic, span, V) = setup
    y = _spanMeasure(setup, C) ./ _spanValues(setup)
    ΠC = overwrite ? C :
         copyto!(_scratch(workspace, (:wallSplit, :rhs), C, eltype(C),
                          size(C)...), C)
    _offSpan!(ΠC, span.Z)
    _splitSolve!(X, inner, quadratic, ΠC, workspace; overwrite = true)
    _offSpan!(X, span.Z)
    correction || (X .+= multiply(V, _onDeviceOf(X, y)))
    return X
end

# The sums of the energy Hessian through a setup with the span
# (`_energySums`, src/qcqp/evalSlots.jl): those of A′'s setup for ΠG, and
# the span's term cᴴΘ⁻¹c with c = VᴴG, in the signed sums, and cᴴ|Θ|⁻¹c in
# the magnitudes (equal where the span's part of A is positive definite).
# G is overwritten. Throws SingularException where the span's part or A′'s
# bordered system is singular.
function _energySums(setup::_WallSetup, q::Quadratic{T}, G::AbstractMatrix,
                     m::Integer, K::Integer,
                     workspace::Workspace)::NamedTuple where {T}
    (; inner, quadratic, span) = setup
    θ = _spanValues(setup)
    c = _spanMeasure(setup, G)
    (; Hm, signed, magnitude) =
        _energySums(inner, quadratic, _offSpan!(G, span.Z), m, K, workspace)
    for k in 0:K
        block = k*m+1:(k+1)*m
        ck = view(c, :, block)
        Hm .+= 2 .* real.(ck' * (ck ./ θ))
        signed .+= vec(sum(abs2.(ck) ./ θ; dims = 1))
        magnitude .+= vec(sum(abs2.(ck) ./ abs.(θ); dims = 1))
    end
    return (; Hm, signed, magnitude)
end

# =============================================================================
# A′ at the shifts
# =============================================================================

# A′'s structure for the counts: from a solve's setup of A′ (`inner`), the
# systems of a later call at the same quadratic, which share what does not
# depend on the shift (`_ShiftedSystems(systems, method, workspace)`), or
# made for a check by `plan`'s path. In their own workspaces, so that the
# setup's solves keep theirs.
function _wallShifts(inner, quadratic::Quadratic{T}, method,
                     workspace::Workspace,
                     plan::Union{Nothing, BlockPlan} = nothing
                     )::_WallShifts where {T}
    RealT = real(T)
    if inner isa _DirectSetup
        systems = _ShiftedSystems(inner.systems, method,
                                  _subWorkspace(workspace, :whole))
        return _WallShifts(quadratic, method, Ref{Any}(systems), nothing,
                           RealT(systems.dMax), workspace)
    elseif inner isa _ChunkedSetup
        (; plan, quadratics, scales, border) = inner
        # (The chunks' workspaces made before the tasks, which would share
        # the dictionary that makes them.)
        workspaces = [_subWorkspace(workspace, (:chunk, c))
                      for c in eachindex(plan.chunks)]
        systems = _inRuns(plan) do c
            _ShiftedSystems(inner.setups[c].systems, method, workspaces[c])
        end
        return _WallShifts(quadratic, method, Ref{Any}(nothing),
                           (; plan, quadratics, scales, systems, border),
                           RealT(scales.dMax), workspace)
    end
    plan = something(plan, blockPlan(quadratic; path = :whole))
    if !_isChunked(plan)
        systems = _ShiftedSystems(quadratic, method,
                                  _subWorkspace(workspace, :whole), plan)
        return _WallShifts(quadratic, method, Ref{Any}(systems), nothing,
                           RealT(systems.dMax), workspace)
    end
    quadratics, scales = _chunkQuadratics(quadratic, plan)
    border = _borderParts(quadratic, plan, method, scales, quadratics)
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(plan.chunks)]
    systems = _inRuns(plan) do c
        _ShiftedSystems(quadratics[c], method, workspaces[c],
                        blockPlan(quadratics[c]; path = :whole); scales)
    end
    return _WallShifts(quadratic, method, Ref{Any}(nothing),
                       (; plan, quadratics, scales, systems, border),
                       RealT(scales.dMax), workspace)
end

# A′'s structure at ν: its count below ν and, with `solves`, the solve of
# (A′ − ν)X = rhs as a function of rhs (X, or nothing where A′ − ν is
# singular), which a caller may call again, a refinement's residual after
# the first solution; without `solves`, nothing in its place. From the whole
# quadratic's bordered system, or the block plan's composition at ν
# (`_borderedShift`), and where a shift cannot be composed, the whole
# quadratic's (its systems made at the first such shift).
function _wallShifted(shifts::_WallShifts, ν::Real,
                      solves::Bool)::Tuple{_Count, Union{Nothing, Function}}
    (; quadratic, method, chunked) = shifts
    if chunked !== nothing
        (; plan, quadratics, scales, systems, border) = chunked
        borderWorkspace = _subWorkspace(shifts.workspace, :border)
        shift = _borderedShift(border, quadratics, plan, method, scales, ν,
                               c -> systems[c], borderWorkspace)
        if shift !== nothing
            solves || return shift.count, nothing
            function composed(rhs::AbstractMatrix)::AbstractMatrix
                X = similar(rhs, promote_type(eltype(quadratic), eltype(rhs)),
                            size(rhs))
                _composedSolve!(X, shift, border, quadratics, plan, quadratic,
                                rhs, false, [s.workspace for s in systems],
                                borderWorkspace)
                return X
            end
            return shift.count, composed
        end
        shifts.whole[] === nothing && (shifts.whole[] = _ShiftedSystems(
            quadratic, method, _subWorkspace(shifts.workspace, :whole),
            blockPlan(quadratic; path = :whole); scales))
    end
    systems = shifts.whole[]
    solves || return _countBelow(systems, ν), nothing
    factor, compressed, σᵦ = _shifted(systems, ν)
    system = _solvingSystem(systems, factor, compressed, σᵦ, ν)
    function whole(rhs::AbstractMatrix)::Union{Nothing, AbstractMatrix}
        X = similar(rhs, _shiftedEltype(factor, compressed, rhs), size(rhs))
        try
            _shiftedSolve!(X, factor, compressed, system, quadratic, rhs,
                           false, systems.workspace)
        catch err
            err isa SingularException || rethrow()
            return nothing
        end
        return X
    end
    return _inertiaCount(compressed, system), whole
end

# What a check with the span reports of A′'s structure: the largest backward
# error of its factorizations and its core rank (the span's columns among
# them).
function _wallError(shifts::_WallShifts)::Float64
    whole = shifts.whole[]
    error = whole === nothing ? 0.0 : whole.factorizationError[]
    shifts.chunked === nothing && return error
    return max(error, maximum(s -> s.factorizationError[],
                              shifts.chunked.systems; init = 0.0))
end
function _wallRank(shifts::_WallShifts)::Int
    whole = shifts.whole[]
    shifts.chunked === nothing && return max(whole.coreRank[], 0)
    (; plan, quadratics, systems, border) = shifts.chunked
    return sum(c -> _realDimension(plan.chunks[c], quadratics[c]) *
                    max(systems[c].coreRank[], 0),
               eachindex(systems); init = 0) +
           length(border.compressed.Λhost)
end

# =============================================================================
# Helpers
# =============================================================================

# An orthonormal basis of `wall`'s columns, on q's device
# (`_orthonormalColumns`: unit columns, then the Gram matrix's eigenvectors
# twice, the K × K work on the host through the backend); refused where the
# columns are not independent in the working precision, which is where that
# drops one: a zero or non-finite column, or a direction of the unit columns
# below `_dependenceThreshold`.
function _wallBasis(q::Quadratic{T},
                    wall::AbstractMatrix)::AbstractMatrix where {T}
    T <: Complex || eltype(wall) <: Real || throw(ArgumentError(
        "wall: a real quadratic's wall is real; got $(eltype(wall))"))
    columns = similar(wall, T, size(wall))
    columns .= wall
    Z = _orthonormalColumns(columns)
    (Z === nothing || size(Z, 2) < size(wall, 2)) && throw(ArgumentError(
        "wall: its $(size(wall, 2)) columns are not independent in " *
        "$(real(T))"))
    return Z
end

# X + Δ in the extended precision, on the host: a solution with its
# refinement's correction, which the working precision would round. With
# `like`, a matrix of the working type, X may be in its extended type
# already (a solution corrected before).
_extendedSum(X::AbstractMatrix, Δ::AbstractMatrix)::Matrix =
    _extendedSum(X, X, Δ)
function _extendedSum(like::AbstractMatrix, X::AbstractMatrix,
                      Δ::AbstractMatrix)::Matrix
    T = promote_type(eltype(like), eltype(Δ))
    TE = _extendedType(T)
    return _extended(real(T)) do
        TE.(Array(X)) .+ TE.(Array(Δ))
    end
end

# What the counts read of the stored pieces Z, W, M and s of A′'s group
# (`_wallQuadratic`), from q's parts on the host in the extended precision:
# ZᴴAZ, and the blocks of A′ = A + ZMZᴴ − ZWᴴ − WZᴴ on range(Z) and between
# it and its complement, which the rounding of W = AZ leaves. With G = ZᴴZ,
# γ = ‖G − I‖_F and P⊥ = I − ZG⁻¹Zᴴ,
#
#     ZᴴA′Z = sG² + Δ,    Δ = ZᴴAZ + G(M − s)G − GWᴴZ − ZᴴWG,
#     P⊥A′Z = P⊥(AZ − WG):
#
# A′'s eigenvalues along the span are at least
# sZ = (s(1 − γ)² − ‖Δ‖_F)/(1 + γ), and its block between the span and its
# complement has a squared norm of at most
# coupling² = ‖P⊥(AZ − WG)‖²_F/(1 − γ). Returns (ZᴴAZ, sZ, coupling²), the
# bounds in the working type, sZ rounded down and coupling² up.
function _wallParts(host::Quadratic{T}, Z::Matrix, W::Matrix, M::Matrix,
                    s::Real)::Tuple where {T}
    RealT = real(T)
    TE = _extendedType(promote_type(T, eltype(Z)))
    return _extended(RealT) do
        RE = real(TE)
        Ze, We = TE.(Z), TE.(W)
        AZ = applyA!(zeros(TE, size(Ze)...), host, Ze)
        ZAZ = Ze' * AZ
        ZAZ = (ZAZ .+ ZAZ') ./ 2
        G = Ze' * Ze
        ZW = Ze' * We
        between = AZ .- We * G
        between .-= Ze * (G \ (Ze' * between))
        γ = norm(G - I)
        Δ = ZAZ .+ G * (TE.(M) - RE(s) * I) * G .- G * ZW' .- ZW * G
        sZ = (RE(s) * (1 - γ)^2 - norm(Δ)) / (1 + γ)
        coupling² = sum(abs2, between) / (1 - γ)
        ZAZ, -_upperBound(RealT, -sZ), _upperBound(RealT, coupling²)
    end
end

# A′'s plan: the path of q's (the whole quadratic, or blocks), made for A′'s
# structure, whose group on every block q's plan does not know.
_wallPlan(quadratic::Quadratic, ::Nothing)::BlockPlan = blockPlan(quadratic)
_wallPlan(quadratic::Quadratic, plan::BlockPlan)::BlockPlan =
    blockPlan(quadratic; path = _isChunked(plan) ? :blocks : :whole)

# The wall's span for solve and definiteCheck (`wall`): nothing, or n rows
# and at most n columns, on the quadratic's device (copied there, with a
# warning, from elsewhere), as an n × K matrix; refused with rule parts and
# with equalities, which the elimination does not hold.
function _checkWall(q::Quadratic, wall, operation::String
                    )::Union{Nothing, AbstractMatrix}
    wall === nothing && return nothing
    size(wall, 1) == q.n || throw(DimensionMismatch(
        "wall has $(size(wall, 1)) rows; expected n = $(q.n)"))
    1 <= size(wall, 2) <= q.n || throw(DimensionMismatch(
        "wall has $(size(wall, 2)) columns; expected 1 to n = $(q.n)"))
    q.rules === nothing || throw(ArgumentError(
        "$operation: the wall's span is not eliminated with rule parts"))
    _hasEqualities(q) && throw(ArgumentError(
        "$operation: the wall's span is not eliminated with equalities"))
    wall = _matchDevice(_deviceArray(q), wall, operation, "wall")
    return wall isa AbstractVector ? reshape(wall, :, 1) : wall
end
