# Preconditioned Lanczos (developer notes §7): the definite check with its
# congruence and confirming runs, and its helpers. The split certificate is
# in src/splitCertificate.jl.

function _definiteCheck(method::PreconditionedLanczos, q::Quadratic{T},
                        warmStart, rng, workspace::Workspace,
                        restricted::Union{Nothing, _Restricted} = nothing;
                        held::Union{Nothing, _Restricted} = nothing
                        )::EigenResult where {T}
    # Held to equalities: on the restricted quadratic
    # (src/solve/restricted.jl), the caller's when it keeps it. That check
    # comes back here with the restricted quadratic for q and, as `held`,
    # what restricts it: the congruence is held to the equalities'
    # directions (`_heldCongruence`).
    _hasEqualities(q) &&
        return _heldCheck(method, q, warmStart, rng, workspace, restricted)
    RealT = real(T)
    pointwiseNorm = _pointwiseNorm(q)
    # The rule terms' norms, for ‖A‖ and for the congruence at every shift,
    # from the norms no parameter changes, each formed once (a coupled
    # port's serves its rule's bound and its couplings').
    norms = _keptRuleNorms(q)
    ruleNorms = _ruleNorms(q, norms)
    normA = _normBound(q, pointwiseNorm, ruleNorms; norms)
    # In the problem's precision: a Float64 target would promote the
    # confirming runs, and the returned vector, of a Float32 problem.
    target = RealT(method.tolerance) * normA
    # Decreases of the shift below this may be rounding: 100ε‖A‖ bounds the
    # error of a Rayleigh quotient computed from products with A.
    resolvable = max(target, _dependenceThreshold(RealT) * normA)
    # With couplings the congruence comes from the factorization of P − σ at
    # every shift; without, from D.
    coupled = method.preconditioner === :diagonal && q.pointwise !== nothing
    pairs = coupled ? _pairEigen(q, workspace) : nothing  # for every shift
    d = (method.preconditioner === :diagonal && q.D !== nothing && !coupled) ?
        q.D.diag : nothing
    # The floor's scale is d_max (with couplings the row-sum bound on
    # ‖D + Ξ‖), or ‖A‖ for a zero diagonal, or 1 for A = 0 (where a zero
    # floor would make M_σ^(−1/2) infinite).
    dMax = d === nothing ? zero(RealT) : _maxAbs(d)
    scale = coupled ? (pointwiseNorm > 0 ? pointwiseNorm :
                       normA > 0 ? normA : one(RealT)) :
            d === nothing ? zero(RealT) :
            dMax > 0 ? dMax : normA > 0 ? normA : one(RealT)
    floor = RealT(method.smallDiagonal) * scale
    factorizationError = 0.0

    # The start: the lowest Ritz vectors of the start block, and the Rayleigh
    # quotient of the first as the first shift.
    start, θ, products = _startBlock(q, method.blockSize, warmStart, rng)
    σ = RealT(first(θ))
    best, bestResidual = start[:, 1:1], RealT(Inf)
    status = :maxIterations
    confirming = false
    # The lower end a confirming run that found nothing below certifies: its
    # shift, or lower by its rounding (the exit test below).
    lowerBound = RealT(-Inf)
    iterations = 0
    # Whether the last run went without its congruence, which could not be
    # held to a quadratic's equalities (`held`), for the result's details.
    refused = false
    while iterations < method.maxIterations
        iterations += 1
        # The run's shift: σ, or for a confirming run σ − resolvable, where
        # Sylvester's law turns "no negative Ritz value" into "no eigenvalue
        # below σ − resolvable" (see the exit test below).
        σRun = confirming ? σ - resolvable : σ
        if coupled
            factor = _factorPointwise(q, σRun, method.pointwise; pairs,
                                      workspace)
            factorizationError = max(factorizationError, factor.backwardError)
            scaling = inv.(sqrt.(max.(abs.(factor.d), floor)))
            q.rules === nothing || _scaleRuleRows!(scaling, q, ruleNorms)
            F = _Congruence(q, factor, scaling, σRun, nothing)
        else
            scaling = d === nothing ? nothing :
                      inv.(sqrt.(max.(abs.(d .- σRun), floor)))
            q.rules === nothing || scaling === nothing ||
                _scaleRuleRows!(scaling, q, ruleNorms)
            F = _Congruence(q, nothing, scaling, σRun, nothing)
        end
        if held !== nothing && scaling !== nothing
            F = _heldCongruence(F, held, workspace)
            refused = F.held === nothing
        end

        θ₁, x̃, Nx̃, ritzVectors, runProducts, normN =
            _lanczosRun(X̃ -> _applyN(F, X̃, workspace), _toTilde(F, start),
                        method, workspace; exhaustive = confirming)
        products += runProducts
        # xᴴ(A − σRun)x = x̃ᴴNx̃ = θ₁, so the Rayleigh quotient of A at x is
        # σRun + θ₁/‖x‖². Outside a confirming run (σRun = σ) it is ≤ σ, since
        # the start block contains the previous x, whose quotient is σ.
        x = _fromTilde(F, x̃)
        x² = sum(abs2, x)
        λNext = σRun + θ₁ / x²
        xNext = x ./ sqrt(x²)
        # (A − σRun)x = F⁻ᴴNx̃, so the residual of A needs no new product.
        residual = norm(_residualMap(F, Nx̃) .+ (σRun - λNext) .* x) / sqrt(x²)
        quotient = λNext
        if residual <= target
            # Confirm with a fresh product, against the Rayleigh quotient of
            # xNext that it gives: the quotient minimizes the residual, and
            # it rounds at the scale of xNext's own product. The shift λNext
            # is the same quotient in exact arithmetic but is computed through
            # the Krylov basis, whose products with A round at ε‖A‖; it steers
            # the iteration and is never reported.
            AxNext = applyA(q, xNext)
            quotient = _rayleighQuotient(xNext, AxNext)
            residual = norm(AxNext .- quotient .* xNext)
            products += 1
        end
        if confirming && λNext >= σRun
            # A run at σ − resolvable, carried to invariance from fresh
            # random directions, found no negative eigenvalue of N (θ₁ ≥ 0):
            # by Sylvester's law no eigenvalue of A lies below σ − resolvable,
            # so σ is λ_min to within resolvable (the tolerance, or what
            # products with A resolve). It has converged if some vector met
            # the residual tolerance; otherwise the tolerance is out of reach.
            # Run at σ itself, the test accepted a decrease of up to
            # resolvable, which a congruence can produce from far above
            # λ_min: warm-started on a higher eigenvector, it returned that
            # eigenvalue as converged.
            # The run's lowest Ritz vector minimizes x̃ᴴNx̃/‖x̃‖², which is
            # xᴴ(A − σRun)x/‖F⁻¹x‖², the quotient of the pencil and not of
            # A: where nothing lies below σRun it can be another eigenvector,
            # one that F⁻¹ stretches (where M_σ is large) while the confirmed
            # one sits where it is small (developer notes §7, "The
            # confirming run's vector"). It replaces the confirmed vector
            # only where its own quotient is as low, to resolvable.
            residual <= target && quotient <= σ + resolvable &&
                ((best, bestResidual) = (xNext, residual))
            status = bestResidual <= target ? :converged : :stagnated
            # The test is exact to the rounding of the run's Ritz values,
            # δ = 100ε‖N‖, and x̃ᴴNx̃ ≥ −δ‖x̃‖² is xᴴ(A − σRun)x ≥ −δ‖F⁻¹x‖²:
            # no eigenvalue of A lies below σRun − δ‖F⁻¹‖². For a congruence
            # of unit range that is the products' rounding, which
            # `resolvable` holds; one of large range (a diagonal entry at
            # the floor under a factored part that is not small there)
            # raises it above, and the lower end is then σ less that
            # rounding (developer notes §7).
            rounding = _dependenceThreshold(RealT) * RealT(normN) *
                       _congruenceNorm(F, RealT)
            lowerBound = min(σRun, σ - rounding)
            break
        end
        # The new vector replaces the best one even when λNext ≥ σ: that is
        # rounding, at which the quotients cannot rank the two vectors, while
        # the new one, from the larger space, usually has the smaller
        # residual (keeping the old one instead stagnated where this
        # converges).
        best, bestResidual = xNext, residual
        # Confirm that the vector is the lowest, with a run from fresh random
        # directions, once it is an eigenpair to the tolerance, or once a run
        # finds no decrease: θ₁ ≥ 0 is impossible in exact arithmetic (the
        # start block contains x, whose pencil quotient is 0), so it means
        # rounding dominates and a restart would only regenerate the same
        # subspace. Otherwise restart from the lowest Ritz vectors at the new
        # shift.
        confirming = residual <= target || λNext >= σ
        start = confirming ?
                hcat(best, _randomBlock(rng, _prototype(q), T, q.n,
                                        method.blockSize)) :
                _fromTilde(F, ritzVectors)
        σ = λNext
    end
    # λ is reported as the Rayleigh quotient of w, from a product with w (for
    # a converged result it repeats the in-loop product), not as the last
    # shift, which rounds at ε‖A‖: on graded subset-sum Lagrangians the shift
    # was off the quotient of its own vector by up to 4e-4 at κ = 0.5 and
    # 3.5e7 at κ = 1, both below ε‖A‖ but far above the rounding of the
    # quotient.
    Aw = applyA(q, best)
    λ = _rayleighQuotient(best, Aw)
    residual = normA > 0 ? Float64(norm(Aw .- λ .* best) / normA) : 0.0
    # A confirmed fixed point whose final residual meets the tolerance has
    # converged. The in-loop test measures the residual through M_σ, whose
    # rounding can stay above a residual the final product resolves (graded
    # problems at tolerances below ε: 1e-26 against a tolerance of 1e-18).
    status === :stagnated && residual <= method.tolerance &&
        (status = :converged)
    bracket, negativeCount, coreRank =
        _lanczosSign(method, q, (lowerBound, λ), pointwiseNorm, normA,
                     workspace)
    # A lower end above λ, a Rayleigh quotient, is refuted by it (a rounding
    # beyond the one allowed for at the confirmation): where no count
    # decided, none is certified then.
    negativeCount === nothing && bracket[1] > bracket[2] &&
        (bracket = (RealT(-Inf), bracket[2]))
    return EigenResult(λ, vec(best), residual, status, iterations,
                       products + 1, negativeCount, factorizationError,
                       coreRank, bracket,
                       refused ? (; preconditioner = :refused) : (;))
end

# The sign of λ_min where Lanczos's bracket (its lower end from the
# confirming run, λ) does not resolve it (developer notes §7): where a
# confirmed bracket meets the window ±singularTolerance·d_max, the
# structured counts of `InertiaCount` decide, one below +window and, if it
# finds eigenvalues, one below −window. The upper end λ is a Rayleigh
# quotient from products, right to their rounding 100ε‖A‖ only (normA is
# the run's ‖A‖), so it meets the window wherever it lies within that
# rounding of it; the lower end, the confirming shift or the run's rounding
# below the converged one, lies `resolvable` (at least that rounding) below
# the converged shift already. Returns the bracket, narrowed by the counts,
# the count of negative eigenvalues below −window (0 when none lies below
# +window) and the core's rank; the bracket as it is and nothing for both
# counts where no count was needed or possible (rule parts, no diagonal, or
# `signCounts = false`).
function _lanczosSign(method::PreconditionedLanczos, q::Quadratic{T},
                      bracket::Tuple, pointwiseNorm::Real, normA::Real,
                      workspace::Workspace)::Tuple where {T}
    RealT = real(T)
    lo, hi = bracket
    window = RealT(method.singularTolerance) * RealT(pointwiseNorm)
    rounding = _dependenceThreshold(RealT) * RealT(normA)
    (method.signCounts && q.rules === nothing && pointwiseNorm > 0 &&
     -Inf < lo < window && hi > -window - rounding) ||
        return bracket, nothing, nothing
    systems = _signSystems(method, q, workspace)
    # The counts certify their side of the window. The ends they leave are
    # the products': the confirming shift below and λ, a Rayleigh quotient,
    # above, each right to a product's rounding only, which in this regime
    # (d_max ≪ ‖A‖) exceeds the window. An end that contradicts a count is
    # that rounding: λ below the lower end, or with no eigenvalue below it,
    # which one count more finds. A bound the counts certify takes its
    # place, −window where they found an eigenvalue below it, and otherwise
    # the direct methods' bound from the structure (`_bracket`). Both ends
    # then hold λ_min to the window. A count that is not certified
    # (developer notes §6, "Certified counts") certifies no end: an upper end
    # that a count does not certify takes the structure's bound, the other
    # ends stay the products' where it would have moved them, and the count
    # of negative eigenvalues is nothing.
    above = _countBelow(systems, window)
    if _noneBelow(above)                             # λ_min ≥ +window
        lo, negativeCount = max(lo, window), 0
        (hi < lo || (isfinite(hi) && !_someBelow(_countBelow(systems, hi)))) &&
            (hi = max(lo, RealT(last(_bracket(systems)))))
    else
        below = _countBelow(systems, -window)
        negativeCount = _certainValue(below)
        if _someBelow(below)                         # λ_min < −window
            (hi < -window && _someBelow(_countBelow(systems, hi))) ||
                (hi = -window)
            lo > hi && (lo = min(hi, RealT(first(_bracket(systems)))))
        elseif _noneBelow(below) && _someBelow(above)   # in the window
            lo, hi = max(lo, -window), min(hi, window)
            lo > hi && ((lo, hi) = (-window, window))
        elseif _noneBelow(below)                     # not below −window
            lo = max(lo, -window)
            hi < lo && (hi = max(lo, RealT(last(_bracket(systems)))))
        elseif _someBelow(above)                     # below +window
            hi = min(hi, window)
            lo > hi && (lo = min(hi, RealT(first(_bracket(systems)))))
        end
    end
    return (lo, hi), negativeCount, systems.coreRank[]
end

# The structured counts that decide the sign below the products' resolution:
# `InertiaCount`'s shifted systems at the run's tolerance and factorization.
function _signSystems(method::PreconditionedLanczos, q::Quadratic,
                      workspace::Workspace)::_ShiftedSystems
    counter = InertiaCount(real(eltype(q));
                           singularTolerance = method.singularTolerance,
                           pointwise = method.pointwise,
                           smallPivot = method.smallPivot)
    return _ShiftedSystems(q, counter, _subWorkspace(workspace, :sign))
end

# The start: an orthonormal block of `blockSize` columns (at most n), the
# warm start when given, filled up with random vectors orthogonal to it,
# rotated to its Ritz vectors by Rayleigh–Ritz (a larger warm start is
# reduced to its lowest `blockSize` Ritz vectors). Returns the Ritz vectors,
# their Ritz values and the number of products taken.
function _startBlock(q::Quadratic{T}, blockSize, warmStart,
                     rng)::Tuple{AbstractMatrix, AbstractVector, Int} where {T}
    proto = _prototype(q)
    target = min(blockSize, q.n)
    X = warmStart === nothing ? _zerosLike(proto, T, q.n, 0) :
        _orthonormalize(_copyAs(T, _asMatrix(warmStart)))
    X = _randomFill(X, rng, proto, T, q.n, target)
    θ, Y = _rayleighRitz(X, applyA(q, X))
    keep = min(target, size(Y, 2))
    return multiply(X, _onDeviceOf(X, Y[:, 1:keep])), θ[1:keep], size(X, 2)
end

# The orthonormal block X (n × k) filled up to `target` columns with random
# vectors from `rng`, each fill projected out of X and orthonormalized: the
# end of every start (`_startBlock`; the Davidson methods' `_davidsonStart`
# and `_shiftInvertStart`, src/rules/). A fill loses the columns that fail
# the dependence test, so five attempts, a guard: one filled every block
# measured in Float64 and ComplexF64; in Float32 a block that fills the
# space took a second about once in 300 of Lanczos's fills and none a third
# (developer notes §9, 2026-12-12), and a fill of the whole space of 200 a
# second in 885 of 1000 of the Davidson methods' starts and a third in one
# (§11).
function _randomFill(X::AbstractMatrix, rng, proto, ::Type{T}, n::Integer,
                     target::Integer)::AbstractMatrix where {T}
    for attempt in 1:5
        size(X, 2) >= target && break
        X = hcat(X, _orthonormalize(_projectOut(
            _randomBlock(rng, proto, T, n, target - size(X, 2)), X)))
    end
    return X
end

# Project the columns of V out of the span of the orthonormal block X
# (twice).
function _projectOut(V, X)::AbstractMatrix
    for pass in 1:2
        V = V .- multiply(X, multiply(X', V))
    end
    return V
end

# The congruence F of a Lanczos run at the shift σ (σRun above): x = F x̃ and
# N = Fᴴ(A − σ)F, with the residual mapped back by (A − σ)x = F⁻ᴴNx̃. Without
# couplings F = M^(−1/2) is a diagonal, `scaling` (nothing for M = I), so
# Fᴴ = F and F⁻ᴴ = F⁻¹. With couplings F = T⁻ᴴ max(|D_T|, floor)^(−1/2) from
# the factorization P − σ = T D_T Tᴴ, `scaling` being that inverse square
# root.
_scaled(::Nothing, X)::AbstractVecOrMat = X
_scaled(s, X)::AbstractVecOrMat = s .* X
_unscaled(::Nothing, X)::AbstractVecOrMat = X
_unscaled(s, X)::AbstractVecOrMat = X ./ s

# x = F x̃, x̃ = F⁻¹x, and F⁻ᴴ.
_fromTilde(F::_Congruence, X̃)::AbstractMatrix =
    F.factor === nothing ? _scaled(F.scaling, X̃) :
    _applyTInverseAdjoint(F.factor, F.q, F.scaling .* X̃)
_toTilde(F::_Congruence, X)::AbstractMatrix =
    F.factor === nothing ? _unscaled(F.scaling, X) :
    _applyTAdjoint(F.factor, F.q, X) ./ F.scaling
_residualMap(F::_Congruence, Ỹ)::AbstractMatrix =
    F.factor === nothing ? _unscaled(F.scaling, Ỹ) :
    _applyT(F.factor, F.q, Ỹ ./ F.scaling)

# ‖F⁻¹‖², which turns a bound on N into one on A − σ (xᴴ(A − σ)x = x̃ᴴNx̃
# with x̃ = F⁻¹x): 1 for M = I, the largest entry of M = scaling⁻² without
# couplings, and with them the norm of F⁻ᴴF⁻¹ = T max(|D_T|, floor) Tᴴ, 1.1
# times a power estimate from `iterations` applications from a start of its
# own (the run's random numbers are not drawn on).
function _congruenceNorm(F::_Congruence, ::Type{RealT};
                         iterations::Integer = 20)::RealT where {RealT}
    F.scaling === nothing && return one(RealT)
    F.factor === nothing && return RealT(inv(minimum(F.scaling))^2)
    v = _randomBlock(Xoshiro(0), _prototype(F.q), eltype(F.q), F.q.n, 1)
    estimate = zero(RealT)
    for iteration in 1:iterations
        v = _residualMap(F, _toTilde(F, v ./ norm(v)))
        estimate = RealT(norm(v))
    end
    return RealT(1.1) * estimate
end

# The congruence held to the directions of the equalities of `restricted`
# (developer notes §7, "Lanczos's congruence held"), for a run on its
# restricted quadratic: x = F x̃ is a direction exactly where x̃ is
# orthogonal to Fᴴ times the equalities' columns, the scaled span, whose
# orthonormal basis F̂ the congruence then keeps, so that the run's operator
# is
#
#     Ñ = P̃ Fᴴ(A − σ)F P̃ + F̂F̂ᴴ,    P̃ = I − F̂F̂ᴴ,
#
# N on the scaled directions and 1 on the scaled span (`_applyN`). It is a
# congruence of the restricted operator still: for x a direction,
# xᴴ(A − σ)x = x̃ᴴÑx̃ with x̃ = F⁻¹x, and the span adds positive values
# alone, so that Sylvester's law and the exit test read as they do, with
# ‖Ñ‖ for ‖N‖. Scaled columns that are dependent to rounding have no such
# basis: the run then goes without a congruence, on the restricted
# operator itself. (`base` has a scaling; without one there is nothing to
# hold.)
function _heldCongruence(base::_Congruence, restricted::_Restricted,
                         workspace::Workspace)::_Congruence
    scaled = _congruenceAdjoint(base, restricted.F, workspace)
    basis = _orthonormalColumns(scaled)
    (basis === nothing || size(basis, 2) < size(scaled, 2)) &&
        return _Congruence(base.q, nothing, nothing, base.σ, nothing)
    return _Congruence(base.q, base.factor, base.scaling, base.σ, basis)
end

# Fᴴ Y for the congruence x = F x̃: the scaling's rows, after T⁻¹ with
# couplings (x = T⁻ᴴ(s .* x̃)).
function _congruenceAdjoint(F::_Congruence, Y::AbstractMatrix,
                            workspace::Workspace)::AbstractMatrix
    F.factor === nothing && return _scaled(F.scaling, Y)
    inner = _transform!(similar(Y, _transformEltype(F.factor, Y), size(Y)...),
                        F.factor, F.q.pointwise, Y, :inverse, workspace)
    return F.scaling .* inner
end

# N X̃ = Fᴴ(A − σ)F X̃ (one product with A per column). The intermediate blocks
# live in the workspace; the result is new, as it joins the basis's image NV.
# Held to the directions of a quadratic's equalities (`_heldCongruence`),
# ÑX̃: the scaled span taken off the block, the product, the span taken off
# again, and what was taken off first put back, five thin products more.
function _applyN(F::_Congruence, X̃, workspace::Workspace)::AbstractMatrix
    F.held === nothing && return _applyCongruence(F, X̃, workspace)
    F̂ = F.held
    onSpan = multiply(F̂', X̃)
    inner = _scratch(workspace, :lanczosHeld, X̃,
                     promote_type(eltype(F̂), eltype(X̃)), size(X̃)...)
    inner .= X̃
    multiply!(inner, F̂, onSpan, -1, true)
    NX = _applyCongruence(F, inner, workspace)
    multiply!(NX, F̂, multiply(F̂', NX), -1, true)
    return multiply!(NX, F̂, onSpan, true, true)
end

function _applyCongruence(F::_Congruence, X̃,
                          workspace::Workspace)::AbstractMatrix
    if F.factor === nothing
        X = F.scaling === nothing ? X̃ :
            (_scratch(workspace, :lanczosX, X̃,
                      promote_type(eltype(F.scaling), eltype(X̃)),
                      size(X̃)...) .= F.scaling .* X̃)
    else
        scaled = _scratch(workspace, :lanczosScaled, X̃,
                          promote_type(eltype(F.scaling), eltype(X̃)),
                          size(X̃)...)
        scaled .= F.scaling .* X̃
        X = _transform!(_scratch(workspace, :lanczosX, X̃,
                                 _transformEltype(F.factor, scaled),
                                 size(X̃)...),
                        F.factor, F.q.pointwise, scaled, :inverseAdjoint,
                        workspace)
    end
    AX = applyA!(_scratch(workspace, :lanczosProduct, X,
                          promote_type(eltype(F.q), eltype(X)), size(X)...),
                 F.q, X)
    F.factor === nothing || return _shiftedInFactorBasis(F, AX, X, workspace)
    return F.scaling === nothing ? AX .- F.σ .* X :
           F.scaling .* (AX .- F.σ .* X)
end

# F.scaling .* T⁻¹(AX − σX), the coupled case of `_applyN`.
function _shiftedInFactorBasis(F::_Congruence, AX, X,
                               workspace::Workspace)::AbstractMatrix
    shifted = _scratch(workspace, :lanczosShifted, AX,
                       promote_type(eltype(AX), typeof(F.σ), eltype(X)),
                       size(AX)...)
    shifted .= AX .- F.σ .* X
    Z = _transform!(_scratch(workspace, :lanczosFactorBasis, AX,
                             _transformEltype(F.factor, shifted),
                             size(AX)...),
                    F.factor, F.q.pointwise, shifted, :inverse, workspace)
    return F.scaling .* Z
end

# One run of block Lanczos with full reorthogonalization on the Hermitian
# operator `applyN`, from the block X̃₀: the basis V, its image NV and the
# projected matrix VᴴNV are extended block by block. The run ends when the
# lowest Ritz pair has converged (‖Nx̃ − θx̃‖ ≤ innerTolerance·|θ|, or to the
# rounding level), when the Krylov space is invariant (the next block
# vanishes to the rounding level), or at krylovDimension; with `exhaustive`,
# only the last two end it. Returns the lowest Ritz pair (θ, x̃, Nx̃), the
# lowest blockSize Ritz vectors, the number of products, and the largest
# magnitude of the Ritz values, ‖N‖ on the run's space. V and NV grow in
# workspace buffers, exactly as `hcat` would form them.
function _lanczosRun(applyN, X̃₀, method::PreconditionedLanczos,
                     workspace::Workspace = Workspace(); exhaustive::Bool
                     )::Tuple{Real, AbstractMatrix, AbstractMatrix,
                              AbstractMatrix, Int, Real}
    RealT = real(eltype(X̃₀))
    V = _orthonormalize(X̃₀)
    NV = applyN(V)
    products = size(V, 2)
    projected = Array(multiply(V', NV))
    projected = (projected + projected') / 2
    newest = NV
    while true
        values, G = hermitianEigen(projected)    # Ritz values, coefficients
        θ₁ = values[1]
        # The rounding level, relative to ‖N‖.
        rounding = _dependenceThreshold(RealT) * maximum(abs, values)
        full = size(V, 2) + method.blockSize > method.krylovDimension
        # The lowest Ritz pair and its convergence, which only a run that is
        # not exhaustive reads before it returns: an exhaustive (confirming)
        # run, the longest, forms the pair once, at its return.
        x̃ = Nx̃ = nothing
        converged = false
        if !exhaustive || full
            x̃, Nx̃ = _lowestRitzPair(V, NV, G)
            converged = norm(Nx̃ .- θ₁ .* x̃) <=
                        max(method.innerTolerance * abs(θ₁), rounding)
        end
        # The next block: N times the newest block, orthogonal to the basis;
        # columns that vanish to the rounding level mean an invariant
        # subspace. Its normalization scales up the small difference of
        # nearly parallel columns, and with it what the projection left
        # along the basis, so the block is projected again while it overlaps
        # the basis (`_reprojected`): a run that goes on from a block which
        # overlaps it by 10⁻¹¹ has a singular basis two blocks later, and
        # Ritz values that are none (developer notes §7, "The run's blocks,
        # against the basis").
        next = nothing
        if !full && (exhaustive || !converged)
            next = _projectOut(newest, V)
            alive = findall(>(rounding), _columnNorms(next))
            next = isempty(alive) ? nothing :
                   _reprojected(V, _orthonormalize(next[:, alive]))
            next !== nothing && size(next, 2) == 0 && (next = nothing)
        end
        if next === nothing
            x̃ === nothing && ((x̃, Nx̃) = _lowestRitzPair(V, NV, G))
            keep = min(method.blockSize, size(G, 2))
            ritzVectors = multiply(V, _onDeviceOf(V, G[:, 1:keep]))
            return θ₁, x̃, Nx̃, ritzVectors, products, maximum(abs, values)
        end
        Nnext = applyN(next)
        products += size(next, 2)
        VᴴNnext = Array(multiply(V', Nnext))
        nextᴴNnext = Array(multiply(next', Nnext))
        projected = [projected VᴴNnext;
                     VᴴNnext' (nextᴴNnext + nextᴴNnext') / 2]
        V = _appendColumns(workspace, :krylovBasis, V, next;
                           capacity = method.krylovDimension)
        NV = _appendColumns(workspace, :krylovImage, NV, Nnext;
                            capacity = method.krylovDimension)
        newest = Nnext
    end
end

# The lowest Ritz vector x̃ = Vg and its image Nx̃ = NVg, g the first column
# of the Ritz coefficients G.
function _lowestRitzPair(V::AbstractMatrix, NV::AbstractMatrix,
                         G::AbstractMatrix)::Tuple
    g = _onDeviceOf(V, G[:, 1:1])
    return multiply(V, g), multiply(NV, g)
end

# [V next] as `hcat` forms it (the promoted element type, the same values),
# as a view of a workspace buffer that `role` keeps per element type and
# grows by doubling, to `capacity` columns at most where that holds [V next]
# (a run's Krylov dimension, which its basis never exceeds): V is the run's
# first block, which is copied in, or already a view of that buffer. Its
# columns are contiguous, so products read the view as they would the
# matrix.
function _appendColumns(workspace::Workspace, role, V::AbstractMatrix,
                        next::AbstractMatrix;
                        capacity::Integer = typemax(Int))::AbstractMatrix
    T = promote_type(eltype(V), eltype(next))
    n, k, b = size(V, 1), size(V, 2), size(next, 2)
    key = (role, T, typeof(_storage(next)).name.wrapper)
    buffer = get(workspace.arrays, key, nothing)
    inBuffer = buffer !== nothing && V isa SubArray && parent(V) === buffer
    if buffer === nothing || size(buffer, 1) != n || size(buffer, 2) < k + b
        doubled = 2 * (buffer === nothing ? 0 : size(buffer, 2))
        columns = max(k + b, min(doubled, capacity))
        grown = similar(_storage(next), T, n, columns)
        copyto!(view(grown, :, 1:k), V)
        workspace.arrays[key] = buffer = grown
    elseif !inBuffer
        copyto!(view(buffer, :, 1:k), V)
    end
    copyto!(view(buffer, :, k+1:k+b), next)
    return view(buffer, :, 1:k+b)
end
