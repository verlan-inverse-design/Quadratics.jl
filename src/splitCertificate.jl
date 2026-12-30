# The split certificate (developer notes §7): a lower bound on λ_min(A) from
# products with A alone that is tight relative to λ_min, for definite checks
# near the wall, where a Lanczos run's bracket is resolved only relative to
# ‖A‖; and the certificate carried from a nearby operator, whose
# complement's bound moves down by no more than the operator does. The
# types are in src/types/.

"""
    SplitLanczos(T = Float64; lanczos, clusterRatio, augmentations, tightness,
                 roundingUnits, lanczosFirst)

The definite check by the split certificate (developer notes §7), from
products with A alone. A cluster Q of k orthonormal directions at the bottom
of the spectrum (Lanczos's eigenvector, from the warm start, with the warm
start's own directions, such as the fields of the wall sources, and the
directions that augment it, below) splits A in the basis [Q, Q⊥] as

    A = [E Bᴴ; B C],   E = QᴴAQ = diag(θ),   B = (I − QQᴴ)AQ,

from k products. The lifted operator A + τQQᴴ (τ = ‖A‖) has no eigenvalue
above λ_min(C) at its bottom (Cauchy's interlacing: on Q⊥ it is C), so the
lower end γ of a [`PreconditionedLanczos`](@ref) run's bracket on it bounds
λ_min(C) below; with the cluster lifted out of the way, γ is of the order of
the spectrum's next gap, and Lanczos's resolution, relative to ‖A‖, costs it
little. Then A ⪰ [E Bᴴ; B γI], and

    λ_min(A) ≥ ℓ, the largest ℓ < γ with E − ℓI − BᴴB/(γ − ℓ) ⪰ 0,

found by a search on k × k matrices: about θ₁ − ‖b₁‖²/(γ − θ₁), with b₁ the
residual of the bottom Ritz pair (Kato and Temple's bound, with the gap
certified), tight relative to θ₁ where the cluster holds the bottom of the
spectrum and b₁² ≪ θ₁γ: Lanczos's residual, at its tolerance, is far below
what its own bracket needs (developer notes §7). E and BᴴB carry allowances
for the products' rounding, `roundingUnits`·ε·‖A‖·√k each, so that ℓ is a
lower bound to rounding, as Lanczos's own bracket is. A Ritz value within
that allowance of zero or below it gives no positive bound, and the lifted
run is not made (below it, A is indefinite).

With a warm start the cluster is first formed from Lanczos's eigenvector and
the warm start's directions together: at a wall's face the bottom of the
spectrum holds as many eigenvalues below Lanczos's resolution as the face's
dimension, which a dual loop's fields span and augmentations would add one
at a time. Where that bound is not tight the cluster of Lanczos's vector
alone is tried as well (first, with `lanczosFirst`); every bound is valid,
and the best is kept. The lower end reported is the better of ℓ and the
first Lanczos run's own (its confirming shift, or its structured counts
where `signCounts` let them decide), with that run's `negativeCount` and
`coreRank`.

Options (ε = `eps(real(T))`):

- `lanczos = PreconditionedLanczos(T; signCounts = false)`: the runs, on A
  from the warm start for the cluster, and on the lifted operator for γ.
- `clusterRatio = 1e4`: the cluster keeps the Ritz vectors with
  θᵢ ≤ clusterRatio·max(θ₁, roundingUnits·ε·‖A‖); the others stay in C,
  where the lifted run sees them, since the bound would couple them to C's
  bottom.
- `augmentations = 8`: where ℓ < (1 − tightness)·θ₁, the lifted run's
  eigenvector, a direction near the bottom that the cluster does not cover,
  joins the cluster and the bound is formed again, at most this many times
  (a wall's face of eight eigenvalues, of which the fields held seven,
  needed one more round than two allowed: developer notes §7).
- `tightness = 0.01`: the share of θ₁ the bound may lose before a direction
  is added.
- `roundingUnits = 100`: the allowance, in units of ε‖A‖ per direction, as
  for Lanczos's resolution.
- `lanczosFirst = false`: with a warm start, a first round of Lanczos's
  vector alone, with no augmentation, before the seeded cluster, and that
  start's augmentations after it, from the first round's lifted vector,
  where neither bound is tight. Inside a wall that round is tight, where
  the seeded cluster, whose directions need not have small residuals, can
  take every augmentation; at a wall's face it costs one lifted run
  (developer notes §7).

The result: λ = θ₁ and w = q₁, the bottom Ritz pair from the cluster's
products (or the lifted run's vector and its Rayleigh quotient where that is
lower), the bracket (ℓ, λ) with ℓ never below the Lanczos run's own lower
end, the lifted run's status, and in `details` the split, `details.split`:
Q and AQ on the device, θ, BᴴB and QᴴQ (k × k, with the allowance in BᴴB),
γ, the allowance on E, the augmentations made, the cluster's `start`
(`:seeded` or `:lanczos`) and how the seeded cluster's search ended,
`seeded` (`:tight`, `:loose`, or `:none` where it formed no bound: no warm
start, a first round tight before it, or a Ritz value within the
allowance), from which
[`certificates`](@ref) bounds the dual's correction by the split rather than
by ℓ alone. Where the Lanczos run's structured counts certified a sign
below the products' resolution, of which θ₁ is rounding, and λ lies below
the run's lower end, or below its upper end with no eigenvalue below λ by
a count, the run's estimate, vector and upper end are the result's.
Without a positive ‖A‖ it is the Lanczos check.
"""
SplitLanczos(T::Type{<:Number} = Float64;
             lanczos = PreconditionedLanczos(T; signCounts = false),
             clusterRatio = 1e4, augmentations = 8, tightness = 0.01,
             roundingUnits = 100, lanczosFirst = false)::SplitLanczos =
    SplitLanczos(lanczos, clusterRatio, augmentations, tightness,
                 roundingUnits, lanczosFirst)

"""
    CarriedSplit(fresh, from, moved; share = 0.5, foldLoss = 0.02)

The definite check by a split certificate carried from a nearby operator
(developer notes §7, "The carried split"), with the split `fresh`, a
[`SplitLanczos`](@ref), made where the carry decides nothing. `from` is
the result of a check whose split certified an operator A′ (or its
`details.split`): a cluster Q₀ and γ ≤ λ_min of A′ on Q₀'s complement.
`moved` bounds how far the operator has moved down since,
A − A′ ⪰ −`moved`·I for the quadratic checked now, the rounding of both
assemblies included: ‖A − A′‖₂ is such a bound, and for a change with a
structure, such as a Lagrangian's `directionQuadratic!`, the lower end of
its [`spectrumBounds`](@ref), negated, is a sharp one (where the change
[`hasNormBound`](@ref): a rule's norm estimated from products bounds
nothing). On Q₀'s complement A is then at least γ′ = γ − `moved` (Weyl).
With S a working space of orthonormal columns that holds Q₀, N its part
outside Q₀, and the products AS, A splits in the basis [S, S⊥] as

    A = [H Rᴴ; R C],   H = SᴴAS,   R = (I − SSᴴ)AS,

and the bound on Q₀'s complement, [H_NN R_Nᴴ; R_N C] ⪰ γ′I, is by its Schur
complement a bound on C,

    C ⪰ γ′I + R_N(H_NN − γ′I)⁻¹R_Nᴴ:

the complement is stiff where the directions joined to the cluster couple
to it, so a direction that is not soft costs the bound nothing (in the
split's own bound, with γ′I alone, it has to leave the cluster). Then
λ_min(A) ≥ ℓ, the bottom of [H Rᴴ; R C] with that bound in C's place (a
matrix of twice the working space's dimension), from products with S alone
and no Lanczos run; and λ_min(A) ≤ θ₁, the space's bottom Ritz value. The
bracket (ℓ, θ₁) holds on either side of zero: beyond the wall it certifies
the negative eigenvalue, with the Ritz vector for its direction. The
working space grows in stages, each made only while the bracket is wider
than (1 − `share`) of |θ₁| (inside the wall ℓ ≥ `share`·min(θ₁, γ′) is
enough, the most that γ′ allows):

1. Q₀ alone (its k₀ products);
2. Q₀ and the warm start's directions (a product each);
3. the residual of the space's bottom Ritz pair, a product each,
   `fresh.augmentations` times at most.

Where the bracket is that tight the carry stands. The certificate to carry
on is then the cluster of the space's lowest Ritz vectors, the fewest whose
complement keeps (1 − `foldLoss`) of γ′ by the same bound; the rest of the
working space folds back into the complement (the directions that the
bottom of the spectrum has turned away from), so the cluster follows a
wall's face as it turns and does not grow with the steps. Where the carry
does not stand (the bound moved to zero, a step too long for the working
space), the certificate is refreshed: one lifted Lanczos run, the split's,
for the cluster of the working space's Ritz vectors within
`fresh.clusterRatio` of the bottom gives a new γ, and the carry is made
from it in the same working space. Where that does not stand either (a
point at the wall, or one below the products' resolution), the check is
the fresh one from its own start, whose result this then is.

The products' rounding enters as for the split: the blocks H and R as
computed are those of an operator within 3·`fresh.roundingUnits`·ε‖A‖√k of
A (k the working space's dimension), γ′ and ℓ are each lowered by that,
and a θ₁ within it of zero decides nothing.

The result is a split's: λ = θ₁ with its vector, the bracket (ℓ, θ₁), the
`products` of every stage and run, and `details.split` as
[`SplitLanczos`](@ref) gives it, for the cluster carried on and its
complement's bound, with `start` `:carried` or `:refreshed` (or the fresh
check's): the next check carries from it, on either side of the wall, and
[`certificates`](@ref) bounds the dual's correction by it. No sign counts
are made (`negativeCount` and `coreRank` are `nothing`). A `from` without
a split's certificate (no `details.split`, or one whose γ is not positive)
makes the check the fresh one.
"""
function CarriedSplit(fresh::SplitLanczos, from, moved::Real;
                      share::Real = 0.5,
                      foldLoss::Real = 0.02)::CarriedSplit
    split = from isa EigenResult ? get(from.details, :split, nothing) : from
    certified = split !== nothing && haskey(split, :Q) &&
                haskey(split, :γ) && size(split.Q, 2) > 0 &&
                isfinite(split.γ) && split.γ > 0
    return certified ?
           CarriedSplit(fresh, split.Q, split.γ, moved, share, foldLoss) :
           CarriedSplit(fresh, nothing, -Inf, moved, share, foldLoss)
end

function _definiteCheck(method::SplitLanczos, q::Quadratic{T}, warmStart,
                        rng, workspace::Workspace,
                        restricted::Union{Nothing, _Restricted} = nothing;
                        held::Union{Nothing, _Restricted} = nothing
                        )::EigenResult where {T}
    # Held to equalities: the split of the restricted quadratic
    # (src/solve/restricted.jl), whose cluster lies on S's directions; the
    # caller's when it keeps it. (`held`: on that quadratic, for the
    # congruence of Lanczos's run where its method holds it.)
    _hasEqualities(q) &&
        return _heldCheck(method, q, warmStart, rng, workspace, restricted)
    RealT = real(T)
    normA = normBound(q)
    normA > 0 ||
        return _definiteCheck(method.lanczos, q, warmStart, rng, workspace;
                              held)
    unit = RealT(method.roundingUnits) * eps(RealT) * normA
    # The cluster's first direction: Lanczos's eigenvector, from the warm
    # start. The bound is θ₁ − ‖b₁‖²/(γ − θ₁) to first order, so the residual
    # b₁ must be small against √(θ₁γ): a start's own vectors (perturbed
    # eigenvectors, fields at a nearby point) need not be, Lanczos's are.
    first = _definiteCheck(method.lanczos, q, warmStart, rng, workspace;
                           held)
    products, iterations = first.products, first.iterations
    first.w === nothing && return first
    single = _orthonormalColumns(_copyAs(T, reshape(first.w, :, 1)))
    single === nothing && return first
    # The cluster seeded with the warm start's directions as well: on a dual
    # loop's slot they are its fields, one step of inverse iteration on the
    # bottom of the spectrum, whose face at the wall holds as many
    # eigenvalues below Lanczos's resolution as the moment's rank, more than
    # augmentations add one at a time. A direction that is not soft leaves
    # by its Ritz value; one whose residual is not small weakens the bound,
    # and the cluster of Lanczos's vector alone is tried then. Every round's
    # bound is valid, and the best is kept.
    seeded = warmStart === nothing ? nothing :
             _orthonormalColumns(hcat(single, _copyAs(T, warmStart)))
    # With `lanczosFirst`, a first round of Lanczos's vector alone comes
    # before the seeded cluster, and that start's augmentations after it,
    # resumed from the first round's lifted vector: inside the wall that
    # round is tight, where the seeded cluster's directions, with residuals
    # far from small, can take every augmentation (developer notes §7).
    stages = seeded === nothing || size(seeded, 2) == 1 ? (:lanczos,) :
             method.lanczosFirst ? (:firstRound, :seeded, :resumed) :
             (:seeded, :lanczos)
    split, firstRound, seededEnd = nothing, nothing, :none
    for stage in stages
        found = if stage === :seeded
            _splitRounds(method, q, seeded, unit, normA, rng, workspace)
        elseif stage === :lanczos
            _splitRounds(method, q, single, unit, normA, rng, workspace)
        elseif stage === :firstRound
            firstRound = _splitRounds(method, q, single, unit, normA, rng,
                                      workspace; augmentations = 0)
        else
            widened = _resumedCluster(method, firstRound)
            widened === nothing && break
            _splitRounds(method, q, widened, unit, normA, rng, workspace;
                         rounds = 1)
        end
        products += found.products
        iterations += found.iterations
        start = stage === :seeded ? :seeded : :lanczos
        # How the seeded cluster's search ended, where it formed a bound
        # (below the allowance it decides the sign alone).
        stage === :seeded && found.lifted !== nothing &&
            (seededEnd = found.tight ? :tight : :loose)
        (split === nothing || found.ℓ > split.ℓ) &&
            (split = merge(found, (; start)))
        found.tight && break
    end
    (; Q, θ, γ, δE, B, ℓ, lifted, rounds) = split
    λ, w = θ[1], _unitFirstColumn(Q)
    residual = Float64(norm(B[:, 1]) / normA)
    if lifted !== nothing && lifted.w !== nothing && lifted.λ < λ
        # The lifted run's vector lies below the cluster's: its Rayleigh
        # quotient for A, from a product, is the better upper end.
        Aw = applyA(q, lifted.w)
        products += 1
        quotient = real(dot(lifted.w, Aw))
        if quotient < λ
            λ, w = quotient, lifted.w
            residual = Float64(norm(Aw .- quotient .* w) / normA)
        end
    end
    # The lower end is the better of the split's and the first run's own (its
    # confirming shift, or its structured counts, where they decided). A
    # confirming shift above the cluster's lowest Ritz value, an upper bound
    # on λ_min to δE, is refuted by it (Lanczos's test at that shift rounded
    # the other way) and gives no lower end; counts are the structure's and
    # stand, below.
    status = lifted === nothing ? first.status : lifted.status
    firstLower = RealT(first.bracket[1])
    first.negativeCount === nothing && firstLower > λ + δE &&
        (firstLower = RealT(-Inf))
    lower = max(min(ℓ, λ), firstLower)
    upper = λ
    # Below the products' resolution (a subset-sum corner, whose sign only
    # the first run's counts decide) the cluster's Ritz values are rounding:
    # the smallest can fall below a lower end that the counts certified, or
    # between it and λ_min. The first run's upper end holds λ_min to the
    # window (`_lanczosSign`), so only a value below it is in doubt, and a
    # count settles that, the counts set up once more (a compression). The
    # first run's ends and estimate stand where the value lies below the
    # lower end or the count does not find an eigenvalue below it (finds
    # none, or is not certified: developer notes §6, "Certified counts"), as
    # Lanczos's own do against its counts.
    if λ < lower || (first.negativeCount !== nothing &&
                     λ < first.bracket[2] &&
                     !_someBelow(_countBelow(
                         _signSystems(method.lanczos, q, workspace), λ)))
        upper = max(lower, RealT(first.bracket[2]))
        λ, w = clamp(RealT(first.λ), lower, upper), first.w
        residual = first.residual
    end
    factorizationError = max(first.factorizationError,
                             lifted === nothing ? 0.0 :
                                                  lifted.factorizationError)
    details = _splitDetails(split, γ, rounds, split.start; seeded = seededEnd)
    return EigenResult(λ, vec(copy(w)), residual, status, iterations,
                       products, first.negativeCount, factorizationError,
                       first.coreRank, (lower, upper), (; split = details))
end

function _definiteCheck(method::CarriedSplit, q::Quadratic{T}, warmStart,
                        rng, workspace::Workspace,
                        restricted::Union{Nothing, _Restricted} = nothing
                        )::EigenResult where {T}
    # Held to equalities, the check is made afresh: the restricted
    # quadratic's σ moves with ‖A‖, and the bound on the operator's move
    # says nothing of it (developer notes §7, "Equalities by products").
    _hasEqualities(q) && return _heldCheck(method.fresh, q, warmStart, rng,
                                           workspace, restricted)
    RealT = real(T)
    fresh = method.fresh
    normA = normBound(q)
    (method.Q !== nothing && normA > 0) ||
        return _definiteCheck(fresh, q, warmStart, rng, workspace)
    size(method.Q, 1) == q.n || throw(DimensionMismatch(
        "the carried cluster has $(size(method.Q, 1)) rows; expected " *
        "n = $(q.n)"))
    unit = RealT(fresh.roundingUnits) * eps(RealT) * normA
    # An orthonormal basis of the carried cluster's span (its own columns
    # are orthonormal to the rounding of every carry before this one, which
    # must not add up); a cluster that loses a direction to that certifies
    # nothing.
    Q₀ = _orthonormalColumns(_copyAs(T, _matchDevice(
        _deviceArray(q), method.Q, "definiteCheck", "the carried cluster")))
    (Q₀ !== nothing && size(Q₀, 2) == size(method.Q, 2)) ||
        return _definiteCheck(fresh, q, warmStart, rng, workspace)
    start = warmStart === nothing ? nothing : _copyAs(T, warmStart)
    # The carry: the cluster's products, then the stages, with the bound
    # of its complement less the operator's move (and the allowance for a
    # cluster that spans the certificate's to rounding).
    k₀ = size(Q₀, 2)
    space = (; S = Q₀, AS = applyA(q, Q₀), k₀, products = k₀,
             iterations = 0, rounds = 0)
    γ = RealT(method.γ) - RealT(method.moved) - unit * sqrt(RealT(k₀))
    carried = _carryStages(method, q, space, γ, start, :carried, unit, normA)
    carried.result === nothing || return carried.result
    (; S, AS, products, iterations, rounds) = carried.space
    (; Θ, Z, allowance) = carried.model
    if abs(Θ[1]) > allowance
        # The certificate refreshed: the lifted run of the split for the
        # working space's soft Ritz vectors (beyond the wall, those below
        # zero and within the split's ratio of the rounding unit above
        # it), and the carry from its bound in the same space, the other
        # Ritz vectors outside the cluster.
        soft = Θ .<= RealT(fresh.clusterRatio) * max(Θ[1], unit)
        ritz = _onDeviceOf(S, Z[:, vcat(findall(soft), findall(.!soft))])
        S, AS, k₀ = multiply(S, ritz), multiply(AS, ritz), count(soft)
        lifted = _liftedRun(fresh, q, S[:, 1:k₀], normA, rng, workspace)
        products += lifted.products
        iterations += lifted.iterations
        space = (; S, AS, k₀, products, iterations, rounds)
        γ = RealT(lifted.bracket[1]) - unit
        refreshed = _carryStages(method, q, space, γ, nothing, :refreshed,
                                 unit, normA)
        refreshed.result === nothing || return refreshed.result
        products = refreshed.space.products
    end
    result = _definiteCheck(fresh, q, warmStart, rng, workspace)
    return _withCounts(result, iterations, products)
end

# =============================================================================
# Helpers
# =============================================================================

# The split's rounds from a cluster Q (`_definiteCheck` of `SplitLanczos`):
# the Ritz pairs of A on Q, the cluster kept to the Ritz values within
# `clusterRatio` of the bottom one, the allowances, the lifted run's γ and
# the bound ℓ; while ℓ loses more than `tightness` of θ₁, the lifted run's
# eigenvector joins the cluster, until the rounds, counted from `rounds`
# (the augmentations that Q holds already), reach `augmentations`. Returns
# the last round's split, its lifted run, the rounds, whether the bound is
# tight (or no positive bound exists: θ₁ within the allowance), and the
# products and iterations spent.
function _splitRounds(method::SplitLanczos, q::Quadratic{T}, Q::AbstractMatrix,
                      unit::Real, normA::Real, rng, workspace::Workspace;
                      augmentations::Integer = method.augmentations,
                      rounds::Integer = 0)::NamedTuple where {T}
    RealT = real(T)
    products, iterations = 0, 0
    local AQ, θ, BB, G, δE, γ, ℓ, lifted, B, tight
    while true
        AQ = applyA(q, Q)
        products += size(Q, 2)
        θ, Q, AQ = _ritzPairs(Q, AQ)
        # The cluster: the bottom Ritz values, the rest left to C.
        cluster = findall(<=(RealT(method.clusterRatio) * max(θ[1], unit)), θ)
        (; Q, AQ, θ, B, BB, G, δE) =
            _splitBlocks(θ[cluster], Q[:, _indexSet(Q, cluster)],
                         AQ[:, _indexSet(AQ, cluster)], unit)
        if θ[1] <= δE
            # A Ritz value within the allowance: no positive bound, and the
            # lifted run is not made; below it, A is indefinite.
            lifted, γ, ℓ, tight = nothing, RealT(-Inf), RealT(-Inf), true
            break
        end
        lifted = _liftedRun(method, q, Q, normA, rng, workspace)
        products += lifted.products
        iterations += lifted.iterations
        γ = RealT(lifted.bracket[1])
        ℓ = _splitBound(θ .- δE, G, BB, γ)
        tight = ℓ >= (1 - RealT(method.tightness)) * θ[1]
        (tight || rounds >= augmentations || lifted.w === nothing) && break
        # A direction near the bottom that the cluster does not cover.
        rounds += 1
        widened = _orthonormalColumns(hcat(Q, reshape(lifted.w, :, 1)))
        widened === nothing && break
        Q = widened
    end
    return (; Q, AQ, θ, BB, G, γ, δE, B, ℓ, lifted, rounds, tight, products,
            iterations)
end

# The cluster of a first round of Lanczos's vector alone (`_splitRounds`
# with no augmentation) widened by its lifted run's eigenvector, the
# cluster of that start's second round, to resume its augmentations after
# the seeded cluster's; `nothing` where the method allows none or the round
# gave no new direction.
function _resumedCluster(method::SplitLanczos,
                         found::NamedTuple)::Union{Nothing, AbstractMatrix}
    (method.augmentations > 0 && found.lifted !== nothing &&
     found.lifted.w !== nothing) || return nothing
    return _orthonormalColumns(hcat(found.Q, reshape(found.lifted.w, :, 1)))
end

# The lifted run of a split (developer notes §7): Lanczos's check of
# A + τQQᴴ, τ = ‖A‖, whose bracket's lower end bounds A on the complement
# of the cluster Q. The lift is √(τ/c)Q with the core cI, c the largest
# core norm of q's factored part: it joins a factor group of the same
# support, and normBound, ‖C‖ times the stacked ‖U‖², then grows by τ (a
# core τI made it τ times ‖U‖², 10¹¹ on a subset-sum Lagrangian, and the
# lifted run's resolution with it).
function _liftedRun(method::SplitLanczos, q::Quadratic{T}, Q::AbstractMatrix,
                    normA::Real, rng,
                    workspace::Workspace)::EigenResult where {T}
    RealT = real(T)
    k = size(Q, 2)
    τ = RealT(normA)
    c = q.lowRank === nothing ? zero(RealT) : _coreNorm(q.lowRank, RealT)
    c > 0 || (c = one(RealT))
    core = _onDeviceOf(Q, Matrix{T}(c * I, k, k))
    lift = Quadratic{T}(q.n; lowRank = LowRank(sqrt(τ / c) .* Q, core),
                        blockSizes = q.layout.sizes)
    liftedQ = weightedSum([one(RealT), one(RealT)], [q, lift])
    return _definiteCheck(method.lanczos, liftedQ, nothing, rng, workspace)
end

# The stages of a carry (`_definiteCheck` of `CarriedSplit`): from the
# working space `space` (S and AS on the device, the first k₀ columns of S
# the cluster of the certificate, with the products, the lifted runs'
# iterations and the augmentations so far) and the bound γ of A on that
# cluster's complement, the bound of the space's model; while it does not
# stand, the start's directions and then the residuals of the bottom Ritz
# pair join the space. Returns the result where the carry stands, its
# split labelled `label` (`nothing` otherwise), the space as it ends, and
# its model. Without a positive γ there is no bound, and the space ends
# with the start's directions joined, for a refresh.
function _carryStages(method::CarriedSplit, q::Quadratic{T},
                      space::NamedTuple, γ::Real, start, label::Symbol,
                      unit::Real, normA::Real)::NamedTuple where {T}
    RealT = real(T)
    fresh = method.fresh
    share = RealT(method.share)
    (; S, AS, k₀, products, iterations, rounds) = space
    certified = isfinite(γ) && γ > 0
    joined = start === nothing
    augmented = 0
    local model, bound, stands
    while true
        model = _spaceModel(S, AS, RealT(unit))
        bound = certified ? _carriedBound(model, k₀, RealT(γ), normA) :
                            nothing
        θ₁ = model.Θ[1]
        # The bracket (ℓ, θ₁) holds λ_min on either side of zero. It stands
        # where it is within (1 − share) of θ₁: inside the wall no more is
        # asked of ℓ than the complement's bound allows, and ℓ is positive.
        stands = bound === nothing ? false :
                 θ₁ > model.allowance ?
                 bound.ℓ > 0 && bound.ℓ >= share * min(θ₁, bound.ceiling) :
                 θ₁ < -model.allowance && bound.ℓ >= (2 - share) * θ₁
        # Decided; or at the wall, to the products' allowance.
        (stands || abs(θ₁) <= model.allowance) && break
        N = nothing
        if !joined
            joined = true
            N = _outsideColumns(S, start)
        end
        if N === nothing
            (bound !== nothing && augmented < fresh.augmentations) || break
            # The residual of the space's bottom Ritz pair.
            z = _onDeviceOf(S, reshape(model.Z[:, 1], :, 1))
            N = _outsideColumns(S, multiply(AS, z) .- θ₁ .* multiply(S, z))
            N === nothing && break
            augmented += 1
        end
        AN = applyA(q, N)
        products += size(N, 2)
        S, AS = hcat(S, N), hcat(AS, AN)
    end
    rounds += augmented
    space = (; S, AS, k₀, products, iterations, rounds)
    stands || return (; result = nothing, space, model)
    # The cluster carried on: the fewest of the lowest Ritz vectors whose
    # complement keeps (1 − foldLoss) of the most a complement can have,
    # which every Ritz value below that needs; the rest of the space folds
    # into the complement.
    (; Θ, Z) = model
    k = length(Θ)
    floor = (1 - RealT(method.foldLoss)) * bound.ceiling
    kept = clamp(count(<(floor), Θ), 1, k)
    γkept = _complementBound(bound, Θ, kept)
    while γkept < floor && kept < k
        kept += 1
        γkept = _complementBound(bound, Θ, kept)
    end
    ritz = _onDeviceOf(S, Z[:, 1:kept])
    cluster = _clusterBound(multiply(S, ritz), multiply(AS, ritz), γkept,
                            RealT(unit))
    (; Q, θ, B) = cluster
    # The bound: the space's, or the cluster's own as a split's where that
    # is the better (both hold).
    ℓ = max(bound.ℓ, cluster.ℓ)
    λ = θ[1]
    details = _splitDetails(cluster, γkept, rounds, label)
    result = EigenResult(λ, _unitFirstColumn(Q),
                         Float64(norm(B[:, 1]) / normA),
                         :converged, iterations + rounds, products, nothing,
                         0.0, nothing, (min(ℓ, λ), λ), (; split = details))
    return (; result, space, model)
end

# The model of a working space (developer notes §7, "The carried split"):
# for orthonormal columns S and their products AS, the projected operator
# H = SᴴAS with its Ritz pairs (Θ ascending, Z); a factor L of the
# residual's Gram, LᴴL = RᴴR for R = AS − SH, so that R = PL for
# orthonormal columns P of S's complement; and the allowance for the
# products' rounding, 3·unit·√k: H and R as computed are the blocks of an
# operator within it of A. The factor comes from the Gram of R's unit
# columns, which resolves every column to ε of its own norm: the Gram of R
# itself resolves them to ε of the largest, and a soft Ritz vector's
# residual beside a stiff direction's (10⁻³ beside 10⁷) is lost there, its
# coupling and the bound's validity with it. On the host but for R's Gram.
function _spaceModel(S::AbstractMatrix, AS::AbstractMatrix,
                     unit::RealT)::NamedTuple where {RealT <: Real}
    H = _onHost(multiply(S', AS))
    H = hermitianPart(H)
    R = AS .- multiply(S, _onDeviceOf(S, H))
    ρ = _columnNorms(R)
    ρ = ifelse.(ρ .> 0, ρ, one(eltype(ρ)))
    R = R ./ _deviceRow(R, ρ)
    RR = _onHost(multiply(R', R))
    Θ, Z = hermitianEigen(H)
    Λ, W = hermitianEigen(hermitianPart(RR))
    L = (sqrt.(max.(Λ, zero(RealT))) .* W') .* transpose(ρ)
    return (; H, Θ, Z, L, allowance = 3 * unit * sqrt(RealT(size(S, 2))))
end

# The carry's bound in a working space (developer notes §7, "The carried
# split"): with A ⪰ γ on the complement of the space's first k₀ directions
# and N the others, the operator of the model's blocks, within the
# allowance of A, is at least γ′ = γ − allowance there, so that its block
# on the space's complement is at least
#
#     C_γ = γ′I + L_N(H_NN − γ′I)⁻¹L_Nᴴ
#
# in the coordinates of the residual's factor L (where C is γ′I on the
# rest of the complement). Returns the bound ℓ on λ_min(A), with C_γ, the
# coupling LZ of the Ritz vectors, γ′, the allowance and the most a bound
# from them can be, `ceiling` = γ′ − allowance, for `_complementBound`;
# nothing where there is no bound: a ceiling that is not positive, or
# products that contradict the bound carried (H_NN ⪰ γ′I fails, or the
# stiffness exceeds what ‖A‖ allows), as after a move larger than `moved`.
function _carriedBound(model::NamedTuple, k₀::Integer, γ::RealT,
                       normA::Real)::Union{Nothing, NamedTuple} where {
                           RealT <: Real}
    (; H, Θ, Z, L, allowance) = model
    k = length(Θ)
    γ′ = γ - allowance
    ceiling = γ′ - allowance
    ceiling > 0 || return nothing
    corner = Matrix{eltype(H)}(γ′ * I, k, k)
    if k > k₀
        N = k₀+1:k
        D = H[N, N] - γ′ * I
        d, V = hermitianEigen(hermitianPart(D))
        d[1] > 0 || return nothing
        Y = L[:, N] * V
        stiffness = (Y ./ transpose(d)) * Y'
        _largestEigenvalue(stiffness) <= 4 * normA || return nothing
        corner += hermitianPart(stiffness)
    end
    bound = (; corner, LZ = L * Z, γ′, allowance, ceiling)
    return (; ℓ = _complementBound(bound, Θ, 0), bound...)
end

# The bound of A on the complement of a working space's `kept` lowest Ritz
# vectors, from a carry's bound (`_carriedBound`): the bottom of
# [Θ_r (LZ_r)ᴴ; LZ_r C_γ] for the other Ritz pairs r, capped at γ′ (the
# rest of the space's complement), less the allowance. With none kept it
# bounds λ_min(A).
function _complementBound(bound::NamedTuple, Θ::AbstractVector,
                          kept::Integer)::Real
    (; corner, LZ, γ′, allowance) = bound
    rest = kept+1:length(Θ)
    coupling = LZ[:, rest]
    M = [Matrix(Diagonal(Θ[rest])) coupling'; coupling corner]
    return min(γ′, _smallestEigenvalue(M)) - allowance
end

# The split of a cluster X from its products AX, on its device: its Ritz
# pairs, the residual B = AX − Xθ, the Grams with the products' allowance
# (as `_splitRounds` forms them), and the bound ℓ for the complement's
# bound γ (−Inf for a bottom Ritz value within the allowance).
function _clusterBound(X::AbstractMatrix, AX::AbstractMatrix, γ::RealT,
                       unit::RealT)::NamedTuple where {RealT <: Real}
    blocks = _splitBlocks(_ritzPairs(X, AX)..., unit)
    (; θ, G, BB, δE) = blocks
    ℓ = θ[1] > δE ? _splitBound(θ .- δE, G, BB, γ) : RealT(-Inf)
    return (; blocks..., ℓ)
end

# The blocks of a cluster's split from its Ritz pairs (θ ascending, Q, AQ on
# the device): the residual B = AQ − Qθ, the Gram G = QᴴQ (the identity to
# rounding), and BᴴB with the products' allowance (`_allowedGram`) for
# δE = unit·√k.
function _splitBlocks(θ::AbstractVector, Q::AbstractMatrix,
                      AQ::AbstractMatrix, unit::Real)::NamedTuple
    δE = unit * sqrt(oftype(unit, length(θ)))
    B = AQ .- Q .* _deviceRow(Q, θ)
    G = _onHost(multiply(Q', Q))
    BB = _allowedGram(_onHost(multiply(B', B)), δE)
    return (; Q, AQ, θ, B, BB, G, δE)
end

# The split certificate of a check's details (`details.split`, which a
# `CarriedSplit` carries): the cluster's blocks (`_splitBlocks`), the bound
# γ of A on the cluster's complement, the augmentations, how the split
# started, and how the seeded cluster's search ended (`:tight`, `:loose`,
# or `:none` where it formed no bound).
_splitDetails(blocks::NamedTuple, γ::Real, rounds::Integer, start::Symbol;
              seeded::Symbol = :none)::NamedTuple =
    (; blocks.Q, blocks.AQ, blocks.θ, blocks.BB, blocks.G, γ, blocks.δE,
     augmentations = rounds, start, seeded)

# A residual's Gram BᴴB with the allowance for the products' rounding, δE
# on the cluster's Ritz values and 2δE on a residual's norm (developer
# notes §7).
function _allowedGram(BB::AbstractMatrix, δE::Real)::AbstractMatrix
    BB = hermitianPart(BB)
    δB = 2 * δE
    largest = max(_largestEigenvalue(BB), zero(δE))
    return BB + (2 * sqrt(largest) * δB + δB^2) * I
end

# The part of the columns of W outside the span of the orthonormal columns
# of S, with orthonormal columns, on the device: unit columns, S projected
# out twice, the columns left with less than √ε of their norm dropped
# (they are inside the span, to what products resolve), then an
# orthonormal basis, with S projected out of it once more. Nothing where
# nothing is left.
function _outsideColumns(S::AbstractMatrix, W::AbstractMatrix
                         )::Union{Nothing, AbstractMatrix}
    RealT = real(eltype(W))
    norms = _columnNorms(W)
    nonzero = findall(x -> isfinite(x) && x > 0, norms)
    isempty(nonzero) && return nothing
    W = W[:, _indexSet(W, nonzero)] ./ _deviceRow(W, norms[nonzero])
    size(S, 2) == 0 && return _orthonormalColumns(W)
    W = _projectOut(W, S)
    outside = findall(>(sqrt(eps(RealT))), _columnNorms(W))
    isempty(outside) && return nothing
    N = _orthonormalColumns(W[:, _indexSet(W, outside)])
    N === nothing && return nothing
    return _orthonormalColumns(N .- multiply(S, multiply(S', N)))
end

# The largest ℓ < γ found with E − ℓG − BB/(γ − ℓ) ⪰ 0 for E = diag(θ)
# (developer notes §7): the bottom of M = [E Bᴴ; B γI], with
# ‖x‖² = aᴴGa + ‖c‖² for x = Qa + c, c ⟂ Q, a lower bound on λ_min(A) when
# A ⪰ M. The margin λ_min(E − ℓG − BB/(γ − ℓ)) decreases in ℓ below γ,
# where it has a pole when BB ≠ 0, and the search is `_schurBound`'s. −Inf
# for a γ that is not finite.
function _splitBound(θ::AbstractVector{RealT}, G::AbstractMatrix,
                     BB::AbstractMatrix, γ::Real)::RealT where {RealT}
    isfinite(γ) || return RealT(-Inf)
    γ = RealT(γ)
    E = Matrix(Diagonal(θ))
    margin(ℓ) = ℓ >= γ ? RealT(-Inf) :
                _smallestEigenvalue((E - ℓ * G) - BB / (γ - ℓ))
    b² = max(_largestEigenvalue(BB), zero(RealT))
    return _schurBound(margin, minimum(θ), γ, b², maximum(abs, θ))
end

# The largest ℓ found below γ with margin(ℓ) ≥ 0, for the margin of a Schur
# complement: the bottom of S − ℓG − HᴴH/(γ − ℓ), less its allowances, with
# θ₁ the bottom of S on G and b² a bound of ‖HᴴH‖ on it (`_splitBound`;
# `_obliqueBound`, src/wallComplement.jl). The margin is negative above
# min(θ₁, γ), and not negative at the root of the 2 × 2 bound of norms,
# (θ₁ − ℓ)(γ − ℓ) = b², where G is the identity, which it is to rounding:
# the search starts from that root, lowered until the margin is met, and
# ends at the resolution of the margin's own rounding, 2ε of `scale`, the
# size of S's entries, or of the bracket's ends where they are larger
# (`_bracketedBound`). −Inf where γ or θ₁ is not finite.
function _schurBound(margin, θ₁::RealT, γ::RealT, b²::RealT,
                     scale::Real)::RealT where {RealT <: Real}
    hi = min(θ₁, γ)
    (isfinite(hi) && isfinite(γ)) || return RealT(-Inf)
    lo = min(((θ₁ + γ) - sqrt((γ - θ₁)^2 + 4 * b²)) / 2, hi)
    resolution = 2 * eps(RealT) * max(RealT(scale), abs(lo), abs(hi))
    return _bracketedBound(margin, lo, hi, resolution, γ)
end

# The largest point found where `margin` is not negative, a margin that is
# not negative far enough down and has a pole at `pole`, at hi or above it
# (`_schurBound`): the guess lo lowered until it is met (200 times at most;
# −Inf where it never is); then hi where it is met there (lo where hi is
# not above it); and otherwise a search between a point that is met and one
# that is not, until they are within `resolution` of each other, whose
# lower end is returned. Every point returned is met, whether or not the
# margin is monotone.
#
# The guess is lowered by twice the margin's shortfall where that is finite
# (a Schur complement's margin falls at the rate of G's bottom or faster,
# about one), by half a resolution at the least, and by twice the step
# before, so that a guess that rounding left just above the bound, or on
# the pole, stays beside it.
#
# The search's next point is the secant's, with the Illinois rule (the
# value at an end that two steps in a row keep is halved, so that both ends
# move), taken on the margin times its distance to the pole, which has no
# pole: for a Schur complement, the bottom of (γ − ℓ)(S − ℓG) − HᴴH. A
# point within half a resolution of an end, or outside the bracket, is
# taken half a resolution inside that end, and the point half a resolution
# below hi where the value at hi is not finite (the pole itself). After
# `secantSteps` such points the search takes midpoints, so that it ends
# within `secantSteps` evaluations of a bisection's count whatever the
# margin (developer notes §7, "The bound's search", has the counts).
function _bracketedBound(margin, lo::Real, hi::Real, resolution::Real,
                         pole::Real; secantSteps::Integer = 20)::Real
    below = margin(lo)
    step = max(resolution / 4, floatmin(typeof(resolution)) / 2)
    for attempt in 1:200
        below >= 0 && break
        step = max(2 * step, isfinite(below) ? -2 * below : zero(step))
        lo -= step
        below = margin(lo)
    end
    below >= 0 || return oftype(lo, -Inf)
    hi > lo || return lo
    above = margin(hi)
    above >= 0 && return hi
    below, above = (pole - lo) * below, (pole - hi) * above
    kept = 0                # the end that the last step kept: hi 1, lo −1
    iteration = 0
    # Every step takes a point inside the bracket, and from `secantSteps`
    # on its midpoint: the loop ends.
    while hi - lo > resolution
        mid = (lo + hi) / 2
        (mid <= lo || mid >= hi) && break
        x = mid
        if (iteration += 1) <= secantSteps
            x = isfinite(above) ?
                lo + (hi - lo) * (below / (below - above)) : hi
            x = isfinite(x) ? clamp(x, lo + resolution / 2,
                                    hi - resolution / 2) : mid
            lo < x < hi || (x = mid)
        end
        value = margin(x)
        if value >= 0
            kept == 1 && (above /= 2)
            lo, below, kept = x, (pole - x) * value, 1
        else
            kept == -1 && (below /= 2)
            hi, above, kept = x, (pole - x) * value, -1
        end
    end
    return lo
end

# The Ritz pairs of A on the span of the orthonormal columns Q, from AQ:
# their values θ (ascending) and the rotated Q and AQ.
function _ritzPairs(Q::AbstractMatrix, AQ::AbstractMatrix)::Tuple
    θ, V = _rayleighRitz(Q, AQ)
    Vd = _onDeviceOf(Q, V)
    return θ, multiply(Q, Vd), multiply(AQ, Vd)
end

# A dual's correction rᴴA⁻¹r by the split of a `SplitLanczos` check
# (developer notes §7): with a = Qᴴr, ρ = r − Qa and A ⪰ M = [E_ Bᴴ; B γI],
# E_ = diag(θ) − δE·I,
#
#     rᴴA⁻¹r ≤ rᴴM⁻¹r ≤ aᴴE_⁻¹a + (‖ρ‖ + ‖B‖‖E_⁻¹a‖)²/(γ − ‖B‖²/θ₁_),
#
# from M's block factorization on E_, with the Schur complement
# γ − BE_⁻¹Bᴴ ⪰ γ − ‖B‖²/θ₁_; a and ρ carry the rounding of their own
# formation, (k + 1)ε‖r‖. One value per column of R. Inf where the split does
# not bound (θ₁_ or the complement not positive).
function _splitCorrection(split::NamedTuple, R::AbstractMatrix)::Vector
    (; Q, θ, BB, γ, δE) = split
    RealT = real(eltype(θ))
    θlow = θ .- δE
    b² = max(_largestEigenvalue(BB), zero(RealT))
    schur = γ - b² / minimum(θlow)
    (minimum(θlow) > 0 && schur > 0 && isfinite(schur)) ||
        return fill(RealT(Inf), size(R, 2))
    a = _onHost(multiply(Q', R))
    ρ = _columnNorms(R .- multiply(Q, _onDeviceOf(Q, a)))
    slack = (size(Q, 2) + 1) * eps(RealT) .* _columnNorms(R)
    c = a ./ θlow
    # (√(aᴴE_⁻¹a) + slack/√θ₁_)² bounds the term for a moved by the slack.
    along = (sqrt.(max.(real.(vec(sum(conj.(a) .* c; dims = 1))), 0)) .+
             slack ./ sqrt(minimum(θlow))) .^ 2
    across = (ρ .+ slack .+ sqrt(b²) .* (_columnNorms(c) .+
                                         slack ./ minimum(θlow))) .^ 2
    return along .+ across ./ schur
end

# The first column of a cluster's Ritz basis, scaled to a unit vector as the
# other methods return theirs (Lanczos's and the Davidson methods'): the
# basis is orthonormal only to its rounding, which left ‖w‖ − 1 at 101ε on
# LAPACK in the split certificate's tests (n = 60).
function _unitFirstColumn(Q::AbstractMatrix)::AbstractVector
    w = Q[:, 1]
    return w ./ norm(w)
end

# The extreme eigenvalues of a small Hermitian matrix on the host, from its
# eigenvalues alone: a bound's search asks for one at every step.
_smallestEigenvalue(M::AbstractMatrix)::Real =
    first(hermitianEigenvalues(hermitianPart(M)))
_largestEigenvalue(M::AbstractMatrix)::Real =
    last(hermitianEigenvalues(hermitianPart(M)))
