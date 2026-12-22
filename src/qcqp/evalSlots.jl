# The operations on an evaluation slot of a Lagrangian: setting its
# multipliers, assembling, solving, the definite check, and computing the
# certificates, gradients, point errors and Hessians (developer notes §10).
#
# Operations on distinct evaluation slots in distinct workspaces may run
# concurrently (Threads.@spawn): each touches only its evaluation slot, the
# shared state read-only (the objective, the representatives, the compressed
# constraints, the wall sources) and its workspace, so the results are bit for
# bit those of the same calls in sequence. Each throws StaleEvalSlotError when
# the evaluation slot's stage is earlier than the one it needs: an evaluation
# slot's quadratic is valid only once it is assembled at its multipliers, and
# its moment factor once it is solved.

"""
    setMultipliers!(L, evalSlot, m)

Set the evaluation slot's multipliers (λ, ν) to `m`, M + M_ν entries in the
layout of [`multipliers`](@ref); an inactive multiplier must be zero (the λ
of an instance not yet written, the ν of a store not yet folded into). The
stage becomes `:multipliers`, the label `:unverified`, and the wall direction
is dropped as the current point's (it stays the Davidson methods' default
start, with the verification's vector that came with it,
[`definiteCheck!`](@ref)).
"""
function setMultipliers!(L::Lagrangian, evalSlot::Integer,
                         m::AbstractVector{<:Real})::Lagrangian
    s = _evalSlot(L, evalSlot)
    F = length(L.families)
    M, Mν = length(L.representatives), length(L.compressed)
    length(m) == M + Mν || throw(DimensionMismatch(
        "$(length(m)) multipliers; the layout has $(M + Mν): $M " *
        "representatives' λ, then $Mν compressed constraints' ν"))
    all(isfinite, m) || throw(ArgumentError("the multipliers must be finite"))
    for f in 1:F, i in 1:L.instances[f]
        j = L.offsets[f] + i
        L.written[j] || iszero(m[j]) || throw(ArgumentError(
            "λ of instance $i of family $f is inactive (its representative " *
            "has not been written), so it must be zero"))
    end
    for f in 1:F, j in 1:L.stores[f]
        k = L.storeOffsets[f] + j
        (L.folded[k] || iszero(m[M+k])) && continue
        why = _isScalar(L.families[f]) ?
              "family $f is a scalar constraint" :
              "store $j of family $f has not been folded into"
        throw(ArgumentError(
            "ν of store $j of family $f is inactive ($why), so it must be " *
            "zero"))
    end
    copyto!(s.multipliers, m)
    _invalidate!(s)
    return L
end

"""
    assemble!(L, evalSlot)

Assemble the evaluation slot's quadratic at its multipliers: each family's
combine rule writes Σᵢ λ_{f,i} R_{f,i} + Σⱼ ν_{f,j} Q_{f,j} into the
evaluation slot's copy of its structure, and the evaluation slot's plan sums
q₀ and those terms with weight one, and each scalar constraint with weight
λ_f. The multipliers enter the written components, which are rounded once
per instance and store; fixed columns, their offsets and the structures'
cores are copied, never rounded, and equal fixed columns are merged by the
plan. The stage becomes `:assembled`; the label stays, since the multipliers
do.
"""
function assemble!(L::Lagrangian, evalSlot::Integer)::Lagrangian
    s = _evalSlot(L, evalSlot)
    _assembleInto!(s.quadratic, s.plan, s.copies, L, s.multipliers, true)
    # A mixed slot's solves and checks run on its realification, made here
    # once per assembly (developer notes §3).
    isMixed(s.quadratic) && (s.realification = _realification(s.quadratic))
    s.stage = :assembled
    s.setup = nothing                # kept only while the slot is solved
    s.restricted = nothing           # formed again at its first use
    return L
end

"""
    solve!(L, evalSlot; workspace = 1, method = L.solveMethod,
           deflation = nothing, wall = nothing)

Solve the evaluation slot's assembled quadratic into its moment factor: x⊛
into x, and with wall sources the fields of the unit sources, Ŷ = A_λ⁻¹Ŵ,
from one setup (the combined [`solve!`](@ref)), in the Lagrangian's workspace
`workspace`. Keeps the certificates and returns the pair
`(stationary, fields)` of `SolveResult`s (`fields` is `nothing` without wall
sources); the stage becomes `:solved`. It needs the evaluation slot
assembled.

By default it checks nothing about definiteness, but it reports what its own
work happens to see: the label becomes `:violated` on a positive count of
negative eigenvalues at zero (the direct solve), or on a direction of
negative curvature with a negative Rayleigh quotient (conjugate gradients).
Conjugate gradients' unit direction is kept as the evaluation slot's wall
direction, a candidate wall source. A solve never sets `:verified`.
`deflation` is passed to the iterative solves, as in [`solve`](@ref): the
directions the iteration deflates, such as the slot's fields at an earlier
point; the direct solve ignores it. `wall` names the wall's span for the
solve to eliminate, as in [`solve`](@ref): n × K columns (or a vector)
on the Lagrangian's device that span A_λ's near-null space, such as the
slot's fields at an earlier point with its wall direction; conjugate
gradients solve its complement by products. A slot with rule parts, which
the elimination does not
hold, refuses it; a slot held to equalities takes it on S, the columns'
parts on S's directions. On a mixed layout the span is on the realified
rows, as the slot's vectors are, and a wall on complex coordinates takes
both of its realified columns (a direction and i times it: the
realification's eigenvalue is double).

The direct solve follows the Lagrangian's block plan ([`blockPlan`](@ref)`(L)`)
and keeps its setup with the evaluation slot while it is solved (the
compression, the factorization of the pointwise part, the partition and the
bordered system, each chunk's on the block path; with `wall`, those of the
quadratic with the span eliminated, and the span's Schur complement), in
storage the slot owns, so that [`hessian!`](@ref), [`hessianTimes!`](@ref),
the solve for a caller's right-hand sides (`solve!(Z, L, evalSlot, G)`) and
the direct definite checks build none of it again where they name the same
span (the same columns) or, as the solve, none; their results are those of
a fresh setup. Conjugate gradients with `wall` keep theirs too (the span's
basis, the quadratic held to its complement with its restricted quadratic,
and the span's Schur complement): the slot's later solves, Hessian and
products by conjugate gradients of the same options, to a tolerance no
tighter, go through it where they name the same span, and so does the
check on the wall's complement ([`WallComplement`](@ref)), which then
makes no solve of the span of its own.
"""
function solve!(L::Lagrangian, evalSlot::Integer; workspace::Integer = 1,
                method::SolveMethod = L.solveMethod,
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                wall::Union{Nothing, AbstractVecOrMat} = nothing
                )::Tuple{SolveResult, Union{Nothing, SolveResult}}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "solve!")
    K = length(L.μ)
    q = _structural(s)
    span = _slotWall(L, evalSlot, method, wall, "solve!")
    s.setup = nothing                  # until the solve has succeeded
    if method isa DirectSolve
        Ŷ, Ŵ = K == 0 ? (nothing, nothing) :
                         (view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K))
        # (A setup with the span takes no kept Gram matrix: the held
        # quadratic's groups are not the slot's.)
        stationary, fields, setup =
            _solveKeepingSetup!(s.x, Ŷ, q, Ŵ, method, ws, s.setupWorkspace;
                                plan = s.blockPlan, norms = _keptNorms(L, q),
                                keptGram = span === nothing ? _slotGram(s) :
                                                              nothing,
                                projector = _slotProjector(L, s), wall = span)
        s.setup = setup
    elseif span !== nothing
        # By products with the wall's span eliminated (src/solve/wall.jl):
        # one setup for both solves, kept as a direct solve's is.
        deflation = _checkDeflation(q, deflation, "solve!")
        setup = _wallSetup(method, q, span, s.setupWorkspace,
                           isMixed(q) ? nothing : s.blockPlan;
                           projector = _slotProjector(L, s), deflation)
        stationary = _wallSolve!(s.x, setup, q, nothing, ws;
                                 countSetup = true)
        fields = K == 0 ? nothing :
                 _wallSolve!(view(s.Ŷ, :, 1:K), setup, q,
                             view(L.Ŵ, :, 1:K), ws)
        s.setup = setup
    elseif (restricted = _slotRestricted(L, s, method)) !== nothing
        # Held to equalities, by products: on the slot's restricted
        # quadratic, kept from one call to the next while it is assembled.
        deflation = _checkDeflation(q, deflation, "solve!")
        if K == 0
            stationary = _heldSolve!(method, q, s.x, nothing, ws; deflation,
                                     restricted)
            fields = nothing
        else
            stationary, fields = _heldSolveBoth!(
                method, q, s.x, view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K), ws;
                deflation, restricted)
        end
    else
        # The slot's plan spares the iterative methods planning q again for
        # ‖A‖ (a mixed slot's is its realification's business).
        plan = isMixed(q) ? nothing : s.blockPlan
        if K == 0
            stationary = solve!(s.x, q; method, workspace = ws, deflation,
                                plan)
            fields = nothing
        else
            stationary, fields = solve!(s.x, view(s.Ŷ, :, 1:K), q,
                                        view(L.Ŵ, :, 1:K); method,
                                        workspace = ws, deflation, plan)
        end
    end
    s.stationary, s.fields = stationary, fields
    s.stage = :solved
    s.solves += 1
    count = stationary.negativeCount
    count !== nothing && count > 0 && (s.definiteness = :violated)
    for result in (stationary, fields)
        (result === nothing || result.direction === nothing) && continue
        # A unit vector, kept as the candidate source.
        copyto!(s.wall, result.direction)
        s.hasWall = s.hasLastWall = true
        quotient = real(sum(conj.(s.wall) .* applyA(q, s.wall)))
        quotient < 0 && (s.definiteness = :violated)
        break
    end
    return stationary, fields
end

"""
    solve!(Z, L, evalSlot, G; workspace = 1, method = L.solveMethod,
           deflation = nothing, wall = nothing)

Solve A_λ Z = G at an evaluation slot, for right-hand sides of the caller's
(`G` and `Z` n × N, or vectors for one right-hand side, on the Lagrangian's
device): the Hessian's columns of [`hessianColumns!`](@ref), for instance,
whose solves are the moment factor's derivatives in the multipliers.

A direct method on a quadratic without rule parts solves with the slot's
setup, the one its own solve kept when there is one with the same span
(`wall`, as in `solve!(L, evalSlot)`: the same columns, or none for a solve
without one; then nothing is compressed, partitioned or factored again but
the bordered matrix), by the bordered system of the energy split with one
step of refinement of the split, as [`hessianTimes!`](@ref) does: the
products gᴴz with columns along the factored directions keep their accuracy
(developer notes §10). With `wall` the split is that of the quadratic with
the span eliminated, and the span's part comes from its Schur complement.
The status is `:converged`, or `:singular` where the solution is not finite,
and the residual the largest ‖gⱼ − A_λzⱼ‖/(‖A_λ‖‖zⱼ‖ + ‖gⱼ‖), from one
product per column. An iterative method, and any method with rule parts or
with `Z` or `G` on another device, is `solve!(Z, q, G)` on the slot's
quadratic, with a setup of its own and the directions `deflation` deflated
(as in [`solve`](@ref)). Returns the `SolveResult`; `G` is not changed.
Needs the evaluation slot assembled.
"""
function solve!(Z::AbstractMatrix, L::Lagrangian{T}, evalSlot::Integer,
                G::AbstractMatrix; workspace::Integer = 1,
                method::SolveMethod = L.solveMethod,
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                wall::Union{Nothing, AbstractVecOrMat} = nothing
                )::SolveResult where {T}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    n = L.objective.n
    (size(G, 1) == n && size(Z) == size(G)) || throw(DimensionMismatch(
        "G and Z have sizes $(size(G)) and $(size(Z)); both are $n × N"))
    Base.mightalias(Z, G) && throw(ArgumentError("Z must not alias G"))
    _needStage(L, evalSlot, :assembled, "solve!")
    span = _slotWall(L, evalSlot, method, wall, "solve!")
    return _slotSolve!(Z, L, s, G, method, ws, deflation, span)
end

# One right-hand side, as vectors: the same solve on n × 1 views.
function solve!(z::AbstractVector, L::Lagrangian, evalSlot::Integer,
                g::AbstractVector; options...)::SolveResult
    r = solve!(reshape(z, :, 1), L, evalSlot, reshape(g, :, 1); options...)
    return _withSolution(r, z)
end

"""
    definiteCheck!(L, evalSlot; workspace = 1, method = L.eigenMethod,
                   warmStart = :auto, startPerturbation = 0.05,
                   rng = Xoshiro(0), wall = nothing)

The definite check of the evaluation slot's assembled quadratic, the only
operation that sets the labels `:verified` and `:singular`. Returns the
`EigenResult` and keeps it. With an eigenpair method (`DirectEigen`,
`PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`, `TwoPathDavidson`,
`ShiftInvertDavidson`, `CertifiedDavidson`) the eigenvector goes into the
evaluation slot's wall direction; with `InertiaCount` there is none, and the
wall direction is marked absent. It needs the evaluation slot assembled.

`warmStart` starts the iterative methods (the direct ones take no start). By
default (`:auto`) the Davidson methods start from the slot's last wall
direction, the eigenvector of its last check or a solve's direction of
negative curvature, found at the slot's earlier multipliers: in a dual loop
the bottom of the spectrum moves little from one point to the next. Where
the check that found it verified the rule side, its eigenvector the other
blocks' own (`details.ruleVector` of [`TwoPathDavidson`](@ref)), the slot
keeps that verification's vector too, and a method whose starting block
holds two vectors or more starts from both, as they are, so that the
verification starts near the rule side's bottom. A starting block of one
vector (`blockSize = 1`, or a `ShiftInvertDavidson` started by such a
method) is the wall direction plus `startPerturbation` times its norm along
a random unit vector, so that the start has a component along every
eigenvector, the new bottom one included; `rng` draws that direction and the
random vectors that fill a method's start, as in [`definiteCheck`](@ref). A
slot that has found no wall direction yet gives no start, and Lanczos
starts from [x Ŷ] when the evaluation slot is solved, and the split
certificate from [x Ŷ] and the slot's last wall direction.
`warmStart = nothing` starts every method from its own start; a vector or a
block of vectors with n rows on the quadratic's device (one elsewhere is
copied there, with a warning) starts it there, as in
[`definiteCheck`](@ref).

The label follows from the result:

- `:verified` if A_λ ≻ 0 is certified: the lower end of the result's bracket
  of λ_min above zero, or the status `:definite`;
- `:violated` if a negative eigenvalue is certified: the upper end below zero
  or a positive count below zero, or the status `:notConcave` (the
  eigenvector is then the wall direction, the candidate wall source);
- `:singular` otherwise: the result cannot resolve the sign, or the status is
  `:singular`.

`DirectEigen` certifies by its bisection bracket and its count at zero,
`PreconditionedLanczos` bounds λ_min above by the Rayleigh quotient of its
vector and, at a confirmed fixed point, below by the confirming run's shift
(less the rounding of its Ritz values where that is larger: `EigenResult`),
`SplitLanczos` and `CarriedSplit` below by a split (tight relative to
λ_min, where Lanczos's shift is resolved only relative to ‖A‖), and
`InertiaCount` by its counts. `TwoPathDavidson` (with rule parts,
developer notes §11) bounds λ_min only above: a negative λ labels the slot
`:violated`, and a positive one leaves it `:unverified`;
`ShiftInvertDavidson` does the same, unless its counts serve every rule
(each factored, and on a mixed layout one that factors its complex form only
within `ruleSchurLimit`; or there are no rule parts), when a closing count
bounds λ_min below and the slot is labelled as by `DirectEigen`'s bracket.
`CertifiedDavidson`, the default where a rule is known only by its
products, bounds it below by its certificate (the split's, or with
[`FilteredCertificate`](@ref) the filtered one's, which holds except with
the probability that [`definitenessFailureProbability`](@ref) returns), and
a lower end that does not reach above zero under a positive λ leaves the
slot `:unverified`, as for `TwoPathDavidson`, never `:singular`.

The direct methods follow the Lagrangian's block plan, as the slot's solve
does. `wall` names the wall's span for them to eliminate, as in
[`definiteCheck`](@ref) and as the slot's solve takes it (the slots that
refuse it there refuse it here): the counts are then those of the
complement and of the span's Schur complement, which resolve λ_min at the
wall where the structured counts alone cannot. [`WallComplement`](@ref)
takes it too, and checks A held to the span's complement by products and
bounds λ_min from that check and the span's Schur complement; the other
iterative methods ignore it.
On a solved evaluation slot the direct methods start from the setup its
direct solve kept (the compression, the pairs' eigendecompositions, and
where they hold at every shift the factorization of the pointwise part, each
chunk's on the block path; with `wall`, the span and those of the quadratic
with the span eliminated), when they compress with the same `coreTolerance`
and name the solve's span (the same columns, or none as the solve); their
results are those of a fresh start, bit for bit.
"""
function definiteCheck!(L::Lagrangian, evalSlot::Integer;
                        workspace::Integer = 1,
                        method::EigenMethod = L.eigenMethod,
                        warmStart = :auto,
                        startPerturbation::Real = 0.05,
                        rng::AbstractRNG = Xoshiro(0),
                        wall::Union{Nothing, AbstractVecOrMat} = nothing
                        )::EigenResult
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "definiteCheck!")
    span = _slotWall(L, evalSlot, method, wall, "definiteCheck!")
    # The caller's start is checked and read before the eigenvector is
    # written into the wall direction, which it may be.
    warmStart === :auto && (warmStart = _automaticStart(
        L, s, method, ws, rng, startPerturbation))
    # Without a kept setup the direct methods take the slot's block plan, as
    # its solve does, so that a fresh start gives what the kept setup gives,
    # from the Gram matrix the slot keeps (none with the span, whose
    # quadratic has other groups).
    systems = _keptSystems(s, method, ws, span)
    keptGram = systems === nothing && span === nothing &&
               method isa Union{DirectEigen, InertiaCount} ?
               _slotGram(s) : nothing
    # Held to equalities, the iterative checks run on the slot's restricted
    # quadratic, kept while it is assembled.
    systems === nothing && (systems = _slotRestricted(L, s, method))
    q = _structural(s)
    result = _definiteCheckInto!(s.wall, q, method, warmStart, rng, ws,
                                 systems; plan = s.blockPlan,
                                 norms = _keptNorms(L, q), keptGram,
                                 wall = span)
    s.hasWall = result.w !== nothing
    s.hasLastWall |= s.hasWall
    s.hasWall && _keepRuleVector!(s, result)
    s.check = result
    s.definiteness = _definitenessLabel(result, method)
    s.definitenessFailureProbability = s.definiteness === :verified ?
        Float64(get(result.details, :failureProbability, 0.0)) : 0.0
    return result
end

"""
    certificates(L, evalSlot; workspace = 1, roundingUnits = 32,
                 refine = false, refineMethod = L.solveMethod,
                 refineRounds = 3, wall = nothing)

The [`DualCertificates`](@ref) of a solved evaluation slot: the bound D(λ)
certifies, the raw dual q_λ(x̃) and the correction for the solve's residual
between them, the scale of the dual's terms, the wall-source energy R and the
penalized dual D̆ = q_λ(x̃) + R, the Shor value P̆, the gap term λᵀe, the point
errors ‖e‖∞, the defect of the identity D̆ − P̆ = λᵀe + 2R (developer notes
§1), bounds on the distance of x̃ and of the fields from the exact ones and on
the errors of the gradient and of R, the label and whether the multipliers
are in the cone, and the solve's and the last definite check's certificates.
The correction and the bounds divide by the lower end of the last definite
check's bracket of λ_min, so they are finite only after a check whose bracket
has a positive lower end (`definiteCheck!`). D(λ) is a certified bound only
when the label is `:verified` and the multipliers are in the cone
(`certified`), for representatives and folds that are valid constraints,
which nothing checks.
`roundingUnits` sets the allowance for rounding that `dual` includes,
`roundingUnits`·ε·`dualScale` (32 by default: eight times the rms rounding of
the package's pairwise sums at their worst measured length, developer notes
§9), and the one that the refined correction, displacement and energy take
for the rounding of their own residuals, `roundingUnits`·ε_E(2‖A_λ‖‖x̃‖ + ‖r‖)
in the ε_E of twice the working precision, which matters at a wall alone;
a core block more than `roundingUnits` times heavier than the rest of A_λ
(a stiff column) enters neither that norm nor the residuals' rounding, its
terms being taken in a wider type (developer notes §1, "The extended
residual's own rounding"). With `refine = true` the
dual's correction and the point's
displacement are certified again from the residual in twice the working
precision (Double64 for Float64, BigFloat at twice its precision for
BigFloat) and one more solve with `refineMethod`,
each the smaller of the two bounds, and the energy takes, source by source,
the first- or second-order form whose bound from the fields' residuals in
that precision is the smaller (`refined`), the bounds rounded up into the
working type: the step to take
before reporting a dual value, since in working precision the residual's own
rounding sets the floor of the correction (developer notes §1, "Before
reporting a dual value"). Where that solve's own residual sets the bound
and `refineMethod` is conjugate gradients, the residual left is solved
again in that precision, at most `refineRounds` times and while the bound
falls (0: never). `refineMethod` takes the wall's span, `wall`, as the
slot's solve does (`solve!(L, evalSlot)`): at the wall a direct solve
without the span leaves a residual that sets the refined bound, far above
the correction it bounds, and conjugate gradients solve with the span
eliminated, through the setup that the slot's solve kept where it serves
(a slot on the host whose solve named the same span; otherwise each of
the refinement's solves makes its own). Where a direct solve's residual
sets a bound
all the same, A_λ has a direction that is stiff against the rest, and the
residual's parts along it are solved by a polish instead, a few steps of
conjugate residuals in the working precision before that solve and after
it, the last repeated at most `refineRounds` times while the residual left
sets a bound (developer notes §1, "A stiff residual, polished"). It runs
on the host, for quadratics without rule parts. The value of the
evaluation slot's quadratic at any other point is
`evaluate(quadratic(L, evalSlot), x)`.
"""
function certificates(L::Lagrangian{T, RealT}, evalSlot::Integer;
                      workspace::Integer = 1, roundingUnits::Real = 32,
                      refine::Bool = false,
                      refineMethod::SolveMethod = L.solveMethod,
                      refineRounds::Integer = 3,
                      wall::Union{Nothing, AbstractVecOrMat} = nothing
                      )::DualCertificates where {T, RealT}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    refine && s.quadratic.rules !== nothing && throw(ArgumentError(
        "certificates(…; refine = true): the refinement computes residuals " *
        "in twice the working precision, which a rule's products need not " *
        "take; it is for quadratics without rule parts (developer notes §1)"))
    refine && _checkEqualities(s.quadratic, refineMethod, "certificates")
    refineRounds >= 0 || throw(ArgumentError(
        "refineRounds is at least 0; got $refineRounds"))
    _needStage(L, evalSlot, :solved, "certificates")
    span = refine ? _slotWall(L, evalSlot, refineMethod, wall,
                              "certificates") : nothing
    F, K = length(L.families), length(L.μ)
    Y = _scaledFields(L, s, ws)
    rawDual = RealT(evaluate(s.quadratic, s.x))
    bounds = _residualBounds(L, s, Y, ws, refine ? refineMethod : nothing,
                             refineRounds, span; roundingUnits)
    energy, energyError = refine && K > 0 && s.check !== nothing &&
                          s.check.bracket[1] > 0 ?
                          _refinedEnergy(L, s, s.check.bracket[1];
                                         roundingUnits) :
                          (_energy(L, s), bounds.energyError)
    shor = RealT(pair(L.objective, s.x, K == 0 ? nothing : Y))
    g = _gradient!(zeros(RealT, _layoutLength(L)), L, s, Y, ws)
    # Inactive multipliers are zero, and so is their g.
    gap = sum(s.multipliers .* g)
    pointErrors = maximum(f -> _pointErrorNorm(L, s, f, Y, ws), 1:F;
                          init = zero(RealT))
    penalized = rawDual + energy
    defect = abs(penalized - shor - gap - 2 * energy)
    active, labelled = activeMultipliers(L), labels(L)
    inCone = all(i -> !active[i] || labelled[i] === :equality ||
                      s.multipliers[i] >= 0, eachindex(active))
    stationary, fields = s.stationary, s.fields
    status = stationary.status !== :converged || fields === nothing ?
             stationary.status : fields.status
    residual = max(stationary.residual,
                   fields === nothing ? 0.0 : fields.residual)
    factorizationError =
        max(stationary.factorizationError,
            fields === nothing ? 0.0 : fields.factorizationError)
    dualScale = _dualScale(L, s, ws)
    dualRounding = RealT(roundingUnits) * eps(RealT) * dualScale
    return DualCertificates(rawDual + bounds.dualCorrection + dualRounding,
                            rawDual, bounds.dualCorrection, dualRounding,
                            dualScale, bounds.refined, energy,
                            penalized, shor, gap, pointErrors, defect,
                            bounds.displacement, bounds.fieldDisplacement,
                            bounds.gradientError, energyError,
                            s.definiteness,
                            _definitenessFailureProbability(s), inCone,
                            s.definiteness === :verified && inCone, status,
                            residual, factorizationError, stationary.coreRank,
                            stationary, fields, bounds.refinement, s.check)
end

"""
    gradient!(g, L, evalSlot; workspace = 1)

The gradient of the penalized dual D̆ with respect to the M + M_ν global
multipliers, into `g` (on the host, in the layout of [`multipliers`](@ref)):
pair(R_{f,i}, x, Y) for λ_{f,i} and pair(Q_{f,j}, x, Y) for ν_{f,j}, on the
family's rows, with Y = Ŷ diag(μ), and zero where the multiplier is inactive
(developer notes §1: the derivatives of D̆ are the point errors of the moment
matrix). Needs the evaluation slot solved.
"""
function gradient!(g::AbstractVector, L::Lagrangian, evalSlot::Integer;
                   workspace::Integer = 1)::AbstractVector
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    layout = _layoutLength(L)
    length(g) == layout || throw(DimensionMismatch(
        "g has length $(length(g)); the layout has $layout multipliers"))
    _needStage(L, evalSlot, :solved, "gradient!")
    return _gradient!(g, L, s, _scaledFields(L, s, ws), ws)
end

"""
    errors!(E, L, evalSlot, f; workspace = 1, fields = nothing,
            point = nothing)

The point errors of family f's underlying constraints at the evaluation
slot's moment factor, into `E` (n_f × (1 + K), real, on the Lagrangian's
device): E[i, 1] = q_{f,i}(x) and E[i, 1 + k] = −yₖᴴA_{f,i}yₖ with
yₖ = μₖŷₖ, by the family's errors function on its rows; e_f = E·1 is the
gradient of D̆ with respect to the collection's underlying multipliers. A
separate call per family, since n_f differs from family to family. Needs the
evaluation slot solved; an `E` on another device receives a copy, with a
warning.

`fields`, an n × K′ matrix, takes the place of the slot's scaled fields
Y = Ŷ diag(μ), as the pairings take them, and `E` is then n_f × (1 + K′):
the point errors of other combinations of the fields, such as those a
recombination of the sources would give (the barrier model's deflation
tests, developer notes §10); fields on another device are copied over, with
a warning. `point`, a vector of length n, takes the place of the slot's
x⊛ the same way: with both, `E` holds the point errors of any moment
xxᴴ + YYᴴ whose factor the caller gives, such as one moved within the
fields' span at fixed multipliers (developer notes §1, "Lock-in").
"""
function errors!(E::AbstractMatrix, L::Lagrangian, evalSlot::Integer,
                 f::Integer; workspace::Integer = 1,
                 fields::Union{Nothing, AbstractMatrix} = nothing,
                 point::Union{Nothing, AbstractVector} = nothing
                 )::AbstractMatrix
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    family = _family(L, f)
    columns = fields === nothing ? length(L.μ) : size(fields, 2)
    fields === nothing || size(fields, 1) == L.objective.n ||
        throw(DimensionMismatch(
            "fields has $(size(fields, 1)) rows; expected n = " *
            "$(L.objective.n)"))
    size(E) == (family.count, 1 + columns) || throw(DimensionMismatch(
        "E has size $(size(E)); family $f's point errors are " *
        "$(family.count) × $(1 + columns)"))
    point === nothing || length(point) == L.objective.n ||
        throw(DimensionMismatch(
            "point has length $(length(point)); expected n = " *
            "$(L.objective.n)"))
    _needStage(L, evalSlot, :solved, "errors!")
    Y = fields === nothing ? _scaledFields(L, s, ws) :
                             _matchDevice(s.x, fields, "errors!", "fields")
    x = point === nothing ? s.x :
                            _matchDevice(s.x, point, "errors!", "point")
    x, Y = _familyRows(L, f, x, Y, ws)
    _sameDevice(E, s.x) && return family.errors!(E, x, Y)
    _warnDeviceCopy(
        "errors!",
        "E is on $(_deviceName(E)) but the Lagrangian is on " *
        "$(_deviceName(s.x)), so the errors are formed there and copied")
    inner = family.errors!(similar(s.x, eltype(E), size(E)), x, Y)
    copyto!(E, _onDeviceOf(E, inner))
    return E
end

"""
    hessian!(H, L, evalSlot; workspace = 1, method = L.solveMethod,
             tolerance = nothing, eigenMethod = L.eigenMethod,
             wall = nothing)

The Hessian of the penalized dual D̆ with respect to the M + M_ν global
multipliers, into `H` (square, on the host, in the layout of
[`multipliers`](@ref); zero in the rows and columns of inactive
multipliers):

    H_ij = 2 Re Σ_{k=0}^{K} ĝ_{i,k}ᴴ A_λ⁻¹ ĝ_{j,k}.

Term j is q_j, a written representative R_{f,i} or an active store
Q_{f,j}, and ĝ_{j,k} is the body of Q̂_j f̂_k: with f̂₀ = (1, x), half the
gradient of q_j at x; with f̂ₖ = (0, μₖŷₖ), −μₖA_jŷₖ. (From
A_λx⊛ = b_λ − U_λC_λβ_λ and A_λyₖ = wₖ: ∂x⊛/∂λ_j = A_λ⁻¹ĝ_{j,0} and
∂yₖ/∂λ_j = −A_λ⁻¹A_jyₖ.) The columns come from `hMul!` on the family's rows,
scattered into n rows, 1 + K for each active term, G in the workspace.

A direct method reads A_λ⁻¹ only where H does, by the energy split of the
bordered system of its solve (developer notes §10): for xⱼ = A_λ⁻¹gⱼ,
gᵢᴴA_λ⁻¹gⱼ = xᵢᴴA_λxⱼ is summed part by part of A_λ = D + UΛUᴴ as three
Gram matrices, which no residual, refinement or map back from the factor
basis follows. Its terms cannot cancel where D and Λ are positive definite,
and where they can, the largest cancellation factor goes into the report.
With `wall`, the wall's span as the slot's solve takes it (`solve!(L,
evalSlot)`), the split is that of the quadratic with the span eliminated,
on the columns' parts off the span, and the span adds a fourth Gram matrix,
that of the columns measured along it, weighted by the inverse of its K × K
Schur complement: the energies that grow as 1/λ_min at the wall come from
the matrix that resolves it (developer notes §10, "With the wall's span").
The setup is the one the slot's solve kept where the method and the span
are the solve's, and otherwise one made for the call.
With rule parts a direct method takes the solve-based form instead (form
`:solve`): Z = A_λ⁻¹G by one coupled solve and H = 2 Re Σₖ GₖᴴZₖ (developer
notes §11).

Conjugate gradients solve for the columns, Z ≈ A_λ⁻¹G, only as far as H
needs: the error in H is quadratic in the solves' errors, and Gauss
quadrature brackets it (developer notes §10). H is formed as
Ĥ = 2 Re Σₖ (ZₖᴴGₖ + RₖᴴZₖ) from the true residuals R = G − A_λZ, which
H − Ĥ ⪰ 0 misses by the energy of Z's errors, and each column stops once the
Gauss–Radau bound on that energy meets its share of `tolerance` (default
`method.tolerance`): |H_ij − Ĥ_ij| ≤ tolerance·√(H_ii H_jj). The bound needs
a lower bound on the smallest eigenvalue of the preconditioned A_λ (of A_λ
itself where the iteration takes no preconditioner), which inertia counts
with the options of a direct `eigenMethod` (`DirectEigen` or `InertiaCount`)
certify; without one (an iterative `eigenMethod`, or A_λ not certified
positive definite) the columns stop on their residuals, as in `solve!`, and
the report's bounds are infinite. A direct method ignores `tolerance` and
`eigenMethod`. With `wall`, conjugate gradients bracket the energies on the
span's complement, by the same quadrature on A_λ held to it, and add the
span's, exact from its Schur complement's eigenvalues; the tolerance is
relative to the whole entries, so that at the wall, where the span's part
is nearly all of them, the complement's columns stop early.

H is symmetrized; it is positive semidefinite where A_λ ≻ 0, and singular
where a representative is parallel to a store (when the folded vector is
written again, for instance). The evaluation slot keeps the
[`HessianReport`](@ref), which [`hessianReport`](@ref) returns, with the
bounds. Needs the evaluation slot solved.
"""
function hessian!(H::AbstractMatrix, L::Lagrangian{T, RealT},
                  evalSlot::Integer; workspace::Integer = 1,
                  method::SolveMethod = L.solveMethod,
                  tolerance::Union{Nothing, Real} = nothing,
                  eigenMethod::EigenMethod = L.eigenMethod,
                  wall::Union{Nothing, AbstractVecOrMat} = nothing
                  )::AbstractMatrix where {T, RealT}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    K, n = length(L.μ), L.objective.n
    layout = _layoutLength(L)
    size(H) == (layout, layout) || throw(DimensionMismatch(
        "H has size $(size(H)); the Hessian is $layout × $layout"))
    tolerance === nothing || _checkNonnegative(; tolerance)
    _needStage(L, evalSlot, :solved, "hessian!")
    span = _slotWall(L, evalSlot, method, wall, "hessian!")
    terms = _activeTerms(L)
    m = length(terms)
    indices = [index for (_, _, index) in terms]
    G = _hessianColumns!(workspaceArray(ws, (:lagrangian, :hessianG), s.x, T,
                                        n, m * (1 + K)), L, s, terms, ws)
    # With rule parts the direct method takes the solve-based form (the
    # energy split of its coupled systems is not built; developer notes §11).
    q = _structural(s)
    _checkEqualities(q, method, "hessian!")
    Hm, report = method isa DirectSolve && q.rules === nothing ?
                 _energyHessian(_slotSetup(L, s, method, ws, span), q, G, m,
                                K, ws) :
                 method isa DirectSolve ?
                 _solvedHessian(q, G, m, K, method, ws;
                                norms = _keptNorms(L, q)) :
                 span !== nothing ?
                 _quadratureHessian(_slotSetup(L, s, method, ws, span), q,
                                    G, m, K, indices, layout, method,
                                    something(tolerance, method.tolerance),
                                    eigenMethod, ws) :
                 _quadratureHessian(q, G, m, K, indices, layout, method,
                                    something(tolerance, method.tolerance),
                                    eigenMethod, ws;
                                    restricted = _slotRestricted(L, s,
                                                                 method))
    fill!(H, 0)
    H[indices, indices] .= (Hm .+ Hm') ./ 2
    s.hessian = report
    return H
end

"""
    hessianTimes!(Hv, L, evalSlot, v; workspace = 1, method = L.solveMethod,
                  wall = nothing)

The product of the Hessian of [`hessian!`](@ref) with the vector `v` (M + M_ν
entries, on the host), matrix-free, for many global multipliers: Σⱼ vⱼĝ_{j,k}
is the body of Q̂(v)f̂ₖ, with Q(v) = Σⱼ vⱼqⱼ assembled as an evaluation slot
is, the objective left out, into storage kept per workspace (the sum
[`directionQuadratic!`](@ref) returns, in storage of its own); one solve
with 1 + K columns gives the zₖ = A_λ⁻¹Σⱼ vⱼĝ_{j,k}, and
(Hv)ᵢ = 2 Re Σₖ ĝ_{i,k}ᴴzₖ. A direct method solves by the bordered system of
the energy split with one step of refinement of the split, which keeps the
products ĝ_{i,k}ᴴzₖ accurate for columns along the factored directions
(developer notes §10), and with `wall`, the wall's span as the slot's solve
takes it, by that of the quadratic with the span eliminated and the span's
Schur complement, as [`hessian!`](@ref); conjugate gradients with `wall`,
by the span's elimination with its complement by products, as the slot's
solve; and an iterative method without it, or a direct one with rule parts
(developer notes §11), by `solve!`.
Entries of inactive multipliers are ignored in `v` and zero in `Hv`. Needs
the evaluation slot solved.
"""
function hessianTimes!(Hv::AbstractVector, L::Lagrangian{T},
                       evalSlot::Integer, v::AbstractVector{<:Real};
                       workspace::Integer = 1,
                       method::SolveMethod = L.solveMethod,
                       wall::Union{Nothing, AbstractVecOrMat} = nothing
                       )::AbstractVector where {T}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    K, n = length(L.μ), L.objective.n
    layout = _layoutLength(L)
    length(v) == length(Hv) == layout || throw(DimensionMismatch(
        "v and Hv have lengths $(length(v)) and $(length(Hv)); the layout " *
        "has $layout multipliers"))
    _needStage(L, evalSlot, :solved, "hessianTimes!")
    span = _slotWall(L, evalSlot, method, wall, "hessianTimes!")
    # Q(v) in the workspace's structure for it, then Σⱼ vⱼĝ_{j,k} for every k
    # at once and one solve.
    Q = _termSum!(_termStructure!(L.scratch, L, workspace), L, v)
    lifted = _liftedMoments!(L, s, ws)
    Ĝ = hMul!(Lifted(workspaceArray(ws, (:lagrangian, :directionTop), s.x, T,
                                    1 + K),
                     workspaceArray(ws, (:lagrangian, :direction), s.x, T, n,
                                    1 + K)), Q, lifted)
    Z = workspaceArray(ws, (:lagrangian, :hessianTimesZ), s.x, T, n, 1 + K)
    q = _structural(s)
    _checkEqualities(q, method, "hessianTimes!")
    if method isa DirectSolve && q.rules === nothing
        try
            _splitSolve!(Z, _slotSetup(L, s, method, ws, span), q, Ĝ.body,
                         ws; overwrite = true)
        catch err
            err isa SingularException || rethrow()
            fill!(Z, NaN)            # A_λ is singular: so is the solve's Z
        end
    elseif method isa DirectSolve        # with the rules' kept norms
        _solve!(method, q, Z, Ĝ.body, ws; norms = _keptNorms(L, q))
    elseif span !== nothing              # by products, the span eliminated
        _wallSolve!(Z, _slotSetup(L, s, method, ws, span), q, Ĝ.body, ws;
                    method)
    elseif (restricted = _slotRestricted(L, s, method)) !== nothing
        _heldSolve!(method, q, Z, Ĝ.body, ws; restricted)
    else
        solve!(Z, q, Ĝ.body; method, workspace = ws, plan = s.blockPlan)
    end
    # (Hv)ᵢ = 2 Re Σₖ ĝ_{i,k}ᴴzₖ, each family's rows of [x Y] read once and
    # each term's columns formed in the workspace, summed without forming
    # their products with Z.
    fill!(Hv, 0)
    terms = _activeTerms(L)
    for f in unique(first.(terms))
        F̂ = _familyLift(L, f, lifted, ws)
        # A family on coordinates pairs complex coordinates: 2 Re(ĝᴴz) is
        # the pairing of their realified rows.
        onCoordinates = _familyOnCoordinates(L, f)
        S = onCoordinates ? complex(T) : T
        rows = _blockRowRange(L.objective.layout, L.into[f])
        Zf = rows === nothing || onCoordinates ?
             _familyRows(L, f, Z, ws, :hessianTimesZ) : view(Z, rows, :)
        top = workspaceArray(ws, (:lagrangian, :productTop), s.x, S, 1 + K)
        columns = workspaceArray(ws, (:lagrangian, :termProduct), s.x, S,
                                 size(F̂.body)...)
        for (g, term, index) in terms
            g == f || continue
            hMul!(Lifted(top, columns), term, F̂)
            Hv[index] = 2 * real(_sumOf(_innerTerm, columns, Zf))
        end
    end
    return Hv
end

"""
    hessianColumns!(G, L, evalSlot; workspace = 1, multipliers = nothing)

The columns of the Hessian of [`hessian!`](@ref) at a solved evaluation slot,
into `G` (n × m(1 + K), on the Lagrangian's device, of the Lagrangian's
element type T or one that holds it: complex for a complex Lagrangian), for m
multipliers: column k·m + j holds ĝ_{j,k}, the body of Q̂_j f̂ₖ, for the j-th
multiplier and k = 0, …, K: half the gradient of q_j at x for k = 0, and
−μₖA_jŷₖ for source k. They are the right-hand sides of the moment factor's
derivatives, ∂x⊛/∂λ_j = A_λ⁻¹ĝ_{j,0} and ∂yₖ/∂λ_j = A_λ⁻¹ĝ_{j,k}: with
Z = A_λ⁻¹G, H_ij = 2 Re Σₖ ĝ_{i,k}ᴴz_{j,k}, and [x Y Z] spans the moment
factor and its first-order motion in the multipliers (developer notes §10,
"Products for a dual program"). Rows outside a term's family are zero.

`multipliers`, indices into the layout of [`multipliers`](@ref), each
active, chooses the terms and their order; by default every active multiplier
in the layout's order ([`activeMultipliers`](@ref)). Needs the evaluation
slot solved; a `G` on another device receives a copy, with a warning.
"""
function hessianColumns!(
    G::AbstractMatrix, L::Lagrangian{T}, evalSlot::Integer;
    workspace::Integer = 1,
    multipliers::Union{Nothing, AbstractVector{<:Integer}} = nothing
)::AbstractMatrix where {T}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    K, n = length(L.μ), L.objective.n
    terms = _activeTerms(L)
    if multipliers !== nothing
        position = Dict(index => j for (j, (_, _, index)) in enumerate(terms))
        for i in multipliers
            haskey(position, i) || throw(ArgumentError(
                "multiplier $i is not active; the active ones are " *
                "$(findall(activeMultipliers(L))) of the layout's " *
                "$(length(activeMultipliers(L)))"))
        end
        terms = terms[[position[i] for i in multipliers]]
    end
    m = length(terms)
    size(G) == (n, m * (1 + K)) || throw(DimensionMismatch(
        "G has size $(size(G)); the columns of $m multipliers and $K " *
        "sources are $n × $(m * (1 + K))"))
    T <: Complex && !(eltype(G) <: Complex) && throw(ArgumentError(
        "G is real ($(eltype(G))), but the Lagrangian is complex, and so " *
        "are its Hessian's columns; use a complex G"))
    _needStage(L, evalSlot, :solved, "hessianColumns!")
    _sameDevice(G, s.x) && return _hessianColumns!(G, L, s, terms, ws)
    _warnDeviceCopy(
        "hessianColumns!",
        "G is on $(_deviceName(G)) but the Lagrangian is on " *
        "$(_deviceName(s.x)), so the columns are formed there and copied")
    inner = _hessianColumns!(similar(s.x, T, size(G)), L, s, terms, ws)
    copyto!(G, _onDeviceOf(G, inner))
    return G
end

"""
    directionQuadratic!(L, d; workspace = 1)

The quadratic Q(d) = Σ_f (Σᵢ d_{f,i} R_{f,i} + Σⱼ d_{ν_{f,j}} Q_{f,j}) of
a direction `d` in the multipliers (M + M_ν entries in the layout of
[`multipliers`](@ref), on the host; the entries of inactive multipliers are
ignored), assembled into storage that workspace `workspace` keeps, and
returned: the derivative of the Lagrangian along d, L(λ + td) = L(λ) + t·Q(d),
with the objective left out of its structure. Its operator is
A_d = Σⱼ dⱼA_j, so `applyA(Q, V)` is A_dV at the cost of the families'
products alone: what a dual program's step to the wall reads, the slope
wᴴA_dw of λ_min(A_{λ+td}) at its unit eigenvector w, or the pencil
(A_λ, −A_d) on a subspace (developer notes §10, "Products for a dual
program"). It reads the representatives and compressed constraints as they
are at the call; the next `directionQuadratic!` with the same workspace
overwrites it, and no other operation does.
"""
function directionQuadratic!(L::Lagrangian, d::AbstractVector{<:Real};
                             workspace::Integer = 1)::Quadratic
    layout = _layoutLength(L)
    length(d) == layout || throw(DimensionMismatch(
        "d has length $(length(d)); the layout has $layout multipliers"))
    all(isfinite, d) || throw(ArgumentError("the direction must be finite"))
    return _termSum!(_termStructure!(L.directionScratch, L, workspace), L,
                     d)
end

# =============================================================================
# Helpers
# =============================================================================

const _STAGES = (multipliers = 1, assembled = 2, solved = 3)

function _needStage(L::Lagrangian, evalSlot::Integer, needed::Symbol,
                    operation::String)::Nothing
    stage = L.evalSlots[evalSlot].stage
    _STAGES[stage] >= _STAGES[needed] ||
        throw(StaleEvalSlotError(evalSlot, stage, needed, operation))
    return nothing
end

function _workspace(L::Lagrangian, k::Integer)::Workspace
    1 <= k <= length(L.workspaces) || throw(ArgumentError(
        "workspace $k does not exist; the Lagrangian has " *
        "$(length(L.workspaces))"))
    return L.workspaces[k]
end

# The label from a definite check (see definiteCheck!(L, evalSlot)). The
# two-path Davidson method is one-sided by design (its bracket is
# (−Inf, λ)): a positive λ certifies nothing, converged or not, and leaves
# the slot unverified rather than at the wall (a certified lower end, from a
# handover to Lanczos, still verifies).
_definitenessLabel(result::EigenResult, method::EigenMethod)::Symbol =
    _definitenessLabel(result)
function _definitenessLabel(result::EigenResult,
                            ::Union{TwoPathDavidson,
                                    CertifiedDavidson})::Symbol
    lower, upper = result.bracket
    !(lower > 0) && upper > 0 && return :unverified
    return _definitenessLabel(result)
end
# Shift-and-invert Davidson certifies its lower end by a count when its counts
# serve every rule (`_countable`) and leaves it at −Inf otherwise, where a
# positive λ leaves the slot unverified, as for the two-path method; a
# converged counted bracket around zero is the wall, resolved to the
# bracket's width, and an unconverged one leaves the slot unverified too.
function _definitenessLabel(result::EigenResult,
                            ::ShiftInvertDavidson)::Symbol
    lower, upper = result.bracket
    (lower == -Inf || result.status !== :converged) && !(lower > 0) &&
        upper > 0 && return :unverified
    return _definitenessLabel(result)
end

# The probability that the slot's label is wrong
# (definitenessFailureProbability): the one stored with a :verified label,
# the only label a probabilistic certificate gives; a solve that then finds
# the slot past the wall relabels it :violated, which is deterministic.
_definitenessFailureProbability(s::_EvalSlot)::Float64 =
    s.definiteness === :verified ? s.definitenessFailureProbability : 0.0

function _definitenessLabel(result::EigenResult)::Symbol
    result.status === :definite && return :verified
    result.status === :notConcave && return :violated
    result.status === :singular && return :singular
    lower, upper = result.bracket
    lower > 0 && return :verified
    negative = result.negativeCount !== nothing && result.negativeCount > 0
    (upper < 0 || negative) && return :violated
    return :singular
end

# The active terms: (family, quadratic, index in the multiplier layout), every
# written representative, then the stores folded into, family by family.
function _activeTerms(L::Lagrangian)::Vector{Tuple{Int, Quadratic, Int}}
    F, M = length(L.families), length(L.representatives)
    terms = Tuple{Int, Quadratic, Int}[
        (f, L.representatives[j], j)
        for f in 1:F for j in L.offsets[f]+1:L.offsets[f]+L.instances[f]
        if L.written[j]]
    for f in 1:F, k in L.storeOffsets[f]+1:L.storeOffsets[f]+L.stores[f]
        L.folded[k] && push!(terms, (f, L.compressed[k], M + k))
    end
    return terms
end

# The length of the multipliers' layout, M + M_ν.
_layoutLength(L::Lagrangian)::Int =
    length(L.representatives) + length(L.compressed)

# Family f's term Σᵢ wᵢR_{f,i} + Σⱼ w_{ν,j}Q_{f,j} into T (an evaluation
# slot's copy of the family's structure, or a workspace's), by the family's
# combine rule: the first instance with the first store, the one call of a
# family with one instance and one store, then each further written instance
# and each further store folded into, of nonzero weight, added to T itself
# (a rule reads its last argument before it writes it, families.jl). The
# weights w are laid out as the multipliers, and those of inactive
# multipliers are not read (the first store's enters as zero).
function _familyTerm!(T::Quadratic, L::Lagrangian, f::Integer,
                            w::AbstractVector)::Quadratic
    family, o = L.families[f], L.offsets[f]
    p = length(L.representatives) + L.storeOffsets[f]
    k = L.storeOffsets[f] + 1
    ν = L.folded[k] ? w[p+1] : zero(eltype(w))
    family.combine!(T, w[o+1], L.representatives[o+1], ν, L.compressed[k])
    for i in 2:L.instances[f]
        (L.written[o+i] && !iszero(w[o+i])) || continue
        family.combine!(T, w[o+i], L.representatives[o+i], one(ν), T)
    end
    for j in 2:L.stores[f]
        (L.folded[k+j-1] && !iszero(w[p+j])) || continue
        family.combine!(T, w[p+j], L.compressed[k+j-1], one(ν), T)
    end
    return T
end

# The fields of the sources, Y = Ŷ diag(μ), in the workspace; an empty block
# without sources.
function _scaledFields(L::Lagrangian{T}, s::_EvalSlot,
                       workspace::Workspace)::AbstractMatrix where {T}
    K = length(L.μ)
    Y = workspaceArray(workspace, (:lagrangian, :fields), s.x, T,
                       L.objective.n, K)
    K == 0 && return Y
    # μ as a row reshaped from a copy: on Julia 1.10 a reshape of μ itself
    # (and permutedims, which is one for a vector) marks μ as sharing its data
    # for good, and push! and deleteat! on it then throw.
    Y .= view(s.Ŷ, :, 1:K) .* copyto!(similar(s.x, real(T), 1, K),
                                      reshape(copy(L.μ), 1, K))
    return Y
end

# The rows of x and of the fields (or of any block X) on family f's blocks,
# in the family's block order: views for a family on one block, and otherwise
# a gather into the workspace. A pure complex family of a mixed Lagrangian
# reads its blocks' complex coordinates instead (`_familyOnCoordinates`),
# gathered from their rows: its functions and its terms see the vectors of
# a complex quadratic, as in a complex Lagrangian (developer notes §3).
function _familyRows(L::Lagrangian, f::Integer, x::AbstractVector,
                     Y::AbstractMatrix, workspace::Workspace
                     )::Tuple{AbstractVector, AbstractMatrix}
    return _familyRows(L, f, x, workspace, :familyX),
           _familyRows(L, f, Y, workspace, :familyY)
end

function _familyRows(L::Lagrangian, f::Integer, X::AbstractVecOrMat,
                     workspace::Workspace, role::Symbol)::AbstractVecOrMat
    blocks, layout = L.into[f], L.objective.layout
    onCoordinates = _familyOnCoordinates(L, f)
    onCoordinates || length(blocks) != 1 ||
        return _rowView(X, blockRange(layout, only(blocks)))
    R = _representative(L, f)
    S = onCoordinates ? complex(eltype(X)) : eltype(X)
    gathered = workspaceArray(workspace, (:lagrangian, role, f), X, S, R.n,
                              size(X)[2:end]...)
    for (k, target) in enumerate(blocks)
        rows, into = blockRange(layout, target), blockRange(R.layout, k)
        if onCoordinates
            _rowView(gathered, into) .= complex.(_rowView(X, rows[1:2:end]),
                                                 _rowView(X, rows[2:2:end]))
        else
            _rowView(gathered, into) .= _rowView(X, rows)
        end
    end
    return gathered
end

# G[rows of family f, columns] .= the family's rows, block by block (a pure
# complex family's coordinates realified).
function _scatterRows!(G::AbstractMatrix, L::Lagrangian, f::Integer,
                       rows::AbstractMatrix, columns)::AbstractMatrix
    blocks, layout, R = L.into[f], L.objective.layout, _representative(L, f)
    onCoordinates = _familyOnCoordinates(L, f)
    for (k, target) in enumerate(blocks)
        source, into = view(rows, blockRange(R.layout, k), :),
                       blockRange(layout, target)
        if onCoordinates
            view(G, into[1:2:end], columns) .= real.(source)
            view(G, into[2:2:end], columns) .= imag.(source)
        else
            view(G, into, columns) .= source
        end
    end
    return G
end

# Whether family f's vectors are the complex coordinates of its blocks: a
# pure complex family of a mixed Lagrangian, its representative a complex
# quadratic on complex blocks (`_familyRows`).
function _familyOnCoordinates(L::Lagrangian, f::Integer)::Bool
    R = _representative(L, f)
    return isMixed(L.objective) && !isMixed(R) && eltype(R) <: Complex
end

# The Hessian's columns into G (n × m(1 + K)): column k·m + j holds the body
# ĝ_{j,k} of Q̂_j f̂ₖ, so Gₖ is a block of contiguous columns, and rows outside
# a family's blocks are zero (nothing to clear when every family covers every
# block). [x Y] is lifted once per placement (the blocks of a family, in its
# order), on those rows only, and each term's product goes into its columns
# of G directly when the blocks are consecutive and in order, and through the
# workspace and a scatter otherwise.
function _hessianColumns!(G::AbstractMatrix, L::Lagrangian{T}, s::_EvalSlot,
                          terms::AbstractVector,
                          workspace::Workspace)::AbstractMatrix where {T}
    m, K = length(terms), length(L.μ)
    every = 1:blockCount(L.objective.layout)
    all(((f, _, _),) -> sort(L.into[f]) == every, terms) || fill!(G, 0)
    top = workspaceArray(workspace, (:lagrangian, :productTop), s.x, T, 1 + K)
    onRows(f)::Bool = !_familyOnCoordinates(L, f)
    for blocks in unique(L.into[f] for (f, _, _) in terms if onRows(f))
        F̂ = _liftedMoments!(L, s, blocks, workspace)
        # On a device through the workspace: a coupling's rows, an index
        # vector there, cannot index a view of G's columns.
        rows = G isa Array ? _blockRowRange(L.objective.layout, blocks) :
                             nothing
        for (j, (f, term, _)) in enumerate(terms)
            (L.into[f] == blocks && onRows(f)) || continue
            columns = j:m:j+K*m
            if rows === nothing
                product = workspaceArray(workspace, (:lagrangian, :termProduct),
                                         s.x, T, size(F̂.body)...)
                hMul!(Lifted(top, product), term, F̂)
                _scatterRows!(G, L, f, product, columns)
            else
                hMul!(Lifted(top, view(G, rows, columns)), term, F̂)
            end
        end
    end
    # The families on coordinates: their products on the complex coordinates
    # of their blocks, realified into G.
    families = unique(f for (f, _, _) in terms if !onRows(f))
    isempty(families) && return G
    lifted = _liftedMoments!(L, s, workspace)
    top = workspaceArray(workspace, (:lagrangian, :productTop), s.x,
                         complex(T), 1 + K)
    for f in families
        F̂ = _familyLift(L, f, lifted, workspace)
        product = workspaceArray(workspace, (:lagrangian, :termProduct), s.x,
                                 complex(T), size(F̂.body)...)
        for (j, (g, term, _)) in enumerate(terms)
            g == f || continue
            hMul!(Lifted(top, product), term, F̂)
            _scatterRows!(G, L, f, product, j:m:j+K*m)
        end
    end
    return G
end

# The slot's moments lifted, [x Y] with Y = Ŷ diag(μ) and the top row
# (1, 0, …, 0), in the workspace: the f̂ₖ of every term's product. With
# blocks, only their rows, stacked in their order (the rows of a family
# placed on them); runs of consecutive blocks are copied as one.
function _liftedMoments!(L::Lagrangian, s::_EvalSlot,
                         workspace::Workspace)::Lifted
    return _liftedMoments!(L, s, 1:blockCount(L.objective.layout), workspace)
end

function _liftedMoments!(L::Lagrangian{T}, s::_EvalSlot,
                         blocks::AbstractVector{<:Integer},
                         workspace::Workspace)::Lifted where {T}
    K, layout = length(L.μ), L.objective.layout
    top = fill!(workspaceArray(workspace, (:lagrangian, :liftedTop), s.x, T,
                               1 + K), 0)
    fill!(view(top, 1:1), 1)
    runs = _blockRuns(layout, blocks)
    body = workspaceArray(workspace, (:lagrangian, :lifted), s.x, T,
                          sum(length, runs), 1 + K)
    # μ as a row from a copy, as in _scaledFields.
    μ = K > 0 ? copyto!(similar(s.x, real(T), 1, K), reshape(copy(L.μ), 1, K)) :
        nothing
    offset = 0
    for source in runs
        target = offset+1:offset+length(source)
        view(body, target, 1) .= view(s.x, source)
        K > 0 && (view(body, target, 2:1+K) .= view(s.Ŷ, source, 1:K) .* μ)
        offset += length(source)
    end
    return Lifted(top, body)
end

# The rows of the lifted moments on family f's blocks, in the family's order:
# a view when its blocks are consecutive and in order (`_blockRowRange`),
# otherwise a gather into the workspace; for a family on coordinates, those
# with the top row made complex.
function _familyLift(L::Lagrangian, f::Integer, lifted::Lifted,
                     workspace::Workspace)::Lifted
    if _familyOnCoordinates(L, f)
        top = workspaceArray(workspace, (:lagrangian, :familyLiftTop),
                             lifted.top, complex(eltype(lifted.top)),
                             length(lifted.top))
        top .= lifted.top
        return Lifted(top, _familyRows(L, f, lifted.body, workspace,
                                       :familyLift))
    end
    # On a device gathered: a coupling's rows, an index vector there, cannot
    # index a view of the moments' rows.
    rows = lifted.body isa Array ?
           _blockRowRange(L.objective.layout, L.into[f]) : nothing
    body = rows === nothing ?
           _familyRows(L, f, lifted.body, workspace, :familyLift) :
           view(lifted.body, rows, :)
    return Lifted(lifted.top, body)
end

# The rows of blocks as one range, when they are consecutive and in order, so
# that their stacking is a slice of x; nothing otherwise.
function _blockRowRange(layout, blocks::AbstractVector{<:Integer}
                        )::Union{Nothing, UnitRange{Int}}
    runs = _blockRuns(layout, blocks)
    return length(runs) == 1 ? only(runs) : nothing
end

# The rows of blocks in their order, as maximal ranges: a block whose rows
# follow the previous block's extends its range.
function _blockRuns(layout,
                    blocks::AbstractVector{<:Integer})::Vector{UnitRange{Int}}
    runs = UnitRange{Int}[]
    for b in blocks
        r = blockRange(layout, b)
        if !isempty(runs) && last(runs[end]) + 1 == first(r)
            runs[end] = first(runs[end]):last(r)
        else
            push!(runs, r)
        end
    end
    return runs
end

# The wall-source energy R = Σₖ μₖ² Re(ŵₖᴴŷₖ), source by source: inner
# products of columns read Ŵ and Ŷ once and form no n × K temporary. First
# order in the fields' errors; its second-order form, from residuals in
# twice the working precision, is `_refinedEnergy` (developer notes §1,
# "Rounding and residuals").
function _energy(L::Lagrangian{T, RealT},
                 s::_EvalSlot)::RealT where {T, RealT}
    energy(k) = L.μ[k]^2 * RealT(real(innerProduct(view(L.Ŵ, :, k),
                                                   view(s.Ŷ, :, k))))
    return sum(energy, eachindex(L.μ); init = zero(RealT))
end

# The norm ‖e_f‖∞ of family f's point errors, e_f = E·1, with E and e in the
# workspace (the product with a vector of ones forms no temporary).
function _pointErrorNorm(L::Lagrangian{T, RealT}, s::_EvalSlot, f::Integer,
                         Y::AbstractMatrix,
                         workspace::Workspace)::RealT where {T, RealT}
    family = L.families[f]
    columns = 1 + length(L.μ)
    E = workspaceArray(workspace, (:lagrangian, :errors, f), s.x, RealT,
                       family.count, columns)
    x, Yf = _familyRows(L, f, s.x, Y, workspace)
    family.errors!(E, x, Yf)
    ones = fill!(workspaceArray(workspace, (:lagrangian, :ones), s.x, RealT,
                                columns), 1)
    e = multiply!(workspaceArray(workspace, (:lagrangian, :pointErrors, f),
                                 s.x, RealT, family.count), E, ones)
    return RealT(maximum(abs, e))
end

# The start of definiteCheck!(L, k) without the caller's (`warmStart =
# :auto`): for the Davidson methods the slot's last wall direction, found at
# earlier multipliers, with the verification's vector that came with it
# where the method's starting block holds two vectors or more (developer
# notes §11, "The verification's vector, carried to the next point"), and
# for a starting block of that one vector plus `perturbation` of its norm
# along a random unit vector, so that the start has a component along every
# eigenvector (developer notes §11, "A start from the previous point"); for
# Lanczos on a solved slot [x Ŷ], by broadcasts (hcat is not GPU safe), and
# for the split certificate the last wall direction after them; otherwise
# none.
function _automaticStart(L::Lagrangian{T}, s::_EvalSlot, method::EigenMethod,
                         workspace::Workspace, rng::AbstractRNG,
                         perturbation::Real)::Union{Nothing,
                                                    AbstractMatrix} where {T}
    n = length(s.x)
    if method isa Union{TwoPathDavidson, ShiftInvertDavidson}
        s.hasLastWall || return nothing
        if s.hasRuleVector && _startBlockSize(method) >= 2
            start = workspaceArray(workspace, (:lagrangian, :lastWall), s.x,
                                   T, n, 2)
            view(start, :, 1) .= s.wall
            view(start, :, 2) .= s.ruleVector
            return start
        end
        start = workspaceArray(workspace, (:lagrangian, :lastWall), s.x, T,
                               n, 1)
        start .= s.wall
        if _startBlockSize(method) == 1 && perturbation > 0
            g = _randomBlock(rng, s.x, T, n, 1)
            start .+= (perturbation * norm(start) / norm(g)) .* g
        end
        return start
    end
    (method isa Union{PreconditionedLanczos, SplitLanczos, CarriedSplit} &&
     s.stage === :solved) || return nothing
    K = length(L.μ)
    # The split's cluster also takes the slot's last wall direction.
    W = method isa Union{SplitLanczos, CarriedSplit} && s.hasLastWall ? 1 : 0
    start = workspaceArray(workspace, (:lagrangian, :warmStart, W), s.x, T, n,
                           1 + K + W)
    view(start, :, 1) .= s.x
    K > 0 && (view(start, :, 2:1+K) .= view(s.Ŷ, :, 1:K))
    W > 0 && (view(start, :, 2 + K) .= s.wall)
    return start
end

# The verification's vector of a check that found an eigenvector
# (`details.ruleVector`: TwoPathDavidson's, and ShiftInvertDavidson's from
# its start), kept with the slot beside the wall direction as the Davidson
# methods' start, in the slot's own storage: the result the caller holds and
# the slot's start never share it. A check without one drops it.
function _keepRuleVector!(s::_EvalSlot, result::EigenResult)::_EvalSlot
    v = get(result.details, :ruleVector, nothing)
    s.hasRuleVector = v !== nothing
    v === nothing && return s
    s.ruleVector === nothing && (s.ruleVector = similar(s.wall))
    copyto!(s.ruleVector, v)
    return s
end

# The composite starts as its search does.
_automaticStart(L::Lagrangian, s::_EvalSlot, method::CertifiedDavidson,
                workspace::Workspace, rng::AbstractRNG,
                perturbation::Real)::Union{Nothing, AbstractMatrix} =
    _automaticStart(L, s, method.search, workspace, rng, perturbation)

# The number of vectors a method starts from: a Davidson method's block, or
# for ShiftInvertDavidson that of the method that starts it.
_startBlockSize(method::EigenMethod)::Int =
    hasproperty(method, :blockSize) ? method.blockSize : 1
_startBlockSize(method::ShiftInvertDavidson)::Int =
    method.startMethod === nothing ? method.blockSize :
                                     _startBlockSize(method.startMethod)

# What the residuals of the slot's solves leave uncertain (developer notes §1,
# "Rounding and residuals"), with λ_lower the lower end of the last definite
# check's bracket: the residuals r = b − Ax̃ and rₖ = ŵₖ − Aŷₖ computed in the
# factored form, the displacements ‖r‖/λ_lower ≥ ‖x⊛ − x̃‖ and
# μₖ‖rₖ‖/λ_lower ≥ ‖yₖ − ỹₖ‖, the correction ‖r‖²/λ_lower ≥ rᴴA⁻¹r of the
# dual (or the split's bound of it after a split certificate, `SplitLanczos`
# or `CarriedSplit`, where that is smaller), and the first-order bounds on
# the gradient and on R that follow. Each is Inf without a positive
# λ_lower, and 0 for a zero residual.
#
# With equalities (`Equalities`) the bounds are those of the program on S,
# with λ_lower that of A on S's directions: the residuals are projected
# onto them, since their part along F is the multipliers' Fη and no error,
# and each bound takes what the point and the fields being off S leaves
# uncertain (`_offEqualities!`; developer notes §10, "Equalities"). `wall`:
# the wall's span for the refinement's direct solve (checked, `_slotWall`).
function _residualBounds(L::Lagrangian{T, RealT}, s::_EvalSlot,
                         Y::AbstractMatrix, workspace::Workspace,
                         refineMethod, refineRounds::Integer,
                         wall::Union{Nothing, AbstractMatrix} = nothing;
                         roundingUnits::Real = 32
                         )::NamedTuple where {T, RealT}
    F, K = length(L.families), length(L.μ)
    lower = s.check === nothing ? RealT(NaN) : RealT(s.check.bracket[1])
    # e/λ_lower, an exact zero staying zero (no 0·Inf below).
    over(e) = iszero(e) ? zero(RealT) : lower > 0 ? e / lower : RealT(Inf)
    E = workspaceArray(workspace, (:lagrangian, :certificateErrors), s.x, T,
                       L.objective.n, 1 + K)
    _solveErrors!(view(E, :, 1:1), s.quadratic, reshape(s.x, :, 1), nothing)
    K > 0 && _solveErrors!(view(E, :, 2:1+K), s.quadratic,
                           view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K))
    projector = L.projector
    off = projector === nothing ? nothing :
          _offEqualities!(E, L, s, projector)
    errorNorms = RealT.(_columnNorms(E))
    # (Off S by −Ne, the projected point's residual is at most that much
    # larger: ‖P(g + ANe)‖ ≤ ‖Pg‖ + ‖A‖‖Ne‖.)
    off === nothing || (errorNorms .+= off.normA .* off.distances)
    displacement = over(errorNorms[1])
    dualCorrection = errorNorms[1] * displacement
    if off !== nothing
        displacement += off.distances[1]
        dualCorrection += off.correction
    end
    refined = refineMethod !== nothing && lower > 0
    refinement = nothing
    if refined && !iszero(errorNorms[1])
        correction, distance, refinement =
            _refinedBounds(s.quadratic, s.x, lower, refineMethod,
                           refineRounds, wall;
                           normA = _slotNormBound(L, s), roundingUnits,
                           setup = _refinementSetup(s, refineMethod, wall))
        dualCorrection = min(dualCorrection, _upperBound(RealT, correction))
        displacement = min(displacement, _upperBound(RealT, distance))
    end
    # After a split certificate, rᴴA⁻¹r by the split (`_splitCorrection`):
    # the residual's part across the cluster is divided by the complement's
    # bound γ, not by λ_lower.
    split = s.check === nothing ? nothing : get(s.check.details, :split,
                                                nothing)
    if split !== nothing && !iszero(errorNorms[1])
        bySplit = RealT(only(_splitCorrection(split, view(E, :, 1:1))))
        # With equalities the split bounds the energy of the projected
        # residual at x̃; the one at x̃_S is within ‖A‖‖Ne‖ of it, which
        # the triangle inequality of that energy's norm adds, with what
        # the value at x̃ misses of the one at x̃_S.
        off === nothing ||
            (bySplit = lower > 0 ?
                       (sqrt(bySplit) +
                        off.normA * off.distances[1] / sqrt(lower))^2 +
                       off.correction : RealT(Inf))
        dualCorrection = min(dualCorrection, bySplit)
    end
    # A field's distance from the exact one (and with ‖ŵₖ‖ = 1 its
    # energy's first-order error): its residual's part, and its own
    # distance from S's directions.
    apart(k) = over(errorNorms[1 + k]) +
               (off === nothing ? zero(RealT) : off.distances[1 + k])
    fieldDisplacements = [L.μ[k] * apart(k) for k in 1:K]
    energyError = sum(k -> L.μ[k]^2 * apart(k), 1:K; init = zero(RealT))
    gradientError = zero(RealT)
    # Without a finite displacement the bound is Inf: no norms needed (the
    # common case of a trial point that no check has bounded).
    finite = isfinite(displacement) && all(isfinite, fieldDisplacements)
    finite || (gradientError = RealT(Inf))
    for f in (finite ? (1:F) : (1:0))
        x, Yf = _familyRows(L, f, s.x, Y, workspace)
        fieldNorms = K == 0 ? RealT[] : RealT.(_columnNorms(Yf))
        bound(q) = _pairErrorBound(q, _keptNormBound(L, q), RealT(norm(x)),
                                   displacement, fieldNorms,
                                   fieldDisplacements)
        for j in L.offsets[f]+1:L.offsets[f]+L.instances[f]
            L.written[j] && (gradientError = max(
                gradientError, bound(L.representatives[j])))
        end
        for k in L.storeOffsets[f]+1:L.storeOffsets[f]+L.stores[f]
            L.folded[k] && (gradientError = max(gradientError,
                                                bound(L.compressed[k])))
        end
    end
    return (; dualCorrection, displacement, refined, refinement,
            fieldDisplacement = maximum(fieldDisplacements;
                                        init = zero(RealT)),
            gradientError, energyError)
end

# What a slot's point and fields being off S leave uncertain, for a
# quadratic held to equalities, with the errors E = [b − Ax̃  Ŵ − AŶ]
# projected onto S's directions in place. With e = Fᴴx̃ + φ the equalities'
# error at the point, N = F G⁻¹ and x̃_S = x̃ − Ne the nearest point of S,
#
#     q(x̃_S) = q(x̃) − 2Re(η̂ᴴe) − (Ne)ᴴA(Ne),   η̂ = G⁻¹Fᴴ(b − Ax̃),
#
# η̂ the least-squares multipliers: the gradient's part along F is not small,
# so a point off S by e misses the value on S by about 2Re(η̂ᴴe). Returns
# the bound 2|Re(η̂ᴴe)| + ‖A‖‖Ne‖² on that difference (`correction`), the
# distances ‖Ne‖ of the point and of each field from S and its directions
# (`distances`, 1 + K), and the bound on ‖A‖ used (`normA`).
function _offEqualities!(E::AbstractMatrix, L::Lagrangian{T, RealT},
                         s::_EvalSlot, projector::EqualityProjector
                         )::NamedTuple where {T, RealT}
    K = size(E, 2) - 1
    normA = RealT(_slotNormBound(L, s))
    multipliers = _gramSolve(projector, _equalityMeasure(projector, E))
    _subtractEqualities!(E, projector, multipliers)
    step, e = _stepsOntoEqualities(reshape(s.x, :, 1), projector, true)
    distances = RealT.(_columnNorms(step))
    if K > 0
        steps, _ = _stepsOntoEqualities(view(s.Ŷ, :, 1:K), projector, false)
        append!(distances, RealT.(_columnNorms(steps)))
    end
    correction = 2 * abs(real(dot(view(multipliers, :, 1), view(e, :, 1)))) +
                 normA * distances[1]^2
    return (; correction = RealT(correction), distances, normA)
end

# The dual's correction and the point's displacement certified with the
# residual in twice the working precision and one more solve (developer notes
# §1, "Before reporting a dual value"): r = b − Ax̃ in the extended type,
# z̃ ≈ A⁻¹r by a solve in working precision with `method`, and r₂ = r − Az̃ in
# the extended type. Then a = ‖r‖_{A⁻¹} satisfies a² ≤ Re(rᴴz̃) + aβ with
# β = ‖r₂‖/√λ_lower, so a ≤ (β + √(β² + 4γ))/2, γ = max(Re(rᴴz̃), 0), and
# ‖x⊛ − x̃‖ = ‖A⁻¹r‖ ≤ ‖z̃‖ + ‖r₂‖/λ_lower. Where that solve's own residual
# sets the bound (β² above γ: a λ_lower far below the rounding of the
# solve's products, as at a wall's corner) and the method is conjugate
# gradients, the residual left is solved again with r₂ in the extended type,
# the iteration's vectors with it, so that the products round at that type,
# and z̃ takes the correction: at most `rounds` times, while the residual
# sets the bound and the bound falls. Where the method is direct and its
# residual sets a bound, the correction's or the displacement's, the
# cause is a direction of A that is stiff against the rest: a point of the
# working precision is off by ε‖x̃‖ along a stiff column, so that r holds
# ε‖A‖‖x̃‖ there, harmless in rᴴA⁻¹r, which has it over that column's
# weight, and all of a bound that has it over λ_lower; and the solve
# through the structure, whose right-hand side cancels along that
# direction, returns ε‖r‖/d of it, d the scale of the rest. So r's stiff
# parts are solved first, by a polish (conjugate residuals on Ay = r,
# `_conjugateResiduals`), the structure solves what the polish leaves, and
# a second polish takes out what that solve leaves along the stiff
# directions; where r has no such part, the first solve's residual is
# polished. The polish iterates in the working precision, a correction
# needing no more, and the residuals between the stages are the extended
# type's; a polish leaves ε of its own correction along the stiff
# directions, so the closing one is repeated, at most `rounds` times and
# while the residual left sets a bound (‖r₂‖²/λ_lower above γ, or
# ‖r₂‖/λ_lower above ‖z̃‖). Each candidate z̃ certifies, and each bound is
# the smallest found (developer notes §1, "A stiff residual, polished").
# Returns (a², that displacement), each no larger than the plain bound
# from the extended residual, ‖r‖²/λ_lower and ‖r‖/λ_lower, and the last
# solve's `SolveResult` with the iterations and products of all. On the
# host, for a quadratic without rule parts, whose products the extended
# type reaches exactly. `wall`, the wall's span (checked), goes to the
# solves, which a direct method then makes with the span eliminated
# (src/solve/wall.jl): at the wall its solve without the span has a residual
# that sets the bound. Conjugate gradients eliminate it too, by products,
# and through `setup` where the caller holds a setup with that span on the
# host (a slot's kept one, `_refinementSetup`), which spares each solve
# the span's own, K columns.
#
# The extended residuals round too, r by about ε_E(‖A‖‖x̃‖ + ‖b‖) in the
# extended type's ε_E, which A⁻¹ amplifies by up to 1/λ_min: at a wall that
# is the order of a tight bound's slack, and the bound of the residual as
# computed can fall below the distance it bounds (developer notes §1, "The
# extended residual's own rounding"). The bounds therefore take the
# allowances ϱ = u ε_E(2‖A‖‖x̃‖ + ‖r‖) for r's rounding and
# ϱ₂ = u ε_E(‖A‖‖z̃‖ + ‖r‖) for r₂'s, u = `roundingUnits` (the certificates'
# allowance in units of rounding; 0: none) and ‖A‖ = `normA` (normBound(q)
# where the caller keeps none): a² ≤ γ + aβ with
# γ = max(Re(rᴴz̃), 0) + ϱ‖z̃‖ and β = (‖r₂‖ + ϱ + ϱ₂)/√λ_lower, the
# displacement ‖z̃‖ + (‖r₂‖ + ϱ + ϱ₂)/λ_lower, and the plain bounds from
# ‖r‖ + ϱ. A core block far heavier than the rest of A (`_heavyBlocks`: a
# stiff column) would set that allowance through ‖A‖ whatever cancels in
# its term: the residuals take such blocks' terms apart, in a wider type
# (`_refinedErrors`), and the allowances the norm of the rest with those
# terms' own scale, ‖A_rest‖‖x̃‖ + Σ_J ‖U_J‖_F‖c_J‖ in place of ‖A‖‖x̃‖
# (without equalities).
#
# With equalities the same on S, the projector formed in the extended type
# (`_projectorIn`): r is the projected residual at x̃_S, the nearest point of
# S to x̃, z̃ and r₂ are projected, and the bounds take what x̃ being off S
# adds, |q(x̃_S) − q(x̃)| for the dual (computed in that type from the step
# δ = x̃_S − x̃ as 2Re(gᴴδ) − δᴴAδ, g = b − Ax̃) and ‖δ‖ for the distance.
function _refinedBounds(q::Quadratic{T}, x::AbstractVector, lower::Real,
                        method::SolveMethod, rounds::Integer,
                        wall::Union{Nothing, AbstractMatrix} = nothing;
                        normA::Union{Nothing, Real} = nothing,
                        roundingUnits::Real = 32,
                        setup::Union{Nothing, _WallSetup} = nothing
                        )::Tuple where {T}
    host = adapt(Array, q)
    wall === nothing || (wall = Array(wall))
    TE = _extendedType(T)
    RE = real(TE)
    working = _rowsProjector(host)
    heavy = working === nothing ? _heavyBlocks(host, roundingUnits) : nothing
    normA = heavy !== nothing ? heavy.normA :
            normA === nothing ? normBound(host) : normA
    r, λ, ρ, projector, offValue, offDistance, ϱ, unit = _extended(T) do
        xE = reshape(TE.(Array(x)), :, 1)
        g, heavyScale = _refinedErrors(host, heavy, xE, nothing)
        unit = RE(roundingUnits) * eps(RE)
        ϱ = unit * (2 * (RE(normA) * norm(xE) + heavyScale[1]) + norm(g))
        working === nothing &&
            return g, RE(lower), norm(g), nothing, zero(RE), zero(RE), ϱ, unit
        projector = _projectorIn(TE, working)
        δ, _ = _stepsOntoEqualities(xE, projector, true)
        Aδ = applyA!(zeros(TE, q.n, 1), host, δ)
        offValue = abs(2 * real(dot(g, δ)) - real(dot(δ, Aδ)))
        r = _ontoEqualities!(g .- Aδ, projector, false)
        return r, RE(lower), norm(r), projector, offValue, norm(δ), ϱ, unit
    end
    # What a solution z of Az = r certifies: a², the displacement, whether
    # its own residual sets a², that residual, and whether it sets the
    # displacement.
    certified(z)::Tuple = _extended(T) do
        _ontoEqualities!(z, projector, false)
        r₂, heavyScale = _refinedErrors(host, heavy, z, r)
        _ontoEqualities!(r₂, projector, false)
        left = norm(r₂) + ϱ +
               unit * (RE(normA) * norm(z) + heavyScale[1] + ρ)
        β = left / sqrt(λ)
        γ = max(real(dot(r, z)), zero(RE)) + ϱ * norm(z)
        a = (β + sqrt(β^2 + 4γ)) / 2
        return a^2, norm(z) + left / λ, norm(r₂)^2 / λ > γ, r₂,
               norm(r₂) > λ * norm(z)
    end
    # The smaller of two bounds, the first where the second is not a number.
    smaller(a, b) = b < a ? b : a
    # A⁻¹R by the method, with the span: through the caller's setup where
    # there is one, and by a solve of its own otherwise.
    function solved(R::Matrix)::SolveResult
        setup === nothing && return solve(host, R; method, wall)
        X = similar(R, promote_type(T, eltype(R)), size(R))
        return _wallSolve!(X, setup, host, R, Workspace(); method)
    end
    result = solved(T.(r))
    z = reshape(TE.(Array(result.x)), :, 1)
    correction, distance, limited, r₂, far = certified(z)
    if (limited || far) && method isa DirectSolve
        # The stiff parts by the polish, the rest by the structure. The
        # polish iterates in the working precision, and the residuals
        # between the stages are the extended type's (`certified`). Every
        # candidate certifies, and each bound is the smallest found.
        function polish(ρ::Matrix)::Union{Nothing, Matrix}
            times(X::Matrix)::Matrix =
                _ontoEqualities!(applyA!(similar(X), host, X), working, false)
            return _conjugateResiduals(times, T.(ρ), _STIFF_POLISH_STEPS)
        end
        wide(y)::Matrix = reshape(TE.(Array(y)), :, 1)
        plus(a::Matrix, y)::Matrix = _extended(() -> a .+ wide(y), T)
        # A candidate's residual and whether it sets one of the candidate's
        # bounds; the bounds take the candidate's where they are smaller.
        function left!(candidate::Matrix)::Tuple
            found, apart, limits, residual, reaches = certified(candidate)
            correction = smaller(correction, found)
            distance = smaller(distance, apart)
            return residual, limits || reaches
        end
        y = polish(r)
        if y !== nothing
            z = wide(y)
            step = solved(T.(first(left!(z))))
            result = _withCounts(step, result.iterations, result.products)
            z = plus(z, step.x)
            r₂, _ = left!(z)
        end
        # The closing polish, of the last solve's residual (the first
        # solve's where r itself has no stiff part), and `rounds` more at
        # most, while the residual left sets a bound.
        sets = true
        for _ in 0:rounds
            y = sets ? polish(r₂) : nothing
            y === nothing && break
            z = plus(z, y)
            r₂, sets = left!(z)
        end
    end
    extended = method isa ConjugateGradient && TE !== T
    for _ in 1:(extended ? rounds : 0)
        limited || break
        step = solved(r₂)
        result = _withCounts(step, result.iterations, result.products)
        zNext = z .+ reshape(TE.(Array(step.x)), :, 1)
        correctionNext, distanceNext, limited, r₂Next = certified(zNext)
        correctionNext < correction || break
        z, r₂, correction = zNext, r₂Next, correctionNext
        distance = smaller(distance, distanceNext)
    end
    correction, distance = _extended(T) do
        return smaller((ρ + ϱ)^2 / λ, correction) + offValue,
               smaller((ρ + ϱ) / λ, distance) + offDistance
    end
    return correction, distance, result
end

# The energy in its second-order form, refined: R̂ = Σₖ μₖ² (2Re(ŵₖᴴŷₖ) −
# ŷₖᴴAŷₖ) = Σₖ μₖ² (Re(ŵₖᴴŷₖ) + Re(ŷₖᴴrₖ)), with the fields' residuals
# rₖ = ŵₖ − Aŷₖ and the sums in twice the working precision. Each term is
# the value at ŷₖ of the concave quadratic whose maximum is ŵₖᴴA⁻¹ŵₖ, so
# R − R̂ = Σₖ μₖ² rₖᴴA⁻¹rₖ ∈ [0, Σₖ μₖ²‖rₖ‖²/λ_lower], the bound returned
# with it. In working precision the form rounds where A is stiff, through
# the measurement of ŷₖ along the stiff directions, far beyond the first
# order form's error after a direct solve (developer notes §1, "Rounding and
# residuals"); from extended residuals it does not. On the host. With
# equalities the fields are projected onto S's directions in the extended
# type, and their residuals with them: the terms are then the values on S
# of the quadratics whose maxima there are the fields' energies. The
# residuals are the refined bounds' (`_refinedErrors`, heavy core blocks
# apart), and their own rounding, ϱₖ = u ε_E(‖A‖‖ŷₖ‖ + ‖ŵₖ‖) with
# u = `roundingUnits`, enters the bound as they do theirs: (‖rₖ‖ + ϱₖ)²/λ_lower
# and the form's own term ϱₖ‖ŷₖ‖ for the second order,
# (‖rₖ‖ + ϱₖ)/λ_lower for the first.
function _refinedEnergy(L::Lagrangian{T, RealT}, s::_EvalSlot, lower::Real;
                        roundingUnits::Real = 32)::Tuple where {T, RealT}
    K = length(L.μ)
    host = adapt(Array, s.quadratic)
    TE = _extendedType(T)
    RE = real(TE)
    working = _rowsProjector(host)
    heavy = working === nothing ? _heavyBlocks(host, roundingUnits) : nothing
    normA = heavy === nothing ? _slotNormBound(L, s) : heavy.normA
    energy, bound = _extended(T) do
        projector = working === nothing ? nothing : _projectorIn(TE, working)
        Ŷ = _ontoEqualities!(TE.(Array(view(s.Ŷ, :, 1:K))), projector, false)
        Ŵ = TE.(Array(view(L.Ŵ, :, 1:K)))
        R, heavyScales = _refinedErrors(host, heavy, Ŷ, Ŵ)
        _ontoEqualities!(R, projector, false)
        λ, unit = RE(lower), RE(roundingUnits) * eps(RE)
        energy, bound = zero(RE), zero(RE)
        for k in 1:K
            μ², ρ = RE(L.μ[k])^2, norm(view(R, :, k))
            yNorm = norm(view(Ŷ, :, k))
            ϱ = unit * (RE(normA) * yNorm + heavyScales[k] +
                        norm(view(Ŵ, :, k)))
            first = real(dot(view(Ŵ, :, k), view(Ŷ, :, k)))
            # The form whose bound is smaller: ‖rₖ‖²/λ_lower for the
            # second order, ‖ŵₖ‖‖rₖ‖/λ_lower = ‖rₖ‖/λ_lower for the first.
            if ρ < 1
                energy += μ² * (first +
                                real(dot(view(Ŷ, :, k), view(R, :, k))))
                bound += μ² * ((ρ + ϱ)^2 / λ + ϱ * yNorm)
            else
                energy += μ² * first
                bound += μ² * (ρ + ϱ) / λ
            end
        end
        return energy, bound
    end
    return RealT(energy), _upperBound(RealT, bound)
end

# The errors W − AX of a refinement, or b − … for W = nothing, as
# `_solveErrors!` forms them, in X's type on the host, with the terms of the
# heavy blocks (`_heavyBlocks`; none for `heavy` = nothing) taken apart: the
# rest's by `_solveErrors!`, theirs by `_addHeavyTerms!`. Returns the errors
# and, column by column, the scale of the heavy terms' rounding (zeros
# without them).
function _refinedErrors(host::Quadratic, heavy::Union{Nothing, NamedTuple},
                        X::Matrix, W)::Tuple{Matrix, Vector}
    E = zeros(eltype(X), size(X))
    heavy === nothing &&
        return _solveErrors!(E, host, X, W), zeros(real(eltype(X)), size(X, 2))
    _solveErrors!(E, heavy.rest, X, W)
    return E, _addHeavyTerms!(E, host.layout, heavy, X, W === nothing)
end

# The core blocks of q's factor groups that outweigh the rest of A, for the
# refinement's residuals (developer notes §1, "The extended residual's own
# rounding"). A term U C (Uᴴx + β) rounds at the size of what it sums, ε_E
# times |U||C|(|Uᴴ||x| + |β|), whatever cancels in it: a block of a core far
# heavier than the rest of A sets the rounding of a residual it hardly
# enters (a stiff column that x is nearly orthogonal to, as at a wall's
# corner), and A⁻¹ amplifies that by up to 1/λ_min. The blocks are the
# connected components of each core's nonzero pattern, weighed by
# ‖U_J‖²_F‖C_J‖_F, a bound on their terms' norms; in descending order, the
# heavy ones are those down to the last whose weight is above `units` times
# all that is lighter with the pointwise part (`_pointwiseNorm`): the blocks
# whose own rounding, at one unit, is above the allowance of the rest
# (`units` = the certificates' `roundingUnits`; none for 0, the arithmetic
# without allowances). Returns nothing where there is none, or the
# quadratic `rest` with those blocks of its cores zero, its norm bound
# `normA`, and each heavy block as a group of its own (`group`: its columns,
# offsets and core on its group's support) with `frobenius` = ‖U_J‖_F. On
# the host, for a quadratic without rule parts, equalities or a mixed
# layout.
function _heavyBlocks(q::Quadratic{T},
                      units::Real)::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    (units > 0 && q.lowRank !== nothing && q.rules === nothing &&
     !isMixed(q) && !_hasEqualities(q)) || return nothing
    blocks = NamedTuple[]
    for (g, group) in enumerate(q.lowRank)
        C = Array(group.C)
        squares = RealT.(_columnNorms(group.U)) .^ 2
        for columns in _coreBlocks(C)
            weight = sum(view(squares, columns)) *
                     RealT(norm(view(C, columns, columns)))
            weight > 0 && push!(blocks, (; g, columns, weight,
                                         frobenius = sqrt(sum(view(
                                             squares, columns)))))
        end
    end
    sort!(blocks; by = block -> block.weight, rev = true)
    lighter = _pointwiseNorm(q)
    count = 0
    for m in length(blocks):-1:1
        blocks[m].weight > units * lighter && (count = m; break)
        lighter += blocks[m].weight
    end
    count == 0 && return nothing
    heavy = blocks[1:count]
    groups = map(enumerate(q.lowRank)) do (g, group)
        C = copy(Array(group.C))
        for block in heavy
            block.g == g && (C[block.columns, block.columns] .= 0)
        end
        LowRank{T}(_GivenParts(), group.U, group.β, C, group.support,
                   group.hard)
    end
    rest = Quadratic{T}(q, q.c, q.b, q.D, groups, q.couplings, q.offsets,
                        q.rules)
    apart = map(heavy) do block
        group = q.lowRank[block.g]
        (; group = LowRank{T}(_GivenParts(), group.U[:, block.columns],
                              group.β[block.columns],
                              Array(group.C)[block.columns, block.columns],
                              group.support, false),
         block.frobenius)
    end
    return (; rest, normA = normBound(rest), blocks = apart)
end

# The connected components of a core's nonzero pattern, each as its
# ascending indices: the sets of columns that the core couples.
function _coreBlocks(C::AbstractMatrix)::Vector{Vector{Int}}
    r = size(C, 1)
    component = zeros(Int, r)
    blocks = Vector{Int}[]
    for start in 1:r
        component[start] == 0 || continue
        push!(blocks, [start])
        component[start] = length(blocks)
        queue = [start]
        while !isempty(queue)
            i = pop!(queue)
            for j in 1:r
                (component[j] == 0 &&
                 !(iszero(C[i, j]) && iszero(C[j, i]))) || continue
                component[j] = length(blocks)
                push!(blocks[end], j)
                push!(queue, j)
            end
        end
        sort!(blocks[end])
    end
    return blocks
end

# The heavy blocks' terms of a refinement's errors, −Σ_J U_J C_J (U_JᴴX + β_J)
# (the offsets with `offsets`: the errors of solve(q); without, those of
# W − AX), into E, which holds the rest's (`_refinedErrors`). The
# measurements and their products with the cores are taken in BigFloat at
# twice the precision of E's type and 64 bits more, where a product of two
# of its numbers is exact, so that what cancels in them leaves the rounding
# of their values; the products with U_J are E's type's, and round at
# ‖U_J‖_F‖c_J‖, whose sum over the blocks is returned for each column of X.
function _addHeavyTerms!(E::Matrix, layout::BlockLayout, heavy::NamedTuple,
                         X::Matrix, offsets::Bool)::Vector
    TE = eltype(E)
    scales = zeros(real(TE), size(X, 2))
    for block in heavy.blocks
        (; U, β, C, support) = block.group
        c = setprecision(BigFloat, 2 * precision(real(TE)) + 64) do
            wideU = big.(U)
            wide = LowRank{eltype(wideU)}(_GivenParts(), wideU, big.(β),
                                          big.(C), support, false)
            ζ = _measure(layout, wide, big.(X))
            offsets && (ζ .+= wide.β)
            TE.(wide.C * ζ)
        end
        _addFactorProduct!(E, layout, block.group, c, -1)
        scales .+= block.frobenius .* norm.(eachcol(c))
    end
    return scales
end

# Twice the working precision, where the package has it: Float64 for Float16
# and Float32, Double64 for Float64, BigFloat beyond, and for BigFloat
# itself BigFloat at twice the precision in force (`_extended`).
_extendedType(::Type{<:Union{Float16, Float32}})::Type = Float64
_extendedType(::Type{Float64})::Type = Double64
_extendedType(::Type{<:AbstractFloat})::Type = BigFloat
(_extendedType(::Type{Complex{T}})::Type) where {T} =
    Complex{_extendedType(T)}

# f(), the computations in the extended type, at twice BigFloat's precision
# where the working type is BigFloat: a BigFloat rounds to the precision in
# force where it is computed, so at its own the extended residual would be
# mostly its rounding, and a refined bound fall below what it bounds. The
# values come back at that precision; the working type's are taken from
# them outside (`_upperBound`), and the solves in working precision run
# outside too. Any other type is its own extended type's: f() as it is.
_extended(f, ::Type{T}) where {T} =
    real(T) <: BigFloat ? setprecision(f, BigFloat, 2 * precision(BigFloat)) :
                          f()

# A bound computed in the extended type, in the working type RealT without
# rounding down: RealT's nearest value, or the next one up where that lies
# below the bound, compared after converting it back to the extended type
# (DoubleFloats compares a Double64 with a BigFloat in Double64). A Double64's
# next value steps its low word, by more than its rounding from BigFloat.
# Rounded to nearest, a refined bound tight to less than half an ulp would
# fall below what it bounds (developer notes §1, "Into the working type").
function _upperBound(::Type{RealT}, x::Real)::RealT where {RealT <: Real}
    r = RealT(x)
    return typeof(x)(r) < x ? nextfloat(r) : r
end

# A bound on |pair(q, x⊛, Y⊛) − pair(q, x̃, Ỹ)| from ‖x̃‖, the columns' norms
# ‖ỹₖ‖ and the displacements δ ≥ ‖x⊛ − x̃‖ and δₖ ≥ ‖yₖ − ỹₖ‖:
# 2(‖b_q‖ + ‖A_q‖‖x̃‖)δ + ‖A_q‖δ² + Σₖ (2‖A_q‖‖ỹₖ‖δₖ + ‖A_q‖δₖ²), with ‖b_q‖
# the linear term's norm, bounded part by part (`_linearTermBound`, which
# forms no vector), and ‖A_q‖ the norm bound `normA` (normBound(q), from the
# Lagrangian's kept norms, `_keptNormBound`). A zero factor keeps its term
# zero.
function _pairErrorBound(q::Quadratic, normA::Real, xNorm::Real, δ::Real,
                         fieldNorms::AbstractVector,
                         fieldDisplacements::AbstractVector)::Real
    times(a, b) = iszero(a) || iszero(b) ? zero(a * b) : a * b
    linear = _linearTermBound(q) + normA * xNorm
    bound = 2 * times(linear, δ) + times(normA, δ^2)
    for (y, δₖ) in zip(fieldNorms, fieldDisplacements)
        bound += 2 * times(normA * y, δₖ) + times(normA, δₖ^2)
    end
    return bound
end

# The scale of the dual's terms, from the Lagrangian's own parts:
# scale(q₀) + Σ_f (Σᵢ |λ_{f,i}| scale(R_{f,i}) + Σⱼ |ν_{f,j}| scale(Q_{f,j}))
# at x̃, each
# part's `_evaluationScale` on its rows. It bounds the rounding of evaluating
# q_λ(x̃) and of assembling q_λ from the parts, cancellation between them
# included, which the assembled quadratic's own scale would hide.
function _dualScale(L::Lagrangian{T, RealT}, s::_EvalSlot,
                    workspace::Workspace)::RealT where {T, RealT}
    F, M = length(L.families), length(L.representatives)
    partScale(q, x) = _evaluationScale(q, x, _keptRulesBound(L, q))
    scale = partScale(L.objective, s.x)
    for f in 1:F
        x = _familyRows(L, f, s.x, workspace, :familyX)
        for j in L.offsets[f]+1:L.offsets[f]+L.instances[f]
            L.written[j] || continue
            scale += abs(s.multipliers[j]) * partScale(L.representatives[j], x)
        end
        for k in L.storeOffsets[f]+1:L.storeOffsets[f]+L.stores[f]
            L.folded[k] && (scale += abs(s.multipliers[M + k]) *
                                     partScale(L.compressed[k], x))
        end
    end
    return RealT(scale)
end

# The norms that no parameter changes of every rule of the Lagrangian, by
# the rule object (`_RuleNorms`), formed once at its construction from its
# objective and its families' first representatives: the rules that every
# instance, compressed constraint and evaluation slot holds (copies and sums
# share their rules), and no update changes a rule, only its parameters.
# Every weight's ‖R₀‖ (the multipliers move the weights), and every port's
# norm that a bound or a coupling reads.
function _lagrangianRuleNorms(objective::Quadratic,
                              firsts::Vector{Quadratic}
                              )::IdDict{RulePart, _RuleNorms}
    # Each rule beside its first term, with the ports that carry couplings
    # in any of the quadratics.
    terms = IdDict{RulePart, Tuple{Any, AbstractArray, Vector{Int}}}()
    for q in Iterators.flatten(((objective,), firsts))
        q.rules === nothing && continue
        ports = _couplingPorts(q)
        for (r, term) in enumerate(q.rules)
            ϑ, like, coupled = get(terms, term.rule,
                                   (term.ϑ, _ruleLike(q, term), Int[]))
            terms[term.rule] = (ϑ, like, union(coupled, ports[r]))
        end
    end
    kept = IdDict{RulePart, _RuleNorms}()
    for (rule, (ϑ, like, ports)) in terms
        kept[rule] = _RuleNorms(rule, ϑ, like, ports; everyWeight = true)
    end
    return kept
end

# Each rule term's kept norms (`L.ruleNorms`), in term order: none for a rule
# the Lagrangian did not keep, whose norms are then formed as without them.
function _keptNorms(L::Lagrangian, q::Quadratic)::Vector{_RuleNorms}
    q.rules === nothing && return _RuleNorms[]
    return [get(() -> _RuleNorms(nothing, Union{Nothing, Real}[
                          nothing for _ in 2:portCount(term.rule)]),
                L.ruleNorms, _keptRule(term.rule)) for term in q.rules]
end

# The rule whose norms a term's rule reads: a realified rule's, the complex
# rule it wraps (a mixed slot's realification is made at each assembly,
# its rules with it; the Lagrangian keeps the norms of the rules its
# quadratics hold).
_keptRule(rule::RulePart)::RulePart = rule
_keptRule(rule::_RealifiedRule)::RulePart = rule.rule

# normBound(q) of a quadratic of the Lagrangian (its objective, an instance,
# a compressed constraint or an evaluation slot's sum), its rules' norms read
# from the Lagrangian's kept ones: the same value bit for bit. A mixed one's
# through its realification, as normBound's.
_keptNormBound(L::Lagrangian, q::Quadratic;
               plan::Union{Nothing, BlockPlan} = nothing)::Real =
    isMixed(q) ? _keptNormBound(L, _realification(q);
                                plan = plan === nothing || _isChunked(plan) ?
                                       nothing : plan) :
                 _normBound(q, _pointwiseNorm(q); norms = _keptNorms(L, q),
                            plan)

# normBound of an evaluation slot's quadratic likewise, its factored term
# from the Gram matrix the slot keeps where it keeps one (`_slotGram`): the
# same value bit for bit, since without couplings, which `_slotGram`
# requires, the plan's pairs are normBound's. On the block path, the ‖A‖
# that the slot's direct methods take (`_chunkScales`, the largest of the
# chunks' factored terms in place of the whole's, equal up to rounding, and
# with a border plus the border's term, at most twice it): its kept setup's,
# or formed from the chunks.
function _slotNormBound(L::Lagrangian, s::_EvalSlot)::Real
    q = _structural(s)
    if _isChunked(s.blockPlan)
        # (A setup with the wall's span holds the same bound,
        # `_wallSpan`.)
        s.setup isa Union{_ChunkedSetup, _WallSetup} &&
            return _setupNormA(s.setup)
        return last(_chunkQuadratics(q, s.blockPlan)).normA
    end
    _keepsGram(q) || return _keptNormBound(L, q; plan = s.blockPlan)
    kept = _slotGram(s)
    kept === nothing && return _keptNormBound(L, q; plan = s.blockPlan)
    RealT = real(eltype(q))
    return RealT(_pointwiseNorm(q) + RealT(kept.factored))
end

# The rule parts' bound of `_evaluationScale` likewise (nothing without
# rule parts, where it reads none).
function _keptRulesBound(L::Lagrangian, q::Quadratic)::Union{Nothing, Real}
    q.rules === nothing && return nothing
    return _rulesNormBound(q; norms = _keptNorms(L, q))
end

function _gradient!(g::AbstractVector, L::Lagrangian, s::_EvalSlot,
                    Y::AbstractMatrix, workspace::Workspace)::AbstractVector
    F, M = length(L.families), length(L.representatives)
    fill!(g, 0)
    for f in 1:F
        x, Yf = _familyRows(L, f, s.x, Y, workspace)
        fields = size(Yf, 2) == 0 ? nothing : Yf
        for j in L.offsets[f]+1:L.offsets[f]+L.instances[f]
            L.written[j] && (g[j] = pair(L.representatives[j], x, fields))
        end
        for k in L.storeOffsets[f]+1:L.storeOffsets[f]+L.stores[f]
            L.folded[k] && (g[M + k] = pair(L.compressed[k], x, fields))
        end
    end
    return g
end

# The solve of `solve!(Z, L, evalSlot, G)` at the slot s, its arguments
# checked: with the slot's setup for a direct method (with the wall's span
# `wall`, checked, `_slotWall`), held to equalities by products on its
# restricted quadratic (`_slotRestricted`), with solve!'s checks, and else
# `solve!(Z, q, G)`. For a refinement's `correction`, G the errors of
# solutions, a setup with the span solves the complement's part alone
# (`_setupCorrection!`, src/solve/wall.jl).
function _slotSolve!(Z::AbstractMatrix, L::Lagrangian, s::_EvalSlot,
                     G::AbstractMatrix, method::SolveMethod, ws::Workspace,
                     deflation, wall = nothing;
                     correction::Bool = false)::SolveResult
    T = eltype(s.quadratic)
    q = _structural(s)
    if wall !== nothing && method isa ConjugateGradient &&
       _sameDevice(Z, s.x) && _sameDevice(G, s.x)
        # By products with the span: through the setup the slot's solve
        # kept, or one made here, whose products the result then counts.
        _checkSolution(q, Z, G, "Y")
        _checkUnaliased(q, G, Z)
        setup = _slotSetup(L, s, method, ws, wall)
        return _wallSolve!(Z, setup, q, G, ws; method, correction,
                           countSetup = setup !== s.setup,
                           deflation = _checkDeflation(q, deflation,
                                                       "solve!"))
    end
    restricted = _sameDevice(Z, s.x) && _sameDevice(G, s.x) ?
                 _slotRestricted(L, s, method) : nothing
    if restricted !== nothing
        _checkSolution(q, Z, G, "Y")
        _checkUnaliased(q, G, Z)
        return _heldSolve!(method, q, Z, G, ws;
                           deflation = _checkDeflation(q, deflation,
                                                       "solve!"),
                           restricted)
    end
    (method isa DirectSolve && q.rules === nothing &&
     _sameDevice(Z, s.x) && _sameDevice(G, s.x)) ||
        return solve!(Z, q, G; method, workspace = ws, deflation,
                      plan = s.blockPlan, wall)
    setup = _slotSetup(L, s, method, ws, wall)
    try
        setup isa _WallSetup ?
            _splitSolve!(Z, setup, q, G, ws; correction) :
            _splitSolve!(Z, setup, q, G, ws)
    catch err
        err isa SingularException || rethrow()
        fill!(Z, NaN)                # A_λ is singular: so is the solve's Z
    end
    # (With equalities, on S's directions: the error projected.)
    projector = _slotProjector(L, s)
    E = _ontoEqualities!(
        _solveErrors!(workspaceArray(ws, (:lagrangian, :solveErrors), s.x,
                                     promote_type(T, eltype(Z)), size(Z)...),
                      q, Z, G), projector, false)
    residuals = _residuals(E, Z, _setupNormA(setup), _columnNorms(G))
    finite = all(isfinite, residuals)
    return SolveResult(Z, finite ? :converged : :singular,
                       finite ? Float64(maximum(residuals; init = 0.0)) : Inf,
                       0, size(G, 2), nothing, nothing,
                       _setupZeroShiftError(setup), nothing,
                       finite ? _equalityError(Z, projector, false) :
                       projector === nothing ? 0.0 : Inf)
end

# The setup of a direct solve with `method` of the solved evaluation slot's
# quadratic, by the slot's block plan, with the wall's span `wall` eliminated
# where one is named (checked, `_slotWall`): the one its solve kept, when
# the options it factors and partitions with are the same (the status counts
# aside) and so is the span (`_sameSpan`), and otherwise a new one in the
# workspace, without the counts of the status (with the span, on S by the
# slot's projector where the slot is held to equalities).
function _slotSetup(L::Lagrangian, s::_EvalSlot, method::DirectSolve,
                    workspace::Workspace,
                    wall::Union{Nothing, AbstractMatrix} = nothing
                    )::Union{_DirectSetup, _ChunkedSetup, _WallSetup}
    kept = s.setup
    kept !== nothing && _sameSetup(_setupMethod(kept), method) &&
        _sameSpan(kept, wall) && return kept
    q = _structural(s)
    wall === nothing ||
        return _wallSetup(_withoutStatusCounts(method), q, wall, workspace,
                          s.blockPlan; projector = _slotProjector(L, s))
    return _directSetup(_withoutStatusCounts(method), q, workspace,
                        s.blockPlan; keptGram = _slotGram(s))
end

# The setup of conjugate gradients with the wall's span `wall` (checked,
# `_slotWall`) eliminated, of the solved slot's quadratic: the one its
# solve kept, where that was made with the same span by a method of the
# same options and to a tolerance at least as tight (`_sameSetup`), and
# otherwise a new one in the workspace, on S by the slot's projector where
# the slot is held to equalities.
function _slotSetup(L::Lagrangian, s::_EvalSlot, method::ConjugateGradient,
                    workspace::Workspace, wall::AbstractMatrix)::_WallSetup
    kept = s.setup
    kept isa _WallSetup && _sameSetup(_setupMethod(kept), method) &&
        _sameSpan(kept, wall) && return kept
    q = _structural(s)
    return _wallSetup(method, q, wall, workspace,
                      isMixed(q) ? nothing : s.blockPlan;
                      projector = _slotProjector(L, s))
end

# The setup with the wall's span that the solved slot kept, for the solves
# of its certificates' refinement by conjugate gradients with that span
# (`wall`, checked; `_refinedBounds`), which run on the host: the kept
# setup where the slot's arrays are the host's, its quadratic is not mixed
# (a mixed slot's setup is its realification's), and the setup serves the
# method and the span as it would the slot's own solves (`_slotSetup`).
# Nothing otherwise: the refinement's solves then make their own.
function _refinementSetup(s::_EvalSlot, method,
                          wall)::Union{Nothing, _WallSetup}
    (method isa ConjugateGradient && wall !== nothing &&
     s.realification === nothing && s.x isa Array) || return nothing
    kept = s.setup
    return kept isa _WallSetup{<:_ComplementProducts} &&
           _sameSetup(_setupMethod(kept), method) &&
           _sameSpan(kept, wall) ? kept : nothing
end

# The wall's span that a direct method, conjugate gradients or the check
# on the wall's complement (`WallComplement`) takes on evaluation slot
# `evalSlot` (the
# keyword `wall` of the slot's solves, checks and Hessians), checked as a
# quadratic's (`_checkWall`): nothing without one, and for the other
# methods, which ignore it. A slot whose quadratic has rule parts, which
# the elimination does not hold, refuses it by name (developer notes §6,
# "The wall's span eliminated"); a slot held to equalities takes the span
# on S ("The span on S"). A mixed slot's span is on its rows, the realified
# ones, as its vectors are, and goes to its realification, which the slot's
# solves run on.
function _slotWall(L::Lagrangian, evalSlot::Integer, method, wall,
                   operation::String)::Union{Nothing, AbstractMatrix}
    (wall === nothing || !_takesWall(method)) && return nothing
    q = _evalSlot(L, evalSlot).quadratic
    (q.rules === nothing || _SPAN_PRECISION[] === :working) ||
        throw(ArgumentError(
            "$operation: evaluation slot $evalSlot does not take the " *
            "wall's span (wall): its quadratic has rule parts, which the " *
            "elimination does not hold"))
    return _checkWall(q, wall, operation, method)
end

# The quadratic an evaluation slot's solves, checks and setups run on: its
# own, or a mixed one's realification, made at its assembly (assemble!).
_structural(s::_EvalSlot)::Quadratic = something(s.realification, s.quadratic)

# The projector of the equalities of that quadratic: the Lagrangian's, its
# objective's, whose equality groups every slot's quadratic copies in their
# order (so it is the one the slot's would give, bit for bit); for a mixed
# slot, that of its realification, formed here (the Lagrangian's is the
# objective's realification's, the same columns).
_slotProjector(L::Lagrangian, s::_EvalSlot
               )::Union{Nothing, EqualityProjector} =
    s.realification === nothing ? L.projector :
                                  _equalityProjector(s.realification)

# The restricted quadratic of a slot held to equalities, for a method that
# holds them through it (conjugate gradients and the Lanczos checks, the
# check on the wall's complement through its inner check; developer notes
# §7, "Equalities by products"): formed with the slot's
# projector (`_slotProjector`) at the first such call after an assembly,
# and kept with the slot until it is assembled again or its quadratic is
# reset (`assemble!`, `_invalidate!`), so that the slot's solves, checks,
# Hessian and solves for a caller's right-hand sides share it; their results
# are those of one formed for each (with rule parts too, which the
# restricted quadratic keeps). Nothing without equalities and for another
# method.
function _slotRestricted(L::Lagrangian, s::_EvalSlot,
                         method)::Union{Nothing, _Restricted}
    method isa Union{ConjugateGradient, PreconditionedLanczos, SplitLanczos,
                     CarriedSplit, WallComplement} || return nothing
    q = _structural(s)
    _hasEqualities(q) || return nothing
    s.restricted === nothing &&
        (s.restricted = _restricted(q, _slotProjector(L, s)))
    return s.restricted
end


# The columns from which an evaluation slot keeps its factor groups' Gram
# matrix across its direct setups (`_slotGram`). Comparing the groups with
# the copies reads every entry of U twice, which at 32 columns costs from
# half as much as forming the Gram matrix and its eigenvalue again to as
# much, and at 64 from a third to a half (on the host, n = 10⁴ to 10⁵;
# developer notes §9); below, the copies would double the factor's memory
# for nothing.
const _KEPT_GRAM_COLUMNS = 64

# The stacked Gram matrix of the slot's factor groups over its block plan's
# pairs and its factored term (`_KeptGram`), for a direct setup of the slot's
# quadratic (`_compress`'s `keptGram`): the ones the slot keeps, while the
# groups' columns and cores are bit for bit those they were formed from; the
# factored term formed again from the kept Gram matrix where only cores moved
# (a family's factor, which its multiplier scales); both formed anew
# otherwise, into the slot's copies. They are formed by the calls the setup
# makes, so that its results are those of a fresh setup bit for bit, and are
# checked against the groups at every setup, so that nothing that writes the
# groups (an assembly, a representative's update, a fold, a write into the
# Lagrangian's objective) needs to drop them. Nothing where a setup forms no
# such Gram matrix (rule parts take the coupled systems, pointwise couplings
# the factor basis, and the block path the chunks') and below
# `_KEPT_GRAM_COLUMNS` columns.
function _slotGram(s::_EvalSlot)::Union{Nothing, _KeptGram}
    q, plan = _structural(s), s.blockPlan
    groups = q.lowRank
    (_keepsGram(q) && !_isChunked(plan)) || return nothing
    kept = s.keptGram
    if kept !== nothing && kept.pairs == plan.pairs &&
       all(isequal(group.U, U) for (group, U) in zip(groups, kept.U))
        all(isequal(group.C, C) for (group, C) in zip(groups, kept.C)) &&
            return kept
        foreach(copyto!, kept.C, (group.C for group in groups))
        s.keptGram = _KeptGram(kept.U, kept.C, kept.pairs, kept.gram,
                               _factoredScale(groups, kept.gram))
        return s.keptGram
    end
    if kept === nothing
        U = [copy(group.U) for group in groups]
        C = [copy(group.C) for group in groups]
    else
        U, C = kept.U, kept.C
        foreach(copyto!, U, (group.U for group in groups))
        foreach(copyto!, C, (group.C for group in groups))
    end
    gram = _stackedGram(q.layout, groups, plan.pairs)
    # Not finite, the quadratic is beyond the direct methods' range (the
    # solve refuses it and the check rescales it before any Gram matrix,
    # `_rangeExponents`) or its columns are: none is kept, and the setup
    # goes on as without one, its eigenvalue not taken here first (faer's
    # eigensolver does not converge on infinities, LAPACK's refuses them).
    if !all(isfinite, gram)
        s.keptGram = nothing
        return nothing
    end
    s.keptGram = _KeptGram(U, C, copy(plan.pairs), gram,
                           _factoredScale(groups, gram))
    return s.keptGram
end

# Whether an evaluation slot keeps the Gram matrix of its quadratic's factor
# groups (`_slotGram`): from `_KEPT_GRAM_COLUMNS` columns, without rule parts
# or pointwise couplings.
_keepsGram(q::Quadratic)::Bool =
    q.rules === nothing && q.pointwise === nothing &&
    _rank(q.lowRank) >= _KEPT_GRAM_COLUMNS

# The method with `statusCounts = false` and every other option as it is
# (field by field, so that an option added to DirectSolve is kept too).
_withoutStatusCounts(method::DirectSolve)::DirectSolve =
    DirectSolve((name === :statusCounts ? false : getfield(method, name)
                 for name in fieldnames(DirectSolve))...)

_sameSetup(a::DirectSolve, b::DirectSolve)::Bool =
    a.smallDiagonal == b.smallDiagonal &&
    a.smallPivot == b.smallPivot &&
    a.coreTolerance == b.coreTolerance &&
    a.pointwise == b.pointwise &&
    a.ruleTolerance == b.ruleTolerance &&
    a.ruleIterations == b.ruleIterations &&
    a.ruleSchurLimit == b.ruleSchurLimit
# (A setup of conjugate gradients with the span, kept by a method `a`,
# serves a method `b` of the same preconditioner and deflation whose
# tolerance is no tighter: the span's own solve is as accurate as b asks.)
_sameSetup(a::ConjugateGradient, b::ConjugateGradient)::Bool =
    a.tolerance <= b.tolerance &&
    a.preconditioner === b.preconditioner &&
    a.pointwise == b.pointwise &&
    a.stiffness == b.stiffness &&
    a.coreTolerance == b.coreTolerance &&
    a.heldPreconditioner === b.heldPreconditioner &&
    a.preconditionerColumns === b.preconditionerColumns
_sameSetup(a::SolveMethod, b::SolveMethod)::Bool = false

# What a direct definite check of the solved evaluation slot starts from,
# with the wall's span `wall` where it names one (checked, `_slotWall`): its
# kept setup's (`_setupCheckStart`) where that setup's span is the check's
# (`_sameSpan`), or nothing. For the check on the wall's complement, the
# setup itself where the slot's solve by conjugate gradients eliminated
# that span, whose corrected span the check shares
# (`_wallComplementCheck`).
function _keptSystems(s::_EvalSlot, method::EigenMethod,
                      workspace::Workspace,
                      wall::Union{Nothing, AbstractMatrix} = nothing)::Any
    (s.stage === :solved && s.setup !== nothing) || return nothing
    _sameSpan(s.setup, wall) || return nothing
    method isa WallComplement &&
        return s.setup isa _WallSetup{<:_ComplementProducts} ? s.setup :
                                                               nothing
    method isa Union{DirectEigen, InertiaCount} || return nothing
    return _setupCheckStart(s.setup, method, workspace)
end

# The Hessian's m × m block Σₖ 2 Re GₖᴴA⁻¹Gₖ by the energy split, and its
# report: the largest cancellation factor over the terms, each term's
# Σ|energies| over |Σ energies| in its diagonal entry, summed over the blocks
# (with W = D_S̄⁻¹ of one sign, |W| is W and its sums are those of the Gram
# matrices), on the block path over the chunks, and with the wall's span
# over the complement's split and the span's term (`_energySums`).
function _energyHessian(setup::Union{_DirectSetup, _ChunkedSetup, _WallSetup},
                        q::Quadratic{T}, G::AbstractMatrix, m::Integer,
                        K::Integer, workspace::Workspace
                        )::Tuple{Matrix, HessianReport} where {T}
    RealT = real(T)
    (; Hm, signed, magnitude) = try
        _energySums(setup, q, G, m, K, workspace)
    catch err
        err isa SingularException || rethrow()
        return fill(RealT(NaN), m, m),
               HessianReport(:energy, :singular, NaN, NaN, NaN, Float64[],
                             NaN, 0)
    end
    factors = [iszero(total) ? one(RealT) : total / abs(entry)
               for (total, entry) in zip(magnitude, signed)]
    status = all(isfinite, Hm) ? :converged : :singular
    return Hm, HessianReport(:energy, status,
                             Float64(maximum(factors; init = one(RealT))), NaN,
                             NaN, Float64[], NaN, 0)
end

# The sums of the energy Hessian: Hm = Σₖ 2 Re GₖᴴA⁻¹Gₖ, and for each diagonal
# entry its energies' sum (signed) and the sum of their magnitudes
# (magnitude), from the energy split of G, which it overwrites. Throws
# SingularException where the bordered system is singular.
function _energySums(setup::_DirectSetup, q::Quadratic{T}, G::AbstractMatrix,
                     m::Integer, K::Integer,
                     workspace::Workspace)::NamedTuple where {T}
    RealT = real(T)
    split = _energySplit!(setup, q, G, workspace, :hessian; overwrite = true)
    (; P, xS, η) = split
    dS, Λ = setup.partition.dS, setup.compressed.Λhost
    absolute = setup.system.negativeRest == 0 ? nothing :
               vec(Array(sum(abs.(setup.system.inverseDiagonal) .* abs2.(P);
                             dims = 1)))
    Hm = zeros(RealT, m, m)
    signed, magnitude = zeros(RealT, m), zeros(RealT, m)
    for k in 0:K
        block = k*m+1:(k+1)*m
        diagonal, coordinates, core = _energyParts(split, setup, block, block)
        Hm .+= 2 .* real.(diagonal .+ coordinates .+ core)
        signed .+= real.(diag(diagonal) .+ diag(coordinates) .+ diag(core))
        magnitude .+= (absolute === nothing ? real.(diag(diagonal)) :
                                              absolute[block]) .+
                      vec(sum(abs.(dS) .* abs2.(xS[:, block]); dims = 1)) .+
                      vec(sum(abs2.(η[:, block]) ./ abs.(Λ); dims = 1))
    end
    return (; Hm, signed, magnitude)
end

# The Hessian's m × m block by conjugate gradients with quadrature bounds
# (`_quadratureSolve!`), and its report. Column k·m + i of G belongs to index
# i, so the 1 + K columns of an index form a group, and the index's diagonal
# entry H_ii = 2 Σₖ ĝ_{i,k}ᴴA⁻¹ĝ_{i,k} is bracketed to the relative
# tolerance. With the true residuals R = G − AZ and Z's errors E = A⁻¹R,
# GᴴA⁻¹G = ZᴴG + RᴴZ + EᴴAE exactly, so the estimate
# Ĥ = 2 Re Σₖ (ZₖᴴGₖ + RₖᴴZₖ) misses H by 2 Re Σₖ EₖᴴAEₖ ⪰ 0, second order in
# the errors (GᴴZ alone would miss by RᴴZ, first order, off the diagonal):
# 0 ≤ H_ii − Ĥ_ii ≤ β_i = 2Σₖ (b_{i,k} + δ_{i,k}) and
# |H_ij − Ĥ_ij| ≤ √(β_iβ_j), with b the Gauss–Radau bounds and δ the drift
# |ℓ − ĥ| of each column between its Gauss rule ℓ, from the recurrence, and
# its own ĥ = Re(zᴴĝ + rᴴz), from the true residual: the two are equal in
# exact arithmetic, and once rounding along stiff factored directions stalls
# the iterates while the recurrence goes on, ℓ climbs past H and δ covers
# what b no longer does (developer notes §10). The report's bounds β are laid
# out on the multipliers' layout (`indices`), its errorBound is max_i β_i/Ĥ_ii,
# and its status `:stagnated` where the drift alone exceeds the tolerance.
# The rounding of the inner products adds about ε times their condition,
# 2Σₖ|z_{i,k}|ᴴ|ĝ_{i,k}| / Ĥ_ii, whose largest value over the indices is the
# report's cancellation factor.
function _quadratureHessian(q::Quadratic{T}, G::AbstractMatrix, m::Integer,
                            K::Integer, indices::AbstractVector{<:Integer},
                            multipliers::Integer, method::ConjugateGradient,
                            tolerance::Real, eigenMethod::EigenMethod,
                            workspace::Workspace;
                            restricted::Union{Nothing, _Restricted} = nothing,
                            held::Union{Nothing, _Restricted} = nothing,
                            base::Union{Nothing, AbstractVector} = nothing
                            )::Tuple{Matrix, HessianReport} where {T}
    RealT = real(T)
    if _hasEqualities(q)
        # On S: the same on the restricted quadratic (the slot's, where it
        # keeps one), the columns on S's directions (src/solve/
        # restricted.jl), whose energies are those of the constrained
        # inverse; `held` for a preconditioner held to those directions.
        restricted === nothing && (restricted = _restricted(q))
        _ontoEqualities!(G, restricted.projector, false)
        return _quadratureHessian(restricted.quadratic, G, m, K, indices,
                                  multipliers, method, tolerance,
                                  eigenMethod, workspace; base,
                                  _heldKeyword(method, restricted)...)
    end
    # (Its own iteration: the quadrature deflates nothing, §7. The node is
    # that of the preconditioner as it is, which bounds the held one's
    # spectrum too: on the directions the two have one quadratic form, and
    # on the equalities' span the held pencil's eigenvalue is 1.)
    # (Its node is the pointwise part's: the preconditioner keeps no
    # columns here, whatever the method asks of its solves.)
    setup = _cgSetup(method, q, workspace; deflate = false, held,
                     columns = false)
    μ = _preconditionedBound(q, setup, eigenMethod, workspace)
    Z = workspaceArray(workspace, (:lagrangian, :hessianZ), G, T, size(G)...)
    groups = [mod1(j, m) for j in axes(G, 2)]
    result = _quadratureSolve!(Z, setup, method, q, G, μ, groups, tolerance,
                               workspace; base)
    if result.status in (:negativeCurvature, :unresolvedCurvature)
        return fill(RealT(NaN), m, m),
               HessianReport(:quadrature, result.status, NaN, NaN, NaN,
                             fill(NaN, multipliers), Float64(μ),
                             result.iterations)
    end
    R = result.errors
    Hm = zeros(RealT, m, m)
    own = zeros(RealT, size(G, 2))               # each column's ĥ
    for k in 0:K
        block = k*m+1:(k+1)*m
        Zk, Gk, Rk = view(Z, :, block), view(G, :, block), view(R, :, block)
        energies = Array(multiply(Zk', Gk)) .+ Array(multiply(Rk', Zk))
        Hm .+= 2 .* real.(energies)
        own[block] .= real.(diag(energies))
    end
    columns(i) = i:m:size(G, 2)
    drift = abs.(result.lower .- own)
    δ = [2 * sum(view(drift, columns(i))) for i in 1:m]
    β = [2 * sum(view(result.upper, columns(i))) + δ[i] for i in 1:m]
    relative(x, i) = iszero(x) ? zero(RealT) :
                     Hm[i, i] > 0 ? x / Hm[i, i] : RealT(Inf)
    status = result.status === :converged && μ > 0 &&
             any(i -> relative(δ[i], i) > tolerance, 1:m) ? :stagnated :
             result.status
    bounds = zeros(multipliers)
    bounds[indices] .= β
    residual = maximum(_residuals(R, Z, setup.normA, _columnNorms(G));
                       init = zero(RealT))
    return Hm, HessianReport(:quadrature, status,
                             _diagonalCondition(Hm, Z, G, m), residual,
                             Float64(maximum(i -> relative(β[i], i), 1:m;
                                             init = zero(RealT))),
                             bounds, Float64(μ), result.iterations)
end

# The same through a setup of conjugate gradients with the wall's span
# (`_wallSetup`, src/solve/wall.jl): with A⁻¹ = B⁺ + VΘ⁻¹Vᴴ the energies
# split,
#
#     GᴴA⁻¹G = (ΠG)ᴴB⁺(ΠG) + (VᴴG)ᴴΘ⁻¹(VᴴG),
#
# the complement's by the quadrature on the held quadratic, whose spectrum
# lies above the wall's, and the span's from its eigenvalues, exactly. The
# span's term is each index's `base` in the quadrature's stop, so that the
# tolerance is relative to the whole entry: at the wall, where the span's
# term is nearly all of it, the complement's columns stop early. The
# bounds are the complement's (the span's term carries none), and the
# report's errorBound is relative to the whole entries; its node,
# residual, cancellation and iterations are the complement's. A span whose
# Θ is not positive gives no energies: a Hessian of NaN, with the status
# `:negativeCurvature` for a negative entry and `:singular` for a zero or
# one that is not a number. G is overwritten.
function _quadratureHessian(setup::_WallSetup{<:_ComplementProducts},
                            q::Quadratic{T}, G::AbstractMatrix, m::Integer,
                            K::Integer, indices::AbstractVector{<:Integer},
                            multipliers::Integer, method::ConjugateGradient,
                            tolerance::Real, eigenMethod::EigenMethod,
                            workspace::Workspace
                            )::Tuple{Matrix, HessianReport} where {T}
    RealT = real(T)
    (; inner, quadratic, θ) = setup
    proper = all(x -> isfinite(x) && !iszero(x), θ)
    if !proper || any(<(0), θ)
        return fill(RealT(NaN), m, m),
               HessianReport(:quadrature,
                             proper ? :negativeCurvature : :singular, NaN,
                             NaN, NaN, fill(NaN, multipliers), 0.0, 0)
    end
    c = _spanMeasure(setup, G)
    spanEnergies = vec(sum(abs2.(c) ./ θ; dims = 1))
    base = [sum(view(spanEnergies, i:m:size(G, 2))) for i in 1:m]
    Hm, report = _quadratureHessian(quadratic, G, m, K, indices, multipliers,
                                    method, tolerance, eigenMethod,
                                    workspace; restricted = inner.restricted,
                                    base)
    report.status in (:negativeCurvature, :unresolvedCurvature) &&
        return Hm, report
    for k in 0:K
        ck = view(c, :, k*m+1:(k+1)*m)
        Hm .+= 2 .* real.(ck' * (ck ./ θ))
    end
    β = report.bounds[indices]
    relative(x, i) = iszero(x) ? zero(RealT) :
                     Hm[i, i] > 0 ? x / Hm[i, i] : RealT(Inf)
    return Hm, HessianReport(report.form, report.status, report.cancellation,
                             report.residual,
                             Float64(maximum(i -> relative(β[i], i), 1:m;
                                             init = zero(RealT))),
                             report.bounds, report.eigenvalueBound,
                             report.iterations)
end

# The largest condition of the inner products that form H's diagonal from
# the solves Z = A⁻¹G of its columns (m multipliers, column km + i for field
# k): Σ|z|ᴴ|ĝ| over multiplier i's columns, twice, relative to Hᵢᵢ (0 where
# every product is zero, Inf where Hᵢᵢ is not positive), and at least 1.
function _diagonalCondition(Hm::AbstractMatrix{RealT}, Z::AbstractMatrix,
                            G::AbstractMatrix,
                            m::Integer)::Float64 where {RealT<:Real}
    magnitudes = _columnAbsDots(Z, G)
    condition = [2 * sum(view(magnitudes, i:m:size(G, 2))) for i in 1:m]
    relative(x, i) = iszero(x) ? zero(RealT) :
                     Hm[i, i] > 0 ? x / Hm[i, i] : RealT(Inf)
    return Float64(maximum(i -> relative(condition[i], i), 1:m;
                           init = one(RealT)))
end

# The solve-based form: every column solved, Z = A⁻¹G, and Σₖ 2 Re GₖᴴZₖ, with
# the solve's status, residual and iterations and the inner products'
# condition in a report of form :solve. It is hessian!'s form for a direct
# method with rule parts (developer notes §11), and the reference of the
# tests and experiments.
function _solvedHessian(q::Quadratic{T}, G::AbstractMatrix, m::Integer,
                        K::Integer, method::SolveMethod, workspace::Workspace;
                        norms = nothing
                        )::Tuple{Matrix, HessianReport} where {T}
    Z = workspaceArray(workspace, (:lagrangian, :hessianZ), G, T, size(G)...)
    # A direct method with the rules' kept norms (`norms`, from a Lagrangian).
    result = method isa DirectSolve ?
             _solve!(method, q, Z, G, workspace; norms) :
             solve!(Z, q, G; method, workspace)
    Hm = zeros(real(T), m, m)
    for k in 0:K
        columns = k*m+1:(k+1)*m
        Hm .+= 2 .* real.(Array(multiply(view(G, :, columns)',
                                         view(Z, :, columns))))
    end
    cancellation = all(isfinite, Hm) ? _diagonalCondition(Hm, Z, G, m) : NaN
    return Hm, HessianReport(:solve, result.status, cancellation,
                             result.residual, NaN, Float64[], NaN,
                             result.iterations)
end

# Workspace k's structure for the sums Q(w) = Σⱼ wⱼqⱼ of the Lagrangian's
# terms (`_termSum!`), kept in `store` (the Lagrangian's `scratch` for
# hessianTimes!, its `directionScratch` for directionQuadratic!, so that the
# quadratic one returns outlives the other's calls): the evaluation slots'
# structure with an empty quadratic in the objective's place, so that the
# sum holds the families' parts only. Built at its first use, by the task
# using workspace k only, so concurrent tasks in distinct workspaces do not
# race.
function _termStructure!(store::Vector, L::Lagrangian{T},
                         k::Integer)::_WorkspaceScratch where {T}
    _workspace(L, k)
    scratch = store[k]
    scratch === nothing || return scratch
    layout = L.objective.layout
    empty = isMixed(layout) ?
            Quadratic{T}(L.objective.n; blockSizes = _coordinateSizes(layout),
                         fields = layout.fields) :
            Quadratic{T}(L.objective.n; blockSizes = layout.sizes)
    firsts = [_representative(L, f) for f in eachindex(L.families)]
    copies, plan, quadratic =
        _evalSlotStructure(empty, L.families, firsts, L.into,
                           L.objective.layout)
    return store[k] = _WorkspaceScratch(copies, quadratic, plan)
end

# Q(w) = Σⱼ wⱼqⱼ over the active terms, assembled into a workspace's
# structure for it as an evaluation slot is, the objective left out: each
# family's term by its combine rule, each scalar constraint by its weight in
# the sum. The weights are laid out as the multipliers, taken in the
# Lagrangian's precision (as the multipliers are, so that no rule's
# broadcast runs in another), and those of inactive multipliers are not read.
function _termSum!(scratch::_WorkspaceScratch, L::Lagrangian{T, RealT},
                   w::AbstractVector{<:Real})::Quadratic where {T, RealT}
    return _assembleInto!(scratch.quadratic, scratch.plan, scratch.copies, L,
                          convert(Vector{RealT}, w), false)
end

# Σⱼ wⱼqⱼ assembled into `quadratic` by its sum plan, as assemble! does at an
# evaluation slot's multipliers and _termSum! at a direction's weights: each
# family's term by its combine rule into its copy of the structure (weight
# one in the sum), each scalar constraint by its weight in the sum, and the
# objective, the plan's first term, with weight one when `objective` (an
# evaluation slot's) and zero otherwise (a workspace's structure, whose first
# term is an empty quadratic). The weights `w` are laid out as the
# multipliers, in the Lagrangian's precision. Returns `quadratic`.
function _assembleInto!(quadratic::Quadratic, plan::SumPlan, copies::Vector,
                        L::Lagrangian{T, RealT}, w::AbstractVector{RealT},
                        objective::Bool)::Quadratic where {T, RealT}
    α = zeros(RealT, 1 + length(L.families))
    α[1] = objective ? one(RealT) : zero(RealT)
    for (f, family) in enumerate(L.families)
        if _isScalar(family)
            α[1 + f] = w[L.offsets[f]+1]
        else
            _familyTerm!(copies[f], L, f, w)
            α[1 + f] = 1
        end
    end
    return weightedSum!(quadratic, α, plan)
end
