# The operations on an evaluation slot of a Lagrangian: setting its
# multipliers, assembling, solving, the definite check, and computing the
# certificates, gradients, point errors and the Hessian's columns (developer
# notes §10).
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
is dropped: it was the last point's. (A program whose next check should
start from it keeps a copy, for [`definiteCheck!`](@ref)'s `lastWall`.)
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
do. A [`SolveSetup`](@ref) that a caller holds of the slot's last solve no
longer serves it: the quadratic is another.
"""
function assemble!(L::Lagrangian, evalSlot::Integer)::Lagrangian
    s = _evalSlot(L, evalSlot)
    _assembleInto!(s.quadratic, s.plan, s.copies, L, s.multipliers, true)
    s.stage = :assembled
    s.assembly += 1                  # a caller's setup of the last is past
    s.solved = nothing               # all formed again at their first use
    s.gram = nothing
    s.restricted = nothing
    return L
end

"""
    solve!(L, evalSlot; workspace = 1, method = L.solveMethod,
           deflation = nothing, wall = nothing, setup = nothing)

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
gradients solve its complement by products. On a slot with rule parts the
methods by products take it, and of the direct methods the merged solve
(`DirectSolve`'s `merged`): the bordered systems refuse it by name. A slot
held to equalities takes it on S, the columns' parts on S's directions. On
a mixed layout the span is on the realified
rows, as the slot's vectors are, and a wall on complex coordinates takes
both of its realified columns (a direction and i times it: the
realification's eigenvalue is double).

The direct solve follows the Lagrangian's block plan ([`blockPlan`](@ref)`(L)`).
`setup`, a [`SolveSetup`](@ref) of the caller's, receives what the solve
builds, in storage of its own: the direct solve's setup (the compression,
the factorization of the pointwise part, the partition and the bordered
system, each chunk's on the block path; with `wall`, those of the quadratic
with the span eliminated, and the span's Schur complement), and that of
conjugate gradients with `wall` (the span's basis, the quadratic held to
its complement with its restricted quadratic, and the span's Schur
complement), and what their solves without one share (the stiff columns'
coarse system and the preconditioner's set-up, which the solves of a
caller's right-hand sides then make no more). The slot's later operations
at this point then take it by
their own `setup`, and build none of it again where it serves them: the
solve of a caller's right-hand sides (`solve!(Z, L, evalSlot, G)`: the
Hessian's columns, for instance), the direct definite checks and the check
on the wall's complement ([`WallComplement`](@ref), which then makes no
solve of the span of its own), and the certificates' refinement. The slot
itself keeps nothing of the solve but its results: without `setup` the
setup is made in the workspace and lasts the call. What `setup` held
before is replaced (its Gram matrix of the factor groups is taken where it
still holds).
"""
function solve!(L::Lagrangian, evalSlot::Integer; workspace::Integer = 1,
                method::SolveMethod = L.solveMethod,
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                wall::Union{Nothing, AbstractVecOrMat} = nothing,
                setup::Union{Nothing, SolveSetup} = nothing
                )::Tuple{SolveResult, Union{Nothing, SolveResult}}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "solve!")
    K = length(L.μ)
    span = _slotWall(L, evalSlot, method, wall, "solve!")
    # The setup is made in the caller's storage, or in the workspace for
    # this call alone; the caller's holds none until the solve has
    # succeeded.
    setup === nothing || (setup.setup = nothing)
    storage = setup === nothing ? ws : setup.workspace
    made = nothing
    Ŷ, Ŵ = K == 0 ? (nothing, nothing) :
                     (view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K))
    # The merged solve is of the slot's quadratic as it is assembled, and
    # makes no solved form: with the caller's setup, from the columns'
    # factor that it keeps from point to point. What it declines goes on as
    # every direct solve.
    # (The checks are the direct solve's own: the rules' before it, as
    # `_solveKeepingSetup!` makes it, and after a decline the refusal of a
    # wall's span beside rule parts, which the bordered systems do not
    # take: `_directSolves!`. A slot beyond the direct methods' range they
    # refuse themselves, by name.)
    takesMerged = _takesMerged(method, s)
    takesMerged && _checkRules(s.quadratic, "solve!")
    merged = takesMerged ?
             _mergedSolves!(s.x, Ŷ, s.quadratic, Ŵ, method, ws; wall = span,
                            held = setup === nothing ? nothing :
                                   setup.factor) :
             _isMerged(method) && _isChunked(s.blockPlan) ? :chunks : nothing
    merged isa Symbol && _declinedSpan(s.quadratic, span, merged, "solve!")
    merged isa Tuple || (merged = nothing)
    # So does the solve by products on the columns' complement, and what it
    # declines goes on by the method without it.
    if _takesComplement(method)
        _checkRules(s.quadratic, "solve!")
        merged = _complementSolves!(
            s.x, Ŷ, s.quadratic, Ŵ, method, ws, storage; wall = span,
            deflation = _checkDeflation(s.quadratic, deflation, "solve!"),
            held = setup === nothing ? nothing : setup.factor)
        merged isa Tuple || (merged = nothing)
        method = _withoutComplement(method)
    end
    q = merged === nothing ? _structural(L, s, setup) : s.quadratic
    if merged !== nothing
        stationary, fields, made = merged
    elseif method isa DirectSolve
        # (A direct setup with the span takes no kept Gram matrix: the held
        # quadratic's groups are not the slot's.)
        stationary, fields, made =
            _solveKeepingSetup!(s.x, Ŷ, q, Ŵ, _withoutMerged(method), ws,
                                storage;
                                plan = s.blockPlan, norms = _keptNorms(L, q),
                                keptGram = span === nothing ?
                                           _keptGram!(setup, s) : nothing,
                                projector = _slotProjector(L, s), wall = span,
                                given = s.quadratic)
    elseif span !== nothing
        # By products with the wall's span eliminated
        # (src/solve/wallProducts.jl): one setup for both solves, kept as a
        # direct solve's is.
        deflation = _checkDeflation(q, deflation, "solve!")
        made = _wallSetup(method, q, span, storage,
                          isMixed(q) ? nothing : s.blockPlan;
                          projector = _slotProjector(L, s), deflation,
                          gram = _keptGram!(setup, s), given = s.quadratic)
        stationary = _wallSolve!(s.x, made, q, nothing, ws;
                                 countSetup = true, given = s.quadratic)
        fields = K == 0 ? nothing :
                 _wallSolve!(view(s.Ŷ, :, 1:K), made, q,
                             view(L.Ŵ, :, 1:K), ws; given = s.quadratic)
    elseif (restricted = _slotRestricted(L, s, method)) !== nothing
        # Held to equalities, by products: on the slot's restricted
        # quadratic, kept from one call to the next while it is assembled.
        # What the solves share of their set-up is the caller's to keep.
        deflation = _checkDeflation(q, deflation, "solve!")
        made = _newKept(method, setup, s)
        if K == 0
            stationary = _heldSolve!(method, q, s.x, nothing, ws; deflation,
                                     restricted, kept = made,
                                     given = s.quadratic)
            fields = nothing
        else
            stationary, fields = _heldSolveBoth!(
                method, q, s.x, view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K), ws;
                deflation, restricted, kept = made, given = s.quadratic)
        end
    else
        # The slot's plan spares the iterative methods planning q again for
        # ‖A‖ (a mixed slot's is its realification's business).
        plan = isMixed(q) ? nothing : s.blockPlan
        made = _newKept(method, setup, s)
        if K == 0
            stationary = _solveEntry!(s.x, nothing, q, nothing, method, ws,
                                      deflation, plan, nothing; kept = made,
                                      solved = q, given = s.quadratic)
            fields = nothing
        else
            stationary, fields = _solveEntry!(
                s.x, view(s.Ŷ, :, 1:K), q, view(L.Ŵ, :, 1:K), method, ws,
                deflation, plan, nothing; kept = made, solved = q,
                given = s.quadratic)
        end
    end
    setup === nothing || _keepSetup!(setup, s, made)
    s.stationary, s.fields = stationary, fields
    s.stage = :solved
    s.solves += 1
    count = stationary.negativeCount
    count !== nothing && count > 0 && (s.definiteness = :violated)
    for result in (stationary, fields)
        (result === nothing || result.direction === nothing) && continue
        # A unit vector, kept as the candidate source.
        copyto!(s.wall, result.direction)
        s.hasWall = true
        quotient = real(sum(conj.(s.wall) .* applyA(q, s.wall)))
        quotient < 0 && (s.definiteness = :violated)
        break
    end
    return stationary, fields
end

"""
    solve!(Z, L, evalSlot, G; workspace = 1, method = L.solveMethod,
           deflation = nothing, setup = nothing, wall = <setup's span>)

Solve A_λ Z = G at an evaluation slot, for right-hand sides of the caller's
(`G` and `Z` n × N, or vectors for one right-hand side, on the Lagrangian's
device): the Hessian's columns of [`hessianColumns!`](@ref), for instance,
whose solves are the moment factor's derivatives in the multipliers.

`setup` is the [`SolveSetup`](@ref) that the slot's own solve filled, and
`wall` the wall's span to eliminate, as in `solve!(L, evalSlot)`: by
default the span that `setup`'s solve took, and none without a setup. A
direct method on a quadratic without rule parts solves through `setup`
where it serves (the slot assembled as at that solve, the same span, the
same options of the factorization: then nothing is compressed, partitioned
or factored again but the bordered matrix) and through a setup of its own
otherwise, by the bordered system of the energy split with one
step of refinement of the split: the products gᴴz with columns along the
factored directions keep their accuracy, which the Hessian formed from them
reads (developer notes §10). Columns whose terms cancel between factor
groups are refined further, as in every direct solve ([`DirectSolve`](@ref),
`refinementSteps`; `details.refinement`). With `wall` the split is that of the
quadratic with the span eliminated, and the span's part comes from its Schur
complement.
The status is `:converged`, `:unsettled` where that refinement left a column
short of the working precision, or `:singular` where the solution is not
finite, and the residual the largest ‖gⱼ − A_λzⱼ‖/(‖A_λ‖‖zⱼ‖ + ‖gⱼ‖), from one
product per column. Conjugate gradients solve through `setup` where it
holds theirs (made with the same options; with a span, to a tolerance no
tighter), with the space of the directions `deflation` in the place of
the solve's where they are others, and their result then counts none of
the set-up's products but those of a space it makes. Otherwise, and for a
direct method with rule parts or any method with `Z` or `G` on another
device, the solve is
`solve!(Z, q, G)` on the slot's quadratic, with a setup of its own and the
directions `deflation` deflated (as in [`solve`](@ref)). Returns the
`SolveResult`; `G` is not changed. Needs the evaluation slot assembled.
"""
function solve!(Z::AbstractMatrix, L::Lagrangian{T}, evalSlot::Integer,
                G::AbstractMatrix; workspace::Integer = 1,
                method::SolveMethod = L.solveMethod,
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                setup::Union{Nothing, SolveSetup} = nothing,
                wall::Union{Nothing, AbstractVecOrMat} = _setupSpan(setup)
                )::SolveResult where {T}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    n = L.objective.n
    (size(G, 1) == n && size(Z) == size(G)) || throw(DimensionMismatch(
        "G and Z have sizes $(size(G)) and $(size(Z)); both are $n × N"))
    Base.mightalias(Z, G) && throw(ArgumentError("Z must not alias G"))
    _needStage(L, evalSlot, :assembled, "solve!")
    span = _slotWall(L, evalSlot, method, wall, "solve!")
    return _slotSolve!(Z, L, s, G, method, ws, deflation, span, setup)
end

# One right-hand side, as vectors: the same solve on n × 1 views.
function solve!(z::AbstractVector, L::Lagrangian, evalSlot::Integer,
                g::AbstractVector; options...)::SolveResult
    r = solve!(reshape(z, :, 1), L, evalSlot, reshape(g, :, 1); options...)
    return _withSolution(r, z)
end

"""
    definiteCheck!(L, evalSlot; workspace = 1, method = L.eigenMethod,
                   warmStart = :auto, lastWall = nothing, ruleVector = nothing,
                   startPerturbation = 0.05, rng = Xoshiro(0),
                   setup = nothing, wall = <setup's span>)

The definite check of the evaluation slot's assembled quadratic, the only
operation that sets the labels `:verified` and `:singular`. Returns the
`EigenResult` and keeps it. With an eigenpair method (`DirectEigen`,
`PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`, `TwoPathDavidson`,
`ShiftInvertDavidson`, `CertifiedDavidson`) the eigenvector goes into the
evaluation slot's wall direction; with `InertiaCount` there is none, and the
wall direction is marked absent. It needs the evaluation slot assembled.

`warmStart` starts the iterative methods (the direct ones take no start). By
default (`:auto`) the start is made from what the caller remembers of an
earlier point, which a slot does not keep: `lastWall`, the wall direction
the program found last (the eigenvector of a check, or a solve's direction
of negative curvature: a copy of [`wallDirection`](@ref), a vector of the
slot's on the Lagrangian's device), and `ruleVector`, the verification's
vector that came with it where the check that found it verified the rule
side, its eigenvector the other blocks' own (`details.ruleVector` of
[`TwoPathDavidson`](@ref)). In a dual loop the bottom of the spectrum moves
little from one point to the next: the Davidson methods start from
`lastWall`, and a method whose starting block holds two vectors or more
from `lastWall` and `ruleVector`, as they are, so that the verification
starts near the rule side's bottom. A starting block of one vector
(`blockSize = 1`, or a `ShiftInvertDavidson` started by such a method) is
`lastWall` plus `startPerturbation` times its norm along a random unit
vector, so that the start has a component along every eigenvector, the new
bottom one included; `rng` draws that direction and the random vectors that
fill a method's start, as in [`definiteCheck`](@ref). Without `lastWall`
the slot's own wall direction serves where it has one, found at its
multipliers as they are; without either there is no such start. Lanczos
starts from [x Ŷ] when the evaluation slot is solved, and the split
certificate from [x Ŷ] and the wall direction, `lastWall` or the slot's.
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
within `ruleSchurLimit`; or there are no rule parts), when its bracket
bounds λ_min below, from its vector and one certified count, and the slot
is labelled as by `DirectEigen`'s bracket.
`CertifiedDavidson`, the default where a rule is known only by its
products, bounds it below by its certificate (the split's by default), and
a lower end that does not reach above zero under a positive λ leaves the
slot `:unverified`, as for `TwoPathDavidson`, never `:singular`.

The direct methods follow the Lagrangian's block plan, as the slot's solve
does. `wall` names the wall's span for them to eliminate, as in
[`definiteCheck`](@ref) and as the slot's solve takes it (the slots that
refuse it there refuse it here): the counts are then those of the
complement and of the span's Schur complement, which resolve λ_min at the
wall where the structured counts alone cannot. [`WallComplement`](@ref)
takes it too, and checks A held to the span's complement by products and
bounds λ_min from that check and the span's Schur complement;
`ShiftInvertDavidson` starts from the span's least Ritz vector, beside its
warm start, and eliminates nothing; the other iterative methods ignore
it. By default it is the span that `setup`'s solve took, and none without
a setup.
`setup` is the [`SolveSetup`](@ref) that the slot's solve filled. Where it
serves (the slot assembled as at that solve, and the same span), the direct
methods start from the direct solve's setup (the compression, the pairs'
eigendecompositions, and where they hold at every shift the factorization
of the pointwise part, each chunk's on the block path; with `wall`, the
span and those of the quadratic with the span eliminated), when they
compress with the same `coreTolerance`, their results those of a fresh
start bit for bit, and `WallComplement` from that of conjugate gradients
with the span, its results a fresh start's to rounding.
"""
function definiteCheck!(L::Lagrangian, evalSlot::Integer;
                        workspace::Integer = 1,
                        method::EigenMethod = L.eigenMethod,
                        warmStart = :auto,
                        lastWall::Union{Nothing, AbstractVector} = nothing,
                        ruleVector::Union{Nothing, AbstractVector} = nothing,
                        startPerturbation::Real = 0.05,
                        rng::AbstractRNG = Xoshiro(0),
                        setup::Union{Nothing, SolveSetup} = nothing,
                        wall::Union{Nothing, AbstractVecOrMat} =
                            _setupSpan(setup))::EigenResult
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "definiteCheck!")
    span = _slotWall(L, evalSlot, method, wall, "definiteCheck!")
    # The caller's start is checked and read before the eigenvector is
    # written into the wall direction, which it may be.
    warmStart === :auto && (warmStart = _automaticStart(
        L, s, method, ws, rng, startPerturbation,
        _startVector(s, lastWall, "lastWall"),
        _startVector(s, ruleVector, "ruleVector")))
    systems = _keptSystems(_keptSetup(s, setup), method, ws, span)
    # By the merged points, of the slot's quadratic as it is assembled and
    # before any solved form: from the setup of the slot's merged solve
    # where the caller holds it and it serves, or a point made here on the
    # columns' factor that the caller keeps (`_mergedCheck`). What those
    # counts do not decide goes on by the bordered systems.
    if _takesMerged(method, s)
        _checkRules(s.quadratic, "definiteCheck!")
        result = _mergedCheck(method, s.quadratic,
                              systems isa _MergedSetup ? systems : nothing;
                              wall = span,
                              held = setup === nothing ? nothing :
                                     setup.factor,
                              _startKeyword(method, rng)...)
        if result !== nothing
            result = _eigenvectorInto!(s.wall, result, s.quadratic)
            s.hasWall = result.w !== nothing
            s.check = result
            s.definiteness = _definitenessLabel(result, method)
            return result
        end
        method = _withoutMerged(method)
        systems isa _MergedSetup && (systems = nothing)
    end
    q = _structural(L, s, setup)
    # Without a setup that serves, the direct methods take the slot's block
    # plan, as its solve does, so that a fresh start gives what the setup
    # gives, from the Gram matrix the caller's setup keeps (none with the
    # span, whose quadratic has other groups).
    keptGram = systems === nothing && span === nothing &&
               method isa Union{DirectEigen, InertiaCount} ?
               _keptGram!(setup, s) : nothing
    # Held to equalities, the iterative checks run on the slot's restricted
    # quadratic, kept while it is assembled.
    systems === nothing && (systems = _slotRestricted(L, s, method))
    result = _definiteCheckInto!(s.wall, q, method, warmStart, rng, ws,
                                 systems; plan = s.blockPlan,
                                 norms = _keptNorms(L, q), keptGram,
                                 wall = span, given = s.quadratic)
    s.hasWall = result.w !== nothing
    s.check = result
    s.definiteness = _definitenessLabel(result, method)
    return result
end

"""
    certificates(L, evalSlot; workspace = 1, roundingUnits = 32,
                 refine = false, refineMethod = L.solveMethod,
                 refineRounds = 3, errorBounds = false, setup = nothing,
                 wall = <setup's span>)

The [`DualCertificates`](@ref) of a solved evaluation slot: the bound D(λ)
certifies, the raw dual q_λ(x̃) and the correction for the solve's residual
between them, the scale of the dual's terms, the wall-source energy R and the
penalized dual D̆ = q_λ(x̃) + R, the Shor value P̆, the gap term λᵀe with the
gradient of D̆ that it is formed from ([`gradient!`](@ref)'s), the point
errors ‖e‖∞, the defect of the identity D̆ − P̆ = λᵀe + 2R (developer notes
§1), a bound on the distance of x̃ from the exact point, the label and whether
the multipliers are in the cone, and the solve's and the last definite
check's certificates. With `errorBounds = true`, also the bounds on the
distance of the fields from the exact ones and on the errors of the gradient
and of R (`fieldDisplacement`, `gradientError`, `energyError`), which are
`nothing` otherwise: they take the fields' residuals, K products with A_λ,
and a norm bound of every representative and fold, and no other certificate
reads them.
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
precision (`Twice64` for Float64, BigFloat at twice its precision for
BigFloat; `extendedType`) and one more solve with `refineMethod`,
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
slot's solve does (`solve!(L, evalSlot)`; by default the span that
`setup`'s solve took, and none without a setup): at the wall a direct solve
without the span leaves a residual that sets the refined bound, far above
the correction it bounds, and conjugate gradients solve with the span
eliminated, through `setup`, the [`SolveSetup`](@ref) that the slot's
solve filled, where it serves (a slot on the host whose solve named the
same span; otherwise each of the refinement's solves makes its own). With
or without the refinement, `setup` spares the bound on ‖A_λ‖ that the
certificates of a program held to equalities take, and the refinement's.
Where a direct solve's residual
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
                      errorBounds::Bool = false,
                      setup::Union{Nothing, SolveSetup} = nothing,
                      wall::Union{Nothing, AbstractVecOrMat} =
                          _setupSpan(setup)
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
                             refineRounds, span; roundingUnits, setup,
                             errorBounds)
    energy, energyError = refine && K > 0 && s.check !== nothing &&
                          s.check.bracket[1] > 0 ?
                          _refinedEnergy(L, s, s.check.bracket[1];
                                         roundingUnits, setup) :
                          (_energy(L, s), bounds.energyError)
    errorBounds || (energyError = nothing)       # (the refined energy's too)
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
                            penalized, shor, gap, g, pointErrors, defect,
                            bounds.displacement, bounds.fieldDisplacement,
                            bounds.gradientError, energyError,
                            s.definiteness, inCone,
                            s.definiteness === :verified && inCone, status,
                            residual, factorizationError, stationary.coreRank,
                            stationary, fields, bounds.refinement, s.check)
end

"""
    wallSpan(setup)

The wall's span that the solve which filled `setup` took (a
[`SolveSetup`](@ref); `solve!(L, evalSlot; wall, setup)`): a copy of the
columns that named it, n × K on the Lagrangian's device, which the
operations given `setup` take as their `wall` by default. `nothing` where
that solve named none or has not been made.
"""
wallSpan(setup::SolveSetup)::Union{Nothing, AbstractMatrix} =
    _setupSpan(setup)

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
    errors!(E, L, evalSlot; workspace = 1, fields = nothing, point = nothing)

The point errors of family f's underlying constraints at the evaluation
slot's moment factor, into `E` (n_f × (1 + K), real, on the Lagrangian's
device): E[i, 1] = q_{f,i}(x) and E[i, 1 + k] = −yₖᴴA_{f,i}yₖ with
yₖ = μₖŷₖ, by the family's errors function on its rows; e_f = E·1 is the
gradient of D̆ with respect to the collection's underlying multipliers.
Needs the evaluation slot solved; an `E` on another device receives a copy,
with a warning.

Without `f`, those of every family at once: `E` then has the rows of all
the families' underlying constraints, family after family (Σ_f n_f of them,
the layout of the full dual's vectors), and each family's rows are its own
call's to the bit. [`pairings!`](@ref), [`errorsAlong!`](@ref) and
[`gradientNorms!`](@ref) take every family the same way.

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
    _checkGivenFields(L, fields)
    size(E) == (family.count, 1 + columns) || throw(DimensionMismatch(
        "E has size $(size(E)); family $f's point errors are " *
        "$(family.count) × $(1 + columns)"))
    _checkGivenPoint(L, point)
    _needStage(L, evalSlot, :solved, "errors!")
    return _familyOperation!(E, L, s, f, ws, fields, point, "errors!", "E",
                             "errors") do out, x, Y
        _errors!(family.data, out, x, Y)
    end
end

function errors!(E::AbstractMatrix, L::Lagrangian, evalSlot::Integer;
                 workspace::Integer = 1,
                 fields::Union{Nothing, AbstractMatrix} = nothing,
                 point::Union{Nothing, AbstractVector} = nothing
                 )::AbstractMatrix
    return _everyFamily!(E, L, evalSlot, workspace, fields, point,
                         "errors!", "E") do rows, f, fields, point
        errors!(rows, L, evalSlot, f; workspace, fields, point)
    end
end

"""
    hessianColumns!(G, L, evalSlot; workspace = 1, multipliers = nothing)

The columns of the Hessian of the penalized dual D̆ with respect to the
global multipliers, at a solved evaluation slot, into `G` (n × m(1 + K), on
the Lagrangian's device, of the Lagrangian's element type T or one that
holds it: complex for a complex Lagrangian), for m multipliers. The Hessian
is

    H_ij = 2 Re Σ_{k=0}^{K} ĝ_{i,k}ᴴ A_λ⁻¹ ĝ_{j,k}.

Term j is q_j, a written representative R_{f,i} or an active store
Q_{f,j}, and ĝ_{j,k} is the body of Q̂_j f̂ₖ: with f̂₀ = (1, x), half the
gradient of q_j at x; with f̂ₖ = (0, μₖŷₖ), −μₖA_jŷₖ. Column k·m + j of `G`
holds ĝ_{j,k}, for the j-th multiplier and k = 0, …, K, from `hMul!` on the
family's rows; rows outside a term's family are zero. The columns are the
right-hand sides of the moment factor's derivatives (from
A_λx⊛ = b_λ − U_λC_λβ_λ and A_λyₖ = wₖ: ∂x⊛/∂λ_j = A_λ⁻¹ĝ_{j,0} and
∂yₖ/∂λ_j = A_λ⁻¹ĝ_{j,k}). A program forms the Hessian from their solves at
the slot, Z = A_λ⁻¹G by `solve!(Z, L, evalSlot, G)`, as
H_ij = 2 Re Σₖ ĝ_{i,k}ᴴz_{j,k}, and [x Y Z] spans the moment factor and its
first-order motion in the multipliers (developer notes §10, "Products for a
dual program"). H is positive semidefinite where A_λ ≻ 0, and singular
where a representative is parallel to a store (when the folded vector is
written again, for instance).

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
    _errors!(family.data, E, x, Yf)
    ones = fill!(workspaceArray(workspace, (:lagrangian, :ones), s.x, RealT,
                                columns), 1)
    e = multiply!(workspaceArray(workspace, (:lagrangian, :pointErrors, f),
                                 s.x, RealT, family.count), E, ones)
    return RealT(maximum(abs, e))
end

# The start of definiteCheck!(L, k) without the caller's (`warmStart =
# :auto`), from what the caller remembers (checked, `_startVector`): the
# last wall direction it found, at an earlier point (`lastWall`; without it
# the slot's own where it has one at its multipliers), and the
# verification's vector that came with it (`ruleVector`). For the Davidson
# methods the wall direction, with the verification's vector where the
# method's starting block holds two vectors or more (developer notes §11,
# "The verification's vector, carried to the next point"), and for a
# starting block of that one vector plus `perturbation` of its norm along a
# random unit vector, so that the start has a component along every
# eigenvector (developer notes §11, "A start from the previous point"); for
# Lanczos on a solved slot [x Ŷ], by broadcasts (hcat is not GPU safe), and
# for the split certificate the wall direction after them; otherwise none.
function _automaticStart(L::Lagrangian{T}, s::_EvalSlot, method::EigenMethod,
                         workspace::Workspace, rng::AbstractRNG,
                         perturbation::Real,
                         lastWall::Union{Nothing, AbstractVector} = nothing,
                         ruleVector::Union{Nothing, AbstractVector} = nothing
                         )::Union{Nothing, AbstractMatrix} where {T}
    n = length(s.x)
    wall = lastWall !== nothing ? lastWall : s.hasWall ? s.wall : nothing
    if method isa Union{TwoPathDavidson, ShiftInvertDavidson}
        wall === nothing && return nothing
        if ruleVector !== nothing && _startBlockSize(method) >= 2
            start = workspaceArray(workspace, (:lagrangian, :lastWall), s.x,
                                   T, n, 2)
            view(start, :, 1) .= wall
            view(start, :, 2) .= ruleVector
            return start
        end
        start = workspaceArray(workspace, (:lagrangian, :lastWall), s.x, T,
                               n, 1)
        start .= wall
        if _startBlockSize(method) == 1 && perturbation > 0
            g = _randomBlock(rng, s.x, T, n, 1)
            start .+= (perturbation * norm(start) / norm(g)) .* g
        end
        return start
    end
    (method isa Union{PreconditionedLanczos, SplitLanczos, CarriedSplit} &&
     s.stage === :solved) || return nothing
    K = length(L.μ)
    # The split's cluster also takes the wall direction.
    W = method isa Union{SplitLanczos, CarriedSplit} && wall !== nothing ?
        1 : 0
    start = workspaceArray(workspace, (:lagrangian, :warmStart, W), s.x, T, n,
                           1 + K + W)
    view(start, :, 1) .= s.x
    K > 0 && (view(start, :, 2:1+K) .= view(s.Ŷ, :, 1:K))
    W > 0 && (view(start, :, 2 + K) .= wall)
    return start
end

# A vector that a caller remembers for a check's automatic start
# (`lastWall`, `ruleVector` of definiteCheck!(L, k)), checked: a slot's
# vector, n entries, on the Lagrangian's device (one elsewhere is copied
# there, with a warning). Nothing for none.
function _startVector(s::_EvalSlot, v::Union{Nothing, AbstractVector},
                      name::String)::Union{Nothing, AbstractVector}
    v === nothing && return nothing
    length(v) == length(s.x) || throw(DimensionMismatch(
        "$name has length $(length(v)); a slot's vectors have " *
        "$(length(s.x))"))
    return _matchDevice(s.x, v, "definiteCheck!", name)
end

# The composite starts as its search does.
_automaticStart(L::Lagrangian, s::_EvalSlot, method::CertifiedDavidson,
                workspace::Workspace, rng::AbstractRNG, perturbation::Real,
                lastWall::Union{Nothing, AbstractVector} = nothing,
                ruleVector::Union{Nothing, AbstractVector} = nothing
                )::Union{Nothing, AbstractMatrix} =
    _automaticStart(L, s, method.search, workspace, rng, perturbation,
                    lastWall, ruleVector)

# The number of vectors a method starts from: a Davidson method's block, or
# for ShiftInvertDavidson that of the method that starts it.
_startBlockSize(method::EigenMethod)::Int =
    hasproperty(method, :blockSize) ? method.blockSize : 1
_startBlockSize(method::ShiftInvertDavidson)::Int =
    method.startMethod === nothing ? method.blockSize :
                                     _startBlockSize(method.startMethod)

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
# checked: through a direct method's setup, the caller's of the slot's
# solve (`kept`, a `SolveSetup`) where it serves (`_slotSetup`; with the
# wall's span `wall`, checked, `_slotWall`), held to equalities by products
# on its restricted quadratic (`_slotRestricted`), with solve!'s checks,
# and else `solve!(Z, q, G)`. Through a direct method's setup it is the
# split solve with its certificates (`_splitSolveCertified!`,
# src/solve/splitSolve.jl), for a refinement's `correction` with G the
# errors of solutions.
function _slotSolve!(Z::AbstractMatrix, L::Lagrangian, s::_EvalSlot,
                     G::AbstractMatrix, method::SolveMethod, ws::Workspace,
                     deflation, wall = nothing,
                     kept::Union{Nothing, SolveSetup} = nothing;
                     correction::Bool = false)::SolveResult
    # (Columns on another device go to the quadratic's own solve.)
    here = _sameDevice(Z, s.x) && _sameDevice(G, s.x)
    # By the merged solve, through the setup of the slot's solve or one
    # made here, of the slot's quadratic as it is assembled.
    merged = here && _takesColumns(s.quadratic, G) ?
             _mergedSlotSetup(s, method, wall, kept) : nothing
    if merged !== nothing
        _checkSolution(s.quadratic, Z, G, "Y")
        _checkUnaliased(s.quadratic, G, Z)
        return _mergedColumns!(Z, merged, method, G, ws; correction)
    end
    # By products on the columns' complement, the same way. (A refinement's
    # correction beside a span is the complement's part alone, which that
    # form has no solve for: the elimination by products has.)
    if _takesComplement(method)
        through = here && !(correction && wall !== nothing) &&
                  _takesColumns(s.quadratic, G) ?
                  _complementSlotSetup(s, method, wall, deflation, ws, kept) :
                  nothing
        if through !== nothing
            _checkSolution(s.quadratic, Z, G, "Y")
            _checkUnaliased(s.quadratic, G, Z)
            solved = Base.inferencebarrier(_complementSolve!)
            return solved(Z, through, G, ws; method,
                          countSetup = through !== _keptSetup(s, kept))
        end
        method = _withoutComplement(method)
    end
    q = _structural(L, s, kept)
    if here && wall !== nothing && method isa ConjugateGradient
        # By products with the span: through the setup of the slot's solve,
        # or one made here, whose products the result then counts.
        _checkSolution(q, Z, G, "Y")
        _checkUnaliased(q, G, Z)
        setup = _slotSetup(L, s, method, ws, wall, kept)
        return _wallSolve!(Z, setup, q, G, ws; method, correction,
                           given = s.quadratic,
                           countSetup = setup !== _keptSetup(s, kept),
                           deflation = _checkDeflation(q, deflation,
                                                       "solve!"))
    end
    restricted = here ? _slotRestricted(L, s, method) : nothing
    if restricted !== nothing
        _checkSolution(q, Z, G, "Y")
        _checkUnaliased(q, G, Z)
        return _heldSolve!(method, q, Z, G, ws;
                           deflation = _checkDeflation(q, deflation,
                                                       "solve!"),
                           restricted, given = s.quadratic,
                           kept = _servingKept(s, kept, method))
    end
    if here && wall === nothing && method isa ConjugateGradient
        # By products without a span: through what the slot's solve left
        # of its set-up, where the caller holds it and it serves.
        serving = _servingKept(s, kept, method)
        serving === nothing ||
            return _solveEntry!(nothing, Z, q, G, method, ws, deflation,
                                s.blockPlan, nothing; kept = serving,
                                solved = q, given = s.quadratic)
    end
    (here && method isa DirectSolve && q.rules === nothing) ||
        return _solveEntry!(nothing, Z, q, G, method, ws, deflation,
                            s.blockPlan, wall; solved = q,
                            given = s.quadratic)
    return _splitSolveCertified!(
        Z, _borderedSlotSetup(L, s, method, ws, wall, kept),
        _withoutMerged(method), q, G, ws; projector = _slotProjector(L, s),
        given = s.quadratic, correction)
end
