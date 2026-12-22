# The Lagrangian of a quadratically constrained program, assembled in
# evaluation slots at several multiplier points at once: construction,
# accessors and the operations on shared state (developer notes §10;
# src/qcqp/evalSlots.jl has the operations on an evaluation slot).
#
# With the objective q₀ and F constraint families, each with m_f
# representatives R_{f,1}, …, R_{f,m_f} (its instances; one by default) and
# s_f compressed constraints Q_{f,1}, …, Q_{f,s_f} (its stores; one by
# default),
#
#     L(λ, ν) = q₀ + Σ_f (Σᵢ λ_{f,i} R_{f,i} + Σⱼ ν_{f,j} Q_{f,j}),
#
# in the maximization convention: constraints are q(x) ≥ 0 or q(x) = 0, the
# primal is maximized and the dual minimized. q₀ has weight one and is never
# folded or rescaled, so its offset form stays exact (developer notes §2).
# A family's instances fold into its stores, each fold into one store;
# distinct families never share one (developer notes §10, "Instances and
# stores").
#
# The type holds the storage and the operations; the policy (which multipliers
# to try, when to check definiteness, when to fold, which representatives to
# choose) belongs to the dual programs. The types are in src/types.jl.

"""
    Lagrangian(objective, families; multipliers, instances = 1, stores = 1,
               evalSlots = 2, workspaces = 1, wallCapacity = 0,
               solveMethod = DirectSolve(T; statusCounts = false),
               eigenMethod, blockPath = :auto, barrier = nothing)

The Lagrangian L(λ, ν) = q₀ + Σ_f (Σᵢ λ_{f,i} R_{f,i} + Σⱼ ν_{f,j} Q_{f,j})
of the objective q₀ and the [`ConstraintFamily`](@ref)s `families` (a vector
or a tuple of them, or a single family), with storage for assembling,
solving and checking it at several multiplier points at once (developer
notes §10).

- **Layout, precision, device.** The layout is the objective's and T its
  element type; every array lives on the objective's device (the families are
  moved there with `adapt`), and the multipliers, gradients and Hessians are
  small and live on the host. Each family is converted to T, its
  representative and the data of the built-in structures' functions (real
  data to real(T); a caller's own functions keep theirs), and placed by its
  `into`; the family terms stay on their own blocks. The multipliers are
  converted to real(T).
- **Instances and stores.** Family f has m_f representatives R_{f,1}, …,
  R_{f,m_f}, its instances, and s_f compressed constraints Q_{f,1}, …,
  Q_{f,s_f}, its stores, each of the family's structure with a multiplier of
  its own, λ_{f,i} and ν_{f,j}. An instance folds into one store at a time,
  by default instance i into store ((i − 1) mod s_f) + 1
  ([`compress!`](@ref)): with one store every instance feeds it, with
  m_f stores each instance has its own. `instances` and `stores` give m_f and
  s_f: one number for every family that is not a scalar constraint, or one
  per family (a scalar constraint has one of each, and its store is never
  active). The first instance is the family's representative; the others
  start as copies of it, inactive until [`updateRepresentative!`](@ref)
  writes them, and the stores as copies of it, inactive until their first
  fold. An evaluation slot holds one term per family whatever m_f and s_f,
  so instances and stores add no rank to its quadratic.
- **Multipliers.** The layout is fixed: M + M_ν entries with M = Σ_f m_f and
  M_ν = Σ_f s_f, the λ_{f,i} family by family and instance by instance, then
  the ν_{f,j} family by family and store by store (see [`multipliers`](@ref)
  and [`multiplierIndices`](@ref)); with one instance and one store per
  family that is λ₁, …, λ_F, ν₁, …, ν_F. `multipliers` holds the F initial
  λ_{f,1}, a dual-feasible start that the caller provides; every other
  multiplier starts at zero. An instance's λ_{f,i} is inactive until its
  representative is written, and a store's ν_{f,j} until its first fold
  (always, for a scalar constraint): zero in gradients and Hessians, and left
  out by [`activeMultipliers`](@ref).
- **Evaluation slots.** `evalSlots` identical evaluation slots hold the
  multipliers, their copies of the families' structures, the assembled
  quadratic with the plan of its sum (built once: updates and folds change
  only values), the moment factor [x Ŷ], the certificates of the last solve
  and definite check, the definiteness label and the stage. The current
  evaluation slot is an index, so accepting a trial point copies nothing
  ([`accept!`](@ref)).
- **Workspaces.** `workspaces` workspaces hold the scratch storage of the
  operations on evaluation slots, which take the index of one
  (`workspace = 1` by default). Operations on distinct evaluation slots may
  run concurrently when each uses its own workspace; how tasks map to
  workspaces is the caller's choice (one per task, or one per evaluation slot
  to keep each slot's storage sized for it).
- **Walls.** At most `wallCapacity` wall sources, kept as unit directions Ŵ
  with magnitudes μ and shared by the evaluation slots; an evaluation slot
  holds the fields of the unit sources, Ŷ = A_λ⁻¹Ŵ, and pairings use
  Y = Ŷ diag(μ), so shrinking μ solves nothing again
  ([`addWallSource!`](@ref)). The capacity can grow later
  ([`growWalls!`](@ref)).
- **Methods.** `solveMethod` and `eigenMethod` are the defaults of
  [`solve!`](@ref) and [`definiteCheck!`](@ref) on an evaluation slot: by
  default a direct solve that checks nothing about definiteness beyond its own
  count at zero, and the eigenvalue method that [`definiteCheck`](@ref)
  takes by default for the slots' structure: `DirectEigen(T)`, or where a
  rule of the objective or of a family is known only by its products, or
  factors proper parameters only on a complex block of a mixed layout,
  [`CertifiedDavidson`](@ref)`(T)`, certified both ways from products
  (developer notes §11, "Defaults by structure"). Where the objective is
  held to equalities and it or a family has rule parts, the methods that
  hold equalities beside them by products are the defaults:
  `ConjugateGradient(T)` and `PreconditionedLanczos(T)`.
- **Block plan.** The direct methods of every evaluation slot follow one
  [`BlockPlan`](@ref), made here from the slots' structure with the path
  `blockPath` (`:auto`, `:whole`, `:blocks` or `:grouped`, as for
  [`blockPlan`](@ref)`(q)`) and valid at every multiplier point, since the
  multipliers change values and never the structure. A Lagrangian whose
  blocks fall into several chunks (the components of the blocks that its
  factor groups and couplings join, the families' terms included, a border
  of the groups over many blocks set aside) can solve, differentiate and
  check them as quadratics of their own, in concurrent tasks; `:auto` does
  where a cost model of the structure finds it cheaper than the whole
  quadratic, so that small Lagrangians stay whole (developer notes §6, "Who
  decides the path"). [`blockPlan`](@ref)`(L)` returns it.
- **Barrier.** `barrier = BarrierOptions(…)` gives the Lagrangian a barrier
  model that manages its wall sources ([`BarrierOptions`](@ref), manual §6.6).
  A solve or a definite check that finds its slot past the wall says so by
  the slot's label, and nothing more; on that alert the program may call the
  update, [`updateBarrier!`](@ref), which runs the minimal eigenpair routine
  and from it updates the model, then the wall sources and the fields.
  Without it (`nothing`, the default) the Lagrangian manages no sources;
  [`setBarrier!`](@ref) gives or removes one later.

Each evaluation slot starts at its multipliers (stage `:multipliers`) with the
label `:unverified`; the compressed constraints start as copies of the
representatives, inactive, and there are no wall sources.
"""
function Lagrangian(objective::Quadratic{T}, families::AbstractVector;
                    multipliers::AbstractVector{<:Real},
                    instances::Union{Integer, AbstractVector{<:Integer}} = 1,
                    stores::Union{Integer, AbstractVector{<:Integer}} = 1,
                    evalSlots::Integer = 2, workspaces::Integer = 1,
                    wallCapacity::Integer = 0,
                    solveMethod::SolveMethod =
                        _defaultSolveMethod(objective, families),
                    eigenMethod::EigenMethod =
                        _defaultEigenMethod(objective, families),
                    blockPath::Symbol = :auto,
                    barrier::Union{Nothing, BarrierOptions} = nothing
                    )::Lagrangian where {T}
    RealT = real(T)
    all(family -> family isa ConstraintFamily, families) || throw(ArgumentError(
        "every family must be a ConstraintFamily (see DiagonalFamily, " *
        "ProductFamily, ScalarConstraint)"))
    F = length(families)
    length(multipliers) == F || throw(DimensionMismatch(
        "multipliers holds $(length(multipliers)) values for $F families " *
        "(one λ_f each)"))
    all(isfinite, multipliers) || throw(ArgumentError(
        "the multipliers must be finite"))
    counts = _familyCounts(instances, families, "instance")
    storeCounts = _familyCounts(stores, families, "store")
    evalSlots >= 1 || throw(ArgumentError(
        "a Lagrangian needs at least one evaluation slot"))
    workspaces >= 1 || throw(ArgumentError(
        "a Lagrangian needs at least one workspace"))
    wallCapacity >= 0 || throw(ArgumentError(
        "wallCapacity must be nonnegative"))
    layout = objective.layout
    like = _deviceArray(objective)
    like === nothing && throw(ArgumentError(
        "the objective holds no arrays, so it fixes no device"))
    # The objective's equalities are the program's: every slot is solved and
    # checked on them, by methods that hold them. (A mixed program's on
    # its rows, the realification's: `_rowsProjector`.)
    if _hasEqualities(objective)
        _checkEqualities(objective, solveMethod, "Lagrangian")
        _checkEqualities(objective, eigenMethod, "Lagrangian")
    end

    # The families on the objective's device, their representatives in T, the
    # placements checked, and the further instances and the stores as
    # copies.
    families = ConstraintFamily[_movedTo(like, family) for family in families]
    into = Vector{Int}[]
    firsts = Quadratic[]
    for (f, family) in enumerate(families)
        R = family.representative
        placement = something(family.into, collect(1:blockCount(R)))
        all(k -> 1 <= placement[k] <= blockCount(layout) &&
                 blockSize(R, k) == blockSize(layout, placement[k]),
            eachindex(placement)) || throw(DimensionMismatch(
            "family $f has blocks of sizes $(_coordinateSizes(R.layout)), " *
            "placed into blocks $placement of the objective's layout " *
            "$(_coordinateSizes(layout))"))
        _checkFamilyFields(T, R, placement, layout, f)
        families[f] = _familyInEltype(_familyEltype(T, layout, R), family)
        push!(into, placement)
        push!(firsts, families[f].representative)
    end
    # Beside rule parts, a family's as the objective's, by the methods that
    # hold equalities by products (developer notes §7, "Equalities by
    # products").
    if _hasEqualities(objective) && any(R -> R.rules !== nothing, firsts)
        for method in (solveMethod, eigenMethod)
            _holdsEqualitiesBesideRules(method) || throw(ArgumentError(
                "Lagrangian: $(nameof(typeof(method))) does not hold " *
                "equalities (Equalities) on a quadratic with rule parts, " *
                "and a family has them; ConjugateGradient and the " *
                "Lanczos checks hold them, by products"))
        end
    end
    offsets = cumsum(counts) .- counts
    representatives = Quadratic[i == 1 ? firsts[f] : copy(firsts[f])
                                for f in 1:F for i in 1:counts[f]]
    written = Bool[i == 1 for f in 1:F for i in 1:counts[f]]
    storeOffsets = cumsum(storeCounts) .- storeCounts
    compressed = Union{Nothing, Quadratic}[
        _isScalar(families[f]) ? nothing : copy(firsts[f])
        for f in 1:F for _ in 1:storeCounts[f]]
    q₀ = copy(objective)                           # owned, and never rescaled

    # λ_{f,1} from `multipliers`; every other multiplier zero.
    start = zeros(RealT, sum(counts) + sum(storeCounts))
    start[offsets .+ 1] .= multipliers
    # The slots share the block plan made from the first one's quadratic.
    slot₁ = _newEvalSlot(q₀, families, firsts, into, layout, copy(start),
                         wallCapacity, like, blockPath)
    evalSlotList = [slot₁]
    for _ in 2:evalSlots
        push!(evalSlotList,
              _newEvalSlot(q₀, families, firsts, into, layout, copy(start),
                           wallCapacity, like, slot₁.blockPlan))
    end
    Ŵ = _zerosLike(like, T, objective.n, wallCapacity)
    ruleNorms = _lagrangianRuleNorms(q₀, firsts)
    L = Lagrangian{T, RealT, typeof(q₀), eltype(evalSlotList), typeof(Ŵ),
                   typeof(solveMethod), typeof(eigenMethod)}(
        q₀, _rowsProjector(q₀), families, counts, offsets,
        representatives, written, storeCounts, storeOffsets, compressed,
        falses(length(compressed)), into, ruleNorms,
        evalSlotList, 1, [Workspace() for _ in 1:workspaces],
        Union{Nothing, _WorkspaceScratch}[nothing for _ in 1:workspaces],
        Union{Nothing, _WorkspaceScratch}[nothing for _ in 1:workspaces],
        Union{Nothing, _WorkspaceScratch}[nothing for _ in 1:workspaces], Ŵ,
        RealT[], solveMethod, eigenMethod, blockPath, 0, nothing)
    barrier === nothing || setBarrier!(L, barrier)
    return L
end

Lagrangian(objective::Quadratic, family::ConstraintFamily;
           options...)::Lagrangian =
    Lagrangian(objective, [family]; options...)
Lagrangian(objective::Quadratic, families::Tuple; options...)::Lagrangian =
    Lagrangian(objective, collect(families); options...)

function Base.show(io::IO, L::Lagrangian{T})::Nothing where {T}
    F, slots, workspaces =
        length(L.families), length(L.evalSlots), length(L.workspaces)
    M, Mν = length(L.representatives), length(L.compressed)
    held = equalityCount(L.objective)
    print(io, "Lagrangian{", T, "}(n = ", L.objective.n, ", ", F, " famil",
          F == 1 ? "y" : "ies", M == F ? "" : " with $M representatives",
          Mν == F ? "" : (M == F ? " with " : " and ") *
                         "$Mν compressed constraints",
          ", ", slots, " evaluation slot",
          slots == 1 ? "" : "s", ", ", workspaces, " workspace",
          workspaces == 1 ? "" : "s", ", ", length(L.μ), " of ",
          size(L.Ŵ, 2), " wall sources",
          L.barrier === nothing ? "" : " with a barrier model",
          held == 0 ? "" : ", held to $held equalit" *
                           (held == 1 ? "y" : "ies"),
          "; current evaluation slot ", L.current, ")")
end

function Base.show(io::IO, c::DualCertificates)::Nothing
    print(io, "DualCertificates(D ≤ ", c.dual, " (raw ", c.rawDual,
          " + correction ", c.dualCorrection, " + rounding ", c.dualRounding,
          "), R = ", c.energy, ", D̆ = ",
          c.penalizedDual, ", P̆ = ", c.shor, ", λᵀe = ", c.gap, ", ‖e‖∞ = ",
          c.pointErrors, ", defect = ", c.defect, ", :", c.definiteness,
          c.inCone ? ", in the cone" : ", outside the cone",
          !c.certified ? "" :
          iszero(c.definitenessFailureProbability) ? ", certified" :
          ", certified except with probability " *
          string(c.definitenessFailureProbability), ", solve :", c.status,
          " residual ", c.residual, ")")
end

# Each form's fields: the energy split's cancellation; the solve-based
# form's, with its solve's residual and iterations; and the quadrature's
# bounds besides.
function Base.show(io::IO, report::HessianReport)::Nothing
    print(io, "HessianReport(form = :", report.form, ", status = :",
          report.status)
    report.form === :quadrature &&
        print(io, ", errorBound = ", report.errorBound)
    print(io, ", cancellation = ", report.cancellation)
    report.form === :energy ||
        print(io, ", iterations = ", report.iterations)
    report.form === :quadrature &&
        print(io, ", eigenvalueBound = ", report.eigenvalueBound)
    report.form === :energy || print(io, ", residual = ", report.residual)
    print(io, ")")
end

function Base.showerror(io::IO, err::StaleEvalSlotError)::Nothing
    assembled = err.needed === :assembled
    print(io, "StaleEvalSlotError: ", err.operation, " needs evaluation slot ",
          err.evalSlot, " to be ", assembled ? "assembled" : "solved",
          " at its multipliers, but it is at stage :", err.stage,
          assembled ? "; call assemble!" :
          err.stage === :multipliers ? "; call assemble! and solve!" :
                                       "; call solve!")
    return nothing
end

# =============================================================================
# Accessors
# =============================================================================

"""
    currentEvalSlot(L)

The index of the current evaluation slot, whose multipliers the operations on
shared state use and copy into the other evaluation slots (see
[`accept!`](@ref)).
"""
currentEvalSlot(L::Lagrangian)::Int = L.current

"""
    quadratic(L, evalSlot)

The evaluation slot's assembled quadratic, L at the evaluation slot's
multipliers once it is assembled ([`assemble!`](@ref)):
`evaluate(quadratic(L, evalSlot), x)` is its value at any point.
"""
quadratic(L::Lagrangian, evalSlot::Integer)::Quadratic =
    _evalSlot(L, evalSlot).quadratic

"""
    blockPlan(L)

The [`BlockPlan`](@ref) that the direct methods of every evaluation slot of
`L` follow, its solves, Hessians and checks alike: made at construction from
the slots' structure with the path `blockPath` ([`Lagrangian`](@ref)) and
shared by the slots at every multiplier point.
"""
blockPlan(L::Lagrangian)::BlockPlan = first(L.evalSlots).blockPlan

"""
    moments(L, evalSlot)

The evaluation slot's moment factor: x and the fields Ŷ = A_λ⁻¹Ŵ of the K
active unit sources (a view), as its last [`solve!`](@ref) left them.
"""
function moments(L::Lagrangian, evalSlot::Integer
                 )::Tuple{AbstractVector, AbstractMatrix}
    s = _evalSlot(L, evalSlot)
    return s.x, view(s.Ŷ, :, 1:length(L.μ))
end

"""
    multipliers(L, evalSlot)

A copy of the evaluation slot's multipliers, M + M_ν entries: the λ_{f,i}
family by family and instance by instance (M = Σ_f m_f of them), then the
ν_{f,j} family by family and store by store (M_ν = Σ_f s_f of them). With one
instance and one store per family that is λ₁, …, λ_F, ν₁, …, ν_F;
[`multiplierIndices`](@ref) gives a family's positions.
"""
multipliers(L::Lagrangian, evalSlot::Integer)::Vector =
    copy(_evalSlot(L, evalSlot).multipliers)

"""
    multiplierIndices(L, f)

Where family f's multipliers are in the layout of [`multipliers`](@ref): the
named tuple `(λ, ν)` of the ranges of its instances' λ_{f,1}, …, λ_{f,m_f}
and of its stores' ν_{f,1}, …, ν_{f,s_f}.
"""
function multiplierIndices(L::Lagrangian, f::Integer)::NamedTuple
    _family(L, f)
    p = length(L.representatives) + L.storeOffsets[f]
    return (; λ = L.offsets[f]+1:L.offsets[f]+L.instances[f],
            ν = p+1:p+L.stores[f])
end

"""
    activeMultipliers(L)

The mask of the active multipliers, in the layout of [`multipliers`](@ref):
λ_{f,i} once instance i of family f holds a representative (the first always
does; the others from their first [`updateRepresentative!`](@ref)), and
ν_{f,j} once store j of family f has been folded into ([`compress!`](@ref));
a scalar constraint's ν never is.
"""
activeMultipliers(L::Lagrangian)::Vector{Bool} = vcat(L.written, L.folded)

"""
    labels(L)

The label of every multiplier, in the layout of [`multipliers`](@ref): each
family's `:equality` or `:inequality`, shared by its λ_{f,i} and ν_{f,j}. An
inequality multiplier must be nonnegative for D(λ) to be a bound.
"""
function labels(L::Lagrangian)::Vector{Symbol}
    familyLabels = [family.label for family in L.families]
    return vcat([familyLabels[f] for f in eachindex(L.families)
                 for _ in 1:L.instances[f]],
                [familyLabels[f] for f in eachindex(L.families)
                 for _ in 1:L.stores[f]])
end

"""
    definiteness(L, evalSlot)

The evaluation slot's definiteness label: `:unverified` (nothing is known at
its multipliers), `:violated` (A_λ has a negative direction: seen by a solve,
or certified by a definite check), `:verified` (A_λ ≻ 0, certified by a
definite check) or `:singular` (the definite check could not resolve the sign
at its tolerance: the wall).
"""
definiteness(L::Lagrangian, evalSlot::Integer)::Symbol =
    _evalSlot(L, evalSlot).definiteness

"""
    definitenessFailureProbability(L, evalSlot)

At most the probability that the evaluation slot's label
([`definiteness`](@ref)) is wrong, over the random start of the certificate
that gave it: 0 for every label but a `:verified` one from a probabilistic
certificate (the filtered certificate as [`CertifiedDavidson`](@ref)'s
stage, [`FilteredCertificate`](@ref)), and that certificate's failure
probability there; 0 for the default checks, deterministic. A slot
`certified` by its [`DualCertificates`](@ref) then bounds the primal except
with this probability.
"""
definitenessFailureProbability(L::Lagrangian, evalSlot::Integer)::Float64 =
    _definitenessFailureProbability(_evalSlot(L, evalSlot))

"""
    wallDirection(L, evalSlot)

The evaluation slot's wall direction, a unit vector and candidate wall source:
the eigenvector of its last definite check by an eigenpair method, or the
direction of negative curvature that conjugate gradients found; `nothing`
when there is none (an `InertiaCount` check, or no check since the evaluation
slot's multipliers last changed).
"""
function wallDirection(L::Lagrangian, evalSlot::Integer
                       )::Union{Nothing, AbstractVector}
    s = _evalSlot(L, evalSlot)
    return s.hasWall ? s.wall : nothing
end

"""
    wallSources(L)

The wall sources: the unit directions Ŵ of the K active sources (a view) and
a copy of their magnitudes μ.
"""
wallSources(L::Lagrangian)::Tuple{AbstractMatrix, Vector} =
    (view(L.Ŵ, :, 1:length(L.μ)), copy(L.μ))

"""
    wallCapacity(L)

The number of wall sources the Lagrangian has room for: its option
`wallCapacity`, or what [`growWalls!`](@ref) has grown it to.
"""
wallCapacity(L::Lagrangian)::Int = size(L.Ŵ, 2)

"""
    barrierModel(L)

The Lagrangian's [`BarrierModel`](@ref), or `nothing` without one (the
option `barrier`, [`setBarrier!`](@ref)).
"""
barrierModel(L::Lagrangian)::Union{Nothing, BarrierModel} = L.barrier

"""
    hessianReport(L, evalSlot)

The [`HessianReport`](@ref) of the evaluation slot's last [`hessian!`](@ref):
the form it used and its status, with the energy split's cancellation factor
or the quadrature's bounds; `nothing` before the first.
"""
hessianReport(L::Lagrangian,
              evalSlot::Integer)::Union{Nothing, HessianReport} =
    _evalSlot(L, evalSlot).hessian

# =============================================================================
# Operations on shared state (serial)
# =============================================================================

"""
    updateRepresentative!(L, f, r; instance = 1)

Write the vector `r` into the representative R_{f,i} of family f's instance
`instance` with the family's update function (copied to the Lagrangian's
device first); its multiplier λ_{f,i} is active from then on. The current
evaluation slot's multipliers are copied into the other evaluation slots,
and every evaluation slot goes back to stage `:multipliers` with the label
`:unverified`. A slot that was solved holds its fields, those of the
quadratic before, until it is assembled again or the sources change: the
barrier model's cluster test reads them across the update
([`observeStep!`](@ref)) when the new quadratic is solved in another slot.
λ_{f,i} is left to the caller. Serial: no operation on an evaluation slot
may run meanwhile.
"""
function updateRepresentative!(L::Lagrangian, f::Integer, r::AbstractVector;
                               instance::Integer = 1)::Lagrangian
    family = _family(L, f)
    j = _instanceIndex(L, f, instance)
    family.update!(L.representatives[j],
                   _movedTo(_deviceArray(L.objective), r))
    L.written[j] = true
    _resetEvalSlots!(L)
    return L
end

"""
    compress!(L; families = 1:F)
    compress!(L; instances)

Fold instances into their family's stores, at the current evaluation slot's
multipliers: every instance of the selected families, each into its default
store (instance i of family f into store ((i − 1) mod s_f) + 1: with one
store, all into it; with one store per instance, each into its own), or the
instances listed. `instances` takes the place of `families` and holds pairs
`f => i`, instance i of family f into its default store, `f => (i => j)`,
into store j, or `f => […]` with several of either. For each store j that
receives instances,

    Q_{f,j} ← ν_{f,j} Q_{f,j} + Σᵢ λ_{f,i} R_{f,i}   over the instances i,

by the family's combine rule, one instance after the other, then ν_{f,j} ← 1
and those λ_{f,i} ← 0, so the dual value is unchanged (to rounding) and
Q_{f,j} is active from its first fold. The instances not folded and the
stores that receive none keep their multipliers: a dual program folds an
instance when its representative is about to be written again. Scalar
constraints are skipped, and so are stores that are inactive and receive
only zero λ_{f,i}. Then, as for [`updateRepresentative!`](@ref), the current
multipliers are copied into the other evaluation slots and every evaluation
slot goes back to `:multipliers` and `:unverified`; the plans and the
evaluation slots' quadratics keep their structure. Serial.
"""
function compress!(L::Lagrangian; families = nothing,
                   instances = nothing)::Lagrangian
    M = length(L.representatives)
    m = _evalSlot(L, L.current).multipliers
    for (f, j, chosen) in _foldSelection(L, families, instances)
        family = L.families[f]
        _isScalar(family) && continue
        o, k = L.offsets[f], L.storeOffsets[f] + j
        (all(i -> iszero(m[o+i]), chosen) && !L.folded[k]) && continue
        Q, ν = L.compressed[k], m[M+k]
        # ν_{f,j} Q_{f,j} enters with the first instance; the others add to
        # the store.
        scaled = false
        for i in chosen
            λ = m[o+i]
            (scaled && iszero(λ)) && continue
            family.combine!(Q, λ, L.representatives[o+i],
                            scaled ? one(ν) : ν, Q)
            scaled = true
            m[o+i] = 0
        end
        m[M+k] = 1
        L.folded[k] = true
    end
    _resetEvalSlots!(L)
    return L
end

"""
    addWallSource!(L, w; μ = norm(w))

Add a wall source: the unit direction w/‖w‖ (copied to the Lagrangian's
device) with the magnitude μ ≥ 0. Every solved evaluation slot goes back to
`:assembled`, since its fields are missing a column; A_λ does not depend on
the sources, so no definiteness label changes. Throws when the capacity
(`wallCapacity`) is reached ([`growWalls!`](@ref) raises it). Serial.

Where the objective is held to equalities ([`Equalities`](@ref)), a source
acts through its part on S's directions alone, Pw with P the projector onto
them, and is kept there: the direction stored is Pw/‖Pw‖ and the magnitude
μ‖Pw‖/‖w‖, the same term of the penalized dual (developer notes §10,
"Equalities"). A source with no part there is refused.
"""
function addWallSource!(L::Lagrangian, w::AbstractVector;
                        μ::Real = norm(w))::Lagrangian
    K = length(L.μ)
    K < size(L.Ŵ, 2) || throw(ArgumentError(
        "the Lagrangian holds at most $(size(L.Ŵ, 2)) wall sources " *
        "(wallCapacity); remove one first"))
    length(w) == size(L.Ŵ, 1) || throw(DimensionMismatch(
        "w has length $(length(w)); expected n = $(size(L.Ŵ, 1))"))
    (isfinite(μ) && μ >= 0) || throw(ArgumentError(
        "a magnitude is finite and nonnegative; got $μ"))
    w = _movedTo(L.Ŵ, w)
    wNorm = norm(w)
    (isfinite(wNorm) && wNorm > 0) || throw(ArgumentError(
        "a wall source needs a nonzero, finite direction"))
    # With equalities, the source's part on S's directions and the
    # magnitude that keeps its term.
    part = _onDirections(L, w)
    if part !== w
        partNorm = norm(part)
        (isfinite(partNorm) && partNorm > 0) || throw(ArgumentError(
            "a wall source needs a part on the directions of S, where " *
            "the objective's equalities hold; this one has none"))
        w, μ, wNorm = part, μ * (partNorm / wNorm), partNorm
    end
    view(L.Ŵ, :, K+1) .= w ./ wNorm
    push!(L.μ, μ)
    L.wallChanges += 1
    for s in L.evalSlots
        s.stage === :solved || continue
        s.stage = :assembled
        s.setup = nothing            # kept only while the slot is solved
    end
    return L
end

"""
    removeWallSource!(L, k)

Remove wall source k: its column of Ŵ and of every evaluation slot's fields,
keeping the others in order, and its magnitude. Neither a solve nor a stage
or label changes: the remaining fields stay those of the remaining sources.
Serial.
"""
function removeWallSource!(L::Lagrangian, k::Integer)::Lagrangian
    K = length(L.μ)
    1 <= k <= K || throw(BoundsError(L.μ, k))
    for M in Iterators.flatten(((L.Ŵ,), (s.Ŷ for s in L.evalSlots)))
        # The columns after k move left, read from a copy: the ranges overlap.
        k < K && (view(M, :, k:K-1) .= M[:, k+1:K])
        fill!(view(M, :, K), 0)
    end
    deleteat!(L.μ, k)
    L.wallChanges += 1
    # Without wall sources a slot has no fields' solve to report.
    K == 1 && foreach(s -> s.fields = nothing, L.evalSlots)
    return L
end

"""
    growWalls!(L, wallCapacity; memoryCapacity = …)

Grow the room for wall sources to `wallCapacity`, at least the current one:
Ŵ and every evaluation slot's fields are allocated anew on the device with
their K columns copied, so the sources and the fields, and with them every
stage, label and certificate, stay as they are. A Lagrangian with a barrier
model grows its memory with them, to `memoryCapacity` columns: by default in
proportion to the sources' capacity, at least `wallCapacity + reserve` and at
most n, so that `wallCapacity` is at most n − `reserve`; the memory's
directions, the sources' coordinates and the packs are kept. The model grows
by itself up to its option `growthLimit` ([`BarrierOptions`](@ref)); this is
the call of a program that was alerted that its model is full
([`observeWall!`](@ref)). Returns `L`. Serial.
"""
function growWalls!(L::Lagrangian{T}, wallCapacity::Integer;
                    memoryCapacity::Union{Nothing, Integer} = nothing
                    )::Lagrangian where {T}
    capacity, n = size(L.Ŵ, 2), L.objective.n
    wallCapacity >= capacity || throw(ArgumentError(
        "wallCapacity = $wallCapacity is below the current capacity, " *
        "$capacity: the room for wall sources only grows"))
    bm = L.barrier
    bm === nothing && memoryCapacity !== nothing && throw(ArgumentError(
        "memoryCapacity is a barrier model's, and the Lagrangian has none"))
    memory = bm === nothing ? 0 :
             _grownMemoryCapacity(bm, L, wallCapacity, memoryCapacity)
    K = length(L.μ)
    function grown(M::AbstractMatrix)::AbstractMatrix
        larger = _zerosLike(M, T, n, wallCapacity)
        K > 0 && (view(larger, :, 1:K) .= view(M, :, 1:K))
        return larger
    end
    if wallCapacity > capacity
        L.Ŵ = grown(L.Ŵ)
        for s in L.evalSlots
            s.Ŷ = grown(s.Ŷ)
            # The record of the fields' solve holds them: the new array's.
            fields = s.fields
            fields === nothing || (s.fields = _withSolution(
                fields, view(s.Ŷ, :, axes(fields.x, 2))))
        end
    end
    bm === nothing || _growMemory!(bm, memory)
    return L
end

"""
    setWallMagnitudes!(L, μ)

Set the magnitudes of the K wall sources, each finite and nonnegative. Only μ
changes: the directions and the fields stay, so the pairings with
Y = Ŷ diag(μ) follow without a solve (the division of roles of developer
notes §1), and no stage or label changes. Serial.
"""
function setWallMagnitudes!(L::Lagrangian,
                            μ::AbstractVector{<:Real})::Lagrangian
    length(μ) == length(L.μ) || throw(DimensionMismatch(
        "$(length(μ)) magnitudes for $(length(L.μ)) wall sources"))
    all(m -> isfinite(m) && m >= 0, μ) || throw(ArgumentError(
        "magnitudes are finite and nonnegative"))
    copyto!(L.μ, μ)
    return L
end

"""
    accept!(L, evalSlot)

Make `evalSlot` the current evaluation slot. Only the index changes; nothing
is copied.
"""
function accept!(L::Lagrangian, evalSlot::Integer)::Lagrangian
    _evalSlot(L, evalSlot)
    L.current = evalSlot
    return L
end

"""
    embed(L, blockSizes, into; fields = nothing, objective, families = [],
          multipliers = [], instances = 1, stores = 1, evalSlots = all,
          wallSources = all, wallCapacity, workspaces, solveMethod,
          eigenMethod, blockPath, barrier)

The Lagrangian `L` in a larger layout, as when new moments enter as auxiliary
variables: block k of L becomes block `into[k]` of the layout `blockSizes`
(with `fields`, a mixed one, each block of L onto a block of its field), as
for a quadratic ([`embed`](@ref)`(q, blockSizes, into)`). Carried over:

- the objective, placed; or `objective`, a quadratic on the new layout, in
  its stead;
- every family, its placement mapped through `into`, with its instances'
  current representatives, its stores and their folds;
- the multipliers of the evaluation slots `evalSlots`, indices of L's in the
  order of the new evaluation slots (repeats allowed, so one slot can seed
  several); L's current evaluation slot stays current when it is among them;
- the wall sources `wallSources`, indices of L's, each direction padded with
  zeros on the new blocks and kept to the last bit, with its magnitude, and
  room for `wallCapacity` sources (L's capacity by default, and at least the
  sources carried); where the new objective is held to equalities, as with
  a lift's identities, each source's part on their directions, as
  [`addWallSource!`](@ref) keeps it;
- the solve and eigenvalue methods, the number of workspaces and the path
  of the block plan, unless given (the plan itself is made anew, for the new
  structure);
- the barrier model's options, at the budget it has reached (a new model,
  which adopts the carried sources), unless `barrier` is given.

`families` are added after L's, placed by their own `into` on the new layout,
with `instances` instances and `stores` stores each (as for
[`Lagrangian`](@ref)) and `multipliers` their λ_{f,1} in every evaluation
slot (their other multipliers inactive).
The new evaluation slots start at their multipliers (stage `:multipliers`,
label `:unverified`): the quadratic is new, so nothing is assembled, solved
or checked, and the fields of the wall sources come with the first solve.
The element type and device are the objective's, L's by default: what is
carried (the representatives, the stores, the wall directions) is converted
and moved to them, the directions rounded once in a narrower type.
"""
function embed(L::Lagrangian{T, RealT}, blockSizes::AbstractVector{<:Integer},
               into::AbstractVector{<:Integer}; fields = nothing,
               objective::Quadratic = embed(L.objective, blockSizes, into;
                                            fields),
               families::AbstractVector = ConstraintFamily[],
               multipliers::AbstractVector{<:Real} = RealT[],
               instances::Union{Integer, AbstractVector{<:Integer}} = 1,
               stores::Union{Integer, AbstractVector{<:Integer}} = 1,
               evalSlots::AbstractVector{<:Integer} = eachindex(L.evalSlots),
               wallSources::AbstractVector{<:Integer} = eachindex(L.μ),
               wallCapacity::Integer = max(size(L.Ŵ, 2), length(wallSources)),
               workspaces::Integer = length(L.workspaces),
               solveMethod::SolveMethod = L.solveMethod,
               eigenMethod::EigenMethod = L.eigenMethod,
               blockPath::Symbol = L.blockPath,
               barrier::Union{Nothing, BarrierOptions} =
                   _carriedBarrier(L)
               )::Lagrangian where {T, RealT}
    old, layout = L.objective.layout, BlockLayout(blockSizes; fields)
    # A mixed L has blocks of both fields, which no layout of one field
    # holds (the sums refuse its objective there, `_checkTermKind`).
    isMixed(old) && !isMixed(layout) && throw(ArgumentError(
        "a mixed Lagrangian is embedded into a layout without fields; give " *
        "the layout's fields"))
    F, Fnew = length(L.families), length(families)
    # By coordinates, and in a mixed layout by field too (`blockField` of L's
    # objective: a complex L's blocks are complex).
    fits(k)::Bool = 1 <= into[k] <= blockCount(layout) &&
        blockSize(layout, into[k]) == blockSize(old, k) &&
        (!isMixed(layout) ||
         blockField(layout, into[k]) === blockField(L.objective, k))
    placed = length(into) == blockCount(old) && allunique(into) &&
             all(fits, eachindex(into))
    placed || throw(DimensionMismatch(
        "into = $into does not place the blocks of sizes " *
        "$(_coordinateSizes(old)) into distinct blocks of sizes " *
        "$(_coordinateSizes(layout))" *
        (isMixed(layout) ? " and the same fields" : "")))
    objective.layout == layout || throw(DimensionMismatch(
        "the objective has block sizes $(objective.layout.sizes); the new " *
        "layout has $(layout.sizes)"))
    length(multipliers) == Fnew || throw(DimensionMismatch(
        "multipliers holds $(length(multipliers)) values for $Fnew new " *
        "families (one λ_f each)"))
    _checkCarried(L, evalSlots, wallSources, wallCapacity, "embed")

    all(family -> family isa ConstraintFamily, families) ||
        throw(ArgumentError("every family must be a ConstraintFamily"))
    # L's families placed through `into`, each with its first instance's
    # current representative.
    carried = [_familyWith(family; representative = _representative(L, f),
                           into = collect(Int, into[L.into[f]]))
               for (f, family) in enumerate(L.families)]
    λ = RealT.(multipliers)
    M, Mν = length(L.representatives), length(L.compressed)
    seed = L.evalSlots[first(evalSlots)].multipliers
    E = Lagrangian(objective, vcat(carried, collect(families));
                   multipliers = vcat(seed[L.offsets .+ 1], λ),
                   instances = vcat(L.instances,
                                    _familyCounts(instances, families,
                                                  "instance")),
                   stores = vcat(L.stores,
                                 _familyCounts(stores, families, "store")),
                   evalSlots = length(evalSlots), workspaces, wallCapacity,
                   solveMethod, eigenMethod, blockPath)
    # The other instances, the stores and their folds, before the
    # multipliers that use them; L's families come first in E, at the same
    # positions.
    _carryFamilies!(E, L, 1:F, objective, layout)
    # The new families' λ_{g,1} at their places among the new multipliers.
    added = zeros(RealT, length(E.representatives) - M)
    added[E.offsets[F+1:end] .- M .+ 1] .= λ
    for (j, k) in enumerate(evalSlots)
        m = L.evalSlots[k].multipliers
        setMultipliers!(E, j, vcat(m[1:M], added, m[M+1:M+Mν],
                                   zeros(RealT, length(E.compressed) - Mν)))
    end
    E.current = something(findfirst(==(L.current), evalSlots), 1)
    # The unit directions, padded, not renormalized, on E's device and in its
    # element type.
    for (j, k) in enumerate(wallSources)
        for b in eachindex(into)
            source = _movedTo(E.Ŵ, view(L.Ŵ, blockRange(old, b), k))
            rows = blockRange(layout, into[b])
            if eltype(L.Ŵ) <: Complex && !(eltype(E.Ŵ) <: Complex)
                # A complex L in a mixed layout: its directions realified.
                view(E.Ŵ, rows[1:2:end], j) .= real.(source)
                view(E.Ŵ, rows[2:2:end], j) .= imag.(source)
            else
                view(E.Ŵ, rows, j) .= source
            end
        end
        push!(E.μ, L.μ[k])
    end
    # (With equalities, each onto S's directions: the new objective's, which
    # a lift's identities change.)
    _sourcesOntoEqualities!(E, 1:length(wallSources))
    E.wallChanges += 1
    barrier === nothing || setBarrier!(E, barrier)
    return E
end

"""
    retract(L, blocks; objective, families, evalSlots = all,
            wallSources = all, wallCapacity, workspaces, solveMethod,
            eigenMethod, blockPath, barrier)

The Lagrangian `L` on the blocks `blocks` alone, as when moments leave: the
inverse of [`embed`](@ref)`(L, blockSizes, into)`. Block k of the result is
block `blocks[k]` of L (distinct blocks, in any order, each with its field).
Carried over:

- the objective, [`retract`](@ref)`(L.objective, blocks; equalities =
  :within)`, the other blocks fixed at zero and the equalities that reach
  them dropped, as the families that reach them are (the identities of the
  moments that leave); or `objective`, a quadratic on the blocks kept, in
  its stead (`retract(L.objective, blocks; at)` fixes them at a point);
- the families `families`, indices of L's, each on blocks kept (by default
  every family of L that is), its placement mapped to them, with its
  instances' current representatives, its stores and their folds; the
  others are dropped with their multipliers;
- the multipliers of the evaluation slots `evalSlots`, those of the families
  carried, as `embed` carries them;
- the wall sources `wallSources`, indices of L's, each direction's rows on
  the blocks kept, renormalized where it has weight elsewhere and its
  magnitude multiplied by the norm of what remains, so that the source μŵ on
  the blocks kept is kept to rounding, and kept to the last bit where it has
  no weight elsewhere; a source with no weight on the blocks kept is
  refused; where the objective kept is held to equalities, each source's
  part on their directions, as `embed` keeps it;
- the methods, the number of workspaces, the path of the block plan and the
  barrier model's options, unless given, as `embed` carries them, the
  memory's capacity at most the rows kept;
- room for `wallCapacity` wall sources: by default L's, and with a barrier
  model no more than its memory on the rows kept holds beside its reserve
  (at least the sources carried, which must fit there).

The element type and device are the objective's, L's by default, as for
`embed`. `retract(embed(L, blockSizes, into; families), into)` has L's
families, multipliers and wall sources, and its objective as a sum stores
it, bit for bit, where embedding keeps L's kind: a complex L embedded among
real blocks becomes mixed, and its retraction stays mixed.
"""
function retract(L::Lagrangian{T, RealT}, blocks::AbstractVector{<:Integer};
                 objective::Quadratic = retract(L.objective, blocks;
                                                equalities = :within),
                 families::AbstractVector{<:Integer} =
                     _familiesWithin(L, blocks),
                 evalSlots::AbstractVector{<:Integer} = eachindex(L.evalSlots),
                 wallSources::AbstractVector{<:Integer} = eachindex(L.μ),
                 barrier::Union{Nothing, BarrierOptions} =
                     _retractedBarrier(L, _directionCount(objective)),
                 wallCapacity::Integer =
                     _retractedCapacity(L, length(wallSources), barrier),
                 workspaces::Integer = length(L.workspaces),
                 solveMethod::SolveMethod = L.solveMethod,
                 eigenMethod::EigenMethod = L.eigenMethod,
                 blockPath::Symbol = L.blockPath
                 )::Lagrangian where {T, RealT}
    old = L.objective.layout
    K, kept = blockCount(old), collect(Int, blocks)
    (!isempty(kept) && all(k -> 1 <= k <= K, kept) && allunique(kept)) ||
        throw(ArgumentError(
            "blocks = $kept are not distinct blocks among the $K of L"))
    layout = BlockLayout(_Rows(), old.sizes[kept],
                         isMixed(old) ? old.fields[kept] : nothing)
    objective.layout == layout || throw(DimensionMismatch(
        "the objective has the layout $(objective.layout); the blocks kept " *
        "make $layout"))
    map = zeros(Int, K)
    map[kept] = eachindex(kept)
    F = length(L.families)
    (all(f -> 1 <= f <= F, families) && allunique(families)) ||
        throw(ArgumentError(
            "families = $families are not distinct families among the $F " *
            "of L"))
    for f in families
        all(k -> map[k] > 0, L.into[f]) || throw(ArgumentError(
            "family $f is on the blocks $(L.into[f]), not all of them kept"))
    end
    _checkCarried(L, evalSlots, wallSources, wallCapacity, "retract")
    barrier === nothing ||
        length(wallSources) + barrier.reserve <= barrier.memoryCapacity ||
        throw(ArgumentError(
            "the barrier model's memory has $(barrier.memoryCapacity) " *
            "columns on the $(objective.n) rows kept, $(barrier.reserve) of " *
            "them its reserve: no room for the $(length(wallSources)) wall " *
            "sources carried; carry fewer (wallSources), or give barrier"))

    # The families carried, placed on the blocks kept, each with its first
    # instance's current representative.
    carried = [_familyWith(family; representative = _representative(L, f),
                           into = map[L.into[f]])
               for (f, family) in zip(families, L.families[families])]
    M = length(L.representatives)
    seed = L.evalSlots[first(evalSlots)].multipliers
    E = Lagrangian(objective, carried;
                   multipliers = seed[L.offsets[families] .+ 1],
                   instances = L.instances[families],
                   stores = L.stores[families],
                   evalSlots = length(evalSlots), workspaces, wallCapacity,
                   solveMethod, eigenMethod, blockPath)
    # The other instances, the stores and their folds, before the
    # multipliers that use them.
    _carryFamilies!(E, L, families, objective, layout)
    # Each carried slot's λ and ν of the families carried.
    λ = reduce(vcat, (L.offsets[f] .+ (1:L.instances[f]) for f in families);
               init = Int[])
    ν = reduce(vcat, (M .+ L.storeOffsets[f] .+ (1:L.stores[f])
                      for f in families); init = Int[])
    for (j, k) in enumerate(evalSlots)
        m = L.evalSlots[k].multipliers
        setMultipliers!(E, j, vcat(m[λ], m[ν]))
    end
    E.current = something(findfirst(==(L.current), evalSlots), 1)
    # The directions' rows on the blocks kept, on E's device and in its
    # element type; renormalized only where they had weight elsewhere.
    others = setdiff(1:K, kept)
    for (j, k) in enumerate(wallSources)
        for b in kept
            view(E.Ŵ, blockRange(layout, map[b]), j) .=
                _movedTo(E.Ŵ, view(L.Ŵ, blockRange(old, b), k))
        end
        μ = L.μ[k]
        if any(b -> _maxAbs(_reducible(view(L.Ŵ, blockRange(old, b), k))) > 0,
               others)
            # The norm of what remains, from the rows scaled by their largest
            # entry, so that weight far below one neither underflows nor
            # loses its bits.
            column = view(E.Ŵ, :, j:j)
            a = _maxAbs(_reducible(column))
            a > 0 || throw(ArgumentError(
                "wall source $k has no weight on the blocks kept; leave it " *
                "out of wallSources"))
            scaled = column ./ a
            ν = only(_columnNorms(scaled))
            column .= scaled ./ ν
            μ *= a * ν
        end
        push!(E.μ, μ)
    end
    # (With equalities, each onto S's directions, as `embed` does.)
    _sourcesOntoEqualities!(E, 1:length(wallSources))
    E.wallChanges += 1
    barrier === nothing || setBarrier!(E, barrier)
    return E
end

# A Lagrangian's projector is its objective's, which it keeps: the
# equalities of every evaluation slot's quadratic.
function equalityProjector(L::Lagrangian{T};
                           tolerance::Real = 100 * eps(real(T))
                           )::Union{Nothing, EqualityProjector} where {T}
    _checkRules(L.objective, "equalityProjector")
    _checkNonnegative(; tolerance)
    L.projector === nothing && return nothing
    _checkIndependent(L.projector.gram, L.projector.columns, tolerance)
    return L.projector
end

# =============================================================================
# Helpers
# =============================================================================

# What `embed` and `retract` (`operation`) check of what they carry: at
# least one evaluation slot, each one of L's; wall sources of L's; and room
# for them.
function _checkCarried(L::Lagrangian, evalSlots, wallSources,
                       wallCapacity::Integer, operation::String)::Nothing
    isempty(evalSlots) && throw(ArgumentError(
        "$operation carries at least one evaluation slot"))
    foreach(k -> _evalSlot(L, k), evalSlots)
    all(k -> 1 <= k <= length(L.μ), wallSources) ||
        throw(BoundsError(L.μ, wallSources))
    wallCapacity >= length(wallSources) || throw(ArgumentError(
        "wallCapacity = $wallCapacity has no room for the " *
        "$(length(wallSources)) wall sources carried"))
    return nothing
end

# The instances after the first, the stores and their folds of L's families
# `families` carried into E (`embed`, `retract`), whose family g is L's
# `families[g]` and whose objective, on `layout`, is `objective`: each a
# copy in the objective's element type, on its device, as the constructor
# makes the families' own.
function _carryFamilies!(E::Lagrangian, L::Lagrangian, families,
                         objective::Quadratic,
                         layout::BlockLayout)::Lagrangian
    TE, like = eltype(objective), _deviceArray(objective)
    carry(q::Quadratic)::Quadratic =
        _asEltype(_familyEltype(TE, layout, q), _movedTo(like, q))
    for (g, f) in enumerate(families)
        for i in 2:L.instances[f]
            from, to = L.offsets[f] + i, E.offsets[g] + i
            E.representatives[to] = carry(L.representatives[from])
            E.written[to] = L.written[from]
        end
        for j in 1:L.stores[f]
            from, to = L.storeOffsets[f] + j, E.storeOffsets[g] + j
            L.compressed[from] === nothing ||
                (E.compressed[to] = carry(L.compressed[from]))
            E.folded[to] = L.folded[from]
        end
    end
    return E
end

# The families of L whose blocks are all among `blocks` (retract's default).
_familiesWithin(L::Lagrangian, blocks::AbstractVector{<:Integer}
                )::Vector{Int} =
    [f for f in eachindex(L.families) if all(in(blocks), L.into[f])]

# The barrier options that `retract` carries by default: L's, as `embed`
# carries them, with the memory's capacity at most the n directions of the
# rows kept (`setBarrier!` asks for no more).
function _retractedBarrier(L::Lagrangian,
                           n::Integer)::Union{Nothing, BarrierOptions}
    options = _carriedBarrier(L)
    (options === nothing || options.memoryCapacity <= n) && return options
    return _withFields(options; memoryCapacity = n)
end

# The room for wall sources that `retract` gives by default: L's, and at
# least the `carried` sources; with a barrier model, no more than its
# memory holds beside its reserve (`setBarrier!` asks for
# memoryCapacity ≥ wallCapacity + reserve, and a retraction onto few rows
# has a small memory).
function _retractedCapacity(L::Lagrangian, carried::Integer,
                            barrier::Union{Nothing, BarrierOptions})::Int
    capacity = max(size(L.Ŵ, 2), carried)
    barrier === nothing && return capacity
    return max(min(capacity, barrier.memoryCapacity - barrier.reserve),
               carried)
end

function _evalSlot(L::Lagrangian, evalSlot::Integer)::_EvalSlot
    1 <= evalSlot <= length(L.evalSlots) ||
        throw(BoundsError(L.evalSlots, evalSlot))
    return L.evalSlots[evalSlot]
end

function _family(L::Lagrangian, f::Integer)::ConstraintFamily
    1 <= f <= length(L.families) || throw(BoundsError(L.families, f))
    return L.families[f]
end

# The representative of family f's first instance: the family's own, whose
# structure every instance, the stores and the copies share.
_representative(L::Lagrangian, f::Integer)::Quadratic =
    L.representatives[L.offsets[f]+1]

# Where instance i of family f is among the representatives, and its λ among
# the multipliers.
function _instanceIndex(L::Lagrangian, f::Integer, i::Integer)::Int
    1 <= i <= L.instances[f] || throw(ArgumentError(
        "family $f has $(L.instances[f]) instance" *
        "$(L.instances[f] == 1 ? "" : "s"); got instance $i"))
    return L.offsets[f] + i
end

# Where store j of family f is among the compressed constraints (its ν is M
# places further among the multipliers).
function _storeIndex(L::Lagrangian, f::Integer, j::Integer)::Int
    1 <= j <= L.stores[f] || throw(ArgumentError(
        "family $f has $(L.stores[f]) store" *
        "$(L.stores[f] == 1 ? "" : "s"); got store $j"))
    return L.storeOffsets[f] + j
end

# The store that instance i of family f folds into unless compress! is told
# otherwise: ((i − 1) mod s_f) + 1, all into one with one store, each into
# its own with one per instance.
_defaultStore(L::Lagrangian, f::Integer, i::Integer)::Int =
    mod1(i, L.stores[f])

# m_f or s_f for every family, from the option `instances` or `stores`
# (`name` says which): one number for every family that is not a scalar
# constraint, or one per family; a scalar constraint has one of each.
function _familyCounts(counts::Integer, families, name::String)::Vector{Int}
    counts >= 1 || throw(ArgumentError(
        "a family has at least one $name; got $(name)s = $counts"))
    return Int[_isScalar(family) ? 1 : counts for family in families]
end

function _familyCounts(counts::AbstractVector{<:Integer}, families,
                       name::String)::Vector{Int}
    length(counts) == length(families) || throw(DimensionMismatch(
        "$(name)s holds $(length(counts)) counts for " *
        "$(length(families)) families"))
    for (f, family) in enumerate(families)
        counts[f] >= 1 || throw(ArgumentError(
            "family $f has at least one $name; got $(counts[f])"))
        _isScalar(family) && counts[f] != 1 && throw(ArgumentError(
            "family $f is a scalar constraint, which has one $name; got " *
            "$(counts[f])"))
    end
    return collect(Int, counts)
end

# What compress! folds: (family, store, the instances it receives) in order.
# Every instance of `families` (all of them by default) into its default
# store, store by store; or the entries of `instances`, f => i, f => (i => j)
# or f => several of either, gathered by family and store in the order they
# first appear. An instance folds at most once per call.
function _foldSelection(L::Lagrangian, families,
                        instances)::Vector{Tuple{Int, Int, Vector{Int}}}
    if instances === nothing
        chosen = families === nothing ? eachindex(L.families) : families
        foreach(f -> _family(L, f), chosen)
        return [(Int(f), j, [i for i in 1:L.instances[f]
                             if _defaultStore(L, f, i) == j])
                for f in chosen for j in 1:min(L.stores[f], L.instances[f])]
    end
    families === nothing || throw(ArgumentError(
        "compress! takes families or instances, not both"))
    selection = Tuple{Int, Int, Vector{Int}}[]
    seen = Set{Tuple{Int, Int}}()
    for (f, which) in instances
        _family(L, f)
        for entry in (which isa Union{Integer, Pair} ? (which,) : which)
            i, j = entry isa Pair ? (first(entry), last(entry)) :
                                    (entry, _defaultStore(L, f, entry))
            _instanceIndex(L, f, i)
            _storeIndex(L, f, j)
            (Int(f), Int(i)) in seen && throw(ArgumentError(
                "compress! folds an instance once; got instances = " *
                "$instances"))
            push!(seen, (Int(f), Int(i)))
            k = findfirst(e -> e[1] == f && e[2] == j, selection)
            k === nothing ? push!(selection, (Int(f), Int(j), [Int(i)])) :
                            push!(selection[k][3], Int(i))
        end
    end
    return selection
end

# Every evaluation slot to the current evaluation slot's multipliers, back to
# :multipliers and :unverified, with no wall direction (it was found at other
# multipliers). A slot found solved holds its fields, those of the current
# sources at the quadratic before (`_holdsFields`).
function _resetEvalSlots!(L::Lagrangian)::Nothing
    m = L.evalSlots[L.current].multipliers
    for s in L.evalSlots
        s.multipliers === m || copyto!(s.multipliers, m)
        solved = s.stage === :solved
        _invalidate!(s)
        solved && (s.held = L.wallChanges)
    end
    return nothing
end

# Whether slot s holds fields of the current sources: solved, or found solved
# by a reset of the quadratic (`_resetEvalSlots!`) and neither assembled
# since (assembling is the step before a solve, which overwrites the fields)
# nor left behind by a change of the sources (the recombinations transform
# only solved slots' fields). Its fields are then A⁻¹Ŵ for the quadratic of
# its last solve.
_holdsFields(L::Lagrangian, s::_EvalSlot)::Bool =
    s.stage === :solved ||
    (s.stage === :multipliers && s.held == L.wallChanges)

function _invalidate!(s::_EvalSlot)::_EvalSlot
    # A held slot stays held at :multipliers; assembled, it holds nothing.
    s.stage === :multipliers || (s.held = -1)
    s.stage = :multipliers
    s.definiteness = :unverified
    s.definitenessFailureProbability = 0.0
    # The wall direction, the last check, the Hessian's report, the setup
    # and the restricted quadratic belong to the quadratic that is about to
    # change; the last wall direction and the verification's vector stay,
    # as the Davidson methods' start (definiteCheck!), which certifies
    # nothing.
    s.hasWall = false
    s.check = nothing
    s.hessian = nothing
    s.setup = nothing
    s.restricted = nothing
    return s
end

# A new evaluation slot at the given multipliers: the structure of its sum
# (`_evalSlotStructure`), its block plan (`blocks`, or one made from its
# quadratic with the path `blocks`), and its moment factor, with room for the
# wall sources, and storage of its own for the setup of its solves.
function _newEvalSlot(q₀::Quadratic{T}, families, representatives, into,
                      layout::BlockLayout, multipliers, wallCapacity::Integer,
                      like, blocks::Union{Symbol, BlockPlan}
                      )::_EvalSlot where {T}
    copies, plan, quadratic =
        _evalSlotStructure(q₀, families, representatives, into, layout)
    blocks isa BlockPlan || (blocks = blockPlan(quadratic; path = blocks))
    return _EvalSlot(multipliers, copies, quadratic, plan, blocks,
                     _zerosLike(like, T, q₀.n),
                     _zerosLike(like, T, q₀.n, wallCapacity),
                     _zerosLike(like, T, q₀.n), false, false, nothing,
                     false, nothing, nothing, nothing, :unverified, 0.0,
                     :multipliers, Workspace(), nothing, nothing, 0, -1,
                     nothing, nothing, nothing)
end

# The structure of an evaluation slot's sum: copies of the families'
# structures (scalar constraints enter by their shared representative), the
# plan of the sum q₀ + Σ_f T_f (+ λ_f R_f for scalar constraints) with the
# fixed columns declared (all of q₀'s and of the scalar constraints', and the
# families' own), and a quadratic of that structure.
function _evalSlotStructure(q₀::Quadratic, families, representatives, into,
                            layout::BlockLayout
                            )::Tuple{Vector{Union{Nothing, Quadratic}},
                                     SumPlan, Quadratic}
    copies = _structureCopies(families, representatives)
    terms = Any[q₀]
    fixedColumns = Any[:all]
    for (f, family) in enumerate(families)
        push!(terms, place(something(copies[f], representatives[f]), into[f]))
        push!(fixedColumns, _isScalar(family) ? :all : family.fixedColumns)
    end
    plan = sumPlan(terms; blockSizes = layout, fixedColumns)
    return copies, plan, weightedSum(ones(length(terms)), plan)
end

# Copies of the families' representatives, as their compressed constraints or
# an evaluation slot's copies of their structures: nothing for a scalar
# constraint, which has neither.
function _structureCopies(families, representatives
                          )::Vector{Union{Nothing, Quadratic}}
    return Union{Nothing, Quadratic}[
        _isScalar(family) ? nothing : copy(R)
        for (family, R) in zip(families, representatives)]
end

# A family in the element type T: its representative converted (a copy, which
# the Lagrangian owns) and the data of the built-in structures' functions in
# T's precision, so that no update or point error mixes precisions (a Float64
# vector in a Float32 Lagrangian would run its broadcasts in Float64, slowly
# on a GPU). A caller's own functions are kept. A scalar constraint pairs its
# converted representative.
function _familyInEltype(::Type{T},
                         family::ConstraintFamily)::ConstraintFamily where {T}
    R = _asEltype(T, family.representative)
    errors! = _isScalar(family) ? _ScalarErrors(R) :
                                  _inPrecision(T, family.errors!)
    return _familyWith(family; representative = R,
                       update! = _inPrecision(T, family.update!), errors!)
end

# The element type of family f's quadratics in a Lagrangian of element type
# T: T, but complex(T) for a pure complex family of a mixed Lagrangian, whose
# vectors are the complex coordinates of its blocks (`_familyRows`).
function _familyEltype(::Type{T}, layout::BlockLayout,
                       R::Quadratic)::Type where {T}
    return isMixed(layout) && !isMixed(R) && eltype(R) <: Complex ?
           complex(T) : T
end

# The fields of family f's blocks against the blocks they are placed into,
# in a Lagrangian of element type T: in a mixed one each block onto a block
# of its field (a family without fields is of its element type's); in one
# without fields, a complex family needs a complex objective, and a mixed one
# a mixed objective.
function _checkFamilyFields(::Type{T}, R::Quadratic, placement,
                            layout::BlockLayout,
                            f::Integer)::Nothing where {T}
    if !isMixed(layout)
        isMixed(R) && throw(ArgumentError(
            "family $f is mixed, but the objective is not; give the " *
            "objective the fields of its blocks"))
        T <: Real && eltype(R) <: Complex && throw(ArgumentError(
            "family $f is complex, but the objective is real; use a " *
            "complex objective"))
        return nothing
    end
    for (k, target) in enumerate(placement)
        blockField(R, k) === blockField(layout, target) ||
            throw(ArgumentError(
                "block $k of family $f is $(blockField(R, k)), but it is " *
                "placed into block $target, which is " *
                "$(blockField(layout, target))"))
    end
    return nothing
end

# A quadratic converted to the element type T (a copy; itself when it has
# it), its rule terms' parameters converted with it (the rules shared).
(_asEltype(::Type{T}, q::Quadratic{T})::Quadratic{T}) where {T} = copy(q)
function _asEltype(::Type{T}, q::Quadratic)::Quadratic{T} where {T}
    # A mixed quadratic keeps its fields, its parts read as they are stored
    # (src/mixed.jl).
    blockSizes, fields = isMixed(q) ?
        (_coordinateSizes(q.layout), q.layout.fields) :
        (q.layout.sizes, nothing)
    return Quadratic{T}(q.n; c = q.c, b = q.b,
                        D = q.offsets === nothing ? q.D : q.offsets,
                        lowRank = q.lowRank, blockSizes, fields,
                        couplings = q.couplings, labels = q.labels,
                        rules = q.rules, completeSquares = false)
end
