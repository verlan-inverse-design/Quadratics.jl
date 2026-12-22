# The barrier model of a Lagrangian's wall sources (developer notes §10, "The
# barrier model"): an option of the Lagrangian (`barrier = BarrierOptions(…)`,
# or `setBarrier!`) that keeps a fixed-capacity memory of wall directions on
# the host, holds the sources as combinations of it, and keeps the
# semidefinite barrier accurate and of low rank. A solve or a definite check
# alerts the program that a slot is past the wall or at it (its label); the
# update mechanism (`updateBarrier!`) runs the minimal eigenpair routine,
# updates the model from the eigenvector, and from the new model the
# Lagrangian's wall sources and fields. When to call it, as every other
# operation here, is the program's decision: mechanism here, policy there.
#
# Every decision is a change of S = WWᴴ (the penalized dual sees nothing
# else, developer notes §1), every rank decision acts on the fields, and no
# operation solves beyond the columns of the sources it keeps but the
# update's: the recombinations transform the slots' fields
# (src/qcqp/walls.jl). The memory lives on the host and is touched only at
# events, a crash or a consolidation; per-step diagnostics are K × K Grams of
# the fields on the device. The types are in src/types.jl.

# The rows of the memory transformed at a time (`_transformMemory!`), the
# product of a view into one buffer of this many rows: speed and the
# buffer's size only, the results being the same bits for any block
# (developer notes §10, "Host and device").
const _MEMORY_ROW_BLOCK = 1024

"""
    BarrierOptions(; budget, memoryCapacity = 16, reserve = 2,
                   growthLimit = 0, feasTolerance = √ε, gapTolerance = √ε,
                   packTolerance = feasTolerance, rigidAngle = 15,
                   tapiaThreshold = 0.5, memoryType = T, panelColumns = 4,
                   onFull = :replaceWeakest, slack = false, proactive = false,
                   memoryTolerance = √ε(memoryType), dependenceTolerance = 100ε,
                   refineFactor = 16, blindSpotFraction = 0.5,
                   coveredFraction = 0.75, eigenMethod = the Lagrangian's,
                   allowance = :dual, dualFloor, fieldTolerance)

The options of a Lagrangian's barrier model: give them as its option
`barrier` ([`Lagrangian`](@ref)) or to [`setBarrier!`](@ref) (developer
notes §10, "The barrier model"). ε and T are the Lagrangian's, resolved when
the model is built.

- `budget`: the initial R⋆ (required, positive), split in equal shares
  r = R⋆/Σₖpₖ over the sources, a pack of p constituents taking p, and
  shrunk by the schedule (R⋆ ← ωR⋆, [`shrinkWalls!`](@ref)) or set in place
  ([`setBarrierBudget!`](@ref)). R⋆ is the energy where the shares are set;
  the energy R at an inner optimum, up to R⋆/ω, is the gap term and the
  stopping test (R ≤ ε_gap|D|).
- `memoryCapacity`, `reserve`: the columns of the memory of wall directions
  (n × `memoryCapacity` on the host), at least `wallCapacity + reserve`, and
  those kept free for crash directions, at least one (the memory is
  consolidated when only the reserve is left).
- `growthLimit`: the `wallCapacity` up to which the model grows by itself
  when a wall direction finds it full and its compaction try has recovered
  no room ([`observeWall!`](@ref)): each growth doubles the sources'
  capacity, the memory's in proportion ([`growWalls!`](@ref)), with a note
  in the log. 0, the default, never grows: the model then alerts the
  program that it is full, and applies `onFull`.
- `feasTolerance`, `gapTolerance` (ε_feas, ε_gap; a program passes its own):
  a source or direction is droppable when removing it moves no point error
  by more than ε_feas, and neither the gap term nor R by more than
  ε_gap|D| ([`deflationReport`](@ref)); `packTolerance` bounds what packing
  moves the point errors by ([`packingReport`](@ref)).
- `rigidAngle` (degrees) and `tapiaThreshold`: the cluster test's α⋆
  ([`observeStep!`](@ref)) and the indicators' threshold.
- `memoryType`: the memory's element type, which may be coarser than the
  Lagrangian's (ComplexF32 for ComplexF64): nothing certified depends on it.
  `memoryTolerance`: a direction whose part outside the memory is at most
  this fraction of its norm lies in it.
- `panelColumns`: memory columns per transfer to the device in
  [`consolidateMemory!`](@ref).
- `onFull`: what a full model does at a wall direction once its compaction
  try has recovered no room and it may not grow: `:replaceWeakest` removes
  the source whose removal moves the least for the new one, an unsafe drop,
  with the alert that tells the program to grow the model, and `:error`
  throws; and when the sources and the packs' constituents alone fill the
  memory, `:replaceWeakest` freezes packs (their constituents forgotten,
  largest first, with the alert) and `:error` throws.
- `slack`: compute the majorizer's slack at each re-centring (K products);
  `proactive`: rank up when the cluster dimension exceeds K, without waiting
  for a crash (the memory's Rayleigh–Ritz).
- `dependenceTolerance`: fields whose scaled Gram has eigenvalues below this
  fraction of its largest are dependent ([`wallRitz`](@ref)).
- `refineFactor`: a recombination of the sources (a re-centring, a pack)
  refines a field whose normwise residual it raised above this many times
  the fields' before, by one solve ([`recombineWallSources!`](@ref)).
- `blindSpotFraction`: a pack is dissolved when a crash direction has at
  least this blind weight: its weight in the span of the pack's
  constituents, times the part of their sight of it that the pack lacks
  (developer notes §10, "A full model").
- `coveredFraction`: a wall direction with at least this much of its weight
  in the span of the sources and of the packs' constituents, less the
  packs' blind weights, is one the barrier sees already: the step overshot,
  and the update adds no source ([`updateBarrier!`](@ref)); 1 ranks up at
  every crash.
- `eigenMethod`: the update's minimal eigenpair routine: the Lagrangian's
  `eigenMethod` by default, or `DirectEigen` where that is `InertiaCount`,
  which gives no eigenvector.
- `allowance`: an experiment's switch (developer notes §10, "The
  truncation's allowance, a switch"), which says what the truncation holds
  a prefix of its candidates to beside the point errors' ε_feas
  ([`deflationReport`](@ref)). `:dual`, the default, is the model as it
  was: the gap term and R within ε_gap|D|, an allowance that goes to 0
  with the value of a program whose value is 0. `:floor` puts a floor
  under |D| there, ε_gap·max(|D|, `dualFloor`), with `dualFloor` a scale of
  the program in the dual's units (required then, finite and at least 0).
  `:field` puts the fields in their place: the prefix's Σσ² at most
  `fieldTolerance` (τ, required then, in [0, 1)) of the trace of the
  moment of (1, x), 1 + ‖x‖² + Σσ² over every candidate, with the fields'
  square norms σ² as they are, and again with each candidate at an equal
  share of the budget, where its square norm is p(R⋆/P)/ρ for its Rayleigh
  quotient ρ = Rₖ/σ² of A_λ (p its pack's size, P = Σₖpₖ). A parameter
  given without its allowance is refused. The weakest source's choice and
  packing keep ε_gap|D| whatever the allowance.
"""
function BarrierOptions(; budget::Real, memoryCapacity::Integer = 16,
                        reserve::Integer = 2, growthLimit::Integer = 0,
                        feasTolerance::Union{Nothing, Real} = nothing,
                        gapTolerance::Union{Nothing, Real} = nothing,
                        packTolerance::Union{Nothing, Real} = nothing,
                        rigidAngle::Real = 15, tapiaThreshold::Real = 0.5,
                        memoryType::Union{Nothing, Type} = nothing,
                        panelColumns::Integer = 4,
                        onFull::Symbol = :replaceWeakest,
                        slack::Bool = false, proactive::Bool = false,
                        memoryTolerance::Union{Nothing, Real} = nothing,
                        dependenceTolerance::Union{Nothing, Real} = nothing,
                        refineFactor::Real = 16,
                        blindSpotFraction::Real = 0.5,
                        coveredFraction::Real = 0.75,
                        eigenMethod::Union{Nothing, EigenMethod} = nothing,
                        allowance::Symbol = :dual,
                        dualFloor::Union{Nothing, Real} = nothing,
                        fieldTolerance::Union{Nothing, Real} = nothing
                        )::BarrierOptions
    (isfinite(budget) && budget > 0) || throw(ArgumentError(
        "the budget R⋆ is finite and positive; got $budget"))
    reserve >= 1 || throw(ArgumentError(
        "reserve is at least 1, the column a crash direction takes after a " *
        "consolidation; got $reserve"))
    growthLimit >= 0 || throw(ArgumentError(
        "growthLimit is a wallCapacity, or 0 for a model that does not " *
        "grow by itself; got $growthLimit"))
    all(t -> t === nothing || (isfinite(t) && t >= 0),
        (feasTolerance, gapTolerance, packTolerance, memoryTolerance,
         dependenceTolerance)) || throw(ArgumentError(
        "the tolerances are finite and nonnegative"))
    0 < rigidAngle < 90 || throw(ArgumentError(
        "rigidAngle is in degrees, in (0, 90); got $rigidAngle"))
    0 < tapiaThreshold < 1 || throw(ArgumentError(
        "tapiaThreshold lies in (0, 1); got $tapiaThreshold"))
    panelColumns >= 1 || throw(ArgumentError("panelColumns must be positive"))
    onFull in (:replaceWeakest, :error) || throw(ArgumentError(
        "onFull is :replaceWeakest or :error; got :$onFull"))
    refineFactor >= 1 || throw(ArgumentError(
        "refineFactor is at least 1; got $refineFactor"))
    0 < blindSpotFraction <= 1 || throw(ArgumentError(
        "blindSpotFraction lies in (0, 1]; got $blindSpotFraction"))
    0 < coveredFraction <= 1 || throw(ArgumentError(
        "coveredFraction lies in (0, 1]; got $coveredFraction"))
    memoryType === nothing || memoryType <: AbstractFloat ||
        memoryType <: Complex || throw(ArgumentError(
        "memoryType is a floating-point type"))
    eigenMethod isa InertiaCount && throw(ArgumentError(
        "the update's eigenMethod gives the wall direction; InertiaCount " *
        "gives no eigenvector"))
    allowance in (:dual, :floor, :field) || throw(ArgumentError(
        "allowance is :dual, :floor or :field; got :$allowance"))
    (dualFloor !== nothing) == (allowance === :floor) ||
        throw(ArgumentError(
            "dualFloor is the floor of allowance = :floor, given with it " *
            "and with no other; got allowance = :$allowance and dualFloor " *
            "= $(repr(dualFloor))"))
    dualFloor === nothing || (isfinite(dualFloor) && dualFloor >= 0) ||
        throw(ArgumentError(
            "dualFloor is finite and nonnegative; got $dualFloor"))
    (fieldTolerance !== nothing) == (allowance === :field) ||
        throw(ArgumentError(
            "fieldTolerance is the share τ of allowance = :field, given " *
            "with it and with no other; got allowance = :$allowance and " *
            "fieldTolerance = $(repr(fieldTolerance))"))
    fieldTolerance === nothing || 0 <= fieldTolerance < 1 ||
        throw(ArgumentError(
            "fieldTolerance is a share of the moment's trace, in [0, 1); " *
            "got $fieldTolerance"))
    return BarrierOptions(budget, memoryCapacity, reserve, growthLimit,
                          feasTolerance, gapTolerance, packTolerance,
                          rigidAngle, tapiaThreshold, memoryType,
                          panelColumns, onFull, slack, proactive,
                          memoryTolerance, dependenceTolerance,
                          Float64(refineFactor), blindSpotFraction,
                          coveredFraction, eigenMethod, allowance,
                          dualFloor, fieldTolerance)
end

"""
    setBarrier!(L, options)
    setBarrier!(L, nothing)

Give the Lagrangian `L` a barrier model with the [`BarrierOptions`](@ref)
`options`, in place of any it had, or remove its model (`nothing`). The new
model adopts the current sources into its memory (K columns copied to the
host), as single sources; it sets no magnitude, which
[`recentreWalls!`](@ref) does. Serial: an operation on shared state.
"""
function setBarrier!(L::Lagrangian{T, RealT},
                     options::BarrierOptions)::Lagrangian where {T, RealT}
    n, capacity = L.objective.n, size(L.Ŵ, 2)
    memoryCapacity, reserve = options.memoryCapacity, options.reserve
    memoryCapacity >= capacity + reserve || throw(ArgumentError(
        "memoryCapacity = $memoryCapacity has no room for wallCapacity = " *
        "$capacity sources and a reserve of $reserve"))
    directions = _directionCount(L.objective)
    memoryCapacity <= directions || throw(ArgumentError(
        "memoryCapacity = $memoryCapacity exceeds the $directions " *
        "directions a memory holds (n, less the objective's equalities)"))
    MT = something(options.memoryType, T)
    (MT <: Complex) == (T <: Complex) || throw(ArgumentError(
        "memoryType must be complex exactly when the Lagrangian is; got " *
        "$MT for $T"))
    feas = RealT(something(options.feasTolerance, sqrt(eps(RealT))))
    eigenMethod = something(options.eigenMethod,
                            L.eigenMethod isa InertiaCount ? DirectEigen(T) :
                                                             L.eigenMethod)
    resolved = _BarrierOptions{RealT}(
        memoryCapacity, reserve, options.growthLimit, feas,
        RealT(something(options.gapTolerance, sqrt(eps(RealT)))),
        RealT(something(options.packTolerance, feas)), options.rigidAngle,
        options.tapiaThreshold, options.panelColumns, options.onFull,
        options.slack, options.proactive,
        Float64(something(options.memoryTolerance, sqrt(eps(real(MT))))),
        RealT(something(options.dependenceTolerance, 100 * eps(RealT))),
        options.refineFactor, options.blindSpotFraction,
        options.coveredFraction, eigenMethod, options.allowance,
        RealT(something(options.dualFloor, 0)),
        RealT(something(options.fieldTolerance, 0)))
    bm = BarrierModel{MT, RealT}(
        zeros(MT, n, memoryCapacity), 0, fill(:none, memoryCapacity),
        fill(NaN, memoryCapacity), zeros(MT, memoryCapacity, 0),
        _WallState{Matrix{MT}}[], RealT(options.budget), 0, Float64[],
        Float64[], Float64[], 1.0, false, Float64[], Float64[], -1, NaN, 0,
        0, 0, Float64[], L.wallChanges, false, 0, 0, nothing, options,
        resolved)
    _adoptSources!(bm, L)
    L.barrier = bm
    return L
end

setBarrier!(L::Lagrangian, ::Nothing)::Lagrangian = (L.barrier = nothing; L)

"""
    BarrierModel

The barrier model a [`Lagrangian`](@ref) holds when it is given the option
`barrier` ([`BarrierOptions`](@ref), [`setBarrier!`](@ref);
[`barrierModel`](@ref) returns it): a memory E of wall directions on the
host, n × `memoryCapacity` in `memoryType`, whose first n_E columns are
orthonormal; the Lagrangian's unit sources as combinations of it, Ŵ = EC
(the Lagrangian's sources stay authoritative, the coordinates C holding them
to the memory's precision); the packs; the budget R⋆, split in equal shares;
and the diagnostics of the cluster test, the indicators and the report.
Its operations take the Lagrangian: the update at a wall
([`updateBarrier!`](@ref)), [`recentreWalls!`](@ref),
[`refreshWalls!`](@ref), [`shrinkWalls!`](@ref) and
[`setBarrierBudget!`](@ref), [`consolidateWalls!`](@ref) and the reports
(manual §6.6); when to call each is the program's decision. A model that a
wall direction finds full tries its compaction, grows where its options
allow, and otherwise alerts the program, which grows it
([`observeWall!`](@ref), [`growWalls!`](@ref)).

The model sees changes the program makes to the sources without it
(`addWallSource!`, `removeWallSource!`, `recombineWallSources!`): at its next
operation it takes the current sources into its memory again, as single
sources. Its operations run serially, as the Lagrangian's operations on
shared state do (manual §6.5).
"""
BarrierModel

"""
    updateBarrier!(L, evalSlot; workspace = 1)

The barrier model's update at a wall: from the minimal eigenpair at the
evaluation slot (assembled), the model, and from the new model the
Lagrangian's wall sources and fields (developer notes §10). The alert that a
slot is past the wall or at it is its label, [`definiteness`](@ref): a solve
labels its slot `:violated` when its own work sees a negative direction (the
direct solve's count at zero, conjugate gradients' negative curvature), and a
definite check labels it `:violated` past the wall or `:singular` at it.
Whether and when to update on an alert is the program's decision. The
update:

1. **The minimal eigenpair routine** at the slot (the options'
   `eigenMethod`), unless its last check at its multipliers gave an
   eigenpair. If the slot is neither `:violated` nor `:singular` after it,
   there is no wall, and nothing more is done.
2. **The barrier model, from the eigenvector**, the wall direction: when at
   least `coveredFraction` of its weight lies in the span of the sources
   and of the packs' constituents, less the packs' blind weights, the
   barrier sees this wall already (the step overshot) and nothing changes
   (`covered`). Otherwise a full model makes room (its compaction try,
   growth, `onFull`), the direction enters the memory, packs whose blind
   spot it is are dissolved, the direction becomes a source, and every
   share goes to R⋆/P for the new P = Σₖpₖ ([`observeWall!`](@ref)).
3. **The Lagrangian's wall sources and fields, from the new model**, at the
   anchor: the current slot when it is solved and not past the wall (not
   `:violated`), else the first such slot. The decisions that read fields
   are made there (a full model's compaction, the weakest source); the
   anchor is solved again with the new sources, and their shares are set
   there (`recentreWalls!(…; only = :new)`) when their unit energies are
   finite and positive. The other slots return to `:assembled`, as with
   [`addWallSource!`](@ref). Without an anchor the new sources keep
   magnitude zero until the program solves a point inside the wall and sets
   their shares.

Returns a named tuple: whether there was a `wall`, whether it was `covered`,
whether the direction was `appended` to the memory, the source `replaced`
(0 for none), the `wallCapacity` the model has `grown` to (0 when it did not
grow), the packs `dissolved` and `frozen`, the compaction's report
(`consolidated`), the `anchor` (0 for none), and the slot's `check`. Serial.
"""
function updateBarrier!(L::Lagrangian, evalSlot::Integer;
                        workspace::Integer = 1)::NamedTuple
    bm = _barrier(L)
    s = _evalSlot(L, evalSlot)
    _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "updateBarrier!")
    (s.check === nothing || s.check.w === nothing) &&
        definiteCheck!(L, evalSlot; workspace,
                       method = bm.options.eigenMethod)
    none = (; appended = false, replaced = 0, grown = 0, dissolved = 0,
            frozen = 0, consolidated = nothing, anchor = 0)
    (s.definiteness in (:violated, :singular) && s.hasWall) ||
        return (; wall = false, covered = false, none..., check = s.check)
    direction = copy(s.wall)
    _coverage(bm, L, direction) >= bm.options.coveredFraction &&
        return (; wall = true, covered = true, none..., check = s.check)
    # The anchor: the current slot when it is solved inside the wall, else
    # the first such slot, else none (the alert slot then decides alone).
    inside(j::Integer)::Bool = L.evalSlots[j].stage === :solved &&
                               L.evalSlots[j].definiteness !== :violated
    anchor = inside(L.current) ? L.current :
             something(findfirst(inside, eachindex(L.evalSlots)), 0)
    observed = _observeWall!(bm, L, anchor == 0 ? evalSlot : anchor,
                             direction, workspace)
    if anchor != 0
        L.evalSlots[anchor].stage === :solved ||
            solve!(L, anchor; workspace)
        _sharesSettable(bm, L, anchor) &&
            recentreWalls!(L, anchor; only = :new, workspace)
    end
    return (; wall = true, covered = false, observed..., anchor,
            check = s.check)
end

function Base.show(io::IO, bm::BarrierModel{MT})::Nothing where {MT}
    print(io, "BarrierModel{", MT, "}(", length(bm.states), " wall sources, ",
          "memory ", bm.columns, " of ", bm.options.memoryCapacity, ", R⋆ = ",
          bm.budget, ", ", count(s -> s.packSize > 1, bm.states), " packs)")
end

function Base.show(io::IO, r::BarrierReport)::Nothing
    print(io, "BarrierReport(:", r.diagnosis, ", K = ", r.sources, " of ",
          r.wallCapacity, ", memory ", r.memoryColumns, " of ",
          r.memoryCapacity, ", R⋆ = ", r.budget, ", d = ", r.dimension,
          ", face count ", r.faceCount, ", Pataki's p = ", r.pataki, ")")
end

"""
    barrierBudget(L)

R⋆, the energy budget of the Lagrangian's barrier model: its shares are
R⋆/Σₖpₖ. The schedule's variable, not the stop's: a dual program stops on
the energy R at an inner optimum (`certificates(L, k).energy`), which
exceeds R⋆ by up to 1/ω there (developer notes §10).
"""
barrierBudget(L::Lagrangian)::Real = _barrier(L).budget

"""
    recentreWalls!(L, evalSlot; only = :all, workspace = 1)

Re-anchor the wall sources and give each its share of the budget, between
inner solves, at a solved evaluation slot that is not `:violated` and whose
Ritz values are all positive (developer notes §10):

1. the Ritz pairs of A_λ on the span of the unpacked sources' fields
   ([`wallRitz`](@ref));
2. the unpacked sources recombined into A_λqᵢ, so that their fields become
   the Ritz vectors qᵢ (packs are atomic and keep theirs), without a solve;
3. every magnitude set to its share, μₖ² = pₖr/εₖ with r = R⋆/Σₖpₖ and εₖ
   the unit energy ŵₖᴴŷₖ, which is the log barrier's weighting rθₖ for
   eigenvector sources;
4. the Ritz values and the fields' singular values recorded, and the Tapia
   indicators formed against the last re-centring when K and the packs are
   unchanged, no crash came between and the budget shrank; with the model's
   `slack = true` the majorizer's slack r Σₖ(θₖεₖ − 1) on the sources' span
   (K products).

S changes, so the dual and its certificates change, but the slot stays
solved and keeps its label. With `only = :new` it sets the shares of the
sources added since the last re-centring, once their fields are solved, and
rotates nothing ([`updateBarrier!`](@ref) takes this step). Weights are
frozen within an inner solve: re-centre between them only. Returns `L`.
"""
function recentreWalls!(L::Lagrangian{T, RealT}, evalSlot::Integer;
                        only::Symbol = :all,
                        workspace::Integer = 1)::Lagrangian where {T, RealT}
    bm = _barrier(L)
    only in (:all, :new) || throw(ArgumentError(
        "only is :all or :new; got :$only"))
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :solved, "recentreWalls!")
    s.definiteness === :violated && throw(ArgumentError(
        "evaluation slot $evalSlot is :violated: A_λ has a negative " *
        "direction there, where no share is defined; re-centre at a point " *
        "inside the wall"))
    _sync!(bm, L)
    K = length(L.μ)
    K == 0 && (only === :all && _recordRecentring!(bm, Float64[],
                                                   Float64[]); return L)
    grams = _wallGrams(L, s)
    G, M, _ = grams
    if only === :new
        μ = copy(L.μ)
        r = _share(bm)
        for (k, state) in enumerate(bm.states)
            state.fresh || continue
            μ[k] = sqrt(state.packSize * r / _unitEnergy(G, k))
        end
        setWallMagnitudes!(L, μ)
        bm.states = [_WallState(st.packSize, st.constituents, false)
                     for st in bm.states]
        return L
    end
    unpacked = findall(st -> st.packSize == 1, bm.states)
    packed = findall(st -> st.packSize > 1, bm.states)
    θ, Cu, _, _ = _wallRitz(L, s, unpacked, bm.options.dependenceTolerance,
                            ws; grams, residuals = false)
    isempty(θ) || minimum(θ) > 0 || throw(ArgumentError(
        "a Ritz value of the fields' span is $(minimum(θ)) ≤ 0: A_λ is not " *
        "positive definite there; re-centre at a verified point"))
    ru = length(θ)
    C = zeros(T, K, ru + length(packed))
    C[unpacked, 1:ru] .= Cu
    foreach(((j, k),) -> C[k, ru + j] = 1, enumerate(packed))
    factors = vcat(ones(RealT, ru), L.μ[packed])
    states = vcat([_WallState(1, _noConstituents(bm), false) for _ in 1:ru],
                  [_WallState(bm.states[k].packSize,
                              bm.states[k].constituents, false)
                   for k in packed])
    ν = _recombineModel!(bm, L, C, factors, states, ws)
    # The unit energies of the new sources: θᵢ/νᵢ² for ŵᵢ = Ŵcᵢ/νᵢ with
    # field Ŷcᵢ/νᵢ (cᵢᴴGcᵢ = θᵢ), and the packs' own.
    ε = vcat(θ ./ ν[1:ru] .^ 2, [_unitEnergy(G, k) for k in packed])
    r = _share(bm)
    μ = sqrt.([st.packSize for st in bm.states] .* r ./ ε)
    setWallMagnitudes!(L, μ)
    # The new fields' Gram, from the old one: Mᵢⱼ′ = cᵢᴴMcⱼ/(νᵢνⱼ).
    Mnew = multiply(C', multiply(M, C)) ./ (ν .* transpose(ν))
    σ = _singularValues(μ .* Mnew .* transpose(μ))
    bm.options.slack && (bm.slack = _majorizerSlack(bm, L, s, ws))
    _recordRecentring!(bm, Float64.(θ), σ)
    return L
end

"""
    refreshWalls!(L, evalSlot; trial = :memoryAndFields, workspace = 1)

Re-form the wall sources around the current wall from everything the model
holds, between inner solves, at a solved evaluation slot that is not
`:violated` (developer notes §10, "The refresh"). Where
[`recentreWalls!`](@ref) rotates the sources within their own span, this
reaches the memory's:

1. Rayleigh–Ritz of A_λ on the trial space: the span of the memory E
   together with the span of the slot's fields Ŷ (`trial = :memoryAndFields`),
   or of the memory alone (`trial = :memory`). It costs n_E products, in
   panels of `panelColumns` columns as [`consolidateMemory!`](@ref)'s; the
   fields add none, since A_λŶ = Ŵ.
2. The K lowest Ritz vectors qᵢ become the fields and A_λqᵢ, by K more
   products, the sources: single sources, the packs dissolved into them, and
   their fields hold to the products' rounding without a solve. A_λ must be
   positive on them (their Ritz values, formed again from the vectors in the
   Lagrangian's type, are all positive), else nothing changes and the call
   throws.
3. Equal shares, μᵢ² = r/εᵢ with r = R⋆/K: the budget and K are kept (K
   falls only when the trial space holds fewer than K independent
   directions).
4. The model follows: the memory keeps its bottom Ritz directions where room
   must be made, takes in the new sources, and the re-centring is recorded as
   `recentreWalls!` records one (no indicators are formed across a refresh).

With the fields in the trial space, the Ritz values can only fall: by Cauchy
interlacing each is at most its counterpart on the fields' span, the one
`recentreWalls!` would reach. On the memory alone they can rise, because the
memory holds the sources' span, not the fields': the sources A_λqᵢ are a
step of the power iteration from it. The evaluation slot stays solved, with
its label; the other solved slots return to `:assembled`, as with
[`addWallSource!`](@ref).

Returns a named tuple of what moved: `ritzBefore` and `ritzAfter`, the Ritz
values of A_λ on the fields' span before and after; `angle` and
`fieldAngle`, the largest principal angles (degrees) between the old and new
sources' spans and between the old and new fields' spans, which read as
rounding below about √ε radians; `memoryRitz`, the Ritz values of A_λ on the
memory alone; the number of `sources`; and the `products`. Serial.
"""
function refreshWalls!(L::Lagrangian{T, RealT}, evalSlot::Integer;
                       trial::Symbol = :memoryAndFields,
                       workspace::Integer = 1)::NamedTuple where {T, RealT}
    bm = _barrier(L)
    trial in (:memoryAndFields, :memory) || throw(ArgumentError(
        "trial is :memoryAndFields or :memory; got :$trial"))
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :solved, "refreshWalls!")
    s.definiteness === :violated && throw(ArgumentError(
        "evaluation slot $evalSlot is :violated: A_λ has a negative " *
        "direction there, where no share is defined; refresh at a point " *
        "inside the wall"))
    _sync!(bm, L)
    K, n = length(L.μ), L.objective.n
    if K == 0
        _recordRecentring!(bm, Float64[], Float64[])
        return (; ritzBefore = Float64[], ritzAfter = Float64[], angle = 0.0,
                fieldAngle = 0.0, memoryRitz = Float64[], sources = 0,
                products = 0)
    end
    options = bm.options
    tolerance = options.dependenceTolerance
    Ŵ, Ŷ = view(L.Ŵ, :, 1:K), view(s.Ŷ, :, 1:K)
    grams = _wallGrams(L, s)
    G, M, N = grams
    ritzBefore, _, _, _ = _wallRitz(L, s, 1:K, tolerance, ws; grams,
                                    residuals = false)

    # The trial space's pencil and its K lowest Ritz vectors Q, on the
    # device, with their images P = A_λQ by fresh products.
    nE = bm.columns
    H, EW, EY = _memoryGrams(bm, L, s, ws; fields = trial === :memoryAndFields)
    θ₁, C₁ = _trialRitz(bm, H, EW, EY, G, M, trial === :memoryAndFields)
    K′ = min(K, length(θ₁))
    Q = workspaceArray(ws, (:barrier, :refreshVectors), L.Ŵ, T, n, K′)
    P = workspaceArray(ws, (:barrier, :refreshImages), L.Ŵ, T, n, K′)
    _trialVectors!(Q, bm, L, Ŷ, C₁[:, 1:K′])
    applyA!(P, s.quadratic, Q)
    # (With equalities the images' parts on S's directions, where the
    # sources are kept: the Ritz vectors are their fields just as well.)
    _ontoEqualities!(P, L.projector, false)
    hermitian(X) = (X .+ X') ./ 2
    θ, Z, _ = _ritzPencil(hermitian(Array(multiply(Q', P))),
                          hermitian(Array(multiply(Q', Q))), tolerance)
    isempty(θ) || minimum(θ) > 0 || throw(ArgumentError(
        "a Ritz value of the trial space is $(minimum(θ)) ≤ 0: A_λ is not " *
        "positive definite there; refresh at a verified point"))
    K″ = length(θ)
    K″ > 0 || throw(ArgumentError(
        "the trial space holds no direction: the memory and the fields are " *
        "zero to the dependence tolerance"))

    # The new sources PZ and fields QZ, and what moved, before anything is
    # written.
    device = _onDeviceOf(L.Ŵ, Matrix{T}(Z))
    W = workspaceArray(ws, (:barrier, :refreshSources), L.Ŵ, T, n, K″)
    Y = workspaceArray(ws, (:barrier, :refreshFields), L.Ŵ, T, n, K″)
    multiply!(W, P, device)
    multiply!(Y, Q, device)
    ν = RealT.(_columnNorms(W))
    all(x -> isfinite(x) && x > 0, ν) || throw(ArgumentError(
        "a re-formed source is zero or not finite"))
    Nnew = hermitian(Array(multiply(W', W)))
    Mnew = hermitian(Array(multiply(Y', Y)))
    angle = _spanAngle(N, Nnew, Array(multiply(Ŵ', W)), tolerance)
    fieldAngle = _spanAngle(M, Mnew, Array(multiply(Ŷ', Y)), tolerance)

    # The Lagrangian: the unit sources, the slot's fields, equal shares.
    inverse = _deviceRow(L.Ŵ, inv.(ν))
    view(L.Ŵ, :, 1:K″) .= W .* inverse
    view(s.Ŷ, :, 1:K″) .= Y .* inverse
    if K″ < K
        fill!(view(L.Ŵ, :, K″+1:K), 0)
        foreach(slot -> fill!(view(slot.Ŷ, :, K″+1:K), 0), L.evalSlots)
    end
    resize!(L.μ, K″)
    ε = RealT.(θ) ./ ν .^ 2
    copyto!(L.μ, sqrt.(bm.budget ./ K″ ./ ε))
    L.wallChanges += 1
    for slot in L.evalSlots
        (slot === s || slot.stage !== :solved) && continue
        slot.stage = :assembled
        slot.setup = nothing
    end
    s.fields = _recombinedFields(L, s, ws; inherit = false)

    # The model: room for the new sources among the memory's bottom Ritz
    # directions, the sources adopted as single ones, and the record.
    θE, U = hermitianEigen(hermitian(H))
    room = options.memoryCapacity - options.reserve - K″
    if nE > room
        _transformMemory!(bm, U[:, 1:room])
        bm.origins[1:room] .= :ritz
        bm.ritzValues[1:room] .= real.(θE[1:room])
    end
    _adoptSources!(bm, L)
    bm.comparable = false
    bm.dimension, bm.angles = 0, Float64[]
    μ = L.μ
    σ = _singularValues(μ .* (Mnew ./ (ν .* transpose(ν))) .* transpose(μ))
    options.slack && (bm.slack = _majorizerSlack(bm, L, s, ws))
    _recordRecentring!(bm, Float64.(θ), σ)
    return (; ritzBefore = Float64.(ritzBefore), ritzAfter = Float64.(θ),
            angle, fieldAngle, memoryRitz = Float64.(real.(θE)),
            sources = K″, products = nE + K′)
end

"""
    shrinkWalls!(L, ω)

Scale the barrier's budget between inner solves: R⋆ ← ωR⋆, so every share
r ← ωr, and μ ← √ω μ through [`setWallMagnitudes!`](@ref), for a finite
ω > 0. The schedule shrinks it, ω < 1; ω > 1 raises it in place, the sources
and the memory kept, as a back-off does (`shrinkWalls!(L, 1/ω)` undoes one
stage to rounding; [`setBarrierBudget!`](@ref) restores a budget exactly).
No solve, and no stage or label changes. The indicators are read at the next
re-centring, when the budget shrank since the last. Returns `L`.
"""
function shrinkWalls!(L::Lagrangian{T, RealT},
                      ω::Real)::Lagrangian where {T, RealT}
    bm = _barrier(L)
    (isfinite(ω) && ω > 0) || throw(ArgumentError(
        "the budget's factor ω is finite and positive; got $ω"))
    _sync!(bm, L)
    ω = RealT(ω)
    bm.budget *= ω
    setWallMagnitudes!(L, sqrt(ω) .* L.μ)
    bm.shrinkSince *= ω
    return L
end

"""
    setBarrierBudget!(L, R⋆)

Set the barrier's budget in place, between inner solves: every share becomes
R⋆/Σₖpₖ, and μ ← √(R⋆/R⋆_old) μ through [`setWallMagnitudes!`](@ref), the
sources and the memory kept. [`barrierBudget`](@ref) then returns `R⋆`
exactly, so a program that stored a stage's budget restores that stage to
the last bit. No solve, and no stage or label changes; as with
[`shrinkWalls!`](@ref), the indicators are read at the next re-centring when
the budget shrank since the last. Returns `L`.
"""
function setBarrierBudget!(L::Lagrangian{T, RealT},
                           budget::Real)::Lagrangian where {T, RealT}
    bm = _barrier(L)
    (isfinite(budget) && budget > 0) || throw(ArgumentError(
        "the budget R⋆ is finite and positive; got $budget"))
    _sync!(bm, L)
    raised = RealT(budget)
    ω = raised / bm.budget
    bm.budget = raised
    setWallMagnitudes!(L, sqrt(ω) .* L.μ)
    bm.shrinkSince *= ω
    return L
end

"""
    deflationReport(L, evalSlot; rotate = true, workspace = 1)

What removing fields would do, at a solved evaluation slot (developer notes
§1, "Deflation by fields" and "Two merges"). The candidates are the
unpacked sources' fields rotated to their singular vectors (or, with
`rotate = false`, each source on its own) and each pack whole; the sources
added since the last re-centring are protected. They are scanned from the
smallest singular value σ, and a prefix of them is droppable when removing
it together moves no point error of any family by more than
`feasTolerance`, and neither the gap term λᵀe nor the energy R by more than
`gapTolerance`·|D| (D the raw dual): Z = YYᴴ is the sum of its columns'
outer products in any orthonormal recombination, so these moves add. The
energy alone decides nothing: a small energy with a large error column
marks a converged rank direction. The model's `allowance`, an experiment's
switch, puts a floor under that |D|, or the fields' share of the moment's
trace in the place of the last two tests ([`BarrierOptions`](@ref)).
Returns a named tuple:

- `σ`, `energy`, `errors`, `gap`: per candidate in scan order, its field's
  norm, its energy, the largest point error it moves (over every family) and
  what it moves the gap term by;
- `cumulativeErrors`, `cumulativeGap`, `cumulativeEnergy`: the same for each
  prefix;
- `tail`: the longest droppable prefix;
- `coefficients`: the candidates as combinations of the scaled sources
  (K × candidates), `sources`: the source each candidate is (0 for a rotated
  direction), and `dual`: |D|.

It costs one `errors!` call per family with the candidates' fields, and one
product per field with each active term (the gap term's weights).
"""
function deflationReport(L::Lagrangian{T, RealT}, evalSlot::Integer;
                         rotate::Bool = true, workspace::Integer = 1
                         )::NamedTuple where {T, RealT}
    bm = _barrier(L)
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :solved, "deflationReport")
    _sync!(bm, L)
    return _deflationReport(bm, L, s, evalSlot, rotate, ws)
end

"""
    truncateWalls!(L, evalSlot; rotate = true, workspace = 1)

Apply [`deflationReport`](@ref): drop its droppable tail, keeping the other
candidates, W ← WT with T = V₁ on the unpacked sources (the singular vectors
kept) and the identity on the packs and protected sources that survive, by
[`recombineWallSources!`](@ref)'s machinery, the memory's coordinates
transformed with them. Z loses exactly the dropped outer products, the least
any truncation to that rank can lose (Eckart–Young). Nothing changes when the
tail is empty. Returns the report.
"""
function truncateWalls!(L::Lagrangian{T, RealT}, evalSlot::Integer;
                        rotate::Bool = true, workspace::Integer = 1
                        )::NamedTuple where {T, RealT}
    bm = _barrier(L)
    report = deflationReport(L, evalSlot; rotate, workspace)
    bm.lastTail = report.tail
    report.tail == 0 && return report
    K = length(L.μ)
    candidates = size(report.coefficients, 2)
    kept = report.tail+1:candidates
    protected = findall(st -> st.fresh, bm.states)
    C = zeros(T, K, length(kept) + length(protected))
    factors = ones(RealT, size(C, 2))
    states = _WallState{Matrix{eltype(bm.memory)}}[]
    for (j, c) in enumerate(kept)
        source = report.sources[c]
        if source == 0                       # a rotated direction, scaled
            C[:, j] .= L.μ .* view(report.coefficients, :, c)
            push!(states, _WallState(1, _noConstituents(bm), false))
        else                                 # a source kept as it is
            C[source, j] = 1
            factors[j] = L.μ[source]
            push!(states, bm.states[source])
        end
    end
    for (j, k) in enumerate(protected)
        C[k, length(kept) + j] = 1
        factors[length(kept) + j] = L.μ[k]
        push!(states, bm.states[k])
    end
    _recombineModel!(bm, L, C, factors, states, _workspace(L, workspace))
    return report
end

"""
    packingReport(L, evalSlot; workspace = 1)

What superposing sources would do, at a solved evaluation slot (developer
notes §1, "Two merges"): packing sources k and l, wₖ + wₗ with the field
yₖ + yₗ (no solve), moves every point error by −2Re(yₖᴴA_{f,i}yₗ), the gap
term by −2Σⱼmⱼ Re(yₖᴴA_jyₗ), the penalized dual by 2Re(μₖμₗGₖₗ) and, when
the first two vanish, by the objective's cross pairing 2Re(yₖᴴA₀yₗ), a
constant to first order. Returns a named tuple: `pairings` (2maxᵢ|Re
yₖᴴA_{f,i}yₗ| over every family, [`crossPairings!`](@ref)), `gap`,
`energyOffsets` and `valueOffsets` (K × K), the interaction `graph` (an edge
where `pairings` exceeds `packTolerance` or `gap` exceeds
`gapTolerance`·|D|), the `colours` of its greedy colouring (DSATUR, with each
colour class's accumulated pairings and gap moves kept within the same
bounds, so that a pack of more than two moves no more than one pair may),
the number of `packable` pairs, and `dual`, |D|. Sources added since the
last re-centring are never packed.
"""
function packingReport(L::Lagrangian{T, RealT}, evalSlot::Integer;
                       workspace::Integer = 1)::NamedTuple where {T, RealT}
    bm = _barrier(L)
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :solved, "packingReport")
    _sync!(bm, L)
    return _packingReport(bm, L, s, evalSlot, ws)
end

"""
    packWalls!(L, evalSlot; workspace = 1)

Apply [`packingReport`](@ref): each colour class of two or more sources
becomes one source, their sum W·1 (no solve), and a pack of the sizes of its
members; its constituents' unit directions are kept in the memory, and its
internal weights are frozen (each constituent held one share at packing).
Each pack removes a column from every slot's solve. Returns the report.
"""
function packWalls!(L::Lagrangian{T, RealT}, evalSlot::Integer;
                    workspace::Integer = 1)::NamedTuple where {T, RealT}
    bm = _barrier(L)
    report = packingReport(L, evalSlot; workspace)
    bm.lastPackable = report.packable
    K = length(L.μ)
    classes = [findall(==(c), report.colours) for c in unique(report.colours)]
    sort!(classes; by = first)
    any(c -> length(c) >= 2, classes) || return report
    C = zeros(T, K, length(classes))
    factors = ones(RealT, length(classes))
    states = _WallState{Matrix{eltype(bm.memory)}}[]
    for (j, members) in enumerate(classes)
        if length(members) == 1
            k = only(members)
            C[k, j] = 1
            factors[j] = L.μ[k]
            push!(states, bm.states[k])
        else
            C[members, j] .= L.μ[members]
            constituents = reduce(hcat, [_constituentsOf(bm, k)
                                         for k in members])
            push!(states, _WallState(
                sum(k -> bm.states[k].packSize, members), constituents,
                false))
        end
    end
    _recombineModel!(bm, L, C, factors, states, _workspace(L, workspace))
    return report
end

"""
    observeWall!(L, evalSlot; direction = wallDirection(L, evalSlot),
                 workspace = 1)

The barrier model's update from a wall direction, step 2 of
[`updateBarrier!`](@ref) without its test of coverage and without solving
the fields again (developer notes §10). The evaluation slot is where the
model decides, the anchor of `updateBarrier!`:

1. when K is at `wallCapacity` the model is full, and makes room by the
   first of three means that does: its compaction,
   [`consolidateWalls!`](@ref) with packing, when the slot is solved and not
   past the wall; growth, when the options allow it (`growthLimit`: the
   capacity doubles, [`growWalls!`](@ref), with a note in the log); and
   `onFull`: the source whose removal moves the least at the slot (which
   must then be solved inside the wall) is removed, an unsafe drop, with
   the alert that tells the program to grow the model, or the call throws;
2. the direction is copied to the host and orthogonalized against the memory
   by classical Gram–Schmidt twice, and appended unless it lies in its span
   (the memory consolidated first when it must be appended and only the
   reserve is left; when the sources and the packs' constituents alone
   leave no room, the model grows where it may, and else packs are frozen
   first, as `onFull` says: a frozen pack keeps its share and its
   direction, but forgets its constituents and can no longer be dissolved);
3. every pack whose blind spot it is, a direction with a blind weight of at
   least `blindSpotFraction` (its weight in the span of the pack's
   constituents, times the part of their sight of it that the pack lacks),
   is dissolved, room permitting: its constituents return as sources, whose
   fields the next solve takes;
4. the direction becomes a source with magnitude zero, whose share
   `recentreWalls!(…; only = :new)` sets once a solve has found its field,
   and every other share goes from R⋆/P₀ to R⋆/P, the magnitudes scaled by
   √(P₀/P), with P = Σₖpₖ before the update and after it (P₀/(P₀ + 1) for a
   direction added, 1 for a source replaced); the energy then sums to R⋆
   again. The solved slots return to `:assembled`, as with
   [`addWallSource!`](@ref).

Needs the slot assembled. Returns a named tuple: whether the direction was
`appended` to the memory, the source `replaced` (0 for none), the
`wallCapacity` the model has `grown` to (0 when it did not grow), the
numbers of packs `dissolved` and `frozen`, and the compaction's report
(`consolidated`, `nothing` without one). Serial.
"""
function observeWall!(L::Lagrangian, evalSlot::Integer;
                      direction = wallDirection(L, evalSlot),
                      workspace::Integer = 1)::NamedTuple
    bm = _barrier(L)
    _evalSlot(L, evalSlot)
    _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "observeWall!")
    direction === nothing && throw(ArgumentError(
        "evaluation slot $evalSlot has no wall direction; run definiteCheck! " *
        "with an eigenpair method, or give the direction"))
    length(direction) == L.objective.n || throw(DimensionMismatch(
        "the direction has length $(length(direction)); expected n = " *
        "$(L.objective.n)"))
    return _observeWall!(bm, L, evalSlot, direction, workspace)
end

"""
    wallCoverage(L, direction)

The share of a wall direction that the barrier sees already, between 0 and
1, from the barrier model's memory: for the unit vector v along `direction`
(length n, on the host or the device), the weight of v in the span of the
sources and of the packs' constituents, ‖QᴴEᴴv‖² with E the memory's
directions and Q an orthonormal basis of their coordinates there, less the
packs' blind weights (developer notes §1, "Two merges", and §10). 0 for a
model without sources.

It is the test of [`updateBarrier!`](@ref), which adds no source along a
direction covered to `coveredFraction` or more: the step that met such a
wall overshot one the barrier knows. [`observeWall!`](@ref) makes no such
test, and a program that calls it asks here first, with a threshold of its
own. Changes made to the sources without the model are adopted first, as by
every operation of the model. Needs a barrier model.
"""
function wallCoverage(L::Lagrangian, direction::AbstractVector)::Float64
    bm = _barrier(L)
    length(direction) == L.objective.n || throw(DimensionMismatch(
        "the direction has length $(length(direction)); expected n = " *
        "$(L.objective.n)"))
    return _coverage(bm, L, direction)
end

"""
    observeStep!(L, previous, current; workspace = 1)

The cluster test between two accepted points, held by two solved evaluation
slots (developer notes §1, "Rank: the cluster dimension"): with
𝒬ⱼ the span of the bottom j Ritz vectors of the fields' span at each point
([`wallRitz`](@ref)) and O = C_prevᴴ(Ŷ_prevᴴŶ)C ([`slotCrossGram`](@ref)),
the cosine of the largest principal angle between the two 𝒬ⱼ is
σ_min(O[1:j, 1:j]), and the cluster dimension is the smallest j whose angle
is at most `rigidAngle`, or r + 1 > K when none is (r Ritz vectors): the
levels whose coupling by the step is comparable to their splitting. The test
depends on the steps by design: near an inner optimum every span is rigid
and it reads 1, so rank decisions belong at barrier reductions,
representative updates and crashes.

Across a representative update or a fold, `previous` may be the slot the
update found solved, which holds its fields at the quadratic before until it
is assembled again ([`updateRepresentative!`](@ref)), and `current` the new
quadratic solved in another slot: the test then measures the rotation that
the update made, at no cost in storage or solves. A slot that holds no
fields of the current sources, or a `current` slot that is not solved,
resets the test (0). With the model's `proactive = true`, a dimension above
K adds the memory's bottom Ritz direction outside the sources as a source,
with magnitude zero until `recentreWalls!(…; only = :new)`, and the other
shares shrink by P/(P + 1); the solved slots then return to `:assembled`, as
at a crash. Returns the dimension.
"""
function observeStep!(L::Lagrangian{T, RealT}, previous::Integer,
                      current::Integer;
                      workspace::Integer = 1)::Int where {T, RealT}
    bm = _barrier(L)
    sp, sc = _evalSlot(L, previous), _evalSlot(L, current)
    ws = _workspace(L, workspace)
    _sync!(bm, L)
    K = length(L.μ)
    if K == 0 || !_holdsFields(L, sp) || sc.stage !== :solved
        bm.dimension, bm.angles = 0, Float64[]
        return 0
    end
    tolerance = bm.options.dependenceTolerance
    # The previous slot's coefficients from the last call when it computed
    # them for the fields that slot still holds (not solved since, sources
    # unchanged), else afresh.
    last = bm.lastStep
    Cp = last !== nothing && last.slot == previous &&
         last.solves == sp.solves && last.changes == L.wallChanges ?
         last.coefficients :
         _wallRitz(L, sp, 1:K, tolerance, ws; residuals = false)[2]
    Cc = _wallRitz(L, sc, 1:K, tolerance, ws; residuals = false)[2]
    bm.lastStep = (slot = Int(current), solves = sc.solves,
                   changes = L.wallChanges, coefficients = Cc)
    O = multiply(Cp', multiply(slotCrossGram(L, previous, current), Cc))
    r = min(size(O)...)
    angles = [_largestAngle(O[1:j, 1:j]) for j in 1:r]
    d = something(findfirst(≤(bm.options.rigidAngle), angles), r + 1)
    bm.dimension, bm.angles = d, angles
    bm.options.proactive && d > K && K < size(L.Ŵ, 2) &&
        _proactiveRankUp!(bm, L, current, ws)
    return d
end

"""
    consolidateWalls!(L, evalSlot; pack = false, workspace = 1)

The merges, at a solved evaluation slot: [`truncateWalls!`](@ref), which
drops what is negligible; with `pack = true` then [`packWalls!`](@ref),
which superposes sources that no constraint couples; then
[`consolidateMemory!`](@ref) when the memory has used its reserve. The
program calls it between inner solves, before [`recentreWalls!`](@ref),
without packing: a pack takes a column from every solve, but it freezes its
constituents' weights and narrows the moment's factor, so packing is the
compaction that a full model tries ([`observeWall!`](@ref), which calls
this with `pack = true`; developer notes §1, "Two merges"). Returns a
named tuple of the reports: `truncation`, `packing` (`nothing` without it)
and `memory` (`nothing` when the memory was not consolidated).
"""
function consolidateWalls!(L::Lagrangian, evalSlot::Integer;
                           pack::Bool = false,
                           workspace::Integer = 1)::NamedTuple
    bm = _barrier(L)
    truncation = truncateWalls!(L, evalSlot; workspace)
    packing = pack ? packWalls!(L, evalSlot; workspace) : nothing
    options = bm.options
    memory = bm.columns > options.memoryCapacity - options.reserve ?
             consolidateMemory!(L, evalSlot; workspace) : nothing
    bm.addedSinceConsolidation = 0
    _withdrawAlert!(bm, L)
    return (; truncation, packing, memory)
end

"""
    consolidateMemory!(L, evalSlot; workspace = 1)

Compress the memory, keeping every source exactly (developer notes §10):

1. the span of the current unit sources and of the packs' constituents, in
   the memory's coordinates, is kept exactly (the aggregate);
2. the memory's part orthogonal to it, E⊥, goes through Rayleigh–Ritz with
   the evaluation slot's A_λ: panels of `panelColumns` columns are streamed
   to the device, multiplied there, and E⊥ᴴA_λE⊥ accumulated on the host;
3. the memory keeps the aggregate and the bottom Ritz directions of E⊥, up
   to `memoryCapacity − reserve` columns.

Directions are ranked by Ritz values (products) rather than energies
(solves), and Rayleigh–Ritz ranks the span's best directions rather than
stale vectors. It costs n_E − K products, only when the memory fills, and
needs the slot assembled. Returns a named tuple: the columns `kept` for the
aggregate, the Ritz values `ritz` of the directions kept outside it (a small
gap between them and the sources' largest Ritz value says the cluster
extends beyond K), and the `products`.
"""
function consolidateMemory!(L::Lagrangian{T}, evalSlot::Integer;
                            workspace::Integer = 1)::NamedTuple where {T}
    bm = _barrier(L)
    MT = eltype(bm.memory)
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _needStage(L, evalSlot, :assembled, "consolidateMemory!")
    _sync!(bm, L)
    options = bm.options
    nE = bm.columns
    keep, complement = _aggregateSplit(bm)
    rk, m = size(keep, 2), size(complement, 2)
    room = max(options.memoryCapacity - options.reserve - rk, 0)
    θ, U = m == 0 || room == 0 ? (Float64[], zeros(MT, m, 0)) :
                                 _complementRitz(bm, L, s, complement, ws)
    mkeep = min(length(θ), room)
    X = mkeep == 0 ? keep : hcat(keep, multiply(complement, U[:, 1:mkeep]))
    _transformMemory!(bm, X)
    bm.origins[1:rk] .= :source
    bm.origins[rk+1:rk+mkeep] .= :ritz
    bm.ritzValues[1:rk] .= NaN
    bm.ritzValues[rk+1:rk+mkeep] .= θ[1:mkeep]
    bm.outsideRitz = Float64.(θ[1:mkeep])
    return (; kept = rk, ritz = Float64.(θ[1:mkeep]),
            products = room == 0 ? 0 : m)
end

"""
    barrierReport(L)

The [`BarrierReport`](@ref) of the model: the counts and capacities, the
budget and share, the energies and the fields' singular values at the
current evaluation slot when it is solved, the last cluster dimension and its
angles, the indicators and the face count, Pataki's p for the current number
of active multipliers, the packs, the slack, the sources added since the last
consolidation, the memory's last bottom Ritz values outside the sources, the
times the model grew and the sources it replaced when full, and the
diagnosis.
"""
function barrierReport(L::Lagrangian{T, RealT}
                       )::BarrierReport where {T, RealT}
    bm = _barrier(L)
    _sync!(bm, L)
    K = length(L.μ)
    s = L.evalSlots[L.current]
    energies, σ = Float64[], Float64[]
    if K > 0 && s.stage === :solved
        G, M, _ = _wallGrams(L, s)
        energies = Float64.(L.μ .^ 2 .* [_unitEnergy(G, k; check = false)
                                         for k in 1:K])
        σ = _singularValues(L.μ .* M .* transpose(L.μ))
    end
    conditioning = isempty(σ) || iszero(σ[end]) ? NaN : σ[1] / σ[end]
    m = count(activeMultipliers(L))
    return BarrierReport(
        K, size(L.Ŵ, 2), bm.columns, bm.options.memoryCapacity,
        Float64(bm.budget), Float64(_share(bm)), energies, σ, conditioning,
        bm.dimension, copy(bm.angles), copy(bm.ritzIndicators),
        copy(bm.singularIndicators), bm.faceCount,
        _patakiRank(m, T <: Complex), [st.packSize for st in bm.states],
        bm.slack, bm.addedSinceConsolidation, copy(bm.outsideRitz),
        bm.growths, bm.replacements, _diagnosis(bm, L))
end

# =============================================================================
# Helpers
# =============================================================================

# The model's update from a wall direction (observeWall!, checked): a full
# model's room (its compaction try, growth, the alert and onFull), the
# memory, the blind spots, the rank-up with the shares.
function _observeWall!(bm::BarrierModel, L::Lagrangian{T, RealT},
                       evalSlot::Integer, direction::AbstractVector,
                       workspace::Integer)::NamedTuple where {T, RealT}
    s = L.evalSlots[evalSlot]
    ws = _workspace(L, workspace)
    _sync!(bm, L)
    # The shares at entry, R⋆/P₀, before any source is removed.
    P₀ = sum(st -> st.packSize, bm.states; init = 0)
    size(L.Ŵ, 2) >= 1 || throw(ArgumentError(
        "the Lagrangian holds no wall sources (wallCapacity = 0)"))
    v = _hostUnit(bm, L, direction)
    deviceDirection = copy(_movedTo(L.Ŵ, direction))
    bm.comparable = false
    consolidated, replaced, grown = nothing, 0, 0
    # The decisions that read fields are made inside the wall only.
    inside = s.stage === :solved && s.definiteness !== :violated
    full()::Bool = length(L.μ) >= size(L.Ŵ, 2)
    _withdrawAlert!(bm, L)
    if full()
        # The compaction try, where fields can be read; then growth, where
        # the options allow it; then onFull.
        inside && (consolidated = consolidateWalls!(L, evalSlot; pack = true,
                                                    workspace))
        full() && (grown = _growWhenFull!(
            bm, L, "a wall direction found the $(size(L.Ŵ, 2)) wall " *
                   "sources at capacity" *
                   (inside ? ", and its compaction made no room" : "")))
    end
    if full()
        capacity = size(L.Ŵ, 2)
        bm.options.onFull === :error && throw(ArgumentError(
            "a wall direction found the $capacity wall sources at " *
            "capacity, and neither compaction nor growth made room " *
            "(onFull = :error); grow the model (growWalls!, or the option " *
            "growthLimit)"))
        inside || throw(ArgumentError(
            "at capacity the weakest source is chosen at a solved slot " *
            "inside the wall; evaluation slot $evalSlot is " *
            (s.stage === :solved ? "past it (:violated)" :
                                   "at stage :$(s.stage)")))
        replaced = _weakestSource(bm, L, s, evalSlot, ws)
        _alertFull!(bm, L, "a wall direction found the $capacity wall " *
                           "sources at capacity",
                    "the weakest source is replaced, an unsafe drop")
        _removeSource!(bm, L, replaced)
        bm.replacements += 1
    end
    # The memory consolidated first when only the reserve is left and the
    # direction must be appended (a direction in its span costs no product).
    # When the sources and the packs' constituents alone leave no room, the
    # model grows where it may, and else packs are frozen.
    outside = norm(last(_gramSchmidt(view(bm.memory, :, 1:bm.columns), v))) >
              bm.options.memoryTolerance
    frozen = 0
    room()::Int = bm.options.memoryCapacity - bm.options.reserve
    if outside && bm.columns >= room()
        if size(_aggregateBasis(bm), 2) > room()
            target = _growthTarget(bm, L)
            target !== nothing &&
                _grownMemoryCapacity(bm, L, target, nothing) >
                bm.options.memoryCapacity &&
                (grown = _growWhenFull!(
                    bm, L, "a wall direction found the memory full of the " *
                           "sources and the packs' constituents " *
                           "($(bm.options.memoryCapacity) columns)"))
        end
        if size(_aggregateBasis(bm), 2) > room()
            columns = bm.options.memoryCapacity
            bm.options.onFull === :error && throw(ArgumentError(
                "a wall direction found the memory full of the sources and " *
                "the packs' constituents ($columns columns), and growth " *
                "made no room (onFull = :error)"))
            _alertFull!(bm, L, "a wall direction found the memory full of " *
                               "the sources and the packs' constituents " *
                               "($columns columns)",
                        "packs are frozen, their constituents forgotten")
            frozen = _freezePacks!(bm, room())
        end
        bm.columns >= room() && consolidateMemory!(L, evalSlot; workspace)
    end
    coordinates, appended = _absorb!(bm, v, :crash)
    dissolved = _dissolveBlindSpots!(bm, L, coordinates)
    # The rank-up: the new source's share is set at the next re-centring,
    # once its field is solved, and every other share goes to R⋆/P.
    _addSource!(bm, L, deviceDirection, coordinates)
    _rescaleShares!(bm, L, P₀)
    bm.addedSinceConsolidation += 1
    return (; appended, replaced, grown, dissolved, frozen, consolidated)
end

# The capacity of the sources that a full model would grow to by itself:
# the current one doubled, up to growthLimit and to n − reserve (the memory
# holds at most n directions, n less the equalities' number where the
# objective is held to some: `_directionCount`); its memory grows in proportion
# (`_grownMemoryCapacity`). `nothing` when the options allow no growth.
function _growthTarget(bm::BarrierModel,
                       L::Lagrangian)::Union{Nothing, Int}
    options = bm.options
    n, capacity = _directionCount(L.objective), size(L.Ŵ, 2)
    limit = min(options.growthLimit, n - options.reserve)
    limit > capacity || return nothing
    return min(limit, max(2 * capacity, capacity + 1))
end

# A full model grown by itself, where its options allow (`_growthTarget`,
# growWalls! with the memory in proportion), with a note in the log that
# says what was `found` full. Returns the new wallCapacity, or 0 when the
# model may not grow.
function _growWhenFull!(bm::BarrierModel, L::Lagrangian,
                        found::String)::Int
    capacity = _growthTarget(bm, L)
    capacity === nothing && return 0
    growWalls!(L, capacity)
    bm.growths += 1
    @info "BarrierModel: $found; grown to wallCapacity = $capacity " *
          "(memory: $(bm.options.memoryCapacity) columns), of at most " *
          "growthLimit = $(bm.options.growthLimit)."
    return capacity
end

# The memory's capacity that growWalls! grows a model's memory to, for the
# sources' new capacity: the one asked for, or by default the current one
# in proportion to the sources', at least the reserve above them and at
# most n; checked.
function _grownMemoryCapacity(bm::BarrierModel, L::Lagrangian,
                              wallCapacity::Integer,
                              memoryCapacity::Union{Nothing, Integer})::Int
    options = bm.options
    n, capacity = _directionCount(L.objective), size(L.Ŵ, 2)
    current, reserve = options.memoryCapacity, options.reserve
    memory = memoryCapacity !== nothing ? Int(memoryCapacity) :
             min(n, max(wallCapacity + reserve, capacity == 0 ? current :
                        cld(current * wallCapacity, capacity)))
    memory >= current || throw(ArgumentError(
        "memoryCapacity = $memory is below the current capacity, " *
        "$current: the memory only grows"))
    memory <= n || throw(ArgumentError(
        "memoryCapacity = $memory exceeds n = $n"))
    memory >= wallCapacity + reserve || throw(ArgumentError(
        "memoryCapacity = $memory has no room for wallCapacity = " *
        "$wallCapacity sources and a reserve of $reserve (the memory " *
        "holds at most n = $n directions)"))
    return memory
end

# The memory grown to `memoryCapacity` columns (growWalls!): its directions,
# the sources' coordinates and the packs' constituents kept, with zero rows
# for the new columns, and the options, resolved and as given, at the new
# capacity. The alert that the model is full is withdrawn.
function _growMemory!(bm::BarrierModel{MT},
                      memoryCapacity::Integer)::Nothing where {MT}
    bm.warned = false
    current = bm.options.memoryCapacity
    memoryCapacity > current || return nothing
    added = memoryCapacity - current
    memory = zeros(MT, size(bm.memory, 1), memoryCapacity)
    view(memory, :, 1:current) .= bm.memory
    bm.memory = memory
    bm.origins = vcat(bm.origins, fill(:none, added))
    bm.ritzValues = vcat(bm.ritzValues, fill(NaN, added))
    rows(C::AbstractMatrix)::Matrix{MT} =
        vcat(C, zeros(MT, added, size(C, 2)))
    bm.coordinates = rows(bm.coordinates)
    bm.states = [_WallState(st.packSize, rows(st.constituents), st.fresh)
                 for st in bm.states]
    bm.options = _withFields(bm.options; memoryCapacity)
    bm.configuration = _withFields(bm.configuration; memoryCapacity)
    return nothing
end

# A copy of an options struct with the named fields replaced.
function _withFields(options::O; changes...)::O where {O}
    return O((get(changes, name, getfield(options, name))
              for name in fieldnames(O))...)
end

# The weight of a unit direction that the barrier sees, from the memory: its
# weight in the span of the sources and of the packs' constituents,
# ‖QᴴEᴴv‖² with Q an orthonormal basis of their coordinates, less the packs'
# blind weights (`_blindWeight`).
function _coverage(bm::BarrierModel{MT}, L::Lagrangian,
                   direction::AbstractVector)::Float64 where {MT}
    _sync!(bm, L)
    nE = bm.columns
    (nE == 0 || isempty(bm.states)) && return 0.0
    v = _hostUnit(bm, L, direction)
    x = zeros(MT, bm.options.memoryCapacity)
    x[1:nE] .= multiply(view(bm.memory, :, 1:nE)', v)
    Q = _aggregateBasis(bm)
    size(Q, 2) == 0 && return 0.0
    seen = Float64(sum(abs2, multiply(Q', x[1:nE])))
    blind = sum(k -> _blindWeight(bm, k, x), eachindex(bm.states);
                init = 0.0)
    return max(seen - blind, 0.0)
end

# The blind weight of a unit direction, with the coordinates x in the
# memory, for source k: for a pack that keeps its constituents, the
# direction's weight in their span times the part of their sight of it that
# the pack lacks, 1 − |ĉᴴx|²/Σⱼaⱼ²|ĉⱼᴴx|² (at least 0), with ĉ = Σⱼaⱼĉⱼ the
# pack's direction on its constituents' (`_packWeights`). The barrier sees a
# wall direction v through the pack w = Σⱼwⱼ with the strength |wᴴv|², where
# its constituents apart would with Σⱼ|wⱼᴴv|² (developer notes §1, "Two
# merges"). 0 for a single source and for a frozen pack.
function _blindWeight(bm::BarrierModel, k::Integer,
                      x::AbstractVector)::Float64
    state = bm.states[k]
    C = state.constituents
    (state.packSize > 1 && size(C, 2) > 0) || return 0.0
    basis = _orthonormalBasis(C, bm.options.memoryTolerance)
    inSpan = Float64(sum(abs2, multiply(basis', x)))
    inSpan > 0 || return 0.0
    pack = bm.coordinates[:, k]
    apart = sum(abs2, _packWeights(C, pack) .* multiply(C', x))
    apart > 0 || return 0.0
    together = abs2(dot(pack, x))
    return inSpan * max(1 - Float64(together / apart), 0.0)
end

# The coefficients a of a pack's direction on its constituents' unit
# directions, ĉ = Σⱼaⱼĉⱼ (aⱼ = μⱼ/‖Σⱼμⱼŵⱼ‖ at packing), from the normal
# equations in the memory's coordinates; the Gram's eigenvalues below √ε
# times its largest, of dependent constituents, are left out.
function _packWeights(C::AbstractMatrix{MT},
                      pack::AbstractVector)::Vector{MT} where {MT}
    gram = multiply(C', C)
    λ, V = hermitianEigen((gram .+ gram') ./ 2)
    floor = sqrt(eps(real(MT))) * maximum(real, λ)
    inverse = [real(l) > floor ? inv(real(l)) : zero(real(MT)) for l in λ]
    return multiply(V, inverse .* multiply(V', multiply(C', pack)))
end

# Whether the new sources' shares can be set at a solved slot: their unit
# energies there finite and positive (a slot at the wall may give neither).
function _sharesSettable(bm::BarrierModel, L::Lagrangian,
                         evalSlot::Integer)::Bool
    s = L.evalSlots[evalSlot]
    (s.stage === :solved && s.definiteness !== :violated) || return false
    G, _, _ = _wallGrams(L, s)
    return all(k -> !bm.states[k].fresh ||
                    (isfinite(real(G[k, k])) && real(G[k, k]) > 0),
               eachindex(bm.states))
end

# The Lagrangian's barrier model, or the error that says how to give one.
function _barrier(L::Lagrangian)::BarrierModel
    L.barrier === nothing && throw(ArgumentError(
        "the Lagrangian has no barrier model: give it one with " *
        "Lagrangian(…; barrier = BarrierOptions(…)) or setBarrier!"))
    return L.barrier
end

# The model's options as given, at the budget it has reached, for a
# Lagrangian that carries it (embed); nothing without a model.
function _carriedBarrier(L::Lagrangian)::Union{Nothing, BarrierOptions}
    bm = L.barrier
    bm === nothing && return nothing
    return _withFields(bm.configuration::BarrierOptions; budget = bm.budget)
end

# r = R⋆/Σₖpₖ, the share of one constituent (R⋆ without sources).
function _share(bm::BarrierModel{MT, RealT})::RealT where {MT, RealT}
    P = sum(st -> st.packSize, bm.states; init = 0)
    return P == 0 ? bm.budget : bm.budget / P
end

# Every share from R⋆/P₀ to R⋆/P, P = Σₖpₖ now (a rank-up, after any source
# it replaced): the magnitudes scaled by √(P₀/P), the fresh sources' zero.
# The energy sums to R⋆ again once their shares are set (recentreWalls!).
function _rescaleShares!(bm::BarrierModel, L::Lagrangian{T, RealT},
                         P₀::Integer)::Nothing where {T, RealT}
    P = sum(st -> st.packSize, bm.states; init = 0)
    P₀ > 0 && P != P₀ && setWallMagnitudes!(L, sqrt(RealT(P₀) / P) .* L.μ)
    return nothing
end

# Source k's unit energy ŵₖᴴŷₖ from the Gram G, checked positive.
function _unitEnergy(G::AbstractMatrix, k::Integer; check::Bool = true)::Real
    ε = real(G[k, k])
    check && !(ε > 0) && throw(ArgumentError(
        "wall source $k has unit energy ŵᴴA_λ⁻¹ŵ = $ε ≤ 0: A_λ is not " *
        "positive definite on its field"))
    return ε
end

(_noConstituents(bm::BarrierModel{MT})::Matrix{MT}) where {MT} =
    zeros(MT, bm.options.memoryCapacity, 0)

# The coordinates of the unit directions source k stands for: a pack's
# constituents, or its own (an unpacked source, or a frozen pack).
function _constituentsOf(bm::BarrierModel, k::Integer)::AbstractMatrix
    state = bm.states[k]
    return size(state.constituents, 2) > 0 ? state.constituents :
                                             bm.coordinates[:, k:k]
end

# The ascending singular values of fields with the Gram YᴴY.
function _singularValues(gram::AbstractMatrix)::Vector{Float64}
    isempty(gram) && return Float64[]
    λ, _ = hermitianEigen((gram .+ gram') ./ 2)
    return Float64.(sqrt.(max.(real.(λ), 0)))
end

# The largest principal angle, in degrees, between two spans whose
# orthonormal bases have the overlaps O: its cosine is σ_min(O).
function _largestAngle(O::AbstractMatrix)::Float64
    λ, _ = hermitianEigen(multiply(O', O))
    return Float64(acosd(clamp(sqrt(max(real(first(λ)), 0)), 0, 1)))
end

# Barvinok and Pataki: the largest p with p(p + 1)/2 ≤ m + 1, or p² ≤ m + 1
# for complex data, m the active multipliers (the homogenizing constraint
# adds one).
function _patakiRank(m::Integer, complex::Bool)::Int
    p = 0
    while (complex ? (p + 1)^2 : (p + 1) * (p + 2) ÷ 2) <= m + 1
        p += 1
    end
    return p
end

function _diagnosis(bm::BarrierModel, L::Lagrangian)::Symbol
    K, d = length(L.μ), bm.dimension
    options = bm.options
    redundant = 0 < d < K && (bm.lastTail > 0 || bm.lastPackable > 0)
    genuine = K > 0 && d >= K && bm.faceCount >= K
    full = bm.columns >= options.memoryCapacity - options.reserve ||
           K >= size(L.Ŵ, 2)
    redundant && return :redundant
    genuine && return :genuineRank
    full && return :memoryFull
    return :ok
end

# The alert that the model is full is withdrawn once K is below the
# capacity again, so that the next time it is full it alerts again.
function _withdrawAlert!(bm::BarrierModel, L::Lagrangian)::Nothing
    length(L.μ) < size(L.Ŵ, 2) && (bm.warned = false)
    return nothing
end

# The alert that the model is full: neither its compaction try nor growth
# made room, so it is too small for this wall, and what it does instead
# (`action`) loses something. Given once, until the alert is withdrawn
# (`_withdrawAlert!`, or the model grown). It says how to grow the model.
function _alertFull!(bm::BarrierModel, L::Lagrangian, found::String,
                     action::String)::Nothing
    bm.warned && return nothing
    bm.warned = true
    options = bm.options
    n, capacity = _directionCount(L.objective), size(L.Ŵ, 2)
    limit = n - options.reserve
    advice = capacity >= limit ?
        "It cannot grow: wallCapacity is at most n − reserve = $limit." :
        "Grow the model: growWalls!(L, wallCapacity) for more than its " *
        "$capacity sources (memory: $(options.memoryCapacity) columns), " *
        "or the option growthLimit to let it grow by itself" *
        (options.growthLimit > 0 ?
         " (growthLimit = $(options.growthLimit) is reached)." : ".")
    diagnosis = _diagnosis(bm, L)
    m = count(activeMultipliers(L))
    T = eltype(L.Ŵ)
    @warn "BarrierModel: $found, and neither compaction nor growth made " *
          "room; $action. $advice Diagnosis :$diagnosis; Barvinok–Pataki's " *
          "p = $(_patakiRank(m, T <: Complex)) for $m active multipliers " *
          "(a diagnostic, never a cap)."
    return nothing
end

# A device or host vector as a unit vector on the host, in the memory's
# type. With equalities a wall direction is its part on S's directions
# (`_onDirections`), which must be more than rounding left of it: above
# memoryTolerance of its length.
function _hostUnit(bm::BarrierModel{MT}, L::Lagrangian,
                   v::AbstractVector)::Vector{MT} where {MT}
    part = _onDirections(L, v)
    host = MT.(_onHost(part))
    ρ = norm(host)
    (isfinite(ρ) && ρ > 0) || throw(ArgumentError(
        "a wall direction is nonzero and finite"))
    part === v || ρ > bm.options.memoryTolerance * norm(MT.(_onHost(v))) ||
        throw(ArgumentError(
            "the wall direction has no part on the directions of S, " *
            "where the objective's equalities hold"))
    return host ./ ρ
end

# Classical Gram–Schmidt twice of v against the orthonormal columns of Q:
# returns (h, r) with v = Qh + r and r ⊥ Q to working precision.
function _gramSchmidt(Q::AbstractMatrix, v::AbstractVector)::Tuple
    size(Q, 2) == 0 && return zeros(eltype(v), 0), copy(v)
    h = multiply(Q', v)
    r = v .- multiply(Q, h)
    h₂ = multiply(Q', r)
    r .-= multiply(Q, h₂)
    return h .+ h₂, r
end

# Take a unit vector v into the memory: its coordinates (capacity rows), and
# whether its part outside the memory was appended as a new column (it is
# when that part exceeds memoryTolerance). Throws when it must be appended
# and the memory is full.
function _absorb!(bm::BarrierModel{MT}, v::AbstractVector,
                  origin::Symbol)::Tuple where {MT}
    options = bm.options
    nE = bm.columns
    h, r = _gramSchmidt(view(bm.memory, :, 1:nE), v)
    ρ = norm(r)
    coordinates = zeros(MT, options.memoryCapacity)
    coordinates[1:nE] .= h
    ρ <= options.memoryTolerance && return coordinates, false
    nE < options.memoryCapacity || throw(ArgumentError(
        "the barrier model's memory is full ($nE columns) and the direction " *
        "lies outside it; consolidate it (consolidateMemory!) or raise " *
        "memoryCapacity"))
    view(bm.memory, :, nE + 1) .= r ./ ρ
    coordinates[nE + 1] = ρ
    bm.columns = nE + 1
    bm.origins[nE + 1] = origin
    bm.ritzValues[nE + 1] = NaN
    return coordinates, true
end

# The Lagrangian's current sources into a memory: each absorbed, as single
# sources with their shares set. The memory is reset to them first when
# `reset` (or when they do not fit beside its columns).
function _adoptSources!(bm::BarrierModel{MT}, L::Lagrangian;
                        reset::Bool = false)::Nothing where {MT}
    K = length(L.μ)
    host = K == 0 ? zeros(MT, L.objective.n, 0) :
                    MT.(_onHost(view(L.Ŵ, :, 1:K)))
    reset && (bm.columns = 0)
    coordinates = zeros(MT, bm.options.memoryCapacity, K)
    try
        for k in 1:K
            coordinates[:, k] .= first(_absorb!(bm, view(host, :, k) ./
                                                    norm(view(host, :, k)),
                                                :source))
        end
    catch err
        (err isa ArgumentError && !reset) || rethrow()
        return _adoptSources!(bm, L; reset = true)
    end
    bm.coordinates = coordinates
    bm.states = [_WallState(1, _noConstituents(bm), false) for _ in 1:K]
    bm.changes = L.wallChanges
    return nothing
end

# Changes made to the sources without the model: adopt them again, as single
# sources, and drop what compared them with earlier ones.
function _sync!(bm::BarrierModel, L::Lagrangian)::Nothing
    bm.changes == L.wallChanges && return nothing
    _adoptSources!(bm, L)
    bm.comparable = false
    bm.dimension, bm.angles = 0, Float64[]
    return nothing
end

# A recombination of the unit sources (walls.jl) with the model's
# coordinates transformed alike, C ← C Ĉ diag(ν)⁻¹, and the new sources'
# states. Returns ν.
function _recombineModel!(bm::BarrierModel{MT}, L::Lagrangian,
                          C::AbstractMatrix, factors::AbstractVector,
                          states::AbstractVector,
                          workspace::Workspace)::Vector where {MT}
    ν = _recombineSources!(L, C, factors, workspace,
                           bm.options.dependenceTolerance,
                           bm.options.refineFactor)
    bm.coordinates = multiply(bm.coordinates,
                              MT.(C) ./ transpose(MT.(ν)))
    bm.states = collect(states)
    bm.changes = L.wallChanges
    return ν
end

function _removeSource!(bm::BarrierModel, L::Lagrangian, k::Integer)::Nothing
    removeWallSource!(L, k)
    bm.coordinates = bm.coordinates[:, setdiff(axes(bm.coordinates, 2), k)]
    deleteat!(bm.states, k)
    bm.changes = L.wallChanges
    return nothing
end

# A new source along a device direction, with magnitude zero (its share is
# set once its field is solved), and its coordinates in the memory.
function _addSource!(bm::BarrierModel, L::Lagrangian, direction::AbstractVector,
                     coordinates::AbstractVector)::Nothing
    addWallSource!(L, direction; μ = 0)
    bm.coordinates = hcat(bm.coordinates, coordinates)
    push!(bm.states, _WallState(1, _noConstituents(bm), true))
    bm.changes = L.wallChanges
    return nothing
end

# Dissolve the packs whose blind spot a crash direction is (its coordinates
# x, a unit vector): a blind weight of at least blindSpotFraction
# (`_blindWeight`). The constituents return as fresh sources, room
# permitting (one column is kept for the direction itself). Returns the
# number dissolved.
function _dissolveBlindSpots!(bm::BarrierModel{MT}, L::Lagrangian,
                              x::AbstractVector)::Int where {MT}
    dissolved = 0
    for k in reverse(eachindex(bm.states))
        state = bm.states[k]
        state.packSize > 1 || continue
        _blindWeight(bm, k, x) >= bm.options.blindSpotFraction || continue
        length(L.μ) - 1 + size(state.constituents, 2) + 1 <=
            size(L.Ŵ, 2) || continue
        constituents = state.constituents
        _removeSource!(bm, L, k)
        for j in axes(constituents, 2)
            c = constituents[:, j] ./ norm(view(constituents, :, j))
            direction = multiply(view(bm.memory, :, 1:bm.columns),
                                 c[1:bm.columns])
            _addSource!(bm, L, _onDeviceOf(L.Ŵ, eltype(L.Ŵ).(direction)), c)
        end
        dissolved += 1
    end
    return dissolved
end

# An orthonormal basis of the span of the columns of X (coordinates), by
# classical Gram–Schmidt twice, dropping columns whose part outside the
# span so far is at most tolerance times their norm.
function _orthonormalBasis(X::AbstractMatrix{TX},
                           tolerance::Real)::Matrix{TX} where {TX}
    Q = zeros(TX, size(X, 1), 0)
    for j in axes(X, 2)
        x = X[:, j]
        length_ = norm(x)
        length_ > 0 || continue
        _, r = _gramSchmidt(Q, x)
        ρ = norm(r)
        ρ > tolerance * length_ && (Q = hcat(Q, r ./ ρ))
    end
    return Q
end

# The aggregate: an orthonormal basis, in the memory's coordinates
# (n_E × rk), of the span of the sources and of the packs' constituents.
function _aggregateBasis(bm::BarrierModel)::Matrix
    nE = bm.columns
    columns = hcat(bm.coordinates[1:nE, :],
                   [st.constituents[1:nE, :] for st in bm.states
                    if st.packSize > 1]...)
    return _orthonormalBasis(columns, bm.options.memoryTolerance)
end

# Forget the constituents of packs, largest first, until the aggregate's
# rank is at most `limit`: a frozen pack keeps its share and its direction,
# but can no longer be dissolved. Returns the number frozen.
function _freezePacks!(bm::BarrierModel, limit::Integer)::Int
    frozen = 0
    while size(_aggregateBasis(bm), 2) > limit
        sizes = [size(st.constituents, 2) for st in bm.states]
        maximum(sizes; init = 0) > 0 || break
        k = argmax(sizes)
        state = bm.states[k]
        bm.states[k] = _WallState(state.packSize, _noConstituents(bm),
                                  state.fresh)
        frozen += 1
    end
    return frozen
end

# The memory's coordinates split into the aggregate, an orthonormal basis
# (n_E × rk) of the span of the sources and of the packs' constituents, and
# an orthonormal basis of its complement (n_E × (n_E − rk)), the
# eigenvectors of I − QQᴴ with eigenvalue 1.
function _aggregateSplit(bm::BarrierModel{MT})::Tuple where {MT}
    nE = bm.columns
    keep = _aggregateBasis(bm)
    nE == 0 && return keep, zeros(MT, 0, 0)
    size(keep, 2) == 0 && return keep, Matrix{MT}(I, nE, nE)
    projector = Matrix{MT}(I, nE, nE) .- multiply(keep, keep')
    λ, V = hermitianEigen((projector .+ projector') ./ 2)
    complement = V[:, findall(>(1 // 2), real.(λ))]
    return keep, complement
end

# Rayleigh–Ritz of A_λ (the slot's quadratic) on E⊥ = E·complement, in
# panels (`_memoryPanels`): each product is brought back, and E⊥ᴴA_λE⊥
# accumulated on the host. Returns the Ritz values (ascending) and the
# eigenvectors in the complement's coordinates.
function _complementRitz(bm::BarrierModel{MT}, L::Lagrangian{T},
                         s::_EvalSlot, complement::AbstractMatrix,
                         workspace::Workspace)::Tuple where {MT, T}
    nE, m = bm.columns, size(complement, 2)
    E = view(bm.memory, :, 1:nE)
    H = zeros(MT, m, m)
    _memoryPanels(bm, L, s, complement, workspace) do columns, _, product
        H[:, columns] .= multiply(complement',
                                  multiply(E', MT.(_onHost(product))))
    end
    θ, U = hermitianEigen((H .+ H') ./ 2)
    return Float64.(real.(θ)), U
end

# A_λ (the slot's quadratic) applied to the memory's directions EX, or to
# the memory's own columns (X = nothing), in panels of `panelColumns`
# columns: each panel is formed on the host, moved to the device in the
# Lagrangian's element type and multiplied there, and `visit` is called with
# the panel's columns, the panel and its product (both on the device, the
# product in storage the next panel reuses).
function _memoryPanels(visit, bm::BarrierModel, L::Lagrangian{T},
                       s::_EvalSlot, X::Union{Nothing, AbstractMatrix},
                       workspace::Workspace)::Nothing where {T}
    nE = bm.columns
    E = view(bm.memory, :, 1:nE)
    m = X === nothing ? nE : size(X, 2)
    for first in 1:bm.options.panelColumns:m
        columns = first:min(first + bm.options.panelColumns - 1, m)
        # host, n × p
        panel = X === nothing ? E[:, columns] : multiply(E, X[:, columns])
        device = _onDeviceOf(L.Ŵ, T.(panel))
        product = workspaceArray(workspace, (:barrier, :panel), L.Ŵ, T,
                                 size(device)...)
        applyA!(product, s.quadratic, device)
        visit(columns, device, product)
    end
    return nothing
end

# The Grams the refresh's trial space takes from the memory E, by n_E
# products in panels: H = EᴴA_λE (on the host, in the memory's type) and,
# with `fields`, EᴴŴ = EᴴA_λŶ and EᴴŶ for the slot's fields (n_E × K, formed
# on the device in the Lagrangian's type; zero without them).
function _memoryGrams(bm::BarrierModel{MT}, L::Lagrangian{T}, s::_EvalSlot,
                      workspace::Workspace;
                      fields::Bool)::Tuple where {MT, T}
    nE, K = bm.columns, length(L.μ)
    E = view(bm.memory, :, 1:nE)
    Ŵ, Ŷ = view(L.Ŵ, :, 1:K), view(s.Ŷ, :, 1:K)
    H, EW, EY = zeros(MT, nE, nE), zeros(T, nE, K), zeros(T, nE, K)
    _memoryPanels(bm, L, s, nothing, workspace) do columns, panel, product
        H[:, columns] .= multiply(E', MT.(_onHost(product)))
        fields || return
        EW[columns, :] .= Array(multiply(panel', Ŵ))
        EY[columns, :] .= Array(multiply(panel', Ŷ))
    end
    return H, EW, EY
end

# The Ritz pairs of A_λ on the refresh's trial space, from its Grams: the
# eigenpairs of H = EᴴA_λE for the memory alone (E is orthonormal), or with
# `fields` the pencil of the basis [E, Ŷ], whose Grams are
#
#     [H  EᴴŴ; ŴᴴE  G]   and   [I  EᴴŶ; ŶᴴE  M],
#
# since A_λŶ = Ŵ (G = ŴᴴŶ, M = ŶᴴŶ). Its directions below the dependence
# tolerance are dropped, and those below memoryTolerance², the Gram's scale
# of a part outside the memory of at most memoryTolerance: a field the
# memory holds to its precision adds nothing. Returns (θ ascending, the
# coefficients on E, or on [E, Ŷ]). On the host, in the wider of the two
# types.
function _trialRitz(bm::BarrierModel{MT}, H::AbstractMatrix,
                    EW::AbstractMatrix{T}, EY::AbstractMatrix{T},
                    G::AbstractMatrix, M::AbstractMatrix,
                    fields::Bool)::Tuple where {MT, T}
    PT = promote_type(MT, T)
    nE = size(H, 1)
    hermitian(X) = (X .+ X') ./ 2
    Hp = Matrix{PT}(hermitian(H))
    if !fields
        θ, U = hermitianEigen(Hp)
        return real.(θ), U
    end
    Gp = hermitian([Hp PT.(EW); PT.(EW)' PT.(G)])
    Mp = hermitian([Matrix{PT}(I, nE, nE) PT.(EY); PT.(EY)' PT.(M)])
    tolerance = max(bm.options.dependenceTolerance,
                    bm.options.memoryTolerance^2)
    θ, C, _ = _ritzPencil(Gp, Mp, tolerance)
    return θ, C
end

# The trial space's vectors Q = E c_E + Ŷ c_Y on the device, for the
# coefficients C on [E, Ŷ] (n_E + K rows), or on E alone (n_E rows): the
# memory's part is formed on the host in the memory's type and moved, the
# fields' on the device.
function _trialVectors!(Q::AbstractMatrix, bm::BarrierModel{MT},
                        L::Lagrangian{T}, Ŷ::AbstractMatrix,
                        C::AbstractMatrix)::AbstractMatrix where {MT, T}
    nE = bm.columns
    E = view(bm.memory, :, 1:nE)
    Q .= _onDeviceOf(L.Ŵ, T.(multiply(E, Matrix{MT}(C[1:nE, :]))))
    size(C, 1) > nE &&
        (Q .+= multiply(Ŷ, _onDeviceOf(L.Ŵ, Matrix{T}(C[nE+1:end, :]))))
    return Q
end

# The largest principal angle, in degrees, between the spans of two sets of
# columns X₁ and X₂, from their Grams X₁ᴴX₁, X₂ᴴX₂ and X₁ᴴX₂: each set
# orthonormalized on its numerical range (`_gramRange`), and the smaller
# span measured against the larger.
function _spanAngle(gram₁::AbstractMatrix, gram₂::AbstractMatrix,
                    cross::AbstractMatrix, tolerance::Real)::Float64
    scale₁, B₁ = _gramRange(gram₁, tolerance)
    scale₂, B₂ = _gramRange(gram₂, tolerance)
    O = multiply((scale₁ .* B₁)', multiply(cross, scale₂ .* B₂))
    isempty(O) && return 0.0
    return _largestAngle(size(O, 2) <= size(O, 1) ? O : Matrix(O'))
end

# The memory transformed in place, E[:, 1:n_E′] ← E[:, 1:n_E] X (X with
# orthonormal columns), row block by row block (`_MEMORY_ROW_BLOCK` rows,
# each multiplied in place of a copy into one buffer that every block
# reuses), and every coordinate with it, C ← XᴴC.
function _transformMemory!(bm::BarrierModel{MT},
                           X::AbstractMatrix{MT})::Nothing where {MT}
    nE, nE′ = bm.columns, size(X, 2)
    capacity, n = bm.options.memoryCapacity, size(bm.memory, 1)
    block = _MEMORY_ROW_BLOCK
    buffer = Matrix{MT}(undef, min(block, n), nE′)
    for first in 1:block:n
        rows = first:min(first + block - 1, n)
        if nE′ > 0
            product = view(buffer, 1:length(rows), :)
            multiply!(product, view(bm.memory, rows, 1:nE), X)
            view(bm.memory, rows, 1:nE′) .= product
        end
        view(bm.memory, rows, nE′+1:capacity) .= 0
    end
    transform(C) = vcat(nE′ == 0 || size(C, 2) == 0 ?
                        zeros(MT, nE′, size(C, 2)) :
                        multiply(X', C[1:nE, :]),
                        zeros(MT, capacity - nE′, size(C, 2)))
    bm.coordinates = transform(bm.coordinates)
    bm.states = [st.packSize > 1 ?
                 _WallState(st.packSize, transform(st.constituents),
                            st.fresh) : st
                 for st in bm.states]
    bm.columns = nE′
    bm.origins[nE′+1:end] .= :none
    bm.ritzValues[nE′+1:end] .= NaN
    return nothing
end

# The bottom Ritz direction of the memory outside the sources, as a new
# source (the proactive rank-up), when the memory has such directions.
function _proactiveRankUp!(bm::BarrierModel, L::Lagrangian{T},
                           evalSlot::Integer,
                           workspace::Workspace)::Nothing where {T}
    s = L.evalSlots[evalSlot]
    _, complement = _aggregateSplit(bm)
    size(complement, 2) == 0 && return nothing
    θ, U = _complementRitz(bm, L, s, complement, workspace)
    coordinates = zeros(eltype(bm.memory), bm.options.memoryCapacity)
    coordinates[1:bm.columns] .= multiply(complement, U[:, 1])
    direction = multiply(view(bm.memory, :, 1:bm.columns),
                         coordinates[1:bm.columns])
    P₀ = sum(st -> st.packSize, bm.states; init = 0)
    _addSource!(bm, L, _onDeviceOf(L.Ŵ, T.(direction)), coordinates)
    _rescaleShares!(bm, L, P₀)
    bm.addedSinceConsolidation += 1
    return nothing
end

# The source whose removal moves the least, relative to the tolerances: the
# smallest max(errors/ε_feas, |gap|/(ε_gap|D|), energy/(ε_gap|D|)) of the
# deflation report without rotation.
function _weakestSource(bm::BarrierModel, L::Lagrangian, s::_EvalSlot,
                        evalSlot::Integer, workspace::Workspace)::Int
    report = _deflationReport(bm, L, s, evalSlot, false, workspace)
    isempty(report.sources) && throw(ArgumentError(
        "every wall source was added since the last re-centring: none can " *
        "be replaced"))
    options = bm.options
    bound = options.gapTolerance * report.dual
    over(value, tolerance) = iszero(value) ? 0.0 :
                             tolerance > 0 ? Float64(value / tolerance) : Inf
    score = [max(over(report.errors[j], options.feasTolerance),
                 over(abs(report.gap[j]), bound),
                 over(report.energy[j], bound))
             for j in eachindex(report.sources)]
    return report.sources[argmin(score)]
end

# The majorizer's slack r Σₖ(θₖεₖ − 1) on the span of the sources: θₖ and
# εₖ the Rayleigh quotients of A_λ and A_λ⁻¹ at the Ritz vectors of A_λ on
# span(Ŵ) (K products), εₖ from ŴᴴŶ since A_λ⁻¹Ŵ = Ŷ.
function _majorizerSlack(bm::BarrierModel, L::Lagrangian{T}, s::_EvalSlot,
                         workspace::Workspace)::Float64 where {T}
    K = length(L.μ)
    K == 0 && return 0.0
    Ŵ = view(L.Ŵ, :, 1:K)
    AŴ = workspaceArray(workspace, (:barrier, :slack), L.Ŵ, T,
                        L.objective.n, K)
    applyA!(AŴ, s.quadratic, Ŵ)
    H = Array(multiply(Ŵ', AŴ))
    G, _, N = _wallGrams(L, s)
    θ, D, _ = _ritzPencil((H .+ H') ./ 2, N, bm.options.dependenceTolerance)
    ε = [real(dot(view(D, :, k), multiply(G, view(D, :, k))))
         for k in eachindex(θ)]
    return Float64(_share(bm) * sum(θ .* ε .- 1; init = 0.0))
end

# Record a full re-centring: the indicators against the last one when it
# compares (the same numbers of Ritz values and fields, no crash between,
# the budget shrunk), and the values for the next.
function _recordRecentring!(bm::BarrierModel, θ::Vector{Float64},
                            σ::Vector{Float64})::Nothing
    ω = bm.shrinkSince
    if bm.comparable && 0 < ω < 1 && !isempty(θ) &&
       length(θ) == length(bm.lastRitz) && length(σ) == length(bm.lastSingular)
        bm.ritzIndicators = log.(sort(θ) ./ sort(bm.lastRitz)) ./ log(ω)
        bm.singularIndicators = log.(sort(σ) ./ sort(bm.lastSingular)) ./
                                log(sqrt(ω))
        bm.faceCount = count(≥(bm.options.tapiaThreshold), bm.ritzIndicators)
    end
    bm.lastRitz, bm.lastSingular = θ, σ
    bm.shrinkSince = 1.0
    bm.comparable = true
    return nothing
end

function _deflationReport(bm::BarrierModel, L::Lagrangian{T, RealT},
                          s::_EvalSlot, evalSlot::Integer, rotate::Bool,
                          workspace::Workspace)::NamedTuple where {T, RealT}
    K = length(L.μ)
    options = bm.options
    D = abs(RealT(evaluate(s.quadratic, s.x)))
    G, M, _ = _wallGrams(L, s)
    μ = L.μ
    candidates = findall(st -> !st.fresh, bm.states)
    unpacked = filter(k -> bm.states[k].packSize == 1, candidates)
    packed = filter(k -> bm.states[k].packSize > 1, candidates)
    columns, σ, sources = Vector{Vector{T}}(), RealT[], Int[]
    unit(k) = (e = zeros(T, K); e[k] = 1; e)
    if rotate && !isempty(unpacked)
        # The singular vectors of Y_u: YᴴY = diag(μ)M diag(μ) on the unpacked.
        gram = μ[unpacked] .* M[unpacked, unpacked] .*
               transpose(μ[unpacked])
        λ, V = hermitianEigen((gram .+ gram') ./ 2)
        for j in axes(V, 2)
            t = zeros(T, K)
            t[unpacked] .= view(V, :, j)
            push!(columns, t)
            push!(σ, sqrt(max(real(λ[j]), zero(RealT))))
            push!(sources, 0)
        end
    else
        for k in unpacked
            push!(columns, unit(k))
            push!(σ, μ[k] * sqrt(max(real(M[k, k]), zero(RealT))))
            push!(sources, k)
        end
    end
    for k in packed
        push!(columns, unit(k))
        push!(σ, μ[k] * sqrt(max(real(M[k, k]), zero(RealT))))
        push!(sources, k)
    end
    order = sortperm(σ)
    count_ = length(order)
    coefficients = count_ == 0 ? zeros(T, K, 0) :
                   reduce(hcat, columns[order])
    σ, sources = σ[order], sources[order]
    errors, cumulative = zeros(RealT, count_), zeros(RealT, count_)
    gap, energy = zeros(RealT, count_), zeros(RealT, count_)
    if count_ > 0
        Y = _scaledFields(L, s, workspace)
        fields = workspaceArray(workspace, (:barrier, :candidates), L.Ŵ, T,
                                L.objective.n, count_)
        multiply!(fields, Y, _onDeviceOf(L.Ŵ, coefficients))
        prefix = _onDeviceOf(s.x, [RealT(i <= j) for i in 1:count_,
                                                      j in 1:count_])
        for f in eachindex(L.families)
            E = workspaceArray(workspace, (:barrier, :errors, f), s.x, RealT,
                               L.families[f].count, 1 + count_)
            errors!(E, L, evalSlot, f;
                    workspace = _workspaceIndex(L, workspace), fields)
            alone = view(E, :, 2:1+count_)
            errors .= max.(errors, RealT.(vec(Array(_columnMaxima(abs,
                                                                   alone)))))
            sums = workspaceArray(workspace, (:barrier, :cumulative, f), s.x,
                                  RealT, L.families[f].count, count_)
            multiply!(sums, alone, prefix)
            cumulative .= max.(cumulative,
                               RealT.(vec(Array(_columnMaxima(abs, sums)))))
        end
        Hλ, _ = _termCrossGrams(L, s, Y, workspace; objective = false)
        weighted = μ .* G .* transpose(μ)
        for j in 1:count_
            t = view(coefficients, :, j)
            gap[j] = real(dot(t, multiply(Hλ, t)))
            energy[j] = real(dot(t, multiply(weighted, t)))
        end
    end
    cumulativeGap, cumulativeEnergy = cumsum(gap), cumsum(energy)
    allowed = _withinAllowance(bm, s, D, σ, energy, sources, cumulativeGap,
                               cumulativeEnergy)
    droppable(i) = cumulative[i] <= options.feasTolerance && allowed[i]
    tail = 0
    while tail < count_ && droppable(tail + 1)
        tail += 1
    end
    return (; σ, energy, errors, gap, cumulativeErrors = cumulative,
            cumulativeGap, cumulativeEnergy, tail, coefficients, sources,
            dual = D)
end

# Which prefixes of the truncation's scan are within the allowance, the
# test beside the point errors' (`BarrierOptions`' `allowance`; developer
# notes §10, "The truncation's allowance, a switch"), from the candidates'
# field norms σ, their energies and the sources they are (0 for a rotated
# direction), in scan order, and the prefix sums of the gap term's moves
# and of the energies. `:dual`: both sums within ε_gap|D|, and with
# `:floor` within ε_gap·max(|D|, dualFloor). `:field`: the fields' square
# norms summed over the prefix within τ of the trace of the moment of
# (1, x), 1 + ‖x‖² + Σσ² over every candidate, as they are and at an equal
# share of the budget (`_equalShareSquares`).
function _withinAllowance(bm::BarrierModel{MT, RealT}, s::_EvalSlot, D::RealT,
                          σ::Vector{RealT}, energy::Vector{RealT},
                          sources::Vector{Int},
                          cumulativeGap::Vector{RealT},
                          cumulativeEnergy::Vector{RealT}
                          )::BitVector where {MT, RealT}
    options = bm.options
    if options.allowance === :field
        τ = options.fieldTolerance
        squares = abs2.(σ)
        shared = _equalShareSquares(bm, σ, energy, sources)
        point = RealT(sum(abs2, s.x))
        bound = τ * (1 + point + sum(squares; init = zero(RealT)))
        sharedBound = τ * (1 + point + sum(shared; init = zero(RealT)))
        return (cumsum(squares) .<= bound) .&
               (cumsum(shared) .<= sharedBound)
    end
    scale = options.allowance === :floor ? max(D, options.dualFloor) : D
    bound = options.gapTolerance * scale
    return (abs.(cumulativeGap) .<= bound) .& (cumulativeEnergy .<= bound)
end

# The candidates' square norms once each holds an equal share of the budget
# again, as the re-centring that follows a truncation gives it: p·r/ρ for
# its pack's size p, the share r = R⋆/Σₖpₖ and its Rayleigh quotient
# ρ = Rₖ/σ² of A_λ (its Ritz value where the candidates are Ritz vectors);
# the square norm as it is where ρ is not positive, and zero for a field of
# norm zero. Within an inner solve the energy of a source away from the wall
# it was added at falls below its share, and its field with it: this is the
# field it gets back.
function _equalShareSquares(bm::BarrierModel{MT, RealT}, σ::Vector{RealT},
                            energy::Vector{RealT}, sources::Vector{Int}
                            )::Vector{RealT} where {MT, RealT}
    r = _share(bm)
    squares = similar(σ)
    for j in eachindex(σ)
        ρ = σ[j] > 0 ? energy[j] / σ[j]^2 : RealT(Inf)
        p = sources[j] == 0 ? 1 : bm.states[sources[j]].packSize
        squares[j] = ρ > 0 ? p * r / ρ : σ[j]^2
    end
    return squares
end

function _packingReport(bm::BarrierModel, L::Lagrangian{T, RealT},
                        s::_EvalSlot, evalSlot::Integer,
                        workspace::Workspace)::NamedTuple where {T, RealT}
    K = length(L.μ)
    options = bm.options
    D = abs(RealT(evaluate(s.quadratic, s.x)))
    P = zeros(RealT, K, K)
    for f in eachindex(L.families)
        Pf = crossPairings!(zeros(RealT, K, K), L, evalSlot, f;
                            workspace = _workspaceIndex(L, workspace))
        P .= max.(P, Pf)
    end
    pairings = 2 .* P
    Hλ, H₀ = _termCrossGrams(L, s, _scaledFields(L, s, workspace), workspace)
    G, _, _ = _wallGrams(L, s)
    gap = -2 .* real.(Hλ)
    energyOffsets = 2 .* real.(L.μ .* G .* transpose(L.μ))
    valueOffsets = 2 .* real.(H₀)
    candidates = findall(st -> !st.fresh, bm.states)
    graph = [k != l && (pairings[k, l] > options.packTolerance ||
                        abs(gap[k, l]) > options.gapTolerance * D)
             for k in 1:K, l in 1:K]
    colours = _budgetedColouring(graph, pairings, gap, candidates,
                                 options.packTolerance,
                                 options.gapTolerance * D)
    packable = count(k < l && !graph[k, l]
                     for k in candidates, l in candidates)
    return (; pairings, gap, energyOffsets, valueOffsets, graph, colours,
            packable, dual = D)
end

# A colouring of the interaction graph by DSATUR (Brélaz): vertices taken by
# the number of distinct colours among their neighbours, then by degree,
# each given the first colour with no neighbour whose class's accumulated
# pairings and gap moves stay within the budgets. Vertices outside
# `candidates` get colours of their own.
function _budgetedColouring(graph::AbstractMatrix{Bool},
                            pairings::AbstractMatrix, gap::AbstractMatrix,
                            candidates::AbstractVector{<:Integer},
                            pairingBudget::Real, gapBudget::Real)::Vector{Int}
    K = size(graph, 1)
    colour = zeros(Int, K)
    classes = Vector{Vector{Int}}()
    sums = Tuple{Float64, Float64}[]
    remaining = collect(candidates)
    degree(v) = count(u -> graph[u, v], candidates)
    saturation(v) = length(unique(colour[u] for u in candidates
                                  if graph[u, v] && colour[u] > 0))
    while !isempty(remaining)
        _, i = findmax(v -> (saturation(v), degree(v), -v), remaining)
        v = popat!(remaining, i)
        placed = false
        for (c, members) in enumerate(classes)
            any(u -> graph[u, v], members) && continue
            pairing = sums[c][1] + sum(u -> Float64(pairings[u, v]), members)
            moved = sums[c][2] + sum(u -> Float64(gap[u, v]), members)
            (pairing <= pairingBudget && abs(moved) <= gapBudget) || continue
            push!(members, v)
            sums[c] = (pairing, moved)
            colour[v], placed = c, true
            break
        end
        placed && continue
        push!(classes, [v])
        push!(sums, (0.0, 0.0))
        colour[v] = length(classes)
    end
    for v in 1:K
        colour[v] == 0 || continue
        push!(classes, [v])
        colour[v] = length(classes)
    end
    return colour
end

# The index of a workspace of the Lagrangian, for the operations that take
# one by index.
_workspaceIndex(L::Lagrangian, workspace::Workspace)::Int =
    something(findfirst(w -> w === workspace, L.workspaces), 1)
