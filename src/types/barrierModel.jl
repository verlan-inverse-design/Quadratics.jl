# The types of the barrier model (src/qcqp/barrierModel.jl).

"""
    BarrierReport

The state of a [`BarrierModel`](@ref) and its diagnostics
([`barrierReport`](@ref)), in the notation of the developer notes, §10:

- `sources`, `wallCapacity`: K and the Lagrangian's capacity;
  `memoryColumns`, `memoryCapacity`: n_E and the memory's capacity.
- `budget`: R⋆, the barrier's energy budget; `share`: r = R⋆/Σₖpₖ.
- `energies`: Rₖ = μₖ²ŵₖᴴŷₖ per source at the current evaluation slot when
  it is solved (empty otherwise); `singularValues`: the fields' singular
  values there, ascending, and `conditioning` σ_min/σ_max (NaN without).
- `ritzIndicators`, `singularIndicators`: the Tapia indicators ρₖ (→ 1 on
  the optimal face) and ςₖ (→ 1 off it) of the last re-centring that could
  compare with the one before, and `faceCount`, the number of ρₖ at least the
  threshold (−1 when not measured).
- `pataki`: Barvinok and Pataki's p for the current number m of active
  multipliers, p(p + 1)/2 ≤ m + 1 (p² ≤ m + 1 for complex data): some
  optimal moment has rank p, so K = p − 1 sources suffice for some optimum.
  A diagnostic, never a cap.
- `packSizes`: pₖ per source (1 unpacked); `slack`: the majorizer's slack at
  the last re-centring (NaN unless computed, `slack = true`);
  `addedSinceConsolidation`: the sources added since the last consolidation.
- `growths`, `replacements`: what the model did when a wall direction found
  it full after its compaction try ([`updateBarrier!`](@ref)), since it was
  built: the times it grew, and the sources it replaced, each an unsafe
  drop (a model that replaces sources is too small: grow it).
"""
struct BarrierReport
    sources::Int
    wallCapacity::Int
    memoryColumns::Int
    memoryCapacity::Int
    budget::Float64
    share::Float64
    energies::Vector{Float64}
    singularValues::Vector{Float64}
    conditioning::Float64
    ritzIndicators::Vector{Float64}
    singularIndicators::Vector{Float64}
    faceCount::Int
    pataki::Int
    packSizes::Vector{Int}
    slack::Float64
    addedSinceConsolidation::Int
    growths::Int
    replacements::Int
end

# Per wall source of a BarrierModel: the size p of its pack (1 when
# unpacked), the coordinates in the memory of its constituents' unit
# directions (capacity × p; none for an unpacked source or a frozen pack,
# which stands for itself when packed again), and whether its share is still
# to be set (a source added since the last re-centring).
struct _WallState{M<:AbstractMatrix}
    packSize::Int
    constituents::M
    fresh::Bool
end

# What a Lagrangian's barrier model is asked for (`BarrierOptions`, which
# documents each option): `nothing` where the default depends on the
# Lagrangian's element type or methods, resolved when the model is built.
struct BarrierOptions
    budget::Real
    memoryCapacity::Int
    reserve::Int
    growthLimit::Int
    feasTolerance::Union{Nothing, Real}
    gapTolerance::Union{Nothing, Real}
    packOverlap::Float64
    packTolerance::Union{Nothing, Real}
    tapiaThreshold::Float64
    memoryType::Union{Nothing, Type}
    onFull::Symbol
    slack::Bool
    memoryTolerance::Union{Nothing, Real}
    dependenceTolerance::Union{Nothing, Real}
    refineFactor::Float64
    blindSpotFraction::Float64
    coveredFraction::Float64
    eigenMethod::Union{Nothing, EigenMethod}
end

# The options of a BarrierModel, resolved for its Lagrangian's element type
# and methods.
struct _BarrierOptions{R<:Real}
    memoryCapacity::Int
    reserve::Int
    growthLimit::Int                     # the wallCapacity growth may reach
    feasTolerance::R
    gapTolerance::R
    packOverlap::Float64
    packTolerance::R                     # ∞ where none is asked
    tapiaThreshold::Float64
    onFull::Symbol
    slack::Bool
    memoryTolerance::Float64
    dependenceTolerance::R
    refineFactor::Float64
    blindSpotFraction::Float64
    coveredFraction::Float64
    eigenMethod::EigenMethod             # the minimal eigenpair's method
end

# The barrier model of a Lagrangian's wall sources, which the Lagrangian
# holds (its option `barrier`): the memory E of wall directions on the host
# (n × capacity, the first `columns` orthonormal); the coordinates C of the
# unit sources, Ŵ = EC (capacity × K, zero beyond the memory's columns);
# the per-source states;
# the budget R⋆; what the indicators, the report and the alert keep; and
# the options as given. The memory's arrays and the options
# are replaced when the model grows (`growWalls!`). Built by `setBarrier!`
# (src/qcqp/barrierModel.jl).
mutable struct BarrierModel{MT<:Number, RealT<:Real}
    memory::Matrix{MT}
    columns::Int                         # n_E
    coordinates::Matrix{MT}              # C, capacity × K
    states::Vector{_WallState{Matrix{MT}}}
    budget::RealT                        # R⋆
    lastRitz::Vector{Float64}            # θ at the last re-centring
    lastSingular::Vector{Float64}        # σ at the last re-centring
    shrinkSince::Float64                 # Πω since the last re-centring
    comparable::Bool                     # no crash since it
    ritzIndicators::Vector{Float64}
    singularIndicators::Vector{Float64}
    faceCount::Int
    slack::Float64
    addedSinceConsolidation::Int
    changes::Int                         # L.wallChanges after the last sync
    # The alert that the model is full was given, and not yet withdrawn (K
    # below the capacity again); what the model did when full, so far.
    warned::Bool
    growths::Int
    replacements::Int
    configuration::Any                   # the BarrierOptions given
    options::_BarrierOptions{RealT}
end
