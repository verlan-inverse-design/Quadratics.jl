# The wall sources of a Lagrangian beyond adding, removing and scaling them:
# recombining them without a solve, the Gram matrices and Ritz pairs of their
# fields, the cross Gram of two evaluation slots' fields, the cross pairings
# of the fields with the underlying constraints (developer notes §10, "The
# barrier model"), and the pairings of the moment's columns with each
# underlying constraint (developer notes §10, "Pairings per constraint").
# They are the primitives the barrier model is built on
# (src/qcqp/barrierModel.jl) and that a dual program's lock-in reads.
#
# The sources enter the dual only through S = WWᴴ, W = Ŵ diag(μ) (developer
# notes §1), and A_λ(ŶT) = ŴT for any T: every recombination of the sources
# comes with its fields, without a solve. The Grams are K × K reductions to
# the host; the vectors never leave the device. Operations on shared state
# run serially, as those of lagrangian.jl.

"""
    recombineWallSources!(L, T; workspace = 1,
                          dependenceTolerance = 100ε, refineFactor = 16)

Recombine the K wall sources W = Ŵ diag(μ) into the K′ sources WT, for a
K × K′ matrix `T` (K′ at most `wallCapacity`): each new column is split into
its unit direction and its magnitude, and every solved evaluation slot takes
the fields of the new unit sources, Ŷ ← Ŷ diag(μ) T diag(μ′)⁻¹, without a
solve, since A_λ(ŶT) = ŴT. A_λ does not change, so the slots keep their
stages, labels and kept setups. The penalized dual sees the sources only
through S = WWᴴ, so a unitary `T` changes no certificate beyond rounding; a
general one gives what a fresh solve with the sources WT gives, to the
solve's accuracy (developer notes §10).

A column of WT whose norm is at most `dependenceTolerance` times
Σⱼ μⱼ|Tⱼₖ|, the scale at which it rounds, is rounding: it throws, and the
caller drops it from `T`. Short of that, a column that cancels carries the
fields' errors multiplied by the cancellation, Σⱼ μⱼ|Tⱼₖ| over its norm: a
new field whose normwise residual exceeds `refineFactor` times the fields'
before the recombination is refined by one solve of its residual with the
Lagrangian's method, kept where it lowers that residual (developer notes
§10). The fields' `SolveResult` becomes a record with status `:recombined`
(unless the solve's status was not `:converged`, which it keeps), the
normwise residual of the new fields, computed afresh (one product with A_λ
per source and solved slot, and as many again after a refinement), and the
refinement's iterations and products; the certificates recompute the
fields' residuals in any case. Serial.
"""
function recombineWallSources!(L::Lagrangian{<:Number, RealT},
                               T::AbstractMatrix; workspace::Integer = 1,
                               dependenceTolerance::Real = 100 * eps(RealT),
                               refineFactor::Real = 16
                               )::Lagrangian where {RealT}
    size(T, 1) == length(L.μ) || throw(DimensionMismatch(
        "T has $(size(T, 1)) rows for $(length(L.μ)) wall sources"))
    # On the unit sources: W T = Ŵ (diag(μ) T).
    _recombineSources!(L, L.μ .* T, nothing, _workspace(L, workspace),
                       dependenceTolerance, refineFactor)
    return L
end

"""
    wallGrams(L, evalSlot)

The Gram matrices of the wall sources and their fields at a solved
evaluation slot, on the host (K × K, the element type of L): `G = ŴᴴŶ`, its
Hermitian part, whose diagonal is the first-order form of the unit energies
ŵₖᴴA_λ⁻¹ŵₖ and which is the matrix of A_λ on the span of the fields,
`M = ŶᴴŶ` and `N = ŴᴴŴ`, all of the unit sources Ŵ and their fields
Ŷ = A_λ⁻¹Ŵ. Reductions on the device; the vectors stay there. Returns
`(G, M, N)`.
"""
function wallGrams(L::Lagrangian{T}, evalSlot::Integer
                   )::NTuple{3, Matrix{T}} where {T}
    s = _evalSlot(L, evalSlot)
    _needStage(L, evalSlot, :solved, "wallGrams")
    return _wallGrams(L, s)
end

"""
    wallRitz(L, evalSlot; sources = 1:K, workspace = 1,
             dependenceTolerance = 100ε)

The Ritz pairs of A_λ on the span of the fields of the wall sources
`sources` at a solved evaluation slot, from inner products alone: since
A_λŶ = Ŵ, they solve the Hermitian-definite pencil

    G c = θ M c,   CᴴMC = I,

with G and M of [`wallGrams`](@ref) restricted to `sources`, so that the
Ritz vectors qᵢ = Ŷcᵢ are orthonormal and A_λqᵢ = Ŵcᵢ. Returns a named
tuple:

- `θ`: the Ritz values, ascending;
- `C`: the coefficients, `length(sources)` × r, one column per Ritz vector;
- `residuals`: ‖Ŵcᵢ − θᵢŶcᵢ‖, the Ritz residuals, formed on the device (the
  Gram form of them cancels below √ε);
- `dependent`: the number of directions dropped as dependent (r =
  `length(sources)` − `dependent`).

M is scaled to unit diagonal first, so that fields of graded norms are not
taken for dependent ones, and the pencil is solved on its numerical range:
the eigenvalues of the scaled M at most `dependenceTolerance` times its
largest are dropped, and their number is reported as redundancy. A second
pass solves the pencil again from the vectors Q = ŶC and A_λQ = ŴC, with
QᴴQ and QᴴŴC formed on the device: the Grams square the fields' condition
number κ, which near the wall, where the bottom eigenvector dominates every
field, costs the upper Ritz pairs about ε·κ² of their accuracy, and the
second pass brings it to about ε·κ, as Cholesky QR's second step does
(developer notes §10). The values are accurate to the first-order form of
the energy, the fields' residuals entering through ŴᴴŶ (`energyError` bounds
them); with exact fields they are Rayleigh–Ritz's on span(Ŷ).
"""
function wallRitz(L::Lagrangian{T, RealT}, evalSlot::Integer;
                  sources::AbstractVector{<:Integer} = 1:length(L.μ),
                  workspace::Integer = 1,
                  dependenceTolerance::Real = 100 * eps(RealT)
                  )::NamedTuple where {T, RealT}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    _checkSources(L, sources)
    _needStage(L, evalSlot, :solved, "wallRitz")
    θ, C, residuals, dependent = _wallRitz(L, s, sources, dependenceTolerance,
                                           ws)
    return (; θ, C, residuals, dependent)
end

"""
    wallRitzVectors(L, evalSlot; sources = 1:K, workspace = 1,
                    dependenceTolerance = 100ε)

The Ritz vectors of [`wallRitz`](@ref), Ŷ C, n × r on the Lagrangian's
device: an orthonormal basis of the fields' span ordered from the bottom of
A_λ's spectrum, the warm start of the next definite check (with K > 1, give
the Davidson methods `blockSize ≥ 2`). A new array.
"""
function wallRitzVectors(L::Lagrangian{T, RealT}, evalSlot::Integer;
                         sources::AbstractVector{<:Integer} = 1:length(L.μ),
                         workspace::Integer = 1,
                         dependenceTolerance::Real = 100 * eps(RealT)
                         )::AbstractMatrix where {T, RealT}
    s = _evalSlot(L, evalSlot)
    (; C) = wallRitz(L, evalSlot; sources, workspace, dependenceTolerance)
    K = length(L.μ)
    Q = _zerosLike(L.Ŵ, T, L.objective.n, size(C, 2))
    K == 0 || size(C, 2) == 0 ||
        multiply!(Q, view(s.Ŷ, :, 1:K),
                  _onDeviceOf(L.Ŵ, _padRows(C, sources, K)))
    return Q
end

"""
    slotCrossGram(L, evalSlot₁, evalSlot₂)

ŶᴴŶ′ between the fields Ŷ of `evalSlot₁` and Ŷ′ of `evalSlot₂`, K × K on
the host: the overlaps from which the barrier model follows the bottom Ritz
subspaces from one accepted point to the next. Both slots must hold fields
of the current sources: solved, which makes their fields those of the same
sources (every change of the sources either leaves a slot unsolved or
transforms its fields), or found solved by a representative update or a
fold and not assembled since, its fields those of the quadratic before
([`updateRepresentative!`](@ref)).
"""
function slotCrossGram(L::Lagrangian{T}, evalSlot₁::Integer,
                       evalSlot₂::Integer)::Matrix{T} where {T}
    s₁, s₂ = _evalSlot(L, evalSlot₁), _evalSlot(L, evalSlot₂)
    _needFields(L, evalSlot₁, "slotCrossGram")
    _needFields(L, evalSlot₂, "slotCrossGram")
    K = length(L.μ)
    K == 0 && return zeros(T, 0, 0)
    return Array(multiply(view(s₁.Ŷ, :, 1:K)', view(s₂.Ŷ, :, 1:K)))
end

"""
    crossPairings!(P, L, evalSlot, f; workspace = 1, fields = nothing)

The cross pairings of the fields with family f's underlying constraints at a
solved evaluation slot, into the K × K real matrix `P`:

    P[k, l] = maxᵢ |Re(yₖᴴA_{f,i}yₗ)|,

over the family's underlying constraints i, with A_{f,i} the quadratic part
of constraint i and yₖ = μₖŷₖ the scaled fields (or the columns of `fields`,
n × K′, which take their place, P then K′ × K′). Superposing the sources k
and l moves every point error of the family by −2Re(yₖᴴA_{f,i}yₗ), so
2P[k, l] is what packing them moves the family's point errors by (developer
notes §10); the diagonal is the largest point error of each field alone,
maxᵢ |yₖᴴA_{f,i}yₖ|. From the family's own `crossPairings!` when it has one,
and otherwise from its own `pairings!` when it has that (the largest
magnitudes of the wall–wall block of [`pairings!`](@ref)); in closed form
for the built-in structures (a `DiagonalFamily` from d₀ᵢRe(ȳₖᵢyₗᵢ), a
`ProductFamily` from the inner products aᴴyₖ, a `DifferenceFamily` from the
differences of the fields at each pair, a `PointwiseFamily` from the
coordinates of its blocks, a `ScalarConstraint` from one pairing); otherwise
by the polarization of the family's point errors, (eₖ + eₗ − e_{k+l})/2,
K(K − 1)/2 more columns of `errors!`, which rounds at ε times the fields'
own pairings.
"""
function crossPairings!(P::AbstractMatrix, L::Lagrangian{T, RealT},
                        evalSlot::Integer, f::Integer;
                        workspace::Integer = 1,
                        fields::Union{Nothing, AbstractMatrix} = nothing
                        )::AbstractMatrix where {T, RealT}
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    family = _family(L, f)
    columns = fields === nothing ? length(L.μ) : size(fields, 2)
    fields === nothing || size(fields, 1) == L.objective.n ||
        throw(DimensionMismatch(
            "fields has $(size(fields, 1)) rows; expected n = " *
            "$(L.objective.n)"))
    size(P) == (columns, columns) || throw(DimensionMismatch(
        "P has size $(size(P)); the cross pairings are $columns × $columns"))
    _needStage(L, evalSlot, :solved, "crossPairings!")
    Y = fields === nothing ? _scaledFields(L, s, ws) :
                             _matchDevice(s.x, fields, "crossPairings!",
                                          "fields")
    host = zeros(RealT, columns, columns)
    if columns > 0
        x, Yf = _familyRows(L, f, s.x, Y, ws)
        if family.crossPairings! !== nothing
            family.crossPairings!(host, x, Yf)
        elseif family.pairings! !== nothing
            _crossPairingsFrom!(host, family, x, Yf, ws)
        else
            _crossPairings!(host, family.errors!, family, x, Yf, ws)
        end
    end
    copyto!(P, host)
    return P
end

"""
    pairings!(P, L, evalSlot, f; workspace = 1, fields = nothing,
              point = nothing)

The pairings of the moment's columns with each of family f's underlying
constraints at a solved evaluation slot, into the real array `P`
(n_f × (1 + K) × (1 + K), on the Lagrangian's device):

    P[i, 1 + k, 1 + l] = Re(ẑₖᴴQ̂_{f,i}ẑₗ),   k, l = 0, …, K,

with Q̂_{f,i} the homogeneous matrix of the underlying constraint
q_{f,i}(x) = c + 2Re(bᴴx) − xᴴA_{f,i}x and the moment's columns ẑ₀ = (1, x)
and ẑₖ = (0, yₖ), yₖ = μₖŷₖ the scaled fields. So P[i, :, :] is the real
part of V̂ᴴQ̂_{f,i}V̂ for the moment's factor V̂ = [1 0; x Y], and the point
errors of a moment V̂M̂V̂ᴴ in its span, for a real symmetric M̂ with M̂₁₁ = 1,
are ⟨P[i, :, :], M̂⟩ (developer notes §10, "Pairings per constraint"). P is
symmetric in its last two indices, and:

- its diagonal holds the point errors of [`errors!`](@ref),
  P[:, k, k] = E[:, k];
- P[i, 1, 1 + l] = Re((b − A_{f,i}x)ᴴyₗ) is the point–wall pairing, half the
  derivative of q_{f,i} at x along yₗ;
- P[i, 1 + k, 1 + l] = −Re(yₖᴴA_{f,i}yₗ) is the wall–wall pairing, whose
  largest magnitude over i is [`crossPairings!`](@ref)'s P[k, l].

From the family's own `pairings!` when it has one. In closed form for the
built-in structures: a `DiagonalFamily` from b₀ᵢ − d₀ᵢxᵢ and the
coordinates, a `ProductFamily` from the 1 + K inner products aᴴx + α and
aᴴyₖ and entrywise products, a `DifferenceFamily` from the differences of
the columns at each pair, a `PointwiseFamily` from the coordinates of its
blocks, a `LiftedFamily` from the pairings of its two homogeneous
columns, a `DefinitionFamily` from the inner products wᵀξ, a
`ScalarConstraint` from one product with Q̂; each pairing to
rounding relative to the terms it sums, the diagonal from `errors!` to the
bit. Otherwise by the polarization of the family's point errors: the
point–wall pairings from the errors at x ± tₗyₗ, tₗ = max(1, ‖x‖/‖yₗ‖), and
the wall–wall ones from those of the unit fields and their sums, rounding at
ε times the constraints' terms at those points (a family that needs small
pairings resolved gives its own function).

`fields` (n × K′) and `point` (length n) take the place of the slot's
scaled fields and its x⊛, as for `errors!` (`P` is then
n_f × (1 + K′) × (1 + K′)): the pairings at any factor [x Y] that the
caller gives, such as one moved within the fields' span at fixed
multipliers. Arguments on another device are copied over, and a `P` on
another device receives a copy, each with a warning.
"""
function pairings!(P::AbstractArray{<:Real}, L::Lagrangian, evalSlot::Integer,
                   f::Integer; workspace::Integer = 1,
                   fields::Union{Nothing, AbstractMatrix} = nothing,
                   point::Union{Nothing, AbstractVector} = nothing
                   )::AbstractArray
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    family = _family(L, f)
    columns = fields === nothing ? length(L.μ) : size(fields, 2)
    fields === nothing || size(fields, 1) == L.objective.n ||
        throw(DimensionMismatch(
            "fields has $(size(fields, 1)) rows; expected n = " *
            "$(L.objective.n)"))
    size(P) == (family.count, 1 + columns, 1 + columns) ||
        throw(DimensionMismatch(
            "P has size $(size(P)); family $f's pairings are " *
            "$(family.count) × $(1 + columns) × $(1 + columns)"))
    point === nothing || length(point) == L.objective.n ||
        throw(DimensionMismatch(
            "point has length $(length(point)); expected n = " *
            "$(L.objective.n)"))
    _needStage(L, evalSlot, :solved, "pairings!")
    Y = fields === nothing ? _scaledFields(L, s, ws) :
                             _matchDevice(s.x, fields, "pairings!", "fields")
    x = point === nothing ? s.x :
                            _matchDevice(s.x, point, "pairings!", "point")
    x, Y = _familyRows(L, f, x, Y, ws)
    _sameDevice(P, s.x) && return _familyPairings!(P, family, x, Y, ws)
    _warnDeviceCopy(
        "pairings!",
        "P is on $(_deviceName(P)) but the Lagrangian is on " *
        "$(_deviceName(s.x)), so the pairings are formed there and copied")
    inner = _familyPairings!(similar(s.x, eltype(P), size(P)), family, x, Y,
                             ws)
    copyto!(P, _onDeviceOf(P, inner))
    return P
end

# =============================================================================
# Helpers
# =============================================================================

# Recombine the unit sources: Ŵ′ = ŴC diag(ν)⁻¹ with ν the norms of ŴC, and
# every solved slot's fields Ŷ′ = ŶC diag(ν)⁻¹, so A_λŶ′ = Ŵ′ holds as
# A_λŶ = Ŵ did; the magnitudes become ν (`factors = nothing`, for W ← WT
# with C = diag(μ)T) or factors ∘ ν (a unit column eₖ with the factor μₖ
# keeps source k's magnitude exactly). A column with ν ≤ tolerance·Σᵢ|Cᵢⱼ|
# is rounding and throws. Then the fields' records, with their residuals
# computed afresh. Returns ν.
function _recombineSources!(L::Lagrangian{T, RealT}, C::AbstractMatrix,
                            factors, workspace::Workspace, tolerance::Real,
                            refineFactor::Real)::Vector{RealT} where {T, RealT}
    K, K′ = size(C)
    n = L.objective.n
    K == length(L.μ) || throw(DimensionMismatch(
        "the recombination has $K rows for $(length(L.μ)) wall sources"))
    K′ <= size(L.Ŵ, 2) || throw(ArgumentError(
        "the recombination gives $K′ sources; the Lagrangian holds at most " *
        "$(size(L.Ŵ, 2)) (wallCapacity)"))
    all(isfinite, C) || throw(ArgumentError(
        "the recombination must be finite"))
    T <: Real && eltype(C) <: Complex && throw(ArgumentError(
        "a complex recombination of the sources of a real Lagrangian"))
    tolerance >= 0 || throw(ArgumentError(
        "dependenceTolerance must be nonnegative"))
    refineFactor >= 1 || throw(ArgumentError(
        "refineFactor is at least 1; got $refineFactor"))
    host = Matrix{T}(C)
    factors === nothing || length(factors) == K′ || throw(DimensionMismatch(
        "$(length(factors)) magnitude factors for $K′ sources"))
    factors === nothing || all(m -> isfinite(m) && m >= 0, factors) ||
        throw(ArgumentError("magnitude factors are finite and nonnegative"))

    # The new directions, and the scale at which each rounds.
    W = workspaceArray(workspace, (:walls, :sources), L.Ŵ, T, n, K′)
    device = K′ == 0 ? nothing : _onDeviceOf(L.Ŵ, host)
    K′ == 0 || _combineColumns!(W, view(L.Ŵ, :, 1:K), device)
    ν = K′ == 0 ? RealT[] : RealT.(_columnNorms(W))
    for j in 1:K′
        scale = sum(abs, view(host, :, j))
        (isfinite(ν[j]) && ν[j] > tolerance * scale) || throw(ArgumentError(
            "column $j of the recombination is rounding: its norm " *
            "$(ν[j]) is at most dependenceTolerance = $tolerance times " *
            "Σᵢ|Cᵢⱼ| = $scale, the scale at which it rounds; drop it"))
    end
    inverse = K′ == 0 ? nothing : _deviceRow(L.Ŵ, inv.(ν))
    for s in L.evalSlots
        s.stage === :solved || continue
        Y = workspaceArray(workspace, (:walls, :fields), L.Ŵ, T, n, K′)
        K′ == 0 || _combineColumns!(Y, view(s.Ŷ, :, 1:K), device)
        K′ == 0 || (view(s.Ŷ, :, 1:K′) .= Y .* inverse)
        K′ < K && fill!(view(s.Ŷ, :, K′+1:K), 0)
    end
    K′ == 0 || (view(L.Ŵ, :, 1:K′) .= W .* inverse)
    K′ < K && fill!(view(L.Ŵ, :, K′+1:K), 0)
    resize!(L.μ, K′)
    copyto!(L.μ, factors === nothing ? ν : RealT.(factors) .* ν)
    L.wallChanges += 1
    for s in L.evalSlots
        s.stage === :solved || continue
        s.fields = K′ == 0 ? nothing :
                   _recombinedFields(L, s, workspace; refineFactor)
    end
    return ν
end

# Y = X C for a device X (n × K) and C (K × K′), with K = 0 giving zeros.
function _combineColumns!(Y::AbstractMatrix, X::AbstractMatrix,
                          C::AbstractMatrix)::AbstractMatrix
    size(X, 2) == 0 && return fill!(Y, 0)
    return multiply!(Y, X, C)
end

# The record of fields that a recombination formed: the normwise residual
# ‖ŵₖ − A_λŷₖ‖/(‖A_λ‖‖ŷₖ‖ + 1), its largest over the sources, computed afresh;
# the status `:recombined`, unless the solve's was not `:converged` (with
# `inherit = false` whatever the solve's was: fields that products formed,
# refreshWalls!, owe it nothing); the solve's counts and factorization
# error, which belong to A_λ. With `refineFactor`, the fields whose residual
# exceeds that factor times the record's before (`s.fields`, the solve's or
# the last recombination's) are refined first (`_refineFields!`), and the
# refinement's iterations and products are the record's.
function _recombinedFields(L::Lagrangian{T}, s::_EvalSlot,
                           workspace::Workspace; inherit::Bool = true,
                           refineFactor::Union{Nothing, Real} = nothing
                           )::SolveResult where {T}
    K = length(L.μ)
    Ŷ, Ŵ = view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K)
    errors = workspaceArray(workspace, (:walls, :errors), L.Ŵ, T,
                            L.objective.n, K)
    # (With equalities, on S's directions: the errors projected.)
    projector = L.projector
    _ontoEqualities!(_solveErrors!(errors, s.quadratic, Ŷ, Ŵ), projector,
                     false)
    residuals = _residuals(errors, Ŷ, _slotNormBound(L, s),
                           ones(real(T), K))
    old = s.fields
    iterations, products = 0, K
    if refineFactor !== nothing && old !== nothing
        level = refineFactor * max(old.residual, eps(real(T)))
        stale = findall(>(level), residuals)
        if !isempty(stale)
            residuals, refinement = _refineFields!(L, s, errors, residuals,
                                                   stale, workspace)
            iterations, products = refinement.iterations,
                                   products + refinement.products
        end
    end
    status = !inherit || old === nothing || old.status === :converged ?
             :recombined : old.status
    return SolveResult(Ŷ, status, Float64(maximum(residuals)), iterations,
                       products, nothing,
                       old === nothing ? nothing : old.negativeCount,
                       old === nothing ? 0.0 : old.factorizationError,
                       old === nothing ? nothing : old.coreRank,
                       _equalityError(Ŷ, projector, false))
end

# One step of iterative refinement of the fields `stale` of the slot s, whose
# errors E = Ŵ − A_λŶ and normwise residuals are given: A_λΔ = E[:, stale]
# solved with the Lagrangian's method (the direct solve with the slot's kept
# setup; where its solve named the wall's span, through that setup as a
# refinement's correction, the complement's part alone: `_setupCorrection!`
# of src/solve/wall.jl), and each field moved by its Δ where that lowers its
# residual, computed afresh. The columns are gathered and scattered by
# products with a selection matrix, the choice by a row of flags: no scalar
# indexing on a device. Returns the residuals after it and the solve's
# result, its products counting the second evaluation of the errors.
function _refineFields!(L::Lagrangian{T}, s::_EvalSlot, errors::AbstractMatrix,
                        residuals::AbstractVector, stale::AbstractVector,
                        workspace::Workspace)::Tuple where {T}
    K = length(L.μ)
    Ŷ, Ŵ = view(s.Ŷ, :, 1:K), view(L.Ŵ, :, 1:K)
    # The stale columns gathered, solved and added back where they were.
    columns = _indexSet(L.Ŵ, stale)
    G = errors[:, columns]
    Δ = similar(G)
    result = _slotSolve!(Δ, L, s, G, L.solveMethod, workspace, nothing,
                         _setupSpan(s.setup); correction = true)
    candidate = copyto!(similar(Ŷ), Ŷ)
    view(candidate, :, columns) .+= Δ
    _ontoEqualities!(_solveErrors!(errors, s.quadratic, candidate, Ŵ),
                     L.projector, false)
    after = _residuals(errors, candidate, _slotNormBound(L, s),
                       ones(real(T), K))
    # (A residual that is not finite is never lower.)
    better = after .< residuals
    Ŷ .= ifelse.(_deviceRow(L.Ŵ, better), candidate, Ŷ)
    refined = _withCounts(_withSolution(result, Δ), 0, K)
    return ifelse.(better, after, residuals), refined
end

# With equalities (`Equalities`) a wall source acts through its part on S's
# directions alone: the penalized dual's term μ²ŵᴴ(A_λ|S)⁻¹ŵ is the same
# for ŵ and for Pŵ. The sources are therefore kept there, so that every
# relation of the walls and of the barrier model holds with A_λ on S's
# directions in place of A_λ (developer notes §10, "Equalities"). The part
# of a direction w there, Pw, in the Lagrangian's element type and on its
# device; w itself without equalities.
function _onDirections(L::Lagrangian{T},
                       w::AbstractVector)::AbstractVector where {T}
    projector = L.projector
    projector === nothing && return w
    part = similar(L.Ŵ, T, length(w))
    part .= _movedTo(L.Ŵ, w)
    _ontoEqualities!(reshape(part, :, 1), projector, false)
    return part
end

# The sources `columns` of Ŵ, unit directions as written, onto S's
# directions in place: each becomes Pŵ/‖Pŵ‖ and its magnitude μ‖Pŵ‖, the
# same term of the penalized dual. Nothing to do without equalities; a
# source with no part on S's directions is refused.
function _sourcesOntoEqualities!(L::Lagrangian{T, RealT},
                                 columns::UnitRange{Int}
                                 )::Nothing where {T, RealT}
    projector = L.projector
    (projector === nothing || isempty(columns)) && return nothing
    Ŵ = view(L.Ŵ, :, columns)
    _ontoEqualities!(Ŵ, projector, false)
    ν = RealT.(_columnNorms(Ŵ))
    all(x -> isfinite(x) && x > 0, ν) || throw(ArgumentError(
        "a wall source has no part on the directions of S, where the " *
        "objective's equalities hold; leave it out"))
    Ŵ .*= _deviceRow(L.Ŵ, inv.(ν))
    view(L.μ, columns) .*= ν
    return nothing
end

# The three Grams of a solved slot, Hermitian (G symmetrized).
function _wallGrams(L::Lagrangian{T},
                    s::_EvalSlot)::NTuple{3, Matrix{T}} where {T}
    K = length(L.μ)
    K == 0 && return zeros(T, 0, 0), zeros(T, 0, 0), zeros(T, 0, 0)
    Ŵ, Ŷ = view(L.Ŵ, :, 1:K), view(s.Ŷ, :, 1:K)
    hermitian(X) = (X .+ X') ./ 2
    return hermitian(Array(multiply(Ŵ', Ŷ))),
           hermitian(Array(multiply(Ŷ', Ŷ))),
           hermitian(Array(multiply(Ŵ', Ŵ)))
end

# The pencil G c = θ M c on M's numerical range (`_gramRange`), reduced
# there: C = D⁻¹ V Λ^{-1/2} Z with CᴴMC = I. Returns (θ ascending, C, the
# number dropped). On the host.
function _ritzPencil(G::AbstractMatrix{T}, M::AbstractMatrix{T},
                     tolerance::Real)::Tuple where {T}
    RealT = real(T)
    K = size(M, 1)
    K == 0 && return RealT[], zeros(T, 0, 0), 0
    (all(isfinite, G) && all(isfinite, M)) || throw(ArgumentError(
        "the fields are not finite; solve the slot at multipliers where " *
        "A_λ is nonsingular"))
    scale, B = _gramRange(M, tolerance)
    Gs = scale .* G .* transpose(scale)
    H = multiply(B', multiply(Gs, B))
    θ, Z = hermitianEigen((H .+ H') ./ 2)
    return collect(RealT, θ), scale .* multiply(B, Z), K - size(B, 2)
end

# The numerical range of a Gram M = XᴴX (K ≥ 1 columns): M scaled to unit
# diagonal, D⁻¹MD⁻¹ = VΛVᴴ, and its eigenvalues at most `tolerance` times the
# largest dropped. Returns (the scale D⁻¹'s diagonal, B = VΛ^{-1/2} on the
# rest): the columns of X D⁻¹B are orthonormal and span X's numerical range.
function _gramRange(M::AbstractMatrix{T}, tolerance::Real)::Tuple where {T}
    RealT = real(T)
    norms = sqrt.(max.(real.([M[i, i] for i in axes(M, 1)]), zero(RealT)))
    scale = [d > 0 ? inv(d) : zero(RealT) for d in norms]
    Ms = scale .* M .* transpose(scale)
    λ, V = hermitianEigen(Ms)
    largest = maximum(λ)
    keep = largest > 0 ? findall(>(tolerance * largest), λ) : Int[]
    return scale, V[:, keep] ./ transpose(sqrt.(λ[keep]))
end

# The Ritz pairs of A_λ on the span of the fields of `sources`, in two
# passes: the pencil from the Grams, then the pencil again from the vectors,
# Q = ŶC and P = ŴC = A_λQ formed on the device with QᴴQ ≈ I and QᴴP, whose
# conditioning is the Ritz values' rather than the square of the fields'
# (Cholesky QR's second step); and the residuals ‖Pzᵢ − θᵢQzᵢ‖ from the
# vectors. Returns (θ, C, residuals, dependent), C with a row per source in
# `sources`. `grams`, the slot's (G, M, N) when the caller has them;
# `residuals = false` skips the residuals (empty), for callers that need only
# the pairs.
function _wallRitz(L::Lagrangian{T, RealT}, s::_EvalSlot,
                   sources::AbstractVector{<:Integer}, tolerance::Real,
                   workspace::Workspace; grams = nothing,
                   residuals::Bool = true)::Tuple where {T, RealT}
    K, n = length(L.μ), L.objective.n
    G, M, _ = grams === nothing ? _wallGrams(L, s) : grams
    θ₁, C₁, dependent = _ritzPencil(G[sources, sources], M[sources, sources],
                                    tolerance)
    r = length(θ₁)
    r == 0 && return θ₁, C₁, RealT[], dependent
    first = _onDeviceOf(L.Ŵ, _padRows(C₁, sources, K))
    Q = workspaceArray(workspace, (:walls, :ritzVectors), L.Ŵ, T, n, r)
    P = workspaceArray(workspace, (:walls, :ritzImages), L.Ŵ, T, n, r)
    multiply!(Q, view(s.Ŷ, :, 1:K), first)
    multiply!(P, view(L.Ŵ, :, 1:K), first)
    hermitian(X) = (X .+ X') ./ 2
    θ, Z, again = _ritzPencil(hermitian(Array(multiply(Q', P))),
                              hermitian(Array(multiply(Q', Q))), tolerance)
    r₂ = length(θ)
    r₂ == 0 && return θ, zeros(T, length(sources), 0), RealT[], r
    residuals || return θ, multiply(C₁, Z), RealT[], dependent + again
    second = _onDeviceOf(L.Ŵ, Z)
    Q₂ = workspaceArray(workspace, (:walls, :ritzVectors2), L.Ŵ, T, n, r₂)
    R = workspaceArray(workspace, (:walls, :ritzResidual), L.Ŵ, T, n, r₂)
    multiply!(Q₂, Q, second)
    multiply!(R, P, second)
    R .-= Q₂ .* _deviceRow(L.Ŵ, collect(RealT, θ))
    return θ, multiply(C₁, Z), RealT.(_columnNorms(R)),
           dependent + again
end

# Coefficients on the sources `sources` as rows of a K-row matrix, zero
# elsewhere: products with all K columns stay contiguous on a device.
function _padRows(C::AbstractMatrix{T}, sources::AbstractVector{<:Integer},
                  K::Integer)::Matrix{T} where {T}
    sources == 1:K && return Matrix{T}(C)
    padded = zeros(T, K, size(C, 2))
    padded[sources, :] .= C
    return padded
end

# That slot `evalSlot` holds fields of the current sources (`_holdsFields`:
# solved, or held across a reset of the quadratic), or the error that says it
# must be solved.
function _needFields(L::Lagrangian, evalSlot::Integer,
                     operation::String)::Nothing
    s = L.evalSlots[evalSlot]
    _holdsFields(L, s) ||
        throw(StaleEvalSlotError(evalSlot, s.stage, :solved, operation))
    return nothing
end

function _checkSources(L::Lagrangian,
                       sources::AbstractVector{<:Integer})::Nothing
    K = length(L.μ)
    (allunique(sources) && all(k -> 1 <= k <= K, sources)) ||
        throw(ArgumentError(
            "sources = $sources must be distinct indices of the $K wall " *
            "sources"))
    return nothing
end

# The weighted cross Grams of fields Y (n × K′) at a solved slot:
# Hλ = Σⱼ mⱼ YᴴA_jY over the active terms and the objective's H₀ = YᴴA₀Y,
# Hermitian, on the host. Σⱼ mⱼA_j = A_λ − A₀, so real(vᴴHλv) is what
# dropping the field Yv moves the gap term λᵀe by, and −2Re(Hλ[k, l]) what
# packing fields k and l moves it by. Hλ is YᴴA_{Q(m)}Y for the terms' sum
# Q(m) = Σⱼ mⱼqⱼ at the slot's multipliers, assembled without the objective
# as a direction's quadratic is (`_termSum!`, in storage of its own, the
# Lagrangian's `scratch`), so that a stiff objective does not cancel against
# the constraints (developer notes §10): one product per field, and unless
# `objective = false` (H₀ is then empty) one with the objective.
function _termCrossGrams(L::Lagrangian{T}, s::_EvalSlot, Y::AbstractMatrix,
                         workspace::Workspace;
                         objective::Bool = true)::Tuple where {T}
    K′ = size(Y, 2)
    K′ == 0 && return zeros(T, 0, 0), zeros(T, 0, 0)
    Q = _termSum!(_termStructure!(L.scratch, L, _workspaceIndex(L, workspace)),
                  L, s.multipliers)
    AY = workspaceArray(workspace, (:walls, :termProduct), Y, T, size(Y)...)
    applyA!(AY, Q, Y)
    Hλ = Array(multiply(Y', AY))
    objective || return (Hλ .+ Hλ') ./ 2, zeros(T, 0, 0)
    AY = workspaceArray(workspace, (:walls, :objectiveProduct), Y, T,
                        size(Y)...)
    applyA!(AY, L.objective, Y)
    H₀ = Array(multiply(Y', AY))
    return (Hλ .+ Hλ') ./ 2, (H₀ .+ H₀') ./ 2
end

# The cross pairings of a family without its own function: closed forms for
# the built-in structures, by their errors function's type, and otherwise
# the polarization of the point errors.

# DiagonalFamily: A_{f,i} = d₀ᵢeᵢeᵢᴴ, so the pairing is d₀ᵢRe(ȳₖᵢyₗᵢ).
function _crossPairings!(P::AbstractMatrix, errors::_DiagonalErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    for k in 1:K
        maxima = vec(Array(_columnMaxima(_diagonalCross, errors.d₀,
                                         view(Y, :, k), view(Y, :, k:K))))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# ProductFamily: −yᴴA_{f,i}y = Re[conj(sᵢyᵢ)(aᴴy)], yᵢ on the written rows,
# so the cross pairing is
# −Re[conj(sᵢyₖᵢ)(aᴴyₗ) + conj(sᵢyₗᵢ)(aᴴyₖ)]/2, from the K inner products
# aᴴyₖ and entrywise products.
function _crossPairings!(P::AbstractMatrix, errors::_ProductErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K, rows = size(Y, 2), errors.rows
    h = vec(Array(_columnSums(_innerTerm, errors.a, Y)))     # aᴴyₖ
    for k in 1:K
        maxima = vec(Array(_columnMaxima(_productCross, errors.s,
                                         view(Y, rows, k), h[k],
                                         view(Y, rows, k:K),
                                         _deviceRow(Y, h[k:K]))))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# DifferenceFamily: A_{f,m} = (e_a − e_b)(e_a − e_b)ᴴ, so the pairing is
# Re(conj(Δₖ)Δₗ) with Δₖ = yₖ[a_m] − yₖ[b_m], the M × K differences formed
# once.
function _crossPairings!(P::AbstractMatrix, errors::_DifferenceErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    Δ = workspaceArray(workspace, (:walls, :differences), Y, eltype(Y),
                       family.count, K)
    Δ .= view(Y, errors.aEnds, :) .- view(Y, errors.bEnds, :)
    for k in 1:K
        maxima = vec(Array(_columnMaxima(_diagonalCross, true, view(Δ, :, k),
                                         view(Δ, :, k:K))))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# PointwiseFamily: with constraint i, the fields y = yₖ and y′ = yₗ pair to
# −Re(Σ_b d_{b,i} conj(y_{b,i})y′_{b,i}
#     + Σ_{(a,b)} [conj(y_{a,i})ξ_{ab,i}y′_{b,i}
#                  + conj(y_{b,i})conj(ξ_{ab,i})y′_{a,i}])
# over the blocks b and the coupled pairs (a, b), summed from the blocks'
# coordinates (gathered from the rows for a mixed family) into the columns
# l ≥ k of a workspace.
function _crossPairings!(P::AbstractMatrix, errors::_PointwiseErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    (; D, pairs, Ξ) = errors
    Z = _pointwiseCoordinates(errors, Y)
    block(j::Integer)::AbstractMatrix = _pointwiseBlock(Z, errors, j)
    sums = workspaceArray(workspace, (:walls, :pointwiseCross), Y,
                          promote_type(eltype(Z), eltype(Ξ)), family.count, K)
    for k in 1:K
        W = fill!(view(sums, :, k:K), 0)
        for b in axes(D, 2)
            W .+= view(D, :, b) .* conj.(view(block(b), :, k)) .*
                  view(block(b), :, k:K)
        end
        for (p, (a, b)) in enumerate(pairs)
            ξ = view(Ξ, :, p)
            W .+= conj.(view(block(a), :, k)) .* ξ .* view(block(b), :, k:K) .+
                  conj.(view(block(b), :, k)) .* conj.(ξ) .*
                  view(block(a), :, k:K)
        end
        maxima = vec(Array(_columnMaxima(_absReal, W)))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# ScalarConstraint: one constraint, |Re(YᴴAY)|.
function _crossPairings!(P::AbstractMatrix, errors::_ScalarErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    AY = workspaceArray(workspace, (:walls, :scalarProduct), Y,
                        promote_type(eltype(errors.q), eltype(Y)), size(Y)...)
    applyA!(AY, errors.q, Y)
    H = Array(multiply(Y', AY))
    P .= abs.(real.(H .+ H')) ./ 2
    return P
end

# LiftedFamily: the fields k and l pair under a copy as their homogeneous
# columns do under Q̂ᵢ, half the first of each with the second of the other
# (`_addLiftedPairings!`, src/qcqp/families.jl), summed into the columns
# l ≥ k of a workspace.
function _crossPairings!(P::AbstractMatrix, errors::_LiftedErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    data = errors.data
    sums = workspaceArray(workspace, (:walls, :liftedCross), Y,
                          promote_type(real(eltype(Y)), eltype(data.c)),
                          family.count, K)
    for k in 1:K
        W = fill!(view(sums, :, k:K), 0)
        _addLiftedPairings!(W, data, _liftedColumns(data, view(Y, :, k), 0),
                            _liftedColumns(data, view(Y, :, k:K), 0))
        maxima = vec(Array(_columnMaxima(abs, W)))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# RuleFamily: the fields k and l pair under Q̂ᵢ through their ports'
# values, from one product with each port on Y (`_addRulePairing!`,
# src/qcqp/families.jl), summed into the columns l ≥ k of a workspace; and
# a rule family's lifted copies through the ports' values of their two
# sides (`_addRuleLiftedPairings!`).
function _crossPairings!(P::AbstractMatrix, errors::_RuleErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    data = errors.data
    side = _ruleSide(data, Y, zero(real(eltype(Y))))
    pair!(W, k, K)::AbstractMatrix =
        _addRulePairing!(W, data, 1, _sideColumns(side, k:k),
                         _sideColumns(side, k:K))
    return _crossPairingsBy!(P, pair!, family, Y, workspace)
end

function _crossPairings!(P::AbstractMatrix,
                         errors::_LiftedErrors{<:_RuleLiftedData}, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    data = errors.data
    a, b = _ruleLiftedSides(data, Y, zero(real(eltype(Y))))
    pair!(W, k, K)::AbstractMatrix = _addRuleLiftedPairings!(
        W, data.rule, (_sideColumns(a, k:k), _sideColumns(b, k:k)),
        (_sideColumns(a, k:K), _sideColumns(b, k:K)))
    return _crossPairingsBy!(P, pair!, family, Y, workspace)
end

# The cross pairings from `pair!(W, k, K)`, which adds the pairings of field
# k with the fields k to K into the n_f × (K − k + 1) W: their largest
# magnitudes over the constraints.
function _crossPairingsBy!(P::AbstractMatrix, pair!::F, family,
                           Y::AbstractMatrix,
                           workspace::Workspace)::AbstractMatrix where {F}
    K = size(Y, 2)
    sums = workspaceArray(workspace, (:walls, :ruleCross), Y,
                          real(eltype(Y)), family.count, K)
    for k in 1:K
        W = fill!(view(sums, :, k:K), 0)
        pair!(W, k, K)
        maxima = vec(Array(_columnMaxima(abs, W)))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# DefinitionFamily: −yᴴA_{f,i}y = −Re[conj(ξᵢ)(wᵀξ)] for a field (ξ, η), a
# product family's form with s = 1 on x's rows, so the cross pairing is
# |Re[conj(ξₖᵢ)(wᵀξₗ) + conj(ξₗᵢ)(wᵀξₖ)]|/2. For the complex lift the
# fields pair to −[ξₖᵢ(ξₗᴴw) + ξₗᵢ(ξₖᴴw)]/2, the conjugate of the same sum
# with wᴴξ: its real and imaginary parts, the larger of the two.
function _crossPairings!(P::AbstractMatrix, errors::_DefinitionErrors,
                         family, x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K, w = size(Y, 2), errors.w
    rows = 1:length(w)
    h = vec(Array(_columnSums(_innerTerm, w, view(Y, rows, :))))   # wᵀξₖ
    cross = errors.complex ? _complexProductCross : _productCross
    for k in 1:K
        maxima = vec(Array(_columnMaxima(cross, true,
                                         view(Y, rows, k), h[k],
                                         view(Y, rows, k:K),
                                         _deviceRow(Y, h[k:K]))))
        P[k, k:K] .= maxima
        P[k:K, k] .= maxima
    end
    return P
end

# Any other family: Re(yₖᴴA_{f,i}yₗ) = (eₖ + eₗ − e_{k+l})/2 from the point
# errors e of the fields alone and of their sums, one call of errors! per k
# with the K − k sums.
function _crossPairings!(P::AbstractMatrix, errors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    RealT = real(eltype(Y))
    single = workspaceArray(workspace, (:walls, :crossErrors), Y, RealT,
                            family.count, 1 + K)
    errors(single, x, Y)
    alone = view(single, :, 2:1+K)
    diagonal = vec(Array(_columnMaxima(abs, alone)))
    foreach(k -> P[k, k] = diagonal[k], 1:K)
    for k in 1:K-1
        m = K - k
        sums = workspaceArray(workspace, (:walls, :pairFields), Y,
                              eltype(Y), size(Y, 1), m)
        sums .= view(Y, :, k:k) .+ view(Y, :, k+1:K)
        pairs = workspaceArray(workspace, (:walls, :pairErrors), Y, RealT,
                               family.count, 1 + m)
        errors(pairs, x, sums)
        maxima = vec(Array(_columnMaxima(_polarized, view(alone, :, k:k),
                                         view(alone, :, k+1:K),
                                         view(pairs, :, 2:1+m))))
        P[k, k+1:K] .= maxima
        P[k+1:K, k] .= maxima
    end
    return P
end

_diagonalCross(d::Real, a::Number, b::Number)::Real = abs(d * real(conj(a) * b))
_productCross(s::Number, yₖ::Number, hₖ::Number, yₗ::Number,
              hₗ::Number)::Real =
    abs(real(conj(s * yₖ) * hₗ + conj(s * yₗ) * hₖ)) / 2
function _complexProductCross(s::Number, yₖ::Number, hₖ::Number, yₗ::Number,
                              hₗ::Number)::Real
    z = conj(s * yₖ) * hₗ + conj(s * yₗ) * hₖ
    return max(abs(real(z)), abs(imag(z))) / 2
end
_polarized(eₖ::Real, eₗ::Real, eₖₗ::Real)::Real = abs(eₖ + eₗ - eₖₗ) / 2
_absReal(z::Number)::Real = abs(real(z))

# The cross pairings from a family's own pairings!: the largest magnitude
# over its constraints of each entry of the wall–wall block.
function _crossPairingsFrom!(host::AbstractMatrix, family::ConstraintFamily,
                             x::AbstractVector, Y::AbstractMatrix,
                             workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    P = workspaceArray(workspace, (:walls, :ownPairings), Y, eltype(host),
                       family.count, 1 + K, 1 + K)
    family.pairings!(P, x, Y)
    block = _reducible(view(P, :, 2:1+K, 2:1+K))
    host .= reshape(Array(maximum(abs, block; dims = 1)), K, K)
    return host
end

# Family f's pairings at the rows x and Y of its blocks: its own function,
# and otherwise the closed form or the polarization (`_pairings!`).
function _familyPairings!(P::AbstractArray, family::ConstraintFamily,
                          x::AbstractVector, Y::AbstractMatrix,
                          workspace::Workspace)::AbstractArray
    family.pairings! === nothing ||
        return (family.pairings!(P, x, Y); P)
    return _pairings!(P, family.errors!, family, x, Y, workspace)
end

# The pairings of a family without its own function. The diagonal of each
# P[i, :, :] is the point errors, from `errors` itself, so that it is
# errors!'s to the bit; the strict upper triangle is the built-in
# structure's closed form, by its errors function's type, or otherwise the
# polarization of the point errors (`_upperPairings!`), and the lower one
# its copy, so that P is symmetric to the bit.
function _pairings!(P::AbstractArray, errors, family, x::AbstractVector,
                    Y::AbstractMatrix, workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    E = workspaceArray(workspace, (:walls, :pairingErrors), Y, eltype(P),
                       family.count, 1 + K)
    errors(E, x, Y)
    _upperPairings!(P, errors, family, x, Y, workspace)
    for j in 1:1+K
        view(P, :, j, j) .= view(E, :, j)
        j <= K || continue
        row = workspaceArray(workspace, (:walls, :pairingRow), Y, eltype(P),
                             family.count, 1 + K - j)
        row .= view(P, :, j, j+1:1+K)
        view(P, :, j+1:1+K, j) .= row
    end
    return P
end

# DiagonalFamily: Q̂ᵢ joins the homogeneous coordinate and xᵢ alone,
# [c₀ᵢ conj(b₀ᵢ); b₀ᵢ −d₀ᵢ], so the point–wall pairing is
# Re(conj(b₀ᵢ − d₀ᵢxᵢ)yₗᵢ) and the wall–wall one −d₀ᵢRe(ȳₖᵢyₗᵢ).
function _upperPairings!(P::AbstractArray, errors::_DiagonalErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    (; b₀, d₀) = errors
    K = size(Y, 2)
    K == 0 && return P
    view(P, :, 1, 2:1+K) .= real.(conj.(b₀ .- d₀ .* x) .* Y)
    for k in 1:K-1
        view(P, :, 1+k, 2+k:1+K) .=
            .-d₀ .* real.(conj.(view(Y, :, k)) .* view(Y, :, k+1:K))
    end
    return P
end

# ProductFamily: qᵢ = Re[conj(uᵢ(ẑ))v(ẑ)] with the two affine forms written
# homogeneously, uᵢ(ẑ) = sᵢzᵢ + tᵢz₀ (zᵢ on the written rows) and
# v(ẑ) = aᴴz + αz₀, so the pairing of ẑₖ and ẑₗ is
# Re[conj(uᵢ(ẑₖ))v(ẑₗ) + conj(uᵢ(ẑₗ))v(ẑₖ)]/2: from the 1 + K inner
# products v(ẑₖ), aᴴx + α and aᴴyₖ, and entrywise products.
function _upperPairings!(P::AbstractArray, errors::_ProductErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    (; s, t, a, α, rows) = errors
    K = size(Y, 2)
    K == 0 && return P
    v₀ = _sumOf(_innerTerm, a, x) + α                    # aᴴx + α
    v = vec(Array(_columnSums(_innerTerm, a, Y)))        # aᴴyₖ
    W = view(Y, rows, :)
    view(P, :, 1, 2:1+K) .= real.(conj.(s .* view(x, rows) .+ t) .*
                                  _deviceRow(Y, v) .+
                                  conj.(s .* W) .* v₀) ./ 2
    for k in 1:K-1
        view(P, :, 1+k, 2+k:1+K) .=
            real.(conj.(s .* view(W, :, k)) .* _deviceRow(Y, v[k+1:K]) .+
                  conj.(s .* view(W, :, k+1:K)) .* v[k]) ./ 2
    end
    return P
end

# DifferenceFamily: Q̂_m = −(e_a − e_b)(e_a − e_b)ᴴ, with no constant or
# linear part, so the pairing of ẑₖ and ẑₗ is −Re(conj(Δₖ)Δₗ) with
# Δₖ = zₖ[a_m] − zₖ[b_m], the point's column included: the M × (1 + K)
# differences formed once.
function _upperPairings!(P::AbstractArray, errors::_DifferenceErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    K == 0 && return P
    Δ = workspaceArray(workspace, (:walls, :pairingDifferences), Y,
                       promote_type(eltype(x), eltype(Y)), family.count,
                       1 + K)
    view(Δ, :, 1) .= view(x, errors.aEnds) .- view(x, errors.bEnds)
    view(Δ, :, 2:1+K) .= view(Y, errors.aEnds, :) .- view(Y, errors.bEnds, :)
    for k in 1:K
        view(P, :, k, k+1:1+K) .=
            .-real.(conj.(view(Δ, :, k)) .* view(Δ, :, k+1:1+K))
    end
    return P
end

# PointwiseFamily: Q̂ᵢ joins the homogeneous coordinate and the i-th
# coordinates of the family's blocks, so the pairing of the columns zⱼ and
# zₗ of Ẑ = [x Y] is −Re(zⱼᴴAᵢzₗ), with
#     uᴴAᵢv = Σ_b d_{b,i} conj(u_{b,i})v_{b,i}
#             + Σ_{(a,b)} [conj(u_{a,i})ξ_{ab,i}v_{b,i}
#                          + conj(u_{b,i})conj(ξ_{ab,i})v_{a,i}],
# and the point's row adds the linear part, Re(Σ_b conj(b_{b,i})y_{l,b,i}):
# from the blocks' coordinates of Ẑ (gathered from the rows for a mixed
# family), summed into the columns l > j of a workspace.
function _upperPairings!(P::AbstractArray, errors::_PointwiseErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    K == 0 && return P
    (; B, D, pairs, Ξ) = errors
    columns = workspaceArray(workspace, (:walls, :pointwiseColumns), Y,
                             promote_type(eltype(x), eltype(Y)), length(x),
                             1 + K)
    view(columns, :, 1) .= x
    view(columns, :, 2:1+K) .= Y
    Z = _pointwiseCoordinates(errors, columns)
    block(j::Integer)::AbstractMatrix = _pointwiseBlock(Z, errors, j)
    sums = workspaceArray(workspace, (:walls, :pointwisePairings), Y,
                          promote_type(eltype(Z), eltype(B), eltype(Ξ)),
                          family.count, K)
    for j in 1:K
        W = fill!(view(sums, :, j:K), 0)          # Ẑ's columns j + 1 … 1 + K
        for b in axes(D, 2)
            W .-= view(D, :, b) .* conj.(view(block(b), :, j)) .*
                  view(block(b), :, j+1:1+K)
        end
        for (p, (a, b)) in enumerate(pairs)
            ξ = view(Ξ, :, p)
            W .-= conj.(view(block(a), :, j)) .* ξ .*
                  view(block(b), :, j+1:1+K) .+
                  conj.(view(block(b), :, j)) .* conj.(ξ) .*
                  view(block(a), :, j+1:1+K)
        end
        if j == 1
            for b in axes(B, 2)
                W .+= conj.(view(B, :, b)) .* view(block(b), :, 2:1+K)
            end
        end
        view(P, :, j, j+1:1+K) .= real.(W)
    end
    return P
end

# ScalarConstraint: one constraint, H = ẐᴴQ̂Ẑ for the lifted columns
# Ẑ = [ẑ₀ … ẑ_K] from one product with Q̂ (hMul!), on the host, its real
# part's two triangles averaged.
function _upperPairings!(P::AbstractArray, errors::_ScalarErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    K == 0 && return P
    q = errors.q
    T = promote_type(eltype(q), eltype(x), eltype(Y))
    n = length(x)
    top = fill!(workspaceArray(workspace, (:walls, :scalarTop), Y, T, 1 + K),
                0)
    fill!(view(top, 1:1), 1)
    body = workspaceArray(workspace, (:walls, :scalarBody), Y, T, n, 1 + K)
    view(body, :, 1) .= x
    view(body, :, 2:1+K) .= Y
    Ĝ = Lifted(workspaceArray(workspace, (:walls, :scalarProductTop), Y, T,
                              1 + K),
               workspaceArray(workspace, (:walls, :scalarProduct), Y, T, n,
                              1 + K))
    hMul!(Ĝ, q, Lifted(top, body))
    # Ẑ's top row is (1, 0, …, 0): it adds Q̂Ẑ's top row to H's first.
    H = Array(multiply(body', Ĝ.body))
    view(H, 1, :) .+= Array(Ĝ.top)
    P .= _onDeviceOf(P, reshape(real.(H .+ H') ./ 2, 1, 1 + K, 1 + K))
    return P
end

# LiftedFamily: the moment's columns k and l pair under a copy as their
# homogeneous columns do under Q̂ᵢ (`_addLiftedPairings!`), the point's
# first column with the top entry 1 and a field's with 0.
function _upperPairings!(P::AbstractArray, errors::_LiftedErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    K == 0 && return P
    data = errors.data
    _addLiftedPairings!(fill!(view(P, :, 1, 2:1+K), 0), data,
                        _liftedColumns(data, x, 1),
                        _liftedColumns(data, Y, 0))
    for k in 1:K-1
        _addLiftedPairings!(fill!(view(P, :, 1 + k, 2+k:1+K), 0), data,
                            _liftedColumns(data, view(Y, :, k), 0),
                            _liftedColumns(data, view(Y, :, k+1:K), 0))
    end
    return P
end

# RuleFamily: the moment's columns pair under Q̂ᵢ through their ports'
# values, from one product with each port on [x Y] (`_addRulePairing!`),
# the point's column with the top entry 1 and a field's with 0; and a rule
# family's lifted copies through those of their two sides
# (`_addRuleLiftedPairings!`).
function _upperPairings!(P::AbstractArray, errors::_RuleErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    K == 0 && return P
    data = errors.data
    side = _ruleSide(data, _withPoint(x, Y), _topRow(Y))
    for k in 1:K
        _addRulePairing!(fill!(view(P, :, k, k+1:1+K), 0), data, 1,
                         _sideColumns(side, k:k),
                         _sideColumns(side, k+1:1+K))
    end
    return P
end

function _upperPairings!(P::AbstractArray,
                         errors::_LiftedErrors{<:_RuleLiftedData}, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    K == 0 && return P
    data = errors.data
    a, b = _ruleLiftedSides(data, _withPoint(x, Y), _topRow(Y))
    for k in 1:K
        _addRuleLiftedPairings!(
            fill!(view(P, :, k, k+1:1+K), 0), data.rule,
            (_sideColumns(a, k:k), _sideColumns(b, k:k)),
            (_sideColumns(a, k+1:1+K), _sideColumns(b, k+1:1+K)))
    end
    return P
end

# DefinitionFamily: q̂ᵢ(ẑ) = Re[conj(z₀)ηᵢ − conj(ξᵢ)(wᵀξ)] for ẑ = (z₀, ξ, η),
# so the columns k and l pair to
# Re[conj(z₀ₖ)ηₗᵢ + conj(z₀ₗ)ηₖᵢ − conj(ξₖᵢ)(wᵀξₗ) − conj(ξₗᵢ)(wᵀξₖ)]/2,
# with z₀ = 1 for the point's column and 0 for a field's. For the complex
# lift, q̂ᵢ(ẑ) = z₀ηᵢ − ξᵢ(ξᴴw), real-bilinear in the realified rows: the
# real and imaginary parts of [z₀ₖηₗᵢ + z₀ₗηₖᵢ − ξₖᵢ(ξₗᴴw) − ξₗᵢ(ξₖᴴw)]/2.
function _upperPairings!(P::AbstractArray, errors::_DefinitionErrors, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K, w = size(Y, 2), errors.w
    K == 0 && return P
    nx = length(w)
    ξ₀, ξ = view(x, 1:nx), view(Y, 1:nx, :)
    if errors.complex
        re, im = 1:nx, nx+1:2nx
        t₀ = _sumOf(_innerTerm, ξ₀, w)                   # xᴴw
        t = _columnSums(_innerTerm, ξ, w)                # ξₗᴴw, 1 × K
        η = view(Y, nx+1:2nx, :)
        view(P, re, 1, 2:1+K) .= real.(η .- ξ₀ .* t .- ξ .* t₀) ./ 2
        view(P, im, 1, 2:1+K) .= imag.(η .- ξ₀ .* t .- ξ .* t₀) ./ 2
        for k in 1:K-1
            later = k+1:K
            ξₖ, tₖ = view(ξ, :, k), view(t, :, k)
            view(P, re, 1 + k, 1 .+ later) .=
                .-real.(ξₖ .* view(t, :, later) .+ view(ξ, :, later) .* tₖ) ./ 2
            view(P, im, 1 + k, 1 .+ later) .=
                .-imag.(ξₖ .* view(t, :, later) .+ view(ξ, :, later) .* tₖ) ./ 2
        end
        return P
    end
    t₀ = _sumOf(_innerTerm, w, ξ₀)                       # wᵀx
    t = _columnSums(_innerTerm, w, ξ)                    # wᵀξₗ, 1 × K
    view(P, :, 1, 2:1+K) .= real.(view(Y, nx+1:2nx, :) .- conj.(ξ₀) .* t .-
                                  conj.(ξ) .* t₀) ./ 2
    for k in 1:K-1
        later = k+1:K
        view(P, :, 1 + k, 1 .+ later) .=
            .-real.(conj.(view(ξ, :, k)) .* view(t, :, later) .+
                    conj.(view(ξ, :, later)) .* view(t, :, k)) ./ 2
    end
    return P
end

# Any other family: the polarization of its point errors. The point–wall
# pairings from the point's column at the shifted points x ± tₗyₗ,
# (qᵢ(x + tₗyₗ) − qᵢ(x − tₗyₗ))/(4tₗ), with tₗ = max(1, ‖x‖/‖yₗ‖), so that a
# small field is not lost beside the point; the wall–wall ones from the unit
# fields ŷₖ = yₖ/‖yₖ‖ and their sums, ‖yₖ‖‖yₗ‖(E(ŷₖ + ŷₗ) − E(ŷₖ) − E(ŷₗ))/2,
# so that graded fields round at their own scales, one call of errors! per k
# with the K − k sums (norms on the family's rows). Each rounds at ε times
# the constraints' terms at the points it evaluates (developer notes §10).
function _upperPairings!(P::AbstractArray, errors, family, x::AbstractVector,
                         Y::AbstractMatrix,
                         workspace::Workspace)::AbstractArray
    K = size(Y, 2)
    K == 0 && return P
    RealT = real(eltype(Y))
    norms = RealT.(_columnNorms(Y))
    pointNorm = sqrt(RealT(_sumOf(abs2, x)))
    none = workspaceArray(workspace, (:walls, :noFields), Y, eltype(Y),
                          size(Y, 1), 0)
    shifted = workspaceArray(workspace, (:walls, :shiftedPoint), Y,
                             promote_type(eltype(x), eltype(Y)), length(x))
    above = workspaceArray(workspace, (:walls, :shiftedErrors, 1), Y,
                           eltype(P), family.count, 1)
    below = workspaceArray(workspace, (:walls, :shiftedErrors, 2), Y,
                           eltype(P), family.count, 1)
    for l in 1:K
        t = norms[l] > 0 ? max(one(RealT), pointNorm / norms[l]) : one(RealT)
        shifted .= x .+ t .* view(Y, :, l)
        errors(above, shifted, none)
        shifted .= x .- t .* view(Y, :, l)
        errors(below, shifted, none)
        view(P, :, 1, 1+l) .= (view(above, :, 1) .- view(below, :, 1)) ./
                              (4 * t)
    end
    unit = workspaceArray(workspace, (:walls, :unitFields), Y, eltype(Y),
                          size(Y)...)
    unit .= Y .* _deviceRow(Y, [ν > 0 ? inv(ν) : zero(RealT) for ν in norms])
    alone = workspaceArray(workspace, (:walls, :unitErrors), Y, eltype(P),
                           family.count, 1 + K)
    errors(alone, x, unit)
    for k in 1:K-1
        m = K - k
        sums = workspaceArray(workspace, (:walls, :unitSums), Y, eltype(Y),
                              size(Y, 1), m)
        sums .= view(unit, :, k:k) .+ view(unit, :, k+1:K)
        pairs = workspaceArray(workspace, (:walls, :unitSumErrors), Y,
                               eltype(P), family.count, 1 + m)
        errors(pairs, x, sums)
        view(P, :, 1+k, 2+k:1+K) .=
            (view(pairs, :, 2:1+m) .- view(alone, :, 1+k) .-
             view(alone, :, 2+k:1+K)) .*
            _deviceRow(Y, norms[k] .* norms[k+1:K] ./ 2)
    end
    return P
end
