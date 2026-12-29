# The bordered matrix's formation (developer notes §6, "The bordered
# matrix's formation"): the bound of the rounding of a bordered matrix as
# the working precision formed it, the same matrix formed again in the
# extended type, and the products with its pieces that both take.

# The rows of a bordered matrix B on the host that a count factors: all but
# those exactly zero that the bound E of its formation (`within`,
# `_countWithin`) does not reach, a zero row of E·1: there the matrix of the
# pieces has a zero row too.
function _countedRows(B::Matrix{T}, within)::Vector{Int} where {T}
    N = size(B, 1)
    zeroRow(i)::Bool = all(iszero, view(B, i, 1:i)) &&
                       all(iszero, view(B, i+1:N, i))
    zeroRows = findall(zeroRow, 1:N)
    isempty(zeroRows) && return collect(1:N)
    within === nothing && return setdiff(1:N, zeroRows)
    reach = within(ones(real(T), N))
    return sort!(vcat(setdiff(1:N, zeroRows),
                      filter(i -> reach[i] > 0, zeroRows)))
end

# z ↦ Ez on B's `rows` (z ≥ 0, a vector or the columns of a matrix, on the
# host, of any real type), for the bound E of the rounding with which the
# arithmetic of T formed the bordered matrix of `formation`'s pieces,
# equilibrated by `equilibration` (exactly: powers of two); nothing without
# pieces. `terms` as `_formationTimes` takes it.
_formationBound(::Nothing, equilibration, rows, ::Type)::Nothing = nothing
function _formationBound(formation::_Formation, equilibration::Vector,
                         rows::Vector{Int}, ::Type{T},
                         terms::Int = formation.terms)::Function where {T}
    N = length(equilibration)
    return function (z::AbstractVecOrMat)
        y = zeros(eltype(z), N, size(z, 2))
        y[rows, :] .= z
        y .*= equilibration
        x = _formationTimes(formation, T, y, terms)
        x .*= equilibration
        return z isa AbstractVector ? x[rows, 1] : x[rows, :]
    end
end

# Ez for the bound E on the rounding of the bordered matrix that the
# arithmetic of T forms from `formation`'s pieces (`_Formation`), before its
# equilibration, z ≥ 0 over its rows, a matrix's columns on the host
# (developer notes §6, "The bordered matrix's formation"), each sum of k
# rounded terms within
# γ_k = c/(1 − c), c = (a·k + b)ε, its terms' magnitudes
# (`_formationUnits`; relative to the terms, whose products must not leave
# the type's range: `_rangeExponent`):
#   - S's diagonal, dᵢ − σ, one subtraction: c_S ε|dᵢ − σ|;
#   - the core, −(G̃ + G̃ᴴ)/2 − Λ⁻¹ with G̃ the weighted Gram's product:
#     γ_K|U_rest|ᴴ|D_rest − σ|⁻¹|U_rest| (`_absWeightedGramTimes`), K the
#     sums' terms and runs (`terms`; more where a product with the matrix
#     takes them, `_formedTimes`), and c_Λ ε|Λᵢ⁻¹| on its diagonal;
#   - each product term (L, R), LᴴR's k = rows(L) terms, its Hermitian part
#     and its subtraction: γ_{k+1}(|L|ᴴ|R| + |R|ᴴ|L|)/2 at its columns, γ in
#     the product's own arithmetic (complex for a chunk in complex
#     coordinates, whose real part a real border takes);
# U_S is copied exactly. Where a group is on its stored columns (developer
# notes §6, "Factors not formed") its factors are stored·L, and the two
# products that take their place are bounded with it: the core is Lᴴ(G̃L)
# over the stored columns' weighted Gram, three sums in a row, within γ of
# K terms and of r, twice, on |L|ᴴ|U_rest|ᴴ|D_rest − σ|⁻¹|U_rest||L|
# (`_congruenceTerms`; the magnitudes with |L| on both sides are
# `_absWeightedGramTimes`'s), and its rows of U_S are the product U_S·L,
# within γ_r|U_S||L| (`_factorRows`).
function _formationTimes(formation::_Formation, ::Type{T}, z::AbstractMatrix,
                         terms::Int = formation.terms)::Matrix where {T}
    (; compressed, σ, S, dS, products) = formation
    Λ = compressed.Λhost
    a, b, unitS, unitΛ = _formationUnits(T)
    R = eltype(z)
    ε = eps(real(T))
    γ(k, a, b)::R = (c = (a * k + b) * R(ε); c / (1 - c))
    m, p = length(S), length(Λ)
    x = zeros(R, m + p, size(z, 2))
    unitsS = [unitS * R(ε) * abs(R(dᵢ) - R(σ)) for dᵢ in dS]
    x[1:m, :] .= unitsS .* view(z, 1:m, :)
    if p > 0
        core = z[m+1:m+p, :]
        unitsΛ = [isfinite(λ) ? unitΛ * R(ε) * abs(inv(R(λ))) : zero(R)
                  for λ in Λ]
        rotation = _congruenceTerms(compressed, a, b)
        x[m+1:m+p, :] .= γ(terms + 2 * rotation, a, b) .*
                         R.(_absWeightedGramTimes(formation, core)) .+
                         unitsΛ .* core
        if rotation > 0 && m > 0
            # The rows of U_S that are products with L.
            magnitudes = R.(_factorRows(compressed, S; magnitudes = true))
            x[1:m, :] .+= γ(rotation, a, b) .* (magnitudes * core)
            x[m+1:m+p, :] .+= γ(rotation, a, b) .*
                              (transpose(magnitudes) * view(z, 1:m, :))
        end
    end
    for (L, Rt, columns) in products
        # The product's own arithmetic: the working precision's, or for B
        # formed again (`_formedAgain`), the extended precision's.
        P = promote_type(eltype(L), eltype(Rt))
        real(P) == real(T) || (P = _extendedType(P))
        aP, bP = _formationUnits(P)
        x[columns, :] .+= γ(size(L, 1) + 1, aP, bP) / 2 .*
                          R.(_absProductTimes(L, Rt, z[columns, :]))
    end
    return x
end

# The rounded terms of a sum that a product with L takes, for a structure
# with a group on its stored columns: the most stored columns among those
# groups, and with them what stands for a sum's fixed part b in units of a
# term's a (`_formationUnits`), so that γ of K terms and twice these bounds
# the three sums of the core's congruence, (1 + γ_K)(1 + γ_r)² − 1. Zero
# where every group's factors are formed.
function _congruenceTerms(compressed::_Compressed, a::Real, b::Real)::Int
    widths = [size(group.stored, 2) for group in compressed.groups
              if group isa _StoredGroup]
    return isempty(widths) ? 0 : maximum(widths) + ceil(Int, b / a)
end

# The bordered matrix of `formation`'s pieces formed again in the element
# type TE (the extended precision's, `_certifiedNegativeInertia`), on the host,
# equilibrated by `equilibration` and restricted to `rows`: d, U_S, Λ and
# the product terms' L and R converted exactly, and B formed from them as
# `_borderedSystem` forms it (the weighted Gram row by row,
# `_weightedGramAgain`; a product's real part where B is real). Its own
# rounding is the formation bound's in the arithmetic of TE
# (`_formationTimes`).
function _formedAgain(formation::_Formation, equilibration::Vector,
                      rows::Vector{Int}, ::Type{TE})::Matrix{TE} where {TE}
    (; compressed, σ, S, dS, products) = formation
    Λ = compressed.Λhost
    RE = real(TE)
    m, p = length(S), length(Λ)
    B = zeros(TE, m + p, m + p)
    for k in 1:m
        B[k, k] = RE(dS[k]) - RE(σ)
    end
    if p > 0
        if m > 0
            US = _factorRows(compressed, S; wide = TE)
            B[1:m, m+1:m+p] .= US
            B[m+1:m+p, 1:m] .= US'
        end
        G = _weightedGramAgain(formation, TE)
        core = view(B, m+1:m+p, m+1:m+p)
        core .= .-(G .+ G') ./ 2
        for i in 1:p
            isfinite(Λ[i]) && (core[i, i] -= inv(RE(Λ[i])))
        end
    end
    for (L, R, columns) in products
        C = _extendedType(eltype(L)).(_onHost(L))' *
            _extendedType(eltype(R)).(_onHost(R))
        view(B, columns, columns) .-= TE <: Real ? real.(C .+ C') ./ 2 :
                                                  (C .+ C') ./ 2
    end
    B .= equilibration .* B .* transpose(equilibration)
    return B[rows, rows]
end

# The weighted Gram U_restᴴ(D_rest − σ)⁻¹U_rest of `formation`'s pieces in
# the element type TE (p × p, on the host), from the pairs of groups that may
# share a block, as `_weightedGram`.
function _weightedGramAgain(formation::_Formation,
                            ::Type{TE})::Matrix{TE} where {TE}
    (; compressed) = formation
    (; layout, groups) = compressed
    weights = _weightsAgain(formation, real(TE))
    p = length(compressed.Λhost)
    # Over the columns as they are stored, and then onto the factors by the
    # same congruence in TE (`_ontoFactors`): the same matrix where no
    # group is on its stored columns.
    stored = _storedRanges(groups)
    G = zeros(TE, _storedCount(groups), _storedCount(groups))
    pairs = length(groups) == 1 ? [(1, 1)] : compressed.pairs
    U = [_onHost(_storedColumns(group)) for group in groups]
    for (g, h) in pairs
        runs = _sharedRuns(layout, groups[g].support, groups[h].support)
        isempty(runs) && continue
        rowsOf = _globalRows(layout, groups[g].support)
        block = zeros(TE, size(U[g], 2), size(U[h], 2))
        for (rowsG, rowsH) in _panels(runs)
            _addTimes!(block, view(U[g], rowsG, :)',
                       weights[rowsOf[rowsG]] .* TE.(view(U[h], rowsH, :)))
        end
        G[stored[g], stored[h]] .= block
        g == h || (G[stored[h], stored[g]] .= block')
    end
    return _ontoFactors(groups, G, p; both = true, wide = TE)
end

# (dᵢ − σ)⁻¹ in the type RE on the coordinates that `formation`'s matrix
# eliminates (those of S̄, of `loose` for a border, with d finite), zero on
# the others, on the host.
function _weightsAgain(formation::_Formation,
                       ::Type{RE})::Vector{RE} where {RE}
    (; compressed, σ, small, loose) = formation
    d = _onHost(compressed.d)
    eliminated = .!_onHost(small) .& isfinite.(d)
    loose === nothing || (eliminated .&= _onHost(loose))
    return [on ? inv(RE(dᵢ) - RE(σ)) : zero(RE)
            for (on, dᵢ) in zip(eliminated, d)]
end

# KV in the element type TE, on the host, for the matrix K that
# `_formedAgain` would form of `formation`'s pieces (without product terms)
# with `equilibration`, and V on all of its rows, in O(npr) and without K:
# with v_S and η the rows of the scaled V on S and on the columns,
#
#     (D_S − σ)v_S + U_Sη     and     U_Sᴴv_S − U_restᴴ(D_rest − σ)⁻¹U_restη
#                                             − Λ⁻¹η.
function _formedTimes(formation::_Formation, equilibration::Vector,
                      V::Matrix, ::Type{TE})::Matrix{TE} where {TE}
    (; compressed, σ, S, dS) = formation
    (; layout, groups, Λhost) = compressed
    RE = real(TE)
    m, p, r = length(S), length(Λhost), size(V, 2)
    V = equilibration .* TE.(V)
    vS, η = V[1:m, :], V[m+1:m+p, :]
    weights = _weightsAgain(formation, RE)
    # The groups' columns as they are stored; a group on its stored columns
    # takes η through L, and its products back through Lᴴ, in TE.
    U = [_onHost(_storedColumns(group)) for group in groups]
    panels = [_panels(_sharedRuns(layout, group.support, _allBlocks(layout)))
              for group in groups]
    y = zeros(TE, length(weights), r)                       # Uη
    for (group, Ug, panelsg) in zip(groups, U, panels)
        onColumns = _ontoColumns(group, η[group.columns, :]; wide = TE)
        for (rowsU, rows) in panelsg
            _addTimes!(view(y, rows, :), view(Ug, rowsU, :), onColumns)
        end
    end
    KV = zeros(TE, m + p, r)
    KV[1:m, :] .= (RE.(dS) .- RE(σ)) .* vS .+ y[S, :]
    y .*= .-weights
    y[S, :] .= vS
    for (group, Ug, panelsg) in zip(groups, U, panels)
        if group isa _StoredGroup
            measured = zeros(TE, size(Ug, 2), r)
            for (rowsU, rows) in panelsg
                _addTimes!(measured, view(Ug, rowsU, :)', y[rows, :])
            end
            view(KV, m .+ group.columns, :) .+=
                _ontoFactors(group, measured; wide = TE)
            continue
        end
        for (rowsU, rows) in panelsg
            _addTimes!(view(KV, m .+ group.columns, :), view(Ug, rowsU, :)',
                       y[rows, :])
        end
    end
    KV[m+1:m+p, :] .-= [isfinite(λ) ? inv(RE(λ)) : zero(RE)
                        for λ in Λhost] .* η
    return equilibration .* KV
end

# |U_rest|ᴴ diag(w)|U_rest| z for the stacked groups' U of `formation`'s
# pieces, w = 1/|dᵢ − σ| on the eliminated coordinates and 0 elsewhere (as
# their rows of the weighted Gram's scratch, `_borderedSystem`): the
# magnitudes of the weighted Gram times the columns of z (p rows, on the
# host), in two products with |U| on the groups' device, O(np) a column.
# |U_g| takes the scratch of the group's weighted rows, which nothing reads
# once B is formed. For a matrix formed with its rows in runs, in those
# runs (`_absWeightedGramTimesInRuns`, src/solve/stages.jl).
function _absWeightedGramTimes(formation::_Formation,
                               z::AbstractMatrix)::Matrix
    formation.runs === nothing ||
        return _absWeightedGramTimesInRuns(formation, z)
    (; compressed, σ, small, loose, workspace) = formation
    (; layout, d, groups) = compressed
    RealT = eltype(d)
    w = _scratch(workspace, :formationWeights, d, RealT, length(d))
    if loose === nothing
        w .= ifelse.(.!small .& isfinite.(d), inv.(abs.(d .- σ)),
                     zero(RealT))
    else
        w .= ifelse.(loose .& .!small .& isfinite.(d), inv.(abs.(d .- σ)),
                     zero(RealT))
    end
    y = fill!(_scratch(workspace, :formationRows, d, RealT, length(d),
                       size(z, 2)), 0)
    magnitudes = [_scratch(workspace, (:weightedGroup, g),
                           _storedColumns(group), RealT,
                           size(_storedColumns(group))...)
                  for (g, group) in enumerate(groups)]
    runs = [_sharedRuns(layout, group.support, _allBlocks(layout))
            for group in groups]
    # z crosses to the device once and the groups' parts come back together
    # (`_allOnHost`): a transfer each way per call, not per group
    # (developer notes §9, "The direct methods on many groups"). Over the
    # columns as they are stored, between |L|z and |L|ᴴ of the result where
    # a group is on its stored columns.
    stored = _storedRanges(groups)
    zd = _onDeviceOf(d, _ontoColumns(groups, Matrix{RealT}(z);
                                     magnitudes = true))
    for (g, (group, A, groupRuns)) in enumerate(zip(groups, magnitudes, runs))
        A .= abs.(_storedColumns(group))
        zg = zd[stored[g], :]
        for (rowsU, rows) in groupRuns
            multiply!(view(y, rows, :), view(A, rowsU, :), zg, true, true)
        end
    end
    y .*= w
    parts = AbstractMatrix[]
    for (group, A, groupRuns) in zip(groups, magnitudes, runs)
        part = fill!(similar(A, RealT, size(A, 2), size(z, 2)), 0)
        for (rowsU, rows) in groupRuns
            multiply!(part, view(A, rowsU, :)', view(y, rows, :), true, true)
        end
        push!(parts, part)
    end
    out = zeros(RealT, size(z))
    for (group, part) in zip(groups, _allOnHost(parts))
        _setEntries!(out, group.columns, _ontoFactorsAbs(group, part))
    end
    return out
end

# out[rows, :] = part: a function of its own for parts read together, which
# come without a declared element type (`_allOnHost`).
_setEntries!(out::Matrix, rows, part::Array)::Matrix =
    (out[rows, :] .= part; out)

# |L|ᴴ(|R|z) + |R|ᴴ(|L|z) for a product term's L and R (k × c, on their
# device) and z ≥ 0 (c rows, on the host), on the host.
function _absProductTimes(L::AbstractMatrix, R::AbstractMatrix,
                          z::AbstractMatrix)::Matrix
    absL, absR = abs.(L), abs.(R)
    RealT = eltype(absL)
    zd = _onDeviceOf(absL, RealT.(z))
    return _onHost(multiply(absL', multiply(absR, zd))) .+
           _onHost(multiply(absR', multiply(absL, zd)))
end

# The constants of the formation's rounding in the arithmetic of T, in units
# of eps(T) (developer notes §6, "The bordered matrix's formation"): (a, b)
# of a sum's γ_k, (a·k + b)ε for k rounded terms and runs, and those of S's
# diagonal (c_S) and of Λᵢ⁻¹ on the core's diagonal (c_Λ). IEEE arithmetic
# and BigFloat's, rounded correctly, round an operation by u = ε/2, and a
# complex product's fused multiply–adds round each part twice. The
# operations of Float64's extended type are not rounded correctly: its
# sums and products are within 2u²(1 + 2u) and 8u² (u = 2⁻⁵³; Zhang and
# Aiken, 2025, the bounds of MultiFloats.jl's algorithms), and its
# reciprocal within 9u² by the count of its operations (developer notes §8,
# "The extended type's arithmetic"), which are 0.5, 2 and 2.25 of ε = 4u².
# So a weighted Gram's term, the reciprocal of a difference and a product,
# is within 5ε, and the sum that takes it rounds once a run, by 0.5ε; a
# reciprocal and its subtraction are within 3ε. Its complex products, three
# times a real one's per term, as IEEE's, with twice the fixed part.
_formationUnits(::Type{T}) where {T} =
    (real(T) <: Twice64 ? (T <: Complex ? (3.0, 24.0, 1.0, 6.0) :
                                          (1.0, 12.0, 1.0, 6.0)) :
     T <: Complex ? (1.5, 3.0, 1.0, 1.0) :
                    (0.5, 3.0, 1.0, 1.0))::NTuple{4, Float64}
