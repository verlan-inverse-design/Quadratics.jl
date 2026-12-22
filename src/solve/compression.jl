# The compression of the factored part that the direct methods work with
# (developer notes §6): columns that add nothing leave, parallel ones
# collapse, and each core component is factored to the accuracy of its
# entries.

# =============================================================================
# The direct methods: the compression
# =============================================================================

# The structure the direct methods work with: the diagonal as a real vector
# (zeros when absent) and the factored part with its core compressed to an
# invertible diagonal, A = D + UΛUᴴ. The core is block diagonal over the
# factor groups, so each group is compressed on its own and keeps its
# support; Λ stacks the groups' values. In each group the columns that add
# nothing to A leave first, exactly zero columns and parallel columns whose
# cores cancel, and the other parallel columns collapse into one
# (`_reduceGroup`); the linear part of what leaves is kept apart, exactly,
# for the right-hand side of solve(q). Then the core is factored per
# connected component of its pattern (`_keptDecomposition`), C = QΛQᴴ with
# the values that are zero to their rounding dropped: U ← UQ₊, β ← Q₊ᴴβ.
# This is exact: (Uᴴx + β)ᴴC(Uᴴx + β) = (U₊ᴴx + β₊)ᴴΛ₊(U₊ᴴx + β₊). A column
# that no off-diagonal entry joins to another needs no factoring, so U keeps
# its stored entries exactly there, as for a diagonal core (one term, or a
# weighted sum of rank-one terms) and for an objective's column in a
# Lagrangian's group. A larger component is factored in the basis of its
# columns scaled to unit norm, to the accuracy of its entries
# (`_balancedComponent`). Every decision is relative to the scale of what it
# is about, never to the other groups' or components' (developer notes §6).
# `normA` and `dMax`, when given, are a larger quadratic's (a block plan's
# chunk takes the whole quadratic's scales); `keptGram`, the groups' stacked
# Gram matrix over `pairs` and normBound's factored term from a caller that
# keeps them (a `SolveSetup` of a Lagrangian's evaluation slot,
# `_keptGram!`), or nothing.
#
# An equality group (`Equalities`) keeps its columns and offsets as they
# are, with Λ = ∞ for each: the core's reciprocal, which is all the bordered
# systems read of it, is then zero, and the counts subtract its columns
# with i₊(Λ) (src/solve/bordered.jl), so that the systems are those of A on
# S. Nothing is multiplied by these values: what reads Λ otherwise leaves
# them out (`_finiteCore`). The columns of all the equality groups must be
# independent, to `coreTolerance` (`_checkIndependent`).
function _compress(q::Quadratic{T}, coreTolerance::Real;
                   bracket::Bool = true,
                   pairs = _defaultPairs(q.layout, q.lowRank),
                   normA = nothing, dMax = nothing,
                   keptGram = nothing)::_Compressed where {T}
    RealT = real(T)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) :
                          q.D.diag                    # read only
    # The compressed groups live where the factored part does.
    like = q.lowRank === nothing ? _prototype(q) : first(q.lowRank).U
    largest = _maxAbs(d)
    dMax === nothing && largest > 0 && (dMax = largest)
    return _compress(q.layout, d, q.lowRank, largest, coreTolerance,
                     _zerosLike(like, T, q.n, 0); normA, dMax, bracket,
                     pairs, keptGram)
end

# The structure of q in the factor basis of P − σ = T D_T Tᴴ: the diagonal is
# D_T (already shifted, so the bordered systems take σ = 0), and group g's
# directions are T⁻¹E_gU_g on the closure of supp(g), with β_g and C_g
# unchanged, so everything below applies unchanged. `normA` = normBound(q)
# and `scale`, the row-sum bound on ‖D + Ξ‖ that serves as d_max, do not
# depend on σ and are passed in, and so can the groups' rows rotated on the
# pairs (`_groupOnPairs`), which do not depend on σ either.
function _compress(q::Quadratic{T}, coreTolerance::Real,
                   factor::_PointwiseFactor, normA, scale,
                   onPairs = _groupsOnPairs(q, factor.pairs),
                   workspace::Workspace = Workspace();
                   bracket::Bool = true,
                   pairs = _defaultPairs(q.layout,
                                         q.pointwise === nothing ? nothing :
                                         q.pointwise.closures)
                   )::_Compressed where {T}
    like = q.lowRank === nothing ? _prototype(q) : first(q.lowRank).U
    groups = q.lowRank === nothing ? nothing :
             [(U = _groupInFactorBasis(factor, closure, rows, workspace, g),
               β = group.β, C = group.C, support = closure.support,
               hard = group.hard)
              for (g, (group, closure, rows)) in
                  enumerate(zip(q.lowRank, q.pointwise.closures, onPairs))]
    return _compress(q.layout, factor.d, groups, scale, coreTolerance,
                     _zerosLike(like, T, q.n, 0); normA,
                     dMax = scale > 0 ? scale : normA, workspace, bracket,
                     pairs)
end

# The compression of the groups (anything with fields U, β, C and support)
# next to the real diagonal d; `pairs` lists the pairs (g, h), g ≤ h, of
# groups that may share a block (every pair that does: a block plan's).
# `pointwiseNorm` is the bound on the pointwise part that enters
# normBound(q). `normA` and `dMax`, when given, replace the
# values computed here (in the factor basis the Gram matrix of the
# transformed groups is not that of the raw ones, and d_max is the scale of
# D + Ξ), and are then not computed. The Gram matrix of U₊, which only
# DirectEigen's bracket reads (`_normU²`), is formed only with `bracket`.
# `keptGram` (a `_KeptGram`): the groups' stacked Gram matrix over `pairs` and
# its factored term as `_stackedGram` and `_factoredScale` form them, from a
# caller that keeps them, which are read and never written; formed here when
# nothing.
function _compress(layout::BlockLayout, d, groups, pointwiseNorm,
                   coreTolerance::Real, prototype::AbstractMatrix{T};
                   normA = nothing, dMax = nothing,
                   workspace::Union{Nothing, Workspace} = nothing,
                   bracket::Bool = true,
                   pairs = _defaultPairs(layout, groups),
                   keptGram = nothing)::_Compressed where {T}
    RealT = real(T)
    TU = typeof(prototype)
    TB = typeof(_zerosLike(prototype, T, 0))
    if groups === nothing || sum(group -> size(group.U, 2), groups;
                                 init = 0) == 0
        normA = something(normA, pointwiseNorm)
        dMax = something(dMax, normA)
        return _Compressed(layout, d, prototype, _CompressedGroup{TU, TB}[],
                           Tuple{Int, Int}[], _zerosLike(prototype, RealT, 0),
                           RealT[],
                           zeros(T, 0, 0), normA, dMax, nothing)
    end
    gram = keptGram === nothing ? _stackedGram(layout, groups, pairs) :
                                  keptGram.gram
    # normBound(q), and d_max without a diagonal, from the Gram matrix of the
    # stacked U formed once: both take ‖U|C|Uᴴ‖ (`_factoredScale`).
    factored = normA !== nothing && dMax !== nothing ? zero(RealT) :
               keptGram === nothing ? RealT(_factoredScale(groups, gram)) :
                                      RealT(keptGram.factored)
    normA === nothing && (normA = pointwiseNorm + factored)
    if dMax === nothing
        largest = _maxAbs(d)
        dMax = largest > 0 ? largest : factored
    end
    # A's norm and scale are those of the groups as given; then each group's
    # columns that add nothing to A leave, and its parallel columns collapse,
    # into a core over the columns it keeps (`_reduceColumns`).
    cores, gram, ρs = _reduceColumns(groups, gram, coreTolerance)
    remainder = _remainder(layout, groups, ρs, prototype, length(d))
    ends = cumsum([length(core.kept) for core in cores])
    rawColumns = [end_-length(core.kept)+1:end_
                  for (core, end_) in zip(cores, ends)]
    scales = _columnScales(gram)
    # The factor groups' cores on the host, read from a device in one
    # transfer; an equality group keeps every column, alone, at Λ = ∞.
    soft = [g for (g, group) in enumerate(groups) if !_isHard(group)]
    hostCores = Dict(zip(soft, _allOnHost([cores[g].C for g in soft])))
    decompositions = [_isHard(group) ?
                      (fill(RealT(Inf), length(core.kept)), nothing,
                       collect(1:length(core.kept))) :
                      _keptDecomposition(hostCores[g], scales[rawColumns[g]],
                                         coreTolerance)
                      for (g, (group, core)) in enumerate(zip(groups, cores))]
    _checkIndependent(gram, [rawColumns[g] for (g, group) in enumerate(groups)
                             if _isHard(group)], coreTolerance)
    compressedGroups = _CompressedGroup{TU, TB}[]
    kept = Int[]                                 # the groups that keep columns
    Λhost = RealT[]
    for (g, (group, core)) in enumerate(zip(groups, cores))
        values, Q, pieces = decompositions[g]
        isempty(values) && continue
        r = size(group.U, 2)
        if Q === nothing                         # every column alone
            columns = core.kept[pieces]
            U = columns == 1:r ? group.U : group.U[:, columns]
            β = length(pieces) == length(core.kept) ? core.β : core.β[pieces]
        elseif length(pieces) == 1 &&
               length(first(only(pieces))) == length(core.kept)
            # One component of every column kept: one product, U₊ = UQ̂, with
            # zero rows of Q̂ for the columns that left (so they are not
            # copied out).
            Q̂ = core.kept == 1:r ? Q :
                 (Q̂ = zeros(eltype(Q), r, size(Q, 2)); Q̂[core.kept, :] .= Q;
                  Q̂)
            Q̂device = _onDeviceOf(group.U, Q̂)
            # Into the caller's storage, per shift, when there is a workspace.
            U = workspace === nothing ? multiply(group.U, Q̂device) :
                multiply!(_scratch(workspace, (:compressedU, g), group.U,
                                   promote_type(eltype(group.U),
                                                eltype(Q̂device)),
                                   size(group.U, 1), length(values)),
                          group.U, Q̂device)
            β = multiply(_onDeviceOf(group.U, Q)', core.β)
        else                                     # several components
            U, β = _compressByPieces(group, core, pieces, workspace, g)
        end
        columns = length(Λhost)+1:length(Λhost)+length(values)
        append!(Λhost, values)
        push!(compressedGroups, _CompressedGroup(group.support, U, β, columns))
        push!(kept, g)
    end
    p = length(Λhost)
    # The pairs of the groups kept, numbered as they are kept.
    position = zeros(Int, length(groups))
    position[kept] .= eachindex(kept)
    keptPairs = Tuple{Int, Int}[(position[g], position[h])
                                for (g, h) in pairs
                                if position[g] > 0 && position[h] > 0]
    bracket || return _Compressed(layout, d, prototype, compressedGroups,
                                  keptPairs, _onDeviceOf(prototype, Λhost),
                                  Λhost, nothing, normA, dMax, remainder)
    gram₊ = _compressedGram(gram, p, keptPairs, kept, rawColumns,
                            decompositions, compressedGroups)
    return _Compressed(layout, d, prototype, compressedGroups, keptPairs,
                       _onDeviceOf(prototype, Λhost), Λhost, gram₊, normA,
                       dMax, remainder)
end

# ‖U₊‖₂² of the stacked U₊ of a compression made with `bracket`: the largest
# eigenvalue of its Gram matrix. Only the bracket of λ_min reads it, so it
# is found when a bracket is asked for, not with every compression: a solve
# never pays for its eigenvalues (developer notes §6).
function _normU²(compressed::_Compressed{RealT})::RealT where {RealT}
    gram₊ = compressed.gram₊
    return RealT(_gramNorm²((gram₊ + gram₊') / 2))
end

# Whether a group of a compression's input is an equality group: a factor
# group's mark, or that of the tuple a caller made of one.
_isHard(group::LowRank)::Bool = group.hard
_isHard(group::NamedTuple)::Bool = get(group, :hard, false)

# Whether a compression holds equality columns, and its core's values with
# zero in their place: what a sum weighted by Λ reads (an equality's
# columns add nothing to A).
_hasHardColumns(compressed::_Compressed)::Bool = any(isinf, compressed.Λhost)
_finiteCore(Λ::AbstractVector)::AbstractVector =
    ifelse.(isinf.(Λ), zero(eltype(Λ)), Λ)

# The equality columns of a compression's input must be independent: with
# the columns `ranges` of the stacked Gram matrix scaled to unit norm, the
# least eigenvalue of their Gram matrix exceeds `tolerance`. A zero column
# and a set that spans less than its number are refused here, where the
# bordered systems would be singular and their counts wrong by the columns
# in excess.
function _checkIndependent(gram::AbstractMatrix, ranges::AbstractVector,
                           tolerance::Real)::Nothing
    isempty(ranges) && return nothing
    columns = reduce(vcat, collect.(ranges))
    G = Array(gram)[columns, columns]
    norms = sqrt.(real.(diag(G)))
    all(ν -> ν > 0 && isfinite(ν), norms) || throw(ArgumentError(
        "an equality (Equalities) has a zero column, or one that is not " *
        "finite"))
    scaled = G ./ norms ./ transpose(norms)
    least = minimum(hermitianEigenvalues((scaled .+ scaled') ./ 2))
    least > tolerance || throw(ArgumentError(
        "the quadratic's equalities (Equalities) are not independent: the " *
        "least eigenvalue of their columns' Gram matrix, columns of unit " *
        "norm, is $(Float64(least)), within coreTolerance = $tolerance of " *
        "zero. State each identity once"))
    return nothing
end

# The Gram matrix of a compression's stacked U₊, Q₊ᴴ(UᴴU)Q₊, block by block
# (Q₊ is block diagonal: a selection of columns for a diagonal core), over
# the pairs that may share a block and their mirrors; the other blocks are
# zero. A function of its own so that its loop, G² steps where every pair of
# groups shares a block, is compiled for the type of the Gram matrix, which
# `_reduceColumns` leaves to run time.
function _compressedGram(gram::AbstractMatrix, p::Integer, keptPairs,
                         kept::AbstractVector{<:Integer}, rawColumns,
                         decompositions, compressedGroups)::Matrix
    gram₊ = zeros(eltype(gram), p, p)
    for (a, b) in keptPairs, (g, h) in (a == b ? ((a, b),) : ((a, b), (b, a)))
        gk, hk = kept[g], kept[h]
        block = gram[rawColumns[gk], rawColumns[hk]]
        _, Qh, keepH = decompositions[hk]
        block = Qh === nothing ? block[:, keepH] : multiply(block, Qh)
        _, Qg, keepG = decompositions[gk]
        block = Qg === nothing ? block[keepG, :] : multiply(Qg', block)
        gram₊[compressedGroups[g].columns, compressedGroups[h].columns] .=
            block
    end
    return gram₊
end

# Each group's core over the columns it keeps (`_reduceGroup`), as
# (kept, β, C): the columns of U that remain, their offsets and their core,
# which are the group's own (kept = 1:r) when nothing is reduced; the stacked
# Gram matrix of the columns that remain; and for each group the coefficients
# ρ_g of the linear part of what left it (nothing for none).
function _reduceColumns(groups, gram::AbstractMatrix,
                        tolerance::Real)::Tuple
    columns = _groupColumns(groups)
    # An equality group is not reduced: its columns stay as they are.
    reductions = [_isHard(group) ? nothing :
                  _reduceGroup(group, gram[columns[g], columns[g]], tolerance)
                  for (g, group) in enumerate(groups)]
    cores = [reduction === nothing ?
             (kept = 1:size(group.U, 2), β = group.β, C = group.C) :
             first(reduction)
             for (group, reduction) in zip(groups, reductions)]
    ρs = [reduction === nothing ? nothing : last(reduction)
          for reduction in reductions]
    all(isnothing, reductions) && return cores, gram, ρs
    rows = reduce(vcat, [collect(columns[g][core.kept])
                         for (g, core) in enumerate(cores)])
    return cores, gram[rows, rows], ρs
end

# The linear part of what left the groups, Σ_g E_gU_gρ_g over the groups as
# given, on their device and in their basis (in a factor basis T⁻¹ applies to
# it as to the right-hand side); nothing when nothing left.
function _remainder(layout::BlockLayout, groups, ρs, prototype::AbstractMatrix,
                    n::Integer)::Union{Nothing, AbstractVector}
    all(isnothing, ρs) && return nothing
    T = promote_type(eltype(prototype),
                     mapreduce(eltype, promote_type, filter(!isnothing, ρs)))
    remainder = fill!(similar(prototype, T, n), 0)
    for (group, ρ) in zip(groups, ρs)
        ρ === nothing ||
            _addFactorProduct!(remainder, layout, group,
                               _onDeviceOf(group.U, ρ), true)
    end
    return remainder
end

# One group with the columns that add nothing to A removed and its parallel
# columns collapsed into one, as ((kept, β′, C′), ρ): the columns of U it
# keeps, their offsets and core; or nothing when it has neither. ρ (nothing
# when zero) gives the linear part Uρ that the reduced group no longer
# carries, which solve(q) takes into its right-hand side
# (`_borderedSolve!`). Columns u_c = α_c u_k (to within
# `tolerance`, coreTolerance, of ‖u_c‖, by the residual), and exactly zero
# columns (α_c = 0), give U = U′P with U′ the columns kept and P (r′ × r)
# their coefficients, so that
#
#     UCUᴴ = U′C′U′ᴴ,   C′ = PCPᴴ,   UCβ = U′c,   c = PCβ,
#
# with the entries of C′ that cancel to their rounding (at or below
# `tolerance` times the magnitude of their terms) set to zero: the cores of
# equal columns with opposite signs, which add nothing to A, leave a zero
# row. C′ is block diagonal over its connected components, so the offsets β′
# are chosen component by component, for the columns K of each:
#
# - nothing folded into K: the stored core C_KK and offsets β_K, exactly,
#   and ρ_K = Σ_{j∉K} C_Kj β_j, the coupling to the columns that left or
#   that cancel against K's;
# - folded columns, and no eigenvalue of C′_KK at or below `tolerance` times
#   its largest: β′_K = C′_KK⁻¹c_K completes the square, so A sees U′C′U′ᴴ,
#   the stationary equation the same linear part, and only the constant
#   changes, which no solve sees;
# - otherwise β′_K = 0 and ρ_K = c_K, the component's whole linear part.
#
# The columns kept are copies, so U′ is exact, and a component that keeps
# its offsets (an objective's column) keeps the factored form that protects
# x⊛ when they are large. Without the reduction, an interval's sides u and −u
# rotate together into a column of rounding noise with a large offset,
# columns in different components (a column the objective and a constraint
# share with different offsets) both reach the bordered system, singular to
# within its condition number, about uᴴD⁻¹u, and columns that cancel in A, or
# that span less than their number (two product stars on the sides u and
# −u), reach it with rows that differ only through Λ⁻¹, which it loses once
# ‖u‖²/(d − σ) exceeds 1/ε: the counts were wrong (developer notes §6).
function _reduceGroup(group, G::AbstractMatrix,
                      tolerance::Real)::Union{Nothing, Tuple}
    r = size(group.U, 2)
    r == 0 && return nothing
    norms² = real.(diag(G))
    # A zero column has a zero Gram entry; so does a column whose squares
    # underflow, so those are checked entry by entry.
    zeroColumn = falses(r)
    possible = findall(iszero, norms²)
    isempty(possible) ||
        (zeroColumn[possible] .=
             vec(Array(_columnMaxima(abs, group.U[:, possible]))) .== 0)
    into = collect(1:r)                     # u_c = α_c u_(into c)
    α = ones(eltype(G), r)
    # The residual test below takes a pair whose sin² is at most tolerance²,
    # and the Gram matrix gives cos² = |gᵢⱼ|²/(gᵢᵢgⱼⱼ) to its rounding, about
    # nε, so only pairs above 1 − tolerance² − 5nε (or 1/2) are tried by the
    # residual itself: a filter that saves work and decides nothing, at any
    # tolerance (it took 1 − 5nε, which excluded pairs a tolerance above
    # about √(5nε) would collapse).
    candidate = max(1 - 5 * size(group.U, 1) * eps(real(eltype(G))) -
                    tolerance^2, 1 / 2)
    for a in 1:r, b in a+1:r
        (into[a] == a && into[b] == b && norms²[a] > 0 && norms²[b] > 0) ||
            continue
        abs2(G[a, b]) >= candidate * norms²[a] * norms²[b] || continue
        ratio = G[a, b] / norms²[a]
        residual² = _sumOf((x, y, s) -> abs2(y - s * x), view(group.U, :, a),
                           view(group.U, :, b), ratio)
        residual² <= tolerance^2 * norms²[b] || continue
        into[b], α[b] = a, ratio
    end
    kept = findall(c -> into[c] == c && !zeroColumn[c], 1:r)
    length(kept) == r && return nothing
    C, β = Array(group.C), Array(group.β)
    P = zeros(promote_type(eltype(G), eltype(C)), length(kept), r)
    for c in 1:r
        zeroColumn[c] || (P[searchsortedfirst(kept, into[c]), c] = α[c])
    end
    collapsed = multiply(multiply(P, C), P')
    collapsed = (collapsed + collapsed') / 2
    # (Both triangles by one threshold: the products associate differently.)
    magnitudes = multiply(multiply(abs.(P), abs.(C)), abs.(P'))
    magnitudes = max.(magnitudes, magnitudes')
    collapsed[abs.(collapsed) .<= tolerance .* magnitudes] .= 0
    linear = multiply(P, multiply(C, β))
    offsets = zeros(eltype(linear), length(kept))
    ρ = zeros(eltype(linear), r)
    for component in _coreComponents(collapsed)
        K = kept[component]
        if !any(c -> into[c] != c && insorted(into[c], K), 1:r)
            collapsed[component, component] .= C[K, K]
            offsets[component] .= β[K]
            outside = setdiff(1:r, K)
            ρ[K] .= multiply(C[K, outside], β[outside])
        else
            block = collapsed[component, component]
            values = hermitianEigen(block)[1]
            if minimum(abs, values) > tolerance * maximum(abs, values)
                offsets[component] .= solveLU(block, linear[component])
            else
                ρ[K] .= linear[component]
            end
        end
    end
    return (kept = kept, β = _onDeviceOf(group.β, offsets), C = collapsed),
           _nonzero(ρ)
end

# A vector, or nothing when it is zero.
_nonzero(v::AbstractVector)::Union{Nothing, AbstractVector} =
    all(iszero, v) ? nothing : v

# The kept part of a group's core, per connected component of its pattern
# (two columns are joined by a nonzero off-diagonal entry), as
# (values, Q, pieces), the group's columns rotating by Q (r × p). A column
# alone keeps its diagonal entry, exactly, unless that is zero or its
# reciprocal overflows (`_invertible`); a component of several columns keeps
# the values its factorization resolves (`_balancedComponent`). A core whose
# columns are all alone gives (the values kept, nothing, their columns).
# Otherwise the values follow the components in order of their first
# columns, a component's in nondecreasing order, Q is block structured (unit
# columns for the columns alone), and `pieces` lists, for each component
# that keeps a value, its columns, its factor (nothing for a column alone)
# and the positions of its values.
function _keptDecomposition(core::AbstractMatrix, scales::AbstractVector,
                            tolerance::Real)::Tuple
    core = Array(core)
    RealT = real(eltype(core))
    components = _coreComponents(core)
    if length(components) == size(core, 1)           # every column alone
        values = RealT[real(core[j, j]) for j in axes(core, 1)]
        keep = findall(_invertible, values)
        return values[keep], nothing, keep
    end
    values = RealT[]
    pieces = Tuple{Vector{Int}, Union{Nothing, Matrix{eltype(core)}},
                   UnitRange{Int}}[]
    for columns in components
        if length(columns) == 1
            value = real(core[only(columns), only(columns)])
            _invertible(value) || continue
            λ, V = [value], nothing
        else
            λ, V = _balancedComponent(core[columns, columns],
                                      scales[columns], tolerance)
            isempty(λ) && continue
        end
        positions = length(values)+1:length(values)+length(λ)
        append!(values, λ)
        push!(pieces, (columns, V, positions))
    end
    Q = zeros(eltype(core), size(core, 1), length(values))
    for (columns, V, positions) in pieces
        V === nothing ? (Q[only(columns), only(positions)] = 1) :
                        (Q[columns, positions] .= V)
    end
    return values, Q, pieces
end

# The kept values and factor of a core component of several columns,
# factored with its columns scaled to unit norm by the powers of two N (so
# exactly): NCN = Q̃Λ̃Q̃ᴴ (`_pivotedFactor`), and C = (N⁻¹Q̃)Λ̃(N⁻¹Q̃)ᴴ, whose
# columns N⁻¹Q̃ rotate the component's. Returns (Λ̃₊, N⁻¹Q̃₊). The core's own
# eigenvectors mix columns of any scale: a product family's core [0 ½; ½ 0]
# on its written side (of norm about 10⁻³ at level one) and its fixed side 1
# (of norm √n) gives (u ± 1)/√2, two nearly parallel columns that made the
# bordered system's condition number grow like n². The factorization is
# accurate to the sizes of NCN's entries rather than to ε‖NCN‖: a product's
# written side at a tiny multiplier beside a fixed side with a diagonal entry
# has a small value far below ε times the large one that still decides
# λ_min, which a normwise eigensolver returns as rounding noise or zero
# (developer notes §6).
function _balancedComponent(core::AbstractMatrix, N::AbstractVector,
                            tolerance::Real)::Tuple{Vector, Matrix}
    values, Q = _pivotedFactor(N .* core .* transpose(N), tolerance)
    return values, Q ./ N
end

# Powers of two within a factor of two of the columns' norms, from the
# diagonal of their Gram matrix; one for a zero column.
function _columnScales(gram::AbstractMatrix)::Vector
    RealT = real(eltype(gram))
    scale(ν²)::RealT = (ν = sqrt(max(real(ν²), zero(RealT)));
                        ν > 0 && isfinite(ν) ? ldexp(one(RealT), exponent(ν)) :
                                               one(RealT))
    return [scale(gram[i, i]) for i in axes(gram, 1)]
end

# The connected components of the pattern of a Hermitian core (on the host),
# each a sorted list of columns, in order of their first columns.
function _coreComponents(core::AbstractMatrix)::Vector{Vector{Int}}
    r = size(core, 1)
    root = collect(1:r)
    for j in 1:r, i in j+1:r
        iszero(core[i, j]) && continue
        a, b = _findRoot!(root, i), _findRoot!(root, j)
        a == b || (root[max(a, b)] = min(a, b))  # the smaller column stays root
    end
    roots = [_findRoot!(root, i) for i in 1:r]
    return [findall(==(k), roots) for k in unique(roots)]
end

# U₊ and β₊ of a group whose core (over the columns `core.kept` of U, with
# the offsets `core.β`) has several components (`_keptDecomposition`): the
# column of a component of one column is copied, exactly, and a larger
# component's columns are rotated by its factor. U₊ goes into the caller's
# storage when there is a workspace.
function _compressByPieces(group, core, pieces, workspace,
                           g)::Tuple{AbstractMatrix, AbstractVector}
    T = promote_type(eltype(group.U), eltype(core.C))
    rows = size(group.U, 1)
    p = last(last(last(pieces)))
    U = workspace === nothing ? similar(group.U, T, rows, p) :
        _scratch(workspace, (:compressedU, g), group.U, T, rows, p)
    β = similar(group.β, T, p)
    for (columns, V, positions) in pieces
        if V === nothing
            j = only(columns)
            k = core.kept[j]
            view(U, :, positions) .= view(group.U, :, k:k)
            view(β, positions) .= view(core.β, j:j)
        else
            V₊ = _onDeviceOf(group.U, V)
            multiply!(view(U, :, positions), group.U[:, core.kept[columns]],
                      V₊)
            view(β, positions) .= multiply(V₊', core.β[columns])
        end
    end
    return U, β
end
