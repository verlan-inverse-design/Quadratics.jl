# The compression of the factored part that the direct methods work with
# (developer notes §6), on a rough basis of its columns already
# (`_onColumnBasis`): zero columns leave, and each core component is factored
# to the accuracy of its entries.

# =============================================================================
# The direct methods: the compression
# =============================================================================

# The structure the direct methods work with: the diagonal as a real vector
# (zeros when absent) and the factored part with its core compressed to an
# invertible diagonal, A = D + UΛUᴴ. The core is block diagonal over the
# factor groups, so each group is compressed on its own and keeps its
# support; Λ stacks the groups' values. In each group the exactly zero
# columns, which add nothing to A, leave first (`_reduceGroup`); the linear
# part of what leaves is kept apart, exactly, for the right-hand side of
# solve(q). Then the core is factored per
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
                   keptGram = nothing, rotate::Bool = true
                   )::_Compressed where {T}
    RealT = real(T)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) :
                          q.D.diag                    # read only
    # The compressed groups live where the factored part does.
    like = q.lowRank === nothing ? _prototype(q) : first(q.lowRank).U
    largest = _maxAbs(d)
    dMax === nothing && largest > 0 && (dMax = largest)
    return _compress(q.layout, d, q.lowRank, largest, coreTolerance,
                     _zerosLike(like, T, q.n, 0); normA, dMax, bracket,
                     pairs, keptGram, rotate)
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
# nothing. Without `rotate`, a group whose columns the compression would
# rotate keeps them as they are stored, with the rotation beside them
# (`_StoredGroup`; developer notes §6, "Factors not formed"): for a caller
# whose every reading of the groups takes it.
function _compress(layout::BlockLayout, d, groups, pointwiseNorm,
                   coreTolerance::Real, prototype::AbstractMatrix{T};
                   normA = nothing, dMax = nothing,
                   workspace::Union{Nothing, Workspace} = nothing,
                   bracket::Bool = true,
                   pairs = _defaultPairs(layout, groups),
                   keptGram = nothing, rotate::Bool = true
                   )::_Compressed where {T}
    RealT = real(T)
    TU = typeof(prototype)
    TB = typeof(_zerosLike(prototype, T, 0))
    TG = rotate ? _CompressedGroup{TU, TB} :
                  Union{_CompressedGroup{TU, TB},
                        _StoredGroup{TU, TB, Matrix{T}}}
    if groups === nothing || sum(group -> size(group.U, 2), groups;
                                 init = 0) == 0
        normA = something(normA, pointwiseNorm)
        dMax = something(dMax, normA)
        return _Compressed(layout, d, prototype, TG[],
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
                                      RealT(_factoredTerm!(keptGram))
    normA === nothing && (normA = pointwiseNorm + factored)
    _checkFinite(normA)              # (what follows factors the groups' cores)
    if dMax === nothing
        largest = _maxAbs(d)
        dMax = largest > 0 ? largest : factored
    end
    # A's norm and scale are those of the groups as given; then each group's
    # zero columns leave, with a core over the columns it keeps
    # (`_reduceColumns`).
    cores, gram, ρs = _reduceColumns(groups, gram)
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
    compressedGroups = TG[]
    kept = Int[]                                 # the groups that keep columns
    Λhost = RealT[]
    for (g, (group, core)) in enumerate(zip(groups, cores))
        values, Q, pieces = decompositions[g]
        isempty(values) && continue
        r = size(group.U, 2)
        factors = nothing                        # (of a group not rotated)
        if Q === nothing                         # every column alone
            columns = core.kept[pieces]
            U = columns == 1:r ? group.U : group.U[:, columns]
            β = length(pieces) == length(core.kept) ? core.β : core.β[pieces]
        elseif !rotate && length(values) == r > 1 &&
               _storable(layout, group, T) &&
               _congruenceHolds(view(gram, rawColumns[g], rawColumns[g]), Q)
            # The columns stay, with their rotation beside them, where
            # every column has a factor: a shift's products over the rows
            # are then as many as the formed factors' would be. (With
            # fewer factors than columns, a core of lower rank or a
            # column of zeros, each shift would pay for the columns, by
            # the square of their ratio in a count: such a group is
            # formed, as one of a single factor is, whose products the
            # energy split fuses, `_subtractGroupProduct!`.)
            U = group.U
            factors = Matrix{T}(Q)
            β = length(pieces) == 1 &&
                length(first(only(pieces))) == length(core.kept) ?
                multiply(_onDeviceOf(group.U, Q)', core.β) :
                _componentOffsets(core.β, pieces, length(values),
                                  promote_type(eltype(group.U),
                                               eltype(core.C)))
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
            U = _componentColumns(group.U, core.kept, pieces, length(values),
                                  promote_type(eltype(group.U),
                                               eltype(core.C)), workspace, g)
            β = _componentOffsets(core.β, pieces, length(values),
                                  promote_type(eltype(group.U),
                                               eltype(core.C)))
        end
        columns = length(Λhost)+1:length(Λhost)+length(values)
        append!(Λhost, values)
        push!(compressedGroups,
              factors === nothing ?
              _CompressedGroup(group.support, U, β, columns) :
              _StoredGroup(group.support, U, factors, β, columns))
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
    return RealT(_gramNorm²(hermitianPart(gram₊)))
end

# =============================================================================
# Factors not formed
# =============================================================================

# Whether the direct methods' compression of q rotates its groups' columns
# into the factors, as a compression does, or leaves them as they are
# stored with the rotation beside them: as stored where the passes over the
# rows go in runs (src/solve/stages.jl), on the host with more rows than a
# run holds, where the factors would be a second copy of the columns and a
# product over all the rows.
_rotatesColumns(q::Quadratic)::Bool =
    q.n <= _RUN_ROWS[] || _isOnDevice(_prototype(q))

# Whether the congruence by a group's rotation Q keeps its sums. A factor
# is the group's columns summed by a column of Q, and its products over the
# rows come from the stored columns' by that column on both sides,
# Qᴴ(UᴴWU)Q: sums of terms of the size (Σⱼ |Qⱼₖ|‖uⱼ‖)², where the formed
# factor's own products have terms of the size ‖UQₖ‖². The first within
# `_STORED_TERMS` times the second for every factor, from the Gram matrix G
# of the columns kept: the columns then stay as stored. Otherwise the
# factor cancels among its columns, the congruence would square that loss
# where a formed factor carries it once, and the factors are formed, as
# they were (developer notes §6, "Factors not formed").
function _congruenceHolds(G::AbstractMatrix, Q::AbstractMatrix)::Bool
    norms = sqrt.(max.(real.(diag(G)), 0))
    terms = vec(transpose(norms) * abs.(Q)) .^ 2
    own = [real(dot(view(Q, :, k), G, view(Q, :, k))) for k in axes(Q, 2)]
    return all(terms .<= _STORED_TERMS .* own)
end

# The most that the terms of a factor's products through the congruence may
# exceed those of the formed factor's own for a group's columns to stay as
# stored (`_congruenceHolds`): ten bits, as the columns' basis allows its
# own pivots (`_PIVOT_TERMS`).
const _STORED_TERMS = 1024

# Whether a group's columns can stay as they are stored, with their
# rotation beside them: on the host, on the flat x and of the structure's
# own element type (a group on a device, a complex group on coordinates,
# src/mixed.jl, and a group of another element type are rotated, as they
# were).
(_storable(layout::BlockLayout, group, ::Type{T})::Bool) where {T} =
    !_isOnDevice(group.U) && !_onCoordinates(layout, group) &&
    eltype(group.U) === T

# A group's columns as they are stored, and a compressed group's factors on
# them: U itself with nothing (a group whose factors are formed, and any
# group that is not a compression's), or the columns as stored with L
# (U₊ = stored·L).
_storedColumns(group)::AbstractMatrix = group.U
_storedColumns(group::_StoredGroup)::AbstractMatrix = group.stored
_factorsOn(group)::Nothing = nothing
_factorsOn(group::_StoredGroup)::Matrix = group.L

# From the stored columns to the factors, M ↦ LᴴM (the rows of M, on the
# host, are the stored columns') and M ↦ ML (its columns are), and from the
# factors to the stored columns, C ↦ LC: M and C themselves for a group
# without L. With `wide`, an element type above the structure's (the
# extended precision's, for a matrix formed again): the products in that
# type, of matrices that are in it already (`_addTimes!`).
_ontoFactors(group, M::AbstractVecOrMat; wide = nothing)::AbstractVecOrMat =
    M
_ontoFactors(group::_StoredGroup, M::AbstractVecOrMat;
             wide = nothing)::AbstractVecOrMat =
    wide === nothing ? multiply(group.L', M) :
    _addTimes!(zeros(wide, size(group.L, 2), size(M, 2)), group.L',
               Matrix{wide}(M))
_ontoColumns(group, C::AbstractVecOrMat; wide = nothing)::AbstractVecOrMat =
    C
_ontoColumns(group::_StoredGroup, C::AbstractVecOrMat;
             wide = nothing)::AbstractVecOrMat =
    wide === nothing ? multiply(group.L, C) :
    _addTimes!(zeros(wide, size(group.L, 1), size(C, 2)), group.L,
               Matrix{wide}(C))
_timesFactors(group, M::AbstractMatrix; wide = nothing)::AbstractMatrix = M
_timesFactors(group::_StoredGroup, M::AbstractMatrix;
              wide = nothing)::AbstractMatrix =
    wide === nothing ? multiply(M, group.L) :
    Matrix(_addTimes!(zeros(wide, size(group.L, 2), size(M, 1)), group.L',
                      Matrix{wide}(M'))')

# The same with the magnitudes of L, for the bounds of what the two
# products round: z ↦ |L|z and z ↦ |L|ᴴz.
_ontoFactorsAbs(group, z::AbstractVecOrMat)::AbstractVecOrMat = z
_ontoFactorsAbs(group::_StoredGroup, z::AbstractVecOrMat)::AbstractVecOrMat =
    multiply(abs.(group.L)', z)
_ontoColumnsAbs(group, z::AbstractVecOrMat)::AbstractVecOrMat = z
_ontoColumnsAbs(group::_StoredGroup, z::AbstractVecOrMat)::AbstractVecOrMat =
    multiply(abs.(group.L), z)

# The magnitudes of the terms of the diagonal entries of a weighted Gram
# matrix over a group's factors, from those of its stored columns, the
# sums aⱼ = Σᵢ |wᵢ||Uᵢⱼ|²: themselves where the factors are the columns,
# and for the factor k of a group on its stored columns (Σⱼ |Lⱼₖ|√aⱼ)²,
# which bounds the terms Σⱼₗ |Lⱼₖ||Hⱼₗ||Lₗₖ| that the congruence adds,
# |Hⱼₗ| ≤ √(aⱼaₗ).
_factorTerms(group, sums::AbstractVector)::AbstractVector = sums
_factorTerms(group::_StoredGroup, sums::AbstractVector)::AbstractVector =
    vec(multiply(abs.(group.L)', sqrt.(sums))) .^ 2

# The stored columns of a structure's groups one after another: each
# group's range among them. They are the groups' `columns`, the factors'
# own, where every group's factors are formed.
function _storedRanges(groups)::Vector{UnitRange{Int}}
    ends = cumsum([size(_storedColumns(group), 2) for group in groups])
    return [end_-size(_storedColumns(group), 2)+1:end_
            for (group, end_) in zip(groups, ends)]
end

# The number of the groups' stored columns.
_storedCount(groups)::Int =
    sum(group -> size(_storedColumns(group), 2), groups; init = 0)

# A matrix over the groups' stored columns, rows and columns (`both`) or
# rows alone, brought onto their factors: block by block L_gᴴ·H_gh·L_h, or
# L_gᴴ·H_g. The matrix itself where every group's factors are formed.
# `wide`: as the groups' own products take it.
function _ontoFactors(groups::AbstractVector, H::Matrix, p::Integer;
                      both::Bool = false, wide = nothing)::Matrix
    any(group -> group isa _StoredGroup, groups) || return H
    stored = _storedRanges(groups)
    out = zeros(eltype(H), p, both ? p : size(H, 2))
    for (g, group) in enumerate(groups)
        if both
            for (h, other) in enumerate(groups)
                out[group.columns, other.columns] .= _timesFactors(
                    other, _ontoFactors(group, H[stored[g], stored[h]];
                                        wide); wide)
            end
        else
            out[group.columns, :] .= _ontoFactors(group, H[stored[g], :];
                                                  wide)
        end
    end
    return out
end

# Coefficients over the factors (p rows, on the host) brought onto the
# groups' stored columns, group by group L_g·C_g; themselves where every
# group's factors are formed. With `magnitudes`, by |L_g|.
function _ontoColumns(groups::AbstractVector, C::Matrix;
                      magnitudes::Bool = false)::Matrix
    any(group -> group isa _StoredGroup, groups) || return C
    stored = _storedRanges(groups)
    out = zeros(eltype(C), _storedCount(groups), size(C, 2))
    for (g, group) in enumerate(groups)
        out[stored[g], :] .= magnitudes ?
                             _ontoColumnsAbs(group, C[group.columns, :]) :
                             _ontoColumns(group, C[group.columns, :])
    end
    return out
end

# What stands for a group where its columns as they are stored are read by
# their names (`support`, `U`): the group itself, or the two of a group on
# its stored columns.
_asColumns(group::_CompressedGroup)::_CompressedGroup = group
_asColumns(group::_StoredGroup)::NamedTuple =
    (; support = group.support, U = group.stored)

# A group on its stored columns with its factors formed, U₊ = stored·L, as
# the compression would have rotated the columns itself; a formed group is
# itself.
_formedGroup(group::_CompressedGroup)::_CompressedGroup = group
_formedGroup(group::_StoredGroup)::_CompressedGroup =
    _CompressedGroup(group.support,
                     multiply(group.stored, _onDeviceOf(group.stored, group.L)),
                     group.β, group.columns)

# Whether a compressed structure holds a group whose factors are not
# formed, and the structure with every group's formed: for what reads the
# groups' columns without the channel (developer notes §6, "Factors not
# formed").
_hasStored(compressed::_Compressed)::Bool =
    any(group -> group isa _StoredGroup, compressed.groups)
function _formed(compressed::_Compressed)::_Compressed
    _hasStored(compressed) || return compressed
    (; layout, d, prototype, pairs, Λ, Λhost, gram₊, normA, dMax,
     remainder) = compressed
    return _Compressed(layout, d, prototype,
                       map(_formedGroup, compressed.groups), pairs, Λ, Λhost,
                       gram₊, normA, dMax, remainder)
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
function _reduceColumns(groups, gram::AbstractMatrix)::Tuple
    columns = _groupColumns(groups)
    # An equality group is not reduced: its columns stay as they are.
    reductions = [_isHard(group) ? nothing :
                  _reduceGroup(group, gram[columns[g], columns[g]])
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

# One group without its exactly zero columns, which add nothing to A, as
# ((kept, β, C), ρ): the columns of U it keeps, their offsets and core,
# exactly, and the coefficients ρ of the linear part Uρ that the reduced
# group no longer carries, the coupling ρ_K = C_KZ β_Z of the columns K kept
# to the offsets of the zero ones (nothing when zero), which solve(q) takes
# into its right-hand side (`_borderedSolve!`); or nothing when it has no zero
# column. (Columns that depend on others have left before, with the zero
# columns of their group: `_onColumnBasis`.) Without the reduction a product
# core that couples a zero column to a nonzero one rotates them into columns
# along the nonzero one whose cores cancel in A, and which the bordered
# systems tell apart by Λ⁻¹ alone: the counts were wrong (developer notes §6).
function _reduceGroup(group, G::AbstractMatrix)::Union{Nothing, Tuple}
    zeroColumns = _zeroColumns(group.U, axes(group.U, 2), G)
    isempty(zeroColumns) && return nothing
    C, β = Array(group.C), Array(group.β)
    kept = setdiff(axes(C, 1), zeroColumns)
    ρ = zeros(eltype(C), length(β))
    ρ[kept] .= multiply(C[kept, zeroColumns], β[zeroColumns])
    return (kept = kept, β = _onDeviceOf(group.β, β[kept]),
            C = C[kept, kept]), _nonzero(ρ)
end

# Which of the columns `columns` of U, of Gram matrix G, are exactly zero. A
# zero column has a zero Gram entry; so does a column whose squares underflow,
# so those are checked entry by entry.
function _zeroColumns(U::AbstractMatrix, columns::AbstractVector{Int},
                      G::AbstractMatrix)::Vector{Int}
    possible = findall(iszero, real.(diag(G)))
    isempty(possible) && return possible
    maxima = Array(_columnMaxima(abs, U[:, _indexSet(U, columns[possible])]))
    return possible[iszero.(vec(maxima))]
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
    return RealT[scale(gram[i, i]) for i in axes(gram, 1)]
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

# U₊ of a group whose core, over the columns `columns` of U, has the
# components `pieces` (`_keptDecomposition`), p columns of element type T:
# the column of a component of one column is copied, exactly, and a larger
# component's columns are rotated by its factor. Into the caller's storage
# when there is a workspace.
function _componentColumns(U::AbstractMatrix, columns::AbstractVector,
                           pieces::Vector, p::Integer, ::Type{T}, workspace,
                           g)::AbstractMatrix where {T}
    U₊ = workspace === nothing ? similar(U, T, size(U, 1), p) :
         _scratch(workspace, (:compressedU, g), U, T, size(U, 1), p)
    for (K, V, positions) in pieces
        if V === nothing
            k = columns[only(K)]
            view(U₊, :, positions) .= view(U, :, k:k)
        else
            from = columns[K]
            multiply!(view(U₊, :, positions),
                      from == axes(U, 2) ? U : U[:, from], _onDeviceOf(U, V))
        end
    end
    return U₊
end

# Its offsets β₊, those of the columns alone copied and a larger component's
# rotated likewise, β₊ = Vᴴβ.
function _componentOffsets(β::AbstractVector, pieces::Vector, p::Integer,
                           ::Type{T})::AbstractVector where {T}
    β₊ = similar(β, T, p)
    for (K, V, positions) in pieces
        view(β₊, positions) .= V === nothing ? view(β, K) :
                               multiply(_onDeviceOf(β, V)', β[K])
    end
    return β₊
end
