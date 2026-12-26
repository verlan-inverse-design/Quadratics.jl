# The bordered systems of the direct methods (developer notes §6): the
# products with the compressed factor, the small set, the system B(σ),
# its equilibration, its inertia and its solves.

# =============================================================================
# The direct methods: the bordered system and its inertia
# =============================================================================

# The stacked U₊ times a block of host coefficients (p × m), into `out`
# (n × m).
function _factorTimes!(out::AbstractMatrix, compressed::_Compressed,
                       coefficients::AbstractMatrix)::AbstractMatrix
    (; layout, groups, d) = compressed
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return multiply!(out, only(groups).U, _onDeviceOf(out, coefficients))
    end
    fill!(out, 0)
    # One transfer for all the groups' rows (developer notes §9, "The direct
    # methods on many groups"); each group's are a copy made on the device.
    onDevice = _onDeviceOf(out, coefficients)
    for group in groups
        _addFactorProduct!(out, layout, group, onDevice[group.columns, :],
                           true)
    end
    return out
end

# The diagonal of U₊ΛU₊ᴴ, on the device (an equality's columns, which add
# nothing to A, left out: `_finiteCore`); with `absolute`, that of U₊|Λ|U₊ᴴ,
# the magnitude of the factored part at each coordinate, which does not
# cancel where the core is indefinite (`_smallPivots`).
function _factorDiagonal(compressed::_Compressed;
                         absolute::Bool = false)::AbstractVector
    (; layout, groups, d) = compressed
    Λ = absolute ? abs.(_finiteCore(compressed.Λ)) :
                   _finiteCore(compressed.Λ)
    diagonalOf(group)::AbstractVector =
        vec(sum(abs2.(group.U) .* transpose(view(Λ, group.columns));
                dims = 2))
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return vec(sum(abs2.(only(groups).U) .* transpose(Λ); dims = 2))
    end
    out = _zerosLike(d, eltype(d), length(d))
    for group in groups
        part = diagonalOf(group)
        for (rowsU, rows) in _sharedRuns(layout, group.support,
                                         _allBlocks(layout))
            view(out, rows) .+= view(part, rowsU)
        end
    end
    return out
end

# The rows S (global indices, on the host) of the stacked U₊, |S| × p on the
# host.
function _factorRows(compressed::_Compressed, S)::Matrix
    (; layout, groups, d) = compressed
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return Array(only(groups).U[S, :])
    end
    Shost = Array(S)
    rows = zeros(eltype(compressed.prototype), length(Shost),
                 length(compressed.Λhost))
    for group in groups
        positions, local₀ = _localRows(layout, group.support, Shost)
        isempty(positions) && continue
        rows[positions, group.columns] .= Array(group.U[local₀, :])
    end
    return rows
end

# For global indices on the host: the positions of those that lie in the
# support's blocks, and their rows in the support's stacking.
function _localRows(layout::BlockLayout, support,
                    indices)::Tuple{Vector{Int}, Vector{Int}}
    start, _ = _stackingStarts(layout.sizes, support)
    positions, local₀ = Int[], Int[]
    for (position, i) in enumerate(indices)
        k = searchsortedlast(layout.offsets, i - 1)
        haskey(start, k) || continue
        push!(positions, position)
        push!(local₀, start[k] + i - layout.offsets[k])
    end
    return positions, local₀
end

# U₊ᴴ diag(w) U₊ over the stacked groups, on the host (p × p), from the
# scratch blocks work_h = w .* U_h, over the compression's pairs of groups
# that may share a block; the blocks of the others are zero.
function _weightedGram(compressed::_Compressed, work)::Matrix
    (; layout, groups, d) = compressed
    if length(groups) == 1 && size(only(groups).U, 1) == length(d)
        return Array(multiply(only(groups).U', only(work)))
    end
    p = length(compressed.Λhost)
    G = zeros(eltype(compressed.prototype), p, p)
    # The pairs' blocks stay on their device until all are formed, and are
    # read with one transfer (`_allOnHost`; developer notes §9, "The direct
    # methods on many groups").
    pairs, blocks = Tuple{Int, Int}[], AbstractMatrix[]
    for (g, h) in compressed.pairs
        runs = _sharedRuns(layout, groups[g].support, groups[h].support)
        isempty(runs) && continue
        block = fill!(similar(work[h], size(groups[g].U, 2), size(work[h], 2)),
                      0)
        for (rowsG, rowsH) in runs
            multiply!(block, view(groups[g].U, rowsG, :)',
                      view(work[h], rowsH, :), true, true)
        end
        push!(pairs, (g, h))
        push!(blocks, block)
    end
    for ((g, h), block) in zip(pairs, _allOnHost(blocks))
        _placePair!(G, groups[g].columns, groups[h].columns, block, g == h)
    end
    return G
end

# A pair's block of the weighted Gram and, off the diagonal, its mirror.
# (A function of its own: the blocks read together come without a declared
# element type, `_allOnHost`.)
function _placePair!(G::Matrix, columnsG, columnsH, block::Array,
                     diagonal::Bool)::Matrix
    G[columnsG, columnsH] .= block
    diagonal || (G[columnsH, columnsG] .= block')
    return G
end

# The partition at `center` (the shifted diagonal's zero): the small set S
# of the coordinates with |dᵢ − center| ≤ threshold, those that fail the
# pivot test at `pivot` (`_smallPivots`; none at 0), and those of `forced`
# (a device mask, or nothing: the rows that keep a rule's reduced parameter
# proper, src/rules/coupled.jl), with U's rows on S.
function _partition(compressed::_Compressed{RealT}, center::Real,
                    threshold::Real; forced = nothing, pivot::Real = 0
                    )::_Partition where {RealT}
    (; d) = compressed
    small = abs.(d .- RealT(center)) .<= threshold
    pivot > 0 && (small .|= _smallPivots(compressed, center, pivot))
    forced === nothing || (small .|= forced)
    S = findall(small)
    isempty(S) && return _Partition(small, S,
                                    zeros(eltype(compressed.prototype), 0,
                                          length(compressed.Λhost)),
                                    RealT[])
    return _Partition(small, S, _factorRows(compressed, S), Array(d[S]))
end

# The pivot test of the small set (the methods' `smallPivot`), a device
# mask: the coordinates with |dᵢ − center| < pivot·aᵢ, where
# aᵢ = Σⱼ |Λⱼ||U₊ᵢⱼ|² is the magnitude of what eliminating i through the
# diagonal couples. Such an elimination amplifies the rounding of the
# factored part by up to aᵢ/|dᵢ − center|, however large dᵢ − center is
# against d_max, and the refinement, through the same elimination, does not
# remove it (the plan's W17).
_smallPivots(compressed::_Compressed{RealT}, center::Real,
             pivot::Real) where {RealT} =
    abs.(compressed.d .- RealT(center)) .<
    RealT(pivot) .* _factorDiagonal(compressed; absolute = true)

# The bordered system B of A − σI. The coordinates of S stay in the system;
# those of S̄ are eliminated through the diagonal. With η = Λζ, stationarity
# (D − σ)x + Uη = rhs and ζ = Uᴴx + β become
#
#     [ D_S − σ   U_S ] [ x_S ]   [ rhs_S                         ]
#     [ U_Sᴴ      −G  ] [ η   ] = [ −(U_S̄ᴴ(D_S̄ − σ)⁻¹rhs_S̄ + β) ]
#
# with G = Λ⁻¹ + U_S̄ᴴ(D_S̄ − σ)⁻¹U_S̄, and
# x_S̄ = (D_S̄ − σ)⁻¹(rhs_S̄ − U_S̄ η).
# U is the stacked U₊ of the factor groups; its weighted Gram matrix is
# formed from the pairs of groups whose supports share blocks. B is the Schur
# complement onto (S, core) of H = [D − σ, U; Uᴴ, −Λ⁻¹], whose other Schur
# complement is A − σI, so by Haynsworth's inertia additivity
# (supportingMaterial.tex)
#
#     #{eigenvalues of A below σ} = #{i ∈ S̄: dᵢ < σ} + i₋(B) − i₊(Λ),
#
# and A − σI is singular exactly when B is. An equality's columns F have
# Λ = ∞ (`_compress`): their corner of the core is zero, the stationarity
# system is the saddle-point system of A on {x : Fᴴx + φ = 0}, and the same
# count, the columns among i₊(Λ), is that of the eigenvalues below σ of A
# restricted to {v : Fᴴv = 0} (developer notes §6, "Equalities"). No division
# by a small dᵢ − σ ever happens. B is equilibrated by a congruence with a
# diagonal of powers of two (`_equilibration`), which introduces no rounding
# and changes neither the solution (rescaled back) nor the inertia.
_borderedSystem(compressed::_Compressed, σ::Real, threshold::Real,
                workspace::Workspace = Workspace();
                forSolving::Bool = true, pivot::Real = 0)::_BorderedSystem =
    _borderedSystem(compressed, σ, _partition(compressed, σ, threshold;
                                              pivot),
                    workspace; forSolving)

function _borderedSystem(compressed::_Compressed{RealT}, σ::Real,
                         part::_Partition, workspace::Workspace = Workspace();
                         forSolving::Bool = true
                         )::_BorderedSystem where {RealT}
    (; layout, d, groups, Λhost) = compressed
    T = eltype(compressed.prototype)
    σ = RealT(σ)
    inverseDiagonal = forSolving ?
                      _scratch(workspace, :inverseDiagonal, d, RealT,
                               length(d)) : nothing
    forSolving && (inverseDiagonal .= ifelse.(part.small, zero(RealT),
                                              inv.(d .- σ)))
    # #{i ∈ S̄: dᵢ < σ}, as the count over all i less the count over S.
    negativeRest = count(<(σ), d) - count(<(σ), part.dS)
    m, p = length(part.S), length(Λhost)
    B = zeros(T, m + p, m + p)
    for i in 1:m
        B[i, i] = part.dS[i] - σ
    end
    magnitudes = nothing
    if p > 0
        B[1:m, m+1:m+p] .= part.US
        B[m+1:m+p, 1:m] .= part.US'
        # U_S̄ᴴ(D_S̄ − σ)⁻¹U_S̄ through the scratch blocks (D_S̄ − σ)⁻¹U_S̄.
        work = [_scratch(workspace, (:weightedGroup, g), group.U,
                         eltype(group.U), size(group.U)...)
                for (g, group) in enumerate(groups)]
        for (group, scratch) in zip(groups, work)
            if forSolving
                scratch .= _supportRows(inverseDiagonal, layout,
                                        group.support) .* group.U
            else
                scratch .= ifelse.(_supportRows(part.small, layout,
                                                group.support),
                                   zero(T),
                                   group.U ./ (_supportRows(d, layout,
                                                            group.support)
                                               .- σ))
            end
        end
        core = _coreBlock!(view(B, m+1:m+p, m+1:m+p), compressed, work)
        magnitudes = _coreMagnitudes(compressed, core, work)
    end
    equilibration = _equilibration(B, m, magnitudes)
    B .= equilibration .* B .* transpose(equilibration)
    return _BorderedSystem(inverseDiagonal, part.S, B, equilibration,
                           negativeRest,
                           _formation(compressed, σ, part.small, part.S,
                                      part.dS, nothing, workspace),
                           _noFactorization())
end

# The pieces of a bordered system's matrix (`_Formation`) at σ, with the
# small set S (its mask `small`, its indices and d_S) and the coordinates
# eliminated through the diagonal: the others, or those of them that `loose`
# marks (a border's). Its weighted Gram's sums run over at most `terms`
# rounded terms and runs: the eliminated rows, and the most runs of shared
# blocks over the pairs of groups (`_weightedGram`).
function _formation(compressed::_Compressed, σ::Real, small, S,
                    dS::Vector, loose, workspace::Workspace)::_Formation
    (; layout, d, groups) = compressed
    eliminated = loose === nothing ? length(d) - length(S) :
                                     count(loose .& .!small)
    runs = length(groups) == 1 && size(only(groups).U, 1) == length(d) ? 1 :
        maximum(((g, h),) -> length(_sharedRuns(layout, groups[g].support,
                                                groups[h].support)),
                compressed.pairs; init = 1)
    return _Formation(compressed, real(eltype(d))(σ), small, loose,
                      Vector{Int}(Array(S)), dS, eliminated + runs, Any[],
                      workspace)
end

# The core block −G of a bordered matrix, G = Λ⁻¹ + U_S̄ᴴ(D_S̄ − σ)⁻¹U_S̄,
# into `core` (p × p, the matrix's own, on the host), from the scratch
# blocks work_g = (D_S̄ − σ)⁻¹U_g (zero on the coordinates of S): the
# Hermitian part of their weighted Gram, less Λ⁻¹ on the diagonal
# (`_borderedSystem`; a block plan's border, `_borderSystem` of
# src/blockPlan.jl).
function _coreBlock!(core::AbstractMatrix, compressed::_Compressed,
                     work)::AbstractMatrix
    weightedGram = _weightedGram(compressed, work)
    core .= .-(weightedGram .+ weightedGram') ./ 2
    for (i, λ) in enumerate(compressed.Λhost)
        core[i, i] -= inv(λ)
    end
    return core
end

# For the rows of the core that are zero within it, the magnitude of the
# terms of their diagonal entry, |Λₖ⁻¹| + Σᵢ |Uᵢₖ|²/|dᵢ − σ| over the
# eliminated coordinates, from the scratch blocks work_g = (D − σ)⁻¹U_g
# (zero on the coordinates of S), over the stacked core on the host; zero
# for the other rows, and nothing where no row of the core is zero. A row
# whose terms cancel exactly (an equality's column over eliminated
# coordinates whose dᵢ − σ have both signs) has their magnitude for its
# scale, which is the scale of its formation's rounding
# (`_equilibration`).
function _coreMagnitudes(compressed::_Compressed{RealT},
                         core::AbstractMatrix, work
                         )::Union{Nothing, Vector{RealT}} where {RealT}
    (; groups, Λhost) = compressed
    zeroRows = [k for k in eachindex(Λhost) if all(iszero, view(core, k, :))]
    isempty(zeroRows) && return nothing
    magnitudes = zeros(RealT, length(Λhost))
    for (group, scratch) in zip(groups, work)
        any(in(group.columns), zeroRows) || continue
        sums = Array(vec(sum(abs.(scratch) .* abs.(group.U); dims = 1)))
        for k in zeroRows
            k in group.columns || continue
            magnitudes[k] = abs(inv(Λhost[k])) +
                            sums[k - first(group.columns) + 1]
        end
    end
    return magnitudes
end

# The powers of two that equilibrate a bordered matrix B = [D_S − σ, U_S;
# U_Sᴴ, −G] by a congruence, m the size of S. Each row of the core (the last
# p) is scaled by the largest entry of its row of G, 1/√(maxⱼ |Gᵢⱼ|), so that
# the core has entries of order one whatever the size of U_S; then each row
# of S by its largest entry against the scaled core, its own diagonal or its
# row of U_S. The core's scale is its own on purpose: a row scaled by the
# largest entry of its whole row leaves a core that is small beside U_S as
# small as it was, and the elimination then loses it to U_S's rounding,
# although with more columns than S has coordinates that core is all that
# makes B nonsingular (developer notes §6). Without S the two scalings are
# the same. A row of S whose entries are all subnormal (a zero dᵢ − σ beside
# a subnormal row of U_S) takes the largest power of two, where its own
# reciprocal would overflow to Inf. A core row that is zero within the core
# is an equality's column. Where its terms cancelled (`magnitudes`, from
# `_coreMagnitudes`, positive), their magnitude scales it, as the core
# entry they would make scales another row. Where it has no term (a column
# that lies on S alone, which no scale of the core reaches) it is scaled
# as the constraint of a saddle-point system is, to the rest of the rows
# it touches: its largest entry takes the largest of what those rows of S
# hold otherwise (their |dᵢ − σ|^½ and their entries against the scaled
# core), so that the column is of order one beside them whatever A's scale
# beside the column's; where they hold nothing else, the row's own largest
# entry scales it, as a core row's does.
function _equilibration(B::AbstractMatrix{T}, m::Integer,
                        magnitudes::Union{Nothing, Vector} = nothing
                        )::Vector{real(T)} where {T}
    RealT = real(T)
    largestExponent = exponent(floatmax(RealT))
    n = size(B, 1)
    scaling = ones(RealT, n)
    core = m+1:n
    # The largest entry of each row, swept down the columns: a maximum is
    # exact in any order, and a row of a column-major B is a strided walk. A
    # core row that is zero within the core takes its whole row's.
    rowMaxima(columns)::Vector{RealT} =
        isempty(columns) || isempty(core) ? zeros(RealT, length(core)) :
        vec(maximum(abs, view(B, core, columns); dims = 2))
    coreMaxima, borderMaxima = rowMaxima(core), rowMaxima(1:m)
    terms = magnitudes === nothing ? zeros(RealT, length(core)) :
                                     Vector{RealT}(magnitudes)
    for (k, i) in enumerate(core)
        largest = coreMaxima[k] > 0 ? coreMaxima[k] :
                  terms[k] > 0 ? terms[k] : borderMaxima[k]
        if largest > 0 && isfinite(largest)
            scaling[i] = RealT(2)^(-fld(exponent(largest), 2))
        end
    end
    _scaleBareRows!(scaling, B, m, max.(coreMaxima, terms), borderMaxima)
    for i in 1:m
        largest = sqrt(abs(B[i, i]))
        for j in core
            largest = max(largest, abs(B[i, j]) * scaling[j])
        end
        if largest > 0 && isfinite(largest)
            scaling[i] = RealT(2)^min(-exponent(largest), largestExponent)
        end
    end
    return scaling
end

# The scales of the core rows that are zero within the core and have no
# term (`_equilibration`), in place: each takes its largest entry,
# `borderMaxima`, to the largest of what the rows of S that it touches hold
# otherwise, their |dᵢ − σ|^½ and their entries against the core rows that
# the core scaled (`coreMaxima` positive: their largest entry within the
# core, or their terms' magnitude). A row that touches no such row keeps
# the scale it has.
function _scaleBareRows!(scaling::Vector{RealT}, B::AbstractMatrix,
                         m::Integer, coreMaxima::Vector{RealT},
                         borderMaxima::Vector{RealT}
                         )::Vector{RealT} where {RealT}
    bare = [k for k in eachindex(coreMaxima)
            if iszero(coreMaxima[k]) && borderMaxima[k] > 0 &&
               isfinite(borderMaxima[k])]
    isempty(bare) && return scaling
    largestExponent = exponent(floatmax(RealT))
    rest = [sqrt(abs(B[i, i])) for i in 1:m]
    for k in eachindex(coreMaxima)
        coreMaxima[k] > 0 || continue
        for i in 1:m
            rest[i] = max(rest[i], abs(B[i, m + k]) * scaling[m + k])
        end
    end
    for k in bare
        top = zero(RealT)
        for i in 1:m
            iszero(B[i, m + k]) || (top = max(top, rest[i]))
        end
        (top > 0 && isfinite(top)) || continue
        scaling[m + k] = RealT(2)^clamp(exponent(top) -
                                        exponent(borderMaxima[k]),
                                        -largestExponent, largestExponent)
    end
    return scaling
end

# The number of eigenvalues of A below the shift of `system`, with i₋(B)
# from an LBLᴴ factorization of B (Sylvester's law of inertia), certified
# for the matrix that B's pieces form (`_negativeInertia`).
function _inertiaCount(compressed::_Compressed,
                       system::_BorderedSystem)::_Count
    negativeB = isempty(system.B) ? _Count(0) :
                _negativeInertia(system.B, system.formation,
                                 system.equilibration)
    return _offsetCount(negativeB, _countOffset(compressed, system))
end

# The rest of Haynsworth's formula beside i₋(B), #{i ∈ S̄: dᵢ < σ} − i₊(Λ).
_countOffset(compressed::_Compressed, system::_BorderedSystem)::Int =
    system.negativeRest - count(>(0), compressed.Λhost)

# i₋ of the bordered matrix B* that the pieces `formation` describe
# (`_Formation`), equilibrated by `equilibration`, from B as the working
# precision formed it, certified (developer notes §6, "Certified counts"
# and "The bordered matrix's formation"); without pieces (`formation`
# nothing), of B as stored. B differs from B* by its formation's rounding,
# |B − B*| ≤ E entrywise (`_formationTimes`). The factorization of B counts
# where the certificate of its inertia holds for B*, its backward error and
# E together (`_inertiaCertificate`: no eigenvalue of B* within them of
# zero). Where it fails on a B of order at most `_REFORMED_ORDER`, B is
# formed again from its pieces in the extended precision and counted there
# (`_certifiedNegativeInertia`), and the count reports it; else it is its
# value with the bounds they leave (`_inertiaBounds`), and decides only what
# its bounds do (Sean's decisions, 2026-12-17). Rows of B that
# are exactly zero and that E does not reach (of the Hermitian matrix its
# lower triangle describes, which is what the factorizations read) are set
# aside first: each is an exact zero eigenvalue of B*, which no rounding
# moves and which a certificate could not see past (a zero pivot). A B on a
# device is counted on the host. B must be finite: factoring a matrix with
# an entry that is not finite gives pivots that are not numbers, each
# backend its own, and counting the negative ones would count nothing.
# Finite parts get here only where their scales overflow in B (a square, or
# the reciprocal of a subnormal).
function _negativeInertia(B::AbstractMatrix, formation = nothing,
                          equilibration = nothing)::_Count
    all(isfinite, B) || throw(ArgumentError(
        "the bordered system of A − σ has entries that are not finite: the " *
        "scales of A's parts overflow in it, so no count can be trusted; " *
        "rescale the quadratic"))
    # Compiled for the matrices that arrive and never inferred for a
    # caller's, as `_countBelow` (src/solve/direct.jl): the factorizations,
    # the certificate and the formation's bound.
    count = Base.inferencebarrier(_certifiedNegativeInertia)
    return count(B isa Matrix ? B : Matrix(B), formation,
                 equilibration)::_Count
end

# i₋ of a bordered matrix on the host (`_negativeInertia`), and again from
# its pieces in the extended precision (`_extendedType`: Double64 for
# Float64; `_formedAgain`) where the working precision leaves it open, by
# that arithmetic's own formation bound; marked as formed again.
function _certifiedNegativeInertia(host::Matrix{T}, formation,
                                   equilibration)::_Count where {T}
    rows = collect(axes(host, 1))
    count = _countWithin(host, _formationBound(formation, equilibration, rows,
                                               T))
    (_isCertain(count) || formation === nothing ||
     length(rows) > _REFORMED_ORDER) && return count
    return _extended(real(T)) do
        TE = _extendedType(T)
        again = _countWithin(_formedAgain(formation, equilibration, rows, TE),
                             _formationBound(formation, equilibration, rows,
                                             TE))
        _Count(again.value, again.low, again.high, 1)
    end
end

# The largest order of a bordered matrix formed again in the extended
# precision where the working precision's certificate fails (Sean, 2026-12-17:
# at a small order a failed certificate flags that something may be going
# wrong, and forming it again costs little).
const _REFORMED_ORDER = 200

# i₋ of the matrix that the Hermitian B, on the host, lies within E of
# (`within`, z ↦ Ez for z ≥ 0; nothing for B itself), certified or with the
# bounds that B's factorization leaves.
function _countWithin(B::Matrix, within)::_Count
    rows = _countedRows(B, within)
    isempty(rows) && return _Count(0)
    bound = within
    if length(rows) < size(B, 1)
        N = size(B, 1)
        B = B[rows, rows]
        within === nothing || (bound = function (z::AbstractVector)
            y = zeros(eltype(z), N)
            y[rows] .= z
            return within(y)[rows]
        end)
    end
    F = _factorLBLt(B)
    _certified(B, F, bound) && return _Count(F.inertia[2])
    low, high = _inertiaBounds(B, F; formation = bound)
    return _Count(F.inertia[2], low, high)
end

# Whether an LBLᴴ factorization's inertia is certified for A, or with the
# bound E of A's formation (z ↦ Ez, or nothing) for the matrix A was formed
# to be: by the bound with L's comparison matrix (`_inertiaCertificate`),
# O(N²), and where that fails, the same with L⁻¹ formed (O(N³/3)), which the
# comparison matrix overestimates by orders where L is dense (developer
# notes §6, "Certified counts").
_certified(A::AbstractMatrix, F::_LBLtFactors, formation = nothing)::Bool =
    _inertiaCertificate(A, F; formation) <= 1 / 2 ||
    _inertiaCertificate(A, F; inverse = true, formation) <= 1 / 2

# A certified count, and a count with its bounds, of a bordered matrix the
# working precision formed.
_Count(value::Integer)::_Count = _Count(value, value, value)
_Count(value::Integer, low::Integer, high::Integer)::_Count =
    _Count(value, low, high, 0)

# The count from i₋(B) and the rest of Haynsworth's formula, `offset` =
# #{i ∈ S̄: dᵢ < σ} − i₊(Λ): A's count, or a block plan's border's term of
# it, which can be negative (`_borderedShift`).
_offsetCount(negativeB::_Count, offset::Integer)::_Count =
    _Count(negativeB.value + offset, negativeB.low + offset,
           negativeB.high + offset, negativeB.reformed)

# Counts add (a block plan's chunks and its border), and a chunk's counts in
# complex dimensions count twice (its matrices formed again once).
Base.:+(a::_Count, b::_Count)::_Count =
    _Count(a.value + b.value, a.low + b.low, a.high + b.high,
           a.reformed + b.reformed)
Base.:*(k::Integer, c::_Count)::_Count =
    _Count(k * c.value, k * c.low, k * c.high, c.reformed)

# Whether a count certainly finds no eigenvalue below its shift, whether it
# certainly finds some, and whether it is certified exactly; the count where
# it is, nothing where it is not.
_noneBelow(c::_Count)::Bool = c.high <= 0
_someBelow(c::_Count)::Bool = c.low >= 1
_isCertain(c::_Count)::Bool = c.low == c.high
_certainValue(c::_Count)::Union{Int, Nothing} =
    _isCertain(c) ? c.value : nothing

_inertiaCount(compressed::_Compressed, σ::Real, threshold::Real,
              workspace::Workspace = Workspace(); pivot::Real = 0)::_Count =
    _inertiaCount(compressed, _borderedSystem(compressed, σ, threshold,
                                              workspace; forSolving = false,
                                              pivot))

# -----------------------------------------------------------------------------
# The bordered matrix's formation: the bound of its rounding
# -----------------------------------------------------------------------------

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
# U_S is copied exactly.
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
        x[m+1:m+p, :] .= γ(terms, a, b) .*
                         R.(_absWeightedGramTimes(formation, core)) .+
                         unitsΛ .* core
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
            US = _factorRows(compressed, S)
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
    G = zeros(TE, p, p)
    pairs = length(groups) == 1 ? [(1, 1)] : compressed.pairs
    U = [_onHost(group.U) for group in groups]
    for (g, h) in pairs
        runs = _sharedRuns(layout, groups[g].support, groups[h].support)
        isempty(runs) && continue
        rowsOf = _globalRows(layout, groups[g].support)
        block = zeros(TE, size(U[g], 2), size(U[h], 2))
        for (rowsG, rowsH) in _panels(runs)
            _addTimes!(block, view(U[g], rowsG, :)',
                       weights[rowsOf[rowsG]] .* TE.(view(U[h], rowsH, :)))
        end
        G[groups[g].columns, groups[h].columns] .= block
        g == h || (G[groups[h].columns, groups[g].columns] .= block')
    end
    return G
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
    U = [_onHost(group.U) for group in groups]
    panels = [_panels(_sharedRuns(layout, group.support, _allBlocks(layout)))
              for group in groups]
    y = zeros(TE, length(weights), r)                       # Uη
    for (group, Ug, panelsg) in zip(groups, U, panels), (rowsU, rows) in panelsg
        _addTimes!(view(y, rows, :), view(Ug, rowsU, :), η[group.columns, :])
    end
    KV = zeros(TE, m + p, r)
    KV[1:m, :] .= (RE.(dS) .- RE(σ)) .* vS .+ y[S, :]
    y .*= .-weights
    y[S, :] .= vS
    for (group, Ug, panelsg) in zip(groups, U, panels), (rowsU, rows) in panelsg
        _addTimes!(view(KV, m .+ group.columns, :), view(Ug, rowsU, :)',
                   y[rows, :])
    end
    KV[m+1:m+p, :] .-= [isfinite(λ) ? inv(RE(λ)) : zero(RE)
                        for λ in Λhost] .* η
    return equilibration .* KV
end

# The runs of rows that two arrays share, as pairs of ranges, in panels of
# at most `_PANEL` rows, so that what a product takes of them stays in
# cache.
_panels(runs::Vector)::Vector =
    [(first(rows)+k:min(first(rows) + k + _PANEL - 1, last(rows)),
      first(others)+k:min(first(others) + k + _PANEL - 1, last(others)))
     for (rows, others) in runs for k in 0:_PANEL:length(rows)-1]
const _PANEL = 256

# Y += MX in the element type of Y and X, wider than M's: by a product where
# the hardware has it, for Double64 by `_addTwiceTimes!`, and term by term
# otherwise.
_addTimes!(Y::AbstractMatrix{TE}, M::AbstractMatrix,
           X::Matrix{TE}) where {TE <: LinearAlgebra.BlasFloat} =
    multiply!(Y, TE.(M), X, true, true)
function _addTimes!(Y::AbstractMatrix{TE}, M::AbstractMatrix,
                    X::Matrix{TE}) where {TE}
    for c in axes(X, 2), l in axes(X, 1), k in axes(M, 1)
        Y[k, c] += TE(M[k, l]) * X[l, c]
    end
    return Y
end
_addTimes!(Y::AbstractMatrix{Double64}, M::AbstractMatrix{Float64},
           X::Matrix{Double64}) = _addTwiceTimes!(Y, Matrix(M), X)
function _addTimes!(Y::AbstractMatrix{Complex{Double64}},
                    M::AbstractMatrix{<:Union{Float64, ComplexF64}},
                    X::Matrix{Complex{Double64}})
    # By the real and the imaginary parts of the sums over M's.
    parts = [real.(M) imag.(M)]
    Y .= complex.(_addTwiceTimes!(real.(Y), parts, [real.(X); .-imag.(X)]),
                  _addTwiceTimes!(imag.(Y), parts, [imag.(X); real.(X)]))
    return Y
end

# Y += MX for real M in the working precision and Y and X in twice it: the
# double-word product and sum of `Double64` written out on the numbers' two
# parts, the innermost loop over the sums, which are independent, so that it
# is compiled to vector instructions (developer notes §6, "The revision: B
# formed again").
function _addTwiceTimes!(Y::AbstractMatrix{Double64}, M::Matrix{Float64},
                         X::Matrix{Double64})::AbstractMatrix{Double64}
    size(Y) == (size(M, 1), size(X, 2)) && size(M, 2) == size(X, 1) ||
        throw(DimensionMismatch("the sizes of a product differ"))
    high, low = [y.hi for y in Y], [y.lo for y in Y]
    @inbounds for c in axes(X, 2), l in axes(X, 1)
        t, tₗ = X[l, c].hi, X[l, c].lo
        @simd ivdep for k in axes(M, 1)
            u, h = M[k, l], high[k, c]
            q = u * t
            qₗ = muladd(u, tₗ, fma(u, t, -q))
            s = h + q
            e = s - h
            w = low[k, c] + (qₗ + ((h - (s - e)) + (q - e)))
            high[k, c] = s + w
            low[k, c] = w - ((s + w) - s)
        end
    end
    Y .= Double64.(high) .+ low
    return Y
end

# |U_rest|ᴴ diag(w)|U_rest| z for the stacked groups' U of `formation`'s
# pieces, w = 1/|dᵢ − σ| on the eliminated coordinates and 0 elsewhere (as
# their rows of the weighted Gram's scratch, `_borderedSystem`): the
# magnitudes of the weighted Gram times the columns of z (p rows, on the
# host), in two products with |U| on the groups' device, O(np) a column.
# |U_g| takes the scratch of the group's weighted rows, which nothing reads
# once B is formed.
function _absWeightedGramTimes(formation::_Formation,
                               z::AbstractMatrix)::Matrix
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
    magnitudes = [_scratch(workspace, (:weightedGroup, g), group.U, RealT,
                           size(group.U)...)
                  for (g, group) in enumerate(groups)]
    runs = [_sharedRuns(layout, group.support, _allBlocks(layout))
            for group in groups]
    # z crosses to the device once and the groups' parts come back together
    # (`_allOnHost`): a transfer each way per call, not per group
    # (developer notes §9, "The direct methods on many groups").
    zd = _onDeviceOf(d, RealT.(z))
    for (group, A, groupRuns) in zip(groups, magnitudes, runs)
        A .= abs.(group.U)
        zg = zd[group.columns, :]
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
        _setEntries!(out, group.columns, part)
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
    return Array(multiply(absL', multiply(absR, zd))) .+
           Array(multiply(absR', multiply(absL, zd)))
end

# The constants of the formation's rounding in the arithmetic of T, in units
# of eps(T) (developer notes §6, "The bordered matrix's formation"): (a, b)
# of a sum's γ_k, (a·k + b)ε for k rounded terms and runs, and those of S's
# diagonal (c_S) and of Λᵢ⁻¹ on the core's diagonal (c_Λ). IEEE arithmetic
# and BigFloat's, rounded correctly, round an operation by u = ε/2, and a
# complex product's fused multiply–adds round each part twice. Double64's
# operations are not rounded correctly: double-word arithmetic's proven
# bounds (Joldes, Muller and Popescu, 2017) are 3u², 5u² and 9.8u² (u =
# 2⁻⁵³) for a sum, a product and a quotient, 0.75, 1.25 and 2.45 of
# ε = 4u² (measured against BigFloat at 320 bits: at most 0.66ε), so that a
# weighted Gram's term, two products and a reciprocal of a difference, is
# within 6ε and each sum adds 0.75ε; its complex products, three times a
# real one's per term, as IEEE's, with twice the fixed part.
_formationUnits(::Type{T}) where {T} =
    (real(T) <: Double64 ? (T <: Complex ? (3.0, 24.0, 1.0, 6.0) :
                                           (1.0, 12.0, 1.0, 6.0)) :
     T <: Complex ? (1.5, 3.0, 1.0, 1.0) :
                    (0.5, 3.0, 1.0, 1.0))::NTuple{4, Float64}

# Solve (A − σI) X = rhs (offsets = false), or the stationarity system with
# the groups' offsets β (offsets = true, solve(q)), through the bordered
# system of the shift, into X (which must not alias rhs; element type that of
# rhs and the factored part promoted), with the factored correction formed in
# workspace storage. Throws SingularException when the small system is
# singular. With `again` (without offsets) it is solved a second time with
# the forces η that the first solution puts on the columns taken off the
# right-hand side, W = rhs − U₊η, and Λ⁻¹η in their place on the core's rows:
#
#     (D − σ)X + U₊η′ = W,    U₊ᴴX − Λ⁻¹η′ = Λ⁻¹η,
#
# the same X, with the small η′ left to find. On an eliminated coordinate X
# is (rhs − U₊η)/(d − σ), and where rhs lies along stiff columns the two
# terms cancel; W/(d − σ) is what is left of them. The first solution's error
# is η's rounding along the columns, with a residual of ε‖A‖/|d − σ| of rhs;
# the second's is that of W's rounding, which is not along them, with a
# residual of a few ε of rhs. W stays in the workspace (`:lessForces`). A
# coupled system's halves (`_smallSolution!`, `_fromSmallSolution!`) are in
# src/rules/coupled.jl.
function _borderedSolve!(X::AbstractMatrix, compressed::_Compressed,
                         system::Union{_BorderedSystem, _CoupledSystem},
                         rhs::AbstractMatrix, offsets::Bool,
                         workspace::Workspace; again::Bool = false
                         )::AbstractMatrix
    rhs = _lessRemainder(rhs, compressed, offsets, workspace)
    solution = _smallSolution!(X, compressed, system, rhs, offsets, workspace)
    again && (solution = _smallSolution!(
        X, compressed, system,
        _lessForces!(X, compressed, rhs, first(solution), workspace)...,
        workspace))
    return _fromSmallSolution!(X, compressed, system, solution..., workspace)
end

# What a second pass solves for, from the small system's solution of the
# first, whose last rows are the columns' forces η: W = rhs − U₊η, in the
# workspace, and Λ⁻¹η for the core's rows as `_smallSolution!` takes offsets.
function _lessForces!(X::AbstractMatrix, compressed::_Compressed,
                      rhs::AbstractMatrix, solution::Matrix,
                      workspace::Workspace)::Tuple
    forces = solution[end-length(compressed.Λhost)+1:end, :]
    W = _scratch(workspace, :lessForces, X, eltype(X), size(X)...)
    W .= rhs .- _factorTimes!(W, compressed, forces)
    return W, .-forces ./ compressed.Λhost
end

# The two halves of a bordered solve: X = (D − σ)⁻¹rhs on S̄, zero on S, and
# the small system's solution [x_S; η] on the host, with the groups' offsets
# (`offsets` true) or given ones, p rows on the host; then X with the
# columns' forces η substituted, and x_S on S.
function _smallSolution!(X::AbstractMatrix, compressed::_Compressed,
                         system::_BorderedSystem, rhs::AbstractMatrix,
                         offsets::Union{Bool, AbstractMatrix},
                         ::Workspace)::Tuple{Matrix}
    X .= system.inverseDiagonal .* rhs       # (D_S̄ − σ)⁻¹ rhs_S̄, zero on S
    smallRhs = _smallRightHandSide(X, compressed, system.S, eltype(system.B),
                                   rhs, offsets)
    return (isempty(smallRhs) ? smallRhs : _smallSolve(system, smallRhs),)
end

# The right-hand side of the small system on [x_S; η], on the host, from
# X = (D − σ)⁻¹rhs off S: rhs on S, and on the core's rows −U₊ᴴX less the
# groups' offsets (`offsets` true) or given ones; TB the system's own element
# type.
function _smallRightHandSide(X::AbstractMatrix, compressed::_Compressed, S,
                             ::Type{TB}, rhs::AbstractMatrix,
                             offsets::Union{Bool, AbstractMatrix}
                             )::Matrix where {TB}
    (; layout, groups, Λhost) = compressed
    m, p = length(S), length(Λhost)
    smallRhs = zeros(promote_type(eltype(rhs), TB), m + p, size(rhs, 2))
    m + p == 0 && return smallRhs
    m > 0 && (smallRhs[1:m, :] .= Array(rhs[S, :]))
    # The groups' measurements stay on the device until all are taken, and
    # are read with one transfer (`_allOnHost`).
    tops = AbstractMatrix[]
    for group in groups
        top = _measure(layout, group, X)
        offsets === true && (top .+= group.β)
        push!(tops, top)
    end
    for (group, top) in zip(groups, _allOnHost(tops))
        _setEntries!(smallRhs, m .+ group.columns, top)
    end
    core = view(smallRhs, m+1:m+p, :)
    offsets isa Bool || (core .+= offsets)
    core .= .-core
    return smallRhs
end
function _fromSmallSolution!(X::AbstractMatrix, compressed::_Compressed,
                             system::_BorderedSystem, solution::Matrix,
                             workspace::Workspace)::AbstractMatrix
    (; inverseDiagonal, S) = system
    m, p = length(S), length(compressed.Λhost)
    if p > 0
        correction = _scratch(workspace, :factorTimes, X,
                              promote_type(eltype(compressed.prototype),
                                           eltype(solution)), size(X)...)
        X .= X .- inverseDiagonal .*
                  _factorTimes!(correction, compressed, solution[m+1:m+p, :])
    end
    m > 0 && (view(X, S, :) .+= _onDeviceOf(X, solution[1:m, :]))
    return X
end

# B⁻¹·rhs for the small matrix B of a bordered or coupled system, through
# its equilibration. The first call factors B and the system keeps the
# factorization, so that a system is factored once however many right-hand
# sides it solves: the refinement steps of a solve, the fields, and for a
# Lagrangian's slot the Hessian's columns (developer notes §6).
# A right-hand side of another element type than B's is solved as before,
# with `solveLU`'s promotion of both. Throws SingularException when B is
# singular.
function _smallSolve(system::Union{_BorderedSystem, _CoupledSystem},
                     rhs::AbstractMatrix)::Matrix
    (; B, equilibration, factorization) = system
    scaled = equilibration .* rhs
    eltype(scaled) === eltype(B) ||
        return equilibration .* solveLU(B, scaled)
    F = factorization[]
    F === nothing && (F = factorization[] = factorLU(B))
    return equilibration .* solveLU(F, scaled)
end

# Whether the working precision resolves a bordered system, so that its
# solutions have digits in every direction: whether the roundings of its
# entries, equilibrated, are small against its inverse's reciprocal. For
# systems whose count's certificate did not say so already: it takes the
# rounding of a sum at its bound, `_SUM_ROUNDINGS` at what it is.
function _isResolved(system::_BorderedSystem)::Bool
    isempty(system.B) && return true
    T, e = eltype(system.B), system.equilibration
    inverse = _smallSolve(system, Matrix{T}(Diagonal(inv.(e)))) ./ e
    return 4 * _SUM_ROUNDINGS * eps(real(T)) * opnorm(inverse, Inf) <= 1
end
const _SUM_ROUNDINGS = 4

# The place of a system's factorization before its first solve.
_noFactorization()::Base.RefValue{Union{Nothing, LUFactorization}} =
    Ref{Union{Nothing, LUFactorization}}(nothing)

# The right-hand side of the stationarity system (`offsets`): rhs less the
# linear part of the columns the compression removed (`_reduceGroup`), in
# workspace storage; rhs itself otherwise.
function _lessRemainder(rhs::AbstractMatrix, compressed::_Compressed,
                        offsets::Bool, workspace::Workspace)::AbstractMatrix
    (offsets && compressed.remainder !== nothing) || return rhs
    out = _scratch(workspace, :lessRemainder, rhs,
                   promote_type(eltype(rhs), eltype(compressed.remainder)),
                   size(rhs)...)
    out .= rhs .- compressed.remainder
    return out
end

# T⁻ᴴX, TX and TᴴX of the factor basis of P − σ = T D_T Tᴴ, into new
# arrays, for the Lanczos congruence and `_diagonalEigen` (the solves map
# through `_transform!` into workspace storage).
_applyTInverseAdjoint(factor::_PointwiseFactor, q, Z)::AbstractVecOrMat =
    _transform(factor, q.pointwise, Z, :inverseAdjoint)
_applyT(factor::_PointwiseFactor, q, Z)::AbstractVecOrMat =
    _transform(factor, q.pointwise, Z, :multiply)
_applyTAdjoint(factor::_PointwiseFactor, q, X)::AbstractVecOrMat =
    _transform(factor, q.pointwise, X, :adjoint)
