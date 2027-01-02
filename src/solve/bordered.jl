# The bordered systems of the direct methods (developer notes §6): the
# products with the compressed factor, the small set, the system B(σ),
# its equilibration, its inertia and its solves. The bound of the system's
# formation is in formation.jl.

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
        return _onHost(multiply(only(groups).U', only(work)))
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
# proper, src/rules/coupled.jl), with U's rows on S. With `among` (a
# device mask), of the coordinates that it marks alone: a border's loose
# ones (src/solve/border.jl).
function _partition(compressed::_Compressed{RealT}, center::Real,
                    threshold::Real; forced = nothing, pivot::Real = 0,
                    among = nothing)::_Partition where {RealT}
    (; d) = compressed
    small = abs.(d .- RealT(center)) .<= threshold
    pivot > 0 && (small .|= _smallPivots(compressed, center, pivot))
    forced === nothing || (small .|= forced)
    among === nothing || (small .&= among)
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
#
# Where a stretch of the rows is longer than a run (`runRows`; `_rowRuns`,
# src/solve/stages.jl) the weighted Gram matrix is taken run by run and the
# weighted rows are held a run at a time; otherwise by one product a pair
# of groups, as it was. The system's solves and its formation's bound then
# take their passes in the same runs.
_borderedSystem(compressed::_Compressed, σ::Real, threshold::Real,
                workspace::Workspace = Workspace();
                forSolving::Bool = true, pivot::Real = 0,
                runRows::Integer = _RUN_ROWS[])::_BorderedSystem =
    _borderedSystem(compressed, σ, _partition(compressed, σ, threshold;
                                              pivot),
                    workspace; forSolving, runRows)

function _borderedSystem(compressed::_Compressed{RealT}, σ::Real,
                         part::_Partition, workspace::Workspace = Workspace();
                         forSolving::Bool = true,
                         runRows::Integer = _RUN_ROWS[]
                         )::_BorderedSystem where {RealT}
    (; layout, d) = compressed
    T = eltype(compressed.prototype)
    σ = RealT(σ)
    inverseDiagonal = forSolving ?
                      _scratch(workspace, :inverseDiagonal, d, RealT,
                               length(d)) : nothing
    forSolving && (inverseDiagonal .= ifelse.(part.small, zero(RealT),
                                              inv.(d .- σ)))
    # #{i ∈ S̄: dᵢ < σ}, as the count over all i less the count over S.
    negativeRest = count(<(σ), d) - count(<(σ), part.dS)
    m = length(part.S)
    # (D_S̄ − σ)⁻¹U_g, zero on S: a group's whole, or its rows `stacked` on
    # the flat x's `rows` (a run's), by the same operations entry by entry.
    weigh!(scratch, group)::AbstractMatrix =
        forSolving ?
        (scratch .= _supportRows(inverseDiagonal, layout, group.support) .*
                    group.U) :
        (scratch .= ifelse.(_supportRows(part.small, layout, group.support),
                            zero(T),
                            group.U ./
                            (_supportRows(d, layout, group.support) .- σ)))
    weigh!(scratch, group, stacked, rows)::AbstractMatrix =
        forSolving ?
        (scratch .= view(inverseDiagonal, rows) .* view(group.U, stacked, :)) :
        (scratch .= ifelse.(view(part.small, rows), zero(T),
                            view(group.U, stacked, :) ./
                            (view(d, rows) .- σ)))
    runs = _rowRuns(compressed, runRows)
    B, work = _borderedMatrix(weigh!, compressed, σ, part, workspace, T,
                              runs)
    equilibration = _equilibration(B, m, _coreMagnitudes(compressed, B, m,
                                                         work))
    B .= equilibration .* B .* transpose(equilibration)
    return _BorderedSystem(inverseDiagonal, part.S, B, equilibration,
                           negativeRest,
                           _formation(compressed, σ, part.small, part.S,
                                      part.dS, nothing, workspace; runs),
                           _noFactorization())
end

# The matrix of a bordered system at σ, before its equilibration, in the
# element type TB: D_S − σ on the partition's small set, U_S beside it, and
# the core −G (`_coreBlock!`) from the scratch blocks
# work_g = (D_S̄ − σ)⁻¹U_g, which `weigh!(work_g, group)` writes: zero on S,
# and on every coordinate that is not eliminated through the diagonal.
# Returns the matrix and the blocks. It is the one assembly of the whole
# quadratic's system, a chunk's (`_borderedSystem`) and a border's
# (`_borderSystem`, src/solve/border.jl).
#
# With `runs` (`_rowRuns`) the weighted Gram matrix is taken run by run,
# `weigh!(buffer, group, stacked, rows)` writing a run's weighted rows, and
# no block is held whole: in the blocks' place it returns the function
# g ↦ Σᵢ |work_g|ᵢₖ|U_g|ᵢₖ, the column sums that `_coreMagnitudes` reads of
# them.
function _borderedMatrix(weigh!, compressed::_Compressed, σ::Real,
                         part::_Partition, workspace::Workspace, ::Type{TB},
                         runs::Union{Nothing, _RowRuns} = nothing
                         )::Tuple{Matrix{TB}, Any} where {TB}
    (; groups, Λhost) = compressed
    m, p = length(part.S), length(Λhost)
    B = zeros(TB, m + p, m + p)
    for i in 1:m
        B[i, i] = part.dS[i] - σ
    end
    p > 0 || return B, Any[]
    B[1:m, m+1:m+p] .= part.US
    B[m+1:m+p, 1:m] .= part.US'
    core = view(B, m+1:m+p, m+1:m+p)
    if runs !== nothing
        _coreBlock!(core, compressed,
                    _weightedGramInRuns(weigh!, compressed, runs, workspace))
        return B, g -> _weightedSumsInRuns(weigh!, compressed, runs,
                                           workspace, g)
    end
    # U_S̄ᴴ(D_S̄ − σ)⁻¹U_S̄ through the scratch blocks (D_S̄ − σ)⁻¹U_S̄.
    work = [_scratch(workspace, (:weightedGroup, g), group.U,
                     eltype(group.U), size(group.U)...)
            for (g, group) in enumerate(groups)]
    foreach(weigh!, work, groups)
    _coreBlock!(core, compressed, work)
    return B, work
end

# The pieces of a bordered system's matrix (`_Formation`) at σ, with the
# small set S (its mask `small`, its indices and d_S) and the coordinates
# eliminated through the diagonal: the others, or those of them that `loose`
# marks (a border's). Its weighted Gram's sums run over at most `terms`
# rounded terms and runs: the eliminated rows, and the most runs of shared
# blocks over the pairs of groups (`_weightedGram`), or, for a matrix
# formed with its rows in runs (`runs`, `_rowRuns`), all of those.
function _formation(compressed::_Compressed, σ::Real, small, S,
                    dS::Vector, loose, workspace::Workspace;
                    runs::Union{Nothing, _RowRuns} = nothing)::_Formation
    (; layout, d, groups) = compressed
    eliminated = loose === nothing ? length(d) - length(S) :
                                     count(loose .& .!small)
    shared = length(groups) == 1 && size(only(groups).U, 1) == length(d) ? 1 :
        maximum(((g, h),) -> length(_sharedRuns(layout, groups[g].support,
                                                groups[h].support)),
                compressed.pairs; init = 1)
    # (With its rows in runs a sum has one more rounded term for each of
    # the products that it adds.)
    pieces = runs === nothing ? 0 :
             sum(stretch -> _runCount(stretch, runs), runs.stretches)
    return _Formation(compressed, real(eltype(d))(σ), small, loose,
                      Vector{Int}(Array(S)), dS,
                      eliminated + max(shared, pieces), Any[], workspace,
                      runs)
end

# The core block −G of a bordered matrix, G = Λ⁻¹ + U_S̄ᴴ(D_S̄ − σ)⁻¹U_S̄,
# into `core` (p × p, the matrix's own, on the host), from the scratch
# blocks work_g = (D_S̄ − σ)⁻¹U_g (zero on the coordinates of S): the
# Hermitian part of their weighted Gram, less Λ⁻¹ on the diagonal
# (`_borderedSystem`; a block plan's border, `_borderSystem` of
# src/solve/border.jl).
_coreBlock!(core::AbstractMatrix, compressed::_Compressed,
            work::AbstractVector)::AbstractMatrix =
    _coreBlock!(core, compressed, _weightedGram(compressed, work))

# The same from the weighted Gram matrix itself.
function _coreBlock!(core::AbstractMatrix, compressed::_Compressed,
                     weightedGram::Matrix)::AbstractMatrix
    core .= .-(weightedGram .+ weightedGram') ./ 2
    for (i, λ) in enumerate(compressed.Λhost)
        core[i, i] -= inv(λ)
    end
    return core
end

# For the rows of the core of a bordered matrix B (its rows after the first
# m) that are zero within it, the magnitude of the terms of their diagonal
# entry, |Λₖ⁻¹| + Σᵢ |Uᵢₖ|²/|dᵢ − σ| over the eliminated coordinates, from
# the scratch blocks work_g = (D − σ)⁻¹U_g (zero on the coordinates of S),
# over the stacked core on the host; zero for the other rows, and nothing
# where no row of the core is zero. A row whose terms cancel exactly (an
# equality's column over eliminated coordinates whose dᵢ − σ have both
# signs) has their magnitude for its scale, which is the scale of its
# formation's rounding (`_equilibration`). `others(rows)`: the magnitudes
# of the other terms taken off those rows (a border's chunks'), added to
# these.
function _coreMagnitudes(compressed::_Compressed{RealT}, B::AbstractMatrix,
                         m::Integer, work, others = nothing
                         )::Union{Nothing, Vector{RealT}} where {RealT}
    (; groups, Λhost) = compressed
    core = view(B, m+1:size(B, 1), m+1:size(B, 2))
    zeroRows = [k for k in eachindex(Λhost) if all(iszero, view(core, k, :))]
    isempty(zeroRows) && return nothing
    magnitudes = zeros(RealT, length(Λhost))
    for (g, group) in enumerate(groups)
        any(in(group.columns), zeroRows) || continue
        # (A function gives the sums where no block is held: taken by runs.)
        sums = work isa Function ? work(g) :
               Array(vec(sum(abs.(work[g]) .* abs.(group.U); dims = 1)))
        for k in zeroRows
            k in group.columns || continue
            magnitudes[k] = abs(inv(Λhost[k])) +
                            sums[k - first(group.columns) + 1]
        end
    end
    others === nothing || (magnitudes[zeroRows] .+= others(zeroRows))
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
# for the matrix that B's pieces form (`_negativeInertia`). A system of the
# pieces alone whose small set is not empty has two matrices to count by,
# its own and the one with the small set emptied (`_emptiedCount`), taken
# in the order of `_countInOrder`; a border's system (its loose
# coordinates) and a coupled one's (its product terms) have their own.
function _inertiaCount(compressed::_Compressed,
                       system::_BorderedSystem)::_Count
    formation = system.formation
    emptiable = formation isa _Formation && formation.loose === nothing &&
                isempty(formation.products)
    return _countInOrder(
        compressed, emptiable ? length(formation.S) : 0,
        () -> _systemCount(compressed, system),
        () -> _emptiedCount(compressed, formation.σ,
                            _subWorkspace(formation.workspace, :emptied)))
end

# A count by the two matrices of a system whose small set holds m
# coordinates: `own()`, the count of the system's own matrix, and
# `emptied()`, the count with the small set emptied where it is certain and
# nothing otherwise. With an empty small set the two are one matrix. Where
# the small set holds as many coordinates as the structure has columns, or
# more, the emptied one goes first: the system's own matrix then has the
# small set's eigenvalues at d − σ under its factorization's backward
# error, and on a flat value it is singular. Below that the system's own
# goes first: it holds a few small pivots as they are, where emptying them
# divides by them and the working precision's certificate fails. Either
# way the other is taken where the first is left open (developer notes §6,
# "The count where the diagonal is flat").
function _countInOrder(compressed::_Compressed, m::Integer, own,
                       emptied)::_Count
    m == 0 && return own()
    if m >= max(1, length(compressed.Λhost))
        first = emptied()
        return first === nothing ? own() : first
    end
    kept = own()
    _isCertain(kept) && return kept
    second = emptied()
    return second === nothing ? kept : second
end

# The count of `_inertiaCount` from the system's own matrix.
function _systemCount(compressed::_Compressed,
                      system::_BorderedSystem)::_Count
    negativeB = isempty(system.B) ? _Count(0) :
                _negativeInertia(system.B, system.formation,
                                 system.equilibration)
    return _offsetCount(negativeB, _countOffset(compressed, system))
end

# The count of A below σ taken with the small set emptied, for a structure
# of the pieces alone (developer notes §6, "The count where the diagonal
# is flat"): the count where it is certain, and nothing where it is left
# open.
#
# A count needs no small set: every coordinate with dᵢ ≠ σ can leave
# through the diagonal, since the bound of the core's formation is
# entrywise in the magnitudes of the eliminated terms and so holds for a
# small pivot as it stands (`_formationTimes`). The small set is then the
# coordinates with dᵢ = σ exactly, m₀ of them, and the bordered matrix
# [0 U₀; U₀ᴴ −G] of the order m₀ + p, where the system's own has the order
# of its small set: all of the rows where the diagonal is flat, a matrix
# that is allocated and factored dense and whose n − p eigenvalues at
# d − σ lie under that factorization's backward error.
#
# Where U₀ has full column rank, [0 U₀; U₀ᴴ −G] has p negative eigenvalues
# whatever G is: it is congruent to [0 R; Rᴴ 0] and m₀ − p zeros, R the
# invertible factor of U₀. The count is then #{dᵢ < σ} + p − i₊(Λ), with
# nothing formed over the rows (`_fullColumnRank`). Otherwise, with fewer
# than `_EMPTIED_ZEROS` exact zeros, it is the count of that matrix
# (`_systemCount`), where it is certain.
function _emptiedCount(compressed::_Compressed{RealT}, σ::Real,
                       workspace::Workspace
                       )::Union{Nothing, _Count} where {RealT}
    σ = RealT(σ)
    # (A core that is zero has no inverse for the bordered matrix to hold:
    # left to the system's own count, which says so.)
    any(iszero, compressed.Λhost) && return nothing
    part = _partition(compressed, σ, zero(RealT))
    m₀, p = length(part.S), length(compressed.Λhost)
    _fullColumnRank(part.US) &&
        return _Count(count(<(σ), compressed.d) + p -
                      count(>(0), compressed.Λhost))
    m₀ < _EMPTIED_ZEROS || return nothing
    system = _borderedSystem(compressed, σ, part, workspace;
                             forSolving = false)
    all(isfinite, system.B) || return nothing
    kept = _systemCount(compressed, system)
    return _isCertain(kept) ? kept : nothing
end

# The most exact zeros that a count with the small set emptied keeps in a
# matrix of its own (`_emptiedCount`), where their rows do not have full
# column rank: with more, that matrix would be allocated and factored
# dense in the rows where the diagonal is flat, which the count is there
# to spare.
const _EMPTIED_ZEROS = 64

# Whether U (m × p, on the host) certainly has full column rank: UᴴU has no
# eigenvalue at or below zero, certified by its factorization within the
# rounding of its product, γ_{m+1}|U|ᴴ|U| entrywise in the arithmetic's
# units (`_formationUnits`, as a product term's of the bordered matrix). A
# U without columns has; one with fewer rows than columns has not.
function _fullColumnRank(U::Matrix{T})::Bool where {T}
    m, p = size(U)
    p == 0 && return true
    m >= p || return false
    a, b = _formationUnits(T)
    c = (a * (m + 1) + b) * eps(real(T))
    c < 1 || return false
    H = hermitianPart(U' * U)
    all(isfinite, H) || return false
    absU = abs.(U)
    E = (c / (1 - c)) .* (absU' * absU)
    F = _factorLBLt(H)
    return F.inertia[2] == 0 && F.inertia[3] == 0 &&
           _certified(H, F, z -> E * z)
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
    # caller's, as `_countBelow` (src/solve/direct/shifts.jl): the
    # factorizations, the certificate and the formation's bound.
    count = Base.inferencebarrier(_certifiedNegativeInertia)
    return count(B isa Matrix ? B : Matrix(B), formation,
                 equilibration)::_Count
end

# i₋ of a bordered matrix on the host (`_negativeInertia`), and again from
# its pieces in the extended precision (`_extendedType`: double-double for
# Float64; `_formedAgain`) where the working precision leaves it open, by
# that arithmetic's own formation bound; marked as formed again. A count
# that the errors of a coupled system's rule blocks leave open is not formed
# again: they are the factorizations' and stay (`_openBySolves`).
function _certifiedNegativeInertia(host::Matrix{T}, formation,
                                   equilibration)::_Count where {T}
    rows = collect(axes(host, 1))
    count = _countWithin(host, _formationBound(formation, equilibration, rows,
                                               T))
    (_isCertain(count) || formation === nothing ||
     length(rows) > _REFORMED_ORDER ||
     _openBySolves(host, formation, equilibration)) && return count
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

# The count of A below σ taken alone, with no system to solve with: by the
# bordered system at `threshold` and by the one with the small set emptied
# (`_emptiedCount`), in the order of `_countInOrder`, so that where the
# small set is large the emptied count comes before a system of that order
# is built.
function _inertiaCount(compressed::_Compressed, σ::Real, threshold::Real,
                       workspace::Workspace = Workspace();
                       pivot::Real = 0)::_Count
    part = _partition(compressed, σ, threshold; pivot)
    return _countInOrder(
        compressed, length(part.S),
        () -> _systemCount(compressed,
                           _borderedSystem(compressed, σ, part, workspace;
                                           forSolving = false)),
        () -> _emptiedCount(compressed, σ,
                            _subWorkspace(workspace, :emptied)))
end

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
    runs = _runsOf(system)
    runs === nothing ||
        return _solveInRuns!(X, compressed, system, runs, rhs, offsets,
                             workspace; again)
    solution = _smallSolution!(X, compressed, system, rhs, offsets, workspace)
    again && (solution = _smallSolution!(
        X, compressed, system,
        _lessForces!(X, compressed, rhs, first(solution), workspace)...,
        workspace))
    return _fromSmallSolution!(X, compressed, system, solution..., workspace)
end

# The runs in which a bordered system's rows are taken (`_rowRuns`), or
# nothing: by whole arrays, as a coupled system's always are.
_runsOf(system::_BorderedSystem)::Union{Nothing, _RowRuns} =
    system.formation.runs
_runsOf(::_CoupledSystem)::Nothing = nothing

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
