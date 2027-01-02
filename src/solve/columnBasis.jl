# The factored part on a rough basis of its columns (developer notes §6,
# "The columns' basis"): what every solve and definite check runs on.
#
# A factor group's columns may be dependent, or nearly so: a constraint's
# column beside those of its parts, one the objective shares, any column
# beside a dense objective's, or, on S, one that differs from another by the
# equalities' columns. Where such columns are stiff the terms u_jγ_j of the
# solution are large and cancel, and their rounding is the solution's error,
# in every method. So each group is written on a basis of its columns whose
# members are apart from each other: with K the columns kept and the others
# u_j = U_K r_j + w_j, for any coefficients r_j,
#
#     UCUᴴ = U′C′U′ᴴ,   U′ = [U_K W],   C′ = RCRᴴ,   R = [I r; 0 I],
#
# and Uᴴx + β = Rᴴ(U′ᴴx + β′) with β′_K = β_K and β′_j = β_j − r_jᴴβ_K, so
# that the group is the same function of x. A column in the span of the
# others leaves (w_j = 0), and one near it is replaced by its remainder w_j,
# formed with β′_j to twice the working precision, since both are what is
# left of terms that cancel. The basis is rough: only a column within
# `_NEAR` of the span is folded, and the others are copied. A group that is
# written on its basis has the basis's columns at norms in [1/2, 1), brought
# there by powers of two, exactly, so that its core alone says how stiff each
# is, whatever is left of a column (`_unitScales`).
#
# The stiffest columns are taken first, and a column is folded onto those
# before it alone, so that R carries no large core into a small one, where
# the small one's digits would be lost. Among columns alike in stiffness
# (within `_ALIKE` of each other) the one farthest from the span of those
# taken comes first, a column as given before what a fold has left of
# another: which of them leave is then what their directions say, and not
# the order that they came in, which may leave the basis as skew as it
# likes (developer notes §6, "What the basis's skew costs"). An equality is
# the stiffest of all:
# the columns F of the equalities beside a group (`_equalitiesBeside`) are
# taken before its own, which are folded onto them too, and leave at the
# end, since on S = {Fᴴx + φ = 0} their arguments are zero. The group is then
# the same function of x on S, not off it.
#
# Nothing else depends on how stiff a column is, so a basis serves other
# cores too while their order holds: a caller of a Lagrangian's evaluation
# slots holds it (`SolveSetup`), and each point checks it, at a small part of
# the cost of making it.
#
# The group's core on the basis is a small matrix whose terms may cancel:
# cores of opposite signs on columns that depend on each other, a stiff core
# of low rank beside a light one, a stiff column on lighter ones. What the
# working precision keeps of it is then less than the group as given holds,
# and so is what a factorization of it keeps. The sizes of the terms say
# where (`_cancels`), and so do those of the force that its offsets put on
# the basis: there both are formed in the extended precision and the core is
# factored there, and the group comes back on its independent factors,
# rounded once (`_decomposedForm`; developer notes §6, "The core where its
# terms cancel"). A group whose columns are all apart is read for the same.

# =============================================================================
# The quadratic on a basis of its columns
# =============================================================================

# How near to the span of the columns before it, relative to its norm (the
# sine of its angle to it), a column is folded into them.
const _NEAR = 1 / 8

# How many times as stiff as another a column may be and count as alike to
# it, for the order in which a pass takes them (`_takeFarthest`): what a
# column loses of its core to a stiffer one of its like that is folded onto
# it is that many times its rounding.
const _ALIKE = 16

# How many times a column's own weight, or what arrived on it when a held
# basis was made, may arrive on it from the columns folded onto it before
# the basis is made again (`_serves`): what the cores lose by it is that
# many times their rounding.
const _DRIFT = 10

# How far the terms of an entry of a group's core on its basis may exceed
# what the entry's rows hold, on columns of unit norm, before they are summed
# in the extended precision (`_coreOnBasis`): what the core loses otherwise
# is that many times its rounding.
const _CANCELLING = 8

# How many times ε of its terms is zero for what the coefficients of a column
# that left the basis put on those kept (`_foldedOffsets`, `_entryOnBasis`):
# the coefficients are right to their own rounding.
const _LEFT_TO = 4

# The rounding of a sum in the extended precision under which an entry of
# a core or a force formed there counts as zero, in units of that
# precision's ε times the sizes of the entry's terms (`_wideCore`), and the
# tolerance of the factorization that follows it.
const _WIDE_SUM = 100

# The part of a coefficient's mantissa, from its last bit, that is zero in
# one taken for exact (`_isShort`): a column that leaves the basis with
# such coefficients alone, none with a lost part beside it, has what their
# rounding lost from the correction as it is, and the others from their
# remainders (`_projectedOff`).
const _SHORT_PART = 1 // 2

# How far the terms that a pivot of a group's core on its basis was summed
# from may exceed what is left of it and what the diagonal holds along its
# column before the core is formed and factored in the extended precision
# (`_cancels`): what the working precision loses of the group otherwise is
# at most that many times its rounding. (An ordinary dense core has pivots
# of some tens of times their terms, and stays as it is.)
const _PIVOT_TERMS = 1024

# q with each factor group's columns on a rough basis (see above): the same
# function of x to rounding, constant included, on S where q is held to
# equalities; q itself where no group has a column near the span of its
# others and of the equalities beside it (`_equalitiesBeside`). A folded
# group has the basis's columns and the core C′ on them; where a column left
# with an offset of its own, which moves the offsets of those it was folded
# onto, it comes back decomposed (`_completedSquare`), with what the core
# does not reach in the linear part; and so does a group, folded or not,
# whose core loses to the working precision what its terms cancel to, from
# the extended precision (`_decomposedForm`). An equality group, a group of one
# column with no equality beside it and one for which `leave` holds stay as
# they are, unread; so does a group whose numbers are not finite.
#
# From a caller that assembles its quadratic again and again: `holds`, the
# groups' bases as they were at the last assembly (`_HeldBasis`, by the
# group's number), kept up here, for the same equalities. `kept`: a Gram
# matrix that a caller has, of q's groups, or of the groups as this gave them
# at the last assembly, read for those whose columns are the same.
function _onColumnBasis(q::Quadratic{T}; leave = _ -> false,
                        holds::Union{Nothing, Dict{Int, _HeldBasis}} = nothing,
                        kept::Union{Nothing, _KeptGram} = nothing
                        )::Quadratic{T} where {T}
    q.lowRank === nothing && return q
    beside = _equalitiesBeside(q)
    several = [g for (g, group) in enumerate(q.lowRank)
               if !group.hard && size(group.U, 2) + length(beside[g]) > 1 &&
                  !leave(group)]
    isempty(several) && return q
    held = [_heldFor(holds, g, q.lowRank[g]) for g in several]
    parts = _tuplesOnHost([_basisParts(q, g, beside[g], hold, kept)
                           for (g, hold) in zip(several, held)])
    groups, b, c = nothing, q.b, q.c
    for (g, hold, part) in zip(several, held, parts)
        group = q.lowRank[g]
        found = _groupBasis!(holds, g, hold, q, beside[g], part)
        # (The equalities' offsets stand behind the group's own.)
        C = part[end-1]
        β = part[end][axes(C, 1)]
        if found === nothing
            gram = hold === nothing ? part[1] : hold.gram
            folded = _apartGroup(q, group, gram, C, β)
            folded === nothing && continue
        else
            alone, U′, basis = found
            given = (; β, basis, beside = () -> _heldBeside(q, group, U′))
            folded = _foldedGroup!(holds === nothing ? nothing : holds[g],
                                   group, alone, U′, C, given)
        end
        groups === nothing && (groups = copy(q.lowRank))
        folded.group isa eltype(groups) ||
            (groups = LowRank[group for group in groups])
        groups[g] = folded.group
        c -= folded.constant
        folded.linear === nothing && continue
        b === q.b && (b = b === nothing ?
                          fill!(similar(_prototype(q), T, q.n), 0) : copy(b))
        _addFactorProduct!(b, q.layout, folded.linear, folded.linear.β, -1)
    end
    groups === nothing && return q
    typeof(groups) == typeof(q.lowRank) || (groups = _groupVector(groups))
    return Quadratic{T}(q, c, b, q.D, groups, q.couplings, q.offsets, q.rules)
end

# =============================================================================
# Helpers
# =============================================================================

# -----------------------------------------------------------------------------
# The equalities beside a group
# -----------------------------------------------------------------------------

# For each factor group the equality groups beside it: those on blocks of its
# own support, in its field, whose columns its own can be folded onto without
# leaving its rows. (A column that depends on equalities elsewhere keeps that
# dependence, as one that depends on other groups' columns does.) With `!==`
# for `fields`, those in the other field.
function _equalitiesBeside(q::Quadratic, fields = ===)::Vector{Vector{Int}}
    groups = q.lowRank
    beside = fill(Int[], length(groups))
    _hasEqualities(q) || return beside
    from = Dict{Int, Vector{Int}}()                  # by their first blocks
    for (e, group) in enumerate(groups)
        group.hard && push!(get!(Vector{Int}, from, first(group.support)), e)
    end
    for (g, group) in enumerate(groups)
        group.hard && continue
        found = Int[]
        for k in group.support, e in get(from, k, ())
            fields(eltype(groups[e]), eltype(group)) &&
                all(l -> insorted(l, group.support), groups[e].support) &&
                push!(found, e)
        end
        isempty(found) || (beside[g] = found)
    end
    return beside
end

# The layout that a group's rows stack the blocks of: the quadratic's, or
# that of its coordinates for a complex group of a mixed one.
_groupLayout(q::Quadratic, group)::BlockLayout =
    _onCoordinates(q.layout, group) ? _coordinateLayout(q.layout) : q.layout

# The columns of the equality groups `equalities` on the rows of `group`,
# which has all their blocks; nothing for none.
function _equalityColumns(q::Quadratic, group, equalities::Vector{Int}
                          )::Union{Nothing, AbstractMatrix}
    isempty(equalities) && return nothing
    layout, U = _groupLayout(q, group), group.U
    members = q.lowRank[equalities]
    ranges = _groupColumns(members)
    F = fill!(similar(U, size(U, 1), last(last(ranges))), 0)
    for (E, columns) in zip(members, ranges),
        (rowsE, rows) in _sharedRuns(layout, E.support, group.support)

        view(F, rows, columns) .= view(E.U, rowsE, :)
    end
    return F
end

# -----------------------------------------------------------------------------
# A group's basis, made or held
# -----------------------------------------------------------------------------

# What is read of a group on the host: the Gram matrix of its columns, those
# of the equalities beside it after them, its core and the offsets of all of
# them; of one with a held basis, that Gram matrix's columns for the columns
# known to change, and which of the others did.
function _basisParts(q::Quadratic, g::Integer, equalities::Vector{Int},
                     ::Nothing, kept)::Tuple
    group = q.lowRank[g]
    members = [g; equalities]
    gram = _knownGram(kept, q, members)
    isempty(equalities) &&
        return (gram === nothing ? multiply(group.U', group.U) : gram),
               group.C, group.β
    gram === nothing && (gram = _deviceGram(_groupLayout(q, group),
                                            q.lowRank[members]))
    return gram, group.C, reduce(vcat, [q.lowRank[h].β for h in members])
end
function _basisParts(q::Quadratic, g::Integer, equalities::Vector{Int},
                     hold::_HeldBasis, kept)::Tuple
    group = q.lowRank[g]
    return _productsBeside(hold, group.U, findall(hold.written)),
           _changedColumns(group.U, hold.given), group.C, group.β
end

# The block of a kept Gram matrix for the groups `members` of q, where their
# columns are those it was formed from; nothing otherwise. (Its places are its
# own: another group may have had fewer columns, on their basis.)
function _knownGram(kept::_KeptGram, q::Quadratic, members::Vector{Int}
                    )::Union{Nothing, AbstractMatrix}
    _sameColumns(kept, q, members) || return nothing
    length(kept.U) == 1 && return kept.gram
    columns = reduce(vcat, kept.columns[members])
    return kept.gram[columns, columns]
end
_knownGram(::Nothing, q::Quadratic, members::Vector{Int})::Nothing = nothing

# [U F]ᴴu for the columns `columns` of U, F the equalities' that the held
# basis is beside.
function _productsBeside(hold::_HeldBasis, U::AbstractMatrix,
                         columns::Vector{Int})::AbstractMatrix
    m = size(hold.gram, 1) - size(U, 2)
    isempty(columns) && return similar(U, size(hold.gram, 1), 0)
    X = U[:, _indexSet(U, columns)]
    m == 0 && return multiply(U', X)
    return vcat(multiply(U', X),
                multiply(view(hold.basis.rests, :, 1:m)', X))
end

# Which columns differ from the copies in some bit (1 × r, on the device).
_changedColumns(U::AbstractMatrix, given::AbstractMatrix)::AbstractMatrix =
    mapreduce(!isequal, |, U, given; dims = 1, init = false)
function _changedColumns(U::Matrix{T}, given::Matrix{T}
                         )::Matrix{Bool} where {T}
    changed = fill(false, 1, size(U, 2))
    for j in axes(U, 2)
        differ = false
        @inbounds @simd for i in axes(U, 1)
            differ |= !isequal(U[i, j], given[i, j])
        end
        changed[j] = differ
    end
    return changed
end

# Tuples of arrays on the host, from a device in one transfer.
function _tuplesOnHost(tuples::AbstractVector)::AbstractVector
    any(_isOnDevice, first(tuples)) || return tuples
    hosts = _allOnHost(Any[array for arrays in tuples for array in arrays])
    ends = cumsum(length.(tuples))
    return [Tuple(hosts[end_-length(arrays)+1:end_])
            for (arrays, end_) in zip(tuples, ends)]
end

# The basis held of group g, where one is and the group has its shape: a
# `SolveSetup` may have served another slot, or another Lagrangian, since.
_heldFor(::Nothing, g::Integer, group)::Nothing = nothing
function _heldFor(holds::Dict{Int, _HeldBasis}, g::Integer,
                  group)::Union{Nothing, _HeldBasis}
    hold = get(holds, g, nothing)
    hold === nothing && return nothing
    return size(hold.given) == size(group.U) &&
           typeof(hold.given) == typeof(group.U) ? hold : nothing
end

# Group g's basis at its core with the basis's columns on its device, and
# the basis with the equalities' columns that it was made beside; or nothing
# where nothing is folded. Without a held one it is made of all the columns,
# and then held where the caller holds bases.
function _groupBasis!(holds, g::Integer, ::Nothing, q::Quadratic,
                      equalities::Vector{Int}, (gram, C, β)::Tuple
                      )::Union{Nothing, Tuple}
    group = q.lowRank[g]
    U = group.U
    basis = _madeBasis(U, gram, C, β,
                       () -> _equalityColumns(q, group, equalities))
    basis === nothing && return nothing
    alone = _withoutEqualities(basis)
    holds === nothing && return alone, _unitColumns(U, alone), basis
    hold = _HeldBasis(copy(U), Vector(β), Matrix(gram),
                      fill(false, size(U, 2)), basis,
                      _ratios(basis, _columnWeights(gram, C)), nothing,
                      nothing)
    holds[g] = hold
    return alone, _heldColumns!(hold, U), basis
end

# The basis of the columns U, the zero ones aside, at their core C, from
# their Gram matrix and offsets, behind which are those of the equalities'
# columns beside them, `beside()`; nothing where nothing is folded, or where
# a number is not finite.
function _madeBasis(U::AbstractMatrix, gram::AbstractMatrix,
                    C::AbstractMatrix, β::AbstractVector,
                    beside = () -> nothing)::Union{Nothing, _ColumnBasis}
    _allApart(gram, C) && return nothing
    weights = _columnWeights(gram, C)
    all(A -> all(isfinite, A), (gram, C, β, _stiffnesses(weights, gram))) ||
        return nothing
    basis = _apartBasis(U, _startingBasis(U, beside(), axes(U, 2), gram, β),
                        weights, gram)
    return _isWhole(_withoutEqualities(basis), gram) ? nothing : basis
end

# Columns U of norms in [1/2, 1), with their Gram matrix, core C and offsets
# β on the host, on a rough basis of them: (; U, gram, C, β, c) with
# yᴴCy + 2 Re(yᴴc), y = Uᴴx + β, the same function of x up to a constant,
# and `left`, the norms of what the basis's columns are of the given ones.
# Themselves, with c = 0, where nothing is folded. (For the stiff columns that
# conjugate gradients gather from all groups, `_stiffColumns`.)
function _apartColumns(U::AbstractMatrix{T}, gram::Matrix, C::Matrix,
                       β::Vector)::NamedTuple where {T}
    basis = _madeBasis(U, gram, C, β)
    basis === nothing &&
        return (; U, gram, C, β, c = zero(β), left = _gramNorms(gram))
    C, c, _ = _coreOnBasis(basis, C, 100 * eps(real(T)))
    N = _unitScales(basis)
    return (; U = _unitColumns(U, basis),
            gram = N .* basis.gram .* transpose(N), C, β = N .* basis.β, c,
            left = _gramNorms(basis.gram))
end

# From the held one: checked first against the columns and the offsets,
# whose changed ones are `written` from then on, and against the cores
# (`_serves`), and made again of the columns that stay where either fails;
# then the written columns join it, folded onto it where they are near its
# span. Where they put more weight on it than they may, this point's basis is
# made of all the columns by their own order, and the held one stays.
function _groupBasis!(holds, g::Integer, hold::_HeldBasis, q::Quadratic,
                      equalities::Vector{Int}, (rows, changed, C, β)::Tuple
                      )::Union{Nothing, Tuple}
    U = q.lowRank[g].U
    (; given, offsets, gram, written) = hold
    r = length(written)
    moved = [!written[j] && (changed[j] || !isequal(β[j], offsets[j]))
             for j in 1:r]
    if any(moved)
        written .|= moved
        rows = Array(_productsBeside(hold, U, findall(written)))
        copyto!(given, U)
    end
    copyto!(offsets, β)                 # (the equalities' stay behind them)
    columns = findall(written)
    gram[:, columns] .= rows
    gram[columns, :] .= rows'
    weights = _columnWeights(gram, C)
    all(A -> all(isfinite, A), (rows, C, β, _stiffnesses(weights, gram))) ||
        return (any(moved) && delete!(holds, g); nothing)
    # The basis of the columns `of`, beside the equalities, made anew.
    m = size(gram, 1) - r
    made(of) = _apartBasis(
        U, _startingBasis(U, m == 0 ? nothing : hold.basis.rests[:, 1:m], of,
                          gram, offsets), weights, gram)
    if any(moved) || !_serves(hold.basis, weights, hold.ratios, offsets, q)
        hold.basis = made(findall(!, written))
        hold.ratios = _ratios(hold.basis, weights)
        hold.columns = nothing
    end
    basis = hold.basis
    if !isempty(columns)
        basis = _apartBasis(U, _withColumns(basis, U, columns, gram, offsets),
                            weights, gram)
        _serves(basis, weights, hold.ratios, offsets, q) ||
            (basis = made(1:r))
    end
    alone = _withoutEqualities(basis)
    _isWhole(alone, gram) && return nothing
    same = basis.own == hold.basis.own && basis.rests === hold.basis.rests
    return alone, same ? _heldColumns!(hold, U) : _unitColumns(U, alone),
           basis
end

# The held basis's columns, formed once: the quadratics on it share them.
function _heldColumns!(hold::_HeldBasis, U::AbstractMatrix)::AbstractMatrix
    hold.columns === nothing &&
        (hold.columns = _unitColumns(U, _withoutEqualities(hold.basis)))
    return hold.columns
end

# Whether every column of a group, the zero ones aside, is apart from the
# span of the equalities beside it and of its columns stiffer than it
# (`_takeApart`), from their Gram matrix G and the group's core. They are, in
# any order, where no unit column's inner products with the others add up to
# 1 − `_NEAR`² (Gershgorin: the least eigenvalue of the unit columns' Gram
# matrix, which exceeds `_NEAR`² then, is at most the square of each one's
# distance to the others' span).
function _allApart(G::AbstractMatrix{T}, C::AbstractMatrix)::Bool where {T}
    RealT = real(T)
    norms = _gramNorms(G)
    within = true
    for j in axes(G, 2)
        iszero(norms[j]) && continue
        others = zero(RealT)
        for i in axes(G, 1)
            i == j || iszero(norms[i]) ||
                (others += abs(G[i, j]) / (norms[i] * norms[j]))
        end
        within &= others < 1 - RealT(_NEAR)^2
    end
    within && return true
    (all(isfinite, G) && all(isfinite, C)) || return false
    r = size(C, 1)
    weights = _columnWeights(G, C)
    left = [j for j in 1:r if norms[j] > 0]
    left = left[sortperm(_stiffnesses(weights, G)[left]; rev = true)]
    return isempty(_takeApart(G, norms, Int[], zeros(T, 0, 0),
                              [r+1:size(G, 1); left]).folded)
end

# The norms of the columns of Gram matrix G, and the block (K, J) of the Gram
# matrix of the unit columns.
_gramNorms(G::AbstractMatrix)::Vector =
    [sqrt(max(real(G[j, j]), zero(real(eltype(G))))) for j in axes(G, 1)]
(_unitGram(G::AbstractMatrix{T}, norms::Vector, K, J)::Matrix{T}) where {T} =
    T[i == j ? one(T) : G[i, j] / (norms[i] * norms[j]) for i in K, j in J]

# -----------------------------------------------------------------------------
# The weights: the order of the columns, and whether a held basis serves
# -----------------------------------------------------------------------------

# What the core puts on a unit vector along each column of a group over the
# square of its norm: ω_j = Σᵢ |C_ij|‖u_i‖/‖u_j‖, so that ω_j‖u_j‖² is how
# stiff the column is, and |R_aj|²ω_j what it brings to the core of a column
# u′_a that it is folded onto. Zero for a zero column.
function _columnWeights(G::AbstractMatrix, C::AbstractMatrix)::Vector
    norms = _gramNorms(G)
    return [iszero(norms[j]) ? zero(norms[j]) :
            sum(i -> abs(C[i, j]) * norms[i], axes(C, 1)) / norms[j]
            for j in axes(C, 2)]
end

# How stiff each column of a group is, ω_j‖u_j‖², which bounds what is formed
# of the core on columns of unit norm.
_stiffnesses(weights::Vector, G::AbstractMatrix)::Vector =
    [weights[j] * real(G[j, j]) for j in eachindex(weights)]

# For each column of a basis, the weight that arrives on it from the others
# folded onto it, and what that is measured by: its own, or the least that
# arrives where it has none. Nothing is lost on an equality's column, whose
# argument is zero.
function _arrivals(basis::_ColumnBasis, weights::Vector{RealT}
                   )::Vector{Tuple{RealT, RealT}} where {RealT}
    (; own, rest, R) = basis
    others = setdiff(eachindex(weights), own[findall(iszero, rest)])
    return map(eachindex(own)) do a
        arriving, least = zero(RealT), RealT(Inf)
        own[a] > length(weights) && return arriving, one(RealT)
        for j in others
            weight = abs2(R[a, j]) * weights[j]
            (j == own[a] || iszero(weight)) && continue
            arriving += weight
            least = min(least, weight)
        end
        (arriving, iszero(weights[own[a]]) ? least : weights[own[a]])
    end
end
_ratios(basis::_ColumnBasis, weights::Vector)::Vector =
    [arriving / reference for (arriving, reference) in _arrivals(basis,
                                                                 weights)]

# Whether a held basis serves a point's cores: on none of its columns does
# more arrive than `_DRIFT` times its own weight (times what did when the
# basis was made, `ratios`, where that was more), or than `_DRIFT` times the
# largest entry of q's diagonal, beside which the loss is a rounding of q's;
# there with offsets β′_a that bring the linear part no more than `_DRIFT`
# times what the offsets β of the columns that arrive do, which are formed
# from them. Read off the coefficients, without a column: a small part of the
# cost of making the basis (developer notes §9, "The columns' basis").
function _serves(basis::_ColumnBasis, weights::Vector, ratios::Vector,
                 β::Vector, q)::Bool
    diagonal = nothing
    for (a, (arriving, reference)) in enumerate(_arrivals(basis, weights))
        ratio = a <= length(ratios) ? max(1, ratios[a]) : 1
        arriving <= _DRIFT * ratio * reference && continue
        diagonal === nothing &&
            (diagonal = q.D === nothing ? 0 : _maxAbs(q.D.diag))
        arriving * real(basis.gram[a, a]) <= _DRIFT * diagonal || return false
        brought = sum(j -> abs(basis.R[a, j]) * weights[j] * abs(β[j]),
                      eachindex(weights))
        arriving * abs(basis.β[a]) <= _DRIFT * brought || return false
    end
    return true
end

# -----------------------------------------------------------------------------
# The passes
# -----------------------------------------------------------------------------

# The columns `columns` of U as they are, of Gram matrix `gram` and offsets
# β, behind those of the equalities beside the group on its rows, F (nothing
# for none; the last of `gram` and β), as a basis none of which is taken yet:
# its exactly zero columns leave with their offsets as their constants
# (R_j = 0), since a decomposition of the core would rotate them with those
# it couples them to (`_reduceGroup`).
function _startingBasis(U::AbstractMatrix, F::Union{Nothing, AbstractMatrix},
                        columns, gram::AbstractMatrix{T}, β::AbstractVector
                        )::_ColumnBasis{T} where {T}
    r, p = size(U, 2), size(gram, 1)
    start = _ColumnBasis{T, typeof(similar(U, T, 0, 0))}(
        collect(r+1:p), collect(1:p-r), F, gram[r+1:p, r+1:p],
        T[i == j for i in r+1:p, j in 1:p], zeros(T, p - r, p), β[r+1:p],
        zeros(T, r), Int[], zeros(T, 0, 0))
    return _withColumns(start, U, collect(columns), gram, β)
end

# A basis with further columns of the group, not taken yet, behind its own.
function _withColumns(basis::_ColumnBasis{T, TU}, U::AbstractMatrix,
                      columns::Vector{Int}, gram::AbstractMatrix,
                      β::AbstractVector)::_ColumnBasis{T, TU} where {T, TU}
    (; own, rest, rests, R) = basis
    zeroOnes = columns[_zeroColumns(U, columns, view(gram, columns, columns))]
    new = setdiff(columns, zeroOnes)
    δ = copy(basis.δ)
    δ[zeroOnes] .= β[zeroOnes]
    m, k = length(own), length(new)
    G = Matrix{T}(undef, m + k, m + k)
    G[1:m, 1:m] .= basis.gram
    G[1:m, m+1:end] .= view(gram, own, new)
    # (An equality's own column is in `gram`, a remainder is not.)
    formed = findall(>(size(gram, 1) - size(U, 2)), rest)
    if !isempty(formed) && k > 0
        products = Array(multiply(rests', U[:, _indexSet(U, new)]))
        G[formed, m+1:end] .= view(products, rest[formed], :)
    end
    G[m+1:end, 1:m] .= view(G, 1:m, m+1:m+k)'
    G[m+1:end, m+1:end] .= view(gram, new, new)
    units = T[j == i for i in new, j in axes(R, 2)]
    return _ColumnBasis{T, TU}([own; new], [rest; zeros(Int, k)], rests, G,
                               [R; units], [basis.lowR; zero(units)],
                               [basis.β; β[new]], δ, basis.order, basis.L)
end

# The basis with every column apart from the span of those before it: its
# columns already taken first (`order`), then the equalities' and then the
# others, the stiffest first at each pass and those alike in stiffness by
# their distance (`_takeFarthest`), whose near ones a pass folds. A column
# in the span leaves, and a near one's remainder is at most `_NEAR` of it, so
# that the passes end. `gram`: the group's (with the equalities'), for the
# norms of the columns as given.
#
# A remainder may be folded again, and what is left of it then is smaller by
# as much as it was itself of its column. So the passes hold the remainders
# and their offsets to twice the working precision, as `rests` and β with what
# their rounding lost (`lost`, the columns by their places in `rests`), and
# the basis has them rounded once, to their own size.
function _apartBasis(U::AbstractMatrix, basis::_ColumnBasis{T, TU},
                     weights::Vector, gram::AbstractMatrix
                     )::_ColumnBasis{T, TU} where {T, TU}
    given = _gramNorms(gram)
    lost = (columns = nothing, offsets = zero(basis.β))
    # (Above it a column's sum of squares, and its products with others no
    # shorter, are right to ε, however many of its squares are not normal.)
    least² = size(U, 1) * floatmin(real(T))
    while true
        (; own, rest, rests, R, order) = basis
        norms = _gramNorms(basis.gram)
        # (A column whose squares are lost under the type's range, a
        # remainder's remainder, has no norm to go by: it stays, since what a
        # pass leaves of it, or of one folded onto it, may be no smaller,
        # without end.)
        left = [a for a in setdiff(eachindex(own), order)
                if norms[a]^2 >= least²]
        stiffness = [own[a] > length(weights) ? real(T)(Inf) :
                     norms[a]^2 * sum(j -> abs2(R[a, j]) * weights[j],
                                      eachindex(weights)) for a in left]
        stiffest = sortperm(stiffness; rev = true)
        taken = _takeFarthest(basis.gram, norms, order, basis.L,
                              left[stiffest], stiffness[stiffest],
                              [!iszero(rest[a]) for a in left[stiffest]])
        isempty(taken.folded) &&
            return _ColumnBasis{T, TU}(own, rest, rests, basis.gram, R,
                                       basis.lowR, basis.β, basis.δ,
                                       taken.order, taken.L)
        basis, lost, done = _foldedOnce(U, basis, lost, norms, taken, given)
        done && return basis
    end
end

# `_takeApart` for the columns `left` with their `stiffness`, the stiffest
# first, those alike in stiffness taken by their distance: of a run of
# columns within `_ALIKE` of its first one's stiffness, the next is the one
# farthest from the span of the columns taken (of several as far the
# stiffest), and once none of the run is farther than `_NEAR` of its norm
# the rest of it is folded onto all that are taken. The columns as given
# come before the remainders of the run (`remainder`: which of `left` are
# what a fold left of a column): a remainder stands across the columns it
# was folded onto, so it is the farthest wherever it stands beside a column
# as given, and would take the place of the one it is mostly made of, which
# would then be folded onto it. By a Cholesky factorization of the unit
# columns' Gram matrix with its pivots chosen within a run: for a run, its
# columns in the coordinates of those taken before it (E), the squares of
# their distances, and, pivot by pivot, what the column taken leaves of the
# others along it (`own`). Where no two columns are alike it is `_takeApart`
# itself.
function _takeFarthest(G::AbstractMatrix{T}, norms::Vector,
                       order::Vector{Int}, L::Matrix{T}, left::Vector{Int},
                       stiffness::Vector, remainder::Vector{Bool}
                       )::NamedTuple where {T}
    runs = _alikeRuns(stiffness)
    all(run -> length(run) == 1, runs) &&
        return _takeApart(G, norms, order, L, left)
    RealT = real(T)
    apart² = RealT(_NEAR)^2
    most = length(order) + length(left)
    order, folded, before = copy(order), Int[], Int[]
    factor = zeros(T, most, most)
    factor[axes(L)...] .= L
    for run in runs
        members = left[run]
        k, c = length(order), length(members)
        E::Matrix{T} = solveTriangular(view(factor, 1:k, 1:k),
                                       _unitGram(G, norms, order, members))
        far² = RealT[one(RealT) - sum(abs2, view(E, :, i); init = zero(RealT))
                     for i in 1:c]
        own = zeros(T, c, c)
        place = collect(1:c)              # in the run, of the column at i
        remains = remainder[run]          # whether it is a remainder
        taken = 0
        while taken < c
            p = taken + 1
            j = 0
            for i in p:c
                far²[i] > apart² || continue
                (j == 0 || _takenBefore(remains[i], far²[i], place[i],
                                        remains[j], far²[j], place[j])) &&
                    (j = i)
            end
            j == 0 && break
            if j != p
                for list in (members, far², place, remains)
                    list[p], list[j] = list[j], list[p]
                end
                for row in 1:k
                    E[row, p], E[row, j] = E[row, j], E[row, p]
                end
                for row in 1:taken
                    own[row, p], own[row, j] = own[row, j], own[row, p]
                end
            end
            t = k + p
            factor[t, 1:k] .= conj.(view(E, :, p))
            factor[t, k+1:t-1] .= view(own, 1:taken, p)
            factor[t, t] = sqrt(far²[p])
            a = members[p]
            @inbounds for i in p+1:c
                b = members[i]
                along = G[b, a] / (norms[b] * norms[a])
                for row in 1:k
                    along -= conj(E[row, i]) * E[row, p]
                end
                for row in 1:taken
                    along -= own[row, i] * conj(own[row, p])
                end
                own[p, i] = along / factor[t, t]
                far²[i] -= abs2(own[p, i])
            end
            push!(order, a)
            taken += 1
        end
        rest = sort(taken+1:c; by = i -> place[i])
        append!(folded, members[rest])
        append!(before, fill(length(order), length(rest)))
    end
    k = length(order)
    return (; order, folded, before, L = factor[1:k, 1:k])
end

# Whether, of two columns of a run that are apart from the span of those
# taken, the first is taken before the second (`_takeFarthest`): a column as
# given before a remainder, then the farther, then the stiffer (`place`, in
# the run). Each has whether it is a remainder, the square of its distance
# and its place.
_takenBefore(remains::Bool, far²::Real, place::Int, remains′::Bool,
             far′²::Real, place′::Int)::Bool =
    remains != remains′ ? remains′ :
    far² != far′² ? far² > far′² : place < place′

# The runs of columns alike in stiffness: for `stiffness` with the largest
# first, the ranges whose members are within `_ALIKE` of their first.
function _alikeRuns(stiffness::Vector)::Vector{UnitRange{Int}}
    runs, start = UnitRange{Int}[], 1
    for i in 2:length(stiffness)+1
        i <= length(stiffness) &&
            stiffness[i] * _ALIKE >= stiffness[start] && continue
        push!(runs, start:i-1)
        start = i
    end
    return runs
end

# The columns of `left`, in that order, whose distance to the span of those
# taken before them, `order` first, exceeds `_NEAR` times their norm, from
# the columns' Gram matrix G and norms: the Cholesky factorization of the
# unit columns' without the rows whose pivot, the square of that distance,
# does not reach. `L` is its factor for `order`. By blocks of columns: a
# block less its projection onto the columns taken, then its own
# factorization, row by row. Returns the columns taken (`order` and the new
# ones) with their factor `L`, those to fold and how many were taken before
# each.
function _takeApart(G::AbstractMatrix{T}, norms::Vector, order::Vector{Int},
                    L::Matrix{T}, left::Vector{Int};
                    width::Integer = 64)::NamedTuple where {T}
    apart² = real(T)(_NEAR)^2
    most = length(order) + length(left)
    order, folded, before = copy(order), Int[], Int[]
    factor = L                             # (room for more at the first)
    for block in Iterators.partition(left, width)
        k = length(order)
        E::Matrix{T} = solveTriangular(view(factor, 1:k, 1:k),
                                       _unitGram(G, norms, order, block))
        S::Matrix{T} = _unitGram(G, norms, block, block) - multiply(E', E)
        here = Int[]                  # the block's columns taken, in it
        for (j, column) in enumerate(block)
            pivot = real(S[j, j])
            if !(pivot > apart²)
                push!(folded, column)
                push!(before, length(order))
                continue
            end
            # The block's own rows of the factor stand in S, below its
            # pivots.
            t = length(order) + 1
            if size(factor, 1) < most
                factor = zeros(T, most, most)
                factor[1:t-1, 1:t-1] .= L
            end
            factor[t, 1:k] .= conj.(view(E, :, j))
            factor[t, k+1:t-1] .= view(S, j, here)
            factor[t, t] = sqrt(pivot)
            for i in j+1:length(block)
                S[i, j] /= factor[t, t]
            end
            for m in j+1:length(block), i in m:length(block)
                S[i, m] -= S[i, j] * conj(S[m, j])
            end
            push!(here, j)
            push!(order, column)
        end
    end
    k = length(order)
    return (; order, folded, before,
            L = size(factor, 1) == k ? factor : factor[1:k, 1:k])
end

# One pass: the columns `taken.folded` folded onto those taken before each.
# With r their coefficients, u′_J = U′_K r + W, every column of the group
# that stands on them moves to R_K + rR_J; a column in the span leaves
# (`_projectedOff`), its constant β″_J = β′_J − rᴴβ′_K with those that stood
# on it, and another's remainder w and β″ take its place. Returns the basis,
# what the rounding of its remainders and offsets lost, and whether it is
# done: where every column folded left, those taken are it.
function _foldedOnce(U::AbstractMatrix, basis::_ColumnBasis{T, TU},
                     lost::NamedTuple, norms::Vector, taken::NamedTuple,
                     given::Vector)::Tuple where {T, TU}
    (; own, R) = basis
    J, K = taken.folded, taken.order
    r, gone, lowr = _projectedOff(U, basis, lost.columns, norms, taken,
                                  given)
    β, δ, βLost = copy(basis.β), copy(basis.δ), copy(lost.offsets)
    β[J], βLost[J] = _foldedOffsets(β, βLost, K, J, r, gone)
    for j in J[gone]
        δ .+= conj.(view(R, j, eachindex(δ))) .* β[j]
    end
    R = copy(R)
    R[K, :] .+= multiply(r, R[J, :])
    lowR = _lostCoefficients(basis, K, J, r, lowr, R)
    rest, rests, gram, columns = basis.rest, basis.rests, basis.gram,
                                 lost.columns
    near = J[.!gone]
    if !isempty(near)
        W, more = _remainders(U, basis, columns, near, K, r[:, .!gone])
        formed = rests === nothing ? 0 : size(rests, 2)
        columns === nothing &&
            (columns = fill!(similar(W, size(W, 1), formed), 0))
        columns = hcat(columns, more)
        rests = rests === nothing ? W : hcat(rests, W)
        rest, gram = copy(rest), copy(gram)
        rest[near] .= formed .+ eachindex(near)
        products = _productsWith(U, own, rest, rests, W)
        gram[:, near] .= products
        gram[near, :] .= products'
    end
    stay = setdiff(eachindex(own), J[gone])
    order, L = basis.order, basis.L
    if isempty(near)
        position = zeros(Int, length(own))
        position[stay] .= eachindex(stay)
        order, L = position[K], taken.L
    end
    return _ColumnBasis{T, TU}(own[stay], rest[stay], rests, gram[stay, stay],
                               R[stay, :], lowR[stay, :], β[stay], δ, order,
                               L),
           (; columns, offsets = βLost[stay]), isempty(near)
end

# What the rounding of the coefficients R lost in a pass (`_foldedOnce`): the
# columns J folded onto those taken, K, with the coefficients r and what
# their own rounding lost, `lowr`, bring R_K + rR_J, formed in the extended
# precision from R with what it had lost before; less R as the pass has it.
function _lostCoefficients(basis::_ColumnBasis{T}, K::Vector{Int},
                           J::Vector{Int}, r::Matrix{T}, lowr::Matrix{T},
                           R::Matrix{T})::Matrix{T} where {T}
    X = _extendedType(T)
    lost = _extended(real(T)) do
        exact = X.(basis.R) .+ X.(basis.lowR)
        exact[K, :] .+= (X.(r) .+ X.(lowr)) * exact[J, :]
        exact .- X.(R)
    end
    return one(real(T)) .* T.(lost)          # (a BigFloat's, rounded here)
end

# The coefficients r (|K| × |J|) of a pass's folded columns on the columns taken
# before each, which of them are in their span, and what the rounding of r lost
# for those: a column that leaves is its multiples of those kept by the
# coefficients before they are rounded, and so the core on the basis is formed,
# where its terms cancel, from r with what it lost (`_ColumnBasis`, `lowR`); a
# remainder that stays is formed with r as it is. What r lost is the
# correction's part below r's rounding where every coefficient of the column is
# exact by its bits, and otherwise the coefficients of the column's remainder on
# r as it is rounded (`_remainders`, which forms it without rounding: developer
# notes §6, "What a coefficient's rounding lost"). The coefficients are the Gram
# matrix's, corrected once from what they leave formed to more than the working
# precision (`_leftOver`), and so right to their own rounding: a column that
# leaves is then its multiples of those kept to that rounding, along the columns
# kept, where the Gram matrix's leave a hundred times as much of it in any
# direction. A coefficient zero to what the correction rounds is zero, and a
# remainder has only to stay apart from the span: the smallest coefficients are
# left out, one after another, while what they take off together is no more than
# what is left off the span. So a column that is the sum of two others stands on
# those two, whatever its rounding has along the rest, and the core joins those
# columns alone, which are all that a method then rotates.
#
# A column is in the span where nothing of it is left off the span to the
# rounding of that residual, not to the working precision's: what is left at
# ε of a column u_j is real (a sum's own rounding, say), and with a stiffness
# s times the diagonal it moves λ_min by up to sε², and the solution by up to
# sε where the columns' offsets disagree. So it stays, as the column's
# remainder. One in the span leaves in this pass, or, where the correction
# leaves more of it than that, in a later one, as its remainder: its size as
# `given` is what the rounding is measured by.
function _projectedOff(U::AbstractMatrix, basis::_ColumnBasis{T},
                       lost::Union{Nothing, AbstractMatrix}, norms::Vector,
                       taken::NamedTuple, given::Vector
                       )::Tuple{Matrix{T}, Vector{Bool}, Matrix{T}} where {T}
    (; gram, own) = basis
    tolerance = 100 * eps(real(T))
    J, K, L = taken.folded, taken.order, taken.L
    function coefficients(products::AbstractMatrix)::Matrix{T}
        E = solveTriangular(L, products ./ norms[K])
        for (p, count) in enumerate(taken.before)
            E[count+1:end, p] .= 0
        end
        return solveTriangular(L, E; adjoint = true) ./ norms[K]
    end
    function withoutSmall!(r::Matrix{T}, small::Vector)::Matrix{T}
        for p in eachindex(J), (a, k) in enumerate(K)
            abs(r[a, p]) * norms[k] <= small[p] && (r[a, p] = zero(T))
        end
        return r
    end
    first_ = withoutSmall!(coefficients(view(gram, K, J)),
                           tolerance .* norms[J])
    on = findall(a -> any(!iszero, view(first_, a, :)), eachindex(K))
    left, rounding = _leftOver(U, basis, lost, J, K[on], first_[on, :], norms)
    more = coefficients(view(_productsWith(U, own, basis.rest, basis.rests,
                                           left), K, :))
    small = tolerance .* max.(rounding .* norms[J], _columnNorms(left))
    r = withoutSmall!(first_ .+ more, small)
    more = ifelse.(iszero.(r), .-first_, more)
    # What the rounding of first_ + more lost, where the correction has it:
    # below what it rounds, r is the coefficient itself (a copy's 1).
    X = _extendedType(T)
    lowr = withoutSmall!(one(real(T)) .* T.(_extended(real(T)) do
        X.(first_) .+ X.(more) .- X.(r)
    end), small)
    off = _columnNorms(_lessMultiples!(left, U, basis, K, more))
    # The smallest left out, `along` what they take off together (in the
    # coordinates of the unit columns' Gram matrix LLᴴ, where it is as long).
    for p in eachindex(J)
        along = zeros(T, length(K))
        for a in sortperm(abs.(view(r, :, p)) .* norms[K])
            along .+= conj.(view(taken.L, a, :)) .* (r[a, p] * norms[K[a]])
            norm(along) <= off[p] || break
            r[a, p] = 0
        end
    end
    largest = [maximum(abs(r[a, p]) * norms[k] for (a, k) in enumerate(K))
               for p in eachindex(J)]
    gone = off .<= eps(real(T)) .* rounding .* max.(given[own[J]], largest)
    # A column that leaves with a coefficient that is not exact by its bits,
    # or with one whose lost part the cut kept: what its coefficients lost
    # is those of its remainder on them as they are rounded, formed without
    # rounding, which the cut has no part in (an exact coefficient's
    # remainder is exactly zero).
    inexact(a, p)::Bool = !iszero(r[a, p]) &&
                          (!_isShort(r[a, p]) || !iszero(lowr[a, p]))
    needs = [gone[p] && any(a -> inexact(a, p), eachindex(K))
             for p in eachindex(J)]
    if any(needs)
        high, low = _remainders(U, basis, lost, J[needs], K, r[:, needs])
        products = zeros(T, length(K), length(J))
        products[:, needs] .= view(_productsWith(U, own, basis.rest,
                                                 basis.rests, high .+ low),
                                   K, :)
        lowr[:, needs] .= view(coefficients(products), :, needs)
    end
    lowr[iszero.(r)] .= 0
    lowr[:, .!gone] .= 0
    return r, gone, lowr
end

# Whether a coefficient is exact by its bits: the last `_SHORT_PART` of its
# mantissa is zero, in both parts of a complex one. A copy's 1, a sum's ±1,
# a whole multiple and 3/4 are; a coefficient that its rounding cut is not,
# but for one in 2^(p/2) of them at p bits.
_isShort(x::Complex)::Bool = _isShort(real(x)) && _isShort(imag(x))
function _isShort(x::Real)::Bool
    iszero(x) && return true
    kept = precision(x) - floor(Int, _SHORT_PART * precision(x))
    return isinteger(ldexp(abs(x), kept - 1 - exponent(x)))
end

# The folded columns' offsets β′_J − rᴴβ′_K, formed in the extended
# precision, and what their rounding lost, `lost` being that of β′: the offset
# of a column that leaves is zero where it is to the rounding of its
# coefficients and of the offsets as given, so that consistent equations
# leave no constant.
function _foldedOffsets(β::Vector{T}, lost::Vector{T}, K::Vector{Int},
                        J::Vector{Int}, r::Matrix{T},
                        gone::AbstractVector{Bool}
                        )::Tuple{Vector{T}, Vector{T}} where {T}
    tolerance = _LEFT_TO * eps(real(T))
    X = _extendedType(T)
    shifted = _extended(real(T)) do
        exact = X.(β) .+ X.(lost)
        map(eachindex(J)) do p
            δ, magnitude = exact[J[p]], abs(β[J[p]])
            for (a, k) in enumerate(K)
                iszero(r[a, p]) && continue
                δ -= conj(X(r[a, p])) * exact[k]
                magnitude += abs(r[a, p]) * abs(β[k])
            end
            gone[p] && abs(δ) <= tolerance * magnitude ? zero(X) : δ
        end
    end
    rounded = one(real(T)) .* T.(shifted)    # (a BigFloat's, rounded here)
    return rounded, one(real(T)) .* T.(shifted .- rounded)
end

# -----------------------------------------------------------------------------
# The basis's columns, on the group's device
# -----------------------------------------------------------------------------

# The columns `J` of a basis: the group's own, and those of `rests`.
function _basisColumns(U::AbstractMatrix, basis::_ColumnBasis,
                       J = eachindex(basis.own))::AbstractMatrix
    own, rest = basis.own[J], basis.rest[J]
    formed = findall(!iszero, rest)
    isempty(formed) && return U[:, _indexSet(U, own)]
    X = similar(U, size(U, 1), length(J))
    copies = findall(iszero, rest)
    isempty(copies) || (view(X, :, _indexSet(X, copies)) .=
                            view(U, :, _indexSet(U, own[copies])))
    view(X, :, _indexSet(X, formed)) .=
        view(basis.rests, :, _indexSet(basis.rests, rest[formed]))
    return X
end

# The powers of two that bring a basis's columns to norms in [1/2, 1): what is
# left of a column may be any part of it, and the core on it that much larger,
# so that a group's columns and core, each by its largest entry, would look
# beyond a type's range where what they form together is not
# (`_rangeExponent`). Then the columns at them, U′N, on which the core is
# N⁻¹C′N⁻¹ and the offsets are Nβ′, exactly.
_unitScales(basis::_ColumnBasis)::Vector = _unitScales(basis.gram)
_unitScales(gram::AbstractMatrix)::Vector = inv.(2 .* _columnScales(gram))
function _unitColumns(U::AbstractMatrix, basis::_ColumnBasis)::AbstractMatrix
    X = _basisColumns(U, basis)
    X .*= _deviceRow(X, _unitScales(basis))
    return X
end

# U′ᴴX on the host, for a basis's columns by their numbers in the group and
# in its remainders. (The products are with all of U, so that the columns
# kept are not copied out.)
function _productsWith(U::AbstractMatrix{T}, own::Vector{Int},
                       rest::Vector{Int}, rests,
                       X::AbstractMatrix)::Matrix{T} where {T}
    products = Matrix{T}(undef, length(own), size(X, 2))
    copies, formed = findall(iszero, rest), findall(!iszero, rest)
    isempty(copies) ||
        (products[copies, :] .= view(Array(multiply(U', X)), own[copies], :))
    isempty(formed) ||
        (products[formed, :] .= view(Array(multiply(rests', X)),
                                     rest[formed], :))
    return products
end

# X ← X − U′_K r in the working precision, likewise.
function _lessMultiples!(X::AbstractMatrix{T}, U::AbstractMatrix{T},
                         basis::_ColumnBasis, K::Vector{Int}, r::Matrix
                         )::AbstractMatrix{T} where {T}
    (; own, rest, rests) = basis
    copies = findall(iszero, rest[K])
    onU = zeros(T, size(U, 2), size(r, 2))
    onU[own[K[copies]], :] .= view(r, copies, :)
    multiply!(X, U, _onDeviceOf(U, onU), -1, true)
    length(copies) == length(K) && return X
    leftOver = setdiff(eachindex(K), copies)
    onRests = zeros(T, size(rests, 2), size(r, 2))
    onRests[rest[K[leftOver]], :] .= view(r, leftOver, :)
    return multiply!(X, rests, _onDeviceOf(U, onRests), -1, true)
end

# What the rounding of the columns `J` of a basis lost, by `lost` (their
# places in `rests`, `_apartBasis`); nothing where none is a remainder.
function _lostColumns(basis::_ColumnBasis, lost, J)::Union{Nothing,
                                                           AbstractMatrix}
    rest = basis.rest[J]
    formed = findall(!iszero, rest)
    (lost === nothing || isempty(formed)) && return nothing
    X = fill!(similar(lost, size(lost, 1), length(J)), 0)
    view(X, :, _indexSet(X, formed)) .=
        view(lost, :, _indexSet(lost, rest[formed]))
    return X
end

# u′_J − U′_K r, the remainders among them with what their rounding lost
# (`lost`), to more than the working precision, and a bound on how much of the
# working precision's rounding is left in it. In double precision by products
# whose rounding is a small part of ε of their terms: each factor is split
# into its leading bits, so few that the product of those is exact, sums
# included (of two terms each for complex numbers), whatever a kernel's order
# and fusing, and the rest, whose products are that much smaller (Ozaki,
# Ogita, Oishi and Rump's splitting). The columns and the coefficients are
# brought below powers of two first. In the others by `_remainders`.
function _leftOver(U::AbstractMatrix{T}, basis::_ColumnBasis, lost,
                   J::Vector{Int}, K::Vector{Int}, r::Matrix{T},
                   norms::Vector)::Tuple where {T<:Union{Float64, ComplexF64}}
    RealT = real(T)
    terms = length(K) * (T <: Complex ? 2 : 1)
    bits = (precision(RealT) - 2 - ceil(Int, log2(terms))) ÷ 2
    # What x is added to and taken from for its leading bits, a multiple of
    # 2^-bits times the power of two next above `top`, which |x| does not
    # exceed.
    shift(top) = ldexp(RealT(3) / 2, exponent(top) + precision(RealT) - bits)
    N = [ldexp(one(RealT), exponent(norms[k]) + 1) for k in K]
    V, ρ = _basisColumns(U, basis, K), r .* N
    V ./= _deviceRow(V, N)
    leading = copy(ρ)
    for column in eachcol(leading)
        top = maximum(abs, column)
        iszero(top) || (column .= _leading.(column, shift(top)))
    end
    leadingV = _leading.(V, shift(prevfloat(one(RealT))))
    X = _basisColumns(U, basis, J)
    X .-= multiply(leadingV, _onDeviceOf(U, leading))
    multiply!(X, leadingV, _onDeviceOf(U, ρ .- leading), -1, true)
    V .-= leadingV
    multiply!(X, V, _onDeviceOf(U, ρ), -1, true)
    lostJ, lostK = _lostColumns(basis, lost, J), _lostColumns(basis, lost, K)
    lostJ === nothing || (X .+= lostJ)
    lostK === nothing || multiply!(X, lostK, _onDeviceOf(U, r), -1, true)
    return X, _leftRounding(T, length(K))
end
_leftOver(U::AbstractMatrix{T}, basis::_ColumnBasis, lost, J::Vector{Int},
          K::Vector{Int}, r::Matrix{T}, norms::Vector) where {T} =
    first(_remainders(U, basis, lost, J, K, r)), _leftRounding(T, length(K))

# How much of the working precision's rounding is left in what `_leftOver`
# forms of a column on `count` others: in double precision what the
# products of the split factors round, and the square root of ε otherwise.
function _leftRounding(::Type{T}, count::Integer)::Real where {T}
    RealT = real(T)
    T <: Union{Float64, ComplexF64} || return sqrt(eps(RealT))
    terms = max(count, 1) * (T <: Complex ? 2 : 1)
    bits = (precision(RealT) - 2 - ceil(Int, log2(terms))) ÷ 2
    return min(one(RealT), max(8 * terms * exp2(-RealT(bits)),
                               sqrt(eps(RealT))))
end

_leading(x::Real, shift::Real) = (x + shift) - shift
_leading(x::Complex, shift::Real) =
    complex(_leading(real(x), shift), _leading(imag(x), shift))

# u′_J − U′_K r, the remainders among them with what their rounding lost
# (`lost`), as if in twice the working precision, rounded once, and what that
# rounding lost: by a product in double precision for single precision's, and
# otherwise the columns less one kept column's multiples after another, with
# what each step rounds off (`_lostTo`) summed apart, by broadcasts. Every
# entry is its own row's and its own column's alone, so the rows of a long
# array on the host are taken a run at a time (`_rowPieces`), all the kept
# columns off a run while its rows are at hand, on Julia's threads: the same
# bits whatever the runs (developer notes §6, "The basis's passes in runs").
function _remainders(U::AbstractMatrix{T}, basis::_ColumnBasis, lost,
                     J::Vector{Int}, K::Vector{Int}, r::Matrix{T}
                     )::Tuple where {T<:Union{Float32, ComplexF32}}
    X = _extendedType(T)
    function exact(columns)
        V, more = X.(_basisColumns(U, basis, columns)),
                  _lostColumns(basis, lost, columns)
        return more === nothing ? V : V .+= more
    end
    left = multiply!(exact(J), exact(K), _onDeviceOf(U, X.(r)), -1, true)
    W = T.(left)
    return W, T.(left .- W)
end
function _remainders(U::AbstractMatrix{T}, basis::_ColumnBasis, lost,
                     J::Vector{Int}, K::Vector{Int}, r::Matrix{T}
                     )::Tuple where {T}
    (; own, rest, rests) = basis
    high, low, left = _extended(real(T)) do
        high = _basisColumns(U, basis, J)
        low = _lostColumns(basis, lost, J)
        low === nothing && (low = zero(high))
        multiples = [(k, _deviceRow(U, r[a, :])) for (a, k) in enumerate(K)
                     if any(!iszero, view(r, a, :))]
        # The kept columns' multiples off the rows `rows`, one after another.
        function less!(rows)::Nothing
            whole = rows isa Colon
            h = whole ? high : view(high, rows, :)
            l = whole ? low : view(low, rows, :)
            for (k, row) in multiples
                u = iszero(rest[k]) ? view(U, rows, own[k]:own[k]) :
                                      view(rests, rows, rest[k]:rest[k])
                l .+= _lostTo.(h, u, row)
                h .= _fusedSubtract.(h, u, row)
                iszero(rest[k]) || lost === nothing ||
                    (l .= _fusedSubtract.(
                        l, view(lost, rows, rest[k]:rest[k]), row))
            end
            return nothing
        end
        pieces = _rowPieces(high)
        if pieces === nothing
            less!(:)
        else
            _eachRun((piece, _) -> less!(pieces[piece]), 1:length(pieces),
                     1, _runSlots(length(pieces)))
        end
        high, low, high .+ low
    end
    W = one(real(T)) .* left             # (a BigFloat's, rounded here)
    return W, one(real(T)) .* ((high .- W) .+ low)
end

# What h − ur loses when it is formed in the working precision by fused
# multiply–adds (`_fusedSubtract`), a complex one's one after another: in
# double precision from Boldo and Muller's error of one, to its own rounding:
# with ur = p + e exactly and h − p = t + δ by Knuth's two-sum, h − ur is its
# rounding and ((t − it) + δ) − e; and in the extended type for the others. No
# product stands bare: a GPU's assembler may fuse one with the sum that it
# enters in one place and not in another, and what is lost would be that of
# another rounding.
function _lostTo(h::Float64, u::Float64, r::Float64)::Float64
    product = fma(u, r, 0.0)
    left = h - product
    moved = left - h
    return ((left - _fusedSubtract(h, u, r)) +
            ((h - (left - moved)) - (product + moved))) - fma(u, r, -product)
end
function _lostTo(h::ComplexF64, u::ComplexF64, r::ComplexF64)::ComplexF64
    (x, y), (a, b), (c, d) = reim(h), reim(u), reim(r)
    return complex(_lostTo(x, -b, d) + _lostTo(_fusedSubtract(x, -b, d), a, c),
                   _lostTo(y, b, c) + _lostTo(_fusedSubtract(y, b, c), a, d))
end
function _lostTo(h::T, u::T, r::T)::T where {T<:Number}
    X = _extendedType(T)
    return T((X(h) - X(u) * X(r)) - X(_fusedSubtract(h, u, r)))
end

# What a basis is on S: without the equalities' columns, whose arguments
# Fᴴx + φ are zero there (and those of what is left of one off the others
# with them).
function _withoutEqualities(basis::_ColumnBasis{T, TU}
                            )::_ColumnBasis{T, TU} where {T, TU}
    (; own, rest, rests, gram, R, β, δ) = basis
    r = length(δ)
    size(R, 2) == r && return basis
    mine = findall(<=(r), own)
    return _ColumnBasis{T, TU}(own[mine], rest[mine], rests, gram[mine, mine],
                               R[mine, 1:r], basis.lowR[mine, 1:r], β[mine],
                               δ, Int[], zeros(T, 0, 0))
end

# Whether nothing was folded: the basis is the group's columns themselves,
# the zero ones aside.
_isWhole(basis::_ColumnBasis, gram::AbstractMatrix)::Bool =
    all(j -> iszero(gram[j, j]),
        setdiff(eachindex(basis.δ), basis.own[findall(iszero, basis.rest)]))

# -----------------------------------------------------------------------------
# The group on its basis
# -----------------------------------------------------------------------------

# The group on its basis (`_foldedGroup`) for a caller that holds the basis:
# the last point's where nothing of it has changed since, neither a column nor
# the core, as in a group that is the objective's alone. From the second such
# point on it is decomposed, so that a method no longer factors its core,
# rotates its columns and forms their Gram matrix at every point.
_foldedGroup!(::Nothing, group::LowRank, basis::_ColumnBasis,
              U′::AbstractMatrix, C::AbstractMatrix,
              given::NamedTuple)::NamedTuple =
    _foldedGroup(group, basis, U′, C, given)
function _foldedGroup!(hold::_HeldBasis, group::LowRank, basis::_ColumnBasis,
                       U′::AbstractMatrix, C::AbstractMatrix,
                       given::NamedTuple)::NamedTuple
    # (A written column has another place on the basis at every point.)
    any(hold.written) && return _foldedGroup(group, basis, U′, C, given)
    last = hold.folded
    again = last !== nothing && last.columns === U′ &&
            last.form.group.support == group.support && isequal(last.core, C)
    again && last.decomposed && return last.form
    form = _foldedGroup(group, basis, U′, C, given; decompose = again)
    hold.folded = (; columns = U′, core = again ? last.core : copy(C),
                   decomposed = again, form)
    return form
end

# A group on its basis, whose columns are `U′` (`_unitColumns`), at its core
# C: the group with the constant and the linear part (a group of its columns
# U_L with their coefficients ρ as its offsets, or nothing) that make it the
# same function,
#
#     (Uᴴx + β)ᴴC(Uᴴx + β) = (U₊ᴴx + β₊)ᴴC₊(U₊ᴴx + β₊)
#                            + 2 Re(xᴴU_Lρ) + constant,
#
# with a diagonal core C₊ where a column left with an offset of its own
# (c ≠ 0), for `decompose`, and where the core's terms cancel (`_cancels`):
# there from the extended precision (`_decomposedForm`), for which `given` has
# the group's offsets β as given, the `basis` with the equalities' columns
# beside the group, and what the diagonal holds along U′, `beside()`
# (`_heldBeside`).
function _foldedGroup(group::LowRank{S}, basis::_ColumnBasis,
                      U′::AbstractMatrix, C::AbstractMatrix,
                      given::NamedTuple; decompose::Bool = false
                      )::NamedTuple where {S}
    tolerance = 100 * eps(real(S))
    C′, c, κ, terms = _coreOnBasis(basis, C, tolerance)
    β′ = _unitScales(basis) .* basis.β
    R̃, β̃ = _onUnitColumns(S, basis, given.basis, given.β)
    # (In the working precision the group has the offsets β′ on its basis,
    # where what is left of a column has its whole offset over its length:
    # the force is C′β′ + c, and a value of the core counts against what
    # stands beside it for an argument of that size, `_cancels`.)
    force = _forceOn(R̃, C, β̃)
    force = merge(force, (sizes = max.(force.sizes,
                                       abs.(C′) * abs.(β′) .+ abs.(c)),))
    left = .!insorted.(axes(C, 1), Ref(sort(basis.own)))
    form = _cancels(C′, terms, force, given.beside, tolerance;
                    offsets = maximum(abs, β′; init = zero(real(S)))) ?
           _decomposedForm(U′, _onUnitColumns(_extendedType(S), basis,
                                              given.basis, given.β)..., C,
                           left, _leftRounding(S, length(given.basis.own))) :
           all(iszero, c) && !decompose ?
           (U = U′, β = β′, C = C′, linear = nothing, constant = κ) :
           _completedSquare(U′, β′, C′, c, κ, tolerance)
    return _groupOnForm(group, U′, form)
end

# A group that is not folded, of Gram matrix `gram` (its own columns first),
# core C and offsets β on the host, where its core loses to the working
# precision what its terms cancel to (`_cancels`): on its independent
# factors from the extended precision, as `_foldedGroup` gives one, the zero
# columns left out with their offsets as their constants. Nothing where it
# does not: every column alone in the core, which has nothing to cancel, or
# the terms of no pivot beyond what is left of it.
function _apartGroup(q::Quadratic, group::LowRank{S}, gram::AbstractMatrix,
                     C::AbstractMatrix, β::AbstractVector
                     )::Union{Nothing, NamedTuple} where {S}
    r = size(C, 1)
    length(_coreComponents(C)) == r && return nothing
    G = gram[1:r, 1:r]
    all(A -> all(isfinite, A), (G, C, β)) || return nothing
    U = group.U
    K = setdiff(1:r, _zeroColumns(U, axes(U, 2), G))
    isempty(K) && return nothing
    N = _unitScales(G)[K]
    H = C[K, K] ./ (N .* transpose(N))
    function beside()::Union{Nothing, Vector}
        held = _heldBeside(q, group, U)
        return held === nothing ? nothing : held[K] ./ N .^ 2
    end
    # The columns on those of unit norm, in the type TW: R̃ (m × r).
    function onUnit(::Type{TW})::Matrix{TW} where {TW}
        R̃ = zeros(TW, length(K), r)
        for (a, k) in enumerate(K)
            R̃[a, k] = inv(TW(N[a]))
        end
        return R̃
    end
    _cancels(H, nothing, _forceOn(onUnit(S), C, β), beside,
             100 * eps(real(S))) || return nothing
    X = _extendedType(S)
    U′ = U[:, _indexSet(U, K)]
    U′ .*= _deviceRow(U′, N)
    return _groupOnForm(group, U′, _decomposedForm(U′, onUnit(X), X.(β), C))
end

# The factor group of a form (U, β, C, linear, constant) on the columns U′,
# as `_foldedGroup` returns one, for a group of the same support.
function _groupOnForm(group::LowRank{S}, U′::AbstractMatrix,
                      form::NamedTuple)::NamedTuple where {S}
    # (Nothing left of the core, or of the columns: one of zeros.)
    isempty(form.C) &&
        (form = merge(form, (U = fill!(similar(U′, size(U′, 1), 1), 0),
                             β = zeros(S, 1), C = zeros(S, 1, 1))))
    grouped(U, β, C)::LowRank{S} =
        LowRank{S}(_GivenParts(), U, _onDeviceOf(U, copy(β)),
                   _onDeviceOf(U, C), group.support, false)
    linear = form.linear === nothing ? nothing :
             grouped(form.linear.U, form.linear.ρ,
                     zeros(S, length(form.linear.ρ), length(form.linear.ρ)))
    return (; group = grouped(form.U, form.β, form.C), form.constant, linear)
end

# Whether a group on columns of unit norm, of core H there and with the
# `force` of its offsets (`_forceOn`), loses to the working precision what
# its terms cancel to. It does where some pivot of the core's elimination
# (`_pivotedElimination`, the largest left first) was summed from terms of
# more than `_PIVOT_TERMS` times what is left of it and what the diagonal
# holds along its column; or where the force along some factor was, against
# itself and what that pivot and the diagonal hold of an argument of the
# offsets' size (`_forceTerms`). `terms` has the sizes of the sums that H's
# entries are, and which of them are stored (`_coreOnBasis`); nothing for a
# core that is stored as it is, whose entries are no sums. What the
# diagonal holds is `beside()` (`_heldBeside`), asked for only where the
# terms exceed what is left by as much without it; nothing where it is not
# known, and nothing is then taken to stand beside. `offsets`: the largest
# offset that the group has on these columns in the working precision's
# form (zero for none). A value of the core acts on an argument of that
# size, where the diagonal holds one of the size that the given offsets ask
# for (`force.scale`): what stands beside a pivot counts for that much less.
function _cancels(H::Matrix{T}, terms::Union{Nothing, NamedTuple},
                  force::NamedTuple, beside, tolerance::Real;
                  offsets::Real = 0)::Bool where {T}
    isempty(H) && return false
    magnitudes = terms === nothing ? nothing : terms.sizes
    stored = terms === nothing ? nothing : terms.stored
    all(A -> A === nothing || all(isfinite, A),
        (H, magnitudes, force.f, force.sizes)) || return false
    function worst(held)::Real
        less = held === nothing || offsets <= force.scale ? held :
               held .* (force.scale / offsets)
        values, Q, rows, cancelled =
            _pivotedElimination(H, tolerance; magnitudes, stored,
                                beside = less)
        return max(cancelled, _forceTerms(values, Q, rows, force, held))
    end
    worst(nothing) > _PIVOT_TERMS || return false
    held = beside()
    return held === nothing || worst(held) > _PIVOT_TERMS
end

# The force of a group's offsets on columns U′ of unit norm, y = U′ᴴx: with
# its columns U = U′R̃, its core C and its offsets β̃, the group is
# yᴴ(R̃CR̃ᴴ)y + 2 Re(yᴴf) + β̃ᴴCβ̃ with f = R̃Cβ̃. Returns f, the `sizes` of
# its terms, |R̃||C||β̃|, and the `scale` of the arguments that the offsets
# ask for: the largest offset over its column's length on U′.
function _forceOn(R̃::Matrix, C::AbstractMatrix, β̃::AbstractVector
                  )::NamedTuple
    along = abs.(C) * abs.(β̃)
    scale = zero(real(eltype(R̃)))
    for j in axes(R̃, 2)
        long = maximum(abs, view(R̃, :, j); init = zero(scale))
        long > 0 && (scale = max(scale, abs(β̃[j]) / long))
    end
    return (f = R̃ * (C * β̃), sizes = abs.(R̃) * along, scale)
end

# How far the terms of the force along a factor of a core exceed the force
# and what holds an argument of the offsets' size there: the largest such
# ratio over the factors of H = QΛQᴴ (`_pivotedElimination`'s values, Q and
# rows) and over the rows that the elimination does not reach. The force is
# taken off factor by factor, as `_pivotedFactor` takes a vector along, with
# the sizes of its terms; what holds an argument is the factor's value and
# what stands `beside` it on its rows (nothing for nothing), times
# `force.scale`.
function _forceTerms(values::Vector, Q::Matrix{T}, rows::Vector{Int},
                     force::NamedTuple, beside)::Real where {T}
    RealT = real(T)
    m = length(values)
    ρ, sizes = Vector{T}(force.f), Vector{RealT}(force.sizes)
    stands(at) = beside === nothing ? zero(RealT) : minimum(view(beside, at))
    over(terms, left, holds) =
        iszero(terms) ? zero(RealT) : terms / (left + holds * force.scale)
    worst = zero(RealT)
    s = 1
    while s <= m
        pivots = s < m && !iszero(Q[rows[s], s+1]) ? (s:s+1) : (s:s)
        at = rows[pivots]
        z = Q[at, pivots]' * ρ[at]
        terms = abs.(Q[at, pivots])' * sizes[at]
        for (t, j) in enumerate(pivots)
            reached = any(!iszero, view(Q, :, j))
            worst = max(worst, over(reached ? terms[t] : sizes[rows[j]],
                                    reached ? abs(z[t]) : abs(ρ[rows[j]]),
                                    abs(values[j]) + stands(at)))
            ρ .-= view(Q, :, j) .* z[t]
            sizes .+= abs.(view(Q, :, j)) .* abs(z[t])
        end
        s = last(pivots) + 1
    end
    return worst
end

# What the diagonal holds along each of the columns U of a group of q, on
# the host: 1/(uᴴ|D|⁻¹u), the stiffness that the diagonal alone leaves to
# the argument uᴴx, beside which a core's value on the column counts
# (`_cancels`); zero where the diagonal is zero on a row of the column.
# Nothing where more than the diagonal stands beside the groups (pointwise
# couplings, rule parts), or the group is on the coordinates of a field.
function _heldBeside(q::Quadratic, group, U::AbstractMatrix
                     )::Union{Nothing, Vector}
    (q.D === nothing || q.couplings !== nothing || q.rules !== nothing ||
     _onCoordinates(q.layout, group)) && return nothing
    d = _supportRows(q.D.diag, q.layout, group.support)
    return inv.(vec(Array(_columnSums(_heldTerm, U, d))))
end
_heldTerm(u::Number, d::Real)::Real =
    ifelse(iszero(u), zero(abs2(u)), abs2(u) / abs(d))

# A folded group's columns and offsets on its basis's unit columns, in the
# type TW: with y = U′ᴴx, and on S where the group is beside equalities,
#
#     (Uᴴx + β)ᴴC(Uᴴx + β) = (R̃ᴴy + β̃)ᴴC(R̃ᴴy + β̃),
#
# R̃ the coefficients R with what their rounding lost (`lowR`), on the unit
# columns, and β̃ the offsets as given less what the equalities' columns
# take of them on S: their coefficients' multiples of their offsets, from
# the basis that has them, `full`. In the extended type they are the group
# to twice the working precision (`_decomposedForm`).
function _onUnitColumns(::Type{TW}, alone::_ColumnBasis{T},
                        full::_ColumnBasis, β::AbstractVector
                        )::Tuple{Matrix{TW}, Vector{TW}} where {TW, T}
    r = length(alone.δ)
    beside = findall(>(r), full.own)
    return _extended(real(T)) do
        exact(basis, rows) =
            TW.(basis.R[rows, 1:r]) .+ TW.(basis.lowR[rows, 1:r])
        exact(alone, :) ./ TW.(_unitScales(alone)),
        TW.(β) .- exact(full, beside)' * TW.(full.β[beside])
    end
end

# The group (R̃ᴴy + β̃)ᴴC(R̃ᴴy + β̃), y = U′ᴴx, on its independent factors:
# its core on the columns U′ and the force of its offsets,
#
#     yᴴWy + 2 Re(yᴴf) + β̃ᴴCβ̃,   W = R̃CR̃ᴴ,   f = R̃Cβ̃,
#
# formed and decomposed in the extended precision (`_completedSquare`, with
# no offsets on U′), and rounded once: the form (U, β, C, linear, constant)
# with a diagonal core. The constant is the one that gives the rounded form
# the group's value where y = 0.
#
# An entry of W or f is zero where it is so to the rounding of its sum, or
# to that of the coefficients of the columns that `left` the basis, which
# are right to `rounding` of the working precision's (`_leftRounding`; the
# columns kept and the remainders are what they are, as in
# `_entryOnBasis`): cores that cancel exactly on a column that left leave
# nothing of it. That precision's ε is read before the extended one is
# set, as `_entryOnBasis` reads its tolerance: within it a BigFloat's
# `eps` is the extended precision's.
function _decomposedForm(U′::AbstractMatrix{T}, R̃::Matrix, β̃::Vector,
                         C::AbstractMatrix,
                         left::AbstractVector{Bool} = falses(size(C, 1)),
                         rounding::Real = 0)::NamedTuple where {T}
    X = _extendedType(T)
    leftTo = eps(real(T)) * rounding
    form, constant = _extended(real(T)) do
        W, f, κ = _wideCore(convert(Matrix{X}, R̃), convert(Vector{X}, β̃),
                            C, left, leftTo)
        form = _completedSquare(U′, zeros(X, size(R̃, 1)), W, f, κ,
                                _WIDE_SUM * eps(real(X)))
        form, κ - real(dot(X.(form.β), X.(form.C), X.(form.β)))
    end
    rounded(A) = real(T) <: BigFloat ? _roundedTo(eltype(A), A) : A
    linear = form.linear === nothing ? nothing :
             (U = rounded(form.linear.U), ρ = rounded(form.linear.ρ))
    return (U = rounded(form.U), β = rounded(form.β), C = rounded(form.C),
            linear, constant = one(real(T)) * real(T)(constant))
end

# W = R̃CR̃ᴴ, f = R̃Cβ̃ and κ = β̃ᴴCβ̃ of `_decomposedForm`, in the extended
# type X, in which R̃ and β̃ come: the core and the force of a group on its
# unit columns before they are decomposed, by themselves for a caller that
# takes them so (called where `_extended` has set that precision). An entry
# of W or f is zero where `_decomposedForm` says so, the coefficients of
# the columns that left being right to `leftTo` of themselves: the working
# type's ε times its `rounding`, which the caller reads before it sets the
# extended precision. It is the sum of one term with the weight one
# (`_coreTerm`, `_summedCore`): a caller whose core is a sum over terms
# with weights that change from point to point makes the terms once and
# sums them at each point.
function _wideCore(R̃::Matrix{X}, β̃::Vector{X}, C::AbstractMatrix,
                   left::AbstractVector{Bool}, leftTo::Real
                   )::Tuple{Matrix{X}, Vector{X}, Real} where {X}
    return _summedCore((_coreTerm(R̃, β̃, C, left),), (true,), leftTo)
end

# One term of a group's core on the group's unit columns: W = R̃CR̃ᴴ,
# f = R̃Cβ̃ and κ = β̃ᴴCβ̃ in the extended type X, in which R̃ and β̃ come
# (the term's own columns of the coefficients and its offsets), with the
# sizes of the terms of every entry and no entry taken for zero yet.
# Two products, R̃C and then (R̃C)R̃ᴴ, each a sum over the entries that are
# not zero: of C, and of a column of R̃ from its first to its last (one
# entry for a column that the basis kept). The terms of an entry are added
# in the order of the columns, whatever is zero beside them, so that the
# sums are the same on every version of Julia. The sizes of the terms go
# with them in the type of X's first word, those through a column that
# `left` the basis apart (developer notes §6, "The core where its terms
# cancel", *The wide core by its entries* and *A core that is a sum over
# terms*). Called where `_extended` has set X's precision.
function _coreTerm(R̃::Matrix{X}, β̃::Vector{X}, C::AbstractMatrix,
                   left::AbstractVector{Bool})::_CoreTerm where {X}
    m, r = size(R̃)
    Size = _sizeType(X)
    A, α = _sizeIn.(Size, R̃), _sizeIn.(Size, β̃)
    spans = [_nonzeroSpan(view(R̃, :, j)) for j in 1:r]
    # R̃C with the sizes of its terms, a column of C at a time, the rows
    # that the column reaches, and κ.
    onto, reach, κ = zeros(X, m, r), fill(1:0, r), zero(X)
    sums, lostSums = zeros(Size, m, r), zeros(Size, m, r)
    for k in 1:r
        onβ = zero(X)
        for j in 1:r
            iszero(C[j, k]) && continue
            wide, size = X(C[j, k]), _sizeIn(Size, C[j, k])
            onβ += conj(wide) * β̃[j]
            through = left[j] || left[k]
            for a in spans[j]
                onto[a, k] = R̃[a, j] * wide + onto[a, k]
                sums[a, k] += A[a, j] * size
                through && (lostSums[a, k] += A[a, j] * size)
            end
            reach[k] = _hull(reach[k], spans[j])
        end
        κ += conj(onβ) * β̃[k]
    end
    # (R̃C)R̃ᴴ and (R̃C)β̃, a column of R̃C at a time.
    W, f = zeros(X, m, m), zeros(X, m)
    terms, lost = zeros(Size, m, m), zeros(Size, m, m)
    along, lostAlong = zeros(Size, m), zeros(Size, m)
    for k in 1:r
        for a in reach[k]
            f[a] += onto[a, k] * β̃[k]
            along[a] += sums[a, k] * α[k]
            lostAlong[a] += lostSums[a, k] * α[k]
        end
        for b in spans[k]
            iszero(R̃[b, k]) && continue
            factor, size = conj(R̃[b, k]), A[b, k]
            for a in reach[k]
                W[a, b] = onto[a, k] * factor + W[a, b]
                terms[a, b] += sums[a, k] * size
                lost[a, b] += lostSums[a, k] * size
            end
        end
    end
    return _CoreTerm((W .+ W') ./ 2, f, real(κ), terms, lost, along,
                     lostAlong)
end

# A group's core and force at a point from its terms and their weights
# there, W = Σₜ αₜWₜ, f = Σₜ αₜfₜ and κ = Σₜ αₜκₜ (`parts` and `weights`,
# one real weight a term, at least one term), in new arrays: the terms are
# not written, so that they serve the next point. The sizes of an entry's
# terms are the terms' own by |αₜ|, and the entry is zero where it is so
# to the rounding of its sum, or to that of the coefficients of the
# columns that left the basis, which are right to `leftTo` of themselves
# (`_wideCore`, `_decomposedForm`). A W of Hermitian terms with real
# weights is Hermitian to the bit.
function _summedCore(parts, weights, leftTo::Real
                     )::Tuple{Matrix, Vector, Real}
    weighted = zip(parts, weights)
    W = sum(α .* part.W for (part, α) in weighted)
    f = sum(α .* part.f for (part, α) in weighted)
    κ = sum(α * part.κ for (part, α) in weighted)
    terms = sum(abs(α) .* part.terms for (part, α) in weighted)
    lost = sum(abs(α) .* part.lost for (part, α) in weighted)
    along = sum(abs(α) .* part.along for (part, α) in weighted)
    lostAlong = sum(abs(α) .* part.lostAlong for (part, α) in weighted)
    X, Size = eltype(W), eltype(terms)
    ofSum = Size(_WIDE_SUM * eps(real(X)))
    ofLeft = Size(_LEFT_TO * leftTo)
    for b in axes(W, 2), a in axes(W, 1)
        _sizeIn(Size, W[a, b]) <= ofLeft * lost[a, b] + ofSum * terms[a, b] &&
            (W[a, b] = zero(X))
    end
    for a in eachindex(f)
        _sizeIn(Size, f[a]) <= ofLeft * lostAlong[a] + ofSum * along[a] &&
            (f[a] = zero(X))
    end
    return W, f, κ
end

# What the stored core C of a group is besides its terms' sum at their
# weights, C − Σₜ αₜCₜ with Cₜ on the term's `columns` of the group, as a
# term: the rounding of the sum that made the quadratic, of the size of the
# working precision's ε times the terms, where the terms' own sum has
# none. With it at the weight one, `_summedCore` gives the core and force
# of the group as it is stored, to the extended type's rounding, as
# `_wideCore` does from C whole; without it, those of the terms' sum, which
# is another quadratic by that rounding. Its products are whole matrices'
# in the working type T (the extended one for BigFloat, which has no other
# precision here), whose rounding of them is the extended type's of the
# core's own, and the sizes of its terms, ε of the others', are left at
# zero. An ArgumentError where C is further from the sum than a sum's
# rounding, by `ε`, the working type's, which the caller reads before it
# sets the extended precision (`_decomposedForm`): the terms or their
# weights are then not those that C was summed from. C is not written.
function _roundingTerm(::Type{T}, R̃::Matrix{X}, β̃::Vector{X},
                       C::AbstractMatrix, cores, columns, weights, ε::Real
                       )::_CoreTerm where {T, X}
    # (A copy: for a BigFloat working type X is C's own element type.)
    rest, sizes = _copyAs(X, C), zeros(real(T), size(C))
    for (own, core, α) in zip(columns, cores, weights)
        view(rest, own, own) .-= α .* X.(core)
        view(sizes, own, own) .+= abs(α) .* abs.(core)
    end
    bound = (length(cores) + 1) * ε
    all(_sizeIn.(real(T), rest) .<= bound .* sizes) ||
        throw(ArgumentError(
            "the group's core is not the sum of its terms by their weights " *
            "to the rounding of that sum"))
    W = real(T) <: BigFloat ? X : T
    R, β, Δ = convert(Matrix{W}, R̃), convert(Vector{W}, β̃),
              convert(Matrix{W}, rest)
    onto = multiply(R, Δ)
    core = hermitianPart(multiply(R, Matrix(onto')))
    κ = real(innerProduct(β, multiply(Δ, β)))
    m, Size = size(R̃, 1), _sizeType(X)
    return _CoreTerm(convert(Matrix{X}, core),
                     convert(Vector{X}, multiply(onto, β)), real(X)(κ),
                     zeros(Size, m, m), zeros(Size, m, m), zeros(Size, m),
                     zeros(Size, m))
end

# The type of the sizes of the terms of a sum in the extended type X: that
# of X's first word.
_sizeType(::Type{X}) where {X} = real(X) === Twice64 ? Float64 : real(X)

# |x| in the real type S of a size, for x of the extended type or of the
# working one (a complex number's parts are taken into S first, so that
# its size costs no root in the extended type).
(_sizeIn(::Type{S}, x::Real)::S) where {S} = abs(S(x))
(_sizeIn(::Type{S}, x::Complex)::S) where {S} = abs(Complex{S}(x))

# The rows of a column from its first entry that is not zero to its last
# (none: an empty range), and the rows that two such ranges cover.
function _nonzeroSpan(column::AbstractVector)::UnitRange{Int}
    first = findfirst(!iszero, column)
    return first === nothing ? (1:0) : first:findlast(!iszero, column)
end
_hull(a::UnitRange{Int}, b::UnitRange{Int})::UnitRange{Int} =
    isempty(a) ? b : isempty(b) ? a : min(first(a), first(b)):max(last(a),
                                                                  last(b))

# The group's core on its basis: with y = U′ᴴx + β′ the group is
# (Rᴴy + δ)ᴴC(Rᴴy + δ) = yᴴC′y + 2 Re(yᴴc) + κ, C′ = RCRᴴ, c = RCδ and
# κ = δᴴCδ, as (C′, c, κ), on the columns of norms in [1/2, 1)
# (`_unitScales`). Only the columns J of the group that are not the
# basis's own have a column of R that is not a unit vector, so that with E
# those units and H = E C_KJ + R_J C_JJ/2,
#
#     C′ = E C_KK Eᴴ + H R_Jᴴ + R_J Hᴴ.
#
# Cores of opposite signs on columns near each other cancel in it, and the
# rounding of an entry's terms would then stay in the core as an error far
# above that of what is left, which the group as given does not have: an
# entry whose terms exceed `_CANCELLING` times what its rows hold, on columns
# of unit norm, or cancel to `tolerance` of them, is formed again
# (`_entryOnBasis`). With them the `terms` of C′'s entries: the `sizes` of
# their sums, and which are `stored`, one term and no sum.
function _coreOnBasis(basis::_ColumnBasis{T}, C::AbstractMatrix,
                      tolerance::Real)::Tuple where {T}
    RealT = real(T)
    (; own, rest, R, δ) = basis
    m = length(own)
    J = setdiff(axes(C, 1), own[findall(iszero, rest)])
    RJ, CJ = R[:, J], C[:, J]
    CJJ = CJ[J, :]
    # C′ from its terms (f the identity), and the sums of their magnitudes.
    function summed(f, ::Type{S})::Matrix{S} where {S}
        onto = f.(RJ)
        H::Matrix{S} = multiply(onto, S.(f.(CJJ)))
        for i in eachindex(J), a in 1:m
            H[a, i] /= 2
            iszero(rest[a]) && (H[a, i] += f(CJ[own[a], i]))
        end
        sums::Matrix{S} = multiply(H, onto')
        @inbounds for b in 1:m, a in b:m
            value = sums[a, b] + conj(sums[b, a])
            iszero(rest[a]) && iszero(rest[b]) &&
                (value += f(C[own[a], own[b]]))
            sums[a, b], sums[b, a] = value, conj(value)
        end
        return sums
    end
    C′, sizes = summed(identity, T), summed(abs, RealT)
    stored = summed(x -> RealT(!iszero(x)), RealT) .<= 1
    N = _gramNorms(basis.gram)
    held = [N[a] * norm(N .* view(C′, :, a)) for a in 1:m]
    @inbounds for b in 1:m, a in b:m
        size_ = sizes[a, b]
        size_ * N[a] * N[b] > _CANCELLING * min(held[a], held[b]) ||
            0 < abs(C′[a, b]) <= tolerance * size_ || continue
        value = _entryOnBasis(basis, C, a, b)
        # (A diagonal entry is real; of its sum in ℂ rounding is left.)
        a == b && (value = T(real(value)))
        C′[a, b], C′[b, a] = value, conj(value)
    end
    units = _unitScales(basis)
    C′ ./= units .* transpose(units)
    sizes ./= units .* transpose(units)
    terms = (; sizes, stored)
    all(iszero, view(δ, J)) && return C′, zeros(T, m), zero(RealT), terms
    along::Vector{T} = multiply(CJJ, δ[J])
    c::Vector{T} = multiply(RJ, along)
    for a in 1:m
        iszero(rest[a]) || continue
        c[a] += transpose(view(CJ, own[a], :)) * view(δ, J)
    end
    return C′, c ./ units, real(dot(view(δ, J), along)), terms
end

# Entry (a, b) of a group's core on its basis, RCRᴴ, its terms summed in the
# extended precision and rounded once: zero where it is so to that sum's
# rounding, or to that of the coefficients of the columns that left.
function _entryOnBasis(basis::_ColumnBasis{T}, C::AbstractMatrix, a::Integer,
                       b::Integer)::T where {T}
    (; own, R) = basis
    tolerance = _LEFT_TO * eps(real(T))
    stays = insorted.(axes(C, 1), Ref(sort(own)))
    value = _extended(real(T)) do
        X = _extendedType(T)
        total, terms, lost = zero(X), zero(real(T)), zero(real(T))
        for l in axes(C, 2)
            iszero(R[b, l]) && continue
            along = zero(X)
            for i in axes(C, 1)
                (iszero(R[a, i]) || iszero(C[i, l])) && continue
                along += X(R[a, i]) * X(C[i, l])
                term = abs(R[a, i]) * abs(C[i, l]) * abs(R[b, l])
                terms += term
                stays[i] && stays[l] || (lost += term)
            end
            total += along * conj(X(R[b, l]))
        end
        abs(total) <= tolerance * lost + 100 * eps(real(X)) * terms ?
            zero(T) : T(total)
    end
    return one(real(T)) * value              # (a BigFloat's, rounded here)
end

# The group yᴴCy + 2 Re(yᴴc) + κ, y = Uᴴx + β, on its basis, whose columns U
# have norms in [1/2, 1), as one with offsets of its own: with each component
# of C as QΛQᴴ and c = Qz + ρ (`_pivotedFactor`),
#
#     yᴴCy + 2 Re(yᴴc) = Σ Λᵢ|(Qᴴy)ᵢ + zᵢ/Λᵢ|² − Σ |zᵢ|²/Λᵢ + 2 Re(yᴴρ),
#
# where ρ is what the core does not reach (all of it where the core
# cancelled), a linear part. The group is then on the columns UQ, one per
# value of the core, with the offsets β₊ = Qᴴβ + z/Λ. The constant is the
# one that gives both sides the same value at y = β, so that the rounding of
# the offsets does not enter it.
function _completedSquare(U::AbstractMatrix{T}, β::Vector, C::Matrix,
                          c::Vector, κ::Real, tolerance::Real
                          )::NamedTuple where {T}
    Λ, β₊, ρ = real(T)[], T[], zeros(T, length(c))
    pieces = Tuple{Vector{Int}, Union{Nothing, Matrix{T}}, UnitRange{Int}}[]
    for K in _coreComponents(C)
        if length(K) == 1                      # a column alone keeps its value
            k = only(K)
            alone = _invertible(real(C[k, k])) &&
                    isfinite(c[k] / real(C[k, k]))
            λ, Q = alone ? [real(C[k, k])] : real(T)[], nothing
            z, argument = alone ? ([c[k]], [β[k]]) : (T[], T[])
            alone || (ρ[k] = c[k])
        else
            λ, Q, z, left = _pivotedFactor(C[K, K], c[K], tolerance)
            argument = multiply(Q', β[K])
            ρ[K] .= left
        end
        isempty(λ) && continue
        push!(pieces, (K, Q, length(Λ)+1:length(Λ)+length(λ)))
        append!(Λ, λ)
        append!(β₊, argument .+ z ./ λ)
    end
    κ += real(dot(β, C, β)) + 2 * real(dot(β, c)) - dot(Λ, abs2.(β₊))
    unreached = findall(!iszero, ρ)
    linear = isempty(unreached) ? nothing :
             (U = U[:, _indexSet(U, unreached)], ρ = ρ[unreached])
    U₊ = _componentColumns(U, axes(U, 2), pieces, length(Λ), T, nothing, 0)
    return (U = U₊, β = β₊, C = Matrix{T}(Diagonal(Λ)), linear, constant = κ)
end
