# Bounds on a quadratic's operator (developer notes §2 and §6): `normBound`
# and `spectrumBounds`, and the norms of the factored part that they and the
# methods' scales are made of.

"""
    normBound(q)

An upper bound on the spectral norm of A from its structure,
`‖D + Ξ‖ + ‖U|C|Uᴴ‖`, plus the rule parts' bounds: the pointwise part by
row sums, maxᵢ (|dᵢ| + Σ |ξ| over the couplings at i), which is max|dᵢ|
without couplings; the factor groups by ‖U|C|Uᴴ‖ = λ_max(S UᴴU Sᴴ), with U
the stacked columns and S the block-diagonal |C_g|^½, from the Gram matrix
UᴴU and the cores on the host (equal to ‖UCUᴴ‖ for definite cores; a core
with eigenvalues of both signs is taken on its columns scaled to unit norm,
so that the bound is the same however a group's columns are scaled against
its core); and for
each rule part [`ruleNormBound`](@ref), plus max|ξ|·‖Lⱼ‖ for each coupling
on its port j. The solvers use it as the scale ‖A‖ of their tolerances and
residuals.

Where the block plan splits q into chunks ([`blockPlan`](@ref)), the factor
groups' term is the plan's, as the direct methods take it there: the
largest chunk's ‖U|C|Uᴴ‖ plus the border groups', from Gram matrices of
the chunks' columns alone. It equals the whole's up to rounding without a
border, since groups in different chunks share no block, and is at most
twice it with one; a quadratic the plan keeps whole, small ones among
them, has the whole's.
"""
normBound(q::Quadratic)::Real =
    isMixed(q) ? normBound(_realification(q)) :
                 _normBound(q, _pointwiseNorm(q))

# normBound(q) from the bound on its pointwise part, `_pointwiseNorm(q)`, for
# the callers that need that bound too; and from its rule terms' norms
# (`_ruleNorms(q)`) for those that need these as well: for a rule that gives
# no bounds each is an estimate from fifteen Lanczos steps, to form once.
# `norms`, each rule term's norms that no parameter changes (`_RuleNorms`),
# spare those products to a caller that holds them (a Lagrangian,
# `_keptNormBound`; `_rulesNormBound`). `plan`, a caller's block plan of q
# (`_factoredNorm`), or nothing for q's own.
function _normBound(q::Quadratic{T}, pointwiseNorm::Real,
                    ruleNorms = nothing; norms = nothing,
                    plan::Union{Nothing, BlockPlan} = nothing
                    )::real(T) where {T}
    _checkRules(q, "normBound")
    bound = pointwiseNorm + _factoredNorm(q, plan)
    q.rules === nothing && return bound
    return bound + _rulesNormBound(q, ruleNorms; norms)
end

"""
    spectrumBounds(q)

Bounds (lower, upper) on the spectrum of A from its structure,
lower·I ⪯ A ⪯ upper·I: the pointwise part by the Gershgorin intervals of
its rows, minᵢ (dᵢ − Σ |ξ|) and maxᵢ (dᵢ + Σ |ξ|) over the couplings at i;
the factored part by its extreme eigenvalues with zero between them, from
the eigendecompositions on the host of the stacked U's Gram matrix balanced
by the cores and of the cores' signs in its basis, widened by their
rounding, 8·max(r, min(r², 16))·ε‖U|C|Uᴴ‖ for r columns, chunk by chunk
where the structure splits into chunks whose groups share no block (those
of [`blockPlan`](@ref)'s grouped path with no group set aside), r a chunk's
columns (where groups join the blocks and have 1024 columns or more in all,
each extreme by certified counts through the plan that sets those groups
aside, where that costs less: a bound all the same, within about 10⁻⁶ of
the part's norm bound, 100ε where that is more, and the cores' rounding);
and the rule parts by their bounds, as in [`normBound`](@ref), on
both sides (for a rule that gives no norm bound they are an estimate's, as
there, and bound nothing).

They are sharper than ∓`normBound(q)`, which adds each group's |C_g| on its
directions, where the cores' signs cancel or the spectrum is far from
symmetric about zero; where the parts are semidefinite `normBound(q)` is
the norm itself, and they can exceed it by their widening. For the change
of an operator, such as a Lagrangian's `directionQuadratic!`, `-lower`
bounds its largest decrease and `upper` its largest increase (developer
notes §7, "The carried split").
"""
function spectrumBounds(q::Quadratic{T})::Tuple{real(T), real(T)} where {T}
    _checkRules(q, "spectrumBounds")
    isMixed(q) && return spectrumBounds(_realification(q))
    lower, upper = _pointwiseBounds(q)
    factorLower, factorUpper = _factorBounds(q)
    rules = q.rules === nothing ? zero(real(T)) : _rulesNormBound(q)
    return lower + factorLower - rules, upper + factorUpper + rules
end

"""
    hasNormBound(q)

Whether [`normBound`](@ref) and [`spectrumBounds`](@ref) bound A: true
without rule parts, and with them when every rule gives its bounds
([`operatorNormBound`](@ref), [`portNormBound`](@ref) for each of its
ports, or a [`ruleNormBound`](@ref) of its own). The norm of a rule that
gives none is estimated from products, and the two are then scales: what
must hold as a bound, such as the change a carried certificate allows for
([`CarriedSplit`](@ref)), cannot be taken from them.
"""
hasNormBound(q::Quadratic)::Bool = q.rules === nothing || _rulesBounded(q)

# Gershgorin bounds of the pointwise part D + Ξ: the least of dᵢ − Σ |ξ| and
# the most of dᵢ + Σ |ξ| over the rows, the sums over the couplings at i
# (those on a rule's port count with the rule); zeros for no rows.
function _pointwiseBounds(q::Quadratic{T})::Tuple{real(T), real(T)} where {T}
    RealT = real(T)
    (q.n == 0 || (q.D === nothing && q.couplings === nothing)) &&
        return zero(RealT), zero(RealT)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) :
        real.(q.D.diag)
    q.couplings === nothing && return RealT(minimum(d)), RealT(maximum(d))
    radii = _couplingRadii(q)
    return RealT(minimum(d .- radii)), RealT(maximum(d .+ radii))
end

# Σⱼ|Ξᵢⱼ| for every row i, over the couplings not on a rule's port (those
# count with the rule): the Gershgorin radii of the pointwise part.
function _couplingRadii(q::Quadratic{T})::AbstractVector{real(T)} where {T}
    radii = _zerosLike(_prototype(q), real(T), q.n)
    for x in something(q.couplings, ())
        _isPlain(x) || continue
        view(radii, x.globalRows) .+= abs.(x.ξ)
        view(radii, x.globalCols) .+= abs.(x.ξ)
    end
    return radii
end

# The extreme eigenvalues of the factored part Σ_g U_gC_gU_gᴴ, with zero
# between them: chunk by chunk where the structure splits (the chunks of
# the grouped path with no group set aside, `_plannedFactorBounds`), whose
# extremes are the whole's without the dense Gram matrix of every group's
# columns, O(p²) memory and O(p³) time in their total rank p; and where it
# does not, as for a group on every block, and with rule parts, which take
# no block path, from that Gram matrix or by counts (`_joinedFactorBounds`).
# The split is the structure's own and not the automatic plan's, whose
# border would set such a group aside: the chunks' extremes with a border's
# added bound the spectrum too, as normBound's term does (`_factoredNorm`),
# without what the border's groups cancel of the chunks' (developer notes
# §7, "The carried split"). Zeros when the part is absent.
function _factorBounds(q::Quadratic{T})::Tuple{real(T), real(T)} where {T}
    RealT = real(T)
    (q.lowRank === nothing || _rank(q.lowRank) == 0) &&
        return zero(RealT), zero(RealT)
    q.rules === nothing || return _joinedFactorBounds(q)
    plan = blockPlan(q; path = :grouped, border = Int[])
    _isChunked(plan) && return _plannedFactorBounds(q, plan)
    return _joinedFactorBounds(q)
end

# The same where the groups, or the couplings and the rule parts beside
# them, join the blocks: from the Gram matrix of all the columns
# (`_wholeFactorBounds`) for fewer than `searchedFrom` of them, and beyond
# by the plan of the factored part alone (`_factorsAlone`): its chunks'
# extremes where it needs no border, and with one a search by counts
# (`_searchedFactorBounds`) where that is estimated to cost less than the
# Gram matrix, whose cost grows with the cube of the columns where the
# search's grows with the blocks (developer notes §9, "The spectrum's
# bounds beside a border").
function _joinedFactorBounds(q::Quadratic{T};
                             searchedFrom::Integer = _SEARCHED_COLUMNS
                             )::Tuple{real(T), real(T)} where {T}
    _rank(q.lowRank) < searchedFrom && return _wholeFactorBounds(q)
    factors = _factorsAlone(q)
    p = _rank(factors.lowRank)
    p < searchedFrom && return _wholeFactorBounds(q)
    plan = blockPlan(factors; path = :grouped)
    _isChunked(plan) || return _wholeFactorBounds(q)
    isempty(plan.border) && return _plannedFactorBounds(factors, plan)
    search = _SEARCH_COST * _planCost(factors, plan.pairs, plan.chunks,
                                      plan.border, plan.loose)
    search < _GRAM_COST * Float64(p)^3 || return _wholeFactorBounds(q)
    # Compiled when a quadratic first comes to it: the direct methods' whole
    # block path, which no smaller one needs.
    return Base.inferencebarrier(_searchedFactorBounds)(factors, plan)::
           Tuple{real(T), real(T)}
end

# The columns from which the factored part's extremes may be searched by
# counts; what a search of both ends is taken to cost, in direct solves with
# their count on its plan (`_planCost`): 64, where one took 22 to 46 beside
# a narrow border, for a margin; and the cost of the bounds from the Gram
# matrix of p columns over p³, in that estimate's nanoseconds (measured:
# developer notes §9, "The spectrum's bounds beside a border").
const _SEARCHED_COLUMNS = 1024
const _SEARCH_COST = 64
const _GRAM_COST = 0.36

# The factored part of q as a quadratic of its own: q's layout and its
# factor groups but the equality groups, whose cores are zero.
(_factorsAlone(q::Quadratic{T})::Quadratic{T}) where {T} =
    Quadratic{T}(q, zero(real(T)), nothing, nothing,
                 filter(group -> !group.hard, q.lowRank), nothing, nothing,
                 nothing; pointwise = nothing, ruleStructure = nothing)

# The extremes of the factored part F, a quadratic of factor groups alone,
# with zero between them, by counts through `plan`, which has a border: each
# end is a shift beyond which a certified count finds no eigenvalue of F,
# within `tolerance` times F's norm bound s of the extreme where the counts
# near it are certified (`_searchedEnd`), widened by what the compression of
# the cores rounds off (`_compressionRounding`), since the counts are those
# of the compressed groups. F has no diagonal, so the small set of a shift ℓ
# is every row or none: no shift is nearer zero than tolerance·s, where
# `smallDiagonal` leaves every row out. An end on whose side no core has a
# value is zero, without a count. The whole line for a core that is not
# finite.
function _searchedFactorBounds(
        q::Quadratic{T}, plan::BlockPlan;
        tolerance::Real = max(_SEARCH_TOLERANCE, 100 * eps(real(T)))
        )::Tuple{real(T), real(T)} where {T}
    RealT = real(T)
    method = DirectEigen(T; tolerance, smallDiagonal = tolerance / 4)
    rounding = _compressionRounding(q, plan, method.coreTolerance)
    isfinite(rounding) || return RealT(-Inf), RealT(Inf)
    shifts = _borderedShifts(q, plan, method, Workspace())
    (; systems, border) = shifts.chunked
    values = [[last(chunk.fixed).Λhost for chunk in systems];
              [border.compressed.Λhost]]
    reaches(side)::Bool = any(Λ -> any(λ -> side * λ > 0, Λ), values)
    lower = reaches(-1) ? _searchedEnd(shifts, -1) : zero(RealT)
    upper = reaches(1) ? -_searchedEnd(shifts, 1) : zero(RealT)
    return lower - rounding, upper + rounding
end

# The tolerance of the searched ends, relative to the factored part's norm
# bound (developer notes §9, "The spectrum's bounds beside a border").
const _SEARCH_TOLERANCE = 1e-6

# A shift ℓ < 0 below which −side·F has certainly no eigenvalue, F the
# quadratic of `shifts` (side −1: F itself, ℓ its lower end; side 1: −F,
# −ℓ the upper end of F), by the search of `DirectEigen` with a border
# (`_acceleratedSearch`) between −s, s the norm bound, moved out until a
# count certifies it, and the floor −tolerance·s, which is the end where
# its count finds nothing below it. Counts are the composition's alone
# (`_composition`): where a shift has none, a chunk being singular there,
# the count is open, which moves no end, and the search goes around it; the
# whole quadratic's systems, dense in all the columns, are never made.
# Where the floor is below the type's range no shift has a reciprocal, and
# the end is past the norm bound.
function _searchedEnd(shifts::_Shifts{<:Any, <:Any, RealT},
                      side::Int)::RealT where {RealT}
    (; quadratic, method, dMax) = shifts
    (; n) = quadratic
    step = RealT(method.tolerance) * dMax
    # The count of −side·F below ℓ: of F below ℓ, or above −ℓ.
    counted(shift::_BorderedShift)::_Count =
        side < 0 ? shift.count :
        _Count(n - shift.count.value, n - shift.count.high,
               n - shift.count.low, shift.count.reformed)
    counted(::Nothing)::_Count = _Count(0, 0, n)
    countAt(ℓ)::_Count = counted(_composition(shifts, -side * ℓ))
    function structureAt(ℓ)::Union{Nothing, Tuple}
        shift = _composition(shifts, -side * ℓ)
        shift === nothing && return nothing
        solve = _composedSolver(shifts, shift)
        return counted(shift), w -> -side .* solve(w)
    end
    step >= floatmin(RealT) || return -2dMax - floatmin(RealT)
    _noneBelow(countAt(-step)) && return -step
    lo = _widen(-dMax, -step, ℓ -> !_noneBelow(countAt(ℓ)))
    w = _randomBlock(Xoshiro(0), _prototype(quadratic), eltype(quadratic), n,
                     1)
    w ./= norm(w)
    return first(_acceleratedSearch(RealT, structureAt, countAt,
                                    (_...) -> step, lo, -step, w,
                                    method.maxBisections))
end

# A bound on what the compression of the cores (`_compress`) changes of the
# factored part, in norm, for the groups of a plan: the most of a chunk's
# groups' together, and the border's. A diagonal core is taken as it is; any
# other is factored on its columns scaled to unit norm to within a factor of
# two, values within `coreTolerance` of their terms dropped, and its columns
# rotated, each to a few r·ε of Σᵢⱼ νᵢ|Cᵢⱼ|νⱼ for r columns of norms ν.
# Infinite where a core or a column is not finite.
function _compressionRounding(q::Quadratic{T}, plan::BlockPlan,
                              coreTolerance::Real)::real(T) where {T}
    RealT = real(T)
    cores = _allOnHost([group.C for group in q.lowRank])
    function rounding(g::Int)::RealT
        C = cores[g]
        all(isfinite, C) || return RealT(Inf)
        isdiag(C) && return zero(RealT)
        r, ν = size(C, 1), _columnNorms(q.lowRank[g].U)
        return 4r * (RealT(coreTolerance) + 8r * eps(RealT)) *
               RealT(dot(ν, abs.(C), ν))
    end
    together(groups)::RealT = sum(rounding, groups; init = zero(RealT))
    return maximum(chunk -> together(chunk.groups), plan.chunks) +
           together(plan.border)
end

# The extreme eigenvalues of q's stacked groups (`_factoredExtremes`), from
# the Gram matrix of all their columns: the factored part's of a quadratic
# kept whole, and of each chunk of a plan.
function _wholeFactorBounds(q::Quadratic{T}
                            )::Tuple{real(T), real(T)} where {T}
    isMixed(q) && return _wholeFactorBounds(_realification(q))
    RealT = real(T)
    (q.lowRank === nothing || _rank(q.lowRank) == 0) &&
        return zero(RealT), zero(RealT)
    lower, upper = _factoredExtremes(q.lowRank,
                                     _stackedGram(q.layout, q.lowRank))
    return RealT(lower), RealT(upper)
end

# The extreme eigenvalues of Σ_g U_gC_gU_gᴴ = (USᴴ)J(USᴴ)ᴴ for factor groups
# (`LowRank`s) with the Gram matrix of their stacked U, and zero between
# them: those of K = XᴴJX for the balanced Gram matrix S UᴴU Sᴴ = XXᴴ
# (`_balancedGram`; X = WΛ^{1/2} from its eigendecomposition on the host),
# which has the sum's nonzero eigenvalues, widened by the rounding of the
# two decompositions, of order rε‖U|C|Uᴴ‖ (‖J‖ ≤ 1; the unbalanced Gram
# matrix's took rε‖C‖₂‖U‖₂² until 2026-12-12, developer notes §2, "The norm
# bound"), and for a few columns more than that: up to 86ε with LAPACK and
# 40ε with faer at any r from 3 to 8, 23ε at two. The whole line for a core
# that is not finite.
function _factoredExtremes(groups, gram::AbstractMatrix)::Tuple{Real, Real}
    RealT = real(eltype(gram))
    balanced = _balancedGram(groups, gram)
    balanced === nothing && return RealT(-Inf), RealT(Inf)
    M, signs = balanced
    Λ, W = hermitianEigen(M)
    Λ = max.(Λ, zero(RealT))
    X = W .* transpose(sqrt.(Λ))
    # K = Xᴴ(JX) in one product, J the groups' signs block by block: a
    # product for each group forms a matrix of the whole's order each time.
    JX = zero(X)
    for (group, J, columns) in zip(groups, signs, _groupColumns(groups))
        group.hard && continue            # an equality group: J = sign(0) = 0
        isempty(columns) && continue
        JX[columns, :] = multiply(J, X[columns, :])
    end
    δ = hermitianEigenvalues(hermitianPart(multiply(X', JX)))
    r = length(Λ)
    rounding = 8 * max(r, min(r^2, 16)) * eps(RealT) * RealT(last(Λ))
    return min(RealT(first(δ)), zero(RealT)) - rounding,
           max(RealT(last(δ)), zero(RealT)) + rounding
end

# The factored part's term of normBound(q): where the block plan keeps q
# whole, ‖U|C|Uᴴ‖ of its stacked groups (`_wholeFactoredNorm`); where it
# splits q into chunks, the plan's bound, the largest chunk's term plus the
# border's (`_plannedFactoredNorm`), as the direct methods take it on the
# block path, without the dense Gram matrix of every group's columns that
# costs O(p²) memory and O(p³) time in their total rank p (developer notes
# §6, "Block plans"). `plan` is a caller's plan of q (a whole one takes the
# whole's term), or nothing for q's own, `blockPlan(q)`. Zero when the part
# is absent.
function _factoredNorm(q::Quadratic{T},
                       plan::Union{Nothing, BlockPlan} = nothing
                       )::real(T) where {T}
    # A mixed quadratic's groups on its realification, where Π acts.
    if isMixed(q)
        realified = _realification(q)
        return plan !== nothing && !_isChunked(plan) ?
               _wholeFactoredNorm(realified) : _factoredNorm(realified)
    end
    RealT = real(T)
    (q.lowRank === nothing || _rank(q.lowRank) == 0) && return zero(RealT)
    plan === nothing && (plan = blockPlan(q))
    _isChunked(plan) && return RealT(_plannedFactoredNorm(q, plan))
    return _wholeFactoredNorm(q)
end

# ‖U|C|Uᴴ‖ of q's stacked groups (`_factoredScale`), from the Gram matrix of
# all their columns: the factored part's term of a quadratic kept whole, and
# of each chunk of a plan.
function _wholeFactoredNorm(q::Quadratic{T})::real(T) where {T}
    isMixed(q) && return _wholeFactoredNorm(_realification(q))
    RealT = real(T)
    (q.lowRank === nothing || _rank(q.lowRank) == 0) && return zero(RealT)
    return RealT(_factoredScale(q.lowRank,
                                _stackedGram(q.layout, q.lowRank)))
end

# ‖U|C|Uᴴ‖ = λ_max(S UᴴU Sᴴ) of factor groups (anything with fields U and
# C), from the Gram matrix of their stacked U, S the block-diagonal |C_g|^½,
# an indefinite core's on columns of unit norm (`_balancedGram`; developer
# notes §2, "The norm bound"): a bound on ‖UCUᴴ‖ (−|C| ⪯ C ⪯ |C|) that
# equals it for a definite core and exceeds it only by what the core's signs
# cancel between columns of unit norm, where ‖C‖‖U‖² paired the largest core
# value with the longest column whatever their own product. Zero for no
# columns,
# and infinite for a core that is not finite (which the direct methods then
# refuse, on every backend, where the backends' eigensolvers fail each its
# own way). normBound(q), the compression's ‖A‖ and its d_max without a
# diagonal all take it, through a kept Gram matrix where there is one, whose
# groups' it is (`_factoredTerm!`).
function _factoredTerm!(kept::_KeptGram)::Real
    kept.factored[] === nothing &&
        (kept.factored[] = _factoredScale(
             [(; U, C) for (U, C) in zip(kept.U, kept.C)], kept.gram))
    return kept.factored[]
end
function _factoredScale(groups, gram::AbstractMatrix)::Real
    RealT = real(eltype(gram))
    isempty(gram) && return zero(RealT)
    balanced = _balancedGram(groups, gram)
    balanced === nothing && return RealT(Inf)
    M = first(balanced)
    isdiag(M) && return max(RealT(maximum(real, diag(M))), zero(RealT))
    return RealT(_gramNorm²(M))
end

# The stacked groups' Gram matrix balanced by their cores, S UᴴU Sᴴ with S
# block diagonal, S_g = |C_g|^½, and each core as S_gᴴ J_g S_g: J_g the signs
# of a diagonal core, and otherwise V sign(Λ) Vᴴ from C_g = VΛVᴴ, Hermitian
# and of norm at most one, so that UCUᴴ = (USᴴ) J (USᴴ)ᴴ. A diagonal core
# scales its rows and columns by |cᵢ|^½, the diagonal itself being |cᵢ|·gᵢᵢ,
# so that orthonormal columns under a diagonal core (an objective stored by
# its eigendecomposition) give its |cᵢ| exactly; any other core by its
# eigendecomposition. A core with eigenvalues of both signs is taken on
# columns of unit norm, U_gC_gU_gᴴ = (U_gN⁻¹)(NC_gN)(U_gN⁻¹)ᴴ with N the
# columns' norms: S_g = |NC_gN|^½N⁻¹ and J_g the signs of NC_gN, so that
# the bound does not change when a column is scaled against the core
# (developer notes §2, "The norm bound"); a diagonal core's term does not
# either, and a definite core's is the norm itself. Returns (M, [J_g]), or
# nothing for a core that is not finite.
function _balancedGram(groups,
                       gram::AbstractMatrix)::Union{Nothing, Tuple}
    M = copy(gram)
    signs = Matrix[]
    # The cores on the host, read from a device in one transfer, each
    # balanced by a function compiled for its type (`_allOnHost` returns
    # `Array`s of no declared type, so the loop itself is not).
    cores = _allOnHost([group.C for group in groups])
    for (C, columns) in zip(cores, _groupColumns(groups))
        _balanceByCore!(M, signs, gram, C, columns) || return nothing
    end
    return M, signs
end

# One group's part of `_balancedGram`: M's rows and columns of the group
# balanced by its core C (on the host), and the core's signs pushed; false
# where C is not finite.
function _balanceByCore!(M::AbstractMatrix, signs::Vector{Matrix},
                         gram::AbstractMatrix, C::AbstractMatrix,
                         columns)::Bool
    all(isfinite, C) || return false
    if isdiag(C)
        c = real.(diag(C))
        s = sqrt.(abs.(c))
        M[columns, :] .*= s
        M[:, columns] .*= transpose(s)
        for (j, column) in enumerate(columns)
            M[column, column] = real(gram[column, column]) * abs(c[j])
        end
        push!(signs, Matrix{eltype(C)}(Diagonal(sign.(c))))
    else
        λ, V = hermitianEigen(C)
        if first(λ) < 0 < last(λ)
            # Eigenvalues of both signs: |C| changes with the scaling of
            # the columns against the core, which leaves U C Uᴴ as it is,
            # so the columns are scaled to unit norm first, by N.
            ν = _gramColumnNorms(gram, columns)
            NCN = ν .* C .* transpose(ν)
            all(isfinite, NCN) || return false
            λ, V = hermitianEigen(hermitianPart(NCN))
            S = (V * Diagonal(sqrt.(abs.(λ))) * V') ./ transpose(ν)
            M[columns, :] .= S * M[columns, :]
            M[:, columns] .= M[:, columns] * S'
        else
            S = V * Diagonal(sqrt.(abs.(λ))) * V'
            M[columns, :] .= S * M[columns, :]
            M[:, columns] .= M[:, columns] * S
        end
        push!(signs, V * Diagonal(sign.(λ)) * V')
    end
    return true
end

# The norms of the columns `columns` of a stacked U, from the diagonal of its
# Gram matrix on the host; one for a zero column, which stays as it is.
function _gramColumnNorms(gram::AbstractMatrix, columns)::Vector
    RealT = real(eltype(gram))
    function columnNorm(ν²)::RealT
        ν = sqrt(max(RealT(real(ν²)), zero(RealT)))
        return ν > 0 ? ν : one(RealT)
    end
    return [columnNorm(gram[column, column]) for column in columns]
end

# ‖C‖₂ = max_g ‖C_g‖₂ of factor groups (anything with a field C), on the
# host: max |C_ii| for a diagonal core, exactly, and otherwise from the
# eigenvalues of C_g alone; zero for no columns, and infinite for a core that
# is not finite. The split certificate's lift takes its core from it
# (normBound's factored term is `_factoredScale`).
function _coreNorm(groups, ::Type{RealT})::RealT where {RealT}
    normC = zero(RealT)
    # The cores on the host, read from a device in one transfer, each one's
    # norm by a function compiled for its type (as in `_balancedGram`).
    for C in _allOnHost([group.C for group in groups])
        normCore = _hostCoreNorm(C, RealT)
        normCore === nothing && continue
        normCore === missing && return RealT(Inf)
        normC = max(normC, normCore)
    end
    return normC
end

# ‖C‖₂ of one core on the host, for `_coreNorm`: nothing for an empty core
# and missing for one that is not finite.
function _hostCoreNorm(C::AbstractMatrix,
                       ::Type{RealT})::Union{Nothing, Missing,
                                             RealT} where {RealT}
    isempty(C) && return nothing
    all(isfinite, C) || return missing
    return RealT(isdiag(C) ? maximum(abs ∘ real, diag(C)) :
                 maximum(abs, hermitianEigenvalues(C)))
end
