# The assembly of a Lagrangian's sums (developer notes §10): the active
# terms, a family's term, and Σⱼ wⱼqⱼ assembled by its sum plan into an
# evaluation slot's quadratic or a workspace's structure.

# The active terms: (family, quadratic, index in the multiplier layout), every
# written representative, then the stores folded into, family by family.
function _activeTerms(L::Lagrangian)::Vector{Tuple{Int, Quadratic, Int}}
    F, M = length(L.families), length(L.representatives)
    terms = Tuple{Int, Quadratic, Int}[
        (f, L.representatives[j], j)
        for f in 1:F for j in L.offsets[f]+1:L.offsets[f]+L.instances[f]
        if L.written[j]]
    for f in 1:F, k in L.storeOffsets[f]+1:L.storeOffsets[f]+L.stores[f]
        L.folded[k] && push!(terms, (f, L.compressed[k], M + k))
    end
    return terms
end

# The length of the multipliers' layout, M + M_ν.
_layoutLength(L::Lagrangian)::Int =
    length(L.representatives) + length(L.compressed)

# Family f's term Σᵢ wᵢR_{f,i} + Σⱼ w_{ν,j}Q_{f,j} into T (an evaluation
# slot's copy of the family's structure, or a workspace's), by the family's
# combine rule: the first instance with the first store, the one call of a
# family with one instance and one store, then each further written instance
# and each further store folded into, of nonzero weight, added to T itself
# (a rule reads its last argument before it writes it, families/). The
# weights w are laid out as the multipliers, and those of inactive
# multipliers are not read (the first store's enters as zero).
function _familyTerm!(T::Quadratic, L::Lagrangian, f::Integer,
                            w::AbstractVector)::Quadratic
    family, o = L.families[f], L.offsets[f]
    p = length(L.representatives) + L.storeOffsets[f]
    k = L.storeOffsets[f] + 1
    ν = L.folded[k] ? w[p+1] : zero(eltype(w))
    data = family.data
    _combine!(data, T, w[o+1], L.representatives[o+1], ν, L.compressed[k])
    for i in 2:L.instances[f]
        (L.written[o+i] && !iszero(w[o+i])) || continue
        _combine!(data, T, w[o+i], L.representatives[o+i], one(ν), T)
    end
    for j in 2:L.stores[f]
        (L.folded[k+j-1] && !iszero(w[p+j])) || continue
        _combine!(data, T, w[p+j], L.compressed[k+j-1], one(ν), T)
    end
    return T
end

# Workspace k's structure for the sums Q(w) = Σⱼ wⱼqⱼ of the Lagrangian's
# terms (`_termSum!`), kept in `store` (the Lagrangian's `scratch` for the
# weighted cross Grams of its fields, `_termCrossGrams` of
# src/qcqp/walls.jl; its `directionScratch` for directionQuadratic!, so
# that the quadratic that one returns outlives the other's calls; its
# `underlyingScratch` for underlyingQuadratic!, which sums into it itself):
# the evaluation slots' structure with an empty quadratic in the objective's
# place, so that the sum holds the families' parts only. Built at its first
# use, by the task using workspace k only, so concurrent tasks in distinct
# workspaces do not race.
function _termStructure!(store::Vector, L::Lagrangian{T},
                         k::Integer)::_WorkspaceScratch where {T}
    _workspace(L, k)
    scratch = store[k]
    scratch === nothing || return scratch
    layout = L.objective.layout
    empty = isMixed(layout) ?
            Quadratic{T}(L.objective.n; blockSizes = _coordinateSizes(layout),
                         fields = layout.fields) :
            Quadratic{T}(L.objective.n; blockSizes = layout.sizes)
    firsts = [_representative(L, f) for f in eachindex(L.families)]
    copies, plan, quadratic =
        _evalSlotStructure(empty, L.families, firsts, L.into,
                           L.objective.layout)
    return store[k] = _WorkspaceScratch(copies, quadratic, plan)
end

# Q(w) = Σⱼ wⱼqⱼ over the active terms, assembled into a workspace's
# structure for it as an evaluation slot is, the objective left out: each
# family's term by its combine rule, each scalar constraint by its weight in
# the sum. The weights are laid out as the multipliers, taken in the
# Lagrangian's precision (as the multipliers are, so that no rule's
# broadcast runs in another), and those of inactive multipliers are not read.
function _termSum!(scratch::_WorkspaceScratch, L::Lagrangian{T, RealT},
                   w::AbstractVector{<:Real})::Quadratic where {T, RealT}
    return _assembleInto!(scratch.quadratic, scratch.plan, scratch.copies, L,
                          convert(Vector{RealT}, w), false)
end

# Σⱼ wⱼqⱼ assembled into `quadratic` by its sum plan, as assemble! does at an
# evaluation slot's multipliers and _termSum! at a direction's weights: each
# family's term by its combine rule into its copy of the structure (weight
# one in the sum), each scalar constraint by its weight in the sum, and the
# objective, the plan's first term, with weight one when `objective` (an
# evaluation slot's) and zero otherwise (a workspace's structure, whose first
# term is an empty quadratic). The weights `w` are laid out as the
# multipliers, in the Lagrangian's precision. Returns `quadratic`.
function _assembleInto!(quadratic::Quadratic, plan::SumPlan, copies::Vector,
                        L::Lagrangian{T, RealT}, w::AbstractVector{RealT},
                        objective::Bool)::Quadratic where {T, RealT}
    α = zeros(RealT, 1 + length(L.families))
    α[1] = objective ? one(RealT) : zero(RealT)
    for (f, family) in enumerate(L.families)
        if _isScalar(family)
            α[1 + f] = w[L.offsets[f]+1]
        else
            _familyTerm!(copies[f], L, f, w)
            α[1 + f] = 1
        end
    end
    return weightedSum!(quadratic, α, plan)
end
