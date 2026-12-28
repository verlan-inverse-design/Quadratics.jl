# The types of a quadratic (src/quadratic/, src/mixed.jl): factor groups,
# lifted arrays, a diagonal with offsets, the quadratic itself, and the
# structure of one on real and complex blocks at once.

# Internal: marks the inner constructors that take their parts as given: of
# Quadratic, the keyword constructor's arguments by position, and parts that
# are already checked, of its types and its own, with their labels and
# structures (a weighted sum's, src/placement.jl); and of LowRank, parts that
# are already checked and of type T, shared rather than copied (a block
# plan's chunks, src/chunks.jl; a sum's groups).
struct _GivenParts end

# A factored part, −(Uᴴx + β)ᴴ C (Uᴴx + β): the directions U (the rows of the
# support's blocks only), one offset per direction β, the Hermitian core C,
# and the support, a list of blocks (nothing for every block). `hard` marks
# an equality group (`Equalities`): its core is zero, so that it adds
# nothing to the quadratic's value, and its measurements are held at zero,
# Uᴴx + β = 0, by what solves or checks the quadratic (developer notes §2,
# "Equalities"). Constructors and documentation: src/quadratic/factored.jl.
struct LowRank{T<:Number, TU<:AbstractMatrix{T}, TB<:AbstractVector{T},
               TC<:AbstractMatrix{T}}
    U::TU
    β::TB
    C::TC
    support::Union{Nothing, Vector{Int}}
    hard::Bool
    function LowRank{T}(U::AbstractMatrix, β::AbstractVector,
                        C::AbstractMatrix;
                        support = nothing)::LowRank{T} where {T<:Number}
        # Checked and copied as T, on one device
        # (src/quadratic/construct.jl).
        (; U, β, C, support) = _lowRankParts(T, U, β, C, support)
        return new{T, typeof(U), typeof(β), typeof(C)}(U, β, C, support,
                                                       false)
    end
    # Parts that are already checked and of type T, with the mark given: no
    # default, so that code that makes a group from another says what
    # becomes of its mark.
    function LowRank{T}(::_GivenParts, U::AbstractMatrix{T},
                        β::AbstractVector{T}, C::AbstractMatrix{T},
                        support::Union{Nothing, Vector{Int}},
                        hard::Bool)::LowRank{T} where {T<:Number}
        return new{T, typeof(U), typeof(β), typeof(C)}(U, β, C, support,
                                                       hard)
    end
end

"""
    Lifted(top, body)

A lifted (homogeneous) array with m columns f̂ⱼ = (top[j], body[:, j]): `top`
is the length-m row of homogeneous coordinates and `body` the n × m rest. The
evaluation methods accept lifted arrays; a quadratic never stores one. Keeping
the homogeneous row apart means it never has to be indexed out of a GPU
array. See [`lift`](@ref) and [`liftedFactor`](@ref).
"""
struct Lifted{TT<:AbstractVector, TB<:AbstractMatrix}
    top::TT
    body::TB
    function Lifted(top::AbstractVector, body::AbstractMatrix)::Lifted
        # Checked, on one device (src/quadratic/construct.jl).
        (; top, body) = _liftedParts(top, body)
        return new{typeof(top), typeof(body)}(top, body)
    end
end

# One side of an outer product (`LowRank(pairs; …)`), the affine form uᴴxₖ + β
# as (block k, or nothing for all of x; u; β).
const _AffineForm = Tuple{Union{Nothing, Int}, AbstractVector, Number}

# A diagonal part with offsets, −(x − o)ᴴ Diagonal(d) (x − o): the real
# entries d and the offsets o over the flat x (zero outside the support), and
# the support, a list of blocks (nothing for every block). Constructors and
# documentation: src/quadratic/construct.jl.
struct OffsetDiagonal{TD<:AbstractVector{<:Real}, TO<:AbstractVector}
    d::TD
    o::TO
    support::Union{Nothing, Vector{Int}}
end

# A real-valued quadratic of x ∈ 𝔽ⁿ in the maximization convention,
#
#     q(x) = c + 2 Re(bᴴx) − Σ_t (x − o_t)ᴴD_t(x − o_t) − xᴴΞx
#            − (Uᴴx + β)ᴴC(Uᴴx + β),
#
# with its parts stored separately: the constant c; the linear part b, the
# real diagonal D of A and the factored part as factor groups, each `nothing`
# when absent; the diagonal's parts with offsets (`nothing` when every offset
# is zero, so that D is the whole diagonal part; otherwise OffsetDiagonals with
# distinct offsets whose entries sum to D); the block layout, the pointwise
# couplings Ξ between blocks and the rule labels; the structure of the
# pointwise part D + Ξ of the blocks without rules; the rule parts, each
# −x_bᴴR(ϑ)x_b on its block, with the structure of how they meet the other
# parts (`nothing` without rules); and the first block labelled :rule without
# a rule term, which every operation refuses (`nothing` when there is none).
# Constructors and documentation: src/quadratic/construct.jl.
mutable struct Quadratic{T<:Number, RealT<:Real,
                         TB<:Union{Nothing, AbstractVector{T}},
                         TD<:Union{Nothing, Diagonal{RealT}},
                         TL<:Union{Nothing, Vector{<:LowRank}},
                         TX<:Union{Nothing, Vector{<:PointwiseCoupling}},
                         TP,
                         TO<:Union{Nothing, Vector{<:OffsetDiagonal}},
                         TR<:Union{Nothing, Vector{<:RuleTerm}},
                         TS}
    const n::Int
    c::RealT
    const b::TB
    const D::TD
    const lowRank::TL
    const layout::BlockLayout
    const couplings::TX
    const labels::Matrix{Symbol}
    # nothing, or the couplings' PointwiseStructure (for a mixed quadratic
    # its realification's, a _MixedStructure)
    const pointwise::TP
    const offsets::TO     # nothing, or the diagonal's parts (their d sum to D)
    const rules::TR       # nothing, or the rule terms (one per rule block)
    const ruleStructure::TS   # nothing, or their _RuleStructure
    # Fixed with the labels and the rule terms, so found at construction
    # (`_checkRules`, developer notes §2).
    const undefinedRule::Union{Nothing, Tuple{Int, Int}}
    function Quadratic{T}(n::Integer; c::Real = 0, b = nothing, D = nothing,
                          lowRank = nothing, blockSizes = nothing,
                          fields = nothing, couplings = nothing,
                          labels = nothing, rules = nothing,
                          completeSquares::Bool = true
                          )::Quadratic{T} where {T<:Number}
        # The work is the next constructor's, called through an inference
        # barrier, so that it is compiled for the arguments that arrive and
        # never inferred for a caller's: where a caller's T or parts are not
        # known to the compiler, Julia 1.10 took 70 s to infer the type built
        # there, for every such caller (developer notes §9, "Compile time").
        build = Base.inferencebarrier(Quadratic{T})
        return build(_GivenParts(), n, c, b, D, lowRank, blockSizes, fields,
                     couplings, labels, rules, completeSquares)
    end
    function Quadratic{T}(::_GivenParts, n::Integer, c::Real, b, D, lowRank,
                          blockSizes, fields, couplings, labels, rules,
                          completeSquares::Bool, planned = nothing
                          )::Quadratic{T} where {T<:Number}
        RealT = real(T)
        # Checked and copied as T, on one device
        # (src/quadratic/construct.jl), or in
        # their fields for a mixed quadratic (src/mixed.jl). `planned`: a
        # quadratic whose couplings these are, for their structure
        # (`_withCouplingsOf`, src/quadratic/construct.jl).
        (; layout, labels, b, D, offsets, lowRank, couplings, pointwise,
         rules, ruleStructure) = fields === nothing ?
            _quadraticParts(T, n, b, D, lowRank, blockSizes, couplings,
                            labels, rules, planned) :
            _mixedParts(T, n, b, D, lowRank, blockSizes, fields, couplings,
                        labels, rules)
        c = RealT(c)
        # The offsets of an expanded square (src/quadratic/construct.jl).
        if completeSquares && b !== nothing && lowRank !== nothing
            c, b, lowRank = _completeSquares(c, b, lowRank, layout)
        end
        return Quadratic{T}(_GivenParts(), layout, labels, c, b, D, offsets,
                            lowRank, couplings, pointwise, rules,
                            ruleStructure)
    end
    function Quadratic{T}(::_GivenParts, layout::BlockLayout,
                          labels::Matrix{Symbol}, c::Real, b, D, offsets,
                          lowRank, couplings, pointwise, rules, ruleStructure
                          )::Quadratic{T} where {T<:Number}
        RealT = real(T)
        return new{T, RealT, typeof(b), typeof(D), typeof(lowRank),
                   typeof(couplings), typeof(pointwise), typeof(offsets),
                   typeof(rules), typeof(ruleStructure)}(
            _dimension(layout), RealT(c), b, D, lowRank, layout, couplings,
            labels, pointwise, offsets, rules, ruleStructure,
            _firstUndefinedRule(labels, rules))
    end
    # Internal: a quadratic with the layout, labels and the structures of
    # `like` and new values for its parts, which have its structure (`copy`).
    # The structures hold no numbers, so they are shared rather than rebuilt;
    # `adapt` passes them moved to the values' device.
    function Quadratic{T}(like::Quadratic, c::Real, b, D, lowRank, couplings,
                          offsets, rules; pointwise = like.pointwise,
                          ruleStructure = like.ruleStructure
                          )::Quadratic{T} where {T<:Number}
        RealT = real(T)
        return new{T, RealT, typeof(b), typeof(D), typeof(lowRank),
                   typeof(couplings), typeof(pointwise), typeof(offsets),
                   typeof(rules), typeof(ruleStructure)}(
            like.n, RealT(c), b, D, lowRank, like.layout, couplings,
            like.labels, pointwise, offsets, rules, ruleStructure,
            like.undefinedRule)
    end
end

# A quadratic of a complex variable: the same type, with element type
# Complex{RealT}. Constructor and documentation:
# src/quadratic/construct.jl.
const ComplexQuadratic{RealT} = Quadratic{Complex{RealT}, RealT}

# A real coupling of a mixed quadratic's realification, between the rows of
# blocks k < l (a one-to-one map, as a PointwiseCoupling's): its rows and
# columns in the blocks and on the rows layout (index sets on the device of
# the values), where its values come from, the coupling `source` of the
# quadratic and the `part` of its ξ (`_realifiedValues`), and the source's
# ports (a coupling to a rule's port j). Built with the quadratic, as its
# coupling patterns are; src/mixed.jl.
struct _RealifiedCoupling{TG}
    source::Int
    part::Symbol
    k::Int
    l::Int
    rows::Vector{Int}
    cols::Vector{Int}
    globalRows::TG
    globalCols::TG
    ports::Tuple{Int, Int}
end

# The structure of a mixed quadratic's realification with couplings or rule
# parts, held as the quadratic's `pointwise`: the realified couplings'
# patterns; the pointwise structure of the realification's package side
# (nothing without package couplings), its pairs phase-normalized (its
# `phases`, developer notes §5); the plain structure of the package side,
# without phases, for the calls whose diagonal the phases do not fit
# (`_realifiedPointwise`): the same structure where there are no
# phase-normalized pairs, and otherwise built when first needed and kept;
# and the rule structure of the realification (nothing without rule parts),
# whose rules are the realified ones (src/rules/realified.jl). Built with
# the quadratic from its coupling patterns, the supports of its factor
# groups and its rule terms. Holds no numbers; src/mixed.jl.
struct _MixedStructure{TP, TR}
    couplings::Vector{_RealifiedCoupling}
    pointwise::TP
    plain::Base.RefValue{Union{Nothing, TP}}
    rules::TR
end
