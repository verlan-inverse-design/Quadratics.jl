# The types of the constraint families (src/qcqp/families/).

# A collection of underlying constraints that share one structure: the
# representative R (a quadratic on the family's own blocks), the structure's
# data, their number n_f (which sizes the point errors E_f, n_f × (1 + K)),
# the placement of the family's blocks, its label and the columns that
# nothing writes. The data say what the structure is, and the family's
# functions are methods on them (src/qcqp/families/): writing a vector into
# the representative (update!), combining λR + νQ within the structure
# (combine!), the point errors of the underlying constraints (errors!), and
# the cross pairings of the fields with them, the pairings of the moment's
# columns with each, the derivative of the point errors along a motion of
# the moment's factor and the squared norms of the errors' gradients there
# (crossPairings!, pairings!, errorsAlong!, gradientNorms!). A built-in
# structure has a struct of its data, below, and closed forms for all of
# them; a caller's own structure is its functions (`_OwnFunctions`). A
# family's functions are read off it as they were given:
# `family.update!(R, r)`, `family.errors!(E, x, Y)` and so on
# (src/qcqp/families/family.jl, which has the constructors and the
# documentation).
struct ConstraintFamily{Q<:Quadratic, D}
    representative::Q
    data::D
    count::Int                           # n_f
    into::Union{Nothing, Vector{Int}}    # nothing: the Lagrangian's first
    label::Symbol                        # :equality or :inequality
    fixedColumns::Any                    # an entry of sumPlan's fixedColumns
end

# A caller's own structure: the functions as they were given, the last four
# nothing where there is none (the pairings and the derivative then come
# from the polarization of errors!, and the norms from probes). A structure
# without a combine function is a scalar constraint.
struct _OwnFunctions{FU, FC, FE, FP, FQ, FA, FN}
    update!::FU
    combine!::FC
    errors!::FE
    crossPairings!::FP
    pairings!::FQ
    errorsAlong!::FA
    gradientNorms!::FN
end

# One of a family's functions as a value, for a built-in structure: the
# function `name` on the structure's data (`family.update!` and the like;
# `_familyFunction`).
struct _FamilyFunction{name, D}
    data::D
end

# The data of the built-in structures. `adapt` moves them with the
# Lagrangian.

# DiagonalFamily: qᵢ(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) − d₀ᵢ|xᵢ|².
struct _DiagonalData{C, B, D}
    c₀::C
    b₀::B
    d₀::D
end

# ProductFamily: qᵢ(x) = Re[conj(sᵢxᵢ + tᵢ)(aᴴx + α)], i over the rows of
# the written blocks, which are consecutive (`rows`, of the family's
# variable; all of it by default).
struct _ProductData{S, T, A, N<:Number}
    s::S
    t::T
    a::A
    α::N
    rows::UnitRange{Int}
end

# PointwiseFamily: on m blocks of n coordinates each, of any fields, the
# constraints qᵢ = cᵢ + 2Σₖ Re(conj(bₖᵢ)xₖᵢ) − Σₖ dₖᵢ|xₖᵢ|²
# − 2Σ₍ₖ,ₗ₎ Re(conj(xₖᵢ)ξₖₗᵢ xₗᵢ): the data as columns, one per block (B, D)
# or per pair of blocks (Ξ, the pairs on the host, k < l, in the order of
# the representative's couplings). The update writes r into the constant,
# each block's linear part and diagonal (through the representative's rows,
# `layout`) and the couplings' values; the errors read each block's
# coordinates, gathered from the rows where the representative is mixed.
struct _PointwiseData{C, TB, TD, TΞ}
    c::C
    B::TB                         # n × m, complex where any block is
    D::TD                         # n × m, real
    pairs::Vector{Tuple{Int, Int}}
    Ξ::TΞ                         # n × (number of pairs)
    layout::BlockLayout
end

# RuleFamily: on one block, the n pixels of a port rule with r ports, one
# constraint at each pixel, qᵢ = cᵢ + 2Re(conj(bᵢ)xᵢ)
# − Σⱼₗ conj((Lⱼx)ᵢ)Θ[i, j, l](Lₗx)ᵢ: c real, b, Θ Hermitian at each pixel
# (n × r × r, as a PortParameter's blocks), the rule, and G, the Gram of the
# ports' rows at each pixel, G[i, j, l] = (LⱼLₗᴴ)ᵢᵢ (L₁ = I), from which the
# gradient norms are closed forms. The update writes r into the constant,
# the linear part and the rule term's parameter r ∘ Θ; the errors read the
# ports' values of their columns.
struct _RuleData{C, TB, TΘ, TG, R<:RulePart}
    c::C                          # n, real
    b::TB                         # n
    Θ::TΘ                         # n × r × r
    G::TG                         # n × r × r
    rule::R
end

# ScalarConstraint: one constraint q, whose point errors pair q with each
# column; it enters as λR, with no compressed constraint.
struct _ScalarData{Q<:Quadratic}
    q::Q
end

# LiftedFamily: the pairing of two columns of a lift's moment under each
# constraint of a pointwise structure (a PointwiseFamily's data, or a
# DiagonalFamily's as one block: c, and B, D and Ξ as columns, as
# `_PointwiseData` holds them). A column is the point's, (1, x), or a
# variable field's, (wᵀx, y), with the direction w on x; `kind` names the
# pairing: `:point` (the point's column with a field's), `:square` (a
# field's with itself) or `:cross` (two fields'). The family's variable is
# x, every block of it (rows 1:nₓ), then the structure's m blocks of each
# variable field: y, and y′ for `:cross`. `W` holds the directions as
# columns (w, and w′ for `:cross`) and `at` the rows in x of the structure's
# blocks. With `complex`, the complex lift (route 1; developer notes §10,
# "Lifted copies"): the structure on complex blocks, B, Ξ and W complex (c
# and D real), the scalar of a field's column xᴴw, and a copy between two
# different columns complex, its real and imaginary parts two constraints
# (rows 1:n and n+1:2n of the point errors). Every block is then complex,
# nₓ and `at` count coordinates, and the family's vectors are the realified
# rows of its blocks. `rule` is nothing, or for the copies of a RuleFamily
# its data (real), the structure then one block (B = b, D zero, no pairs)
# whose terms through Aᵢ are the rule's: a rule term over the two columns'
# blocks, x's block of the base the last of x's for `:point` (developer
# notes §11, "A rule family and its lifted copies").
struct _LiftedData{C, TB, TD, TΞ, TW, TR}
    kind::Symbol
    c::C                          # n
    B::TB                         # n × m
    D::TD                         # n × m
    pairs::Vector{Tuple{Int, Int}}
    Ξ::TΞ                         # n × (number of pairs)
    W::TW                         # nₓ × 1, or nₓ × 2 for :cross
    at::Vector{UnitRange{Int}}
    nx::Int
    complex::Bool
    rule::TR                      # nothing, or a _RuleData
end
# The data of a rule family's lifted copies, for dispatch.
const _RuleLiftedData = _LiftedData{<:Any, <:Any, <:Any, <:Any, <:Any,
                                    <:_RuleData}

# A family of lifted copies: its data, and where the update writes the
# representative's parts: the factor groups
# whose core carries Σᵢ rᵢcᵢ (`coreGroup`, 0 for none, with the core's
# pattern, so that C = (Σᵢ rᵢcᵢ)·pattern) and those whose first column
# carries r ∘ Bₖ on the rows `written[j][k]` of group `columnGroups[j]`'s
# support; the rows of r ∘ Dₖ in the diagonal (`:square`); and for each
# coupling of the representative, in its order, the column of D or Ξ its
# values are r times (`couplingSources`: (:D, k) or (:Ξ, p); a half of
# them where a term through Aᵢ joins two different columns, `halved`).
# For the complex lift, with ρ = r[1:n] + i·r[n+1:2n] (ρ = r for
# `:square`) and κ = Σᵢ conj(ρᵢ)cᵢ: the core is
# κ·pattern + conj(κ)·conjugatePattern; a written group's first two columns
# hold the real and imaginary parts' columns of ρ ∘ Bₖ, or of
# conj(ρ) ∘ Bₖ where `conjugated[j]`, on the realified rows `written[j][k]`
# (its last two, the direction's, fixed); a coupling's values are ρ times
# its column for `:square` and otherwise conj(ρ) times half of it, the
# source (:Ξ̄, p) conjugating Ξₚ; and the diagonal's rows are realified.
# For a rule family's copies the update also writes the rule term's
# parameter: r ∘ Θ for `:square`, and otherwise r ∘ Θ/2 between the two
# columns' ports (`_writeRuleLifted!`).
# The combine rule follows the same places: the core of group `coreGroup`,
# and the first columns of every other group (one, or two for the complex
# lift); and a rule family's copies' rule term, by combineParameters!.
struct _LiftedCopies{TData<:_LiftedData, TP}
    data::TData
    coreGroup::Int
    pattern::TP
    conjugatePattern::TP
    columnGroups::Vector{Int}
    written::Vector{Vector{UnitRange{Int}}}
    conjugated::Vector{Bool}
    diagonalRows::Vector{UnitRange{Int}}
    couplingSources::Vector{Tuple{Symbol, Int}}
    halved::Bool
end

# DefinitionFamily: qᵢ(x, y) = yᵢ − xᵢ(wᵀx), the definition of the variable
# field y = x(wᵀx) of a lift along the direction w, on x's blocks and their
# copies (rows 1:nₓ and nₓ+1:2nₓ). With `complex`, the complex lift's,
# qᵢ = yᵢ − xᵢ(xᴴw) on complex blocks, whose real and imaginary parts are
# two constraints (rows 1:nₓ and nₓ+1:2nₓ of the point errors).
struct _DefinitionData{TW}
    w::TW                         # nₓ
    complex::Bool
end

# The data of the built-in structures that have a compressed constraint,
# which one combine rule serves (`_combine!`).
const _BuiltInData = Union{_DiagonalData, _ProductData, _PointwiseData,
                           _RuleData, _LiftedCopies, _DefinitionData}

# The built-in structures, as aliases of ConstraintFamily with their data's
# type and the representative's element type T:
# `family isa DiagonalFamily` tests a family's structure,
# `family isa DiagonalFamily{Float32}` its element type too, and
# `DiagonalFamily{T}(…)` builds one in T.
const DiagonalFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_DiagonalData}
const ProductFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_ProductData}
const ScalarConstraint{T} = ConstraintFamily{<:Quadratic{T}, <:_ScalarData}
const PointwiseFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_PointwiseData}
const RuleFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_RuleData}
const LiftedFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_LiftedCopies}
const DefinitionFamily{T} = ConstraintFamily{<:Quadratic{T},
                                             <:_DefinitionData}
