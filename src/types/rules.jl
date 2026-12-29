# The types of the rule parts (src/rules/): rules and their parameters, the
# rule terms of a quadratic and how they meet its other parts, the reference
# rules, and a complex rule realified.

"""
    RulePart

The abstract type of rules: families R(ϑ) of Hermitian operators on one block
x_b of the variable, known only through their own code, entering a quadratic
as −x_bᴴR(ϑ)x_b in addition to its stored parts ([`RuleTerm`](@ref)). A rule
holds what does not change (an operator, its plans and buffers); its
parameter ϑ ([`RuleParameter`](@ref)) holds what the multipliers move, and
lives in the quadratic. Three ways to write one:

- subtype [`OperatorRule`](@ref), for R(ϑ) = w·R₀ + Diagonal(d), and
  implement the product with R₀, [`applyOperator!`](@ref);
- subtype [`PortRule`](@ref), for R(ϑ) = Σⱼₗ Lⱼᴴ Diagonal(ϑⱼₗ) Lₗ per pixel,
  and implement the products with its ports, [`applyPort!`](@ref) and
  [`applyPortAdjoint!`](@ref), and [`portCount`](@ref);
- subtype `RulePart` with a parameter of your own, and implement
  [`applyRule!`](@ref) and the parameter's protocol ([`RuleParameter`](@ref)).

Optional methods make more routes available, each detected by a trait that is
false by default: [`rulePreconditioner`](@ref) (the identity otherwise),
[`ruleFactorization`](@ref) with [`hasRuleFactorization`](@ref), the norm
bounds ([`operatorNormBound`](@ref), [`portNormBound`](@ref)) and
[`ruleWitnesses`](@ref). Run [`checkRule`](@ref) on a new rule first
(developer notes §11).
"""
abstract type RulePart end

"""
    OperatorRule <: RulePart

A rule R(ϑ) = w·R₀ + Diagonal(d) with a fixed Hermitian operator R₀ and the
parameter ϑ = [`DiagonalParameter`](@ref)`(w, d)`. Implement
[`applyOperator!`](@ref)`(Y, rule, X)`, Y = R₀X; optionally
[`operatorNormBound`](@ref) (‖R₀‖₂, estimated otherwise),
[`operatorDiagonal`](@ref) (the diagonal of R₀, which makes the default
preconditioner the Jacobi one), [`rulePreconditioner`](@ref) and
[`ruleFactorization`](@ref).
"""
abstract type OperatorRule <: RulePart end

"""
    PortRule <: RulePart

A rule R(ϑ) = Σⱼₗ Lⱼᴴ Diagonal(ϑⱼₗ) Lₗ over r ports, L₁ = I and Lⱼ (j ≥ 2)
fixed linear maps of the block to itself (the Green function of photonics,
L₂ = G₀), with the per-pixel parameter ϑ = [`PortParameter`](@ref). Every
material and multiplier dependence sits in ϑ and the operator enters only
through the ports, so couplings to the ports' values Lⱼx_b are pointwise
(`PointwiseCoupling(…; ports)`) and eliminate into ϑ. Implement
[`portCount`](@ref)`(rule)`, [`applyPort!`](@ref)`(Y, rule, j, X)` and
[`applyPortAdjoint!`](@ref)`(Y, rule, j, X)` for j ≥ 2; optionally
[`portNormBound`](@ref), [`rulePreconditioner`](@ref) and
[`ruleFactorization`](@ref).
"""
abstract type PortRule <: RulePart end

"""
    RuleParameter

The abstract type of the parameters ϑ of rules ([`RulePart`](@ref)): what
the multipliers move, stored in the quadratic, linear in the rule's operator
R(ϑ). The built-in ones are [`DiagonalParameter`](@ref) and
[`PortParameter`](@ref). A parameter of another kind (a new closure pattern)
implements [`parameterSize`](@ref), [`absorbsPorts`](@ref),
[`absorb!`](@ref) and [`combineParameters!`](@ref), with `copy` and
`Adapt.adapt_structure`, and optionally [`parameterArrays`](@ref), which say
where it lives; its rule implements [`applyRule!`](@ref). A quadratic copies
it in its own element type, and the operations take the device and element
type of their estimates and buffers from the quadratic.
"""
abstract type RuleParameter end

"""
    DiagonalParameter(weight, d)
    DiagonalParameter(d)                  # weight = 1

The parameter of an [`OperatorRule`](@ref): R(ϑ) = weight·R₀ + Diagonal(d),
with the rule's operator R₀, a real weight, and a real vector d over the
rule's block. It is linear, so weighted sums of rule terms that share a rule
combine their parameters, and it absorbs per-pixel updates on port 1 (the
block's own coordinates) into d: the eliminations of couplings to the rule's
input (developer notes §11).
"""
mutable struct DiagonalParameter{RealT<:Real, TD<:AbstractVector{RealT}} <:
               RuleParameter
    weight::RealT
    const d::TD
    # Internal: the fields as given. `DiagonalParameter(weight, d)`
    # (src/rules/interface.jl) checks and copies them.
    function DiagonalParameter{RealT, TD}(weight, d
                                          )::DiagonalParameter{RealT, TD} where
                                          {RealT<:Real,
                                           TD<:AbstractVector{RealT}}
        return new{RealT, TD}(weight, d)
    end
end

"""
    PortParameter(blocks)

The parameter of a [`PortRule`](@ref) with r ports: for each pixel i of the
rule's block a Hermitian r × r block ϑᵢ, `blocks` an m × r × r array with
blocks[i, :, :] = ϑᵢ, so that

    R(ϑ) = Σⱼₗ Lⱼᴴ Diagonal(blocks[:, j, l]) Lₗ,   L₁ = I.

It is linear in the blocks, and absorbs per-pixel updates on any set of its
ports: eliminated couplings to the rule's input and to its outputs Lⱼx
(developer notes §11). The diagonal entries must be real.
"""
struct PortParameter{T<:Number, TA<:AbstractArray{T, 3}} <: RuleParameter
    blocks::TA
    # Internal: the blocks as given. `PortParameter(blocks)`
    # (src/rules/interface.jl) checks and copies them.
    function PortParameter{T, TA}(blocks)::PortParameter{T, TA} where
                                 {T<:Number, TA<:AbstractArray{T, 3}}
        return new{T, TA}(blocks)
    end
end

"""
    ImproperParameter(ϑ, K)
    ImproperParameter(ϑ)                  # no improper part

A rule parameter with an improper part (developer notes §11): the rule's own
parameter ϑ, its proper part, and per pixel i a complex symmetric r × r block
Kᵢ over the rule's r ports, `K` an m × r × r array with K[i, :, :] = Kᵢ
(empty for none), so that the rule's form gains Re Σⱼₗ (Lⱼx)ᵀ Kⱼₗ (Lₗx)
and its operator Σⱼₗ Lⱼᴴ (conj(Kⱼₗ) ∘ conj(Lₗx)), with Kⱼₗ = K[:, j, l] as
a diagonal and L₁ = I: an operator that is real-linear, not complex-linear, and
self-adjoint for the real inner product Re⟨x, y⟩. It arises where the direct
methods eliminate a mixed quadratic's real coordinates into a complex rule
(a real density coupled to the Green function's port; developer notes §3),
and it reaches a rule only if the rule asks for it,
[`hasImproperFactorization`](@ref): its [`ruleFactorization`](@ref) and
[`rulePreconditioner`](@ref) then receive it, as FDFD's augmented system,
realified, can factor it. Fields: `proper` and `K`.
"""
mutable struct ImproperParameter{P, TK<:AbstractArray{<:Complex, 3}} <:
               RuleParameter
    const proper::P
    K::TK
    # Internal: the fields as given, K possibly empty (none written yet).
    # `ImproperParameter(ϑ, K)` (src/rules/realified.jl) checks and copies.
    function ImproperParameter{P, TK}(proper, K)::ImproperParameter{P, TK} where
                                     {P, TK<:AbstractArray{<:Complex, 3}}
        return new{P, TK}(proper, K)
    end
end

"""
    RuleTerm(block, rule, ϑ)
    RuleTerm(blocks, rule, ϑ)                # over variable fields

A rule part of a quadratic: the rule `rule` (a [`RulePart`](@ref)) with its
parameter `ϑ` on block `block`, entering the quadratic as −x_bᴴR(ϑ)x_b in
addition to its stored parts on that block. Give it to [`Quadratic`](@ref) as
`rules` (one term, or a vector of them, no two on one block). The rule is
shared, not copied, by `copy`, weighted sums and placement; the parameter is
the quadratic's own. Terms that a weighted sum puts on one block must share
their rule (the same object, or rules equal by `==`), and their parameters
combine; the reference rules compare their matrices, so that copies made by
moving terms to a device one by one still combine.

Over a range `blocks` of adjacent blocks of one size, a [`PortRule`](@ref)
acts on m + 1 *variable fields* at once (developer notes §11, "The rule over
variable fields"): block f of the range holds field f, x's first, each over
the rule's pixels, and the parameter, a [`PortParameter`](@ref) of order
(m + 1)r per pixel for the rule's r ports, couples them: port j of field f is
its index (f − 1)r + j, and the term enters as −Σ_fg x_fᴴR_fg(ϑ)x_g with

    R_fg(ϑ) = Σⱼₗ Lⱼᴴ Diagonal(ϑ.blocks[:, (f − 1)r + j, (g − 1)r + l]) Lₗ.

Its products apply each port to every field in one call. The field
`blocks` is the range (`b:b` for one block).
"""
struct RuleTerm{R<:RulePart, P}
    blocks::UnitRange{Int}
    rule::R
    ϑ::P
    # Internal: the fields as given; `_resolveRules` checks them against a
    # layout (src/rules/structure.jl).
    function RuleTerm{R, P}(blocks::UnitRange{Int}, rule, ϑ
                            )::RuleTerm{R, P} where {R<:RulePart, P}
        return new{R, P}(blocks, rule, ϑ)
    end
end

RuleTerm(block::Integer, rule::RulePart, ϑ)::RuleTerm =
    RuleTerm(Int(block):Int(block), rule, ϑ)
(RuleTerm(blocks::AbstractUnitRange{<:Integer}, rule::R, ϑ::P
          )::RuleTerm{R, P}) where {R<:RulePart, P} =
    RuleTerm{R, P}(UnitRange{Int}(blocks), rule, ϑ)

"""
    RuleCouplingError(message)

Thrown by the solvers and definite checks when the parts of a quadratic with
rule parts do not compose: a coupling between two rule blocks, a component of
the pointwise part that touches several pixels of a rule or two rules, or a
coupling on a port that the rule's parameter cannot absorb (developer notes
§11). The products, pairings and sums of such a quadratic still work.
"""
struct RuleCouplingError <: Exception
    message::String
end

"""
    RuleUnsupportedError(method, message)

Thrown when a method needs something a rule does not provide: an exact count
from a rule without [`ruleFactorization`](@ref), say, for which
[`DirectEigen`](@ref) and [`InertiaCount`](@ref) need one. The message names
the route that works instead.
"""
struct RuleUnsupportedError <: Exception
    method::String
    message::String
end

# Internal: how the rule parts of a quadratic meet its other parts, worked out
# from the patterns with the quadratic (src/rules/structure.jl). The blocks
# without rules are the package side. `ruleOf[k]` is the rule term on block k
# (0 on the package side). Couplings split into the package's (both sides on
# the package side; the pointwise structure is built from these), the rules'
# (one side on a rule, as (coupling, rule, port, the package side is block k)),
# and those between two rules; for each of the rules' couplings, `indices`
# holds its package side's coordinates in the flat x and its rule side's
# rows, as index sets on the device, and `realFicOf` the realification's row
# of its rule side's rows (1 but for a realified rule, whose pixel is a
# complex coordinate on two rows, the real one, 1, and the imaginary one, 2:
# developer notes §11). For each
# rule: `pixelOf`, the pixel of the rule that each coordinate's package
# component touches (a device vector over the flat x, the sentinel m + 1 where
# none), `touching`, the coordinates of the components that touch each pixel (a
# device m × w index matrix, padded with the sentinel n + 1), `portPairs`, the
# pairs (J, L), J ≤ L, of port rows (a port on one row of the realification;
# the ports themselves for a rule that is not realified) that one component
# touches at one pixel: the entries of ϑ that
# eliminations update, and for a realified rule `properPixels`, where every
# component that touches the pixel is proper (complex, with its pivots paired; a
# device Bool vector over the pixels), nothing otherwise, and `pairedRows`,
# the rows of the flat x whose component is proper (a device Bool vector, or
# nothing for none). `portGroups` holds the rules' couplings on ports j ≥ 2
# grouped by (rule, port), in that order: (rule, port, their positions in
# `ruleCouplings`), which the products read. `problem` is empty when the parts
# compose for the direct methods (developer notes §11), and otherwise says why
# not.
struct _RuleStructure{TI, TM, TB}
    ruleOf::Vector{Int}
    packageCouplings::Vector{Int}
    ruleCouplings::Vector{NTuple{4, Int}}
    indices::Vector{Tuple{_Indices{TI}, _Indices{TI}}}
    realFicOf::Vector{Int}
    pixelOf::Vector{TI}
    touching::Vector{TM}
    portPairs::Vector{Vector{Tuple{Int, Int}}}
    properPixels::Vector{Union{Nothing, TB}}
    pairedRows::Union{Nothing, TB}
    portGroups::Vector{Tuple{Int, Int, Vector{Int}}}
    problem::String
end

# Internal: a rule's norms that no parameter changes (developer notes §11,
# "Norms and preconditioners formed once"): ‖R₀‖ of an operator rule and
# ‖Lⱼ‖ of its ports j ≥ 2 (at j − 1), each the rule's bound or the package's
# estimate from products, `nothing` where not formed. An estimate depends on
# the rule and on the element type and device of its vectors, never on the
# parameter's values, so one formed beside one parameter serves every other
# of the same rule, bit for bit (src/rules/interface.jl). A call's shifted
# systems keep one per rule term (`_RuleBase`), a Lagrangian one per rule.
struct _RuleNorms
    operator::Union{Nothing, Real}
    ports::Vector{Union{Nothing, Real}}
end

"""
    DenseRule(R₀; factorization = true, preconditioner = :spectral)

The reference [`OperatorRule`](@ref): R(ϑ) = w·R₀ + Diagonal(d) for a dense
Hermitian matrix R₀ (on the host or a device), with
[`DiagonalParameter`](@ref)s. It provides the optional methods, so that every
route can be tested against it: the exact norm, the diagonal,
[`ruleFactorization`](@ref) (a dense eigendecomposition on the host for the
solves and a Bunch–Kaufman count for the inertia, both exact to rounding),
which `factorization = false` withholds, and a preconditioner: `:spectral`
(|R(ϑ) − σ|⁻¹ from the eigendecomposition, floored at √ε of its largest
entry: the ideal one), `:diagonal` (the Jacobi one) or `:identity`. For tests
and small examples: it costs O(m³) per factorization.
"""
struct DenseRule{TM<:AbstractMatrix, RealT<:Real} <: OperatorRule
    R₀::TM
    normR₀::RealT
    factorization::Bool
    preconditioner::Symbol
end

"""
    DensePortRule(L₂, L₃, …; factorization = true, preconditioner = :spectral)

The reference [`PortRule`](@ref): ports given as dense square matrices
(L₁ = I implied), with [`PortParameter`](@ref)s, the optional methods as for
[`DenseRule`](@ref): exact port norms, [`ruleFactorization`](@ref) on the
dense R(ϑ) (withheld by `factorization = false`) and the preconditioners
`:spectral`, `:diagonal` and `:identity`. For tests and small examples.
"""
struct DensePortRule{TL<:AbstractMatrix, RealT<:Real} <: PortRule
    ports::Vector{TL}
    norms::Vector{RealT}
    factorization::Bool
    preconditioner::Symbol
end

# Internal: what the reference rules return. A factorization of the dense
# R(ϑ) − σ (on the host: the eigendecomposition for solves, the inertia from
# a Bunch–Kaufman factorization, and the backward error of the
# eigendecomposition), with an array on the rule's device for the results;
# and the preconditioners as the inverses they apply: from an
# eigendecomposition (V |λ|⁻¹ Vᴴ, floored), a diagonal (on the device), or the
# identity.
struct _DenseFactorization{T, RealT, TP}
    vectors::Matrix{T}
    values::Vector{RealT}
    inertia::NTuple{3, Int}
    backwardError::Float64
    like::TP
end

struct _SpectralPreconditioner{T, RealT, TP}
    vectors::Matrix{T}
    inverseValues::Vector{RealT}
    like::TP
end

struct _DiagonalPreconditioner{TV<:AbstractVector}
    inverse::TV
end

struct _IdentityPreconditioner end

# Internal: a complex rule on a complex block of a mixed quadratic, as the
# real rule of the quadratic's realification on the block's 2m interleaved
# rows (src/rules/realified.jl; developer notes §11): its products gather the
# complex coordinates of the rows, apply the rule (with the improper part of an
# ImproperParameter, its parameter there), and write back real and
# imaginary parts; its ports are the rule's, realified, and its norms,
# preconditioner, factorization and witnesses the rule's, through the same
# views. A pixel is a complex coordinate, its two rows the realification's
# rows of the closure (src/rules/structure.jl).
struct _RealifiedRule{R<:RulePart} <: RulePart
    rule::R
end

# Internal: what a realified rule's preconditioner and factorization return,
# the rule's own applied through the complex coordinates of the rows; a
# factorization at a proper parameter counts in complex dimensions, which
# `doubled` converts (R3: a proper piece counts twice), and one at an
# improper parameter (`hasImproperFactorization`) in real dimensions.
struct _RealifiedPreconditioner{M}
    inner::M
end

struct _RealifiedFactorization{F}
    inner::F
    doubled::Bool
end

# Internal: the reference rules' factorization and preconditioners at an
# ImproperParameter (src/rules/reference.jl), from the dense realified
# matrix on the interleaved rows, applied to complex vectors through their
# realified rows: a real-linear solve. `inner` is a _DenseFactorization or a
# _SpectralPreconditioner of the realified matrix; the diagonal one scales
# real and imaginary parts apart.
struct _WidelyLinear{F}
    inner::F
end

struct _WidelyLinearDiagonal{TV<:AbstractVector}
    inverseRe::TV
    inverseIm::TV
end

"""
    RuleReport

What [`checkRule`](@ref) found: `checks`, one named tuple per check
`(name, value, threshold, passed, detail)`, with the measured value against
its threshold (both relative, in the units the check names), and `passed`,
whether every check passed. Printed as a table.
"""
struct RuleReport
    checks::Vector{NamedTuple{(:name, :value, :threshold, :passed, :detail),
                              Tuple{Symbol, Float64, Float64, Bool, String}}}
    passed::Bool
end

# A rule with its factorization withheld, by which checkRule tests the
# MINRES route (src/rules/conformance.jl): the same products, ports,
# preconditioner and bounds, no factorization.
struct _WithoutFactorization{R<:RulePart} <: RulePart
    rule::R
end
