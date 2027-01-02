# The types of the Lagrangian (src/qcqp/lagrangian.jl, src/qcqp/slots.jl,
# src/qcqp/walls.jl): what a caller keeps of a slot's solves, an evaluation
# slot, the Lagrangian, and the dual's certificates.

"""
    SolveSetup()

What a solve of an evaluation slot of a [`Lagrangian`](@ref) builds that the
slot's later operations at the same point can use, kept by the caller: a
slot holds a point, and nothing of how it was solved. `solve!(L, evalSlot;
setup)` makes its setup in the `SolveSetup` it is given, in storage that
the `SolveSetup` owns: a direct method's compression, factorization,
partition and bordered system (each chunk's on the block path), and with
`wall` those of the quadratic with the span eliminated, the span and its
Schur complement, by a direct method or by conjugate gradients; and
without a span what conjugate gradients' solves share, the stiff columns'
coarse system and the preconditioner's set-up, or on the columns'
complement (`ConjugateGradient`'s `complement`) all of theirs. The
operations that reuse a solve then take it by their keyword `setup`:
`solve!(Z, L, evalSlot, G)`, [`definiteCheck!`](@ref) and
[`certificates`](@ref), and the recombinations of the wall sources by
`setups` ([`recombineWallSources!`](@ref)). Such an operation takes the
wall's span that the setup's solve took, unless it names another by `wall`,
and builds nothing again that the setup holds, where the setup serves it:
where the slot is still assembled as it was at that solve, the span is the
same, and the operation's method compresses and factors as the solve's did
(conjugate gradients: the same options, and with a span a tolerance no
tighter). Where
it does not serve, the operation makes what it needs in its workspace. Its
results are those of a fresh setup either way, and only the work differs.

A `SolveSetup` also keeps, across the operations it is given to, the Gram
matrix of the slot's factor groups (from 64 columns, without rule parts,
pointwise couplings or a block plan's chunks), which a later setup, a
direct method's or conjugate gradients', takes where the groups' columns
are bit for bit those it was formed from: an assembly at other
multipliers changes their cores alone. And it keeps, for each group with
columns that others span or nearly do, the basis of its columns that the
methods run on, checked against the group's columns and cores at each point
and made again where it no longer serves them: the results of a point are
then those of a fresh setup to rounding, not bit for bit. For the merged
solve (`DirectSolve`'s `merged`) it keeps the columns' factor with their
basis, and the last point, from which the next starts.

One `SolveSetup` holds one solve's setup, which the next solve it is given
to replaces. A program keeps one beside each point whose solve it reuses
(a dual solve: one for its current point and one for its trial points).
Without one, `solve!(L, evalSlot)` keeps nothing, and each later operation
makes what it needs.
"""
mutable struct SolveSetup
    const workspace::Workspace           # the setup's arrays
    setup::Union{Nothing, _DirectSetup, _ChunkedSetup, _WallSetup, _CGKept,
                 _MergedSetup, _ComplementSetup}
    # The quadratic the setup was made for and the count of its slot's
    # assemblies then (`_EvalSlot`'s `assembly`): the setup serves while
    # both are the slot's (`_keptSetup`, src/qcqp/setups.jl). The slot's
    # solved form, and for a setup that makes none (`_isOfGiven`) the
    # slot's quadratic itself.
    quadratic::Union{Nothing, Quadratic}
    assembly::Int
    # Valid while its copies match the quadratic's groups, whatever happens
    # to the slot in between (`_keptGram!`).
    keptGram::Union{Nothing, _KeptGram}
    # The bases of the slot's factor groups' columns, by the group's number,
    # for the groups where one was folded (`_onColumnBasis`): a mixed slot's
    # in the groups' own fields, and of its realification. Each is checked
    # against its group at every use, and all are dropped with the
    # equalities that they were made beside (`projector`, the Lagrangian's:
    # `_structural`).
    const bases::NTuple{2, Dict{Int, _HeldBasis}}
    projector::Union{Nothing, EqualityProjector}
    # What the merged solve keeps from point to point (`_HeldFactor`): the
    # basis of the groups as one, the columns' factor made of it and the
    # last point, each checked against the slot's quadratic at every use.
    const factor::_HeldFactor
    SolveSetup() = new(Workspace(), nothing, nothing, 0, nothing,
                       (Dict{Int, _HeldBasis}(), Dict{Int, _HeldBasis}()),
                       nothing, _HeldFactor())
end

# One evaluation slot of a Lagrangian: its multipliers (λ, ν), its copies T_f
# of the families' structures (nothing for scalar constraints, which enter by
# their representative), the assembled quadratic, the plan of its sum and the
# block plan of its direct methods (the Lagrangian's slots share one), the
# moment factor [x Ŷ] with Ŷ allocated for K_max sources (replaced when the
# capacity grows, `growWalls!`), the wall direction, the results of its
# last solve and definite check, its definiteness label and its stage; and,
# held to equalities, the
# restricted quadratic of its methods by products, valid while it is
# assembled. It holds a point and nothing of how the point was solved: a
# solve's setup is the caller's (`SolveSetup`). Built and documented in
# src/qcqp/lagrangian.jl.
mutable struct _EvalSlot{RealT<:Real, Q<:Quadratic, V<:AbstractVector,
                         M<:AbstractMatrix}
    # λ family by family, instance by instance (M entries), then ν family by
    # family, store by store (M_ν entries).
    const multipliers::Vector{RealT}
    const copies::Vector{Union{Nothing, Quadratic}}
    const quadratic::Q
    const plan::SumPlan
    const blockPlan::BlockPlan
    const x::V
    Ŷ::M
    # The wall direction found by a check or a solve of this slot at its
    # multipliers as they are, while hasWall: new multipliers drop it (a
    # program remembers it for its next check, `lastWall` of
    # definiteCheck!, src/qcqp/slots.jl).
    const wall::V
    hasWall::Bool
    stationary::Union{Nothing, SolveResult}
    fields::Union{Nothing, SolveResult}
    check::Union{Nothing, EigenResult}
    definiteness::Symbol    # :unverified, :violated, :verified or :singular
    stage::Symbol           # :multipliers, :assembled or :solved
    # Assemblies so far: which quadratic it holds, for a caller's
    # `SolveSetup` to be known as made for it.
    assembly::Int
    solves::Int                          # solves so far: which fields it holds
    # The form of its assembled quadratic on which its solves, checks and
    # setups run (`_solvedForm`, src/solve/interface.jl: its columns' basis
    # and a mixed one's realification), formed at the first use after an
    # assembly and kept until the next (`_structural`,
    # src/qcqp/setups.jl); nothing until then.
    solved::Union{Nothing, Quadratic}
    # The Gram matrix of that form's factor groups, once formed: the setups
    # and checks of this point share it (`_keptGram!`).
    gram::Union{Nothing, _KeptGram}
    # Held to equalities, the restricted quadratic of its assembled
    # quadratic, on which its solves and checks by products run: formed at
    # the first of them after an assembly and kept until the next
    # (`_slotRestricted`, src/qcqp/setups.jl); nothing until then.
    restricted::Union{Nothing, _Restricted}
end

# What a workspace keeps for a sum Q(v) = Σⱼ vⱼqⱼ of the Lagrangian's terms:
# copies of the families' structures and a quadratic of the evaluation
# slots' structure without the objective, into which the sum is assembled.
# The weighted cross Grams of the fields keep one (`_termCrossGrams`,
# src/qcqp/walls.jl), directionQuadratic! another, which it returns, and
# underlyingQuadratic! a third, for the sum over the underlying
# constraints, which it returns.
struct _WorkspaceScratch{Q<:Quadratic}
    copies::Vector{Union{Nothing, Quadratic}}
    quadratic::Q
    plan::SumPlan
end

# The Lagrangian L(λ, ν) = q₀ + Σ_f (Σᵢ λ_{f,i} R_{f,i} + Σⱼ ν_{f,j} Q_{f,j})
# of an objective and constraint families, assembled in evaluation slots at
# several multiplier points. It owns its storage: the objective (with the
# projector of its equalities, formed once), the families' representatives
# (m_f instances R_{f,1}, …, R_{f,m_f} of family f, laid out family by
# family: M = Σ_f m_f of them) and compressed constraints (s_f stores
# Q_{f,1}, …, Q_{f,s_f} of family f, into which its instances fold, laid out
# alike: M_ν = Σ_f s_f of them), shared by the evaluation slots; the wall
# sources; the evaluation slots; and the workspaces the caller asked for,
# each with its scratch for the fields' weighted cross Grams, for
# directionQuadratic! and for underlyingQuadratic!. Constructor and
# documentation: src/qcqp/lagrangian.jl.
mutable struct Lagrangian{T<:Number, RealT<:Real, Q<:Quadratic, S<:_EvalSlot,
                          M<:AbstractMatrix, SM, EM}
    const objective::Q
    # The projector of the objective's equalities, which are every slot's
    # (nothing without any), formed once.
    const projector::Union{Nothing, EqualityProjector}
    const families::Vector{ConstraintFamily}
    const instances::Vector{Int}         # m_f, the representatives of family f
    const offsets::Vector{Int}           # o_f: R_{f,i} and λ_{f,i} at o_f + i
    const representatives::Vector{Quadratic}    # R_{f,i}, M of them
    const written::Vector{Bool}          # λ_{f,i} active: R_{f,i} was given
    const stores::Vector{Int}            # s_f, the compressed constraints of f
    # p_f: Q_{f,j} at p_f + j among the compressed constraints, ν_{f,j} at
    # M + p_f + j among the multipliers.
    const storeOffsets::Vector{Int}
    # Q_{f,j}, M_ν of them; nothing for a scalar constraint's one store.
    const compressed::Vector{Union{Nothing, Quadratic}}
    const folded::Vector{Bool}           # ν_{f,j} active: Q_{f,j} folded into
    const into::Vector{Vector{Int}}      # where each family's blocks go
    # Each rule's norms that no parameter changes, by the rule object
    # (`_RuleNorms`; `_lagrangianRuleNorms`, src/rules/norms.jl).
    const ruleNorms::IdDict{RulePart, _RuleNorms}
    const evalSlots::Vector{S}
    current::Int
    const workspaces::Vector{Workspace}
    const scratch::Vector{Union{Nothing, _WorkspaceScratch}}
    const directionScratch::Vector{Union{Nothing, _WorkspaceScratch}}
    const underlyingScratch::Vector{Union{Nothing, _WorkspaceScratch}}
    # Unit directions, n × K_max; replaced when the capacity grows.
    Ŵ::M
    const μ::Vector{RealT}               # magnitudes of the K active sources
    const solveMethod::SM
    const eigenMethod::EM
    const blockPath::Symbol              # the path asked of its block plan
    # Counts the changes of the sources' directions (added, removed,
    # recombined), so that its barrier model sees changes made without it.
    wallChanges::Int
    barrier::Union{Nothing, BarrierModel}   # the option `barrier`
end

"""
    StaleEvalSlotError(evalSlot, stage, needed, operation)

Thrown by an operation on an evaluation slot of a [`Lagrangian`](@ref) whose
stage is earlier than the one it needs: the slot's quadratic is valid only
once it is assembled at its multipliers (`:assembled`), and its moment factor
only once it is solved (`:solved`). Every change to the multipliers, a
representative or a compressed constraint sends a slot back to
`:multipliers`, and a new wall source sends a solved slot back to
`:assembled`.
"""
struct StaleEvalSlotError <: Exception
    evalSlot::Int
    stage::Symbol
    needed::Symbol
    operation::String
end

"""
    DualCertificates

The certificates of a solved evaluation slot of a [`Lagrangian`](@ref)
([`certificates`](@ref)), in the notation of the developer notes, §1, where
"Rounding and residuals" derives the bounds:

- `dual`: the bound on D(λ) = max q_λ that the slot certifies, `rawDual +
  dualCorrection + dualRounding`: D(λ) = q_λ(x̃) + rᴴA_λ⁻¹r exactly for the
  computed x̃ and its error r = b − A_λx̃, and rᴴA_λ⁻¹r ≤ ‖r‖²/λ_lower, with
  λ_lower the lower end of the slot's last definite check's bracket. `Inf`
  without a positive λ_lower (no definite check, or one that bounds λ_min
  only above), unless r = 0.
- `rawDual`: q_λ(x̃), the stationary value: a lower bound on D(λ), off by
  rᴴA_λ⁻¹r, second order in r; the value a dual program minimizes.
- `dualCorrection`: ‖r‖²/λ_lower, with r computed in the factored form.
- `dualRounding`: `roundingUnits`·ε·`dualScale`, the allowance for the
  rounding of q_λ(x̃) and of the parts it is assembled from.
- `dualScale`: the sum of the magnitudes of the terms of q₀(x̃) and of each
  |λ_{f,i}|R_{f,i}(x̃) and |ν_{f,j}|Q_{f,j}(x̃), so that the rounding of the
  dual's evaluation and assembly is a small multiple of ε·`dualScale`;
  `dualScale/|rawDual|` is the cancellation in the dual.
- `refined`: whether `dualCorrection`, `displacement`, `energy` and
  `energyError` come from the refinement (`certificates(…; refine =
  true)`): the residuals in twice the working precision and one more solve.
- `energy`: the wall-source energy R = Σₖ μₖ² ŵₖᴴA⁻¹ŵₖ, as Σₖ μₖ²
  Re(ŵₖᴴŷₖ), first order in the fields' errors rₖ = ŵₖ − Aŷₖ; refined, each
  source in the form whose bound is the smaller, that one or the
  second-order 2Re(ŵₖᴴŷₖ) − ŷₖᴴAŷₖ, below ŵₖᴴA⁻¹ŵₖ by rₖᴴA⁻¹rₖ.
- `penalizedDual`: D̆ = q_λ(x̃) + R, from the raw dual.
- `shor`: the Shor value P̆ = pair(q₀, x̃, Y), with Y = Ŷ diag(μ).
- `gap`: the gap term λᵀe, the multipliers' inner product with the gradient.
- `gradient`: the gradient of D̆ in the M + M_ν global multipliers, as
  [`gradient!`](@ref) writes it, which the gap term is formed from.
- `pointErrors`: ‖e‖∞, the largest point error of the underlying constraints
  of every family.
- `defect`: |D̆ − P̆ − λᵀe − 2R|, the defect of the identity
  D̆ − P̆ = λᵀe + 2R, zero to the accuracy of the solve: a check for free.
- `displacement`: ‖r‖/λ_lower ≥ ‖x⊛ − x̃‖, how far the computed point can be
  from the stationary point of the slot's quadratic as assembled, not of the
  exact sum of its terms (developer notes §1, "Rounding"); `Inf` as for
  `dual`.
- The next three are computed on request, `certificates(…; errorBounds =
  true)`, and are `nothing` otherwise: they take the fields' residuals and
  a norm bound of every constraint, and no other certificate reads them.
- `fieldDisplacement`: maxₖ μₖ‖rₖ‖/λ_lower ≥ maxₖ ‖yₖ − ỹₖ‖, the same for
  the fields Y = Ŷ diag(μ), with rₖ = ŵₖ − A_λŷₖ (0 without wall sources).
- `gradientError`: a bound on the error of every entry of the gradient
  (`gradient!`) from the displacements: for a constraint q (a representative
  or a fold) on the family's rows, 2(‖b_q‖ + ‖A_q‖‖x̃‖)δ + ‖A_q‖δ² +
  Σₖ (2‖A_q‖‖ỹₖ‖δₖ + ‖A_q‖δₖ²), δ and δₖ the displacements, ‖A_q‖ its
  `normBound` and ‖b_q‖ its `linearTerm`'s norm (bounded part by part);
  first order in the residuals. `Inf` without finite displacements.
- `energyError`: a bound on |R − `energy`|, Σₖ μₖ²‖rₖ‖/λ_lower; refined,
  with rₖ in twice the working precision and ‖rₖ‖²/λ_lower for the sources
  in the second-order form.
- `definiteness`: the slot's label, `:unverified`, `:violated`, `:verified`
  or `:singular`.
- `inCone`: every active inequality multiplier is nonnegative.
- `certified`: the label is `:verified` and the multipliers are in the cone,
  so `dual` bounds the primal (for valid representatives and folds, which
  nothing checks). Otherwise no bound is certified.
- `status`, `residual`, `factorizationError`, `coreRank`: the solve's: the
  first status that is not `:converged` (the stationary point's first), the
  larger residual and factorization error. The fields' status is
  `:recombined` after [`recombineWallSources!`](@ref) (or a barrier model's
  re-centring, truncation or packing), until the next solve: the fields come
  from a recombination, their residual computed afresh.
- `stationary`, `fields`: the two `SolveResult`s (`fields` is `nothing`
  without wall sources); `refinement`: the refinement's solve (`refine =
  true`), or `nothing`; `definiteCheck`: the slot's last `EigenResult`, or
  `nothing`.

The bounds are certified to rounding (CLAUDE.md): λ_lower is the check's
and the residuals are computed in working precision, so near the wall the
floor of `dualCorrection`, the displacements and the error bounds is set by
the residuals' own rounding, not by the solve (developer notes §1).
"""
struct DualCertificates{R<:Real}
    dual::R
    rawDual::R
    dualCorrection::R
    dualRounding::R
    dualScale::R
    refined::Bool
    energy::R
    penalizedDual::R
    shor::R
    gap::R
    gradient::Vector{R}
    pointErrors::R
    defect::R
    displacement::R
    fieldDisplacement::Union{Nothing, R}
    gradientError::Union{Nothing, R}
    energyError::Union{Nothing, R}
    definiteness::Symbol
    inCone::Bool
    certified::Bool
    status::Symbol
    residual::Float64
    factorizationError::Float64
    coreRank::Union{Int, Nothing}
    stationary::SolveResult
    fields::Union{Nothing, SolveResult}
    refinement::Union{Nothing, SolveResult}
    definiteCheck::Union{Nothing, EigenResult}
end
