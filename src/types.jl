# The types of the package in one place: every struct and abstract type, with
# its fields, and the type aliases they use. How each is built and used is
# documented with its constructors and operations, in the file named in its
# section. Types without a leading underscore are public; the others hold the
# internal state of the algorithms. The sections follow the order in which the
# types build on each other:
#
#   1. Linear algebra backends     src/linalg/
#   2. Workspaces                  src/workspace.jl
#   3. Blocks and couplings        src/blocks.jl
#   4. Rule parts                  src/rules/, src/certificate.jl
#   5. Quadratics                  src/quadratic.jl
#   6. Placement                   src/placement.jl
#   7. The pointwise part          src/pointwise.jl
#   8. Solve and definiteCheck     src/solve/, src/rules/coupled.jl,
#                                  src/rules/iterative.jl, src/rules/davidson.jl
#   9. Constraint families         src/qcqp/families.jl
#  10. The barrier model           src/qcqp/barrierModel.jl
#  11. The Lagrangian              src/qcqp/lagrangian.jl,
#                                  src/qcqp/evalSlots.jl, src/qcqp/walls.jl

# =============================================================================
# 1. Linear algebra backends (src/linalg/)
# =============================================================================

"""
    LinearAlgebraBackend

The implementation that a linear algebra routine runs on: [`FaerBackend`](@ref)
or [`LapackBackend`](@ref) for CPU arrays of machine floats (see
[`setCPUBackend!`](@ref)), [`DeviceBackend`](@ref) for GPU arrays, or
[`JuliaBackend`](@ref). Every routine ([`multiply`](@ref),
[`multiply!`](@ref), [`innerProduct`](@ref), [`solveLU`](@ref),
[`factorLU`](@ref), [`choleskySolve`](@ref), [`isPositiveDefinite`](@ref),
[`hermitianEigen`](@ref), [`hermitianEigenvalues`](@ref),
[`hermitianInertia`](@ref)) picks one with
[`linearAlgebraBackend`](@ref), and also accepts one as its first argument, to
compare pipelines on the same input.
"""
abstract type LinearAlgebraBackend end

"""
    FaerBackend()

faer, called from Rust, for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64: the default for them where its library is built
(`Pkg.build("Quadratics")`, which needs Rust's cargo; developer notes §8).
Arrays and strided views are passed by pointer and strides, without copies,
and faer runs sequentially, so results are reproducible run to run. faer's own
double-double type (`fx128`) is not used: it is broken in faer 0.24.4
(developer notes §8), so double-double runs on [`JuliaBackend`](@ref).
"""
struct FaerBackend <: LinearAlgebraBackend end

"""
    LapackBackend()

Julia's LinearAlgebra for CPU arrays of Float32, Float64, ComplexF32 and
ComplexF64: BLAS for the products and LAPACK for the factorizations (`getrf`,
`potrf`, `syevr`/`heevr`, `sytrf`/`hetrf`) through libblastrampoline, so
OpenBLAS by default and MKL when MKL.jl is loaded, and SuiteSparse's AMD for
the orderings of the sparse factorization. The parallel route to
[`FaerBackend`](@ref), with nothing to build: the default where faer's library
is not built (an install without Rust), and otherwise selected with
[`setCPUBackend!`](@ref) or `QUADRATICS_CPU_BACKEND=lapack`; its results agree
with faer's to rounding. BLAS's thread count is process-wide
(`BLAS.set_num_threads`): with several computations running in Julia threads,
set it to 1.
"""
struct LapackBackend <: LinearAlgebraBackend end

"""
    DeviceBackend()

GPU arrays. Products go through `mul!`, which the GPU packages implement with
the vendor libraries (CUBLAS for CUDA). Factorizations are only needed for
small matrices (the r × r systems of the factored parts), so they are copied
to the host, solved there and copied back.
"""
struct DeviceBackend <: LinearAlgebraBackend end

"""
    JuliaBackend()

Plain Julia loops for any element type: the pipeline of the two
high-precision tiers, `Double64` and `Complex{Double64}` (double-double, about
32 digits, from DoubleFloats.jl) and BigFloat. Products, LU with partial
pivoting, Cholesky, Bunch–Kaufman inertia and the cyclic Jacobi method for
Hermitian eigendecompositions, written independently of faer and of
LinearAlgebra's factorizations as a reference for testing; it also accepts
machine floats, for comparing pipelines.
"""
struct JuliaBackend <: LinearAlgebraBackend end

# The element types that faer and LAPACK take.
const _FaerTypes = Union{Float32, Float64, ComplexF32, ComplexF64}

# Internal: a strided view for faer, its data pointer, shape, strides in
# elements, and conjugation.
struct _FaerView{T}
    pointer::Ptr{T}
    rows::Int
    cols::Int
    rowStride::Int
    colStride::Int
    conjugate::Bool
end

"""
    LUFactorization

The LU factorization with partial pivoting of a square matrix, PA = LU, kept
by [`factorLU`](@ref) for [`solveLU`](@ref) with several right-hand sides:
the backend that made it, the factors in one matrix (U on and above the
diagonal, L's multipliers below it; L's diagonal is one), the row exchanges
in that backend's form, and `info`, zero or the step whose pivot was exactly
zero.
"""
struct LUFactorization{T, B<:LinearAlgebraBackend, P}
    backend::B
    factors::Matrix{T}
    pivots::P
    info::Int
end

# Internal: the factorization PAPᵀ = LBLᴴ of a Hermitian matrix A by
# symmetric pivoting, B block diagonal with 1 × 1 and 2 × 2 blocks, with its
# factors in one form for every backend (`_factorLBLt`,
# src/linalg/backends.jl), for the certificate of its inertia (developer
# notes §6, "Certified counts"): L unit lower triangular (zero above the
# diagonal), B's real diagonal `d` and its subdiagonal `s` (a nonzero s[i]
# marks the 2 × 2 block at (i, i + 1)), the permutation `p`, (PAPᵀ)ᵢⱼ =
# A[p[i], p[j]], and the inertia (i₊, i₋, i₀) of B.
struct _LBLtFactors{T, RealT}
    L::Matrix{T}
    d::Vector{RealT}
    s::Vector{T}
    p::Vector{Int}
    inertia::NTuple{3, Int}
end

# =============================================================================
# 2. Workspaces (src/workspace.jl)
# =============================================================================

# Storage that the solvers reuse across calls instead of allocating arrays of
# size n, kept by role, element type, size and device. Constructor and
# documentation: src/workspace.jl.
struct Workspace
    arrays::Dict{Any, Any}
end

# =============================================================================
# 3. Blocks and couplings (src/blocks.jl)
# =============================================================================

# The marker of BlockLayout's internal constructor from rows.
struct _Rows end

"""
    BlockLayout(sizes; fields = nothing)

The split of x ∈ 𝔽ⁿ into K blocks, x = (x₁, …, x_K): the block sizes nₖ (all
positive) and their offsets oₖ = n₁ + … + nₖ₋₁, so that block k is
`x[oₖ+1 : oₖ+nₖ]`. Held on the host. A quadratic with n = 0 has no blocks.
Use [`blockCount`](@ref), [`blockRange`](@ref) and [`blockView`](@ref) rather
than the fields.

With `fields`, one of `:real` and `:complex` per block, the layout is mixed
(developer notes §3): x lies in V = ⊕ₖ 𝔽ₖ^{nₖ}, and its vectors are real,
each complex block interleaved, the real and imaginary parts of each of its
nₖ coordinates side by side in 2nₖ entries. `sizes` gives the coordinates;
the layout keeps the rows each block occupies in a vector, its realified
size, so that `blockRange(layout, k)` is the range of block k in the real
vectors. [`blockSize`](@ref) gives the coordinates, [`blockField`](@ref) the
field. Without `fields` every block has the field of the quadratic's
element type.
"""
struct BlockLayout
    sizes::Vector{Int}      # rows in a vector: 2nₖ for a complex block of
    offsets::Vector{Int}    # a mixed layout, nₖ otherwise
    fields::Union{Nothing, Vector{Symbol}}
    function BlockLayout(sizes::AbstractVector{<:Integer};
                         fields = nothing)::BlockLayout
        all(>(0), sizes) || throw(ArgumentError(
            "block sizes must be positive; got $(collect(sizes))"))
        fields === nothing &&
            return BlockLayout(_Rows(), collect(Int, sizes), nothing)
        fields = _checkFields(fields, length(sizes))
        rows = [field === :complex ? 2 * Int(n) : Int(n)
                for (n, field) in zip(sizes, fields)]
        return BlockLayout(_Rows(), rows, fields)
    end
    # Internal: from the rows of each block (the realified sizes of a mixed
    # layout), whose fields are checked.
    function BlockLayout(::_Rows, rows::Vector{Int},
                         fields::Union{Nothing, Vector{Symbol}}
                         )::BlockLayout
        offsets = isempty(rows) ? Int[] : vcat(0, cumsum(rows)[1:end-1])
        return new(rows, offsets, fields)
    end
end

"""
    RuleUndefinedError(k, l, operation)

Thrown by every operation on a quadratic with a block (k, l) labelled
`:rule` but no rule term for it: a diagonal label without a
[`RuleTerm`](@ref), or an off-diagonal one outside the blocks of one rule
over variable fields (otherwise a rule lives on one block, and other blocks
couple to its ports). Constructors, accessors, `copy`, `adapt` and `show`
do not throw.
"""
struct RuleUndefinedError <: Exception
    k::Int
    l::Int
    operation::String
end

# Pointwise entries of A between two blocks k < l by a one-to-one index map,
# A[blockRange(k)[rows[i]], blockRange(l)[cols[i]]] = ξ[i], and their
# Hermitian mirror, with the global indices of the gathers once placed in a
# quadratic. `ports` names the port of each side: port 1 is the block's own
# coordinates, and port j ≥ 2 of a block with a port rule is that rule's
# output Lⱼxₗ (src/rules/). Constructors and documentation: src/blocks.jl.
struct PointwiseCoupling{T<:Number, TV<:AbstractVector{T}, TI}
    k::Int
    l::Int
    rows::Vector{Int}
    cols::Vector{Int}
    ξ::TV
    globalRows::TI   # oₖ .+ rows (a range, or on ξ's device); nothing unplaced
    globalCols::TI   # oₗ .+ cols
    ports::Tuple{Int, Int}
end

# Index sets for gathers and scatters (`_indexSet`): a range where the indices
# are contiguous, and otherwise a device vector of type TI.
const _Indices{TI} = Union{UnitRange{Int}, TI}

# =============================================================================
# 4. Rule parts (src/rules/, src/certificate.jl)
# =============================================================================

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

"""
    CertificateReport

What [`filteredCertificate`](@ref) found: `certified`, whether A has no
eigenvalue at or below `below` (zero by default) except with probability at
most `failureProbability` over the random start; the Lanczos `estimate` of
λ_max(h(A)) against the `threshold` growth²/2; the interval
[`lower`, `upper`] of the filter, the level `below`, its `degree`, the
Lanczos `steps` and the `products` with A; and the Rayleigh `quotient` of A
at the top Ritz `vector` of h(A) (negative: a negative eigenvalue, certified
outright).
"""
struct CertificateReport{TV<:AbstractVector}
    certified::Bool
    estimate::Float64
    threshold::Float64
    lower::Float64
    upper::Float64
    below::Float64
    degree::Int
    steps::Int
    products::Int
    failureProbability::Float64
    quotient::Float64
    vector::TV
end

# =============================================================================
# 5. Quadratics (src/quadratic.jl)
# =============================================================================

# Internal: marks the inner constructors that take their parts as given: of
# Quadratic, the keyword constructor's arguments by position, and parts that
# are already checked, of its types and its own, with their labels and
# structures (a weighted sum's, src/placement.jl); and of LowRank, parts that
# are already checked and of type T, shared rather than copied (a block
# plan's chunks, src/blockPlan.jl; a sum's groups).
struct _GivenParts end

# A factored part, −(Uᴴx + β)ᴴ C (Uᴴx + β): the directions U (the rows of the
# support's blocks only), one offset per direction β, the Hermitian core C,
# and the support, a list of blocks (nothing for every block). `hard` marks
# an equality group (`Equalities`): its core is zero, so that it adds
# nothing to the quadratic's value, and its measurements are held at zero,
# Uᴴx + β = 0, by what solves or checks the quadratic (developer notes §2,
# "Equalities"). Constructors and documentation: src/quadratic.jl.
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
        # Checked and copied as T, on one device (src/quadratic.jl).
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
        # Checked, on one device (src/quadratic.jl).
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
# documentation: src/quadratic.jl.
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
# Constructors and documentation: src/quadratic.jl.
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
        # Checked and copied as T, on one device (src/quadratic.jl), or in
        # their fields for a mixed quadratic (src/mixed.jl). `planned`: a
        # quadratic whose couplings these are, for their structure
        # (`_withCouplingsOf`, src/quadratic.jl).
        (; layout, labels, b, D, offsets, lowRank, couplings, pointwise,
         rules, ruleStructure) = fields === nothing ?
            _quadraticParts(T, n, b, D, lowRank, blockSizes, couplings,
                            labels, rules, planned) :
            _mixedParts(T, n, b, D, lowRank, blockSizes, fields, couplings,
                        labels, rules)
        c = RealT(c)
        # The offsets of an expanded square (src/quadratic.jl).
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
# Complex{RealT}. Constructor and documentation: src/quadratic.jl.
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

# =============================================================================
# 6. Placement (src/placement.jl)
# =============================================================================

"""
    PlacedQuadratic

A quadratic placed into a container with more (or reordered) blocks: block k
of `q` becomes block `into[k]`. Made by [`place`](@ref), and turned into a
quadratic of the container by [`weightedSum`](@ref) or [`embed`](@ref).
"""
struct PlacedQuadratic{Q<:Quadratic}
    q::Q
    into::Vector{Int}
end

# Internal: the exact merging of a factor group's fixed columns in a sum
# (src/placement.jl). Stacked column j of member m of the group becomes merged
# column columns[m][j]; merged column k is copied from column sources[k][2] of
# member sources[k][1], so the merged rank is length(sources). The merged core
# is Pᵀ blockdiag(αₜCₜ) P, P the 0/1 map from stacked to merged columns.
struct _ColumnMerge
    columns::Vector{Vector{Int}}
    sources::Vector{Tuple{Int, Int}}
end

# Pairs of row ranges, rows of one stacking against rows of another: the runs
# of blocks that two supports share (`_sharedRuns`, src/blocks.jl), and the
# row copies that re-sort a placed group's row blocks or place a term's
# blocks in a sum (`_placedRows`, `_placedRuns`, src/placement.jl).
const _RangePairs = Vector{Tuple{UnitRange{Int}, UnitRange{Int}}}

# A member of a sum plan's factor group, (term, group, row copies), and a
# coupling pattern, (k, l, rows, cols, ports) (src/placement.jl).
const _GroupMember = Tuple{Int, Int, _RangePairs}
const _CouplingPattern = Tuple{Int, Int, Vector{Int}, Vector{Int},
                               Tuple{Int, Int}}

"""
    SumPlan

The structure of a weighted sum Σₜ αₜqₜ of given terms, worked out once on the
host from the structures of the terms alone, never from the weights or the
values: what [`weightedSum`](@ref) and [`weightedSum!`](@ref) need to form the
sum, and what lets `weightedSum!` check its destination before writing
anything. Made by [`sumPlan`](@ref), which documents it; the methods of
`weightedSum` and `weightedSum!` that take terms make one per call.
"""
struct SumPlan
    layout::BlockLayout          # the container
    terms::Vector{Quadratic}     # the terms' quadratics (placed or not)
    maps::Vector{Vector{Int}}    # where each term's blocks go
    onContainer::Vector{Bool}    # the term is on the container's layout
    hasLinear::Bool
    hasDiagonal::Bool
    # The groups, one per distinct container support in order of first
    # appearance, each with its members in term order; a member's row copies
    # re-sort its row blocks when placement reorders them.
    groups::Vector{Tuple{Vector{Int}, Vector{_GroupMember}}}
    # For each group, how its stacked columns merge (nothing: none do).
    merges::Vector{Union{Nothing, _ColumnMerge}}
    # The coupling patterns in order of first appearance, each with its
    # members (term, coupling, reversed), reversed meaning that placement
    # swapped the blocks, so ξ enters conjugated.
    couplings::Vector{Tuple{_CouplingPattern, Vector{Tuple{Int, Int, Bool}}}}
    # The diagonal's parts with offsets when some term has offsets (empty
    # otherwise, the diagonal then summed whole): one per set of offsets that
    # agree wherever their supports overlap, in order of first appearance,
    # each with its support (container blocks) and members (term, part). The
    # offsets are compared when the plan is built and copied at every sum,
    # like fixed columns, so they must not change in between.
    offsets::Vector{Tuple{Vector{Int}, Vector{Tuple{Int, Int}}}}
    # The rule parts, one per container block that has one (or range of
    # blocks, for a rule over variable fields), in block order: the blocks
    # and the members (term, rule term), which share one rule, so that the
    # sum's parameter is Σₜ αₜϑₜ.
    rules::Vector{Tuple{UnitRange{Int}, Vector{Tuple{Int, Int}}}}
end

# =============================================================================
# 7. The pointwise part (src/pointwise.jl)
# =============================================================================

# Internal: the structure, built with the quadratic from the coupling patterns.

# The pairs: the coordinates of each, first < second, as index sets (ranges
# for the pairs of an identity coupling between two blocks); and for each
# coupling, the entries of ξ that join a pair and the pairs they join (device
# vectors, used once per factorization), to assemble P's off-diagonal entries.
struct _Pairs{TI}
    first::_Indices{TI}
    second::_Indices{TI}
    entries::Vector{Tuple{TI, TI}}
end

# A front of the multifrontal factorization, over local variables numbered in
# (postordered) elimination order: the variables it eliminates (its columns),
# the static structure below them (its rows), its parent front (0 at a root)
# and children, and what it assembles, as positions in its static layout
# [columns; rows]: each child's rows, and the original off-diagonal entries of
# P it owns, (position of the row variable, of the column variable, coupling,
# index into ξ), where P[row, column] = ξ.
struct _Front
    columns::Vector{Int}
    rows::Vector{Int}
    parent::Int
    children::Vector{Int}
    childPositions::Vector{Vector{Int}}
    entries::Vector{NTuple{4, Int}}
end

# The sparse part: the components of three or more coordinates. Local
# variable v is global coordinate `coordinates[v]` (also on the device, for
# gathers and scatters); `component[v]` numbers its component. The fronts are
# listed children first, so each component's are consecutive, and `chunks`
# groups them into runs of whole components, the units that the factorization
# and its maps run in parallel, of `chunkSizes` variables each. `entries`
# lists P's off-diagonal entries by local variables, (row, column, coupling,
# index into ξ), for the certificate.
struct _SparseStructure{TI}
    coordinates::Vector{Int}
    deviceCoordinates::_Indices{TI}
    component::Vector{Int}
    components::Int
    fronts::Vector{_Front}
    chunks::Vector{UnitRange{Int}}
    chunkSizes::Vector{Int}
    entries::Vector{NTuple{4, Int}}
end

# A factor group in the factor basis: T⁻¹E_gU_g lives on the closure of the
# group's support, the blocks that share a component with it. Its rows are
# U_g's rows copied into place, then T⁻¹ on the pairs it touches (which pairs,
# and the rows of their first and second coordinates in the closure's
# stacking) and on the sparse components it touches (their local variables,
# on the host, and their rows in the stacking). `trivial` when it touches no
# coupled coordinate. With phase-normalized pairs (`_Phases`), the phases of
# the coordinates in the pairs it touches (indices into the phases), and the
# rows Re z and Im z of those coordinates in the stacking, which T⁻¹ rotates
# before the pairs (empty without).
struct _GroupClosure{TI}
    support::Vector{Int}
    copies::_RangePairs
    pairColumns::_Indices{TI}
    pairFirstRows::_Indices{TI}
    pairSecondRows::_Indices{TI}
    sparseVariables::Vector{Int}
    sparseRows::_Indices{TI}
    trivial::Bool
    phaseColumns::_Indices{TI}
    phaseReRows::_Indices{TI}
    phaseImRows::_Indices{TI}
end

# The phase-normalized pairs of a mixed quadratic's realification (developer
# notes §5; the plan's §1.5): two coordinates joined by its couplings and by
# nothing else, at least one of them complex. With a and β the realified
# couplings' values from the other coordinate's first row to the rows Re z
# and Im z of the complex coordinate z that takes the phase, the coupling is
# |ξ| = |a − iβ| to Re z' alone, z' = ωz with ω = (a − iβ)/|ξ|: a
# complex–complex pair becomes the real pairs (Re zᵢ, Re zⱼ') and
# (Im zᵢ, Im zⱼ'), z = zⱼ, of one closed form, so that their pivots pair
# bitwise, and a pair of a real r and a complex z the real pair of r and
# Re z', with the free row Im z'. Then P − σ = T D_T Tᴴ with T = ΦᴴQ, Φ the
# phases' rotations of the rows (Re z, Im z) and Q the pairs'. Index sets on
# the device: the rows of each phase's coordinate (`re`, `im`); for each
# coupling of the realification, the entries that hold a and β and the
# phases they go to; the pairs whose coupling is a phase's |ξ|, with those
# phases, and the pair of each phase's row Re z'; and the rows (Re, Im) of
# every complex coordinate of the pairs, on which D must agree for the
# phases to hold (`_realifiedPointwise`). On the host, the rows Re z of the
# complex coordinates in complex–complex pairs, whose pivots the
# factorization pairs: what tells a rule's proper pixels (developer
# notes §11).
struct _Phases{TI}
    re::_Indices{TI}
    im::_Indices{TI}
    a::Vector{Tuple{TI, TI}}
    β::Vector{Tuple{TI, TI}}
    pairColumns::_Indices{TI}
    pairPhases::_Indices{TI}
    rePairs::_Indices{TI}
    checkRe::_Indices{TI}
    checkIm::_Indices{TI}
    paired::Vector{Int}
end

"""
    PointwiseStructure

The structure of the pointwise part P = D + Ξ of a quadratic with couplings
(the field `q.pointwise`; `nothing` without couplings), built with the
quadratic from the coupling patterns and the factor groups' supports:

- the components that the couplings form: pairs, factored in closed form on
  the device, and larger components, factored by a sparse multifrontal LBLᴴ
  on the host, for which it holds the elimination order (approximate minimum
  degree) and the fronts, in chunks of whole components that the
  factorization and its maps work through on Julia's threads;
- for each factor group, its closure: the blocks that share a component with
  its support, where T⁻¹E_gU_g lives;
- in the realification of a mixed quadratic, its phase-normalized pairs
  (`nothing` otherwise): pairs of a real and a complex coordinate, or of two
  complex ones, that a phase of a complex coordinate makes real pairs, so
  that they factor in closed form too.

It holds no numbers. The solvers factor P − σ = T D_T Tᴴ at each shift they
need, as [`PointwiseFactorization`](@ref) describes (developer notes §5).
"""
struct PointwiseStructure{TI}
    largest::Int
    coupled::Int                 # the number of coupled coordinates
    pairs::_Pairs{TI}
    sparse::Union{Nothing, _SparseStructure{TI}}
    closures::Vector{_GroupClosure{TI}}
    phases::Union{Nothing, _Phases{TI}}
end

# How the solvers factor the pointwise part, P − σ = T D_T Tᴴ: the pivot
# threshold u of the sparse factorization. Constructor and documentation:
# src/pointwise.jl.
struct PointwiseFactorization
    pivotThreshold::Float64
    function PointwiseFactorization(pivotThreshold::Real
                                    )::PointwiseFactorization
        0 < pivotThreshold <= 1 || throw(ArgumentError(
            "pivotThreshold must be in (0, 1]; got $pivotThreshold"))
        return new(pivotThreshold)
    end
end

# Internal: the factorization of P − σ at one shift.

# The eigendecompositions of all pairs, as device vectors along the pairs: the
# eigenvalues of P on each (unshifted), the rotations (cs, sn, φ), the phases
# ω of phase-normalized pairs (a device vector along the phases, `_Phases`;
# nothing without), and the largest backward error.
struct _PairEigen{TR, TV, TW}
    μ₁::TR
    μ₂::TR
    cs::TR
    sn::TR
    φ::TV
    ω::TW
    backwardError::Float64
end

# What the factorization of P − σ computes once per call, for every shift it
# is needed at (`_pairEigen`, src/pointwise.jl): the pairs'
# eigendecompositions (nothing without pairs), and the sparse part's inputs
# on the host (nothing without a sparse part): D on its coordinates, and the
# couplings' values, those that do not reach it left empty on a device.
struct _PointwiseOnce{TP, TD, TX}
    pairs::TP
    sparseD::TD
    sparseξ::TX
end

# The factorization of the sparse part, T = L·blockdiag(Q) over the local
# variables, chunk by chunk, and D_T on all the local variables. The chunks
# share no variable, so each is factored and applied on its own, on Julia's
# threads, with the arithmetic of each row the same for any number of threads.
#
# In a chunk, L is stored by columns in elimination order, flat, so that one
# loop over it applies it: column j eliminates the variable pivots[j], and its
# multipliers below the unit diagonal are L[k] for rows rows[k],
# k in start[j]:start[j+1]-1. The fronts' explicit zeros are left out (adding
# a zero changes no nonzero entry). Then the eigenvectors of the chunk's
# diagonalized pivot blocks: the 2 × 2 pivots as (v₁, v₂, Q₁₁, Q₂₁, Q₁₂, Q₂₂),
# and the blocks left at roots as (variables, Q).
struct _SparseChunk{T}
    pivots::Vector{Int}
    start::Vector{Int}
    rows::Vector{Int}
    L::Vector{T}
    rotations::Vector{Tuple{Int, Int, T, T, T, T}}
    blocks::Vector{Tuple{Vector{Int}, Matrix{T}}}
end

struct _SparseFactor{T, RealT}
    chunks::Vector{_SparseChunk{T}}
    d::Vector{RealT}
end

# P − σ = T D_T Tᴴ over the flat x: D_T as a device vector `d` (d − σ on
# uncoupled coordinates), the pairs' eigendecompositions (shift-invariant, so
# reused for every σ of a call), the sparse part's factorization at σ (on the
# host), and the backward error.
struct _PointwiseFactor{TV, TP, TS}
    d::TV
    pairs::TP
    sparse::TS
    backwardError::Float64
end

# =============================================================================
# 8. Block plans (src/blockPlan.jl)
# =============================================================================

# The lens of a chunk of a mixed quadratic's block plan, which is the plan of
# its realification (src/blockPlan.jl, developer notes §6, "Mixed chunks"):
# the pointwise structure of the chunk's realified couplings with their
# phase-normalized pairs (`phased`; nothing where the chunk has none), and
# for a proper chunk (complex blocks, complex groups and couplings) the
# template of the complex quadratic whose realification it is (`complex`;
# nothing for any other chunk), with the rows Re and Im of the chunk's
# coordinates among the whole quadratic's (device index sets; nothing for a
# chunk that is not proper); and `twins`, the places among the chunk's
# couplings of the realified couplings of its complex–complex couplings,
# each (reRe, twist) pair named by its first. Each call takes them where the
# values have the realified form exactly (`_chunkQuadratic`).
struct _ChunkLens
    phased::Union{Nothing, PointwiseStructure}
    complex::Union{Nothing, Quadratic}
    reRows::Any
    imRows::Any
    twins::Vector{Int}
end

# A chunk of a block plan: its blocks (sorted), the factor groups and
# couplings that lie on them (indices into the quadratic's), an estimate of
# its work (`_chunkWork`) and its path (:whole or :blocks); for the block
# path, the template of its quadratic (the chunk's layout, labels and
# pointwise structure, which the quadratic of the chunk at each call shares)
# and its rows in the flat x, as a device index set; and for a chunk of a
# mixed quadratic's plan with phase-normalized pairs or proper, its lens
# (nothing otherwise; src/blockPlan.jl).
struct _PlanChunk
    blocks::Vector{Int}
    groups::Vector{Int}
    couplings::Vector{Int}
    work::Float64
    path::Symbol
    template::Union{Nothing, Quadratic}
    rows::Any
    lens::Union{Nothing, _ChunkLens}
end

"""
    BlockPlan

How the direct methods split a quadratic's structure into chunks, worked out
once on the host from the structure alone (the blocks, the factor groups'
supports, the couplings' patterns and the rule blocks), never from values:
the sharing graph of the factor groups, the chunks it falls into and the
path each chunk takes. Made by [`blockPlan`](@ref), which documents it, and
passed to [`solve`](@ref), [`solve!`](@ref) and [`definiteCheck`](@ref) as
`plan`; a call without one makes one (developer notes §6, "Block plans").
"""
struct BlockPlan
    layout::BlockLayout
    # Each factor group's support and its closure, the blocks it reaches in
    # the factor basis of the pointwise part (the support itself without
    # couplings).
    supports::Vector{Vector{Int}}
    closures::Vector{Vector{Int}}
    # The pairs (g, h), g ≤ h, of groups whose closures share a block: the
    # nonzero blocks of the groups' Gram matrices, sorted.
    pairs::Vector{Tuple{Int, Int}}
    # The chunks: the connected components of the sharing graph (blocks
    # joined by a group's closure or a coupling, the blocks of neither in one
    # chunk of their own), or one chunk of every block for the path :whole;
    # and the runs of chunks, consecutive and of about equal work, that run
    # as concurrent tasks.
    chunks::Vector{_PlanChunk}
    runs::Vector{UnitRange{Int}}
    # The border: the factor groups set aside before the chunks were formed
    # (sorted; none without a border), and the blocks that no chunk holds,
    # those that neither a group outside the border nor a coupling joins,
    # which the border's system takes (developer notes §6, "The border").
    border::Vector{Int}
    loose::Vector{Int}
end

# =============================================================================
# 9. Solve and definiteCheck (src/solve/, src/rules/)
# =============================================================================

"""
    SolveMethod

How [`solve`](@ref) applies A⁻¹: [`DirectSolve`](@ref) or
[`ConjugateGradient`](@ref).
"""
abstract type SolveMethod end

# The default of the direct methods' `ruleSchurLimit` (src/solve/methods.jl):
# the largest order of the dense Schur complement on the package coordinates
# that keep a rule's reduced parameter proper (developer notes §11).
const _RULE_SCHUR_LIMIT = 2048

# The options of the direct solve. Constructor, defaults and documentation:
# src/solve/methods.jl.
struct DirectSolve <: SolveMethod
    smallDiagonal::Float64
    coreTolerance::Float64
    singularTolerance::Float64
    refinementSteps::Int
    pointwise::PointwiseFactorization
    statusCounts::Bool
    # With a rule part that has no factorization: the relative tolerance and
    # the iterations of the preconditioned MINRES solves of its block, and
    # the steps of refinement around them (src/rules/iterative.jl).
    ruleTolerance::Float64
    ruleIterations::Int
    ruleRefinementSteps::Int
    # With a rule that factors proper parameters only: the most package
    # coordinates that join the small set to keep its reduced parameter
    # proper (src/rules/coupled.jl).
    ruleSchurLimit::Int
    # The small set's pivot test (src/solve/bordered.jl, `_partition`): i
    # joins S also when |dᵢ − σ| < smallPivot·aᵢ; 0 turns it off.
    smallPivot::Float64
    function DirectSolve(smallDiagonal::Real, coreTolerance::Real,
                         singularTolerance::Real, refinementSteps::Integer,
                         pointwise::PointwiseFactorization,
                         statusCounts::Bool = true,
                         ruleTolerance::Real = sqrt(eps(Float64)),
                         ruleIterations::Integer = 1000,
                         ruleRefinementSteps::Integer = 10,
                         ruleSchurLimit::Integer = _RULE_SCHUR_LIMIT,
                         smallPivot::Real = 0.0)::DirectSolve
        _checkNonnegative(; smallDiagonal, coreTolerance, singularTolerance,
                          refinementSteps, ruleTolerance, ruleIterations,
                          ruleRefinementSteps, ruleSchurLimit, smallPivot)
        return new(smallDiagonal, coreTolerance, singularTolerance,
                   refinementSteps, pointwise, statusCounts, ruleTolerance,
                   ruleIterations, ruleRefinementSteps, ruleSchurLimit,
                   smallPivot)
    end
end

# The options of conjugate gradients. Constructor, defaults and
# documentation: src/solve/methods.jl.
struct ConjugateGradient <: SolveMethod
    tolerance::Float64
    maxIterations::Int
    curvatureTolerance::Float64
    preconditioner::Symbol
    pointwise::PointwiseFactorization
    stiffness::Float64
    coreTolerance::Float64
    # The factored part's columns that the preconditioner keeps beside the
    # pointwise part (src/solve/iterative.jl, `_columnsPreconditioner`):
    # :none, :positive, :stiff, or how many.
    preconditionerColumns::Union{Symbol, Int}
    function ConjugateGradient(tolerance::Real, maxIterations::Integer,
                               curvatureTolerance::Real,
                               preconditioner::Symbol,
                               pointwise::PointwiseFactorization,
                               stiffness::Real, coreTolerance::Real,
                               preconditionerColumns::Union{Symbol,
                                                            Integer} = :none
                               )::ConjugateGradient
        _checkNonnegative(; tolerance, maxIterations, curvatureTolerance,
                          stiffness, coreTolerance)
        _checkPreconditioner(preconditioner; auto = true)
        _checkPreconditionerColumns(preconditionerColumns)
        return new(tolerance, maxIterations, curvatureTolerance,
                   preconditioner, pointwise, stiffness, coreTolerance,
                   preconditionerColumns)
    end
end

"""
    SolveResult

The result of [`solve`](@ref) and [`solve!`](@ref), with its certificates:

- `x`: x⊛, or A⁻¹W for `solve(q, W)` (the shape of W).
- `status`: `:converged`; `:unsettled` (direct: the terms of x cancel, and
  refining it did not settle it, `details` below); `:notConcave` (direct: A
  has an eigenvalue below −singularTolerance·d_max, so x is a stationary
  point but not a maximizer);
  `:singular` (direct: an eigenvalue within singularTolerance·d_max of zero,
  or a breakdown, x then NaN; conjugate gradients: a right-hand side that is
  not finite, x then NaN); `:negativeCurvature` (a curvature below zero
  beyond the products' rounding), `:unresolvedCurvature` (one zero to their
  rounding, which proves nothing) or `:maxIterations` (conjugate gradients).
- `residual`: the largest over columns of ‖e‖/(‖A‖‖x‖ + ‖rhs‖), the normwise
  backward error of the error e = rhs − Ax, computed from the parts of q (the
  factored form for x⊛), with ‖A‖ = `normBound(q)`.
- `iterations`: refinement steps (direct, those in twice the working
  precision among them) or iterations (conjugate gradients).
- `products`: products of A with a single vector, the cost measure of the
  iterative methods (the direct methods count their residuals).
- `direction`: the unit direction of negative curvature (`:negativeCurvature`
  only), otherwise `nothing`.
- `negativeCount`: the number of negative eigenvalues of A (direct only),
  otherwise `nothing`.
- `factorizationError`: with couplings, the largest backward error of the
  factorizations P − σ = T D_T Tᴴ the method used; 0 when it used none.
- `coreRank`: the numerical rank of the factored part, the number of core
  values the direct method kept (resolved to coreTolerance in their own
  components, after the columns that add nothing to A left, an equality's
  columns among those kept); `nothing` for the iterative methods.
- `equalityError`: for a quadratic held to equalities
  ([`Equalities`](@ref)), the largest of |Fᴴx + φ| over the equalities (of
  |Fᴴy| for the fields `solve(q, W)`), the equalities' own error, on
  columns brought to one by powers of two where the factor groups' lengths
  lie far apart (developer notes §6, "The range by powers of two"); 0
  without equalities.
- `reformations`: how many of the direct method's counts were taken again in
  the extended precision, where the working precision's certificate of the
  inertia failed: of a bordered system of order at most 200, which is formed
  again (developer notes §6, "B formed again"; at such an order a failed
  certificate flags that something may be going wrong), or beside a block
  plan's border. 0 for the iterative methods.
- `details`: what a method reports of its own work beside these fields, a
  NamedTuple, empty for most. The direct method reports `refinement` where
  the terms of a solution cancelled, or a stiff core, of negative sign or
  of a weight of 1/ε against the rest, may keep them from showing it, or its
  residual stayed above 16ε, so that it was refined in twice the working
  precision (`refinementSteps`, [`DirectSolve`](@ref)): the
  `cancellation`, the largest over the columns
  of the terms' size over that of what holds x, about what the solution
  would have lost to them in units of ε; the `rounds` taken; and the
  `outcome` of the columns that were refined, `:settled` where they are
  as right as the working precision is where nothing cancels (to about ε, or
  εd/λ along a direction that A holds by λ, less than its diagonal part's d),
  `:extended` where they were solved whole in the extended type instead, to
  the same, and `:unsettled` where neither was had: x is then as near as the
  rounds brought it, and may be off by far more than `residual` says, and
  the status is `:unsettled` where it would be `:converged`.
  Conjugate gradients report it for a solve in single
  precision that they made in double (`:extended`), its terms cancelling or
  its stiff columns beyond what single precision holds, and the
  stiff columns they held (`stiffColumns`), the columns of the factored part
  in their preconditioner (`preconditionerColumns`), the wall's span
  (`wall`), and `preconditioner = :refused` where the preconditioner could
  not be held to a quadratic's equalities ([`ConjugateGradient`](@ref)).

With equalities the solve is the one on S = {x : Fᴴx + φ = 0}: `x` is the
maximizer over S (for `solve(q, W)`, the fields Z(ZᴴAZ)⁻¹ZᴴW with Z a
basis of S's directions), `residual` is that of the error projected onto
S's directions, P(rhs − Ax), and `negativeCount` counts the negative
eigenvalues of A restricted to them.
"""
struct SolveResult{TX, TD}
    x::TX
    status::Symbol
    residual::Float64
    iterations::Int
    products::Int
    direction::TD
    negativeCount::Union{Int, Nothing}
    factorizationError::Float64
    coreRank::Union{Int, Nothing}
    equalityError::Float64
    reformations::Int
    details::NamedTuple
end

"""
    EigenMethod

How [`definiteCheck`](@ref) checks the definiteness of A: by its minimum
eigenpair, with [`DirectEigen`](@ref), the ground truth, or
[`PreconditionedLanczos`](@ref), which only multiplies by A; or by inertia
counts alone, with [`InertiaCount`](@ref), which gives no eigenpair.
"""
abstract type EigenMethod end

# The options of the direct eigenvalue method. Constructor, defaults and
# documentation: src/solve/methods.jl.
struct DirectEigen <: EigenMethod
    tolerance::Float64
    maxBisections::Int
    inverseIterations::Int
    smallDiagonal::Float64
    coreTolerance::Float64
    pointwise::PointwiseFactorization
    ruleSchurLimit::Int                 # as DirectSolve's
    smallPivot::Float64                 # as DirectSolve's
    function DirectEigen(tolerance::Real, maxBisections::Integer,
                         inverseIterations::Integer, smallDiagonal::Real,
                         coreTolerance::Real,
                         pointwise::PointwiseFactorization,
                         ruleSchurLimit::Integer = _RULE_SCHUR_LIMIT,
                         smallPivot::Real = 0.0)::DirectEigen
        _checkNonnegative(; tolerance, maxBisections, inverseIterations,
                          smallDiagonal, coreTolerance, ruleSchurLimit,
                          smallPivot)
        return new(tolerance, maxBisections, inverseIterations,
                   smallDiagonal, coreTolerance, pointwise, ruleSchurLimit,
                   smallPivot)
    end
end

# The options of preconditioned Lanczos. Constructor, defaults and
# documentation: src/solve/methods.jl.
struct PreconditionedLanczos <: EigenMethod
    blockSize::Int
    tolerance::Float64
    krylovDimension::Int
    maxIterations::Int
    innerTolerance::Float64
    preconditioner::Symbol
    smallDiagonal::Float64
    pointwise::PointwiseFactorization
    signCounts::Bool
    singularTolerance::Float64
    smallPivot::Float64                 # as DirectSolve's, for signCounts
    function PreconditionedLanczos(blockSize::Integer, tolerance::Real,
                                   krylovDimension::Integer,
                                   maxIterations::Integer,
                                   innerTolerance::Real,
                                   preconditioner::Symbol,
                                   smallDiagonal::Real,
                                   pointwise::PointwiseFactorization,
                                   signCounts::Bool, singularTolerance::Real,
                                   smallPivot::Real = 0.0
                                   )::PreconditionedLanczos
        blockSize >= 1 || throw(ArgumentError("blockSize must be at least 1"))
        krylovDimension >= 2 * blockSize || throw(ArgumentError(
            "krylovDimension must be at least 2·blockSize = " *
            "$(2 * blockSize)"))
        _checkNonnegative(; tolerance, maxIterations, innerTolerance,
                          smallDiagonal, singularTolerance, smallPivot)
        _checkPreconditioner(preconditioner)
        return new(blockSize, tolerance, krylovDimension, maxIterations,
                   innerTolerance, preconditioner, smallDiagonal, pointwise,
                   signCounts, singularTolerance, smallPivot)
    end
end

# The options of the split certificate (developer notes §7): a cluster of
# directions at the bottom of the spectrum, lifted out of the way, and the
# remainder bounded by a Lanczos run on the lifted operator. Constructor,
# defaults and documentation: src/splitCertificate.jl.
struct SplitLanczos <: EigenMethod
    lanczos::PreconditionedLanczos
    clusterRatio::Float64
    augmentations::Int
    tightness::Float64
    roundingUnits::Float64
    lanczosFirst::Bool
    function SplitLanczos(lanczos::PreconditionedLanczos, clusterRatio::Real,
                          augmentations::Integer, tightness::Real,
                          roundingUnits::Real,
                          lanczosFirst::Bool = false)::SplitLanczos
        clusterRatio >= 1 || throw(ArgumentError(
            "clusterRatio must be at least 1; got $clusterRatio"))
        0 <= tightness < 1 || throw(ArgumentError(
            "tightness must lie in [0, 1); got $tightness"))
        augmentations >= 0 && roundingUnits >= 0 || throw(ArgumentError(
            "augmentations and roundingUnits must be nonnegative"))
        return new(lanczos, clusterRatio, augmentations, tightness,
                   roundingUnits, lanczosFirst)
    end
end

# The split certificate carried from a nearby operator (developer notes §7,
# "The carried split"): the cluster Q (n × k₀ on the device, k₀ ≥ 1;
# `nothing` where there is no certificate to carry) and the complement's
# bound γ of the certificate carried, a bound on how far the operator has
# moved down since, and the options of the carry, with the split made
# afresh where the carry certifies nothing. Constructor, defaults and
# documentation: src/splitCertificate.jl.
struct CarriedSplit{TQ, RealT <: Real} <: EigenMethod
    fresh::SplitLanczos
    Q::TQ
    γ::RealT
    moved::RealT
    share::Float64
    foldLoss::Float64
    function CarriedSplit(fresh::SplitLanczos, Q, γ::Real, moved::Real,
                          share::Real, foldLoss::Real)::CarriedSplit
        Q === nothing || Q isa AbstractMatrix || throw(ArgumentError(
            "the carried cluster must be a matrix or nothing"))
        moved >= 0 || throw(ArgumentError(
            "moved, a bound on a decrease, must be nonnegative; got $moved"))
        0 < share <= 1 || throw(ArgumentError(
            "share must lie in (0, 1]; got $share"))
        0 <= foldLoss < 1 || throw(ArgumentError(
            "foldLoss must lie in [0, 1); got $foldLoss"))
        γ, moved = promote(γ, moved)
        return new{typeof(Q), typeof(γ)}(fresh, Q, γ, moved, share, foldLoss)
    end
end

# The definite check on the wall's complement (developer notes §7, "The
# check on the wall's complement"): A held to the complement of the span a
# caller names (`wall`) and checked by `inner`, a method that holds
# equalities by products, the span corrected by `solver`'s solves on that
# complement (none: the span as it is), and the bound on λ_min from both.
# Constructor, defaults and documentation: src/wallComplement.jl.
struct WallComplement{M <: EigenMethod} <: EigenMethod
    inner::M
    solver::Union{Nothing, ConjugateGradient}
    roundingUnits::Float64
    function WallComplement(inner::EigenMethod,
                            solver::Union{Nothing, ConjugateGradient},
                            roundingUnits::Real)::WallComplement
        inner isa Union{PreconditionedLanczos, SplitLanczos} ||
            throw(ArgumentError(
                "WallComplement: the inner check is a PreconditionedLanczos " *
                "or a SplitLanczos; got $(nameof(typeof(inner)))"))
        roundingUnits >= 0 || throw(ArgumentError(
            "roundingUnits must be nonnegative; got $roundingUnits"))
        return new{typeof(inner)}(inner, solver, roundingUnits)
    end
end

# The options of the two-path Davidson method, for quadratics with rule parts
# (rules known by their products and preconditioners). Constructor, defaults
# and documentation: src/rules/davidson.jl.
struct TwoPathDavidson <: EigenMethod
    tolerance::Float64
    maxIterations::Int
    blockSize::Int
    basisSize::Int
    restartSize::Int
    paths::Symbol
    couplingCorrection::Bool
    # The root of the Rayleigh functional: Newton's resolution, its steps (with
    # the bisection's) and its steps with the package's bottom eigenvector
    # deflated; near the pole, the package's bisection tolerance for the
    # lower bound on λ_min(Q) Newton starts from, and its margin below it.
    newtonTolerance::Float64
    newtonSteps::Int
    deflatedNewtonSteps::Int
    packageTolerance::Float64
    poleMargin::Float64
    # The weight ‖u_x‖² of a converged Ritz vector's rule rows at or below
    # which it is the package's own, and the rule side is verified before
    # the method stops (negative: never); and the fraction of its margin
    # above zero to which the verification resolves its pair (0: to the
    # tolerance).
    ownWeight::Float64
    marginResolution::Float64
    smallDiagonal::Float64
    coreTolerance::Float64
    pointwise::PointwiseFactorization
    # Rayleigh–Ritz over the complex span of the basis where every rule
    # block is complex (plan R7: J without copies).
    complexSpan::Bool
    smallPivot::Float64                 # as DirectSolve's
    function TwoPathDavidson(tolerance::Real, maxIterations::Integer,
                             blockSize::Integer, basisSize::Integer,
                             restartSize::Integer, paths::Symbol,
                             couplingCorrection::Bool,
                             newtonTolerance::Real, newtonSteps::Integer,
                             deflatedNewtonSteps::Integer,
                             packageTolerance::Real, poleMargin::Real,
                             ownWeight::Real, marginResolution::Real,
                             smallDiagonal::Real, coreTolerance::Real,
                             pointwise::PointwiseFactorization,
                             complexSpan::Bool = true,
                             smallPivot::Real = 0.0)::TwoPathDavidson
        _checkNonnegative(; tolerance, maxIterations, newtonTolerance,
                          newtonSteps, deflatedNewtonSteps, packageTolerance,
                          poleMargin, smallDiagonal, coreTolerance,
                          smallPivot)
        blockSize >= 1 || throw(ArgumentError("blockSize must be at least 1"))
        1 <= restartSize < basisSize || throw(ArgumentError(
            "need 1 ≤ restartSize < basisSize; got $restartSize and " *
            "$basisSize"))
        basisSize >= blockSize + 2 || throw(ArgumentError(
            "basisSize must be at least blockSize + 2"))
        paths in (:both, :reduced, :blockwise) || throw(ArgumentError(
            "paths must be :both, :reduced or :blockwise; got :$paths"))
        isnan(ownWeight) && throw(ArgumentError("ownWeight is NaN"))
        0 <= marginResolution < 1 || throw(ArgumentError(
            "need 0 ≤ marginResolution < 1; got $marginResolution"))
        return new(tolerance, maxIterations, blockSize, basisSize,
                   restartSize, paths, couplingCorrection, newtonTolerance,
                   newtonSteps, deflatedNewtonSteps, packageTolerance,
                   poleMargin, ownWeight, marginResolution, smallDiagonal,
                   coreTolerance, pointwise, complexSpan, smallPivot)
    end
end

# The search space of TwoPathDavidson under its complex span (developer notes
# §11, "J without copies"): the real span of P and iP on the rule side, for
# primaries P with orthonormal complex columns on its coordinates (PᴴP = I,
# so that the realified [P iP] is orthonormal), of real dimension twice
# theirs. Its products with A are kept for P alone: AP, the rule rows of
# A·embed(P) on the coordinates (complex), and CP, its package rows; of the
# copies iP only CiP, the package rows of A·embed(iP), since their rule rows
# are i·AP + Δ, with Δ nothing where the stored parts commute with i on the
# rule side, and otherwise the product of their commutator,
# S(iP) − iS(P) (complex). Built and used in src/rules/davidson.jl.
struct _ComplexSpan{TP <: AbstractMatrix, TC <: AbstractMatrix,
                    TΔ <: Union{Nothing, AbstractMatrix}}
    P::TP
    AP::TP
    CP::TC
    CiP::TC
    Δ::TΔ
end

# The filtered certificate as the certifying stage of CertifiedDavidson: the
# filter's interval from the search's λ (ℓ = fraction·λ, to normBound) and
# the level it certifies below (belowFraction·ℓ). Constructor, defaults and
# documentation: src/rules/certified.jl.
struct FilteredCertificate
    fraction::Float64
    belowFraction::Float64
    failureProbability::Float64
    growth::Float64
    function FilteredCertificate(fraction::Real, belowFraction::Real,
                                 failureProbability::Real,
                                 growth::Real)::FilteredCertificate
        0 < fraction <= 1 || throw(ArgumentError(
            "fraction must lie in (0, 1]; got $fraction"))
        0 <= belowFraction < 1 || throw(ArgumentError(
            "belowFraction must lie in [0, 1); got $belowFraction"))
        0 < failureProbability < 1 || throw(ArgumentError(
            "failureProbability must lie in (0, 1)"))
        growth > 1 || throw(ArgumentError("growth must exceed 1"))
        return new(fraction, belowFraction, failureProbability, growth)
    end
end

# The definite check certified both ways from products: a search for λ_min
# from above (a Davidson method), then a certificate of the lower bound from
# its vector. Constructor, defaults and documentation:
# src/rules/certified.jl.
struct CertifiedDavidson{S<:EigenMethod,
                         C<:Union{EigenMethod, FilteredCertificate}} <:
       EigenMethod
    search::S
    certificate::C
end

# The options of the shift-and-invert Davidson method: Davidson on full
# vectors, its directions from inexact solves with A − σ through the coupled
# system of the direct methods. Constructor, defaults and documentation:
# src/rules/shiftInvert.jl.
struct ShiftInvertDavidson <: EigenMethod
    tolerance::Float64
    maxIterations::Int
    blockSize::Int
    basisSize::Int
    restartSize::Int
    # MINRES on a rule block without a factorization: the expansions' solves
    # (m iterations, or fewer at innerTolerance) and the border's at each
    # shift.
    innerIterations::Int
    innerTolerance::Float64
    borderIterations::Int
    borderTolerance::Float64
    # The shift policy: σ = θ₁ − margin, margin = gapFraction·(θ₂ − θ₁)
    # once the lowest Ritz pair is resolved (‖r‖ ≤ resolution·(θ₂ − θ₁)) and
    # ‖r‖ before, floored at minimumMargin·max(|θ₁|, d_max); a new shift once
    # the estimated contraction |θ₁ − σ|/(θ₂ − σ) exceeds reshift.
    gapFraction::Float64
    resolution::Float64
    reshift::Float64
    minimumMargin::Float64
    smallDiagonal::Float64
    coreTolerance::Float64
    pointwise::PointwiseFactorization
    # The method that starts it, its vector the start of the basis (nothing:
    # a cold start).
    startMethod::Union{Nothing, EigenMethod}
    ruleSchurLimit::Int                 # as DirectSolve's
    smallPivot::Float64                 # as DirectSolve's
    function ShiftInvertDavidson(tolerance::Real, maxIterations::Integer,
                                 blockSize::Integer, basisSize::Integer,
                                 restartSize::Integer,
                                 innerIterations::Integer,
                                 innerTolerance::Real,
                                 borderIterations::Integer,
                                 borderTolerance::Real, gapFraction::Real,
                                 resolution::Real, reshift::Real,
                                 minimumMargin::Real,
                                 smallDiagonal::Real, coreTolerance::Real,
                                 pointwise::PointwiseFactorization,
                                 startMethod::Union{Nothing, EigenMethod},
                                 ruleSchurLimit::Integer = _RULE_SCHUR_LIMIT,
                                 smallPivot::Real = 0.0
                                 )::ShiftInvertDavidson
        _checkNonnegative(; tolerance, maxIterations, innerTolerance,
                          borderTolerance, resolution, reshift,
                          minimumMargin, smallDiagonal, coreTolerance,
                          ruleSchurLimit, smallPivot)
        blockSize >= 1 || throw(ArgumentError("blockSize must be at least 1"))
        innerIterations >= 1 && borderIterations >= 1 || throw(ArgumentError(
            "innerIterations and borderIterations must be at least 1"))
        1 <= restartSize < basisSize || throw(ArgumentError(
            "need 1 ≤ restartSize < basisSize; got $restartSize and " *
            "$basisSize"))
        basisSize >= blockSize + 1 || throw(ArgumentError(
            "basisSize must be at least blockSize + 1"))
        gapFraction > 0 || throw(ArgumentError(
            "gapFraction must be positive; got $gapFraction"))
        return new(tolerance, maxIterations, blockSize, basisSize,
                   restartSize, innerIterations, innerTolerance,
                   borderIterations, borderTolerance, gapFraction,
                   resolution, reshift, minimumMargin, smallDiagonal,
                   coreTolerance, pointwise, startMethod, ruleSchurLimit,
                   smallPivot)
    end
end

# Internal: the work of one call of ShiftInvertDavidson, for its `products`
# and `details` (src/rules/shiftInvert.jl).
mutable struct _ShiftInvertCost
    products::Int
    shifts::Int
    factorizations::Int
    counts::Int
    innerIterations::Int
    borderIterations::Int
    ruleProducts::Int
    portProducts::Int
    startIterations::Int
    startProducts::Int
    _ShiftInvertCost() = new(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
end

# The options of the definite check by inertia counts alone. Constructor,
# defaults and documentation: src/solve/methods.jl.
struct InertiaCount <: EigenMethod
    singularTolerance::Float64
    smallDiagonal::Float64
    coreTolerance::Float64
    pointwise::PointwiseFactorization
    ruleSchurLimit::Int                 # as DirectSolve's
    smallPivot::Float64                 # as DirectSolve's
    above::Float64                      # what λ_min is to reach
    function InertiaCount(singularTolerance::Real, smallDiagonal::Real,
                          coreTolerance::Real,
                          pointwise::PointwiseFactorization,
                          ruleSchurLimit::Integer = _RULE_SCHUR_LIMIT,
                          smallPivot::Real = 0.0,
                          above::Real = 0.0)::InertiaCount
        _checkNonnegative(; singularTolerance, smallDiagonal, coreTolerance,
                          ruleSchurLimit, smallPivot, above)
        return new(singularTolerance, smallDiagonal, coreTolerance, pointwise,
                   ruleSchurLimit, smallPivot, above)
    end
end

"""
    EigenResult

The result of [`definiteCheck`](@ref) and [`definiteCheck!`](@ref), with its
certificates:

- `λ`: the minimum eigenvalue of A (direct: the midpoint of the bisection
  bracket; iterative: the Rayleigh quotient of `w`); `nothing` for
  [`InertiaCount`](@ref).
- `w`: a unit eigenvector, the wall direction; `nothing` for `InertiaCount`.
- `residual`: ‖Aw − λw‖/‖A‖, so some eigenvalue lies within ‖Aw − λw‖ of λ;
  that it is the minimum one is certified by inertia counts for the direct
  method and by the confirmed fixed point of the shift for preconditioned
  Lanczos. `NaN` for `InertiaCount`.
- `status`: `:converged`; `:stagnated` (preconditioned Lanczos: the shift is a
  confirmed fixed point, but ‖Aw − λw‖ stayed above the tolerance, which is
  below what the products resolve); or `:maxIterations`. For `InertiaCount`,
  the classification: `:definite`, `:singular` or `:notConcave`.
- `iterations`: counts of bisection, accelerated or not (direct), shift
  updates (preconditioned Lanczos), outer iterations (the Davidson
  methods), or counts (`InertiaCount`).
- `products`: products of A with a single vector; for
  `ShiftInvertDavidson` also the products with a rule block (one per column)
  of its MINRES solves and of the error checks of its rule solves.
- `negativeCount`: the number of negative eigenvalues of A (the direct
  methods; `InertiaCount`: those below −singularTolerance·d_max; the
  Lanczos checks where the structured counts decide their sign,
  `signCounts`), otherwise `nothing`, as where the count is not certified
  (`DirectEigen`: unless the bracket lies at or above 0; developer notes
  §6, "Certified counts").
- `factorizationError` and `coreRank`: as in [`SolveResult`](@ref).
- `bracket`: `(lower, upper)`, the bounds on λ_min that the method certifies,
  ±Inf where it certifies none. `DirectEigen`: the bisection bracket, count 0
  at `lower` and at least 1 at `upper`, each count certified against the
  rounding of its factorization (developer notes §6, "Certified counts"), so
  lower ≤ λ_min < upper to the rounding of the bordered systems' formation;
  around shifts whose counts cannot be certified, the bracket is wider than
  the tolerance (λ itself, twice, without a factored part; λ ∓ its
  rounding without a diagonal, read off a small eigenproblem).
  `PreconditionedLanczos`: below, the shift of the confirming run, under
  which it found no eigenvalue, or the converged shift less the rounding of
  that run's Ritz values where that is lower (developer notes §7; −Inf
  without a confirmed fixed point); above, λ, a Rayleigh quotient.
  `SplitLanczos` and `CarriedSplit`: (ℓ, λ), the split's bound and the
  bottom Ritz value. `TwoPathDavidson`: (−Inf, λ). `InertiaCount`:
  ±singularTolerance·d_max, as its counts place λ_min, the upper one its
  option `above` where that is more.
  `ShiftInvertDavidson`: above, λ; below, the count that closed it when
  every rule has a factorization (or there are none), −Inf otherwise.
  `CertifiedDavidson`: above, the lower of its stages' λ; below, the better
  of their lower ends (the certificate's, where it ran: the split's, or the
  filtered certificate's λ/4, which holds except with its failure
  probability). `WallComplement` with the wall's span: (μ, λ), the bound
  from the complement's check and the span's Schur complement, and the
  lower of the span's Ritz value and the complement's upper end (−Inf
  below where the complement's check certifies A indefinite).
- `details`: a method's counts of its own work, which certify nothing (an
  empty NamedTuple for most methods), and the split certificates' split,
  `details.split`, by which [`certificates`](@ref) bounds the dual's
  correction ([`SplitLanczos`](@ref)). `ShiftInvertDavidson`: `shifts`,
  `factorizations`, `counts`, `innerIterations`, `borderIterations`,
  `ruleProducts`, `portProducts`, `startIterations` and `startProducts`,
  and its start's `ruleVector` where the start verified the rule side.
  `TwoPathDavidson`, where it verified the rule side under a vector of the
  other blocks alone: `verificationSteps`, `ruleMargin` and `ruleVector`,
  the verification's vector (a start for the next point's check beside the
  eigenvector: `ruleVector` and `lastWall` of a slot's `definiteCheck!`).
  `CertifiedDavidson`: its search's details, `searchProducts`, the
  certificate's result or report as `certificate` (`nothing` where the
  search's λ decided), a split certificate's `split`, and
  `failureProbability`, the probability that the lower end is wrong (0 but
  where the filtered certificate certified). `WallComplement`:
  `wallComplement`, the span's rank, the complement's bracket (`ℓB`, `θB`),
  the span's Ritz value `θV`, the solves' status, residual, iterations and
  products, the complement check's products and vector, and `fallback`.
- `reformations`: as in [`SolveResult`](@ref), for the counts of the direct
  methods (`DirectEigen`, `InertiaCount`) and of `ShiftInvertDavidson`; 0
  for the others.
"""
struct EigenResult{TR, TW, TB}
    λ::TR
    w::TW
    residual::Float64
    status::Symbol
    iterations::Int
    products::Int
    negativeCount::Union{Int, Nothing}
    factorizationError::Float64
    coreRank::Union{Int, Nothing}
    bracket::Tuple{TB, TB}
    details::NamedTuple
    reformations::Int
end

"""
    EqualityProjector

The projector onto the directions of S, {v : Fᴴv = 0}, of a quadratic held
to equalities ([`Equalities`](@ref)): P = I − F G⁻¹ Fᴴ with the Gram matrix
G = FᴴF of the equalities' columns, formed and factored once, on the host.
[`equalityProjector`](@ref) makes one and [`ontoEqualities!`](@ref) applies
it. Its fields: the equality groups as the quadratic holds them (`groups`,
on its `layout`), each group's columns in their stacking (`columns`),
`gram` with its `factorization`, and the equalities' offsets φ in the same
stacking (`offsets`), on the host. It holds the equalities as they were
when it was made.
"""
struct EqualityProjector{TG, TM<:AbstractMatrix, TF, TO<:AbstractVector}
    layout::BlockLayout
    groups::Vector{TG}
    columns::Vector{UnitRange{Int}}
    gram::TM
    factorization::TF
    offsets::TO
end

# Internal: a quadratic held to equalities as the iterative methods take it
# (src/solve/restricted.jl): the restricted quadratic, an ordinary one whose
# operator is A on S's directions and σ on the equalities' span; the
# projector onto the directions; σ; normBound of the quadratic itself, the
# scale of the certificates taken back to it; the products with the
# pointwise part that forming it took (one per equality); for a
# preconditioner held to the directions (`_HeldPreconditioner`), the
# equalities' columns F on every row (n × m, on the quadratic's device)
# with G⁻¹ = (FᴴF)⁻¹ (on the host); and the quadratic it was formed from,
# whose parts a preconditioner made for it without its equalities reads
# (`_columnsPreconditioner`). A Lagrangian's evaluation slot keeps the one
# of its assembled quadratic (`_EvalSlot`).
struct _Restricted{TQ<:Quadratic, TP<:EqualityProjector, RealT<:Real,
                   TF<:AbstractMatrix, TG<:AbstractMatrix, TO<:Quadratic}
    quadratic::TQ
    projector::TP
    σ::RealT
    normA::RealT
    products::Int
    F::TF
    gramInverse::TG
    source::TO
end

# Internal: the direct methods' compressed structure and bordered systems.

# A factor group with its core compressed to an invertible diagonal,
# U ← UQ₊ and β ← Q₊ᴴβ (the compression, src/solve/compression.jl).
struct _CompressedGroup{TU, TB}
    support::Vector{Int}
    U::TU                    # the rows of the support × p_g
    β::TB                    # p_g
    columns::UnitRange{Int}  # the group's columns in the stacked core Λ
end

struct _Compressed{RealT, TD, TP, TG, TL, TGU, TR}
    layout::BlockLayout
    d::TD                    # n, real
    prototype::TP            # n × 0, on the device, of the factored eltype
    groups::Vector{TG}       # the groups that keep columns
    # The pairs (g, h), g ≤ h, of those groups whose supports may share a
    # block (sorted): every pair that does, from the block plan's pairs.
    pairs::Vector{Tuple{Int, Int}}
    Λ::TL                    # p, real, on the device
    Λhost::Vector{RealT}     # the same, on the host
    # The Gram matrix of the stacked U₊, p × p on the host, from which
    # DirectEigen's bracket takes ‖U₊‖₂² (`_normU²`); nothing where it is not
    # formed (the per-shift compressions, `_compress`'s `bracket`).
    gram₊::TGU
    normA::RealT             # normBound(q)
    dMax::RealT              # max|dᵢ| = ‖D‖, or ‖U|C|Uᴴ‖ for D = 0 (§6)
    # Σ_g E_gU_gρ_g, the linear part of the columns the compression removed,
    # n, on the device and in the groups' basis; nothing when none.
    remainder::TR
end

# The split of the coordinates into the small set S, |dᵢ − center| ≤
# threshold or failing the pivot test (`_smallPivots`; with rule parts also
# the rows that keep a rule's reduced parameter proper,
# src/rules/coupled.jl), and the rest S̄, with what the
# bordered systems need of S on the host. One partition serves every shift σ
# with |dᵢ − σ| bounded away from zero on S̄.
struct _Partition{TM, TS, T, RealT}
    small::TM                # the mask of S
    S::TS                    # the indices of S
    US::Matrix{T}            # U_S, on the host
    dS::Vector{RealT}        # d_S, on the host
end

# The pieces a bordered matrix is formed from, for its count: what bounds
# the rounding of its formation (src/solve/bordered.jl; developer notes §6,
# "The bordered matrix's formation"). Before its equilibration the matrix is
#
#     [ D_S − σ   U_S ]
#     [ U_Sᴴ      −G  ] − Σ (LᴴR + RᴴL)/2,
#
# G = Λ⁻¹ + U_restᴴ(D_rest − σ)⁻¹U_rest, from the compressed structure's d,
# groups and Λ, with S the coordinates that `small` marks and `rest` those
# eliminated through the diagonal, the others (of those that `loose` marks,
# for a border), and each product term (L, R, columns) of a coupled system's
# rule blocks (W, Z) taken off B at `columns`, L and R as the working
# precision formed them. `workspace` holds the bound's scratch arrays.
struct _Formation{TC, TM, TL, RealT}
    compressed::TC
    σ::RealT
    small::TM                # the device mask of S
    loose::TL                # a border's loose coordinates, or nothing
    S::Vector{Int}           # the indices of S, on the host
    dS::Vector{RealT}        # d_S, on the host
    # The most rounded terms and runs of shared blocks in a sum of the
    # weighted Gram (`_weightedGram`).
    terms::Int
    products::Vector{Any}
    workspace::Workspace
end

# The bordered system of A − σI: the coordinates of S stay in the system and
# those of S̄ are eliminated through the diagonal (src/solve/bordered.jl).
struct _BorderedSystem{TI, TS, TB, RealT, TF}
    # 1/(dᵢ − σ) on S̄, 0 on S (nothing when only counting); workspace
    # storage, valid until the next system for solving is built.
    inverseDiagonal::TI
    S::TS                    # indices of S
    B::TB                    # the equilibrated matrix, on the host
    equilibration::Vector{RealT}
    negativeRest::Int        # #{i ∈ S̄: dᵢ < σ}
    formation::TF            # B's pieces (`_Formation`)
    # B's LU factorization, made by the first solve with the system and kept
    # for the others (`_smallSolve`); nothing until then.
    factorization::Base.RefValue{Union{Nothing, LUFactorization}}
end

# A count of A's eigenvalues below a shift, from the inertia of a bordered
# system (src/solve/bordered.jl; developer notes §6, "Certified counts"):
# `value`, the count from its factorization, and bounds `low` ≤ the count ≤
# `high` that hold for the bordered matrix of the stored pieces (`_Formation`;
# as stored, without them), both `value` where its inertia is certified;
# `reformed`, how many of the bordered matrices behind it were formed again
# in the extended precision where the working precision's certificate
# failed ("The revision: B formed again").
struct _Count
    value::Int
    low::Int
    high::Int
    reformed::Int
end

# The bracket of λ_min that a bisection on counts builds (src/solve/direct.jl):
# lo, below which a certified count found no eigenvalue, hi, below which one
# found at least one, and the shifts between them whose counts were not
# certified (developer notes §6, "Certified counts"). In the quadratic's
# real type: an abstract one would leave the callers' results abstract, and
# the inference of a dual loop above them took minutes.
mutable struct _CountBracket{RealT<:Real}
    lo::RealT
    hi::RealT
    uncertain::Vector{RealT}
end

# The shifted systems A − σ of one call of a direct method, with what does not
# depend on the shift computed once (src/solve/direct.jl).
struct _ShiftedSystems{Q, M, P, G, F, RealT, RS}
    q::Q
    method::M
    workspace::Workspace
    pairs::P             # P − σ's inputs for every shift (`_pairEigen`:
                         # the pairs' eigendecompositions and the sparse
                         # part's host values), or nothing
    onPairs::G           # each group's rows rotated on the pairs, or nothing
    fixed::F             # (factor, compressed) for every shift, or nothing
    normA::RealT         # normBound(q)
    scale::RealT         # the row-sum bound on ‖D + Ξ‖ (with couplings)
    dMax::RealT          # the diagonal scale d_max of the tolerances
    # The largest backward error so far, and the core eigenvalues kept (the
    # same at every shift).
    factorizationError::Base.RefValue{Float64}
    coreRank::Base.RefValue{Int}
    rules::RS            # nothing, or the _RuleBase of q's rule parts
    # The block plan: the pairs of groups that may share rows, which the
    # compressions take (src/blockPlan.jl).
    plan::BlockPlan
    # The counts so far whose bordered systems were formed again in the
    # extended precision (`_Count`'s `reformed`).
    reformations::Base.RefValue{Int}
end

# Internal: what the coupled direct methods share at every shift of one call
# with rule parts (src/rules/coupled.jl): the rule blocks' rows and their mask
# on the device; the couplings to the rules as vectors over the flat x, one
# column per (rule, port) that receives couplings, gⱼ = Σᵢ Ξ[(j, i), :]ᴴ
# (columns of `couplingColumns`, their (rule, port) in `columnOf`); the
# rule blocks' rows of D (nothing without D); the package side's
# factorization and compression when they hold at every shift (no couplings
# among package blocks, or pairs only: (factor or nothing, compressed));
# each rule term's norms that no parameter changes (`_RuleNorms`), for its
# norm at every shift's reduced parameter; and the package coordinates that
# join the small set where a method's `ruleSchurLimit` allows it
# (`_forcedRows`): nothing where no rule needs them, and otherwise
# (; rows, count, rules), the device mask of the rows, their number, and the
# rules whose reduced parameters they keep proper.
struct _RuleBase{TM, TG, TD, TF}
    rows::Vector{UnitRange{Int}}
    mask::TM
    couplingColumns::TG
    columnOf::Vector{Tuple{Int, Int}}
    diagonals::TD
    fixedPackage::TF
    norms::Vector{_RuleNorms}
    forced::Union{Nothing, NamedTuple}
end

# Internal: one rule block in a coupled bordered system at a shift: the rule
# term's index and rows, its rule, the reduced parameter ϑ_eff (its parameter
# with the block's rows of D and the Schur updates of the eliminated package
# coordinates absorbed), the rule's factorization of R(ϑ_eff) − σ, the border
# W (m × (|S| + p): the couplings to the small set, then the factor groups'
# rows reduced by the elimination) and Z = (R(ϑ_eff) − σ)⁻¹W, the columns of
# the coupling vectors that are this rule's, with their ports, and the rule's
# index maps from the structure (`touching`, `pixelOf`).
struct _RuleBlockSystem{R, P, F, TW, TK, TI}
    index::Int
    rows::UnitRange{Int}
    rule::R
    ϑ::P
    factorization::F
    W::TW
    Z::TW
    columns::Vector{Int}
    ports::Vector{Int}
    touching::TK
    pixelOf::TI
end

# Internal: the bordered system of A − σ with rule parts (src/rules/coupled.jl):
# the package side's bordered system B₀ (its inverse diagonal on S̄ and its
# count of negative pivots there) and partition, the rule blocks, the
# coupling vectors in the factor basis padded with a zero row (vⱼ = T⁻¹gⱼ,
# (n + 1) × columns, for the gathers through the sentinel n + 1), the coupled
# matrix B = B₀ − Σᵣ WᵣᴴZᵣ equilibrated, Σᵣ i₋(R(ϑ_eff) − σ), the number
# of pivots the rules' factorizations perturbed (a count is certified only
# when it is 0), and B's LU factorization once a solve has made it, as for
# a _BorderedSystem.
struct _CoupledSystem{BS<:_BorderedSystem, PS<:_Partition, TR, TV, TB, RealT}
    package::BS
    partition::PS
    rules::Vector{TR}
    vectors::TV
    B::TB
    equilibration::Vector{RealT}
    negativeRules::Int
    perturbed::Int
    counted::Bool        # every rule block factored (not solved by MINRES)
    factorization::Base.RefValue{Union{Nothing, LUFactorization}}
end

# Internal: R(ϑ) − σ solved by preconditioned MINRES to a relative tolerance,
# in place of a rule's factorization in the coupled systems
# (src/rules/iterative.jl): it solves (`ldiv!`) but does not count. It keeps
# the most iterations a solve took and whether every solve met the tolerance,
# and for the cost measures the iterations summed over its solves and the
# products with R(ϑ) they took (one per column per iteration). Its solves
# keep their buffers, and a port rule's products their temporaries, in
# `workspace` (one solve at a time).
struct _KrylovRuleSolve{R, P, M, RealT}
    rule::R
    ϑ::P
    σ::RealT
    preconditioner::M
    tolerance::Float64
    maxIterations::Int
    iterations::Base.RefValue{Int}
    converged::Base.RefValue{Bool}
    iterationSum::Base.RefValue{Int}
    products::Base.RefValue{Int}
    workspace::Workspace
end

# What every right-hand side of a direct solve shares, at σ = 0
# (src/solve/direct.jl): the shifted systems, the factorization of the
# pointwise part (nothing without couplings) and the compression in its factor
# basis, the partition into S and S̄ and the bordered system, with the count of
# negative eigenvalues and the status from the counts. The solve of a
# Lagrangian's evaluation slot leaves its setup with the caller
# (`SolveSetup`) for the slot's solves of a caller's right-hand sides and
# its definite checks (src/qcqp/evalSlots.jl).
struct _DirectSetup{SS<:_ShiftedSystems, F, C<:_Compressed, P<:_Partition,
                    B}
    systems::SS
    factor::F
    compressed::C
    partition::P
    system::B            # a _BorderedSystem, or with rules a _CoupledSystem
    negativeCount::Union{Nothing, Int}
    status::Symbol
end

# The border of a block plan at one call (src/blockPlan.jl): the border
# groups compressed (a `_Compressed` over the whole layout, whose diagonal is
# the quadratic's), and for each chunk the compressed border groups that
# reach it, their columns in the border's stacked core Λ_b and their rows on
# the chunk's coordinates (n_c × r_c on the device, nothing where none
# reaches it); the mask of the loose coordinates on the device.
struct _Border{C, TM}
    compressed::C
    groups::Vector{Vector{Int}}
    columns::Vector{Vector{Int}}
    rows::Vector{Any}
    loose::TM
end

# The composition of the chunks and the border at a shift σ
# (src/blockPlan.jl): each chunk's structure at σ, (factor, compressed,
# system) as `_shifted` and `_solvingSystem` give them, and its rows of the
# border solved through it, X_c = (A_c − σ)⁻¹Ũ_{b,c} (nothing where no border
# group reaches it); the border's own bordered system over the loose
# coordinates of its small set and the border's core, with the chunks' Schur
# complements Ũ_{b,c}ᴴX_c taken off its core block; and the number of A's
# eigenvalues below σ, the chunks' counts and the border's added (`_Count`).
struct _BorderedShift{RealT, B<:_BorderedSystem}
    σ::RealT
    chunks::Vector{Any}
    X::Vector{Any}
    system::B
    count::_Count
end

# What every right-hand side of a direct solve by a block plan's chunks
# shares (src/blockPlan.jl): the plan, each chunk's quadratic, setup and
# workspace (a workspace per chunk, since a setup keeps storage in its
# workspace), the whole quadratic's scales that every chunk took (‖A‖, the
# scale of D + Ξ and d_max, `_chunkScales`), and the count of negative
# eigenvalues and the status, composed from the chunks'; with a border, the
# border (`_Border`) and the composition at σ = 0 that the solves go
# through (`_BorderedShift`), nothing without.
struct _ChunkedSetup{RealT}
    plan::BlockPlan
    quadratics::Vector{Quadratic}
    setups::Vector{_DirectSetup}
    workspaces::Vector{Workspace}
    scales::NamedTuple{(:normA, :scale, :dMax), NTuple{3, RealT}}
    negativeCount::Union{Nothing, Int}
    status::Symbol
    border::Union{Nothing, _Border}
    shift::Union{Nothing, _BorderedShift}
    reformations::Int        # of the counts taken for the status
end

# The wall's span for the direct methods (src/solve/wall.jl; developer notes
# §6, "The wall's span eliminated"): Z, an orthonormal basis of the columns
# a caller names (n × K, on the quadratic's device), on S's directions for
# a quadratic held to equalities; ΠW, AZ projected onto the span's
# complement (on S), the right-hand sides of the span's fields there; and,
# on the host in the extended precision, for its products: `basis`, the
# span's columns as the Schur complement takes them (Z, and P_F Z with
# equalities, exactly on S's directions), ZᴴAZ of those columns (K × K),
# the projector onto the complement of the held quadratic's equality
# columns, q's own and the stored Z (`complement`), and Ax₀ for x₀ the
# point of least norm on S (`origin`; nothing without equalities' offsets).
# Besides: the bound ‖A‖ ≤ normA; `host`, the quadratic whose parts the
# products are formed from, on the host: the one asked for as it is given,
# which the one that the span is eliminated on may be the solved form of
# (its groups on their columns' bases), and the rounding of S̃ is then
# allowed for by the terms of `host`, not by normA (`byTerms`;
# `_termsRounding`); the projector of q's own equalities in the working
# precision (`equalities`; nothing without any); and a copy of the caller's
# columns, which a later call's are compared with where a setup is kept
# (`_sameSpan`). By products, beside stiff columns that are held
# (`_stiffHeld`), the span is that of the quadratic which holds them,
# `complement` the projector off their columns too, and `stiff` what the
# extended precision reads of the columns (`_stiffInSpan`), nothing without
# any.
struct _WallSpan{TZ<:AbstractMatrix, TB<:AbstractMatrix, TG<:AbstractMatrix,
                 RealT<:Real, TQ, TP<:EqualityProjector, TE, TO,
                 TC<:AbstractMatrix, TS}
    Z::TZ
    ΠW::TZ
    basis::TB
    ZAZ::TG
    normA::RealT
    host::TQ
    byTerms::Bool
    complement::TP
    equalities::TE
    origin::TO
    columns::TC
    stiff::TS
end

# The complement's structure at the shifts of the counts with the wall's
# span (src/solve/wall.jl): the quadratic held to the span's complement
# (`_wallQuadratic`) and the method, and either the shifted systems of the
# whole quadratic or a block plan's parts (the plan, the chunks' quadratics
# and shifted systems, the scales, the border and its workspace), with the
# whole quadratic's systems made where a shift cannot be composed; d_max,
# which is A's; and how many of its counts' bordered matrices were formed
# again in the extended precision (`reformations`).
struct _WallShifts{TQ, TM, RealT<:Real}
    quadratic::TQ
    method::TM
    whole::Base.RefValue{Any}
    chunked::Any
    dMax::RealT
    workspace::Workspace
    reformations::Base.RefValue{Int}     # of the counts taken through it
end

# The complement's solves by products, for a setup with the wall's span
# (`_WallSetup`'s `inner` where the method is conjugate gradients;
# src/solve/wall.jl, "The span eliminated by products"): the method; the
# restricted quadratic of the quadratic held to the span's complement
# (src/solve/restricted.jl), which the iterations run on; the caller's
# directions for them to deflate (nothing for none); and of the span's own
# solve, X_W = B⁺ΠAZ: its status, residual, iterations and products
# (`spanSolve`), its direction of negative curvature (nothing without
# one), and what it leaves of the span's coupling to its complement,
# ‖P⊥AṼ‖_F for Ṽ = Z − X_W (`coupling`). `allowance` is the rounding of the
# span's Schur complement in the extended precision, below which the sign
# of one of its eigenvalues is not resolved, and `products` counts the
# products with A that the set-up took, the host's in the extended
# precision among them. `kept` is what the complement's solves share from
# one to the next (`_CGKept`): the span's own solve made it. `stiff` is the
# stiff columns' structure of the quadratic the setup was asked for
# (`_stiffHeld`, src/solve/iterative.jl), where it has stiff columns to
# hold: the setup is then that of the quadratic which holds them, the span
# on their directions, and a solve holds them first ("Stiff columns
# first", src/solve/wall.jl); nothing otherwise.
struct _ComplementProducts{TM<:SolveMethod, TR<:_Restricted, TD, TV, TK, TS}
    method::TM
    restricted::TR
    deflation::TD
    spanSolve::NamedTuple{(:status, :residual, :iterations, :products),
                          Tuple{Symbol, Float64, Int, Int}}
    direction::TV
    coupling::Float64
    allowance::Float64
    products::Int
    kept::TK
    stiff::TS
end

# A solve's setup with the wall's span eliminated (src/solve/wall.jl): the
# setup of the quadratic held to the span's complement (`inner`, of
# `quadratic`: a direct method's, or conjugate gradients' solves there,
# `_ComplementProducts`), the span, its part of A⁻¹ = B⁺ + VΘ⁻¹Vᴴ (V, n × K
# on the device, with VᴴAV = Θ, and Θ's diagonal θ: the Schur complement on
# the span, diagonalized; not a number where the complement's system is
# singular), the span's coefficients at solve(q), what V reads of its
# right-hand side (`stationary`: K, on the host; `_stationaryMeasure`), and
# for a direct method the shifts for the counts, and the count of negative
# eigenvalues and the status from them (by products: nothing, nothing and
# the status of the span's solve).
struct _WallSetup{TI, TQ, TS<:_WallSpan, TX<:AbstractMatrix, RealT<:Real,
                  TO<:AbstractVector, TW}
    inner::TI
    quadratic::TQ
    span::TS
    V::TX
    θ::Vector{RealT}
    stationary::TO
    shifts::TW
    negativeCount::Union{Nothing, Int}
    status::Symbol
end

# What a check with the wall's span reads of a count beside its value
# (`_wallCount`, src/solve/wall.jl), and the iterate that its counts step.
# `quotient` is a Rayleigh quotient that bounds λ_min above, a shift for
# the check's search: where the count certified that none of B's
# eigenvalues lies below its shift, that of the count's vector Ṽu, u S̃'s
# eigenvector of its least eigenvalue (`_wallReadings`); otherwise that of
# `iterate`, a unit column off the span, after one step of inverse
# iteration on B at the count's shift (`_complementStep!`, which `steps`
# counts); nothing where the count gave neither. `reach` is how near its
# shift the count can decide an eigenvalue, by its own bound (zero where it
# formed none, or one that says nothing of that eigenvalue): from a shift
# whose count is undecided, the search steps by it and stops within it.
mutable struct _WallProbe{RealT<:Real}
    quotient::Union{Nothing, RealT}
    reach::RealT
    iterate::Union{Nothing, AbstractMatrix}
    steps::Int
end

# What a direct definite check with the wall's span starts from where the
# caller holds the setup of an evaluation slot's solve with the same span
# (`_setupCheckStart`, src/solve/wall.jl): the span and the complement's
# structure at the shifts
# for the check's method, sharing what the setup's own holds at every shift.
struct _WallStart{TS<:_WallSpan, TW<:_WallShifts}
    span::TS
    shifts::TW
end

# Internal: conjugate gradients.

# What the right-hand sides of a conjugate-gradient solve share (`_cgSetup`,
# src/solve/iterative.jl): ‖A‖, the factorization of the pointwise part at
# 0 (with couplings, for the preconditioner T⁻ᴴ|D_T|⁻¹T⁻¹; nothing
# otherwise), the inverse entries of the diagonal preconditioner (nothing
# without one), each rule block's rows and preconditioner (nothing without
# rules or a preconditioner), the deflation space (nothing when there is
# nothing to deflate), the products the setup took, on the restricted
# quadratic of one held to equalities that preconditioner held to their
# directions (nothing without equalities or a preconditioner; `:refused`
# where it cannot be held, and the setup then has none), and the
# preconditioner that keeps columns of the factored part beside the
# pointwise one, where the method asks for it and it is taken
# (`_ColumnsPreconditioner`);
# `:refused` where it asks and the preconditioner is not taken, and nothing
# where it does not ask: M is then the pointwise part's as above.
struct _CGSetup{RealT<:Real, F, M, R, S, H, C}
    normA::RealT
    factor::F
    Minv::M
    rules::R
    deflation::S
    setupProducts::Int
    held::H
    columns::C
end

# A preconditioner that keeps columns of the factored part (developer
# notes §7, "Columns in the preconditioner"): M = P + U₁Λ₁U₁ᴴ, the
# pointwise part P of a quadratic with `kept` columns of its compression,
# held as a quadratic of its own, the thinned quadratic, whose direct
# setup applies M⁻¹ (`_setupSolve!`) and certifies M's count of negative
# eigenvalues, `negativeCount`. `workspace` is the setup's own.
struct _ColumnsPreconditioner{TQ<:Quadratic, TS}
    quadratic::TQ
    setup::TS
    kept::Int
    negativeCount::Int
    workspace::Workspace
end

# A preconditioner M held to the directions of a quadratic's equalities
# (src/solve/restricted.jl; developer notes §7, "The preconditioner held to
# the directions"), for the iterations on its restricted quadratic:
#
#     M_S⁻¹ = P_M M⁻¹ P_Mᴴ + F (G⁻¹/σ) Fᴴ,   P_M = I − V Fᴴ,
#
# with F the equalities' columns (n × m), G = FᴴF and σ the restricted
# operator's value on their span. M⁻¹ is the preconditioner as it is given,
# applied and never read, so that any one serves. V = M⁻¹F (FᴴM⁻¹F)⁻¹
# (n × m, FᴴV = I), for which P_M is the projector onto the directions that
# is orthogonal in M's inner product and P_M M⁻¹ P_Mᴴ the inverse of M on
# the directions. `spanCore` is G⁻¹/σ. All on the quadratic's device.
struct _HeldPreconditioner{TF<:AbstractMatrix, TV<:AbstractMatrix,
                           TS<:AbstractMatrix}
    F::TF
    V::TV
    spanCore::TS
end

# A factor group's columns on a rough basis of them, whose members are apart
# from each other (src/solve/columnBasis.jl; developer notes §6, "The
# columns' basis"). Each of the basis's m columns u′_a is a column of the
# group (`own[a]`) or one of `rests`, on the group's device (`rest[a]`; zero
# for a copy): what is left of a column off the others, or a column of the
# equalities beside the group. Those are the first of `rests`, numbered in
# `own` after the group's r columns, and stand before its own in the basis.
# The group's columns and factored arguments are, x whatever it is,
#
#     u_j = U′R_j,   u_jᴴx + β_j = R_jᴴ(U′ᴴx + β′) + δ_j.
#
# R (m × r, and a column more for each equality's) has a copy's column as a
# unit vector, and δ_j is the constant that a column in the span of the
# others leaves, zero for one that is not. `gram` is U′ᴴU′, `order` the
# basis's columns as they were taken, each apart from the span of those
# before it, and `L` the Cholesky factor of their Gram matrix in that order,
# the columns scaled to unit norm. All but `rests` on the host. Nothing
# writes one that is made.
struct _ColumnBasis{T<:Number, TU<:AbstractMatrix}
    own::Vector{Int}
    rest::Vector{Int}
    rests::Union{Nothing, TU}
    gram::Matrix{T}
    R::Matrix{T}
    β::Vector{T}                          # β′
    δ::Vector{T}
    order::Vector{Int}
    L::Matrix{T}
end

# The basis of a factor group's columns as a caller's `SolveSetup` holds it
# from one assembly of the quadratic to the next (`_groupBasis!`,
# src/solve/columnBasis.jl): of the columns that stay as they are, found by
# comparing the group with copies of what the basis was made for. The others
# (`written`: every column seen to change) join it anew at each use. It holds
# for the equalities it was made beside, whose offsets and products stand
# after the group's columns' in `offsets` and `gram`.
mutable struct _HeldBasis{T<:Number, RealT<:Real, TU<:AbstractMatrix}
    const given::TU                       # the group's columns then,
    const offsets::Vector{T}              # their offsets (on the host)
    const gram::Matrix{T}                 # and their Gram matrix (likewise)
    const written::Vector{Bool}
    basis::_ColumnBasis{T, TU}
    # For each column of the basis, the weight that arrived on it from the
    # columns folded onto it over its own when the basis was made
    # (`_arrivals`): how far it may drift is relative to that.
    ratios::Vector{RealT}
    columns::Union{Nothing, TU}           # U′, once formed
    # The group on it at the last point, where no column is written, with the
    # core that it had there (`_foldedGroup!`).
    folded::Union{Nothing, NamedTuple}
end

# The stacked Gram matrix UᴴU of a quadratic's factor groups over the pairs of
# its block plan (`_stackedGram`), and normBound's factored term ‖U|C|Uᴴ‖
# once it is asked for (`_factoredTerm!`), which the step to the columns'
# basis, the setups of a direct method and of conjugate gradients and the
# bound on ‖A‖ all read. An evaluation slot has the one of its solved form,
# with that form's own arrays, until its next assembly. A caller's
# `SolveSetup` keeps the Gram matrix and the term from one assembly to the
# next with copies of the groups' columns and cores, which validate them bit
# for bit with the rows that the groups stand on, their blocks of the layout
# (`_sameColumns`; `_keptGram!`, src/qcqp/evalSlots.jl); the columns of a
# basis that the `SolveSetup` holds itself (`_HeldBasis`) are kept as they
# are, not copied, since nothing writes them.
struct _KeptGram{VU<:AbstractVector, VC<:AbstractVector, G<:AbstractMatrix,
                 RealT<:Real}
    layout::BlockLayout               # the quadratic's; and each group's
    supports::Vector{Vector{Int}}     # blocks of it,
    columns::Vector{UnitRange{Int}}   # columns' places in `gram`,
    U::VU                             # columns
    held::Vector{Bool}                # (those of a held basis, not copies)
    C::VC                             # and core
    gram::G                           # on the host
    factored::Base.RefValue{Union{Nothing, RealT}}
end

# What conjugate gradients' solves of one quadratic share from one call to
# the next, where a caller keeps it (`_cgKept`, src/solve/iterative.jl, "The
# set-up kept"; a `SolveSetup` of a Lagrangian's evaluation slot, and a
# setup with the wall's span, `_ComplementProducts`): the storage its
# set-up is made in, which no solve works in; the method it was made for
# (`_servesCG`); the stiff columns' structure (`_stiffHeld`: nothing where
# no column is stiff, once `asked`); the restricted quadratic of a
# quadratic held to equalities, where no caller holds it; the iteration's
# set-up (`_CGSetup`), where the iteration runs on this quadratic, with a
# copy of the caller's directions that its deflation space was made from
# (`deflation`; other directions take the same set-up with their own
# space, `_keptCGSetup!`); and the same of the solve it calls on a held
# quadratic (`inner`). Each part is made by the first solve that needs it.
# `gram`, where the caller holds one, is the Gram matrix of this
# quadratic's factor groups (`_keptGram!`), which the bound on ‖A‖ and the
# search for stiff columns then take instead of forming it.
mutable struct _CGKept
    const workspace::Workspace
    const method::ConjugateGradient
    const gram::Union{Nothing, _KeptGram}
    asked::Bool
    stiff::Any
    restricted::Union{Nothing, _Restricted}
    setup::Union{Nothing, _CGSetup}
    deflation::Any
    inner::Union{Nothing, _CGKept}
end

# Internal: preconditioned Lanczos.

# The congruence F of one Lanczos run at the shift σ: x = F x̃ and
# N = Fᴴ(A − σ)F (src/solve/iterative.jl). On the restricted quadratic of
# one held to equalities, `held` is an orthonormal basis of the scaled span
# of the equalities' columns, Fᴴ times them, where the congruence is held
# to their directions (`_heldCongruence`), and nothing otherwise.
struct _Congruence{Q, F, S, RealT, H}
    q::Q
    factor::F                    # the factorization of P − σ, or nothing
    scaling::S
    σ::RealT
    held::H
end

# =============================================================================
# 10. Constraint families (src/qcqp/families.jl)
# =============================================================================

# A collection of underlying constraints that share one structure: the
# representative R (a quadratic on the family's own blocks), the functions
# that write a vector into it (update!), combine λR + νQ within the structure
# (combine!) and give the point errors of the underlying constraints
# (errors!), their number n_f (which sizes the point errors E_f,
# n_f × (1 + K)), the placement of the family's blocks, its label, the
# columns that no function writes, and optionally the cross pairings of the
# fields with the underlying constraints (crossPairings!), the pairings of
# the moment's columns with each of them (pairings!), the derivative of the
# point errors along a motion of the moment's factor (errorsAlong!) and the
# squared norms of the errors' gradients there (gradientNorms!), nothing for
# the built-in closed forms or what errors! gives without them (its
# polarization; for the norms, an estimate by probes). A family without a
# combine function (FC = Nothing) is a scalar constraint: one constraint,
# entering as λR, with no compressed constraint. Constructors and
# documentation: src/qcqp/families.jl.
struct ConstraintFamily{Q<:Quadratic, FU, FC, FE, FX, FP, FQ, FA, FN}
    representative::Q
    update!::FU
    combine!::FC
    errors!::FE
    count::Int                           # n_f
    into::Union{Nothing, Vector{Int}}    # nothing: the Lagrangian's first
    label::Symbol                        # :equality or :inequality
    fixedColumns::FX                     # an entry of sumPlan's fixedColumns
    crossPairings!::FP                   # nothing: closed form or polarization
    pairings!::FQ                        # nothing: closed form or polarization
    errorsAlong!::FA                     # nothing: closed form or polarization
    gradientNorms!::FN                   # nothing: closed form or probes
end

# The functions of the built-in structures, as callable structs that hold the
# family's data, so that `adapt` moves them with the Lagrangian.

# DiagonalFamily: qᵢ(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) − d₀ᵢ|xᵢ|².
struct _DiagonalUpdate{C, B, D}
    c₀::C
    b₀::B
    d₀::D
end
struct _DiagonalCombine end
struct _DiagonalErrors{C, B, D}
    c₀::C
    b₀::B
    d₀::D
end

# ProductFamily: qᵢ(x) = Re[conj(sᵢxᵢ + tᵢ)(aᴴx + α)], i over the rows of
# the written blocks, which are consecutive (`rows`, of the family's
# variable; all of it by default).
struct _ProductUpdate{S, T}
    s::S
    t::T
    rows::UnitRange{Int}
end
struct _ProductCombine end
struct _ProductErrors{S, T, A, N<:Number}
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
struct _PointwiseUpdate{C, TB, TD, TΞ}
    c::C
    B::TB                         # n × m, complex where any block is
    D::TD                         # n × m, real
    pairs::Vector{Tuple{Int, Int}}
    Ξ::TΞ                         # n × (number of pairs)
    layout::BlockLayout
end
struct _PointwiseCombine end
struct _PointwiseErrors{C, TB, TD, TΞ}
    c::C
    B::TB
    D::TD
    pairs::Vector{Tuple{Int, Int}}
    Ξ::TΞ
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
struct _RuleUpdate{TData<:_RuleData}
    data::TData
end
struct _RuleCombine end
struct _RuleErrors{TData<:_RuleData}
    data::TData
end

# ScalarConstraint: one constraint q, whose point errors pair q with each
# column.
struct _ScalarUpdate end
struct _ScalarErrors{Q<:Quadratic}
    q::Q
end

# LiftedFamily: the pairing of two columns of a lift's moment under each
# constraint of a pointwise structure (a PointwiseFamily's data, or a
# DiagonalFamily's as one block: c, and B, D and Ξ as columns, as
# `_PointwiseUpdate` holds them). A column is the point's, (1, x), or a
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

# Where the update writes the representative's parts: the factor groups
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
struct _LiftedUpdate{TData<:_LiftedData, TP}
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
# The combine rule: the core of group `coreGroup`, and the first `written`
# columns of every other group (one, or two for the complex lift); and a
# rule family's copies' rule term, by combineParameters!.
struct _LiftedCombine
    coreGroup::Int
    written::Int
end
struct _LiftedErrors{TData<:_LiftedData}
    data::TData
end

# DefinitionFamily: qᵢ(x, y) = yᵢ − xᵢ(wᵀx), the definition of the variable
# field y = x(wᵀx) of a lift along the direction w, on x's blocks and their
# copies (rows 1:nₓ and nₓ+1:2nₓ). With `complex`, the complex lift's,
# qᵢ = yᵢ − xᵢ(xᴴw) on complex blocks, whose real and imaginary parts are
# two constraints (rows 1:nₓ and nₓ+1:2nₓ of the point errors).
struct _DefinitionUpdate
    nx::Int
    complex::Bool
end
struct _DefinitionCombine end
struct _DefinitionErrors{TW}
    w::TW
    complex::Bool
end

# The built-in structures, as aliases of ConstraintFamily with their
# functions' types and the representative's element type T:
# `family isa DiagonalFamily` tests a family's structure,
# `family isa DiagonalFamily{Float32}` its element type too, and
# `DiagonalFamily{T}(…)` builds one in T.
const DiagonalFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_DiagonalUpdate,
                                           _DiagonalCombine, <:_DiagonalErrors}
const ProductFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_ProductUpdate,
                                          _ProductCombine, <:_ProductErrors}
const ScalarConstraint{T} = ConstraintFamily{<:Quadratic{T}, _ScalarUpdate,
                                             Nothing, <:_ScalarErrors}
const PointwiseFamily{T} = ConstraintFamily{<:Quadratic{T},
                                            <:_PointwiseUpdate,
                                            _PointwiseCombine,
                                            <:_PointwiseErrors}
const RuleFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_RuleUpdate,
                                       _RuleCombine, <:_RuleErrors}
const LiftedFamily{T} = ConstraintFamily{<:Quadratic{T}, <:_LiftedUpdate,
                                         _LiftedCombine, <:_LiftedErrors}
const DefinitionFamily{T} = ConstraintFamily{<:Quadratic{T},
                                             _DefinitionUpdate,
                                             _DefinitionCombine,
                                             <:_DefinitionErrors}

# =============================================================================
# 11. The barrier model (src/qcqp/barrierModel.jl)
# =============================================================================

"""
    BarrierReport

The state of a [`BarrierModel`](@ref) and its diagnostics
([`barrierReport`](@ref)), in the notation of the developer notes, §10:

- `sources`, `wallCapacity`: K and the Lagrangian's capacity;
  `memoryColumns`, `memoryCapacity`: n_E and the memory's capacity.
- `budget`: R⋆, the barrier's energy budget; `share`: r = R⋆/Σₖpₖ.
- `energies`: Rₖ = μₖ²ŵₖᴴŷₖ per source at the current evaluation slot when
  it is solved (empty otherwise); `singularValues`: the fields' singular
  values there, ascending, and `conditioning` σ_min/σ_max (NaN without).
- `ritzIndicators`, `singularIndicators`: the Tapia indicators ρₖ (→ 1 on
  the optimal face) and ςₖ (→ 1 off it) of the last re-centring that could
  compare with the one before, and `faceCount`, the number of ρₖ at least the
  threshold (−1 when not measured).
- `pataki`: Barvinok and Pataki's p for the current number m of active
  multipliers, p(p + 1)/2 ≤ m + 1 (p² ≤ m + 1 for complex data): some
  optimal moment has rank p, so K = p − 1 sources suffice for some optimum.
  A diagnostic, never a cap.
- `packSizes`: pₖ per source (1 unpacked); `slack`: the majorizer's slack at
  the last re-centring (NaN unless computed, `slack = true`);
  `addedSinceConsolidation`: the sources added since the last consolidation;
  `outsideRitz`: the bottom Ritz values of the memory outside the sources at
  the last memory consolidation.
- `growths`, `replacements`: what the model did when a wall direction found
  it full after its compaction try ([`updateBarrier!`](@ref)), since it was
  built: the times it grew, and the sources it replaced, each an unsafe
  drop (a model that replaces sources is too small: grow it).
"""
struct BarrierReport
    sources::Int
    wallCapacity::Int
    memoryColumns::Int
    memoryCapacity::Int
    budget::Float64
    share::Float64
    energies::Vector{Float64}
    singularValues::Vector{Float64}
    conditioning::Float64
    ritzIndicators::Vector{Float64}
    singularIndicators::Vector{Float64}
    faceCount::Int
    pataki::Int
    packSizes::Vector{Int}
    slack::Float64
    addedSinceConsolidation::Int
    outsideRitz::Vector{Float64}
    growths::Int
    replacements::Int
end

# Per wall source of a BarrierModel: the size p of its pack (1 when
# unpacked), the coordinates in the memory of its constituents' unit
# directions (capacity × p; none for an unpacked source or a frozen pack,
# which stands for itself when packed again), and whether its share is still
# to be set (a source added since the last re-centring).
struct _WallState{M<:AbstractMatrix}
    packSize::Int
    constituents::M
    fresh::Bool
end

# What a Lagrangian's barrier model is asked for (`BarrierOptions`, which
# documents each option): `nothing` where the default depends on the
# Lagrangian's element type or methods, resolved when the model is built.
struct BarrierOptions
    budget::Real
    memoryCapacity::Int
    reserve::Int
    growthLimit::Int
    feasTolerance::Union{Nothing, Real}
    gapTolerance::Union{Nothing, Real}
    packTolerance::Union{Nothing, Real}
    tapiaThreshold::Float64
    memoryType::Union{Nothing, Type}
    panelColumns::Int
    onFull::Symbol
    slack::Bool
    memoryTolerance::Union{Nothing, Real}
    dependenceTolerance::Union{Nothing, Real}
    refineFactor::Float64
    blindSpotFraction::Float64
    coveredFraction::Float64
    eigenMethod::Union{Nothing, EigenMethod}
end

# The options of a BarrierModel, resolved for its Lagrangian's element type
# and methods.
struct _BarrierOptions{R<:Real}
    memoryCapacity::Int
    reserve::Int
    growthLimit::Int                     # the wallCapacity growth may reach
    feasTolerance::R
    gapTolerance::R
    packTolerance::R
    tapiaThreshold::Float64
    panelColumns::Int
    onFull::Symbol
    slack::Bool
    memoryTolerance::Float64
    dependenceTolerance::R
    refineFactor::Float64
    blindSpotFraction::Float64
    coveredFraction::Float64
    eigenMethod::EigenMethod             # the minimal eigenpair's method
end

# The barrier model of a Lagrangian's wall sources, which the Lagrangian
# holds (its option `barrier`): the memory E of wall directions on the host
# (n × capacity, the first `columns` orthonormal), with per column its origin
# and its last Ritz value; the coordinates C of the unit sources, Ŵ = EC
# (capacity × K, zero beyond the memory's columns); the per-source states;
# the budget R⋆; what the indicators, the report and the alert keep; and
# the options as given. The memory's arrays and the options
# are replaced when the model grows (`growWalls!`). Built by `setBarrier!`
# (src/qcqp/barrierModel.jl).
mutable struct BarrierModel{MT<:Number, RealT<:Real}
    memory::Matrix{MT}
    columns::Int                         # n_E
    origins::Vector{Symbol}              # :source, :crash or :ritz
    ritzValues::Vector{Float64}
    coordinates::Matrix{MT}              # C, capacity × K
    states::Vector{_WallState{Matrix{MT}}}
    budget::RealT                        # R⋆
    lastRitz::Vector{Float64}            # θ at the last re-centring
    lastSingular::Vector{Float64}        # σ at the last re-centring
    shrinkSince::Float64                 # Πω since the last re-centring
    comparable::Bool                     # no crash since it
    ritzIndicators::Vector{Float64}
    singularIndicators::Vector{Float64}
    faceCount::Int
    slack::Float64
    addedSinceConsolidation::Int
    outsideRitz::Vector{Float64}
    changes::Int                         # L.wallChanges after the last sync
    # The alert that the model is full was given, and not yet withdrawn (K
    # below the capacity again); what the model did when full, so far.
    warned::Bool
    growths::Int
    replacements::Int
    configuration::Any                   # the BarrierOptions given
    options::_BarrierOptions{RealT}
end

# =============================================================================
# 12. The Lagrangian (src/qcqp/lagrangian.jl, src/qcqp/evalSlots.jl)
# =============================================================================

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
coarse system and the preconditioner's set-up. The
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
then those of a fresh setup to rounding, not bit for bit.

One `SolveSetup` holds one solve's setup, which the next solve it is given
to replaces. A program keeps one beside each point whose solve it reuses
(a dual solve: one for its current point and one for its trial points).
Without one, `solve!(L, evalSlot)` keeps nothing, and each later operation
makes what it needs.
"""
mutable struct SolveSetup
    const workspace::Workspace           # the setup's arrays
    setup::Union{Nothing, _DirectSetup, _ChunkedSetup, _WallSetup, _CGKept}
    # The quadratic the setup was made for and the count of its slot's
    # assemblies then (`_EvalSlot`'s `assembly`): the setup serves while
    # both are the slot's (`_keptSetup`, src/qcqp/evalSlots.jl).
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
    SolveSetup() = new(Workspace(), nothing, nothing, 0, nothing,
                       (Dict{Int, _HeldBasis}(), Dict{Int, _HeldBasis}()),
                       nothing)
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
    # definiteCheck!, src/qcqp/evalSlots.jl).
    const wall::V
    hasWall::Bool
    stationary::Union{Nothing, SolveResult}
    fields::Union{Nothing, SolveResult}
    check::Union{Nothing, EigenResult}
    definiteness::Symbol    # :unverified, :violated, :verified or :singular
    # The probability, at most, that the label is wrong, over the random
    # start of the certificate that gave it: 0 for every deterministic one,
    # the filtered certificate's failure probability where it verified
    # (definiteCheck!, src/qcqp/evalSlots.jl); read only under :verified.
    definitenessFailureProbability::Float64
    stage::Symbol           # :multipliers, :assembled or :solved
    # Assemblies so far: which quadratic it holds, for a caller's
    # `SolveSetup` to be known as made for it.
    assembly::Int
    solves::Int                          # solves so far: which fields it holds
    # The form of its assembled quadratic on which its solves, checks and
    # setups run (`_solvedForm`, src/solve/interface.jl: its columns' basis
    # and a mixed one's realification), formed at the first use after an
    # assembly and kept until the next (`_structural`,
    # src/qcqp/evalSlots.jl); nothing until then.
    solved::Union{Nothing, Quadratic}
    # The Gram matrix of that form's factor groups, once formed: the setups
    # and checks of this point share it (`_keptGram!`).
    gram::Union{Nothing, _KeptGram}
    # Held to equalities, the restricted quadratic of its assembled
    # quadratic, on which its solves and checks by products run: formed at
    # the first of them after an assembly and kept until the next
    # (`_slotRestricted`, src/qcqp/evalSlots.jl); nothing until then.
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
    # (`_RuleNorms`; src/qcqp/evalSlots.jl, `_lagrangianRuleNorms`).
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
- `gap`: the gap term λᵀe, the multipliers' inner product with the gradient
  ([`gradient!`](@ref)).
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
- `definitenessFailureProbability`: δ, at most the probability that the
  label is wrong, over the random start of the certificate that gave it
  ([`definitenessFailureProbability`](@ref)): 0 for every label but a
  `:verified` one from a probabilistic certificate (the filtered
  certificate, [`FilteredCertificate`](@ref)), and that certificate's
  failure probability there.
- `inCone`: every active inequality multiplier is nonnegative.
- `certified`: the label is `:verified` and the multipliers are in the cone,
  so `dual` bounds the primal (for valid representatives and folds, which
  nothing checks); with δ > 0 it is a bound except with probability δ, and
  `dual` is the same value (nothing of δ is folded into it). Otherwise no
  bound is certified.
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
    pointErrors::R
    defect::R
    displacement::R
    fieldDisplacement::Union{Nothing, R}
    gradientError::Union{Nothing, R}
    energyError::Union{Nothing, R}
    definiteness::Symbol
    definitenessFailureProbability::Float64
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
