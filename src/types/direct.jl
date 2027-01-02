# The internal state of the direct methods (src/solve/direct/,
# src/solve/bordered.jl, src/rules/coupled.jl, src/solve/chunked.jl,
# src/solve/border.jl): the compressed structure, the bordered systems at a
# shift, the same with rule parts, and the setups kept for the solves of a
# call.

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

# A stretch of rows of the flat x: consecutive blocks that the same factor
# groups meet, each group stacking its rows of the stretch one after
# another. `groups` are the compressed groups that meet it, in their order,
# `stacked` the stretch's rows in each one's U, and `columns` each one's
# place among the columns that meet the stretch, side by side.
struct _RowStretch
    rows::UnitRange{Int}
    groups::Vector{Int}
    stacked::Vector{UnitRange{Int}}
    columns::Vector{UnitRange{Int}}
end

# The rows of a compressed structure as the direct methods' passes take
# them where they are long (src/solve/stages.jl; developer notes §6, "The
# passes over the rows in runs"): the stretches that factor groups meet,
# each cut from its first row into runs of `runRows` rows, the unit of a
# pass, and the rows that no group meets (`bare`).
struct _RowRuns
    stretches::Vector{_RowStretch}
    bare::Vector{UnitRange{Int}}
    runRows::Int
    widest::Int              # the most columns that meet a stretch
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
# the rounding of its formation (src/solve/formation.jl; developer notes §6,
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
# `solveErrors`: for each rule block of a coupled system (ζ, η), the norms of
# Z's columns and what the block's factorization may be off by, which put
# the matrix of the stored rule within η ζζᵀ of the pieces' (src/rules/
# coupled.jl); none for the others.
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
    # The rows in runs where the matrix was formed so (`_rowRuns`), and
    # nothing where by whole arrays: its bound's products go the same way.
    runs::Union{Nothing, _RowRuns}
    solveErrors::Vector{Any}
end
# The pieces of a matrix that no rule block enters.
_Formation(pieces::Vararg{Any, 10})::_Formation = _Formation(pieces..., Any[])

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
# as stored, without them) and, beside rule parts, for every error that the
# rules' factorizations may have made (`_CoupledSystem`'s `errors`), both
# `value` where its inertia is certified;
# `reformed`, how many of the bordered matrices behind it were formed again
# in the extended precision where the working precision's certificate
# failed ("The revision: B formed again").
struct _Count
    value::Int
    low::Int
    high::Int
    reformed::Int
end

# What `DirectEigen`'s search beside rule parts certifies on its way
# (src/rules/enclosure.jl; developer notes §6, "A count beside rule parts"):
# its margin, the first of its shifts below which a certified count found
# exactly one eigenvalue (nothing until then), and whether its last count
# found more than one; the certified count at zero where the search counted
# there; the largest error ηᵣ of its last system's rule blocks; and how many
# certified counts it took.
mutable struct _RuleSearch{RealT<:Real}
    margin::Union{Nothing, RealT}
    several::Bool
    atZero::Union{Nothing, _Count}
    error::Float64
    certified::Int
end
_RuleSearch{RealT}() where {RealT} =
    _RuleSearch{RealT}(nothing, false, nothing, 0.0, 0)

# The bracket of λ_min that a bisection on counts builds
# (src/solve/direct/check.jl):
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
# depend on the shift computed once (src/solve/direct/shifts.jl).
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

# A's structure at one shift of the shifted systems
# (src/solve/direct/shifts.jl), what a count or a solve there takes: the
# factorization of the pointwise part (nothing without couplings), the
# compression in its factor basis, and the bordered system at the shift
# (the coupled one with rule parts).
struct _Structure{F, C, S}
    factor::F
    compressed::C
    system::S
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
# norm at every shift's reduced parameter; `sizes`, a bound of each rule
# term's ‖R(ϑ) + D_x‖, its parameter and its block's rows of D before any
# elimination, for the scale of its errors; and the package coordinates that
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
    sizes::Vector{Float64}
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
# when it is 0), what each rule block's R(ϑ_eff) − σ may be off by, ηᵣ, for
# the counts' certificate (`_ruleBlockError`; empty where a block was solved
# by MINRES and there is no count), and B's LU factorization once a solve
# has made it, as for a _BorderedSystem.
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
    errors::Vector{Float64}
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
# (src/solve/direct/solve.jl): the shifted systems, the factorization of the
# pointwise part (nothing without couplings) and the compression in its factor
# basis, the partition into S and S̄ and the bordered system, with the count of
# negative eigenvalues and the status from the counts. The solve of a
# Lagrangian's evaluation slot leaves its setup with the caller
# (`SolveSetup`) for the slot's solves of a caller's right-hand sides and
# its definite checks (src/qcqp/slots.jl).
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

# The border of a block plan at one call (src/solve/border.jl): the border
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
# (src/solve/border.jl): each chunk's structure at σ (a `_Structure`), and
# its rows of the border solved through it, X_c = (A_c − σ)⁻¹Ũ_{b,c}
# (nothing where no border group reaches it); the border's own bordered
# system over the loose coordinates of its small set and the border's core,
# with the chunks' Schur complements Ũ_{b,c}ᴴX_c taken off its core block;
# and the number of A's eigenvalues below σ, the chunks' counts and the
# border's added (`_Count`).
struct _BorderedShift{RealT, B<:_BorderedSystem}
    σ::RealT
    chunks::Vector{Any}
    X::Vector{Any}
    system::B
    count::_Count
end

# A quadratic's structure at the shifts of its counts (src/solve/shifts.jl):
# the quadratic and the method, and either the shifted systems of the whole
# quadratic or a block plan's parts (the plan, the chunks' quadratics and
# shifted systems, the scales and the border), with the whole quadratic's
# systems made, in `wholeWorkspace`, at the first shift that cannot be
# composed; the workspace of the border's system; d_max, which is A's; and
# how many of the counts' bordered matrices were formed again in the
# extended precision (`reformations`). A check with a border holds one for
# its call, and the counts with the wall's span one for the quadratic held
# to the span's complement (`_wallQuadratic`, src/solve/wall.jl).
struct _Shifts{TQ, TM, RealT<:Real}
    quadratic::TQ
    method::TM
    whole::Base.RefValue{Any}
    chunked::Any
    dMax::RealT
    wholeWorkspace::Workspace
    borderWorkspace::Workspace
    reformations::Base.RefValue{Int}     # of the counts taken through it
end

# What every right-hand side of a direct solve by a block plan's chunks
# shares (src/solve/chunked.jl): the plan, each chunk's quadratic, setup and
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
