# The methods of `solve` and `definiteCheck` with their options, and the
# results they return (src/solve/methods.jl, src/solve/interface.jl,
# src/rules/).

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

# The defaults of `DirectEigen`'s limits for its search on merged points
# (src/solve/merged/eigen.jl; developer notes §6, "The least eigenvalue by
# merged points", *The limits*).
#   raisedRows: the most rows that a shift's point raises; beyond, the
#     shift has no point. Their system is dense in the wide type: 2.3 s for
#     900 rows, 0.6 s for 600. A search's shifts have at most p₊ + p entries
#     of the diagonal below them, and no measured one came near it.
#   openReach: how far beside an eigenvalue the search counts once a count
#     has stayed open, in the certificate's interval there: 0.45 of the
#     resolution (`_acceleratedSearch`) is then 1.125 of it, just outside
#     what the certificate leaves open.
#   clusterColumns: the most columns of the block that takes a cluster
#     (`_enclosure`), a cost alone. Of 472 enclosures two took a block, of
#     two columns, and three from another vector.
const _EIGEN_LIMITS = (; raisedRows = 1024, openReach = 2.5,
                       clusterColumns = 8)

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
    # The merged solve (src/solve/merged/): whether the solve goes by the
    # factor of the columns made with their basis, the bordered systems
    # taking what it declines; and the bound on what dividing a row by its
    # diagonal entry may amplify before the entry is raised.
    merged::Bool
    amplification::Float64
    # The merged solve's limits, each a cost (the defaults, with their
    # measurements: `_GUARD_LIMITS`, `_DENSE_FIRST`, `_DENSE_ROWS` and
    # `_HELD_LIMITS` of src/solve/merged/): the most rows that a point
    # raises; the most directions of a quadratic that is solved densely
    # before anything else, and of one that is solved densely at all; and
    # what the one factor of a quadratic held to equalities over parts may
    # take, in terms and against the entries of the parts' own factors,
    # before the quadratic is declined.
    raisedRows::Int
    denseFirst::Int
    denseRows::Int
    heldTerms::Float64
    heldEntries::Float64
    # The most multiplications of a solve of the whole quadratic in an
    # extended type that the hardware does not have, where the refinement
    # does not settle a solution (`_EXTENDED_WORK`, src/solve/refinement.jl).
    extendedWork::Float64
    function DirectSolve(smallDiagonal::Real, coreTolerance::Real,
                         singularTolerance::Real, refinementSteps::Integer,
                         pointwise::PointwiseFactorization,
                         statusCounts::Bool = true,
                         ruleTolerance::Real = sqrt(eps(Float64)),
                         ruleIterations::Integer = 1000,
                         ruleRefinementSteps::Integer = 10,
                         ruleSchurLimit::Integer = _RULE_SCHUR_LIMIT,
                         smallPivot::Real = 0.0, merged::Bool = false,
                         amplification::Real = 16,
                         raisedRows::Integer = _GUARD_LIMITS.raised,
                         denseFirst::Integer = _DENSE_FIRST,
                         denseRows::Integer = _DENSE_ROWS,
                         heldTerms::Real = _HELD_LIMITS.terms,
                         heldEntries::Real = _HELD_LIMITS.entries,
                         extendedWork::Real = _EXTENDED_WORK)::DirectSolve
        _checkNonnegative(; smallDiagonal, coreTolerance, singularTolerance,
                          refinementSteps, ruleTolerance, ruleIterations,
                          ruleRefinementSteps, ruleSchurLimit, smallPivot,
                          raisedRows, denseFirst, denseRows, heldTerms,
                          heldEntries, extendedWork)
        amplification >= 2 || throw(ArgumentError(
            "amplification must be at least 2, got $amplification"))
        return new(smallDiagonal, coreTolerance, singularTolerance,
                   refinementSteps, pointwise, statusCounts, ruleTolerance,
                   ruleIterations, ruleRefinementSteps, ruleSchurLimit,
                   smallPivot, merged, amplification, raisedRows, denseFirst,
                   denseRows, heldTerms, heldEntries, extendedWork)
    end
end

# The defaults of conjugate gradients' `complementRounds`,
# `complementContraction` and `complementColumns` (src/solve/methods.jl).
# `rounds`: the most rounds on the stored errors, by the prototype's
# measurements, where 952 solves with the wall's span named settled within
# three (experimental/complementProducts, table (a) of `measureWall.jl`).
# `contraction`: what a run may leave of its right-hand side's solution,
# where K's least curvature, as the runs before it met it, says that a
# residual of √ε leaves more (`_innerTolerance`); set on the same instances
# with a span turned by 0.1 (developer notes §9).
# `columns`: the most columns that are held, since the set-up's time and
# memory grow as their square for each row. With 128 a solve took at most
# ten times as long as without the option where a third of the cores or more
# are stiff, on 1024 to 16384 rows, on blocks or as one group; where none is
# it takes 16 times as long or more from two columns on, and 70 to 330 times
# at 128 (developer notes §9, "By the columns").
const _COMPLEMENT_LIMITS = (; rounds = 3, contraction = 1 / 64, columns = 128)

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
    # pointwise part (`_columnsPreconditioner`,
    # src/solve/iterative/preconditioners.jl):
    # :none, :positive, :stiff, or how many.
    preconditionerColumns::Union{Symbol, Int}
    # The solve on the complement of the quadratic's columns
    # (src/solve/iterative/complement.jl): whether it goes that way, the
    # mechanisms above taking what that form declines.
    complement::Bool
    # That form's limits: its rounds on the stored errors, what a run may
    # leave of its solution, and the columns that it holds.
    complementRounds::Int
    complementContraction::Float64
    complementColumns::Int
    function ConjugateGradient(tolerance::Real, maxIterations::Integer,
                               curvatureTolerance::Real,
                               preconditioner::Symbol,
                               pointwise::PointwiseFactorization,
                               stiffness::Real, coreTolerance::Real,
                               preconditionerColumns::Union{Symbol,
                                                            Integer} = :none,
                               complement::Bool = false,
                               complementRounds::Integer =
                                   _COMPLEMENT_LIMITS.rounds,
                               complementContraction::Real =
                                   _COMPLEMENT_LIMITS.contraction,
                               complementColumns::Integer =
                                   _COMPLEMENT_LIMITS.columns
                               )::ConjugateGradient
        _checkNonnegative(; tolerance, maxIterations, curvatureTolerance,
                          stiffness, coreTolerance, complementContraction,
                          complementColumns)
        _checkPreconditioner(preconditioner; auto = true)
        _checkPreconditionerColumns(preconditionerColumns)
        complementRounds >= 1 || throw(ArgumentError(
            "complementRounds must be at least 1, since the first round's " *
            "correction is the estimate that the status goes by; got " *
            "$complementRounds"))
        complementContraction <= 1 || throw(ArgumentError(
            "complementContraction must be at most 1, the whole of a run's " *
            "solution; got $complementContraction"))
        return new(tolerance, maxIterations, curvatureTolerance,
                   preconditioner, pointwise, stiffness, coreTolerance,
                   preconditionerColumns, complement, complementRounds,
                   complementContraction, complementColumns)
    end
end

"""
    SolveResult

The result of [`solve`](@ref) and [`solve!`](@ref), with its certificates:

- `x`: x⊛, or A⁻¹W for `solve(q, W)` (the shape of W).
- `status`: `:converged`; `:unsettled` (direct: the terms of x cancel, and
  refining it did not settle it, `details` below; the merged solve: a
  residual that its rounds leave above 16ε; conjugate gradients on the
  columns' complement: an estimate above their tolerance); `:notConcave`
  (direct: A has an eigenvalue below −singularTolerance·d_max, so x is a
  stationary point but not a maximizer);
  `:singular` (direct: an eigenvalue within singularTolerance·d_max of zero,
  or a breakdown, x then NaN; conjugate gradients: a right-hand side that is
  not finite, x then NaN); `:negativeCurvature` (a curvature below zero
  beyond the products' rounding), `:unresolvedCurvature` (one zero to their
  rounding, which proves nothing) or `:maxIterations` (conjugate gradients).
- `residual`: the largest over columns of ‖e‖/(‖A‖‖x‖ + ‖rhs‖), the normwise
  backward error of the error e = rhs − Ax, computed from the parts of q (the
  factored form for x⊛), with ‖A‖ = `normBound(q)` (of blocks that nothing
  joins, the merged solve takes the largest of their own bounds).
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
  columns among those kept; for the merged solve, the rank of the columns
  that its factor holds, [`DirectSolve`](@ref)); `nothing` for the
  iterative methods.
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
  Conjugate gradients report `chunks`, the number of chunks where they held
  columns chunk by chunk ([`ConjugateGradient`](@ref)), the fields below
  then composed of the chunks' (developer notes §7, "Held columns by the
  chunks"). They report `refinement` for a solve in single
  precision that they made in double (`:extended`), its terms cancelling or
  its stiff columns beyond what single precision holds, and the
  stiff columns they held (`stiffColumns`), the columns of the factored part
  in their preconditioner (`preconditionerColumns`), the wall's span
  (`wall`), and `preconditioner = :refused` where the preconditioner could
  not be held to a quadratic's equalities ([`ConjugateGradient`](@ref));
  and on the columns' complement `complement`: the `columns` held, how many
  of them were `named`, the set-up's `products`, the least `rounds` kept
  over the right-hand sides, and the largest `estimate` of the relative
  error.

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
    # By the merged solve's points (src/solve/merged/eigen.jl), the bordered
    # systems taking what they do not serve.
    merged::Bool
    # The limits of that search (`_EIGEN_LIMITS` has their defaults).
    raisedRows::Int
    openReach::Float64
    clusterColumns::Int
    # The merged solve's other limits, as DirectSolve's, for the points and
    # the counts that the search takes from it.
    denseFirst::Int
    denseRows::Int
    heldTerms::Float64
    heldEntries::Float64
    function DirectEigen(tolerance::Real, maxBisections::Integer,
                         inverseIterations::Integer, smallDiagonal::Real,
                         coreTolerance::Real,
                         pointwise::PointwiseFactorization,
                         ruleSchurLimit::Integer = _RULE_SCHUR_LIMIT,
                         smallPivot::Real = 0.0, merged::Bool = false,
                         raisedRows::Integer = _EIGEN_LIMITS.raisedRows,
                         openReach::Real = _EIGEN_LIMITS.openReach,
                         clusterColumns::Integer =
                             _EIGEN_LIMITS.clusterColumns,
                         denseFirst::Integer = _DENSE_FIRST,
                         denseRows::Integer = _DENSE_ROWS,
                         heldTerms::Real = _HELD_LIMITS.terms,
                         heldEntries::Real = _HELD_LIMITS.entries
                         )::DirectEigen
        _checkNonnegative(; tolerance, maxBisections, inverseIterations,
                          smallDiagonal, coreTolerance, ruleSchurLimit,
                          smallPivot, raisedRows, openReach, denseFirst,
                          denseRows, heldTerms, heldEntries)
        clusterColumns >= 1 || throw(ArgumentError(
            "clusterColumns must be at least 1, got $clusterColumns"))
        return new(tolerance, maxBisections, inverseIterations,
                   smallDiagonal, coreTolerance, pointwise, ruleSchurLimit,
                   smallPivot, merged, raisedRows, openReach,
                   clusterColumns, denseFirst, denseRows, heldTerms,
                   heldEntries)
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

# The definite check certified both ways from products: a search for λ_min
# from above (a Davidson method), then a certificate of the lower bound, an
# eigenvalue method from its own start. Constructor, defaults and
# documentation: src/rules/certified.jl.
struct CertifiedDavidson{S<:EigenMethod, C<:EigenMethod} <: EigenMethod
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
    # By the merged solve's counts (src/solve/merged/check.jl), the bordered
    # systems taking what they do not decide; and the bound of a point made
    # for the check, as DirectSolve's.
    merged::Bool
    amplification::Float64
    # The merged solve's limits, as DirectSolve's.
    raisedRows::Int
    denseFirst::Int
    denseRows::Int
    heldTerms::Float64
    heldEntries::Float64
    function InertiaCount(singularTolerance::Real, smallDiagonal::Real,
                          coreTolerance::Real,
                          pointwise::PointwiseFactorization,
                          ruleSchurLimit::Integer = _RULE_SCHUR_LIMIT,
                          smallPivot::Real = 0.0,
                          above::Real = 0.0, merged::Bool = false,
                          amplification::Real = 16,
                          raisedRows::Integer = _GUARD_LIMITS.raised,
                          denseFirst::Integer = _DENSE_FIRST,
                          denseRows::Integer = _DENSE_ROWS,
                          heldTerms::Real = _HELD_LIMITS.terms,
                          heldEntries::Real = _HELD_LIMITS.entries
                          )::InertiaCount
        _checkNonnegative(; singularTolerance, smallDiagonal, coreTolerance,
                          ruleSchurLimit, smallPivot, above, raisedRows,
                          denseFirst, denseRows, heldTerms, heldEntries)
        amplification >= 2 || throw(ArgumentError(
            "amplification must be at least 2, got $amplification"))
        return new(singularTolerance, smallDiagonal, coreTolerance, pointwise,
                   ruleSchurLimit, smallPivot, above, merged, amplification,
                   raisedRows, denseFirst, denseRows, heldTerms, heldEntries)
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
  rounding without a diagonal, read off a small eigenproblem). Beside rule
  parts: above, the Rayleigh quotient of `w` with an allowance for its
  rounding, and below, Kato's and Temple's bound from `w`'s residual and
  one certified count, or where no count finds the least eigenvalue alone,
  a certified count of none (developer notes §6, "A count beside rule
  parts"); λ is the quotient.
  `PreconditionedLanczos`: below, the shift of the confirming run, under
  which it found no eigenvalue, or the converged shift less the rounding of
  that run's Ritz values where that is lower (developer notes §7; −Inf
  without a confirmed fixed point); above, λ, a Rayleigh quotient.
  `SplitLanczos` and `CarriedSplit`: (ℓ, λ), the split's bound and the
  bottom Ritz value. `TwoPathDavidson`: (−Inf, λ). `InertiaCount`:
  ±singularTolerance·d_max, as its counts place λ_min, the upper one its
  option `above` where that is more.
  `ShiftInvertDavidson`: (−Inf, λ) with a rule that has no factorization;
  where every rule has one, and without rule parts, both ends from its
  vector as `DirectEigen`'s beside rule parts (above, the vector's
  Rayleigh quotient on the stored parts with its allowance; below, Kato's
  and Temple's bound with one certified count above λ), or below, where no
  count finds the least eigenvalue alone, a certified count of none.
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
  its start's `ruleVector` where the start verified the rule side, and
  held to equalities `equalityError`.
  `TwoPathDavidson`, where it verified the rule side under a vector of the
  other blocks alone: `verificationSteps`, `ruleMargin` and `ruleVector`,
  the verification's vector (a start for the next point's check beside the
  eigenvector: `ruleVector` and `lastWall` of a slot's `definiteCheck!`).
  `CertifiedDavidson`: its search's details, `searchProducts`, the
  certificate's result as `certificate` (`nothing` where the search's λ
  decided), and a split certificate's `split`. `WallComplement`:
  `wallComplement`, the span's rank, the complement's bracket (`ℓB`, `θB`),
  the span's Ritz value `θV`, the solves' status, residual, iterations and
  products, the complement check's products and vector, and `fallback`.
  `DirectEigen` with `merged`: `merged`, what its points took (developer
  notes §6, "The least eigenvalue by merged points"), and with equalities
  `equalityError`. Where a bracket comes from `w` (`DirectEigen` beside
  rule parts; `ShiftInvertDavidson` wherever its solves count, with rule
  parts and without): `enclosure`, its margin (the shift
  below which one eigenvalue certainly lies, or nothing), the allowance,
  what the lower end is (`:enclosed`; `:counted`, a shift below which a
  certified count finds none; for `DirectEigen` `:bound`, minus the bound on
  ‖A‖ where no such count was found, an estimate where a rule gives no
  `operatorNormBound`; for `ShiftInvertDavidson` `:none`, where it is
  −Inf), and for `DirectEigen` the number of certified counts.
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
