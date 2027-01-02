"""
    Quadratics

Quadratics and the Lagrangians of quadratically constrained programs (QCQPs),
for precise dual solvers. A quadratic

    q(x) = c + 2 Re(bᴴx) − xᴴAx,   A = D + Ξ + U C Uᴴ,

keeps its constant, linear, diagonal, pointwise-coupled and factored parts
apart, with rule parts (operators known only through user code) on blocks of
their own, so that its solves and definiteness checks use the structure and
report their certificates. Quadratics combine by
weighted sums into Lagrangians, which are assembled, solved and checked at
several multiplier points at once, with the certificates of the dual.

The module exports nothing and declares its interface `public`:

    import Quadratics as Quad
    result = Quad.solve(q)

    using Quadratics: Quadratic, solve

The manual (`docs/manual.md`, its chapters in `docs/manual/`) describes the
interface; the developer notes (`docs/developer-notes.md`, their pages in
`docs/developer-notes/`) the design and the measurements behind it. The
conventions, in brief: maximization (q is maximized, the dual minimized);
camelCase, with Greek letters and capitals for matrices as in the notes; every
type and operation works with GPU arrays; every struct is in `src/types/`.
"""
module Quadratics

using Adapt
using Compat: @compat
using GPUArraysCore: AbstractGPUArray, AbstractGPUArrayStyle, AnyGPUArray
using Libdl
using LinearAlgebra
using MultiFloats: Float64x2, Float64x4
using Random: Random, AbstractRNG, Xoshiro, randn, randn!
using SuiteSparse_jll: libamd

# Every struct and abstract type, with its fields and the type aliases they
# use, a file a layer in the order in which the types build on each other.
# How each is built and used is documented with its constructors and
# operations, in the source files named at the head of its file. Types
# without a leading underscore are public; the others hold the internal
# state of the algorithms.
include("types/linalg.jl")           # the linear algebra backends
include("types/workspace.jl")        # workspaces
include("types/blocks.jl")           # blocks and couplings
include("types/rules.jl")            # rule parts
include("types/quadratic.jl")        # quadratics
include("types/placement.jl")        # weighted sums
include("types/pointwise.jl")        # the pointwise part
include("types/blockPlan.jl")        # block plans
include("types/methods.jl")          # the methods and their results
include("types/equalities.jl")       # a quadratic held to equalities
include("types/direct.jl")           # the direct methods' state
include("types/wall.jl")             # the wall's span
include("types/columnBasis.jl")      # the columns' basis
include("types/merged.jl")           # the merged solve's state
include("types/mergedEigen.jl")      # and its least eigenvalue's
include("types/iterative.jl")        # the state of the methods by products
include("types/families.jl")         # constraint families
include("types/barrierModel.jl")     # the barrier model
include("types/lagrangian.jl")       # the Lagrangian

# The layers, each on those before it: the linear algebra pipelines, the
# quadratic, the direct methods, their compositions (a block plan's chunks
# and border, the wall's span), the methods by products, the rule parts,
# and the Lagrangian. Rule parts are reached from the layers before them
# through hooks that ask `q.rules === nothing` first (developer notes §11),
# and the entry points of the solves dispatch to the compositions.

# The linear algebra pipelines behind one interface.
include("linalg/backends.jl")        # the interface and the backend's choice,
include("linalg/faer.jl")            # faer,
include("linalg/lapack.jl")          # LAPACK,
include("linalg/twice.jl")           # twice Float64's precision as a number,
include("linalg/julia.jl")           # plain Julia
include("linalg/device.jl")          # and the devices,
include("linalg/arrays.jl")          # array helpers: copies and lazy sums,
include("linalg/extended.jl")        # twice the working precision,
include("linalg/rows.jl")            # arrays over the rows,
include("linalg/subspace.jl")        # orthonormal blocks, Rayleigh–Ritz,
include("linalg/largestEigenvalue.jl") # a largest eigenvalue, proven,
include("linalg/inertiaCertificate.jl") # an LBLᴴ factorization's inertia,
include("linalg/pivotedFactor.jl")   # a core's factorization
include("linalg/twoByTwo.jl")        # and the 2 × 2 kernels

# The quadratic.
include("workspace.jl")              # the storage the solvers reuse,
include("blocks.jl")                 # blocks and couplings,
include("quadratic/factored.jl")     # the factored part,
include("quadratic/equalities.jl")   # the equalities' projector,
include("quadratic/construct.jl")    # the constructors,
include("quadratic/operations.jl")   # the value, the pairing, the products,
include("quadratic/bounds.jl")       # the norm and spectrum bounds,
include("quadratic/reference.jl")    # the trace and dense forms,
include("mixed.jl")                  # mixed real and complex quadratics,
include("placement.jl")              # weighted sums,
include("retract.jl")                # retraction,
include("pointwise.jl")              # the pointwise part's factorization,
include("linalg/sparseLBL.jl")       # sparse by fronts from its layout,
include("blockPlan.jl")              # and how the direct methods split blocks

# The direct methods.
include("solve/interface.jl")        # solve and definiteCheck, their entries,
include("solve/methods.jl")          # the methods' options
include("solve/defaults.jl")         # and the defaults by structure,
include("solve/setups.jl")           # what a solve's setup answers,
include("solve/certificates.jl")     # what every result reports,
include("solve/columnBasis.jl")      # the factored part's columns' basis,
include("solve/compression.jl")      # the compression
include("solve/bordered.jl")         # and the bordered systems,
include("solve/stages.jl")           # their passes over the rows in runs,
include("solve/formation.jl")        # the bound of their formation,
include("solve/refinement.jl")       # the refinement in extended precision,
include("solve/direct/shifts.jl")    # the shifted systems of a call,
include("solve/direct/solve.jl")     # the solve,
include("solve/direct/check.jl")     # the minimum eigenvalue and the counts,
include("solve/direct/noDiagonal.jl") # λ_min without a diagonal,
include("solve/direct/range.jl")     # the range by powers of two
include("solve/splitSolve.jl")       # and the solve of given columns

# The merged solve: the columns' basis and their factor as one.
include("solve/merged/solve.jl")     # a quadratic's point,
include("solve/merged/form.jl")      # the groups on the basis,
include("solve/merged/factor.jl")    # the columns' factor,
include("solve/merged/point.jl")     # the point at a diagonal, its guard,
include("solve/merged/apply.jl")     # the solve at a point, its rounds,
include("solve/merged/count.jl")     # the count's certificate,
include("solve/merged/dense.jl")     # the dense solve,
include("solve/merged/setup.jl")     # the solve's setup
include("solve/merged/check.jl")     # and the check by its counts

# Their compositions.
include("chunks.jl")                 # the chunks of a block plan at a call,
include("solve/chunked.jl")          # the direct methods by chunks,
include("solve/border.jl")           # with a border: its system and solves,
include("solve/borderCount.jl")      # its count,
include("solve/shifts.jl")           # the structure at a count's shifts
include("solve/borderCheck.jl")      # and its checks,
include("solve/borderBounds.jl")     # a factored part's extremes by them,
include("solve/wall.jl")             # and the wall's span eliminated
include("solve/merged/span.jl")      # by the merged solve too,
include("solve/merged/eigen.jl")     # and its least eigenvalue

# The methods by products.
include("solve/iterative/cg.jl")     # conjugate gradients,
include("solve/iterative/kept.jl")   # their set-up kept,
include("solve/iterative/preconditioners.jl") # their preconditioners,
include("solve/iterative/stiff.jl")  # the stiff columns held,
include("solve/iterative/lanczos.jl") # preconditioned Lanczos,
include("solve/restricted.jl")       # equalities by products,
include("solve/wallProducts.jl")     # the wall's span by products,
include("solve/iterative/complement.jl") # the columns' complement,
include("solve/iterative/chunked.jl") # the held columns by chunks,
include("splitCertificate.jl")       # the split certificate of λ_min
include("wallComplement.jl")         # and the check on the wall's complement

# Rule parts.
include("rules/interface.jl")        # the interface,
include("rules/structure.jl")        # how they meet the other parts,
include("rules/products.jl")         # their products in the operations,
include("rules/realified.jl")        # complex rules on mixed quadratics,
include("rules/reference.jl")        # the reference rules,
include("rules/placement.jl")        # the rule terms of a sum,
include("rules/coupled.jl")          # the direct methods with rule parts,
include("rules/merged.jl")           # the merged solve with them,
include("rules/enclosure.jl")        # the bracket of λ_min with them,
include("rules/iterative.jl")        # and for rules without factorizations,
include("rules/davidson.jl")         # the two-path Davidson method,
include("rules/shiftInvert.jl")      # shift-and-invert Davidson,
include("rules/certified.jl")        # the check certified both ways,
include("rules/norms.jl")            # a Lagrangian's kept rule norms
include("rules/conformance.jl")      # and the conformance kit

# The Lagrangian.
include("qcqp/families/family.jl")   # constraint families
include("qcqp/families/pointwise.jl") # and the built-in structures: the
include("qcqp/families/product.jl")  # diagonal and pointwise families, the
include("qcqp/families/scalar.jl")   # product and definition families, a
include("qcqp/families/rule.jl")     # scalar constraint, the rule family
include("qcqp/families/lifted.jl")   # and the lifted family,
include("qcqp/lagrangian.jl")        # the type and its shared state,
include("qcqp/slots.jl")             # the operations on an evaluation slot,
include("qcqp/slotCertificates.jl")  # the bounds behind its certificates,
include("qcqp/setups.jl")            # what a caller keeps of its solves,
include("qcqp/assembly.jl")          # the assembly of the sums,
include("qcqp/walls.jl")             # the wall sources' recombination and
                                     # Grams,
include("qcqp/underlying.jl")        # the full dual's operations,
include("qcqp/barrierModel.jl")      # and the barrier model

# =============================================================================
# The public interface
# =============================================================================
#
# Building quadratics (objectives, constraints, Lagrangians), evaluating and
# combining them, and the dual solves with their certificates: the names meant
# to stay. They are declared public (`@compat public`, a no-op on Julia 1.10,
# which has no `public`) rather than exported, so callers qualify them or
# import what they use. The comment above each group names the file that
# defines it; every type is in src/types/.

# Quadratics and their parts.
#   Quadratic, ComplexQuadratic, OffsetDiagonal  src/quadratic/construct.jl
#   LowRank                                       src/quadratic/factored.jl
#   the equalities a quadratic is held to: Equalities, isEquality,
#   equalityCount, equalityErrors, equalityProjector,
#   ontoEqualities!, EqualityProjector           src/quadratic/factored.jl
#   PointwiseCoupling                                     src/blocks.jl
#   RuleTerm and the built-in rules' parameters           src/rules/interface.jl
#   ImproperParameter                                     src/rules/realified.jl
@compat public Quadratic, ComplexQuadratic, LowRank, OffsetDiagonal,
               Equalities, isEquality, equalityCount, equalityErrors,
               equalityProjector, ontoEqualities!, EqualityProjector,
               PointwiseCoupling, RuleTerm, DiagonalParameter, PortParameter,
               ImproperParameter

# Rule parts: operators known only through their own code, and what a rule
# provides (required: applyRule!, or applyOperator! for an OperatorRule, or
# portCount, applyPort! and applyPortAdjoint! for a PortRule; optional, by
# traits: rulePreconditioner, ruleFactorization with ruleInertia and
# perturbedPivots, the norm bounds), the parameter's protocol (parameterSize,
# absorbsPorts, absorb!, combineParameters!; optional: parameterArrays), the
# reference rules, and the structured errors; for complex rules on mixed
# quadratics, the traits of rules that factor and precondition improper
# parameters.
#   the interface                                         src/rules/interface.jl
#   hasImproperFactorization, hasImproperPreconditioner   src/rules/realified.jl
#   DenseRule, DensePortRule                              src/rules/reference.jl
@compat public RulePart, OperatorRule, PortRule, RuleParameter
@compat public applyRule!, applyOperator!, portCount, applyPort!,
               applyPortAdjoint!, rulePreconditioner, hasRuleFactorization,
               ruleFactorization, ruleInertia, perturbedPivots, backwardError,
               operatorNormBound, operatorDiagonal, portNormBound,
               ruleNormBound, ruleWitnesses, portDiagonal, portColumnNorms,
               hasImproperFactorization, hasImproperPreconditioner
@compat public parameterSize, absorbsPorts, absorb!, combineParameters!,
               parameterArrays
@compat public DenseRule, DensePortRule, RuleCouplingError,
               RuleUnsupportedError
#   checkRule, RuleReport (the conformance kit)         src/rules/conformance.jl
@compat public checkRule, RuleReport

# The blocks of the variable, their fields (mixed real and complex
# quadratics), and an array over them as coordinates or realified rows.
#                                                          src/blocks.jl
@compat public blockCount, blockRange, blockView, blockSize, blockField,
               isMixed, realified, coordinates

# Evaluation: the value q(x), the pairing with the moment matrix of a point and
# its fields, and the constant and linear coefficient of q as a polynomial,
# whatever its storage.                        src/quadratic/operations.jl
@compat public evaluate, pair, constantTerm, linearTerm

# Combination: weighted sums (Lagrangians) and their plans, scaling, placement
# into a larger set of blocks (src/placement.jl) and retraction from one
# (src/retract.jl).
@compat public weightedSum, weightedSum!, sumPlan, SumPlan, scale, scale!,
               place, PlacedQuadratic, embed, retract

# Solving with A and checking its definiteness, with certificates.
#   solve(!), definiteCheck(!), the methods, their results src/solve/
#   PointwiseFactorization (an option of every method)     src/pointwise.jl
#   Workspace, workspaceArray (storage reused across calls) src/workspace.jl
@compat public solve, solve!, definiteCheck, definiteCheck!
#   blockPlan, BlockPlan (how the direct methods split a quadratic's blocks
#   into chunks, an option of every call)               src/blockPlan.jl
@compat public blockPlan, BlockPlan
@compat public DirectSolve, ConjugateGradient, DirectEigen,
               PreconditionedLanczos, InertiaCount, PointwiseFactorization
#   withFields (a method with some of its options replaced)
#                                                       src/solve/methods.jl
@compat public withFields
#   SplitLanczos (the split certificate), CarriedSplit (that certificate
#   carried from a nearby operator)                     src/splitCertificate.jl
#   WallComplement (the check on the wall's complement) src/wallComplement.jl
#   TwoPathDavidson (with rule parts)                      src/rules/davidson.jl
#   ShiftInvertDavidson (any quadratic)                 src/rules/shiftInvert.jl
#   CertifiedDavidson (with rule parts, the default by structure)
#                                                       src/rules/certified.jl
@compat public SplitLanczos, CarriedSplit, WallComplement, TwoPathDavidson,
               ShiftInvertDavidson, CertifiedDavidson
@compat public SolveResult, EigenResult, Workspace, workspaceArray

# The Lagrangian L(λ, ν) = q₀ + Σ_f (Σᵢ λ_{f,i} R_{f,i} + Σⱼ ν_{f,j} Q_{f,j})
# of an objective and constraint families, each with one or more
# representatives (its instances) and one or more compressed constraints (its
# stores).
#   the families and the built-in structures              src/qcqp/families/
#   the type, its accessors (blockPlan(L) among them, public above), the
#   operations on its shared state, and embedding it into a larger layout
#   and retracting it from one (embed and retract, above)
#                                                         src/qcqp/lagrangian.jl
#   the operations on an evaluation slot: those below, and the methods of
#   solve! and definiteCheck! (public above) for a slot, with
#   solve!(Z, L, k, G) for a caller's right-hand sides    src/qcqp/slots.jl
@compat public ConstraintFamily, DiagonalFamily, ProductFamily,
               ScalarConstraint, PointwiseFamily, RuleFamily, LiftedFamily,
               DefinitionFamily
@compat public Lagrangian, StaleEvalSlotError, SolveSetup
@compat public currentEvalSlot, quadratic, moments, multipliers,
               multiplierIndices, activeMultipliers, labels, definiteness,
               wallDirection, wallSources, wallCapacity
@compat public updateRepresentative!, compress!, addWallSource!,
               removeWallSource!, growWalls!, setWallMagnitudes!, accept!
@compat public setMultipliers!, assemble!, certificates, DualCertificates,
               gradient!, errors!, hessianColumns!, directionQuadratic!,
               wallSpan, holdsBasis
#   the wall sources recombined without a solve, their Grams and Ritz pairs,
#   the fields' cross pairings with the underlying constraints, and the
#   moment's columns paired with each of them
#                                                         src/qcqp/walls.jl
@compat public recombineWallSources!, wallGrams, wallRitz, crossPairings!,
               pairings!
#   the full dual, in the underlying multipliers: the quadratic of a
#   direction in them, the derivative of a family's point errors along a
#   motion of the moment's factor, and the norms of their gradients there
#                                                    src/qcqp/underlying.jl
@compat public underlyingQuadratic!, errorsAlong!, gradientNorms!
#   the barrier model, an option of the Lagrangian: a memory of wall
#   directions on the host, the sources as combinations of it, its response
#   to a wall, and the operations that keep the barrier accurate and of low
#   rank (barrierModel, the accessor, in src/qcqp/lagrangian.jl)
#                                                 src/qcqp/barrierModel.jl
@compat public BarrierOptions, BarrierModel, BarrierReport, setBarrier!,
               barrierModel, updateBarrier!, recentreWalls!, shrinkWalls!,
               barrierBudget, wallCoverage, consolidateWalls!, barrierReport

# Moving a quadratic, or any array, between host and device: Adapt.adapt,
# reachable as Quadratics.adapt (the methods for this module's types are
# with their code: src/quadratic/, src/blocks.jl, src/pointwise.jl,
# src/rules/ and src/qcqp/families/).
@compat public adapt

# Twice a type's precision, the type of the computations that the working
# precision's rounding would decide, and Float64's, the double-double tier,
# a working type of its own.       src/linalg/extended.jl, src/linalg/twice.jl
@compat public extendedType, Twice64

# The linear algebra backend for CPU arrays: faer (the default) or LAPACK.
#                                                         src/linalg/backends.jl
@compat public setCPUBackend!, cpuBackend, FaerBackend, LapackBackend

# =============================================================================
# Lower-level names
# =============================================================================
#
# The machinery under the interface, public for the tests, the experiments and
# the port to dolphindes. It may change as the solvers do.

# The homogeneous form: lifted arrays, their pairing and the product with Q̂,
# the trace inner product, and the dense Q̂ (tests and small examples only).
#               src/quadratic/operations.jl and src/quadratic/reference.jl
@compat public Lifted, lift, liftedFactor, hPair, hMul, hMul!, traceInner,
               homogeneousMatrix

# The operator A, the primitive of the iterative methods, the bound on ‖A‖
# that scales the tolerances, the bounds of its spectrum from its structure,
# and whether they are bounds (with rule parts).
#                  src/quadratic/operations.jl and src/quadratic/bounds.jl
@compat public applyA, applyA!, normBound, spectrumBounds, hasNormBound

# The structure behind blocks, rules and the pointwise part.
#   BlockLayout, RuleUndefinedError                        src/blocks.jl
#   PointwiseStructure                                     src/pointwise.jl
@compat public BlockLayout, RuleUndefinedError, PointwiseStructure

# The abstract types of the methods.               src/types/methods.jl
@compat public SolveMethod, EigenMethod

# The linear algebra pipelines, behind one interface.      src/linalg/
@compat public LinearAlgebraBackend, DeviceBackend, JuliaBackend,
               linearAlgebraBackend, LUFactorization
@compat public multiply, multiply!, innerProduct, solveLU, factorLU,
               solveTriangular, choleskySolve, isPositiveDefinite,
               hermitianEigen, hermitianEigenvalues, hermitianInertia,
               hermitianPart, gramRange, hermitianPencil,
               singularDecomposition, singularValues, factorCholesky,
               columnQR

# The CPU backend, chosen at every load (faer's library may be built after
# precompilation): the one QUADRATICS_CPU_BACKEND names, and otherwise faer
# where its library is built and LAPACK where it is not (developer notes §8).
__init__()::Nothing = (_cpuBackend[] = _cpuBackendFromEnvironment(); nothing)

end # module
