# Quadratics exports nothing: the tests import what they use, and reach
# internals as Quadratics._name.
import Quadratics
using Quadratics: BlockLayout, CarriedSplit, ComplexQuadratic,
    ConjugateGradient,
    DeviceBackend, DirectEigen, DirectSolve, FaerBackend,
    JuliaBackend, LUFactorization, LapackBackend, Lifted, LowRank,
    PointwiseCoupling, PointwiseFactorization, PointwiseStructure,
    PreconditionedLanczos, Quadratic, RuleUndefinedError, SplitLanczos,
    WallComplement, Workspace, applyA,
    applyA!, blockCount, blockRange, blockView, choleskySolve, columnQR,
    cpuBackend, definiteCheck, embed, evaluate, factorCholesky, factorLU,
    gramRange, hMul, hMul!, hPair,
    hasNormBound, hermitianEigen, hermitianEigenvalues, hermitianInertia,
    hermitianPart, hermitianPencil, homogeneousMatrix, innerProduct,
    isPositiveDefinite, lift, liftedFactor,
    linearAlgebraBackend, multiply, multiply!, normBound, pair, place, scale,
    scale!, setCPUBackend!, singularDecomposition, singularValues, solve,
    solveLU, solveTriangular, spectrumBounds, traceInner, weightedSum,
    weightedSum!, solve!, definiteCheck!, sumPlan, SumPlan, InertiaCount,
    workspaceArray, constantTerm, linearTerm, OffsetDiagonal, blockPlan,
    BlockPlan, Twice64, extendedType
using Adapt
# LinearAlgebra's eigenvalues and singular values of dense matrices in the
# high-precision types, for the references.
using GenericLinearAlgebra
using JLArrays
using LinearAlgebra
using Random
using Test

# JLArrays is GPUArrays' reference backend: it runs on the CPU but behaves like
# a GPU array. With scalar indexing disallowed, any code path that would be
# slow or illegal on a real GPU throws.
JLArrays.allowscalar(false)

# A real GPU, opted into with QUADRATICS_CUDA=true: CUDA's CuArray joins the
# backends (helpers.jl), with scalar indexing disallowed by the line
# above (the switch is GPUArrays', shared by every backend). CUDA.jl is not a
# test dependency, so that CI never installs it: run the tests from an
# environment that has it besides Quadratics and the test dependencies,
#     QUADRATICS_CUDA=true julia --project=ENV test/runtests.jl
const CUDA_TESTS = get(ENV, "QUADRATICS_CUDA", "false") == "true"
CUDA_TESTS && @eval using CUDA
CUDA_TESTS && !CUDA.functional() &&
    error("QUADRATICS_CUDA=true, but CUDA is not functional here")

# The helpers the test files share (the tiers, the backends, random
# instances and the dense references), before any of them.
include("helpers.jl")

@info "Test tier: " *
      (EXTENDED ? "extended" : DEBUGGING ? "debugging" : "standard") *
      " (QUADRATICS_DEBUGGING=true for the debugging tier, " *
      "QUADRATICS_EXTENDED=true for the extended one)"
CUDA_TESTS && @info "CuArray backend on $(CUDA.name(CUDA.device()))"
# The standard thread count of the tests (2026-12-17): four BLAS threads,
# set here and not by OPENBLAS_NUM_THREADS, which OpenBLAS caps at the
# machine's processors. Its default count is the machine's, and the count
# can steer a path (the plan's W8, "BLAS threads"), so every machine runs
# the same one and a figure that drifts means something; CI runs four Julia
# threads as well.
const TEST_THREADS = 4
BLAS.set_num_threads(TEST_THREADS)
# The processor, for reading a run of the continuous integration: its
# runners differ in their vector units, and with them the rounding of faer's
# and OpenBLAS's kernels (developer notes §8), and the thread counts.
@info "CPU: $(Sys.cpu_info()[1].model) ($(Sys.CPU_NAME)), " *
      "$(Sys.CPU_THREADS) logical processors; $(Threads.nthreads()) Julia " *
      "threads, $(BLAS.get_num_threads()) BLAS threads"
# How this process compiles, for reading a run's time, which is mostly the
# compiler's: the optimization level (CI's standard tier runs at 1,
# developer notes §9, "The tests' optimization level"), whether bounds are
# checked everywhere, as `Pkg.test` asks, and whether lines are counted for
# coverage.
@info "Julia $VERSION at -O$(Base.JLOptions().opt_level); bounds checked " *
      ("as written", "everywhere", "nowhere")[
          Base.JLOptions().check_bounds + 1] * "; coverage " *
      (Base.JLOptions().code_coverage == 0 ? "not counted" : "counted")

# The test files, in the order of a whole run. A run may name some of them,
# `Pkg.test(test_args = ["test_solve.jl"])` or, from an environment with the
# test dependencies, `julia test/runtests.jl test_solve.jl`: each runs after
# helpers.jl alone, in a testset of its own, with the testsets of the tier.
const TEST_FILES = [
    "test_quadratic.jl",       # quadratics: every operation, the devices
    "test_blocks.jl",          # blocks, factor groups, couplings, placement
    "test_mixed.jl",           # mixed real and complex quadratics
    "test_pointwise.jl",       # the pointwise part and its factorization
    "test_linalg.jl",          # the linear algebra backends
    "test_solve.jl",           # solve and definiteCheck
    "test_setups.jl",          # the solves' setups, verb by verb
    "test_blockedSolve.jl",    # the solvers on blocks and couplings
    "test_runs.jl",            # the passes over the rows in runs
    "test_blockPlan.jl",       # block plans and the block path
    "test_columnBasis.jl",     # the factored part's columns' basis
    "test_mergedSolve.jl",     # the merged solve
    "test_mergedEigen.jl",     # the least eigenvalue by its points
    "test_complement.jl",      # conjugate gradients off the columns
    "test_lagrangianNeeds.jl", # in-place solves, sum plans, counts
    "test_lagrangian.jl",      # families and the Lagrangian
    "test_barrierModel.jl",    # the wall sources' barrier model
    "test_underlying.jl",      # the full dual's operations
    "test_lifted.jl",          # lifted copies and definitions of a lift
    "test_rules.jl",           # rule parts
    "test_ruleSolve.jl",       # the solvers with rule parts
    "test_conformance.jl",     # the conformance kit for rules
    "test_ruleLagrangian.jl",  # the Lagrangian with rule parts
    "test_ruleParameter.jl",   # a rule with a parameter of its own
    "test_mixedRules.jl",      # rules on mixed layouts
    "test_ruleFields.jl",      # a rule over variable fields
    "test_ruleFamily.jl",      # a rule family and its lifted copies
    "test_retract.jl",         # retraction, the inverse of embedding
    "test_equalities.jl",      # the equalities a quadratic is held to
    "test_heldLagrangian.jl",  # the Lagrangian of a program held to them
    "test_stress.jl",          # randomized campaigns, dense references
    "test_manual.jl"]          # the manual's examples
# The files whose every testset is a battery below the checks up the chain
# (helpers.jl, the tiers): the debugging tier runs them, and so does a run
# that names them.
const DEBUGGING_FILES = [
    "test_pointwise.jl", "test_runs.jl", "test_blockPlan.jl",
    "test_lagrangianNeeds.jl", "test_rules.jl", "test_ruleSolve.jl",
    "test_ruleParameter.jl", "test_equalities.jl", "test_setups.jl",
    "test_mergedEigen.jl", "test_complement.jl"]
@assert DEBUGGING_FILES ⊆ TEST_FILES
unknown = setdiff(ARGS, TEST_FILES)
isempty(unknown) || error("no test file named $(join(unknown, ", ")); the " *
                          "files are $(join(TEST_FILES, ", "))")

const RUN_FILES = isempty(ARGS) ?
    filter(f -> DEBUGGING || !(f in DEBUGGING_FILES), TEST_FILES) :
    filter(in(ARGS), TEST_FILES)

@testset verbose = true "Quadratics" begin
    @testset "$file" for file in RUN_FILES
        include(file)
    end
end
