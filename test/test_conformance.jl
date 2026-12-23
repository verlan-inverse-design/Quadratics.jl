# Tests for the conformance kit (src/rules/conformance.jl): the reference
# rules pass it (in the standard tier once, on the CPU; in the debugging
# tier on the CPU and JLArrays), and in the extended tier a rule from
# the minimal interface passes it and each kind of broken rule fails the
# check meant to catch it (every such rule compiles the kit anew: three
# minutes for twelve assertions about the kit itself).
# The helpers (randomHermitian, randomPortBlocks, ProductsOnlyRule) are in
# helpers.jl.

failed(report) = Set(check.name for check in report.checks if !check.passed)

# The standard tier checks the kit once, on the CPU at one setting of each
# rule; the debugging tier on every backend at every setting.
@testset "conformance kit: the reference rules pass: $(B.name), $T" for
        B in (DEBUGGING ? BACKENDS : BACKENDS[1:1]), T in B.eltypes
    rng = Xoshiro(600)
    m = 7
    for factorization in (DEBUGGING ? (true, false) : (true,)),
        preconditioner in (DEBUGGING ? (:spectral, :diagonal, :identity) :
                                       (:spectral,))
        rule = B.to(DenseRule(randomHermitian(rng, T, m); factorization,
                              preconditioner))
        report = checkRule(rule, B.to(DiagonalParameter(1.3, randn(rng, m)));
                           σ = 0.4, rng)
        @test report.passed
        report.passed || @info "DenseRule" factorization preconditioner report
        @test :shiftInvertEigen in Set(check.name for check in report.checks)
        prule = B.to(DensePortRule(rnd(rng, T, m, m), rnd(rng, T, m, m);
                                   factorization, preconditioner))
        report = checkRule(prule, B.to(PortParameter(randomPortBlocks(
            rng, T, m, 3))); σ = -0.3, rng)
        @test report.passed
        report.passed ||
            @info "DensePortRule" factorization preconditioner report
        names = Set(check.name for check in report.checks)
        @test :ports in names
        # A complex rule runs the mixed checks too: realified at an improper
        # parameter, and beside a real block in a mixed quadratic.
        if T <: Complex
            @test :realifiedProducts in names && :mixedSolve in names
            @test :improperPreconditioner in names
            @test (:improperFactorization in names) == factorization
            @test (:mixedCounts in names) == factorization
        end
    end
end

DEBUGGING &&
@testset "conformance kit: Float32 rules pass: $(B.name), $T" for
        B in SINGLE_BACKENDS, T in singleTypes(B)
    # The eigenvalue checks take the tolerance their type resolves (at 10⁻⁹,
    # below Float32's resolution, a Float32 DenseRule failed them).
    rng = Xoshiro(602)
    m = 7
    resolvable = Float64(eps(Float32))^(2 / 3)
    for factorization in (true, false), preconditioner in (:spectral, :diagonal)
        rule = B.to(DenseRule(randomHermitian(rng, T, m); factorization,
                              preconditioner))
        report = checkRule(rule, B.to(DiagonalParameter(
            1.3f0, randn(rng, Float32, m))); σ = 0.4, rng)
        @test report.passed
        report.passed || @info "DenseRule" factorization preconditioner report
        thresholds = [check.threshold for check in report.checks
                      if check.name in (:coupledEigen, :shiftInvertEigen)]
        @test length(thresholds) == 2 &&
              all(≈(100 * resolvable), thresholds)
        prule = B.to(DensePortRule(rnd(rng, T, m, m), rnd(rng, T, m, m);
                                   factorization, preconditioner))
        report = checkRule(prule, B.to(PortParameter(randomPortBlocks(
            rng, T, m, 3))); σ = -0.3, rng)
        @test report.passed
        report.passed ||
            @info "DensePortRule" factorization preconditioner report
    end
    # In Float64 and above the eigenvalue checks keep 10⁻⁹ and 10⁻⁷.
    @test Quadratics._eigenCheckTolerances(Float64) ==
          (tolerance = 1e-9, threshold = 1e-7)
    @test Quadratics._eigenCheckTolerances(Double64) ==
          (tolerance = 1e-9, threshold = 1e-7)
end

# Broken rules, each with one defect.

# Not Hermitian: R₀ with an antisymmetric part.
struct SkewedRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::SkewedRule, X) = multiply!(Y, rule.R₀, X)

# Not linear in its parameter: the weight enters squared.
struct SquaredWeightRule{TM} <: RulePart
    R₀::TM
end
function Quadratics.applyRule!(Y, rule::SquaredWeightRule, ϑ, X)
    multiply!(Y, rule.R₀, X)
    Y .= ϑ.weight^2 .* Y .+ ϑ.d .* X
    return Y
end

# A port whose adjoint is not its adjoint.
struct WrongAdjointRule{TM} <: PortRule
    L::TM
end
Quadratics.portCount(::WrongAdjointRule) = 2
Quadratics.applyPort!(Y, rule::WrongAdjointRule, j, X) =
    multiply!(Y, rule.L, X)
Quadratics.applyPortAdjoint!(Y, rule::WrongAdjointRule, j, X) =
    multiply!(Y, transpose(rule.L) .+ 0.1 .* rule.L, X)

# Preconditioners: indefinite, and not a linear map (it normalizes).
struct IndefinitePreconditionerRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::IndefinitePreconditionerRule, X) =
    multiply!(Y, rule.R₀, X)
struct NegatingPreconditioner end
LinearAlgebra.ldiv!(Y, ::NegatingPreconditioner, X) = (Y .= .-X)
Quadratics.rulePreconditioner(::IndefinitePreconditionerRule, ϑ, σ) =
    NegatingPreconditioner()

struct NonlinearPreconditionerRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::NonlinearPreconditionerRule, X) =
    multiply!(Y, rule.R₀, X)
struct NormalizingPreconditioner end
LinearAlgebra.ldiv!(Y, ::NormalizingPreconditioner, X) = (Y .= X ./ norm(X))
Quadratics.rulePreconditioner(::NonlinearPreconditionerRule, ϑ, σ) =
    NormalizingPreconditioner()

# A factorization with the wrong inertia, and one that perturbs a pivot.
struct WrongInertiaRule{TR} <: OperatorRule
    inner::TR
end
Quadratics.applyOperator!(Y, rule::WrongInertiaRule, X) =
    Quadratics.applyOperator!(Y, rule.inner, X)
Quadratics.hasRuleFactorization(::WrongInertiaRule) = true
struct WrongInertia{F}
    inner::F
end
Quadratics.ruleFactorization(rule::WrongInertiaRule, ϑ, σ) =
    WrongInertia(Quadratics.ruleFactorization(rule.inner, ϑ, σ))
LinearAlgebra.ldiv!(Y, F::WrongInertia, X) = ldiv!(Y, F.inner, X)
Quadratics.ruleInertia(F::WrongInertia) =
    (i = Quadratics.ruleInertia(F.inner); (i[1] + 1, i[2] - 1, i[3]))
Quadratics.perturbedPivots(::WrongInertia) = 0

# An improper factorization that factors the proper part alone, ignoring
# the improper part it claims to take.
struct IgnoresImproperRule{TR} <: PortRule
    inner::TR
end
Quadratics.portCount(rule::IgnoresImproperRule) = portCount(rule.inner)
Quadratics.applyPort!(Y, rule::IgnoresImproperRule, j, X) =
    Quadratics.applyPort!(Y, rule.inner, j, X)
Quadratics.applyPortAdjoint!(Y, rule::IgnoresImproperRule, j, X) =
    Quadratics.applyPortAdjoint!(Y, rule.inner, j, X)
Quadratics.hasRuleFactorization(::IgnoresImproperRule) = true
Quadratics.hasImproperFactorization(::IgnoresImproperRule) = true
Quadratics.ruleFactorization(rule::IgnoresImproperRule, ϑ, σ) =
    ruleFactorization(rule.inner, Quadratics._properPart(ϑ), σ)
Quadratics.rulePreconditioner(rule::IgnoresImproperRule, ϑ, σ) =
    rulePreconditioner(rule.inner, Quadratics._properPart(ϑ), σ)

# A rule known by its products whose preconditioner at improper parameters
# is negative definite.
struct NegativeImproperRule{TR} <: PortRule
    inner::TR
end
Quadratics.portCount(rule::NegativeImproperRule) = portCount(rule.inner)
Quadratics.applyPort!(Y, rule::NegativeImproperRule, j, X) =
    Quadratics.applyPort!(Y, rule.inner, j, X)
Quadratics.applyPortAdjoint!(Y, rule::NegativeImproperRule, j, X) =
    Quadratics.applyPortAdjoint!(Y, rule.inner, j, X)
Quadratics.hasImproperPreconditioner(::NegativeImproperRule) = true
struct NegatedPreconditioner{TM}
    inner::TM
end
LinearAlgebra.ldiv!(Y, M::NegatedPreconditioner, X) =
    (ldiv!(Y, M.inner, X); Y .*= -1)
Quadratics.rulePreconditioner(rule::NegativeImproperRule, ϑ, σ) =
    ϑ isa ImproperParameter ?
    NegatedPreconditioner(rulePreconditioner(rule.inner, ϑ, σ)) :
    rulePreconditioner(rule.inner, ϑ, σ)

# A rule that claims a preconditioner at improper parameters but has a
# method for its own parameter alone: an improper one falls to the
# package's default, the identity.
struct ClaimsImproperRule{TR} <: PortRule
    inner::TR
end
Quadratics.portCount(rule::ClaimsImproperRule) = portCount(rule.inner)
Quadratics.applyPort!(Y, rule::ClaimsImproperRule, j, X) =
    Quadratics.applyPort!(Y, rule.inner, j, X)
Quadratics.applyPortAdjoint!(Y, rule::ClaimsImproperRule, j, X) =
    Quadratics.applyPortAdjoint!(Y, rule.inner, j, X)
Quadratics.hasImproperPreconditioner(::ClaimsImproperRule) = true
Quadratics.rulePreconditioner(rule::ClaimsImproperRule, ϑ::PortParameter,
                              σ) =
    rulePreconditioner(rule.inner, ϑ, σ)

# A norm bound below the norm.
struct SmallBoundRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::SmallBoundRule, X) =
    multiply!(Y, rule.R₀, X)
Quadratics.operatorNormBound(rule::SmallBoundRule) = opnorm(rule.R₀) / 10

EXTENDED && @testset "conformance kit: broken rules fail their checks" begin
    rng = Xoshiro(601)
    m = 6
    R₀ = randomHermitian(rng, Float64, m)
    ϑ = DiagonalParameter(1.2, 4 .+ rand(rng, m))
    skew = randn(rng, m, m)
    skewed = SkewedRule(R₀ .+ 0.1 .* (skew .- skew'))
    @test :hermitian in failed(checkRule(skewed, ϑ))
    @test :linear in failed(checkRule(SquaredWeightRule(R₀), ϑ))
    pϑ = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    @test :ports in failed(checkRule(WrongAdjointRule(randn(rng, m, m)), pϑ))
    @test :preconditioner in failed(checkRule(
        IndefinitePreconditionerRule(R₀), ϑ))
    @test :preconditionerLinear in failed(checkRule(
        NonlinearPreconditionerRule(R₀), ϑ))
    @test :inertia in failed(checkRule(WrongInertiaRule(DenseRule(R₀)), ϑ;
                                       σ = 0.5))
    @test :perturbedPivots in failed(checkRule(PerturbingRule(DenseRule(R₀)),
                                               ϑ))
    @test :normBound in failed(checkRule(SmallBoundRule(R₀), ϑ))
    # A complex rule whose improper factorization ignores the improper part
    # fails the mixed checks' factorization (its solves, and its counts,
    # which are the complex form's, not in real dimensions); one that
    # factors proper parameters only passes, its mixed checks by MINRES.
    cϑ = PortParameter(randomPortBlocks(rng, ComplexF64, m, 2))
    port = DensePortRule(randn(rng, ComplexF64, m, m))
    @test [:improperFactorization, :improperInertia] ⊆
          failed(checkRule(IgnoresImproperRule(port), cϑ))
    @test checkRule(ProperOnlyRule(port), cϑ).passed
    # A rule known by its products may precondition improper parameters
    # (hasImproperPreconditioner), and the kit checks that preconditioner,
    # and that it is the rule's own: one with a method for its own
    # parameter alone gets the identity there, and fails.
    @test :improperPreconditioner in
          failed(checkRule(NegativeImproperRule(port), cϑ))
    @test failed(checkRule(ClaimsImproperRule(port), cϑ)) ==
          Set([:improperPreconditioner])
    # The minimal interface (products only) passes, with an estimated norm.
    report = checkRule(ProductsOnlyRule(R₀), ϑ)
    @test report.passed
    @test occursin("estimate", only(c for c in report.checks
                                    if c.name === :normBound).detail)
    # The report prints as a table.
    @test occursin("RuleReport: passed", sprint(show, report))
    @test occursin("FAIL", sprint(show, checkRule(SquaredWeightRule(R₀), ϑ)))
end

DEBUGGING &&
@testset "conformance kit: the MINRES route keeps the rule's optional \
          methods" begin
    # The kit withholds a rule's factorization by a wrapper, which must
    # forward everything else: the witnesses that start the Davidson
    # methods, the ports' diagonals and column norms, whether the norm is a
    # bound (an estimate stays one through the wrapper's own ruleNormBound),
    # and whether the preconditioner takes improper parameters (so that the
    # kit's MINRES runs precondition as the rule does in a quadratic).
    rng = Xoshiro(602)
    m = 7
    withheld(rule) = Quadratics._WithoutFactorization(rule)
    circulant = CirculantRule(m, true)
    ϑ = DiagonalParameter(-0.5, zeros(m))
    @test Quadratics.ruleWitnesses(withheld(circulant), ϑ, 1) ==
          Quadratics.ruleWitnesses(circulant, ϑ, 1)
    port = DiagonalKnowingPortRule(randn(rng, m, m))
    @test Quadratics.portDiagonal(withheld(port), 2) == diag(port.L)
    @test Quadratics.portColumnNorms(withheld(port), 2) ==
          Quadratics.portColumnNorms(port, 2)
    R₀ = randomHermitian(rng, Float64, m)
    estimated, bounded = ProductsOnlyRule(R₀), DenseRule(R₀)
    @test !Quadratics._ruleBounded(withheld(estimated), ϑ)
    @test Quadratics._ruleBounded(withheld(bounded), ϑ)
    @test Quadratics.hasImproperPreconditioner(withheld(bounded)) &&
          !Quadratics.hasImproperPreconditioner(withheld(port)) &&
          !Quadratics.hasImproperFactorization(withheld(bounded))
end
