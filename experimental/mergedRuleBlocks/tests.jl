# Small checks of the prototype against dense references in BigFloat. Run by
# hand (README.md); CI does not run them.
include("instances.jl")

@testset "the solves and counts with 𝒫: $T" for T in (Float64, ComplexF64)
    for (name, family) in (("tests", testQuadratics(T, 3501)),
                           ("small", smallQuadratics(T, 3502)))
        for (i, q) in enumerate(family)
            bare = Quad._explicitPart(q)
            A = denseRuleA(bare; W = BigFloat)
            values = exactValues(bare)
            for σ in (0.0, 0.37)
                point = ruleBlockPoint(bare; σ)
                if point isa Symbol
                    @test minimum(abs, values .- big(σ)) <
                          1e-13 * maximum(abs, values)
                    continue
                end
                b = rnd(Xoshiro(i), T, q.n)
                x, _ = pointSolve(point, b)
                exact = (A - big(σ) * I) \ big.(b)
                @test roundings(x, exact, T) < 4
                count = pointCount(point)
                below = Base.count(<(big(σ)), values)
                @test count.low <= below <= count.high
                @test point.negativeCount == below
            end
        end
    end
end

@testset "the other readings: $options" for options in
        ((; reading = :growth), (; positive = true))
    for q in smallQuadratics(Float64, 3506)
        bare = Quad._explicitPart(q)
        point = ruleBlockPoint(bare; options...)
        point isa Symbol && continue
        x, _ = pointSolve(point)
        exact = denseRuleA(bare; W = BigFloat) \ denseLinear(bare; W = BigFloat)
        @test roundings(x, exact, Float64) < 4
        count = pointCount(point)
        @test count.low <= Base.count(<(0), exactValues(bare)) <= count.high
    end
end

@testset "the whole solve with the columns: $T" for T in (Float64,
                                                          ComplexF64)
    for q in [testQuadratics(T, 3503); smallQuadratics(T, 3504)]
        point = columnsPoint(q)
        point isa Symbol && continue
        x, _ = Quad._pointSolve(point, q; rounds = 2)
        exact = denseRuleA(q; W = BigFloat) \ denseLinear(q; W = BigFloat)
        @test roundings(x, exact, T) < 8
    end
end

@testset "the package's refusals" begin
    rng = Xoshiro(3505)
    q = ruleQuadratic(rng, Float64; kind = :operator, groups = false)
    # No factorization: solved by MINRES, not counted.
    plain = ruleQuadratic(rng, Float64; kind = :operator, groups = false,
                          factorization = false)
    point = ruleBlockPoint(plain)
    @test point.negativeCount === nothing && Quad._setupInexact(point)
    @test_throws RuleUnsupportedError pointCount(point)
    # Couplings between two rule blocks do not compose.
    m = 4
    rule = DenseRule(randomHermitian(rng, Float64, m))
    ϑ = DiagonalParameter(randn(rng, m))
    two = Quadratic(2m; D = ones(2m), blockSizes = [m, m],
                    rules = [RuleTerm(1, rule, ϑ), RuleTerm(2, rule, ϑ)],
                    couplings = PointwiseCoupling(1, 2, ones(m)))
    @test_throws RuleCouplingError ruleBlockPoint(two)
end
