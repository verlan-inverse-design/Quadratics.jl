# The checks of this folder's prototype against dense references, run by
# hand (CI does not run them):
#
#     julia --project=ENV experimental/mergedDavidson/tests.jl
include(joinpath(@__DIR__, "references.jl"))
using Quadratics: _countBelow, _packageSolve, _packageQuadratic, blockPlan
const LeastEigen = MergedDavidson.MergedEigen

# A package side's systems on merged points.
merged(Qy, T; options...)::_ShiftedSystems = onMergedPoints(
    () -> _ShiftedSystems(Qy, TwoPathDavidson(T), Workspace()); options...)

@testset "solves and counts at a shift ($T, couplings: $couplings)" for
        T in TYPES, couplings in (false, true)
    Qy = _packageQuadratic(longInstance(34_901, T, 24; couplings))
    d, reference = Quadratics._rowsDiagonal(Qy), packageReference(Qy)
    B = rnd(Xoshiro(34_902), T, Qy.n, 3)
    systems = merged(Qy, T)
    # Below the diagonal, inside it, at an entry of it, above it, and on
    # either side of the least eigenvalue.
    λ = Float64(first(reference.values))
    for σ in (minimum(d) - 1, sum(d) / length(d), d[3], maximum(d) + 1,
              λ - 1e-9, λ + 1e-9)
        count_, Z = _packageSolve(systems, Qy, B, σ, Workspace())
        @test judged(count_, reference.below(σ)) === :right
        @test judged(_countBelow(systems, σ), reference.below(σ)) === :right
        condition = Float64(maximum(abs, reference.values .- big(σ)) /
                            minimum(abs, reference.values .- big(σ)))
        @test solveError(Z, reference.solve(σ, B), T) <= 100 * condition
    end
    # A count and a solve at one shift share the point.
    points = systems.pairs.points
    before = points.made
    _countBelow(systems, minimum(d) - 2)
    _packageSolve(systems, Qy, B, minimum(d) - 2, Workspace())
    @test points.made == before + 1
    # `belowOnly`: no solve where an eigenvalue lies below.
    @test last(_packageSolve(systems, Qy, B, maximum(d), Workspace();
                             belowOnly = true)) === nothing
end

@testset "without options the methods are the package's" begin
    Qy = _packageQuadratic(longInstance(34_903, Float64, 24))
    systems = _ShiftedSystems(Qy, TwoPathDavidson(), Workspace())
    @test !(systems.pairs isa _MergedPairs)
    @test merged(Qy, Float64).pairs isa _MergedPairs
end

@testset "TwoPathDavidson on merged points ($T)" for T in TYPES
    # A shape with couplings, one without, the package's bottom deflated,
    # a cluster there, and the package's own vector verified.
    for q in (ruleQuadratic(Xoshiro(34_904), T; RULE_SHAPES[2]..., m = 10),
              ruleQuadratic(Xoshiro(34_905), T; RULE_SHAPES[1]..., m = 10),
              deflatedInstance(Xoshiro(34_906), T),
              equalBlocksCase(Xoshiro(34_907), T; m = 8, κ = 1e-9, δ = -0.6,
                              copies = 3),
              ownVectorCase(Xoshiro(34_908), T; m = 8, κ = 0.0, δ = -0.6))
        A = denseRuleA(q; W = BigFloat)
        λ = first(hermitianEigen(JuliaBackend(), A)[1])
        method = TwoPathDavidson(T)
        result = onMergedPoints(() -> definiteCheck(q; method))
        @test result.status === :converged
        @test abs(result.λ - λ) <= 1e2 * method.tolerance * normBound(q)
        @test result.bracket == (-Inf, result.λ)
    end
end

@testset "ShiftInvertDavidson without rule parts ($T)" for T in TYPES
    q, exact, scale = programAt(Xoshiro(34_909), T, 48, 1e-2)
    result = onMergedPoints() do
        definiteCheck(q; method = ShiftInvertDavidson(T))
    end
    @test result.status === :converged
    @test result.bracket[1] <= exact
    @test abs(result.λ - exact) <= 1e2 * ε(T) * normBound(q)
end
println("DONE")
