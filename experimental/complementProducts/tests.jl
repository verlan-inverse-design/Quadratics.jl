# The prototype's checks against dense references in BigFloat, run by hand
# from the repository's root in an environment with the test dependencies:
#
#     julia --project=ENV experimental/complementProducts/tests.jl
include(joinpath(@__DIR__, "common.jl"))

# Quadratics of every part that the form takes, positive definite on the
# equalities' directions or not, with their references.
function examples(rng, T)
    held(sizes) = [Quadratics.Equalities(rnd(rng, T, sum(sizes), 2),
                                         rnd(rng, T, 2))]
    coupled = coupledQuadratic(rng, T, 8.0)
    return ["program" => mergedProgram(rng, T, 30),
            "program, equalities" =>
                mergedProgram(rng, T, 30; equalities = 2, stiffness = 1e10),
            "couplings" => coupled,
            "rule, operator" => ruleQuadratic(rng, T; shift = 6.0),
            "rule, ports" => ruleQuadratic(rng, T; kind = :ports, shift = 6.0),
            "rule, equalities" =>
                ruleQuadratic(rng, T; shift = 6.0, extra = held),
            "rule, products alone" =>
                ruleQuadratic(rng, T; shift = 6.0, extra = held,
                              factorization = false,
                              preconditioner = :identity)]
end

@testset "the solve, the fields and the split of A ($T)" for
        T in (Float64, ComplexF64)
    rng = Xoshiro(32)
    for (name, q) in examples(rng, T)
        @testset "$name" begin
            ref = heldReference(q)
            setup = complementSetup(q)
            result = complementSolve(q; setup)
            if first(ref.values) > 0
                @test result.status === :converged
                @test mergedError(result.x, onS(ref), T) <= 64
                w = rnd(rng, T, q.n)
                fields = complementSolve(q, w; setup)
                @test fields.status === :converged
                @test mergedError(fields.x, fieldsOnS(ref, w), T) <= 64
            end
            # Haynsworth: H's and K's negative eigenvalues are A's.
            onK = heldReference(setup.K)
            @test setup.inertia[2] + exactCount(onK) == exactCount(ref)
        end
    end
end

@testset "indefinite: a direction of A's, and the check ($T)" for
        T in (Float64, ComplexF64)
    rng = Xoshiro(33)
    # The negative eigenvalue in H (a column's core), and in K (an entry of
    # the diagonal off the columns).
    inH = mergedProgram(rng, T, 30; negative = 1, equalities = 2)
    inK = mergedProgram(rng, T, 30; decades = 1, nonpositive = [4, 7])
    for q in (inH, inK)
        ref = heldReference(q)
        @test exactCount(ref) > 0
        result = complementSolve(q)
        @test result.status === :negativeCurvature
        d = big.(result.direction)
        @test real(d' * ref.A * d) < 0
        isempty(ref.φ) || @test norm(ref.F' * d) <= 1e-13 * norm(ref.F)
        @test complementCheck(q).verdict === :notConcave
    end
    for equalities in (0, 2)
        q = mergedProgram(rng, T, 30; decades = 2, equalities)
        @test complementCheck(q).verdict === :definite
    end
end
