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

@testset "the wall's span and deflated directions ($T)" for
        T in (Float64, ComplexF64)
    rng = Xoshiro(34)
    slot(at; options...) = (made = wallLagrangian(rng, T, identity;
                                                  target = at, options...);
                            (Quadratics.quadratic(made[1], 1), made[2]))
    for (name, (q, v)) in ("a slot" => slot(1e-10),
                           "every block" => slot(1e-8; everyBlock = true),
                           "equalities" => slot(1e-8; everyBlock = true,
                                                equalities = 2)),
        turn in (0.0, 1e-6)

        @testset "$name, the span turned by $turn" begin
            ref = heldReference(q)
            wall = turn == 0 ? T.(v) : turned(rng, v, turn)
            directions = rnd(rng, T, q.n, 2)
            plain = complementSetup(q)
            for setup in (complementSetup(q; wall),
                          complementSetup(q; wall, deflation = directions),
                          complementSetup(q; deflation = [wall directions]))
                # The columns named are in the basis, which stays unitary
                # and off the equalities.
                @test size(setup.factor.QE, 2) > size(plain.factor.QE, 2)
                Z = big.(Quadratics._wallBasis(
                    q, reshape(wall, :, 1), Quadratics._equalityProjector(q)))
                Q = big.(setup.factor.QE)
                @test norm(Z .- Q * (Q' * Z)) <= 100 * ε(T)
                @test norm(Q' * Q - I) <= 100 * ε(T)
                # H is VᴴAV of the quadratic as stored, to the wide type.
                V = Matrix{Complex{BigFloat}}(setup.V)
                @test norm(V' * ref.A * V .- setup.H) <=
                      1e-9 * abs(ref.values[1])
                onK = heldReference(setup.K)
                @test setup.inertia[2] + exactCount(onK) == exactCount(ref)
                result = complementSolve(q; setup)
                @test result.status === :converged
                @test mergedError(result.x, onS(ref), T) <= 64
                w = rnd(rng, T, q.n)
                fields = complementSolve(q, w; setup)
                @test fields.status === :converged
                @test mergedError(fields.x, fieldsOnS(ref, w), T) <= 64
            end
            check = complementCheck(q; setup = complementSetup(q; wall))
            @test check.verdict === :definite
        end
    end
    # Beyond the wall: H's direction is one of A's, and the check says so.
    q, v = slot(1e-8; sign = -1)
    setup = complementSetup(q; wall = T.(v))
    ref = heldReference(q)
    result = complementSolve(q; setup)
    @test result.status === :negativeCurvature
    d = big.(result.direction)
    @test real(d' * ref.A * d) < 0
    @test complementCheck(q; setup).verdict === :notConcave
    # The package's refusals; a dependent direction to deflate is dropped.
    @test_throws DimensionMismatch complementSetup(q; wall = T.(v[2:end]))
    @test_throws ArgumentError complementSetup(q; wall = T.([v v]))
    @test_throws ArgumentError complementSetup(q; wall = zeros(T, q.n))
    T <: Real && @test_throws ArgumentError complementSetup(
        q; wall = v .+ im .* reverse(v))
    @test size(complementSetup(q; deflation = T.([v v])).V, 2) ==
          size(setup.V, 2)
end
