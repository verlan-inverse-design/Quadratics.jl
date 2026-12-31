# Checks of the prototype against dense references in BigFloat
# (`heldReference`, test/helpers.jl), run by hand from the repository's root:
#
#     julia --project=ENV --threads=2 experimental/mergedEigen/tests.jl
include(joinpath(@__DIR__, "references.jl"))

# A result against the reference's eigenvalues: the bracket holds the least
# one, the counts say what the reference does, and the vector is a unit
# direction of S whose residual is the one reported.
function checkResult(result, q, ref)::Nothing
    T = eltype(q)
    λ = first(ref.values)
    @test result isa EigenResult
    @test big(result.bracket[1]) <= λ <= big(result.bracket[2])
    @test result.status === :converged
    @test result.negativeCount in (nothing, count(<(0), ref.values))
    @test norm(result.w) ≈ 1
    @test result.residual <= tolerance(T)
    size(ref.F, 2) > 0 &&
        @test result.details.equalityError <=
              tolerance(T) * Float64(norm(ref.F))
    return nothing
end

@testset "the least eigenvalue by merged points ($T)" for T in
        (Float64, ComplexF64)
    rng = Xoshiro(41)
    for equalities in (0, 2), least in (1e-2, 1e-8, -1e-2, -1e-8)
        q = mergedProgramAt(rng, T, 40, least; equalities)
        ref = heldReference(q)
        result = mergedEigen(q)
        checkResult(result, q, ref)
        # The search's interface, without the reach and the dense counts:
        # sound whatever it closes to.
        for options in ((; reach = false), (; escalate = false))
            other = mergedEigen(q; options...)
            @test big(other.bracket[1]) <= first(ref.values) <=
                  big(other.bracket[2])
        end
        for w in (result.w, definiteCheck(q).w)
            e = enclosure(q, w)
            @test e.status === :enclosed
            @test e.lo <= first(ref.values) <= e.hi
        end
    end
    # Inside the diagonal's spectrum; and the wall's span named.
    q = mergedProgram(rng, T, 40; decades = 6)
    checkResult(mergedEigen(q), q, heldReference(q))
    q = mergedProgramAt(rng, T, 40, 1e-6)
    ref = heldReference(q)
    checkResult(mergedEigen(q; wall = T.(ref.vectors[:, 1])), q, ref)
end

@testset "blocks apart, a few rows, a diagonal alone" begin
    T, rng = Float64, Xoshiro(43)
    apart = Quadratic{T}(40; D = Diagonal(1 .+ rand(rng, 40)),
                         lowRank = [LowRank(rnd(rng, T, 20, 2), zeros(2),
                                            [-0.01 0.0; 0.0 2.0];
                                            support = [k]) for k in 1:2],
                         blockSizes = [20, 20])
    checkResult(mergedEigen(apart), apart, heldReference(apart))
    few = mergedProgram(rng, T, 10; families = 3, width = 4, decades = 1)
    checkResult(mergedEigen(few), few, heldReference(few))
    alone = Quadratic{T}(30; D = Diagonal(1 .+ rand(rng, 30)))
    checkResult(mergedEigen(alone), alone, heldReference(alone))
end

@testset "what is declined says so" begin
    rng = Xoshiro(47)
    @test mergedEigen(ruleQuadratic(rng, Float64; shift = 6.0)) === :rules
    q = mergedProgram(rng, Float64, 24; decades = 2)
    @test mergedEigen(Quadratic{Twice64}(q)) === :eltype
end

@testset "the exact counts beside the dense reference ($T)" for T in
        (Float64, ComplexF64)
    rng = Xoshiro(53)
    q = mergedProgram(rng, T, 20; equalities = 2, negative = 1, decades = 1)
    ref = heldReference(q)
    below = exactCounts(q)
    for σ in [ref.values[1:6] .- big(1e-20); ref.values[1:6] .+ big(1e-20)]
        @test below(σ) == count(<(σ), ref.values)
    end
    λ = exactLeast(q; near = Float64(ref.values[1]), width = 1e-10)
    @test abs(λ - ref.values[1]) <= big(1e-35) * maximum(abs, ref.values)
end

@testset "a cluster is enclosed by its block" begin
    # Two copies of one block: every eigenvalue twice.
    T, rng = Float64, Xoshiro(59)
    d, U = 1 .+ rand(rng, 20), rnd(rng, T, 20, 2)
    q = Quadratic{T}(40; D = Diagonal([d; d]),
                     lowRank = [LowRank(U, zeros(2), [-0.01 0.0; 0.0 2.0];
                                        support = [k]) for k in 1:2],
                     blockSizes = [20, 20])
    ref = heldReference(q)
    e = enclosure(q, mergedEigen(q).w)
    @test e.status === :enclosed && e.columns == 2
    @test e.lo <= first(ref.values) <= e.hi
end

@testset "the count by the diagonal first ($T)" for T in
        (Float64, ComplexF64)
    rng = Xoshiro(59)
    for equalities in (0, 2), stiffness in (1.0, 1e8)
        q = mergedProgram(rng, T, 40; equalities, negative = 1, decades = 1,
                          stiffness)
        ref = heldReference(q)
        points = MergedEigen._pointsOf(q, nothing, 16, true; eliminated = true)
        shifts = [Float64.(ref.values[1:6]) .* (1 - 1e-13);
                  Float64.(ref.values[1:6]) .* (1 + 1e-13);
                  q.D.diag[1:3]; 0.0]
        for σ in shifts
            count_ = MergedEigen._eliminatedCount!(points, σ)
            @test count_.low == count_.high == count(<(σ), ref.values)
        end
        result = mergedEigen(q; eliminated = true)
        λ = ref.values[1]
        @test result.bracket[1] <= λ <= result.bracket[2]
        # (DirectEigen's resolution.)
        @test abs(result.λ - λ) <=
              4 * eps() * max(maximum(abs, q.D.diag), abs(λ))
    end
end
