# The tests of the fast form (fastForms.jl), run by hand, from the
# repository's root:
#
#     julia --project=. experimental/familyForms/testsFast.jl
#
# The package's tests do not run them.
using Test
include(joinpath(@__DIR__, "measure.jl"))
include(joinpath(@__DIR__, "fastForms.jl"))
using .FastForms: FastForms, formsSetup, solveFast

three(rng) = directions(rng, 8, 3)
inAnother(rng, w) = (V = three(rng);
                     quadratic(rng, [8], [heavy(rng, V, w),
                                          single(rng, V * randn(rng, 3), w)]))
function cancelling(rng, w)
    V, G = three(rng), randn(rng, 3, 3)
    most = [heavy(rng, V, w) for _ in 1:4]
    last = (V, symmetric(G * G' + I - sum(f[2] for f in most)),
            randn(rng, 3), [1])
    return quadratic(rng, [8], [most; last])
end
function across(rng, w)
    V, W = randn(rng, 16, 2), randn(rng, 16, 2)
    u = [V * randn(rng, 2); zeros(8)] + [zeros(8); W * randn(rng, 2)]
    return quadratic(rng, [8, 8, 8], [heavy(rng, V, w, [1, 2]),
                                      heavy(rng, W, w, [2, 3]),
                                      single(rng, u, w, [1, 2, 3])])
end

# The columns of every group from a setup, R N, in BigFloat.
function rebuilt(setup, q)
    return map(enumerate(setup.groups)) do (i, g)
        part = only(p for p in setup.parts
                    if any(i in c.groups for c in p.clusters))
        cluster = only(c for c in part.clusters if i in c.groups)
        places = cluster.places[findfirst(==(i), cluster.groups)]
        rows = Quadratics._globalRows(q.layout, q.lowRank[g].support)
        R = zeros(BigFloat, q.n, part.m)
        for (rows_b, R_b, touching) in zip(part.rows, part.R, part.touching)
            R[rows_b, touching] .= R_b
        end
        (R[:, cluster.columns[places]] * big.(setup.N[i]))[rows, :]
    end
end

@testset "the columns on the basis, to twice the precision" begin
    for make in (rng -> inAnother(rng, 1e8), rng -> across(rng, 1e8),
                 rng -> cancelling(rng, 1e15)), seed in 1:5
        q = make(Xoshiro(seed))
        setup = formsSetup(q)
        for (g, U) in zip(setup.groups, rebuilt(setup, q))
            given = q.lowRank[g].U
            @test norm(U - big.(given)) <= 1e-28 * norm(given)
        end
    end
end

@testset "what the prototype solves, at its accuracy, w = $w" for w in (1e8,
                                                                         1e15)
    for make in (inAnother, cancelling, across), seed in 1:10
        q = make(Xoshiro(seed), w)
        x = exact(q)
        now = solveFast(formsSetup(q), q)
        @test apart(now.x, x) <= 20
        @test now.status in (:converged, :notConcave)
        @test apart(now.x, x) <= 20 * max(apart(solveForms(q).x, x), 1)
    end
end

@testset "twice the precision where the terms cancel, and only there" begin
    # Cores that cancel need it, and say so.
    q = cancelling(Xoshiro(1), 1e8)
    setup, x = formsSetup(q), exact(q)
    @test solveFast(setup, q).wide == 1
    @test apart(solveFast(setup, q).x, x) <= 20
    @test apart(solveFast(setup, q; wide = :never).x, x) > 1e4
    # Families that do not depend on each other never do.
    rng = Xoshiro(2)
    q = quadratic(rng, [8, 8], [heavy(rng, randn(rng, 8, 2), 1e12, [1]),
                                heavy(rng, randn(rng, 16, 2), 1e6, [1, 2])])
    setup = formsSetup(q)
    @test solveFast(setup, q).wide == 0
    @test apart(solveFast(setup, q).x, exact(q)) <= 20
end

@testset "a setup holds for other cores on the same columns" begin
    for seed in 1:10
        rng = Xoshiro(seed)
        first_ = inAnother(rng, 1e8)
        setup = formsSetup(first_)
        # The heavy family light, and the single column heavier still:
        # the two are one group, of four columns.
        group = only(first_.lowRank)
        scales = sqrt.([fill(1e-9, 3); 1e7])
        q = Quadratic{Float64}(
            first_.n; b = randn(rng, first_.n), D = first_.D,
            lowRank = [LowRank{Float64}(group.U, randn(rng, 4),
                                        group.C .* scales .* scales')])
        @test apart(solveFast(setup, q).x, exact(q)) <= 50
    end
    # Other columns are refused.
    q, other = inAnother(Xoshiro(1), 1e8), inAnother(Xoshiro(2), 1e8)
    @test_throws ArgumentError solveFast(formsSetup(q), other)
end

@testset "fields, counts and a singular system" begin
    rng = Xoshiro(3)
    q = across(rng, 1e8)
    setup = formsSetup(q)
    B = randn(rng, q.n, 3)
    A = Matrix{BigFloat}(Diagonal(big.(q.D.diag)))
    for (; U, C, support) in q.lowRank
        rows = rowsOf(q.layout.sizes, support)
        A[rows, rows] .+= big.(U) * big.(C) * big.(U)'
    end
    fields = solveFast(setup, q, B)
    @test norm(big.(fields.x) - A \ big.(B)) <= 50 * eps() * norm(A \ big.(B))
    @test fields.negativeCount == 0
    # A negative core: one negative eigenvalue for each of its directions.
    V = directions(rng, 8, 2)
    q = quadratic(rng, [8], [(V, [-1e6 0; 0 -3.0], randn(rng, 2), [1])])
    now = solveFast(formsSetup(q), q)
    @test now.negativeCount == 2 && now.status === :notConcave
    @test apart(now.x, exact(q)) <= 20
    # D + u c uᵀ singular: c = −1/(uᵀD⁻¹u).
    u = randn(rng, 8)
    q = Quadratic{Float64}(8; b = randn(rng, 8), D = Diagonal(ones(8)),
                           lowRank = [LowRank{Float64}(reshape(u, :, 1),
                                                       zeros(1),
                                                       [-1 / dot(u, u);;])])
    @test solveFast(formsSetup(q), q).status === :singular
end

@testset "blocks that no family joins are solved apart" begin
    rng = Xoshiro(4)
    families = [heavy(rng, randn(rng, 16, 3), 1e8, [1, 2]),
                heavy(rng, randn(rng, 8, 2), 1e4, [2]),
                heavy(rng, randn(rng, 16, 3), 1e8, [4, 5])]
    push!(families, heavy(rng, families[3][1] * randn(rng, 3, 3), 1e8, [4, 5]))
    q = quadratic(rng, fill(8, 5), families)
    setup = formsSetup(q)
    @test length(setup.parts) == 2 && setup.free == 17:24
    @test apart(solveFast(setup, q).x, exact(q)) <= 20
end
