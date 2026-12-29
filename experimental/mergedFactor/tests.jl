# The merged solve's tests, run by hand (CI does not run them). From the
# repository's root:
#
#     julia --project=ENV experimental/mergedFactor/tests.jl
#
# Errors are ‖x̂ − x‖/(ε‖x‖) against BigFloat solutions of the quadratics as
# stored (experimental/columnFactor/cases.jl's `exactDense`, `errorIn`);
# the bounds are several times the worst measured (README.md).
using Test
include(joinpath(@__DIR__, "accuracy.jl"))

errorOfMerged(q::Quadratic; o...)::Float64 =
    setprecision(BigFloat, BITS) do
        errorIn(mergedSolve(q; o...).x, first(exactDense(q; bits = BITS)),
                Float64)
    end

# Two blocks of 12 rows with a family on each and a third across both,
# whose columns are combinations of the others' (the shape of the
# playground's dependent constraints, each family a group of its own).
function acrossProgram(seed::Int)::Quadratic{Float64}
    rng = Xoshiro(seed)
    V = (randn(rng, 12, 3), randn(rng, 12, 3))
    core(w) = Matrix(Diagonal(w .* (1 .+ rand(rng, size(V[1], 2)))))
    both = [V[1] zeros(12, 3); zeros(12, 3) V[2]] * randn(rng, 6, 3)
    groups = [LowRank{Float64}(V[1], randn(rng, 3), core(1e8); support = [1]),
              LowRank{Float64}(V[2], randn(rng, 3), core(1e4); support = [2]),
              LowRank{Float64}(both, randn(rng, 3), core(1e12);
                               support = [1, 2])]
    return Quadratic{Float64}(24; b = randn(rng, 24),
                              D = Diagonal(1 .+ rand(rng, 24)),
                              blockSizes = [12, 12], lowRank = groups)
end

@testset "the merged solve" begin
    @testset "the factor is the basis's own" begin
        for (n, F) in ((32, 8), (64, 16), (32, 50)), seed in 1:3
            q = grown(F; n)(Xoshiro(seed))
            form, one = MF.formOf(q)
            setup = MF.columnSetup(form, one.n, Float64)
            @test setup.rung === :basis
            @test form.basis !== nothing
            U′ = form.U′[:, setup.order]
            @test opnorm(setup.QE * setup.TE - U′) <= 1e-13 * opnorm(U′)
            @test opnorm(setup.QE' * setup.QE - I) <= 1e-10
            @test istriu(setup.TE)
            two = MF.columnSetup(form, one.n, Float64; passes = 2)
            @test opnorm(two.QE' * two.QE - I) <= 1e-13
            @test opnorm(two.QE * two.TE - U′) <= 1e-13 * opnorm(U′)
        end
        # A group that the package folds nothing of: the same factorization
        # of its columns' Gram matrix.
        rng = Xoshiro(7)
        U = Matrix(qr(randn(rng, 20, 4)).Q)[:, 1:4] .* [1.0 2.0 0.5 3.0]
        q = Quadratic{Float64}(20; b = randn(rng, 20),
                               D = Diagonal(1 .+ rand(rng, 20)),
                               lowRank = [LowRank{Float64}(
                                   U, randn(rng, 4),
                                   Matrix(Diagonal([1e6, 1e2, 1.0, 1e9])))])
        form, one = MF.formOf(q)
        @test form.basis === nothing
        setup = MF.columnSetup(form, one.n, Float64)
        @test setup.rung === :basis
        @test opnorm(setup.QE' * setup.QE - I) <= 1e-12
        @test errorOfMerged(q) <= 30
    end

    @testset "flat diagonals" begin
        for (n, F) in ((32, 8), (64, 16), (32, 50), (128, 32)), seed in 1:3
            q = grown(F; n)(Xoshiro(seed))
            found = mergedSolve(q)
            @test found.status === :solved
            @test found.negativeCount == 0
            @test errorOfMerged(q) <= 30
        end
    end

    @testset "the guard on a spread diagonal" begin
        for (kind, s) in ((:down, 8), (:down, 16), (:up, 16)), seed in 1:2
            q = spreadProgram(kind, 32, 8, s, seed)
            found = mergedSolve(q)
            @test found.done.left <= 16 || found.done.sweeps == 6
            @test errorOfMerged(q) <= 100
        end
        # Without it the sum that forms x cancels (README, the law of the
        # loss): the rows it raises are what keeps the error.
        q = spreadProgram(:down, 32, 8, 16, 1)
        @test mergedSolve(q).done.raised > 0
        @test errorOfMerged(q; amplification = Inf) > 1e3
        @test errorOfMerged(q) <= 100
    end

    @testset "entries of the diagonal that are not positive" begin
        for kind in (:diagonal, :cores), seed in 1:3
            q = signsProgram(kind, 32, 8, 2, seed)
            setprecision(BigFloat, BITS) do
                x, A = exactDense(q; bits = BITS)
                found = mergedSolve(q)
                @test errorIn(found.x, x, Float64) <= 100
                @test found.negativeCount == exactInertia(A)[1]
            end
        end
    end

    @testset "groups across blocks, one basis" begin
        for seed in 1:3
            q = acrossProgram(seed)
            form, _ = MF.formOf(q)
            @test size(form.U′, 2) <= 9          # (nine columns, six apart)
            @test errorOfMerged(q) <= 30
        end
    end

    @testset "held from point to point" begin
        rng = Xoshiro(3)
        g = only(grown(8; n = 32)(Xoshiro(1)).lowRank)
        point(C, U = g.U) =
            Quadratic{Float64}(32; b = randn(rng, 32),
                               D = Diagonal(1 .+ rand(rng, 32)),
                               lowRank = [LowRank{Float64}(U, g.β, C)])
        held = MF.Held()
        for k in 1:4
            q = point(g.C .* (1 + k / 8))
            setprecision(BigFloat, BITS) do
                x, _ = exactDense(q; bits = BITS)
                @test errorIn(mergedSolve(q; held).x, x, Float64) <= 30
            end
        end
        @test held.made == 1
        @test held.served == 3
        # A column written: the package's basis takes it in, and the factor
        # is of the point's columns.
        U = copy(g.U)
        U[:, 2] .+= 1e-3 .* randn(rng, 32)
        q = point(g.C, U)
        setprecision(BigFloat, BITS) do
            x, _ = exactDense(q; bits = BITS)
            @test errorIn(mergedSolve(q; held).x, x, Float64) <= 30
        end
        @test held.made + held.served == 5
    end

    @testset "columns of right-hand sides" begin
        q = spreadProgram(:down, 32, 8, 8, 2)
        form, one = MF.formOf(q)
        setup = MF.setupOf(nothing, form, one)
        W, f = MF.coreOf(form, setup, Float64)
        at = MF.pointFactor(setup, Vector(q.D.diag), W, f)
        G = randn(Xoshiro(5), 32, 3)
        Y, _ = MF.solveAt(at, q, G)
        setprecision(BigFloat, BITS) do
            _, A = exactDense(q; bits = BITS)
            exact = A \ big.(G)
            for j in 1:3
                @test errorIn(Y[:, j], exact[:, j], Float64) <= 100
                # (A column alone goes through other products of the
                # same sums: equal to their rounding, not bit for bit.)
                y, _ = MF.solveAt(at, q, G[:, j])
                @test isapprox(y, Y[:, j]; rtol = 1e-10)
            end
        end
    end

    @testset "what it declines" begin
        rng = Xoshiro(9)
        hard = Quadratic{Float64}(8; b = randn(rng, 8), D = Diagonal(ones(8)),
                                  lowRank = [Quadratics.Equalities(
                                      randn(rng, 8, 1), zeros(1))])
        @test mergedSolve(hard).status === :unsupported
        bare = Quadratic{Float64}(8; b = randn(rng, 8), D = Diagonal(ones(8)))
        @test mergedSolve(bare).done.declined === :unsupported
    end
end
