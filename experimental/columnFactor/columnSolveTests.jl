# Tests of columnSolve.jl, in the shape of a package test file: each against
# an exact reference (BigFloat, validated in validate.jl) with an explicit
# tolerance. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/columnSolveTests.jl
#
# Tolerances, in ε‖x‖ of the working precision, from the measurements in
# README.md: two Gram matrices and the system in two words stayed within
# 19 ε on 2300 programs of the nine lines and within 2.6σ everywhere σ was
# measured; the tests take 50 ε on the programs below (whose own errors are
# 0.7 to 8), 100 where cores of both signs or Float32 make σ itself larger.
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnSolve
using Test

errorOf(found, x, T) = found.x === nothing ? Inf : errorIn(found.x, x, T)

# A = I + c uuᵀ with u = (1, 1, 1, 1, 0, …)/2, a unit vector exactly: one
# eigenvalue 1 + c, the rest 1. With c = −(1 + η) rounded, it is −η to
# that rounding, and exactly zero where η is below it.
function nearZero(η::Real; n::Int = 24)::Quadratic{Float64}
    u = zeros(n)
    u[1:4] .= 0.5
    return Quadratic{Float64}(n; b = randn(Xoshiro(8), n),
                              D = Diagonal(ones(n)),
                              lowRank = [LowRank{Float64}(reshape(u, :, 1),
                                                          [0.5],
                                                          fill(-(1 + η), 1,
                                                               1))])
end

# Three groups on two blocks (as the dual solves' `own` points: a group a
# block and one on both), each of dependent families; `size` rows a block.
function sharedRows(seed::Int; size::Int = 16)::Quadratic{Float64}
    rng = Xoshiro(seed)
    g₁ = only(grown(4; n = size)(rng).lowRank)
    g₂ = only(grown(4; n = size)(rng).lowRank)
    g₃ = only(grown(3; n = 2size)(rng).lowRank)
    return Quadratic{Float64}(2size; b = randn(rng, 2size),
                              D = Diagonal(1 .+ rand(rng, 2size)),
                              blockSizes = [size, size],
                              lowRank = [LowRank{Float64}(g₁.U, g₁.β, g₁.C;
                                                          support = [1]),
                                         LowRank{Float64}(g₂.U, g₂.β, g₂.C;
                                                          support = [2]),
                                         LowRank{Float64}(g₃.U, g₃.β, g₃.C;
                                                          support = [1, 2])])
end

exactCount(q::Quadratic)::Int =
    setprecision(() -> exactInertia(exactDense(q)[2])[1], BigFloat, 256)

started = time()
@testset "columnSolve" begin
    @testset "the nine lines, against the prototype" begin
        for (n, F) in ((32, 4), (32, 8), (32, 16), (32, 32), (32, 50),
                       (128, 8), (128, 16), (128, 32), (128, 50)), seed in 1:2
            q = grown(F; n)(Xoshiro(seed))
            x = exact(q)
            found = columnSolve(q)
            @test errorOf(found, x, Float64) <= 50
            @test found.done.factor === :cholQR2
            @test found.done.small === :refined
            @test found.negativeCount == 0 && found.status === :converged
            # The prototype (columnFactor.jl: its own W without the package's
            # zeroing, a generic congruence, no rounds) on the same program:
            # the reused path without rounds gives the same errors to within
            # 1 ε or a quarter, and the rounds make them no worse (to 1 ε).
            form = reducedForm(q)
            W, f = wideCore(form, ColumnSolve.wideType(Float64))
            old = errorOf(proposalSolve(form, q.D.diag, q.b, W, f;
                                        factor = :cholQR2, small = :refined,
                                        formed = false), x, Float64)
            new = errorOf(columnSolve(q; rounds = 0), x, Float64)
            @test abs(new - old) <= max(1, old / 4)
            @test errorOf(found, x, Float64) <= new + 1
        end
    end

    @testset "cores of both signs: GMRES, the count" begin
        for (F, seed) in ((8, 1), (8, 2), (32, 1), (32, 3))
            q = grownCase(F; n = 32, negative = 0.5)(Xoshiro(seed))
            x, _ = exactDense(q)
            found = columnSolve(q)
            @test errorOf(found, x, Float64) <= 100
            @test found.done.small === :gmres
            k = exactCount(q)
            @test found.negativeCount === nothing || found.negativeCount == k
            @test found.status === (k > 0 ? :notConcave : :converged) ||
                  found.status === :uncertified
        end
    end

    @testset "a diagonal with negative entries: J and K" begin
        q = grown(16; n = 32)(Xoshiro(3))
        d = copy(q.D.diag)
        d[[3, 17]] .*= -1                      # A indefinite then
        g = only(q.lowRank)
        qn = Quadratic{Float64}(32; b = q.b, D = Diagonal(d),
                                lowRank = [LowRank{Float64}(g.U, g.β, g.C)])
        x, _ = exactDense(qn)
        found = columnSolve(qn)
        @test errorOf(found, x, Float64) <= 100
        @test found.done.small in (:gmres, :wide)
        @test found.negativeCount === nothing   # not covered: D ⊁ 0
        @test found.status === :uncertified
    end

    @testset "complex and Float32" begin
        for seed in 1:2
            q = grownCase(16; n = 32, T = ComplexF64)(Xoshiro(seed))
            x, _ = exactDense(q)
            found = columnSolve(q)
            @test errorOf(found, x, ComplexF64) <= 50
            @test found.negativeCount == exactCount(q)
            q = grownSingle(16; n = 32)(Xoshiro(seed))
            x, _ = exactDense(q)
            found = columnSolve(q)
            @test errorOf(found, x, Float32) <= 100
            @test eltype(found.x) === Float32
        end
    end

    @testset "several groups on shared rows: the rounds" begin
        for seed in 1:4
            q = sharedRows(seed)
            x, _ = exactDense(q)
            found = columnSolve(q)
            @test errorOf(found, x, Float64) <= 10
            @test found.done.rounds <= 4
            @test found.status === :uncertified  # no count across groups
            # Without the rounds the stacked solve alone; with them no worse
            # (to 1 ε).
            alone = columnSolve(q; rounds = 0)
            @test alone.done.rounds == 0
            @test errorOf(found, x, Float64) <= errorOf(alone, x, Float64) + 1
        end
        # More columns than rows (28 on 16): Householder's trapezoidal
        # factor, through which rounds kept regardless took the error from
        # 4.4 to 757 ε; kept only where the next correction is at most half
        # of theirs, none is kept.
        q = sharedRows(1; size = 8)
        x, _ = exactDense(q)
        found = columnSolve(q)
        @test found.done.factor === :householder
        @test errorOf(found, x, Float64) <= 10
    end

    @testset "the count on both sides of zero, and where it is uncertain" begin
        for (η, k) in ((1e-6, 1), (-1e-6, 0), (1e-10, 1), (-1e-10, 0))
            q = nearZero(η)
            @test exactCount(q) == k
            found = columnSolve(q)
            @test found.negativeCount == k
            @test found.status === (k > 0 ? :notConcave : :converged)
        end
        # An eigenvalue exactly zero (c rounds to −1): no count, and the
        # small system (1 × 1, exactly zero) singular in the wide type.
        for η in (1e-17, -1e-17, 0.0)
            found = columnSolve(nearZero(η))
            @test found.negativeCount === nothing
            @test found.status === :singular
            @test all(isnan, found.x)
        end
    end

    @testset "each rung forced" begin
        q = grown(32; n = 32)(Xoshiro(4))
        x = exact(q)
        for (factor, small) in ((:shiftedCholQR3, :refined),
                                (:householder, :refined),
                                (:cholQR2, :gmres), (:cholQR2, :wide),
                                (:householder, :wide))
            found = columnSolve(q; factor, small)
            @test errorOf(found, x, Float64) <= 50
            @test found.done.factor === factor
            @test found.done.small === small
        end
        # Where the Gram matrix is not positive definite (the stacked
        # columns of groups on shared rows), the next rung takes over.
        stacked = ColumnSolve.stackedForm(sharedRows(1))
        X = stacked.U′ ./ sqrt.(sharedRows(1).D.diag)
        @test ColumnSolve.factorOf(X)[3] in (:cholQR2, :shiftedCholQR3,
                                            :householder)
        # A zero column: a zero pivot of the Gram matrix, exactly.
        Z = hcat(X, zeros(size(X, 1)))
        @test ColumnSolve.cholQR(Z, 2) === nothing
        @test ColumnSolve.factorOf(Z)[3] !== :cholQR2
    end

    @testset "the small set: entries of D zero or within rounding of it" begin
        q = grown(16; n = 64)(Xoshiro(6))
        g = only(q.lowRank)
        with(d) = Quadratic{Float64}(64; b = q.b, D = Diagonal(d),
                                     lowRank = [g])
        # An entry exactly zero, one within rounding of zero (4ε of the
        # diagonal's scale), of either sign: declined, for the package's
        # bordered solve.
        for tiny in (0.0, 4 * eps(), -4 * eps())
            d = copy(q.D.diag)
            d[[2, 9]] .= tiny * maximum(d)
            found = columnSolve(with(d))
            @test found.status === :smallDiagonal && found.x === nothing
        end
        # Divided by (the threshold off), an entry of 4ε gives an error many
        # orders above the tolerance: what the guard is for.
        d = copy(q.D.diag)
        d[2] = 4 * eps() * maximum(d)
        p = with(d)
        @test errorOf(columnSolve(p; smallDiagonal = 1e-300), exact(p),
                      Float64) > 1e4
        # Taken in as unit columns (`smallSet = :columns`) the count is
        # right, but the error can be far above the package's: on the
        # subset-sum optimum's shape with families, A = c·11ᵀ + Σ families
        # + Diag(μ), μ over seven decades below 1e-9 and one zero (rungs.jl
        # flat's 32/8/1e-9/7/1, seed 1: 5.4e6 ε, the package's 2.9): why the
        # solve declines instead.
        rng = Xoshiro(1)
        μ = 1e-9 .* 10.0 .^ (-7 .* rand(rng, 32))
        μ[1] = 0
        randn(rng, 1)                   # (rungs.jl's draws, in its order)
        g = only(grown(8; n = 32)(rng).lowRank)
        group = LowRank{Float64}([ones(32, 1) g.U], [randn(rng, 1); g.β],
                                 cat(fill(1.0, 1, 1), g.C; dims = (1, 2)))
        p = Quadratic{Float64}(32; b = randn(rng, 32), D = Diagonal(μ),
                               lowRank = [group])
        x, _ = exactDense(p)
        @test columnSolve(p).status === :smallDiagonal
        found = columnSolve(p; smallSet = :columns)
        @test found.done.smallSet == 1
        @test found.negativeCount == exactCount(p)
        @test errorOf(found, x, Float64) > 1e4
        @test errorIn(solve(p).x, x, Float64) <= 10
    end

    @testset "what it does not solve" begin
        q = grown(8; n = 32)(Xoshiro(5))
        g = only(q.lowRank)
        found = columnSolve(Quadratic{Float64}(32; b = q.b,
                                               D = Diagonal(zeros(32)),
                                               lowRank = [g]))
        @test found.status === :unsupported && found.x === nothing
        found = columnSolve(Quadratic{Float64}(32; b = q.b, lowRank = [g]))
        @test found.status === :unsupported && found.x === nothing
        found = columnSolve(q; count = false)
        @test found.status === :uncertified && found.negativeCount === nothing
    end
end
@printf("columnSolveTests: %.1f s\n", time() - started)
