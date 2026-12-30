# The merged solve's tests, run by hand (CI does not run them). From the
# repository's root:
#
#     julia --project=ENV experimental/mergedFactor/tests.jl
#
# Errors are ‖x̂ − x‖/(ε‖x‖) against BigFloat solutions of the quadratics as
# stored (experimental/columnFactor/cases.jl's `exactDense`, `errorIn`;
# accuracy.jl's `exactHeld` with equalities); the bounds are several times
# the worst measured (README.md). `dense = false` holds the solve to the
# factored form where the dense one would take a quadratic this small.
using Test
include(joinpath(@__DIR__, "accuracy.jl"))

# The package's rule examples and their dense references (packageExamples.jl).
include(joinpath(@__DIR__, "packageExamples.jl"))
using .PackageExamples: ruleQuadratic, RULE_SHAPES, ProductsOnlyRule,
    mixedQuadratic, photonicData, heldReference, onS, fieldsOnS, rnd,
    randomPortBlocks

# ‖x̂ − x‖/(ε‖x‖) against a reference of the package's helpers.
relativeTo(found, x)::Float64 =
    Float64(norm(big.(Array(found)) .- x) / norm(x)) / eps()

# The merged solve's error against the exact solution of any quadratic
# without rule parts (accuracy.jl's `exactAny`).
errorOfAny(q::Quadratic; o...)::Float64 =
    setprecision(BigFloat, BITS) do
        errorIn(mergedSolve(q; o...).x, first(exactAny(q)), Float64)
    end

errorOfMerged(q::Quadratic; o...)::Float64 =
    setprecision(BigFloat, BITS) do
        errorIn(mergedSolve(q; o...).x, first(exactHeld(q)), Float64)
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

# `grown` families held to p equalities, the first nearly along a stiff
# column of the families'.
function heldProgram(n::Int, F::Int, p::Int, seed::Int)::Quadratic{Float64}
    rng = Xoshiro(seed)
    base = grown(F; n)(rng)
    g = only(base.lowRank)
    columns = randn(rng, n, p)
    columns[:, 1] .= g.U[:, 1] .+ 1e-3 .* randn(rng, n)
    return Quadratic{Float64}(n; b = Array(base.b),
                              D = Diagonal(Array(base.D.diag)),
                              lowRank = [g, Quadratics.Equalities(
                                  columns, randn(rng, p))])
end

@testset "the merged solve" begin
    @testset "the factor is the basis's own" begin
        for (n, F) in ((32, 8), (64, 16), (32, 50)), seed in 1:3
            q = grown(F; n)(Xoshiro(seed))
            form, one = MF.formOf(q)
            setup = MF.columnSetup(form, one.n, Float64)
            @test setup.rung === :basis
            @test form.basis !== nothing
            @test setup.U == form.U′[:, setup.order]
            @test opnorm(setup.QE * setup.TE - setup.U) <=
                  1e-13 * opnorm(setup.U)
            @test opnorm(setup.QE' * setup.QE - I) <= 1e-10
            @test istriu(setup.TE)
            two = MF.columnSetup(form, one.n, Float64; passes = 2)
            @test opnorm(two.QE' * two.QE - I) <= 1e-13
            @test opnorm(two.QE * two.TE - two.U) <= 1e-13 * opnorm(two.U)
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
        @test errorOfMerged(q; dense = false) <= 30
    end

    @testset "flat diagonals" begin
        for (n, F) in ((32, 8), (64, 16), (32, 50), (128, 32)), seed in 1:3
            q = grown(F; n)(Xoshiro(seed))
            found = mergedSolve(q; dense = false)
            @test found.status === :solved
            @test found.negativeCount == 0
            @test errorOfMerged(q; dense = false) <= 30
            @test errorOfMerged(q) <= 30
        end
    end

    @testset "the guard on a spread diagonal" begin
        for (kind, s) in ((:down, 8), (:down, 16), (:up, 16)), seed in 1:2
            q = spreadProgram(kind, 32, 8, s, seed)
            found = mergedSolve(q; dense = false)
            @test found.done.left <= 16
            @test found.done.grams <= 3
            @test errorOfMerged(q; dense = false) <= 100
        end
        # Without it the sum that forms x cancels (README, the law of the
        # loss): the rows it raises are what keeps the error.
        q = spreadProgram(:down, 32, 8, 16, 1)
        @test mergedSolve(q; dense = false).done.raised > 0
        @test errorOfMerged(q; amplification = Inf, dense = false) > 1e3
        @test errorOfMerged(q; dense = false) <= 100
    end

    @testset "entries not told from zero beside their rows' holds" begin
        # One entry of a flat diagonal, far below what the stiff columns
        # hold its row by: read where the reading has three bits (an entry
        # 1e-9 or 1e-12 of the others), started at the largest where it has
        # not (1e-15: after one factorization; 1e-30, 1e-300: before any).
        for (e, grams) in ((9, 2), (12, 2), (15, 2), (30, 1), (300, 1)),
            seed in 1:2
            base = grown(8; n = 48)(Xoshiro(seed))
            d = copy(base.D.diag)
            d[7] = 10.0^(-e)
            q = Quadratic{Float64}(48; b = Array(base.b), D = Diagonal(d),
                                   lowRank = collect(base.lowRank))
            found = mergedSolve(q; dense = false)
            @test found.done.left <= 16
            @test found.done.grams <= grams
            @test found.done.raised == 1
            @test found.negativeCount == 0
            @test errorOfMerged(q; dense = false) <= 30
            @test errorOfMerged(q; rounds = 1, dense = false) <= 2
        end
        # The reading itself beside the exact one, d̂ᵢ(Â⁻¹)ᵢᵢ: right to a
        # thousandth for a row held by 1e10 times its entry, where the
        # quadratic form in the small matrix as formed is rounding; and not
        # taken for a reading where it is within its own rounding of zero.
        base = grown(8; n = 48)(Xoshiro(1))
        form, one = MF.formOf(base)
        setup = MF.setupOf(nothing, form, one)
        W, _ = MF.coreOf(form, setup, Float64)
        reading(d) = begin
            TD, _, _ = MF.pointGram(setup, d)
            small = MF.smallSystem(TD, setup, W)
            H, soft = MF.heldAgainst(small)
            ρ, read, left = MF.amplified(setup, small, soft, d, H)
            row = view(setup.QE, 7, :)
            (; left = left[7], lost = MF.unread(setup, read, left)[7],
             formed = 1 - real(dot(row, H, row)) / d[7])
        end
        for (e, lost) in ((6, false), (10, false), (15, true))
            d = Vector(base.D.diag)
            d[7] = 10.0^(-e)
            exact = setprecision(BigFloat, BITS) do
                _, A = exactDense(Quadratic{Float64}(
                    48; b = Array(base.b), D = Diagonal(d),
                    lowRank = collect(base.lowRank)); bits = BITS)
                Float64(d[7] * inv(A)[7, 7])
            end
            found = reading(d)
            @test found.lost == lost
            lost || @test isapprox(found.left, exact; rtol = 1e-3)
            e == 10 && @test !isapprox(found.formed, exact; rtol = 1e-3)
        end
        # Before anything is factored: the row whose term in the Gram
        # matrix leaves the others' below its rounding, and no row of a
        # diagonal that is flat or graded over sixteen decades.
        d = Vector(base.D.diag)
        @test isempty(MF.drowning(setup, d))
        d[7] = 1e-300
        @test MF.drowning(setup, d) == [7]
        d[7], d[11] = 1e-300, 1e-40
        @test sort(MF.drowning(setup, d)) == [7, 11]
        graded = spreadProgram(:down, 32, 8, 16, 1)
        form, one = MF.formOf(graded)
        @test isempty(MF.drowning(MF.setupOf(nothing, form, one),
                                  Vector(graded.D.diag)))
        # The program of the `signs` set that the readings through the
        # formed matrix left amplified by 1600 after four factorizations.
        for kind in (:diagonal, :cores)
            q = signsProgram(kind, 64, 16, 3, 7)
            found = mergedSolve(q; dense = false)
            @test found.done.left <= 16
            @test found.done.grams <= 3
            @test errorOfMerged(q; dense = false) <= 30
        end
    end

    @testset "a complex field" begin
        # Six columns under a Hermitian core of stiffnesses 1 to 1e10, of
        # both signs where asked, and one entry of the diagonal replaced.
        program(seed, entry, signs) = begin
            rng = Xoshiro(seed)
            U = randn(rng, ComplexF64, 40, 6)
            G = Matrix(qr(randn(rng, ComplexF64, 6, 6)).Q)
            w = [1e10, 1e8, 1e6, 1e4, 1e2, 1.0]
            signs && (w[2] = -w[2]; w[5] = -w[5])
            C = G * Diagonal(w) * G'
            d = 1 .+ rand(rng, 40)
            entry === nothing || (d[5] = entry)
            Quadratic{ComplexF64}(40; b = randn(rng, ComplexF64, 40), D = d,
                                  lowRank = [LowRank{ComplexF64}(
                                      U, randn(rng, ComplexF64, 6),
                                      (C .+ C') ./ 2)])
        end
        for (entry, signs) in ((nothing, false), (1e-10, false),
                               (1e-300, false), (1e-10, true), (-0.3, true)),
            seed in 1:2
            q = program(seed, entry, signs)
            setprecision(BigFloat, BITS) do
                x, A = exactDense(q; bits = BITS)
                e(found) = errorIn(found.x, x, ComplexF64)
                found = mergedSolve(q; dense = false)
                @test e(found) <= 30
                @test found.done.left <= 16
                @test found.negativeCount == exactInertia(A)[1]
                @test e(mergedSolve(q; rounds = 1, dense = false)) <= 2
                sure = mergedSolve(q; count = :certified, dense = false)
                @test sure.negativeCount == exactInertia(A)[1]
                dense = MF.reducedPoint(q)
                @test errorIn(first(MF.solveAt(dense, q)), x, ComplexF64) <= 2
                @test MF.negativeCount(dense) == exactInertia(A)[1]
                # The core summed over its entries (the default) and by
                # whole products in the wide type are the same core to
                # that type's rounding.
                whole = mergedSolve(q; dense = false, byEntries = false)
                @test e(whole) <= 30
                @test whole.negativeCount == exactInertia(A)[1]
                @test norm(whole.x .- found.x) <= 64 * eps() * norm(found.x)
            end
        end
        # The two forms of the core where columns depend on each other (a
        # complex field's `acrossProgram`: nine columns of rank six, whose
        # basis has three remainders and a core with entries that are zero
        # by its rule): entry for entry, the same entries zero.
        for seed in 1:2
            rng = Xoshiro(seed)
            V = (randn(rng, ComplexF64, 12, 3), randn(rng, ComplexF64, 12, 3))
            core(w) = Matrix{ComplexF64}(Diagonal(w .* (1 .+ rand(rng, 3))))
            both = [V[1] zeros(ComplexF64, 12, 3);
                    zeros(ComplexF64, 12, 3) V[2]] *
                   randn(rng, ComplexF64, 6, 3)
            q = Quadratic{ComplexF64}(
                24; b = randn(rng, ComplexF64, 24), D = 1 .+ rand(rng, 24),
                blockSizes = [12, 12],
                lowRank = [LowRank{ComplexF64}(V[1], randn(rng, ComplexF64, 3),
                                               core(1e8); support = [1]),
                           LowRank{ComplexF64}(V[2], randn(rng, ComplexF64, 3),
                                               core(1e4); support = [2]),
                           LowRank{ComplexF64}(both, randn(rng, ComplexF64, 3),
                                               core(1e12); support = [1, 2])])
            form, one = MF.formOf(q)
            setup = MF.setupOf(nothing, form, one)
            W, f = MF.coreOf(form, setup, ComplexF64)
            W₂, f₂ = MF.coreOf(form, setup, ComplexF64; byEntries = false)
            @test iszero.(W) == iszero.(W₂)
            @test iszero.(f) == iszero.(f₂)
            @test Float64(norm(W .- W₂)) <= 1e-28 * Float64(norm(W₂))
            @test Float64(norm(f .- f₂)) <= 1e-28 * Float64(norm(f₂))
        end
    end

    @testset "rounds on the errors in factored form" begin
        # Under a spread downward the errors multiplied out round the weak
        # part away, and their rounds are refused; in factored form they
        # are kept.
        for seed in 1:3
            q = spreadProgram(:down, 32, 8, 8, seed)
            found = mergedSolve(q; rounds = 1, dense = false)
            @test found.done.rounds == 1 || errorOfMerged(q; dense = false) <= 1
            @test errorOfMerged(q; rounds = 1, dense = false) <= 2
        end
        q = spreadProgram(:down, 32, 8, 8, 1)
        @test mergedSolve(q; rounds = 1, residual = :given,
                          dense = false).done.rounds == 0
        @test errorOfMerged(q; rounds = 1, dense = false) <
              errorOfMerged(q; rounds = 1, residual = :given, dense = false)
    end

    @testset "entries of the diagonal that are not positive" begin
        for kind in (:diagonal, :cores), seed in 1:3
            q = signsProgram(kind, 32, 8, 2, seed)
            setprecision(BigFloat, BITS) do
                x, A = exactDense(q; bits = BITS)
                found = mergedSolve(q; dense = false)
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
            @test errorOfMerged(q; dense = false) <= 30
        end
    end

    @testset "equalities" begin
        for (n, F, p, seed) in ((32, 8, 2, 1), (32, 8, 5, 2), (64, 16, 3, 3),
                                (128, 16, 6, 5))
            q = heldProgram(n, F, p, seed)
            found = mergedSolve(q; dense = false)
            hard = q.lowRank[2]
            @test found.done.setup === :basis
            @test maximum(abs, hard.U' * found.x .+ hard.β) <=
                  1e-11 * maximum(abs, found.x)
            @test errorOfMerged(q; dense = false) <= 30
            @test errorOfMerged(q; rounds = 1, dense = false) <= 2
            @test errorOfMerged(q) <= 30
            @test found.negativeCount == 0
        end
        # Columns on the equalities' directions.
        q = heldProgram(32, 8, 3, 6)
        at = MF.pointOf(q; dense = false)
        G = randn(Xoshiro(5), 32, 2)
        Y, _ = MF.solveAt(at, q, G)
        @test maximum(abs, q.lowRank[2].U' * Y) <= 1e-11 * maximum(abs, Y)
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
                @test errorIn(mergedSolve(q; held, dense = false).x, x,
                              Float64) <= 30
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
            @test errorIn(mergedSolve(q; held, dense = false).x, x,
                          Float64) <= 30
        end
        @test held.made + held.served == 5
    end

    @testset "columns of right-hand sides" begin
        q = spreadProgram(:down, 32, 8, 8, 2)
        at = MF.pointOf(q; dense = false)
        @test at isa MF.PointFactor
        G = randn(Xoshiro(5), 32, 3)
        Y, _ = MF.solveAt(at, q, G)
        Y1, _ = MF.solveAt(at, q, G; rounds = 1)
        setprecision(BigFloat, BITS) do
            _, A = exactDense(q; bits = BITS)
            exact = A \ big.(G)
            for j in 1:3
                @test errorIn(Y[:, j], exact[:, j], Float64) <= 100
                @test errorIn(Y1[:, j], exact[:, j], Float64) <= 2
                # (A column alone goes through other products of the
                # same sums: equal to their rounding, not bit for bit.)
                y, _ = MF.solveAt(at, q, G[:, j])
                @test isapprox(y, Y[:, j]; rtol = 1e-10)
            end
        end
    end

    @testset "the wall's span" begin
        for (θ, seed) in ((1e-9, 1), (1e-11, 2), (1e-7, 3))
            q, Z = wallProgram(24, θ, seed)
            setprecision(BigFloat, BITS) do
                x, A = exactDense(q; bits = BITS)
                e(found) = errorIn(found.x, x, Float64)
                walled = mergedSolve(q; wall = Z, dense = false)
                @test walled.done.span == 1
                @test e(walled) <= 100
                @test e(mergedSolve(q; wall = Z, rounds = 1, dense = false)) <=
                      10
                # Without the span the wall's own conditioning shows.
                @test e(mergedSolve(q; dense = false)) > 100 * e(walled)
                @test walled.negativeCount == 0
                # A caller's columns: any, and one nearly orthogonal to the
                # wall's vector, whose measure along it the working
                # precision would have to ε of the column's length.
                at = MF.pointOf(q; wall = Z, dense = false)
                @test at isa MF.WallPoint
                w = randn(Xoshiro(seed), 24)
                G = [randn(Xoshiro(seed + 10), 24) Float64.(A * big.(w))]
                Y, _ = MF.solveAt(at, q, G)
                exact = A \ big.(G)
                @test errorIn(Y[:, 1], exact[:, 1], Float64) <= 100
                @test errorIn(Y[:, 2], exact[:, 2], Float64) <= 100
            end
        end
    end

    @testset "the dense solve in the wide type" begin
        # The solve itself, on any quadratic whose condition number allows:
        # with a wall's conditioning, held to equalities, on a complex field
        # (above).
        dense(q) = begin
            at = MF.reducedPoint(q)
            setprecision(BigFloat, BITS) do
                errorIn(first(MF.solveAt(at, q)), first(exactHeld(q)), Float64)
            end
        end
        q, Z = wallProgram(24, 1e-9, 1)
        @test dense(q) <= 2
        @test dense(heldProgram(32, 50, 4, 4)) <= 2
        @test MF.negativeCount(MF.reducedPoint(q)) == 0
        # Where it is taken: before anything else on a dozen rows with as
        # many stored columns, with a wall or without; not on few columns,
        # where the factored form is the faster by far; and where more than
        # half the rows would be raised.
        rng = Xoshiro(4)
        many = Quadratic{Float64}(12; b = randn(rng, 12),
                                  D = Diagonal(1 .+ rand(rng, 12)),
                                  lowRank = [LowRank{Float64}(
                                      randn(rng, 12, 14), randn(rng, 14),
                                      Matrix(Diagonal(10 .^ (6 .* rand(rng,
                                                                       14)))))])
        @test mergedSolve(many).done.factor === :dense
        @test errorOfMerged(many) <= 2
        @test MF.pointOf(many; wall = randn(rng, 12)) isa MF.ReducedPoint
        @test mergedSolve(q).done.factor === :held
        @test MF.pointOf(q; wall = Z) isa MF.WallPoint
        @test errorOfMerged(q; wall = Z, rounds = 1) <= 10
        full = Quadratic{Float64}(24; b = randn(rng, 24),
                                  D = Diagonal(1 .+ rand(rng, 24)),
                                  lowRank = [LowRank{Float64}(
                                      randn(rng, 24, 26), randn(rng, 26),
                                      Matrix(Diagonal(10 .^ (3 .+ 3 .* rand(
                                          rng, 26)))))])
        @test MF.pointOf(full; dense = false).done.raised > 12
        @test mergedSolve(full).done.factor === :dense
        @test errorOfMerged(full) <= 2
        # (Where the dense solve declines such a quadratic, the factored
        # form takes it with every row raised.)
        stiffFull = grown(32; n = 32)(Xoshiro(1))
        @test errorOfMerged(stiffFull; rounds = 1) <= 2
        # Not where the wide type's own rounding would show: a family of
        # weight 1e15 beside a diagonal of ones.
        rng = Xoshiro(2)
        stiff = Quadratic{Float64}(16; b = randn(rng, 16),
                                   D = Diagonal(ones(16)),
                                   lowRank = [LowRank{Float64}(
                                       randn(rng, 16, 2), zeros(2),
                                       Matrix(Diagonal([1e15, 1e15])))])
        @test MF.reducedPoint(stiff) === nothing
        @test mergedSolve(stiff).done.factor === :held
        @test errorOfMerged(stiff) <= 30
    end

    @testset "the count's certificate" begin
        q = spreadProgram(:flat, 32, 8, 0, 1)
        sure = mergedSolve(q; count = :certified, dense = false)
        @test sure.status === :converged
        @test sure.negativeCount == 0
        @test sure.done.τ < 1e-6
        for seed in 1:3
            q = signsProgram(:cores, 32, 8, 2, seed)
            setprecision(BigFloat, BITS) do
                _, A = exactDense(q; bits = BITS)
                sure = mergedSolve(q; count = :certified, dense = false)
                @test sure.status === :notConcave
                @test sure.negativeCount == exactInertia(A)[1]
            end
        end
        q, _ = wallProgram(24, 1e-9, 1)
        @test mergedSolve(q; count = :certified).status === :converged
        @test first(MF.certifiedCount(MF.reducedPoint(q))) == 0
        # Where the rows raised and the columns outnumber the rows the
        # factored form has no certificate, and the quadratic formed densely
        # in the wide type has, whatever its condition number; but for a
        # diagonal over sixteen decades beside stiff cores, whose least
        # eigenvalue is within that matrix's own rounding.
        q = spreadProgram(:down, 32, 8, 4, 3)
        at = MF.pointOf(q; dense = false)
        @test length(at.raised) + size(at.setup.QE, 2) > 32
        @test first(MF.certifiedCount(at)) === nothing
        @test first(MF.certifiedCount(at, q)) == 0
        @test mergedSolve(q; count = :certified).status === :converged
        q = spreadProgram(:down, 32, 8, 16, 6)
        sure = mergedSolve(q; count = :certified)
        @test sure.status === :uncertified
        @test sure.negativeCount === nothing
        @test mergedSolve(q).negativeCount == 0
    end

    @testset "offset parts, couplings and mixed fields" begin
        Q = Quadratics
        check(q; indefinite::Bool = false, o...) = begin
            x, A = exactAny(q)
            T = eltype(q)
            setprecision(BigFloat, BITS) do
                e(found) = errorIn(found.x, x, T)
                found = mergedSolve(q; dense = false, o...)
                @test e(found) <= (indefinite ? 1000 : 30)
                @test e(mergedSolve(q; dense = false, rounds = 1, o...)) <= 2
                @test e(mergedSolve(q; rounds = 1, o...)) <= 2
                @test found.negativeCount == exactInertia(A)[1]
                sure = mergedSolve(q; count = :certified, o...)
                @test sure.negativeCount == exactInertia(A)[1]
            end
        end
        for seed in 1:2
            rng = Xoshiro(seed)
            g = only(grown(8; n = 32)(Xoshiro(seed)).lowRank)
            # The diagonal in parts about centres: one part, centres far
            # from the solution, and two parts on blocks.
            d = 1 .+ rand(rng, 32)
            check(Quadratic{Float64}(32; b = randn(rng, 32), lowRank = [g],
                                     D = Q.OffsetDiagonal(d, 10 .* randn(rng,
                                                                         32))))
            check(Quadratic{Float64}(32; b = randn(rng, 32), lowRank = [g],
                                     D = Q.OffsetDiagonal(d, 1e8 .* randn(rng,
                                                                          32))))
            groups = [LowRank{Float64}(randn(rng, 16, 3), randn(rng, 3),
                                       Matrix(Diagonal([1e8, 1e4, 1.0]));
                                       support = [1]),
                      LowRank{Float64}(randn(rng, 32, 4), randn(rng, 4),
                                       Matrix(Diagonal([1e10, 1e6, 1e2, 1.0]));
                                       support = [1, 2])]
            parts = [Q.OffsetDiagonal([2 .+ rand(rng, 16); zeros(16)],
                                      [randn(rng, 16); zeros(16)];
                                      support = [1]),
                     Q.OffsetDiagonal([zeros(16); 2 .+ rand(rng, 16)],
                                      [zeros(16); 3 .+ randn(rng, 16)];
                                      support = [2])]
            check(Quadratic{Float64}(32; b = randn(rng, 32), D = parts,
                                     blockSizes = [16, 16], lowRank = groups))
            # Couplings: pairs (T unitary on them), with a pointwise part
            # that is not definite, in chains of three (the package's sparse
            # factorization), and beside offset parts and equalities.
            pairs = Q.PointwiseCoupling(1, 2, 0.5 .* randn(rng, 16))
            check(Quadratic{Float64}(32; b = randn(rng, 32),
                                     D = 2 .+ rand(rng, 32),
                                     blockSizes = [16, 16], couplings = pairs,
                                     lowRank = groups))
            check(Quadratic{Float64}(32; b = randn(rng, 32),
                                     D = 0.2 .+ rand(rng, 32),
                                     blockSizes = [16, 16],
                                     couplings = Q.PointwiseCoupling(
                                         1, 2, 2 .* randn(rng, 16)),
                                     lowRank = groups); indefinite = true)
            chains = [Q.PointwiseCoupling(1, 2, 0.5 .* randn(rng, 12)),
                      Q.PointwiseCoupling(2, 3, 0.5 .* randn(rng, 12))]
            check(Quadratic{Float64}(
                36; b = randn(rng, 36), D = 3 .+ rand(rng, 36),
                blockSizes = [12, 12, 12], couplings = chains,
                lowRank = [LowRank{Float64}(
                    randn(rng, 36, 5), randn(rng, 5),
                    Matrix(Diagonal([1e10, 1e8, 1e4, 1e2, 1.0]));
                    support = [1, 2, 3])]))
            held = Q.Equalities(randn(rng, 32, 2), randn(rng, 2);
                                support = [1, 2])
            check(Quadratic{Float64}(32; b = randn(rng, 32), D = parts,
                                     blockSizes = [16, 16], couplings = pairs,
                                     lowRank = [groups; held]))
            # A complex field with a coupling.
            complexGroup = LowRank{ComplexF64}(
                randn(rng, ComplexF64, 32, 4), randn(rng, ComplexF64, 4),
                Matrix{ComplexF64}(Diagonal([1e10, 1e6, 1e2, 1.0]));
                support = [1, 2])
            check(Quadratic{ComplexF64}(
                32; b = randn(rng, ComplexF64, 32), D = 2 .+ rand(rng, 32),
                blockSizes = [16, 16], lowRank = [complexGroup],
                couplings = Q.PointwiseCoupling(
                    1, 2, 0.5 .* randn(rng, ComplexF64, 16))))
            # Mixed fields: a real block and a complex one, each with a
            # group of its field, without a coupling and with one; solved
            # on the realification, in the quadratic's own rows.
            real_ = LowRank(randn(rng, 12, 2), randn(rng, 2),
                            Matrix(Diagonal([1e6, 1.0])); support = [1])
            complex_ = LowRank(randn(rng, ComplexF64, 8, 3),
                               randn(rng, ComplexF64, 3),
                               Matrix{ComplexF64}(Diagonal([1e8, 1e4, 1.0]));
                               support = [2])
            mixed = Quadratic(28; blockSizes = [12, 8],
                              fields = [:real, :complex], b = randn(rng, 28),
                              D = 1 .+ rand(rng, 28),
                              lowRank = [real_, complex_])
            @test Q.isMixed(mixed)
            check(mixed)
            check(Quadratic(28; blockSizes = [12, 8],
                            fields = [:real, :complex], b = randn(rng, 28),
                            D = 2 .+ rand(rng, 20),
                            lowRank = [real_, complex_],
                            couplings = Q.PointwiseCoupling(
                                1, 2, collect(1:8), collect(1:8),
                                0.5 .* randn(rng, ComplexF64, 8))))
        end
        # With a coupling the columns' factor is held as without, and brought
        # into the basis of each point's pointwise factorization; a wall's
        # span is eliminated in the same way.
        rng = Xoshiro(11)
        group = LowRank{Float64}(randn(rng, 24, 4), randn(rng, 4),
                                 Matrix(Diagonal([1e10, 1e6, 1e2, 1.0]));
                                 support = [1, 2])
        point(ξ) = Quadratic{Float64}(24; b = randn(rng, 24),
                                      D = 2 .+ rand(rng, 24),
                                      blockSizes = [12, 12], lowRank = [group],
                                      couplings = Q.PointwiseCoupling(1, 2, ξ))
        held = MF.Held()
        for k in 1:3
            q = point(0.3 .* k .* ones(12))
            x, _ = exactAny(q)
            setprecision(BigFloat, BITS) do
                @test errorIn(mergedSolve(q; held, dense = false,
                                          rounds = 1).x, x, Float64) <= 2
            end
        end
        @test held.made == 1
        @test held.served == 2
        q = point(0.4 .* ones(12))
        x, A = exactAny(q)
        Z = eigen(Symmetric(Float64.(A))).vectors[:, 1:1]
        setprecision(BigFloat, BITS) do
            walled = mergedSolve(q; wall = Z, dense = false, rounds = 1)
            @test walled.done.span == 1
            @test errorIn(walled.x, x, Float64) <= 2
        end
    end

    @testset "without a factor group, without a diagonal" begin
        Q = Quadratics
        rng = Xoshiro(3)
        check(q) = begin
            x, A = exactAny(q)
            setprecision(BigFloat, BITS) do
                found = mergedSolve(q; dense = false)
                @test errorIn(found.x, x, Float64) <= 30
                @test found.negativeCount == exactInertia(A)[1]
                @test errorIn(mergedSolve(q; rounds = 1).x, x, Float64) <= 2
                @test mergedSolve(q; count = :certified).negativeCount ==
                      exactInertia(A)[1]
            end
        end
        # A pointwise part alone, and one held to equalities: no column,
        # no small system.
        check(Quadratic{Float64}(8; b = randn(rng, 8), D = 1 .+ rand(rng, 8)))
        check(Quadratic{Float64}(8; b = randn(rng, 8),
                                 D = [1 .+ rand(rng, 7); -0.5]))
        check(Quadratic{Float64}(8; b = randn(rng, 8), D = 1 .+ rand(rng, 8),
                                 lowRank = [Q.Equalities(randn(rng, 8, 2),
                                                         randn(rng, 2))]))
        check(Quadratic{Float64}(8; b = randn(rng, 8), D = 2 .+ rand(rng, 8),
                                 blockSizes = [4, 4],
                                 couplings = Q.PointwiseCoupling(
                                     1, 2, 0.5 .* randn(rng, 4))))
        check(Quadratic{Float64}(
            8; b = randn(rng, 8), blockSizes = [4, 4],
            D = Q.OffsetDiagonal(2 .+ rand(rng, 8), randn(rng, 8)),
            couplings = Q.PointwiseCoupling(1, 2, 0.5 .* randn(rng, 4)),
            lowRank = [Q.Equalities(randn(rng, 8, 1), randn(rng, 1);
                                    support = [1, 2])]))
        # An entry of the diagonal at zero that a column holds.
        check(Quadratic{Float64}(8; b = randn(rng, 8),
                                 D = [0.0; 1 .+ rand(rng, 7)],
                                 lowRank = [LowRank{Float64}(
                                     randn(rng, 8, 2), randn(rng, 2),
                                     Matrix(Diagonal([1e6, 1.0])))]))
        # No diagonal: nothing for the factored form to stand on, and the
        # dense solve takes the quadratic (up to 256 free rows).
        bare = Quadratic{Float64}(6; b = randn(rng, 6),
                                  lowRank = [LowRank{Float64}(
                                      randn(rng, 6, 8), randn(rng, 8),
                                      Matrix(Diagonal(1 .+ rand(rng, 8))))])
        @test mergedSolve(bare; dense = false).done.declined === :unsupported
        x, _ = exactAny(bare)
        found = mergedSolve(bare)
        @test found.done.factor === :dense
        setprecision(BigFloat, BITS) do
            @test errorIn(found.x, x, Float64) <= 2
        end
    end

    @testset "rule parts" begin
        Q = Quadratics
        # An operator rule wR₀ + Diag(e) on a block of ten pixels, coupled
        # entry by entry to a block of six, a diagonal on both and four
        # columns across them under cores of both signs; the exact solution
        # from the matrix built by hand.
        program(seed; stiff = 1e8, factorization = true, shift = 3.0) = begin
            rng = Xoshiro(seed)
            n1, n2 = 10, 6
            R₀ = Matrix(Symmetric(randn(rng, n1, n1)))
            w, e = 0.5, shift .+ rand(rng, n1)
            d = [rand(rng, n1); 1 .+ rand(rng, n2)]
            ξ = 0.3 .* randn(rng, n2)
            U, β = randn(rng, n1 + n2, 4), randn(rng, 4)
            C = Matrix(Diagonal([stiff, 1e3, 1.0, -0.5]))
            b = randn(rng, n1 + n2)
            q = Q.Quadratic(n1 + n2; b, D = d, blockSizes = [n1, n2],
                            couplings = Q.PointwiseCoupling(
                                1, 2, collect(1:n2), collect(1:n2), ξ),
                            rules = Q.RuleTerm(1, Q.DenseRule(R₀;
                                                              factorization),
                                               Q.DiagonalParameter(w, e)),
                            lowRank = Q.LowRank(U, β, C; support = [1, 2]))
            exact = setprecision(BigFloat, BITS) do
                A = Matrix{BigFloat}(Diagonal(big.(d)))
                A[1:n1, 1:n1] .+= big(w) .* big.(R₀) .+ Diagonal(big.(e))
                for i in 1:n2
                    A[i, n1+i] += big(ξ[i])
                    A[n1+i, i] += big(ξ[i])
                end
                UC = big.(U) * big.(C)
                A = A .+ UC * big.(U)'
                A = (A .+ A') ./ 2
                (A \ (big.(b) .- UC * big.(β)), exactInertia(A)[1], A)
            end
            (q, exact...)
        end
        for (o, counted) in (((;), true), ((; stiff = 1e12), true),
                             ((; factorization = false), false),
                             ((; shift = 0.0), true)), seed in 1:2
            q, x, count, _ = program(seed; o...)
            setprecision(BigFloat, BITS) do
                found = mergedSolve(q)
                @test found.done.factor === :rules
                @test errorIn(found.x, x, Float64) <= 2000
                @test errorIn(mergedSolve(q; rounds = 1).x, x, Float64) <= 2
                # The count is the package's for the rule block and the
                # pointwise part, with the columns' by Haynsworth; none
                # where the rule gives products alone.
                @test found.negativeCount === (counted ? count : nothing)
            end
        end
        # A column of right-hand sides.
        q, exact, _, A = program(1)
        at = MF.pointOf(q)
        @test at isa MF.RulePoint
        w = randn(Xoshiro(2), 16)
        y, _ = MF.solveAt(at, q, w; rounds = 1)
        setprecision(BigFloat, BITS) do
            @test errorIn(y, A \ big.(w), Float64) <= 2
        end
        # Held to an equality beside the rule: its column is part of the
        # border (the package's own direct solve refuses this).
        held = Q.Quadratic(16; b = Array(q.b), D = Array(q.D.diag),
                           blockSizes = [10, 6], couplings = q.couplings,
                           rules = q.rules,
                           lowRank = [q.lowRank;
                                      Q.Equalities(randn(Xoshiro(3), 16, 1),
                                                   randn(Xoshiro(4), 1);
                                                   support = [1, 2])])
        reference = heldReference(held)
        found = mergedSolve(held; rounds = 1)
        @test found.done.factor === :rules
        @test relativeTo(found.x, onS(reference)) <= 2
        @test found.negativeCount == count(<(0), reference.values)
        # A span beside the rule is eliminated around the rule's point
        # (its own test set below), whatever the span: here a vector that
        # is no wall's.
        spanned = mergedSolve(q; wall = randn(Xoshiro(4), 16), rounds = 1)
        @test spanned.done.span == 1
        setprecision(BigFloat, BITS) do
            @test errorIn(spanned.x, exact, Float64) <= 2
        end
    end

    @testset "rule parts on the package's examples" begin
        Q = Quadratics
        # Stiff columns across every block, beside the examples' own groups.
        stiff(T) = sizes -> [LowRank(rnd(MersenneTwister(77), T, sum(sizes), 3),
                                     rnd(MersenneTwister(78), T, 3),
                                     Matrix{T}(Diagonal([1e10, 1e5, 1.0])))]
        check(q; counted::Bool = true) = begin
            R = Q.isMixed(q) ? Q._realification(q) : q
            reference = heldReference(R)
            x, exact = onS(reference), count(<(0), reference.values)
            found = mergedSolve(q)
            @test found.done.factor === :rules
            @test relativeTo(found.x, x) <= 1e4
            @test relativeTo(mergedSolve(q; rounds = 1).x, x) <= 2
            @test found.negativeCount === (counted ? exact : nothing)
            found
        end
        # The shapes that the package's direct methods distinguish (an
        # operator rule or a port rule; pairs and chains on the package
        # side; couplings on the rule's ports), definite and not, the rule
        # factored or known by its products (MINRES in the package's solve
        # of the rule block, and then no count).
        for T in (Float64, ComplexF64), (i, shape) in enumerate(RULE_SHAPES),
                shift in (3.0, 0.0), factorization in (true, false)
            check(ruleQuadratic(MersenneTwister(100 + i), T; shape..., shift,
                                factorization, extra = stiff(T));
                  counted = factorization)
        end
        # Held to equalities beside the rule.
        for T in (Float64, ComplexF64), (i, shape) in
                enumerate(RULE_SHAPES[[1, 3, 4]]), shift in (3.0, 0.0)
            both = sizes -> [stiff(T)(sizes);
                             Q.Equalities(rnd(MersenneTwister(79), T,
                                              sum(sizes), 2),
                                          rnd(MersenneTwister(80), T, 2))]
            check(ruleQuadratic(MersenneTwister(200 + i), T; shape..., shift,
                                extra = both))
        end
        # Mixed fields, the photonic shape: a complex field with its port
        # rule beside a real density coupled to the rule's port, a complex
        # group across both; with a stiff group, the rule factored or
        # known by its products, an improper part stored or not.
        for (shift, factorization, improper) in
                ((2.0, true, false), (2.0, false, true), (-0.5, true, true),
                 (-0.5, false, false)), m in (6, 24), heavy in (false, true)
            rng = MersenneTwister(400 + m)
            data = photonicData(rng, m; shift, improper)
            if heavy
                U = randn(rng, ComplexF64, 2m, 3) ./ sqrt(2m)
                C = ComplexF64[1e10 0 0; 0 1e5 0; 0 0 1.0]
                data = merge(data, (groups = [
                    data.groups; (U = U, β = randn(rng, ComplexF64, 3), C = C,
                                  support = [1, 2])],))
            end
            q = mixedQuadratic(data, Float64; factorization)
            @test Q.isMixed(q)
            check(q; counted = factorization)
        end
        # The guard: where the step amplifies beyond the bound the solve
        # takes a round by itself, and none with the bound lifted. A rule
        # block with an eigenvalue of 1e-6 along a direction that a stiff
        # column holds: 𝒫⁻¹ is 1e6 there, where A⁻¹ is 1e-8.
        rng = Xoshiro(5)
        V = Matrix(qr(randn(rng, 10, 10)).Q)
        R₀ = V * Diagonal([1e-6; 1 .+ rand(rng, 9)]) * V'
        U = hcat([V[:, 1]; zeros(6)] .+ 0.1 .* randn(rng, 16),
                 randn(rng, 16, 2))
        q = Quadratic{Float64}(
            16; b = randn(rng, 16), D = [zeros(10); 1 .+ rand(rng, 6)],
            blockSizes = [10, 6],
            rules = Q.RuleTerm(1, Q.DenseRule(Matrix(Symmetric(R₀))),
                               Q.DiagonalParameter(1.0, zeros(10))),
            lowRank = LowRank(U, randn(rng, 3),
                              Matrix(Diagonal([1e8, 1e3, 1.0]))))
        found = mergedSolve(q)
        @test found.done.cancellation > 1e3
        @test found.done.rounds == 1
        x = onS(heldReference(q))
        @test relativeTo(found.x, x) <= 2
        open = mergedSolve(q; amplification = Inf)
        @test open.done.rounds == 0
        @test relativeTo(open.x, x) > 1e3
        # The columns' factor is held from point to point as without a
        # rule, while the rule's parameter and the diagonal move.
        held = MF.Held()
        for shift in (3.0, 3.5, 4.0)
            q = ruleQuadratic(MersenneTwister(7), Float64; RULE_SHAPES[4]...,
                              shift, extra = stiff(Float64))
            @test relativeTo(mergedSolve(q; held, rounds = 1).x,
                             onS(heldReference(q))) <= 2
        end
        @test held.made == 1
        @test held.served == 2
        # The diagonal in parts with centres beside a rule, on the rule's
        # block and on the other, far from the solution.
        for seed in 1:3
            rng = MersenneTwister(seed)
            m, n₂ = 10, 6
            n = m + n₂
            parts = [Q.OffsetDiagonal([rand(rng, m); zeros(n₂)],
                                      [randn(rng, m); zeros(n₂)];
                                      support = [1]),
                     Q.OffsetDiagonal([zeros(m); 1 .+ rand(rng, n₂)],
                                      [zeros(m); 1e4 .* randn(rng, n₂)];
                                      support = [2])]
            check(Quadratic{Float64}(
                n; b = randn(rng, n), D = parts, blockSizes = [m, n₂],
                couplings = Q.PointwiseCoupling(2, 1, 1:n₂, 1:n₂,
                                                0.3 .* randn(rng, n₂)),
                rules = Q.RuleTerm(1, Q.DenseRule(Matrix(Symmetric(
                                       randn(rng, m, m)))),
                                   Q.DiagonalParameter(0.5, 3 .+ rand(rng, m))),
                lowRank = LowRank(randn(rng, n, 4), randn(rng, 4),
                                  Matrix(Diagonal([1e10, 1e3, 1.0, -0.5])))))
        end
        # Declined, as the package's direct method refuses it: a rule over
        # variable fields.
        rng = MersenneTwister(9)
        over = Quadratic{Float64}(
            10; b = randn(rng, 10), D = 2 .+ rand(rng, 10), blockSizes = [5, 5],
            rules = Q.RuleTerm(1:2, Q.DensePortRule(0.5 .* randn(rng, 5, 5)),
                               Q.PortParameter(randomPortBlocks(rng, Float64,
                                                                5, 4))),
            lowRank = LowRank(randn(rng, 10, 2), randn(rng, 2),
                              Matrix(Diagonal([1e6, 1.0]))))
        @test mergedSolve(over).done.declined === :rules
    end

    @testset "a rule known by its products in the working precision" begin
        Q = Quadratics
        # The package's test rule of the minimal interface, which multiplies
        # and nothing else: its term of the errors is formed in the working
        # precision, the rest in the wide type, and the rounds leave what
        # that term rounds, ε|R||x| through A⁻¹ (0.4 to 9 ε on eight such
        # programs, from 0.7 to 38 without rounds: README).
        for seed in 1:3
            rng = MersenneTwister(500 + seed)
            m, n₂ = 12, 8
            n = m + n₂
            R₀ = Matrix(Symmetric(randn(rng, m, m)))
            parts = (; b = randn(rng, n),
                     D = [zeros(m); 1 .+ rand(rng, n₂)], blockSizes = [m, n₂],
                     couplings = Q.PointwiseCoupling(2, 1, 1:n₂, 1:n₂,
                                                     0.4 .* randn(rng, n₂)),
                     lowRank = LowRank(randn(rng, n, 3), randn(rng, 3),
                                       Matrix(Diagonal([1e10, 1e5, 1.0]))))
            ϑ = Q.DiagonalParameter(0.5, 3 .+ rand(rng, m))
            q = Quadratic{Float64}(n; parts...,
                                   rules = Q.RuleTerm(1, ProductsOnlyRule(R₀),
                                                      ϑ))
            # (The reference from the same quadratic with the dense rule.)
            x = onS(heldReference(Quadratic{Float64}(
                n; parts..., rules = Q.RuleTerm(
                    1, Q.DenseRule(R₀; factorization = false), ϑ))))
            @test !MF.wideProducts(only(q.rules).rule)
            @test relativeTo(mergedSolve(q).x, x) <= 400
            @test relativeTo(mergedSolve(q; rounds = 2).x, x) <= 100
        end
    end

    @testset "a wall's span with rule parts" begin
        Q = Quadratics
        stiff(T) = sizes -> [LowRank(rnd(MersenneTwister(77), T, sum(sizes), 3),
                                     rnd(MersenneTwister(78), T, 3),
                                     Matrix{T}(Diagonal([1e10, 1e5, 1.0])))]
        # A quadratic of the package's rule examples brought to a wall: its
        # least eigenvalues on the equalities' subspace moved to δ, 10δ, …
        # by a group along their vectors, which come with it.
        function atWall(make, δ::Float64, vectors::Int = 1)
            base = make(sizes -> [])
            T = eltype(base)
            reference = heldReference(base)
            V = reference.vectors[:, 1:vectors]
            V = T <: Complex ? T.(V) : T.(real.(V))
            to = [10.0^(j - 1) * δ - Float64(reference.values[j])
                  for j in 1:vectors]
            return make(sizes -> [LowRank(V, zeros(T, vectors),
                                          Matrix{T}(Diagonal(to)))]), V
        end
        # The package's direct method refuses a span beside rule parts, and
        # its conjugate gradients take the span's part in the working
        # precision; here the span's part is formed in the wide type
        # around the rule's point (`ruleWallPoint`). An operator rule and a
        # port rule, real and complex, factored or known by its products
        # (the package's dense reference rule multiplies in any type): the
        # wall's vector named, and one moved off it by 1e-3.
        for T in (Float64, ComplexF64), i in (2, 4),
                factorization in (true, false)
            make = extra -> ruleQuadratic(
                MersenneTwister(600 + i), T; RULE_SHAPES[i]..., shift = 3.0,
                factorization,
                extra = sizes -> [stiff(T)(sizes); extra(sizes)])
            q, V = atWall(make, 1e-8)
            reference = heldReference(q)
            x, exact = onS(reference), count(<(0), reference.values)
            off = V .+ 1e-3 .* rnd(MersenneTwister(3), T, size(V)...) ./
                       sqrt(size(V, 1))
            for wall in (V, off)
                found = mergedSolve(q; wall)
                @test found.done.factor === :rules
                @test found.done.span == 1
                @test relativeTo(found.x, x) <= 2
                @test relativeTo(mergedSolve(q; wall, rounds = 1).x, x) <= 2
                @test found.negativeCount === (factorization ? exact : nothing)
            end
            # Without the span the wall's own conditioning shows, and the
            # rounds on the stored quadratic's errors take it back.
            @test relativeTo(mergedSolve(q).x, x) > 1e3
            @test relativeTo(mergedSolve(q; rounds = 2).x, x) <= 2
            # A caller's columns.
            point = MF.pointOf(q; wall = V)
            @test point isa MF.WallPoint
            @test point.inner isa MF.RulePoint
            w = rnd(MersenneTwister(5), T, q.n, 2)
            fields = fieldsOnS(reference, w)
            Y, _ = MF.solveAt(point, q, w; rounds = 1)
            @test relativeTo(Y[:, 1], fields[:, 1]) <= 2
            @test relativeTo(Y[:, 2], fields[:, 2]) <= 2
        end
        # Held to two equalities beside the rule, the two least eigenvalues
        # on their subspace at 1e-8 and 1e-7. Both vectors named: no round
        # is needed (the fluxes are taken on the equalities' set in the
        # wide type; taken at the solution as rounded they left 20 ε on
        # one of these). One vector named: the held quadratic is near a
        # wall still, and the rounds, on the whole solution, take it back
        # (2.1e6 to 5.3e6 ε without them).
        for T in (Float64, ComplexF64), i in (2, 4)
            held = sizes -> [stiff(T)(sizes);
                             Q.Equalities(rnd(MersenneTwister(79), T,
                                              sum(sizes), 2),
                                          rnd(MersenneTwister(80), T, 2))]
            make = extra -> ruleQuadratic(
                MersenneTwister(700 + i), T; RULE_SHAPES[i]..., shift = 3.0,
                extra = sizes -> [held(sizes); extra(sizes)])
            q, V = atWall(make, 1e-8, 2)
            reference = heldReference(q)
            x, exact = onS(reference), count(<(0), reference.values)
            both = mergedSolve(q; wall = V)
            @test both.done.span == 2
            @test relativeTo(both.x, x) <= 2
            @test both.negativeCount == exact
            @test relativeTo(mergedSolve(q; wall = V[:, 1:1], rounds = 2).x,
                             x) <= 5
            # Without a span the rounds on the stored quadratic's errors,
            # taken on the equalities' set (`ontoSet`), reach it too (a
            # complex port rule: 3.1e5 ε left with the errors taken at the
            # solution as rounded).
            @test relativeTo(mergedSolve(q; rounds = 2).x, x) <= 2
            point = MF.pointOf(q; wall = V)
            w = rnd(MersenneTwister(5), T, q.n, 2)
            fields = fieldsOnS(reference, w)
            Y, _ = MF.solveAt(point, q, w)
            @test relativeTo(Y[:, 1], fields[:, 1]) <= 2
            @test relativeTo(Y[:, 2], fields[:, 2]) <= 2
        end
        # The photonic shape on mixed fields at a wall, the span on the
        # realification's rows.
        for factorization in (true, false)
            m = 6
            rng = MersenneTwister(400 + m)
            data = photonicData(rng, m; shift = 2.0)
            U = randn(rng, ComplexF64, 2m, 3) ./ sqrt(2m)
            C = ComplexF64[1e10 0 0; 0 1e5 0; 0 0 1.0]
            data = merge(data, (groups = [
                data.groups; (U = U, β = randn(rng, ComplexF64, 3), C = C,
                              support = [1, 2])],))
            base = heldReference(Q._realification(
                mixedQuadratic(data, Float64; factorization)))
            v = Float64.(real.(base.vectors[:, 1]))
            to = fill(1e-8 - Float64(base.values[1]), 1, 1)
            data = merge(data, (groupsRows = [
                (U = reshape(v, :, 1), β = zeros(1), C = to,
                 support = [1, 2])],))
            q = mixedQuadratic(data, Float64; factorization)
            @test Q.isMixed(q)
            reference = heldReference(Q._realification(q))
            found = mergedSolve(q; wall = v)
            @test found.done.span == 1
            @test relativeTo(found.x, onS(reference)) <= 2
            @test found.negativeCount ===
                  (factorization ? count(<(0), reference.values) : nothing)
        end
        # A rule known by its products in the working precision: its term
        # of the span's Schur complement is known to ε‖R‖, which is what
        # places the wall, and the span gains nothing that the rule's own
        # rounding does not take back (58 to 3200 ε at a wall of 1e-4; the
        # package's conjugate gradients with the span: 4e10 to 2.5e12).
        for seed in 1:3
            rng = MersenneTwister(500 + seed)
            m, n₂ = 12, 8
            n = m + n₂
            R₀ = Matrix(Symmetric(randn(rng, m, m)))
            parts = (; b = randn(rng, n),
                     D = [zeros(m); 1 .+ rand(rng, n₂)], blockSizes = [m, n₂],
                     couplings = Q.PointwiseCoupling(2, 1, 1:n₂, 1:n₂,
                                                     0.4 .* randn(rng, n₂)))
            ϑ = Q.DiagonalParameter(0.5, 3 .+ rand(rng, m))
            heavy = LowRank(randn(rng, n, 3), randn(rng, 3),
                            Matrix(Diagonal([1e10, 1e5, 1.0])))
            dense(groups) = Quadratic{Float64}(
                n; parts..., lowRank = groups,
                rules = Q.RuleTerm(1, Q.DenseRule(R₀; factorization = false),
                                   ϑ))
            base = heldReference(dense([heavy]))
            v = Float64.(real.(base.vectors[:, 1]))
            along = LowRank(reshape(v, :, 1), zeros(1),
                            fill(1e-4 - Float64(base.values[1]), 1, 1))
            q = Quadratic{Float64}(n; parts..., lowRank = [heavy, along],
                                   rules = Q.RuleTerm(1, ProductsOnlyRule(R₀),
                                                      ϑ))
            found = mergedSolve(q; wall = v)
            @test found.done.span == 1
            @test found.negativeCount === nothing
            @test relativeTo(found.x, onS(heldReference(dense([heavy,
                                                              along])))) <=
                  1e5
        end
        # A rule's block beside a block that nothing joins to it: the
        # span's part in each (`splitPoint`), the rule's block at its own
        # span point. A span in the rule's block alone, and one that
        # reaches every row.
        for seed in 1:2
            rng = Xoshiro(20 + seed)
            n₁, n₂ = 10, 8
            R₀ = Matrix(Symmetric(randn(rng, n₁, n₁)))
            w, e = 0.5, 3 .+ rand(rng, n₁)
            d = [rand(rng, n₁); 1 .+ rand(rng, n₂)]
            U₁, U₂ = randn(rng, n₁, 3), randn(rng, n₂, 3)
            C₁ = Matrix(Diagonal([1e10, 1e3, 1.0]))
            C₂ = Matrix(Diagonal([1e8, 1.0, -0.5]))
            λ, vectors = eigen(Symmetric(
                Diagonal(d[1:n₁]) + w .* R₀ + Diagonal(e) + U₁ * C₁ * U₁'))
            v = vectors[:, 1]
            groups = [LowRank(U₁, randn(rng, 3), C₁; support = [1]),
                      LowRank(U₂, randn(rng, 3), C₂; support = [2]),
                      LowRank(reshape(v, :, 1), zeros(1),
                              fill(1e-8 - λ[1], 1, 1); support = [1])]
            q = Quadratic{Float64}(
                n₁ + n₂; b = randn(rng, n₁ + n₂), D = d,
                blockSizes = [n₁, n₂], lowRank = groups,
                rules = Q.RuleTerm(1, Q.DenseRule(R₀),
                                   Q.DiagonalParameter(w, e)))
            @test MF.components(q) == [[1], [2]]
            reference = heldReference(q)
            x, exact = onS(reference), count(<(0), reference.values)
            within = reshape([v; zeros(n₂)], :, 1)
            across = within .+ 0.1 .* randn(rng, n₁ + n₂)
            for (wall, columns) in ((within, 1), (across, 2))
                found = mergedSolve(q; wall)
                @test found.done.factor === :apart
                @test found.done.span == columns
                @test relativeTo(found.x, x) <= 2
                @test found.negativeCount == exact
            end
            whole = mergedSolve(q; wall = within, apart = false)
            @test whole.done.factor === :rules
            @test relativeTo(whole.x, x) <= 2
            @test relativeTo(mergedSolve(q).x, x) > 1e3
        end
    end

    @testset "rounds beside equalities near a wall" begin
        Q = Quadratics
        # Stiff columns and two equalities, the least eigenvalues on the
        # equalities' subspace at 1e-8 and 1e-7. The rounds on the stored
        # quadratic's errors take them at the solution moved onto the
        # equalities' set in the wide type (`ontoSet`): taken at the
        # solution as rounded, which leaves that set by ε of its length,
        # the rounds kept none and left 8.5e4 to 3.3e6 ε on eleven of
        # twelve such quadratics, and 6.6 to 250 ε with one of the two
        # vectors named as a span.
        for T in (Float64, ComplexF64), seed in 1:3
            rng = Xoshiro(900 + seed)
            n = 24
            parts = (; b = randn(rng, T, n), D = 0.5 .+ rand(rng, n))
            groups = [LowRank(randn(rng, T, n, 4), randn(rng, T, 4),
                              Matrix{T}(Diagonal([1e10, 1e5, 1.0, -0.3]))),
                      Q.Equalities(randn(rng, T, n, 2), randn(rng, T, 2))]
            base = heldReference(Quadratic{T}(n; parts..., lowRank = groups))
            V = base.vectors[:, 1:2]
            V = T <: Complex ? T.(V) : T.(real.(V))
            to = [1e-8 - Float64(base.values[1]),
                  1e-7 - Float64(base.values[2])]
            along = LowRank(V, zeros(T, 2), Matrix{T}(Diagonal(to)))
            q = Quadratic{T}(n; parts..., lowRank = [groups; along])
            reference = heldReference(q)
            x = onS(reference)
            e(; o...) = relativeTo(mergedSolve(q; dense = false, o...).x, x)
            @test e() > 1e3
            @test e(; rounds = 1) <= 2
            @test e(; rounds = 1, wall = V[:, 1:1]) <= 2
            @test e(; wall = V) <= 2
            @test mergedSolve(q; dense = false, rounds = 1).negativeCount ==
                  count(<(0), reference.values)
        end
    end

    @testset "blocks that nothing joins, a solve each" begin
        Q = Quadratics
        rng = Xoshiro(3)
        core(w, r) = Matrix(Diagonal(w .* (1 .+ rand(rng, r))))
        group(blocks, rows, r, w) =
            LowRank{Float64}(randn(rng, rows, r), randn(rng, r), core(w, r);
                             support = blocks)
        g1, g2, g3 = group([1], 12, 3, 1e8), group([2], 10, 4, 1e4),
                     group([3], 6, 2, 1e3)
        g23 = group([2, 3], 16, 2, 1e6)
        e1 = Q.Equalities(randn(rng, 12, 2), randn(rng, 2); support = [1])
        e3 = Q.Equalities(randn(rng, 6, 1), randn(rng, 1); support = [3])
        # (A diagonal spread over eight decades on the second block.)
        d = [1 .+ rand(rng, 12); 10.0 .^ range(-8, 0; length = 10);
             1 .+ rand(rng, 6)]
        program(groups; D = d, o...) =
            Quadratic{Float64}(28; b = randn(rng, 28), D,
                               blockSizes = [12, 10, 6], lowRank = groups,
                               o...)
        # The sets of blocks, a point for each, and the solve against the
        # exact one; all the groups as one on every row (`apart = false`)
        # solve the same.
        check(q, sets; o...) = begin
            @test MF.components(q) == sets
            x, A = exactAny(q)
            setprecision(BigFloat, BITS) do
                e(found) = errorIn(found.x, x, Float64)
                point = MF.pointOf(q; dense = false, o...)
                @test point isa MF.SplitPoint
                @test [part.blocks for part in point.parts] == sets
                found = mergedSolve(q; dense = false, o...)
                @test found.done.factor === :apart
                @test e(found) <= 30
                @test e(mergedSolve(q; dense = false, rounds = 1, o...)) <= 2
                @test found.negativeCount == exactInertia(A)[1]
                @test mergedSolve(q; dense = false, count = :certified, o...
                                  ).negativeCount == exactInertia(A)[1]
                whole = MF.pointOf(q; dense = false, apart = false, o...)
                @test !(whole isa MF.SplitPoint)
                @test e(mergedSolve(q; dense = false, apart = false,
                                    rounds = 1, o...)) <= 2
                found
            end
        end
        # A group on each of two blocks, a third block with its diagonal
        # alone.
        check(program([g1, g2]), [[1], [2], [3]])
        # Equalities with the group that they meet, and on a block alone.
        check(program([g1, g2, e1, e3]), [[1], [2], [3]])
        # A group across two blocks joins them; so does a coupling.
        check(program([g1, g2, g23, e1]), [[1], [2, 3]])
        check(program([g1, g2, g3]; D = 2 .+ d,
                      couplings = Q.PointwiseCoupling(
                          1, 2, collect(1:10), collect(1:10),
                          0.5 .* randn(rng, 10))), [[1, 2], [3]])
        # Mixed fields, a group on each block of its field.
        mixed = Quadratic(28; blockSizes = [12, 8], fields = [:real, :complex],
                          b = randn(rng, 28), D = 1 .+ rand(rng, 28),
                          lowRank = [LowRank(randn(rng, 12, 2), randn(rng, 2),
                                             Matrix(Diagonal([1e6, 1.0]));
                                             support = [1]),
                                     LowRank(randn(rng, ComplexF64, 8, 3),
                                             randn(rng, ComplexF64, 3),
                                             Matrix{ComplexF64}(Diagonal(
                                                 [1e8, 1e4, 1.0]));
                                             support = [2])])
        @test length(MF.pointOf(mixed; dense = false).parts) == 2
        @test errorOfAny(mixed; dense = false, rounds = 1) <= 2
        # Columns of right-hand sides, part by part.
        q = program([g1, g2])
        x, A = exactAny(q)
        w = randn(rng, 28, 2)
        y, _ = MF.solveAt(MF.pointOf(q; dense = false), q, w; rounds = 1)
        setprecision(BigFloat, BITS) do
            @test errorIn(y, A \ big.(w), Float64) <= 2
        end
        # Held from point to point, part by part.
        held = MF.Held()
        for k in 1:3
            @test errorOfAny(program([g1, g2, e1, e3]; D = k .* d); held,
                             dense = false, rounds = 1) <= 2
        end
        @test held.made == 1
        @test held.served == 2
        @test all(part -> part.made == 1 && part.served == 2, held.parts[1:2])
        # Other sets of blocks: what was held is dropped.
        @test errorOfAny(program([g1, g2, g23, e1]); held, dense = false,
                         rounds = 1) <= 2
        @test held.made == 2
        @test length(held.parts) == 2
        # A wall's span beside them is each part's own. The eigenvector of
        # the least eigenvalue lies in one part, which alone eliminates
        # it; columns that reach every row leave each part its own pieces.
        Z = eigen(Symmetric(Float64.(A))).vectors[:, 1:1]
        walled = check(q, [[1], [2], [3]]; wall = Z)
        @test walled.done.span == 1
        Z = Matrix(qr(randn(rng, 28, 2)).Q)
        walled = check(q, [[1], [2], [3]]; wall = Z)
        @test walled.done.span == 6
    end

    @testset "groups that share no row, a basis each" begin
        Q = Quadratics
        rng = Xoshiro(4)
        core(w, r) = Matrix(Diagonal(w .* (1 .+ rand(rng, r))))
        group(blocks, rows, r, w) =
            LowRank{Float64}(randn(rng, rows, r), randn(rng, r), core(w, r);
                             support = blocks)
        g1, g2, g3 = group([1], 12, 3, 1e8), group([2], 10, 4, 1e4),
                     group([3], 6, 2, 1e3)
        d = 2 .+ [rand(rng, 12); 10.0 .^ range(-8, 0; length = 10);
                  rand(rng, 6)]
        # Blocks that couplings join are one quadratic, whose groups may
        # still fall into sets that share no row: each set has its basis
        # and its factor, and the Gram matrix is formed by the parts that
        # share no row in the basis of the pointwise factorization.
        check(q, sets, parts) = begin
            @test MF.components(q) == [[1, 2, 3]]
            @test MF.columnSets(q) == sets
            x, A = exactAny(q)
            setprecision(BigFloat, BITS) do
                e(found) = errorIn(found.x, x, Float64)
                point = MF.pointOf(q; dense = false)
                @test length(point.setup.sets) == length(sets)
                @test length(point.setup.parts) == parts
                found = mergedSolve(q; dense = false)
                @test e(found) <= 30
                @test e(mergedSolve(q; dense = false, rounds = 1)) <= 2
                @test found.negativeCount == exactInertia(A)[1]
                @test mergedSolve(q; dense = false, count = :certified
                                  ).negativeCount == exactInertia(A)[1]
                @test MF.pointOf(q; dense = false, apart = false
                                 ).setup.sets === nothing
                @test e(mergedSolve(q; dense = false, apart = false,
                                    rounds = 1)) <= 2
            end
        end
        program(groups, couplings; D = d) =
            Quadratic{Float64}(28; b = randn(rng, 28), D,
                               blockSizes = [12, 10, 6], lowRank = groups,
                               couplings)
        # The first block coupled to five rows of the second and the third
        # to five others: the rows of the first and third blocks' groups
        # stay apart, and so do the Gram matrix's two parts.
        chain = [Q.PointwiseCoupling(1, 2, collect(1:5), collect(1:5),
                                     0.5 .* randn(rng, 5)),
                 Q.PointwiseCoupling(2, 3, collect(6:10), collect(1:5),
                                     0.5 .* randn(rng, 5))]
        check(program([g1, g3], chain), [[1], [2]], 2)
        # The same couplings with a group on the second block as well: its
        # rows meet both, and the parts are one.
        check(program([g1, g2, g3], chain), [[1], [2], [3]], 0)
        # Held from point to point: every set's factor, and the whole.
        held = MF.Held()
        for k in 1:3
            @test errorOfAny(program([g1, g3], chain; D = k .* d); held,
                             dense = false, rounds = 1) <= 2
        end
        @test held.made == 1
        @test held.served == 2
        @test all(part -> part.made == 1 && part.served == 2, held.parts)
        # A wall's span joins the sets: one basis beside its columns, the
        # Gram matrix of its columns by the blocks that two groups share.
        q = program([g1, g3], chain)
        x, A = exactAny(q)
        Z = eigen(Symmetric(Float64.(A))).vectors[:, 1:1]
        walled = mergedSolve(q; wall = Z, dense = false, rounds = 1)
        @test walled.done.span == 1
        setprecision(BigFloat, BITS) do
            @test errorIn(walled.x, x, Float64) <= 2
        end
    end

    @testset "what it declines" begin
        # No entry of the diagonal positive beyond the dense solve's size
        # (what is refused of rule parts: with the package's examples).
        rng = Xoshiro(9)
        bare = Quadratic{Float64}(300; b = randn(rng, 300),
                                  lowRank = [LowRank{Float64}(
                                      randn(rng, 300, 4), zeros(4),
                                      Matrix(Diagonal(ones(4))))])
        @test mergedSolve(bare).done.declined === :unsupported
    end
end
