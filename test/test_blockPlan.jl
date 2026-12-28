# Tests for block plans (developer notes §6, "Block plans"): the plan's
# structure (the pairs of groups that share rows, the chunks and their runs),
# and the block path, each chunk a quadratic of its own, against the whole
# quadratic and against exact references (BigFloat, as in
# test_blockedSolve.jl). Helpers (rnd, exactSystem, relativeError, ε) come
# from helpers.jl.

# A quadratic of five chunks: blocks 1 and 2 joined by a group and coupled
# entrywise (pairs); block 3 with a group of its own, indefinite; blocks 4,
# 5 and 6 joined by couplings into larger components, with a group on 4 and
# 6; block 9 with a group of its own; and blocks 7 and 8, which nothing
# joins, one diagonal chunk. `shift` moves the diagonal: at 8, A ≻ 0; at 0,
# A is indefinite. With `loose`, block 7's diagonal is zero, which makes A
# singular.
function chunkedQuadratic(rng, T, shift; loose = false)
    sizes = [3, 3, 4, 5, 5, 5, 2, 3, 4]
    n = sum(sizes)
    RealT = real(T)
    couplings = [PointwiseCoupling(1, 2, rnd(rng, T, 3)),
                 PointwiseCoupling(4, 5, randperm(rng, 5)[1:4],
                                   randperm(rng, 5)[1:4], rnd(rng, T, 4)),
                 PointwiseCoupling(5, 6, randperm(rng, 5)[1:3],
                                   randperm(rng, 5)[1:3], rnd(rng, T, 3)),
                 PointwiseCoupling(4, 6, [1, 2], [3, 4], rnd(rng, T, 2))]
    M = rnd(rng, T, 2, 2)
    groups = [LowRank(rnd(rng, T, 6, 2), rnd(rng, T, 2), Hermitian(M * M');
                      support = [1, 2]),
              LowRank(rnd(rng, T, 4, 1), rnd(rng, T, 1),
                      -fill(RealT(0.05), 1, 1); support = [3]),
              LowRank(rnd(rng, T, 10, 2), rnd(rng, T, 2),
                      Matrix{RealT}(I, 2, 2); support = [4, 6]),
              LowRank(rnd(rng, T, 4, 1), rnd(rng, T, 1), ones(RealT, 1, 1);
                      support = [9])]
    d = RealT.(shift .+ rand(rng, n))
    loose && (d[blockRange(BlockLayout(sizes), 7)] .= 0)
    return Quadratic{T}(n; c = rnd(rng, RealT), b = rnd(rng, T, n),
                        D = Diagonal(d), lowRank = groups, couplings,
                        blockSizes = sizes)
end

@testset "block plans: structure" begin
    rng = Xoshiro(90)
    q = chunkedQuadratic(rng, Float64, 8.0)
    plan = blockPlan(q; path = :blocks)
    @test plan isa BlockPlan
    @test [chunk.blocks for chunk in plan.chunks] ==
          [[1, 2], [3], [4, 5, 6], [7, 8], [9]]
    @test [chunk.groups for chunk in plan.chunks] == [[1], [2], [3], [], [4]]
    @test [chunk.couplings for chunk in plan.chunks] ==
          [[1], [], [2, 3, 4], [], []]
    @test all(chunk.path === :blocks for chunk in plan.chunks)
    @test plan.pairs == [(1, 1), (2, 2), (3, 3), (4, 4)]
    @test vcat(plan.runs...) == 1:5
    @test occursin("5 chunks", sprint(show, plan))
    # The path :whole: one chunk, the pairs the same; and :auto's, for a
    # quadratic this small (developer notes §6, "Who decides the path").
    whole = blockPlan(q; path = :whole)
    @test length(whole.chunks) == 1 && whole.chunks[1].path === :whole
    @test whole.pairs == plan.pairs
    @test only(blockPlan(q).chunks).path === :whole
    # Groups that share a block pair up through it, and only those.
    layout = BlockLayout([1, 1, 1, 1])
    @test Quadratics._groupPairs(layout, [[1, 2], [2], [3], [3, 4], [4]]) ==
          [(1, 1), (1, 2), (2, 2), (3, 3), (3, 4), (4, 4), (4, 5), (5, 5)]
    # One component has nothing to split, whatever the path asked.
    single = Quadratic(4; D = ones(4), blockSizes = [2, 2],
                       lowRank = [LowRank(ones(4), 0.0, 1.0)])
    @test only(blockPlan(single; path = :blocks).chunks).path === :whole
    # A plan serves every quadratic of its structure, whatever the values:
    # the same draws at another shift solve as with a plan of their own.
    shifted = chunkedQuadratic(Xoshiro(90), Float64, 9.0)
    reused = solve(shifted; plan)
    @test reused.status === :converged &&
          reused.x == solve(shifted; plan = blockPlan(shifted;
                                                      path = :blocks)).x
    # A plan of another structure is refused: another layout, or couplings
    # drawn at other coordinates of the same blocks (couplings 2 and 3).
    other = chunkedQuadratic(rng, Float64, 8.0)
    @test_throws ArgumentError solve(other; plan)
    @test_throws ArgumentError solve(single; plan)
    @test_throws ArgumentError definiteCheck(single; plan)
    # A coupling moved within its blocks is another structure too: the
    # chunk would apply it where the plan put it (a false λ_min of 0.1 for a
    # true 1.0, before the check compared the couplings' coordinates).
    coupled(r) = Quadratic(6; b = ones(6), D = [1.0, 3.0, 1.0, 3.0, 5.0, 5.0],
                           blockSizes = [2, 2, 2],
                           couplings = PointwiseCoupling(1, 2, [r], [r], [0.9]),
                           lowRank = LowRank([1.0, 1.0], 0.0; support = [3]))
    moved, elsewhere = coupled(2), blockPlan(coupled(1); path = :blocks)
    @test definiteCheck(moved; plan = blockPlan(moved; path = :blocks)).λ ≈
          1.0
    @test_throws ArgumentError definiteCheck(moved; plan = elsewhere)
    @test_throws ArgumentError solve(moved; plan = elsewhere)
    # Exact counts (a window of zero) on the block path, as on the whole: an
    # indefinite A of two chunks is not called definite.
    indefinite = Quadratic(4; D = [2.0, 3.0, -1.0, 4.0], blockSizes = [2, 2],
                           lowRank = LowRank([1.0, 1.0], 0.0; support = [1]))
    exact = InertiaCount(Float64; singularTolerance = 0)
    for path in (:blocks, :whole)
        check = definiteCheck(indefinite; method = exact,
                              plan = blockPlan(indefinite; path))
        @test check.status === :notConcave && check.negativeCount == 1
    end
    @test_throws ArgumentError blockPlan(q; path = :nowhere)
end

@testset "block path against the whole and exact references: $(B.name), \
          $T" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(91)
    for (shift, loose) in ((8.0, false), (0.0, false), (8.0, true))
        q = B.to(chunkedQuadratic(rng, T, shift; loose))
        blocks, whole = blockPlan(q; path = :blocks),
                        blockPlan(q; path = :whole)
        @test length(blocks.chunks) == 5
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        normA = normBound(q)
        separated = minimum(abs, λexact) > 1e6 * ε(T) * normA

        # The stationary point and the fields.
        byChunks, byWhole = solve(q; plan = blocks), solve(q; plan = whole)
        @test B.name == "CPU" || byChunks.x isa B.array
        @test byChunks.status === byWhole.status
        @test byChunks.negativeCount == byWhole.negativeCount
        @test byChunks.coreRank == byWhole.coreRank
        @test byChunks.factorizationError <= 100 * ε(T)
        if loose
            @test byChunks.status === :singular
        else
            condition = Float64(maximum(abs, λexact) /
                                minimum(abs, λexact))
            @test relativeError(byChunks.x, A \ rhs) <=
                  1e3 * condition * ε(T)
            @test byChunks.residual <= 100 * ε(T)
            separated && @test byChunks.negativeCount ==
                               count(<(0), λexact)
            W = rnd(rng, T, q.n, 2)
            fields = solve(q, B.to(W); plan = blocks)
            @test relativeError(fields.x, A \ big.(W)) <=
                  1e3 * condition * ε(T)
            # The combined solve, bit for bit the two apart.
            x, Y = similar(fields.x, q.n), similar(fields.x)
            stationary, both = solve!(x, Y, q, B.to(W); plan = blocks)
            @test Array(x) == Array(byChunks.x) && Array(Y) == Array(fields.x)
            @test stationary.status === byChunks.status
        end

        # λ_min, its eigenvector and the counts.
        eigen = definiteCheck(q; plan = blocks)
        reference = definiteCheck(q; plan = whole)
        @test eigen.status === :converged
        @test abs(eigen.λ - λexact[1]) <= 1e3 * ε(T) * normA
        @test abs(eigen.λ - reference.λ) <= 1e3 * ε(T) * normA
        @test eigen.bracket[1] <= λexact[1] + 1e3 * ε(T) * normA
        @test eigen.bracket[2] >= λexact[1] - 1e3 * ε(T) * normA
        @test eigen.negativeCount == reference.negativeCount
        @test eigen.coreRank == reference.coreRank
        @test eigen.residual <= 1e3 * ε(T)
        @test norm(Array(eigen.w)) ≈ 1 rtol = 100 * ε(T)
        @test B.name == "CPU" || eigen.w isa B.array
        separated && @test eigen.negativeCount == count(<(0), λexact)
        counts = definiteCheck(q; method = InertiaCount(T), plan = blocks)
        @test counts.status ===
              definiteCheck(q; method = InertiaCount(T), plan = whole).status
        @test counts.status === (loose ? :singular :
                                 shift > 0 ? :definite : :notConcave)
        counts.status === :definite && @test countsAbove(λexact[1], T) do method
            definiteCheck(q; method, plan = blocks)
        end
        @test counts.negativeCount == eigen.negativeCount ||
              counts.status === :definite

        # A workspace reused keeps every result.
        workspace = Workspace()
        solve(q; plan = blocks, workspace)
        definiteCheck(q; plan = blocks, workspace)
        @test isequal(Array(solve(q; plan = blocks, workspace).x),
                      Array(byChunks.x))
        @test definiteCheck(q; plan = blocks, workspace).λ == eigen.λ
    end
end

@testset "block path: results independent of the runs" begin
    rng = Xoshiro(92)
    for shift in (8.0, 0.0)
        q = chunkedQuadratic(rng, Float64, shift)
        plan = blockPlan(q; path = :blocks)
        results = map(([1:5], [1:2, 3:5], [1:1, 2:2, 3:3, 4:4, 5:5])) do runs
            planned = BlockPlan(plan.layout, plan.supports, plan.closures,
                                plan.pairs, plan.chunks, runs)
            (solve(q; plan = planned), definiteCheck(q; plan = planned),
             definiteCheck(q; method = InertiaCount(), plan = planned))
        end
        for (x, eigen, counts) in results[2:end]
            @test x.x == results[1][1].x && x.residual == results[1][1].residual
            @test eigen.λ == results[1][2].λ && eigen.w == results[1][2].w
            @test eigen.bracket == results[1][2].bracket
            @test counts.status === results[1][3].status
        end
    end
end

@testset "block path: statuses and options compose" begin
    rng = Xoshiro(93)
    q = chunkedQuadratic(rng, Float64, 8.0)
    plan = blockPlan(q; path = :blocks)
    # Without status counts only the count at 0 is taken, as for the whole.
    method = DirectSolve(Float64; statusCounts = false)
    @test solve(q; method, plan).x ==
          solve(q; plan).x
    # A chunk with a negative eigenvalue makes the whole not concave.
    indefinite = chunkedQuadratic(Xoshiro(93), Float64, 8.0)
    indefinite.lowRank[2].C .= -1e3
    result = solve(indefinite; plan)
    @test result.status === :notConcave && result.negativeCount == 1
    @test definiteCheck(indefinite; plan).negativeCount == 1
    @test definiteCheck(indefinite; plan).λ < 0
    # The iterative methods ignore the plan.
    @test solve(q; method = ConjugateGradient(), plan).status === :converged
    @test definiteCheck(q; method = PreconditionedLanczos(), plan).status ===
          :converged
end

# A quadratic with a border (developer notes §6, "The border"): six blocks of
# three, groups of their own on blocks 1, 3 and 5, blocks 1 and 3 coupled
# entrywise, and a group of rank one over every block (an objective over
# every item), so that blocks 2, 4 and 6, which nothing else joins, are
# loose. `shift` moves the diagonal: at 8, A ≻ 0; at 0, A is indefinite.
# With `tiny`, a loose coordinate's diagonal entry is 10⁻¹⁴, in the border's
# small set at σ = 0; with `singular`, block 5's diagonal is zero, so that
# its chunk, a group of rank two on three coordinates, is singular at σ = 0
# in a direction the border reaches (A itself is not).
function borderedQuadratic(rng, T, shift; tiny = false, singular = false)
    RealT = real(T)
    sizes = fill(3, 6)
    n = sum(sizes)
    M = rnd(rng, T, 2, 2)
    groups = [LowRank(rnd(rng, T, 3, 2), rnd(rng, T, 2), Hermitian(M * M');
                      support = [1]),
              LowRank(rnd(rng, T, 3, 2), rnd(rng, T, 2),
                      RealT[1 0.3; 0.3 -0.5]; support = [3]),
              LowRank(rnd(rng, T, 3, 2), rnd(rng, T, 2),
                      RealT[0.5 0; 0 1]; support = [5]),
              LowRank(rnd(rng, T, n, 1) ./ 2, rnd(rng, T, 1),
                      ones(RealT, 1, 1))]
    d = RealT.(shift .+ rand(rng, n))
    tiny && (d[4] = RealT(1e-14))
    singular && (d[13:15] .= 0)
    return Quadratic{T}(n; c = rnd(rng, RealT), b = rnd(rng, T, n),
                        D = Diagonal(d), lowRank = groups,
                        couplings = [PointwiseCoupling(1, 3,
                                                       rnd(rng, T, 3) ./ 4)],
                        blockSizes = sizes)
end

@testset "the border: structure, options and the fallback" begin
    rng = Xoshiro(94)
    q = borderedQuadratic(rng, Float64, 8.0)
    plan = blockPlan(q; path = :blocks)
    @test plan.border == [4] && plan.loose == [2, 4, 6]
    @test [chunk.blocks for chunk in plan.chunks] == [[1, 3], [5]]
    @test [chunk.groups for chunk in plan.chunks] == [[1, 2], [3]]
    @test occursin("a border of 1 group", sprint(show, plan))
    # Without its border the structure is one chunk, which an empty border
    # on the block path keeps; :auto keeps a quadratic this small whole.
    auto = blockPlan(q)
    @test only(auto.chunks).path === :whole && isempty(auto.border)
    @test isempty(blockPlan(q; path = :blocks, border = Int[]).border)
    @test blockPlan(q; path = :blocks, border = [4]).border == [4]
    @test_throws ArgumentError blockPlan(q; path = :blocks, border = :none)
    @test_throws ArgumentError blockPlan(q; path = :blocks, border = [5])
    # A shared block: block 1 met by four groups that reach other blocks
    # (level two's shape) casts their rows as a border of groups.
    star = Quadratic(15; D = ones(15), blockSizes = fill(3, 5),
                     lowRank = [LowRank(ones(3), 0.0; support = [1]);
                                [LowRank(ones(6), 0.0; support = [1, k])
                                 for k in 2:5]])
    starPlan = blockPlan(star; path = :blocks)
    @test starPlan.border == 2:5 && starPlan.loose == 2:5
    @test only(starPlan.chunks).groups == [1]
    # The results do not depend on the runs.
    solutions = map(([1:2], [1:1, 2:2])) do runs
        planned = BlockPlan(plan.layout, plan.supports, plan.closures,
                            plan.pairs, plan.chunks, runs, plan.border,
                            plan.loose)
        (solve(q; plan = planned), definiteCheck(q; plan = planned))
    end
    @test solutions[1][1].x == solutions[2][1].x
    @test solutions[1][2].λ == solutions[2][2].λ &&
          solutions[1][2].w == solutions[2][2].w
    # A chunk singular at σ = 0 in a direction the border reaches: the
    # composition is not trusted there, and the solve's setup is the whole
    # quadratic's; elsewhere it composes.
    singular = borderedQuadratic(Xoshiro(95), Float64, 8.0; singular = true)
    singularPlan = blockPlan(singular; path = :blocks)
    @test Quadratics._directSetup(DirectSolve(), singular, Workspace(),
                                  singularPlan) isa Quadratics._DirectSetup
    @test Quadratics._directSetup(DirectSolve(), q, Workspace(),
                                  plan) isa Quadratics._ChunkedSetup
    @test solve(singular; plan = singularPlan).status === :converged
end

@testset "the border against the whole and exact references: $(B.name), \
          $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(96)
    for (shift, options) in ((8.0, (;)), (0.0, (;)), (8.0, (; tiny = true)),
                             (8.0, (; singular = true)))
        q = B.to(borderedQuadratic(rng, T, shift; options...))
        bordered, whole = blockPlan(q; path = :blocks),
                          blockPlan(q; path = :whole)
        @test bordered.border == [4]
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        normA = normBound(q)
        separated = minimum(abs, λexact) > 1e6 * ε(T) * normA
        condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))

        # The stationary point and the fields.
        byBorder, byWhole = solve(q; plan = bordered), solve(q; plan = whole)
        @test B.name == "CPU" || byBorder.x isa B.array
        @test byBorder.status === byWhole.status
        @test byBorder.negativeCount == byWhole.negativeCount
        @test byBorder.coreRank == byWhole.coreRank
        @test byBorder.residual <= 100 * ε(T)
        @test relativeError(byBorder.x, A \ rhs) <= 1e3 * condition * ε(T)
        separated && @test byBorder.negativeCount == count(<(0), λexact)
        W = rnd(rng, T, q.n, 2)
        fields = solve(q, B.to(W); plan = bordered)
        @test fields.residual <= 100 * ε(T)
        @test relativeError(fields.x, A \ big.(W)) <= 1e3 * condition * ε(T)
        x, Y = similar(fields.x, q.n), similar(fields.x)
        stationary, both = solve!(x, Y, q, B.to(W); plan = bordered)
        @test Array(x) == Array(byBorder.x) && Array(Y) == Array(fields.x)

        # λ_min, its eigenvector and the counts.
        eigen = definiteCheck(q; plan = bordered)
        reference = definiteCheck(q; plan = whole)
        @test eigen.status === :converged
        @test abs(eigen.λ - λexact[1]) <= 1e3 * ε(T) * normA
        @test abs(eigen.λ - reference.λ) <= 1e3 * ε(T) * normA
        @test eigen.bracket[1] <= λexact[1] + 1e3 * ε(T) * normA
        @test eigen.bracket[2] >= λexact[1] - 1e3 * ε(T) * normA
        @test eigen.negativeCount == reference.negativeCount
        @test eigen.coreRank == reference.coreRank
        @test eigen.residual <= 1e3 * ε(T)
        @test B.name == "CPU" || eigen.w isa B.array
        separated && @test eigen.negativeCount == count(<(0), λexact)
        counts = definiteCheck(q; method = InertiaCount(T), plan = bordered)
        @test counts.status ===
              definiteCheck(q; method = InertiaCount(T), plan = whole).status
        @test counts.status === (λexact[1] > 0 ? :definite : :notConcave)
        λexact[1] > 0 && @test countsAbove(λexact[1], T) do method
            definiteCheck(q; method, plan = bordered)
        end

        # A workspace reused keeps every result.
        workspace = Workspace()
        solve(q; plan = bordered, workspace)
        definiteCheck(q; plan = bordered, workspace)
        @test isequal(Array(solve(q; plan = bordered, workspace).x),
                      Array(byBorder.x))
        @test definiteCheck(q; plan = bordered, workspace).λ == eigen.λ
    end
end

DEBUGGING &&
@testset "a border's core row that is zero within the core: $(B.name), \
          $T" for B in BACKENDS, T in B.eltypes
    # Five blocks of two: groups of their own on the first three, a group
    # over those three and an equality over the last two, which are loose,
    # the last two groups the border. Of the equality's coordinates two are
    # eliminated, with terms 1/dᵢ = 4 and −4 that cancel exactly, and two
    # stay in the border's small set, |dᵢ| far below its threshold: the
    # equality's row of the core is zero, its column meeting no other of
    # the border's, and takes its scale from the terms that cancelled
    # (developer notes §6, "The equilibration scales the core on its own").
    # The composition's solve beside the whole quadratic's and the
    # saddle-point system's in BigFloat, whose condition number is 1/|dᵢ|.
    rng = Xoshiro(98)
    RealT = real(T)
    sizes = fill(2, 5)
    n = sum(sizes)
    for power in (3 / 4, 5 / 8)
        tiny = RealT(Float64(ε(T))^power)
        d = RealT.(1 .+ rand(rng, n))
        d[7:10] .= RealT[1 // 4, -1 // 4, tiny, 3 * tiny]
        own = [LowRank(rnd(rng, T, 2, 1), zeros(T, 1),
                       fill(RealT(7 // 10), 1, 1); support = [k])
               for k in 1:3]
        over = LowRank(rnd(rng, T, 6, 1), zeros(T, 1),
                       fill(RealT(3 // 10), 1, 1); support = [1, 2, 3])
        held = Quadratics.Equalities(ones(T, 4, 1), T[1 // 4];
                                     support = [4, 5])
        q = B.to(Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                              lowRank = [own; over; held],
                              blockSizes = sizes))
        bordered = blockPlan(q; path = :blocks, border = [4, 5])
        whole = blockPlan(q; path = :whole)
        @test bordered.border == [4, 5] && bordered.loose == [4, 5]
        x = onS(heldReference(q))
        byBorder, byWhole = solve(q; plan = bordered), solve(q; plan = whole)
        @test B.name == "CPU" || byBorder.x isa B.array
        @test byBorder.status === byWhole.status
        @test byBorder.negativeCount == byWhole.negativeCount
        @test byBorder.residual <= 100 * ε(T)
        @test relativeError(byBorder.x, x) <=
              16 * max(relativeError(byWhole.x, x), Float64(ε(T)))
        counts = definiteCheck(q; method = InertiaCount(T), plan = bordered)
        @test counts.status ===
              definiteCheck(q; method = InertiaCount(T), plan = whole).status
    end
end

# Many small components (developer notes §6, "Many small chunks"): blocks
# of one coordinate, as many as two and a half times the order the grouped
# path merges up to, each with a group of rank one of its own, the first
# twenty paired by couplings; with `spanning`, a group of rank one over
# every block too, the border. `shift` moves the diagonal: at 4, A ≻ 0; at
# 0, A is indefinite.
function smallComponents(rng, T, shift; spanning = false)
    RealT = real(T)
    n = 5 * Quadratics._MERGED_COLUMNS ÷ 2
    groups = [LowRank(rnd(rng, T, 1, 1) ./ 2, rnd(rng, T, 1),
                      fill(RealT(randn(rng)), 1, 1); support = [k])
              for k in 1:n]
    spanning && push!(groups, LowRank(rnd(rng, T, n, 1) ./ 4,
                                      rnd(rng, T, 1), ones(RealT, 1, 1)))
    couplings = [PointwiseCoupling(k, k + 1, rnd(rng, T, 1) ./ 4)
                 for k in 1:2:20]
    return Quadratic{T}(n; c = rnd(rng, RealT), b = rnd(rng, T, n),
                        D = Diagonal(RealT.(shift .+ rand(rng, n))),
                        lowRank = groups, couplings, blockSizes = ones(Int, n))
end

@testset "a chunk eliminated from the border's count: its term within its \
          bound of that of each matrix the block stands for ($T)" for
        T in (Float32, Float64, ComplexF32, ComplexF64)
    # The block K = [B G; Gᴴ −P] with an eigenvalue of B down to 10⁵
    # roundings, and the matrices within E of it: P + GᴴB⁻¹G of each, by
    # `_eliminated`, and i₋(B). A block of the border's columns alone too.
    Q, rng, r = Quadratics, Xoshiro(31), 3
    for N in (0, 1, 8), least in (1, sqrt(1e5 * ε(T)), 1e5 * ε(T))
        values = [real(T)(least); rand(rng, (-1, 1), max(N - 1, 0)) .*
                                  (1 .+ rand(rng, real(T), max(N - 1, 0)))]
        values = values[1:N]
        V = Matrix(qr(rnd(rng, T, N, N)).Q)
        G, P = rnd(rng, T, N, r), rnd(rng, T, r, r)
        K = Matrix{T}(Hermitian([V*Diagonal(values)*V' G; G' -(P*P')]))
        E = ε(T) .* abs.(K)
        (; negative, term, bound) = Q._eliminated(K, z -> E * z, N)
        @test negative == Q._Count(count(<(0), values))
        for z in (ones(real(T), r), rand(rng, real(T), r)), _ in 1:4
            Δ = rnd(rng, T, N + r, N + r)
            Δ = E .* (Δ .+ Δ') ./ (abs.(Δ) .+ abs.(Δ'))
            exact = big.(K) .+ big.(Δ)
            schur = exact[1:N, N+1:end]' * (exact[1:N, 1:N] \
                                            exact[1:N, N+1:end]) .-
                    exact[N+1:end, N+1:end]
            @test all(abs.(schur .- term) * z .<= bound(z))
        end
        # The bound is of the size of the error, not of the terms.
        N == 8 && least == 1 &&
            @test maximum(bound(ones(real(T), r))) <= 1e5 * ε(T)
    end
    # No term where B's inertia is open, one eigenvalue of its three below
    # zero and one at it.
    K = zeros(T, 5, 5)
    K[1:3, 1:3] .= [1 1 0; 1 1 0; 0 0 -1]
    (; negative, term) = Q._eliminated(K, z -> ε(T) .* (abs.(K) * z), 3)
    @test term === nothing && (negative.low, negative.high) == (1, 2)
end

@testset "a chunk's term again in the extended type, by the working \
          precision's inverse ($T)" for
        T in (Float32, Float64, ComplexF32, ComplexF64)
    # A bordered matrix whose last two columns are taken for the border's,
    # at shifts ever nearer to an eigenvalue of what the others make: the
    # solve is off by the distance's inverse in roundings, and that counts in
    # its square. At the eigenvalue the working precision does not certify
    # the others' block, and it is formed again.
    Q, rng, R, n, p, r = Quadratics, Xoshiro(59), real(T), 30, 6, 2
    TE = Q._extendedType(T)
    TB = T <: Complex ? Complex{BigFloat} : BigFloat
    for small in (false, true)
        d = R.(1 .+ rand(rng, n))
        q = Quadratic{T}(n; D = Diagonal(d),
                         lowRank = LowRank(rnd(rng, T, n, p + r) ./ 4,
                                           zeros(T, p + r),
                                           Diagonal(R.(1:p+r))))
        systems = Q._ShiftedSystems(q, DirectEigen(R), Q.Workspace())
        _, compressed, _ = Q._shifted(systems, zero(R))
        U = only(compressed.groups).U[:, 1:p]
        λ = minimum(eigvals(Hermitian(Diagonal(big.(d)) .+
            big.(U) * Diagonal(big.(compressed.Λhost[1:p])) * big.(U)')))
        for distance in (1e-1, sqrt(ε(T)), ε(T)^(2 / 3), 0)
            σ = R(λ + distance)
            # With the coordinate nearest to σ in the small set, or none.
            threshold = small ? 1.1 * minimum(abs.(d .- σ)) : zero(R)
            system = Q._borderedSystem(compressed, σ, threshold,
                                       systems.workspace; forSolving = false)
            (; B, formation, equilibration) = system
            N = size(B, 1) - r
            block = (; K = B, N, formation, equilibration)
            block = merge(block, Q._eliminated(Q._formedIn(block, false)...,
                                               N))
            @test (block.term === nothing) == iszero(distance)
            again = Q._eliminatedAgain(block)
            exact = Q._formedAgain(formation, equilibration,
                                   collect(1:N+r), TB)
            own, G = exact[1:N, 1:N], exact[1:N, N+1:end]
            term = G' * (own \ G) .- exact[N+1:end, N+1:end]
            @test again.negative == Q._Count(count(<(0), eigvals(Hermitian(
                own))))
            z = ones(R, r)
            @test all(abs.(again.term .- term) * z .<= again.bound(z))
            iszero(distance) && continue
            @test all(abs.(block.term .- term) * z .<= block.bound(z))
            @test maximum(again.bound(z)) <=
                  sqrt(ε(T)) * maximum(block.bound(z))
        end
    end
end

@testset "the grouped path: small components share chunks ($(B.name), \
          $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(97)
    for (shift, spanning) in ((4.0, false), (0.0, false), (4.0, true))
        q = B.to(smallComponents(rng, T, shift; spanning))
        blocks, grouped, whole = blockPlan(q; path = :blocks),
                                 blockPlan(q; path = :grouped),
                                 blockPlan(q; path = :whole)
        # Consecutive components merged, none past the merged order, and
        # the border, where there is one, the same.
        @test 1 < length(grouped.chunks) < length(blocks.chunks)
        @test vcat((chunk.blocks for chunk in grouped.chunks)...) ==
              vcat((chunk.blocks for chunk in blocks.chunks)...)
        @test all(chunk -> length(chunk.groups) <=
                           Quadratics._MERGED_COLUMNS, grouped.chunks)
        @test grouped.border == blocks.border == (spanning ? [q.n + 1] :
                                                              Int[])
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        normA = normBound(q)
        separated = minimum(abs, λexact) > 1e6 * ε(T) * normA
        condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))

        byGroups, byWhole = solve(q; plan = grouped), solve(q; plan = whole)
        @test byGroups.status === byWhole.status
        @test byGroups.negativeCount == byWhole.negativeCount
        separated && @test byGroups.negativeCount == count(<(0), λexact)
        @test byGroups.residual <= 100 * ε(T)
        @test relativeError(byGroups.x, A \ rhs) <= 1e3 * condition * ε(T)
        eigen = definiteCheck(q; plan = grouped)
        @test eigen.status === :converged
        @test abs(eigen.λ - λexact[1]) <= 1e3 * ε(T) * normA
        separated && @test eigen.negativeCount == count(<(0), λexact)
        @test eigen.residual <= 1e3 * ε(T)
        @test definiteCheck(q; method = InertiaCount(T),
                            plan = grouped).status ===
              definiteCheck(q; method = InertiaCount(T), plan = whole).status
    end
end

@testset "who decides the path: the cost model's choices" begin
    # Small quadratics stay whole, of level two's shape too (groups that
    # meet on one block, which a border would take whole); many components
    # take the grouped path's chunks, and a group over every block among
    # them the border.
    many(G; spanning = 0, shared = false) =
        Quadratic(2 * (G + 1); D = ones(2 * (G + 1)),
                  blockSizes = fill(2, G + 1),
                  lowRank = [[LowRank(ones(shared && k > 1 ? 4 : 2), 0.0, 1.0;
                                      support = shared && k > 1 ? [1, k] :
                                                [k]) for k in 1:G+1];
                             [LowRank(ones(2 * (G + 1)), 0.0, 1.0)
                              for _ in 1:spanning]])
    @test only(blockPlan(many(3)).chunks).path === :whole
    @test only(blockPlan(many(3; spanning = 1)).chunks).path === :whole
    large = blockPlan(many(4000))
    @test 1 < length(large.chunks) < 4001 && isempty(large.border)
    bordered = blockPlan(many(4000; spanning = 1))
    @test length(bordered.chunks) > 1 && bordered.border == [4002]
    @test only(blockPlan(many(8; shared = true)).chunks).path === :whole
end
