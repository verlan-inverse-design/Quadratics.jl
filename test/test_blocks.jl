# Tests for blocked quadratics: the layout, rule labels, factor groups with
# block support, pointwise couplings and placement (developer notes §3 to
# §5).
# The reference for every operation is the dense homogeneous matrix Q̂ built
# from the stored parts by loops, in BigFloat (denseHomogeneous).

# =============================================================================
# The layout and rule labels
# =============================================================================

DEBUGGING &&
@testset "block layout" begin
    layout = BlockLayout([2, 3, 1])
    @test blockCount(layout) == 3
    @test layout.offsets == [0, 2, 5]
    @test blockRange(layout, 1) == 1:2 &&
          blockRange(layout, 2) == 3:5 &&
          blockRange(layout, 3) == 6:6
    @test_throws BoundsError blockRange(layout, 4)
    @test_throws ArgumentError BlockLayout([2, 0])
    @test_throws ArgumentError BlockLayout([-1])
    @test BlockLayout([2, 3]) == BlockLayout([2, 3]) &&
          BlockLayout([2, 3]) != BlockLayout([3, 2])
    @test isempty(BlockLayout(Int[]).offsets)

    q = Quadratic(6; b = collect(1.0:6), blockSizes = [2, 3, 1])
    @test blockCount(q) == 3 && q.layout == layout
    @test blockRange(q, 2) == 3:5
    x = collect(1.0:6)
    @test blockView(x, q, 2) == [3.0, 4, 5]
    blockView(x, q, 3) .= 0                              # a view, not a copy
    @test x[6] == 0
    X = reshape(collect(1.0:12), 6, 2)
    @test blockView(X, q, 1) == X[1:2, :]

    # Defaults: one block, or none for n = 0.
    @test blockCount(Quadratic(4)) == 1 && blockRange(Quadratic(4), 1) == 1:4
    @test blockCount(Quadratic(0; c = 1)) == 0
    @test_throws DimensionMismatch Quadratic(6; blockSizes = [2, 3])
    @test_throws ArgumentError Quadratic(6; blockSizes = [6, 0])

    # On the device the layout stays on the host and the arrays move.
    qd = adapt(JLArray, q)
    @test qd.layout == q.layout && qd.b isa JLArray
    @test Array(blockView(qd.b, qd, 2)) == [3.0, 4, 5]
end

DEBUGGING &&
@testset "rule labels" begin
    @test Quadratic(4; blockSizes = [2, 2]).labels == fill(:matrix, 2, 2)
    labels = [:matrix :rule; :rule :matrix]
    q = Quadratic(4; blockSizes = [2, 2], labels)
    @test q.labels == labels
    labels[1, 1] = :rule
    @test q.labels[1, 1] === :matrix                     # copied
    # Kept as the pairs labelled :rule, however many the blocks.
    many = Quadratic(2000; blockSizes = fill(2, 1000))
    @test size(many.labels) == (1000, 1000) &&
          Base.summarysize(many.labels) < 1000 &&
          many.labels[3, 7] === :matrix
    @test_throws ArgumentError Quadratic(4; blockSizes = [2, 2],
                                         labels = [:matrix :rule;
                                                   :matrix :matrix])
    @test_throws ArgumentError Quadratic(4; blockSizes = [2, 2],
                                         labels = [:matrix :dense;
                                                   :dense :matrix])
    @test_throws DimensionMismatch Quadratic(4; blockSizes = [2, 2],
                                             labels = fill(:matrix, 3, 3))
    @test_throws ArgumentError Quadratic(4; blockSizes = [2, 2],
                                         labels = "rule")
end

# Every operation on a quadratic with a rule label, as a function of (q, a term
# without rules on the same layout). Each must throw RuleUndefinedError.
function ruleOperations(T)
    n = 5
    x, Y, W = rnd(Xoshiro(1), T, n), rnd(Xoshiro(2), T, n, 2),
              rnd(Xoshiro(3), T, n, 2)
    F̂ = lift(x, Y)
    return ["evaluate" => (q, p) -> evaluate(q, x),
            "pair" => (q, p) -> pair(q, x, Y),
            "pair with nothing" => (q, p) -> pair(q, x, nothing),
            "hPair" => (q, p) -> hPair(q, F̂), "hMul" => (q, p) -> hMul(q, F̂),
            "hMul!" => (q, p) -> hMul!(similar(F̂, T), q, F̂),
            "applyA" => (q, p) -> applyA(q, W),
            "applyA!" => (q, p) -> applyA!(similar(W), q, W),
            "normBound" => (q, p) -> normBound(q),
            "traceInner, left" => (q, p) -> traceInner(q, p),
            "traceInner, right" => (q, p) -> traceInner(p, q),
            "homogeneousMatrix" => (q, p) -> homogeneousMatrix(q),
            "weightedSum" => (q, p) -> weightedSum([1, 1], [p, q]),
            "weightedSum! into" => (q, p) -> weightedSum!(q, [1], [p]),
            "weightedSum! from" => (q, p) -> weightedSum!(p, [1], [q]),
            "scale!" => (q, p) -> scale!(2, q),
            "scale" => (q, p) -> scale(2, q), "+" => (q, p) -> q + p,
            "-" => (q, p) -> p - q, "unary -" => (q, p) -> -q,
            "*" => (q, p) -> 2 * q, "solve" => (q, p) -> solve(q),
            "solve with wall sources" => (q, p) -> solve(q, W),
            "solve by CG" => (q, p) -> solve(q; method = ConjugateGradient(T)),
            "definiteCheck" => (q, p) -> definiteCheck(q),
            "definiteCheck by Lanczos" =>
                (q, p) -> definiteCheck(q; method = PreconditionedLanczos(T))]
end

# the throw comes first
@testset "rules: every operation throws \
          ($T)" for T in machineTypes(BACKENDS[1])
    n = 5
    rng = Xoshiro(4)
    plain = Quadratic{T}(n; c = 1, b = rnd(rng, T, n),
                         D = Diagonal(1 .+ rand(rng, n)),
                         lowRank = LowRank(rnd(rng, T, n, 2),
                                           Matrix{real(T)}(I, 2, 2)),
                         blockSizes = [2, 3])
    for ruleBlock in ((1, 2), (2, 2))
        labels = fill(:matrix, 2, 2)
        labels[ruleBlock...] = labels[reverse(ruleBlock)...] = :rule
        q = Quadratic{T}(n; c = plain.c, b = plain.b, D = plain.D,
                         lowRank = plain.lowRank, blockSizes = [2, 3], labels)
        for (name, operation) in ruleOperations(T)
            err = try
                operation(q, plain)
                nothing
            catch caught
                caught
            end
            @test err isa RuleUndefinedError
            if err isa RuleUndefinedError
                @test (err.k, err.l) == ruleBlock
                @test occursin("block $ruleBlock is labelled :rule but has " *
                               "no rule term", sprint(showerror, err))
            else
                @info "no RuleUndefinedError" name ruleBlock err
            end
        end
        # Constructors, accessors, copy, adapt and show do not throw.
        @test copy(q).labels == q.labels
        @test adapt(JLArray, q).labels == q.labels
        @test occursin(":rule label without a rule term at $ruleBlock",
                       sprint(show, q))
        @test blockCount(q) == 2 && blockRange(q, 2) == 3:5
        @test q.lowRank !== nothing
    end
end

DEBUGGING &&
@testset "rules: the undefined rule is found at construction, and copies \
          keep it" begin
    n = 5
    for ruleBlock in ((1, 2), (2, 2), nothing)
        labels = fill(:matrix, 2, 2)
        ruleBlock === nothing ||
            (labels[ruleBlock...] = labels[reverse(ruleBlock)...] = :rule)
        q = Quadratic(n; b = ones(n), D = ones(n), blockSizes = [2, 3],
                      labels)
        @test q.undefinedRule == ruleBlock
        for copied in (copy(q), adapt(JLArray, q))
            @test copied.undefinedRule == ruleBlock
            @test (ruleBlock === nothing) ==
                  (try
                       evaluate(copied, adapt(typeof(copied.b).name.wrapper,
                                              ones(n)))
                       true
                   catch err
                       err isa RuleUndefinedError || rethrow()
                       false
                   end)
        end
    end
end

DEBUGGING &&
@testset "blocks: the rows of supports" begin
    # The runs against a range of blocks (every block, at each product of a
    # group) are those of the walk of both supports, and the global rows of
    # a support are its blocks' ranges one after another.
    rng = Xoshiro(17)
    for _ in 1:200
        K = rand(rng, 1:9)
        layout = BlockLayout(rand(rng, 1:4, K))
        a = sort(randperm(rng, K)[1:rand(rng, 0:K)])
        lo = rand(rng, 1:K)
        for b in (1:K, lo:rand(rng, lo:K), 1:0)
            @test Quadratics._sharedRuns(layout, a, b) ==
                  Quadratics._sharedRuns(layout, a, collect(b))
        end
        @test Quadratics._globalRows(layout, a) ==
              Int[i for k in a for i in blockRange(layout, k)]
    end
end

DEBUGGING &&
@testset "show with blocks" begin
    q = Quadratic(5; b = ones(5), blockSizes = [2, 3])
    @test sprint(show, q) ==
          "Quadratic{Float64}(n = 5 in 2 blocks of sizes [2, 3]: c + linear)"
    @test sprint(show, Quadratic(5; b = ones(5))) ==
          "Quadratic{Float64}(n = 5: c + linear)"
end

DEBUGGING &&
@testset "different layouts do not combine" begin
    q1 = Quadratic(4; b = ones(4), blockSizes = [2, 2])
    q2 = Quadratic(4; b = ones(4), blockSizes = [1, 3])
    @test_throws DimensionMismatch q1 + q2
    @test_throws DimensionMismatch weightedSum([1, 1], [q1, q2])
    @test_throws DimensionMismatch weightedSum!(copy(q1), [1], [q2])
    @test_throws DimensionMismatch q1 - Quadratic(4; b = ones(4))
end

# =============================================================================
# Factor groups with block support
# =============================================================================

# spectrumBounds(q) holds the spectrum of the dense A (a BigFloat reference),
# to the rounding of the pointwise part's sums, within ∓normBound(q) but for
# the rounding of the two where the parts are semidefinite and normBound(q)
# is the norm itself: its widening, 8·max(r, min(r², 16))·ε‖U|C|Uᴴ‖ for r
# columns, and as much again for the eigenvalue that normBound(q) takes.
function holdsSpectrum(q, A)
    exact = hermitianEigen(JuliaBackend(), A)[1]
    lower, upper = BigFloat.(spectrumBounds(q))
    bound = BigFloat(normBound(q))
    slack = 4 * eps(real(eltype(q))) * bound
    r = q.lowRank === nothing ? 0 : sum(group -> size(group.U, 2), q.lowRank)
    widening = 16 * max(r, min(r^2, 16)) * eps(real(eltype(q))) * bound
    return lower <= first(exact) + slack && upper >= last(exact) - slack &&
           -bound - widening - slack <= lower &&
           upper <= bound + widening + slack
end

# A random quadratic on the layout `sizes`, with one factor group of rank
# `rank` on each support (nothing for every block).
function randomBlocked(rng, T, sizes, supports; linear = true,
                       diagonal = true, rank = 2)
    n = sum(sizes)
    groups = map(supports) do support
        rows = sum(sizes[something(support, eachindex(sizes))])
        M = rnd(rng, T, rank, rank)
        LowRank(rnd(rng, T, rows, rank), rnd(rng, T, rank), M + M'; support)
    end
    return Quadratic{T}(n; c = rnd(rng, real(T)),
                        b = linear ? rnd(rng, T, n) : nothing,
                        D = diagonal ? Diagonal(rnd(rng, real(T), n)) : nothing,
                        lowRank = isempty(groups) ? nothing : groups,
                        blockSizes = sizes)
end

# Layouts and supports exercised below: disjoint, overlapping and nested
# supports, a support with two runs of blocks, and every block.
const GROUP_CASES = [
    (sizes = [3, 2, 4], supports = [[1, 3], [2, 3], [2], nothing]),
    (sizes = [2, 3], supports = [[1], [2]]),
    (sizes = [1, 1, 1, 2], supports = [[2, 4], [1, 2, 3, 4], [1], [3]]),
    (sizes = [6], supports = [nothing]),
]

DEBUGGING &&
@testset "factor groups: construction" begin
    rng = Xoshiro(5)
    sizes = [2, 3, 1]
    U13, U2 = randn(rng, 3, 2), randn(rng, 3, 1)
    q = Quadratic(
        6;
        lowRank = [
            LowRank(U13, [1.0, 2.0], [1.0 0; 0 2]; support = [1, 3]),
            LowRank(U2, [0.5], fill(3.0, 1, 1); support = [2])],
        blockSizes = sizes)
    @test length(q.lowRank) == 2 &&
          [g.support for g in q.lowRank] == [[1, 3], [2]]
    @test Quadratics._rank(q.lowRank) == 3
    @test sprint(show, q) ==
          "Quadratic{Float64}(n = 6 in 3 blocks of sizes [2, 3, 1]: c + " *
          "rank-3 factored in 2 groups)"
    # Every block by default, also with one block.
    @test only(Quadratic(6; lowRank = LowRank(randn(rng, 6)),
                         blockSizes = sizes).lowRank).support == [1, 2, 3]
    @test only(Quadratic(4; lowRank = LowRank(randn(rng, 4))).lowRank
               ).support == [1]

    # Groups with the same support merge: columns concatenate, cores join
    # block-diagonally, in order of first appearance; U and β are copied
    # exactly.
    a = LowRank(U13, [1.0, 2.0], [1.0 0.5; 0.5 2]; support = [1, 3])
    b = LowRank(U2, [0.5], fill(3.0, 1, 1); support = [2])
    c = LowRank(U13[:, 1], -1.0, 4.0; support = [1, 3])
    merged = Quadratic(6; lowRank = [a, b, c], blockSizes = sizes)
    @test [g.support for g in merged.lowRank] == [[1, 3], [2]]
    first13 = merged.lowRank[1]
    @test first13.U == hcat(U13, U13[:, 1]) && first13.β == [1.0, 2.0, -1.0]
    @test first13.C == [1.0 0.5 0; 0.5 2 0; 0 0 4.0]
    @test homogeneousMatrix(merged) ≈
          Float64.(denseHomogeneous(merged)[1]) rtol = 1e-14
    # Groups without columns are dropped.
    empty = LowRank(zeros(6, 0), zeros(0), zeros(0, 0))
    @test Quadratic(6; lowRank = empty).lowRank === nothing
    @test length(
        Quadratic(6; lowRank = [empty, b], blockSizes = sizes).lowRank) == 1

    # Construction errors.
    # not increasing
    @test_throws ArgumentError LowRank(U13, [1.0 0; 0 2]; support = [3, 1])
    @test_throws ArgumentError LowRank(U13, [1.0 0; 0 2]; support = [1, 1])
    @test_throws ArgumentError LowRank(U13, [1.0 0; 0 2]; support = [0, 1])
    @test_throws ArgumentError Quadratic(6;
                                         lowRank = LowRank(U13, [1.0 0; 0 2];
                                                           support = [1, 4]),
                                         blockSizes = sizes)
    @test_throws DimensionMismatch Quadratic(
        6;
        lowRank = LowRank(U13, [1.0 0; 0 2]; support = [1, 2]),
        blockSizes = sizes)
    @test_throws DimensionMismatch Quadratic(6;
                                             lowRank = LowRank(randn(rng, 5)),
                                             blockSizes = sizes)
    @test_throws ArgumentError Quadratic(6; lowRank = [a, "not a group"],
                                         blockSizes = sizes)
end

DEBUGGING &&
@testset "factor groups: weightedSum! checks the groups" begin
    rng = Xoshiro(7)
    sizes = [2, 3]
    q1 = randomBlocked(rng, Float64, sizes, [[1], [2]])
    q2 = randomBlocked(rng, Float64, sizes, [[2], [1]])
    # groups [1] and [2], rank 4 each
    dest = weightedSum([1, 1], [q1, q2])
    @test [(g.support, size(g.U, 2)) for g in dest.lowRank] ==
          [([1], 4), ([2], 4)]
    before = homogeneousMatrix(dest)
    # The same ranks on different supports, or the groups in another order, are
    # refused.
    @test_throws ArgumentError weightedSum!(dest, [1, 1], [q2, q1])
    @test_throws ArgumentError weightedSum!(dest, [1], [q1])
    @test homogeneousMatrix(dest) == before
    # dest may be one of the terms when its groups line up with the sum's.
    q3 = randomBlocked(rng, Float64, sizes, [])
    expected = 2 * denseHomogeneous(q1)[1] - denseHomogeneous(q3)[1]
    weightedSum!(q1, [2, -1], [q1, q3])
    @test homogeneousMatrix(q1) ≈ expected rtol = 1e-14
end

DEBUGGING &&
@testset "factor groups: normBound is max|dᵢ| + ‖U|C|Uᴴ‖, on blocks as on \
          one" begin
    rng = Xoshiro(8)
    for T in (Float64, ComplexF64)
        M = rnd(rng, T, 3, 3)
        U, d = rnd(rng, T, 7, 3), rnd(rng, real(T), 7)
        C = Matrix(Hermitian(M + M'))
        q = Quadratic{T}(7; D = Diagonal(d), lowRank = LowRank(U, C),
                         blockSizes = [3, 4])
        # The same parts on one block give the same bound, bit for bit; it
        # is max|dᵢ| + ‖U|C|Uᴴ‖, a bound on ‖A‖ and here below the bound of
        # before, ‖D‖ + ‖C‖‖U‖². |C| is the core's polar factor on its
        # columns scaled to unit norm, N⁻¹|NCN|N⁻¹ (developer notes §2,
        # "The norm bound"), which is |C| itself for a definite core.
        @test normBound(q) ==
              normBound(Quadratic{T}(7; D = Diagonal(d),
                                     lowRank = LowRank(U, C)))
        ν = norm.(eachcol(U))
        λ, V = eigen(Hermitian(ν .* C .* ν'))
        polar = (V * Diagonal(abs.(λ)) * V') ./ (ν .* ν')
        @test normBound(q) ≈ maximum(abs, d) + opnorm(U * polar * U')
                             rtol = 1e-13
        @test opnorm(Diagonal(d) + U * C * U') <= normBound(q) * (1 + 1e-13)
        @test normBound(q) <=
              (maximum(abs, d) + opnorm(C) * opnorm(U)^2) * (1 + 1e-13)
    end
    # Two groups of different scales: 10³e₁ under the core 10⁻⁶ and e₂
    # under 1 make A = diag(1, 1, 0), whose bound ‖C‖‖U‖² was 10⁶.
    e(i) = Float64.(1:3 .== i)
    q = Quadratic(3; lowRank = [LowRank(1e3 .* e(1), 0.0, 1e-6),
                                LowRank(e(2), 0.0, 1.0)])
    @test normBound(q) ≈ 1 rtol = 1e-15
end

DEBUGGING &&
@testset "normBound: a core of both signs on columns of different sizes: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # A product family's group, ½(uaᴴ + auᴴ): its norm is
    # ½(‖u‖‖a‖ + |uᴴa|) however the two columns are scaled against each
    # other, and so is the bound, the core's polar factor being taken on
    # columns of unit norm (developer notes §2, "The norm bound"). With the
    # polar factor of the core as stored, ½I, the bound was at least half
    # the longer column's square: 10¹² times the norm at the ends here.
    rng = Xoshiro(82)
    RT = real(T)
    n = 9
    u, a = rnd(rng, T, n), rnd(rng, T, n)
    product = (norm(u) * norm(a) + abs(dot(u, a))) / 2
    for t in RT.((1e-6, 1e-3, 1, 1e3, 1e6))
        q = B.to(Quadratic{T}(n; lowRank = LowRank(hcat(t .* u, a ./ t),
                                                   T[0 1; 1 0] ./ 2)))
        A = -denseHomogeneous(q)[1][2:end, 2:end]
        @test holdsSpectrum(q, A)
        @test within(normBound(q), product; rtol = tolerance(T))
    end
    # Cores of both signs on columns six orders apart, with a diagonal and
    # without: a bound on the norm, and within a small factor of it.
    for trial in 1:12
        r = rand(rng, 2:4)
        sizes = RT(10) .^ RT.(6 .* rand(rng, r) .- 3)
        M = rnd(rng, T, r, r)
        U = rnd(rng, T, n, r) .* transpose(sizes)
        d = isodd(trial) ? rnd(rng, RT, n) : zeros(RT, n)
        q = B.to(Quadratic{T}(n; D = Diagonal(d),
                              lowRank = LowRank(U, Matrix(Hermitian(M + M')))))
        A = -denseHomogeneous(q)[1][2:end, 2:end]
        exact = maximum(abs, hermitianEigen(JuliaBackend(), A)[1])
        @test holdsSpectrum(q, A)
        @test exact * (1 - 100 * eps(RT)) <= normBound(q) < 4 * exact
    end
end

DEBUGGING &&
@testset "spectrumBounds: the factored part's own extremes, groups of \
          different scales: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # Two factor groups of norm one each, the first with a large U and a
    # small core, on overlapping supports, over a diagonal in [−0.2, 0.1]:
    # ‖C‖₂‖U‖₂² pairs the second's core with the first's U, 10⁶ times the
    # norm (normBound took it until 2026-12-12, and spectrumBounds widened
    # by rε times it), where normBound is now ‖D‖ + ‖U|C|Uᴴ‖ and
    # spectrumBounds the pointwise interval plus the factored part's extreme
    # eigenvalues, to rε‖U|C|Uᴴ‖.
    rng = Xoshiro(81)
    sizes = [4, 3, 5]
    n = sum(sizes)
    unit(v) = v ./ norm(v)
    u, v = unit(rnd(rng, T, 7)), unit(rnd(rng, T, 8))
    d = range(-0.2, 0.1; length = n)
    q = B.to(Quadratic{T}(
        n; D = Diagonal(real(T).(d)), blockSizes = sizes,
        lowRank = [LowRank(reshape(1e3 .* u, :, 1), fill(T(-1e-6), 1, 1);
                           support = [1, 2]),
                   LowRank(reshape(v, :, 1), fill(T(1), 1, 1);
                           support = [2, 3])]))
    A = -denseHomogeneous(q)[1][2:end, 2:end]
    exact = hermitianEigen(JuliaBackend(), A)[1]
    lower, upper = spectrumBounds(q)
    @test holdsSpectrum(q, A)
    @test maximum(abs, exact) <= normBound(q) < 3 * maximum(abs, exact)
    # The factored part alone: its two nonzero eigenvalues, with zero.
    factored = B.to(Quadratic{T}(n; blockSizes = sizes,
                                 lowRank = adapt(Array, q).lowRank))
    F = -denseHomogeneous(factored)[1][2:end, 2:end]
    extremes = hermitianEigen(JuliaBackend(), F)[1][[1, end]]
    resolution = 100 * eps(real(T)) * normBound(factored)
    low, high = spectrumBounds(factored)
    @test extremes[1] - resolution <= BigFloat(low) <= extremes[1]
    @test extremes[2] <= BigFloat(high) <= extremes[2] + resolution
    @test lower ≈ low - 0.2 && upper ≈ high + 0.1
    # A part that only raises the operator has zero for its lower end, and
    # no parts at all give zeros.
    raised = B.to(Quadratic{T}(n; blockSizes = sizes,
                               lowRank = LowRank(reshape(v, :, 1),
                                                 fill(T(2), 1, 1);
                                                 support = [2, 3])))
    @test spectrumBounds(raised)[1] <= 0
    @test spectrumBounds(raised)[1] >= -resolution
    @test spectrumBounds(raised)[2] ≈ 2
    @test spectrumBounds(Quadratic{T}(n; blockSizes = sizes)) == (0, 0)
end

DEBUGGING &&
@testset "spectrumBounds: chunk by chunk where the structure splits: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # A group of two columns on each of 32 blocks, their scales three
    # orders apart: the structure splits into chunks (the grouped path with
    # no group set aside), and the factored part's extremes are taken chunk
    # by chunk (developer notes §7, "The carried split"). No two groups
    # share a block, so the reference is each group's own matrix
    # U_gC_gU_gᴴ, of its block's order, in BigFloat.
    rng = Xoshiro(83)
    RT = real(T)
    K, m, r = 32, 6, 2
    groups = map(1:K) do k
        M = rnd(rng, T, r, r)
        LowRank(RT(10)^(k % 4) .* rnd(rng, T, m, r),
                Matrix(Hermitian(M + M')); support = [k])
    end
    q = B.to(Quadratic{T}(K * m; blockSizes = fill(m, K), lowRank = groups))
    plan = blockPlan(q; path = :grouped, border = Int[])
    @test Quadratics._isChunked(plan) && isempty(plan.border)
    spectra = map(groups) do group
        U, C = big.(group.U), big.(group.C)
        hermitianEigen(JuliaBackend(), Matrix(Hermitian(U * C * U')))[1]
    end
    least, most = minimum(first, spectra), maximum(last, spectra)
    # The extremes within their widening, 8·max(p, min(p², 16))·ε‖U|C|Uᴴ‖
    # for the p columns of one eigenproblem, and as much again for the
    # rounding of what it is measured by here.
    function sharp(low, high, p)
        widening = 16 * max(p, min(p^2, 16)) * eps(RT) * normBound(q)
        return least - widening <= BigFloat(low) <= least &&
               most <= BigFloat(high) <= most + widening
    end
    columns(plan) = maximum(chunk -> r * length(chunk.groups), plan.chunks)
    low, high = spectrumBounds(q)
    @test (low, high) == Quadratics._plannedFactorBounds(q, plan)
    @test columns(plan) < K * r
    @test sharp(low, high, columns(plan))
    # The Gram matrix of all the columns gives the same extremes, widened
    # by the rounding of all of them.
    @test sharp(Quadratics._wholeFactorBounds(q)..., K * r)
    # Held to equalities, the quadratic splits as it did, its equality
    # groups in the plan's border: their cores are zero, and they add
    # nothing to the extremes.
    equalities = Quadratics.Equalities(rnd(rng, T, K * m, 2))
    held = B.to(Quadratic{T}(K * m; blockSizes = fill(m, K),
                             lowRank = [groups; equalities]))
    heldPlan = blockPlan(held; path = :grouped, border = Int[])
    @test Quadratics._isChunked(heldPlan) && length(heldPlan.border) == 1
    @test sharp(spectrumBounds(held)..., columns(heldPlan))
    # A group on every block leaves one chunk, and the bounds are the
    # whole's: the automatic plan's border would set the group aside, and
    # the chunks' extremes with the border's added would bound the spectrum
    # without what the group cancels of the chunks'.
    across = LowRank(rnd(rng, T, K * m, 1), fill(T(-1), 1, 1))
    joined = B.to(Quadratic{T}(K * m; blockSizes = fill(m, K),
                               lowRank = [groups; across]))
    @test !isempty(blockPlan(joined).border)
    @test !Quadratics._isChunked(blockPlan(joined; path = :grouped,
                                           border = Int[]))
    @test spectrumBounds(joined) == Quadratics._wholeFactorBounds(joined)
end

DEBUGGING &&
@testset "spectrumBounds: beside groups that join the blocks, by counts: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    # The search that many columns take (`_searchedFactorBounds`), forced on
    # quadratics small enough for their dense factored part F in BigFloat
    # (developer notes §9, "The spectrum's bounds beside a border"): every
    # bound holds F's extremes, and is within the search's tolerance of
    # them, s the plan's norm bound of F, as the Gram matrix's is to rounding.
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    rng = Xoshiro(84)
    RT = real(T)
    K, m = 6, 4
    n = K * m
    tolerance = Quadratics._SEARCH_TOLERANCE
    hermitian(M) = Matrix(Hermitian(M + M'))
    onBlocks(core; r = 2) =
        [LowRank(rnd(rng, T, m, r), core(); support = [k]) for k in 1:K]
    across(C; U = rnd(rng, T, n, size(C, 1))) = LowRank(U, C)
    quadratic(groups; options...) =
        Quadratic{T}(n; blockSizes = fill(m, K), lowRank = groups, options...)
    # The searched bounds of q's factored part, held to F's extremes and to
    # the Gram matrix's bounds.
    function searched(q; loosest = 2 * tolerance)
        factors = Quadratics._factorsAlone(B.to(q))
        plan = blockPlan(factors; path = :grouped)
        @test !isempty(plan.border)
        low, high = Quadratics._searchedFactorBounds(factors, plan)
        F = -denseHomogeneous(factors)[1][2:end, 2:end]
        λ = hermitianEigen(JuliaBackend(), F)[1]
        least, most = min(first(λ), 0), max(last(λ), 0)
        s = Quadratics._plannedFactoredNorm(factors, plan)
        # (F's zero eigenvalues are zero in BigFloat to its own rounding.)
        exact = 1000 * eps(BigFloat) * s
        @test least - loosest * s <= BigFloat(low) <= least + exact
        @test most - exact <= BigFloat(high) <= most + loosest * s
        gram = Quadratics._wholeFactorBounds(factors)
        @test within(low, gram[1]; atol = loosest * s)
        @test within(high, gram[2]; atol = loosest * s)
        return low, high
    end
    indefinite() = hermitian(rnd(rng, T, 2, 2))
    diagonal(c...) = Matrix{T}(Diagonal(collect(c)))
    for _ in 1:3
        searched(quadratic([onBlocks(indefinite); across(indefinite())]))
    end
    # A semidefinite F: no core reaches below zero, and its lower end is
    # zero, without a count; and one of cores of both signs whose negative
    # part the blocks' groups outweigh, where the count at the floor ends it.
    definite = [onBlocks(() -> diagonal(1, 2)); across(diagonal(3))]
    @test first(searched(quadratic(definite))) == 0
    covered = zeros(T, n, 1)
    covered[1:m, 1] = definite[1].U[:, 1]
    low, _ = searched(quadratic([definite; across(diagonal(-0.5);
                                                  U = covered)]))
    @test low < 0
    # Cores of both signs that cancel: the group across takes the first
    # block's group off again, and with every block's gone F is zero.
    blocks = onBlocks(indefinite)
    stacked(k) = (U = zeros(T, n, 2); U[(k-1)*m+1:k*m, :] = blocks[k].U; U)
    searched(quadratic([blocks; across(-blocks[1].C; U = stacked(1));
                        across(indefinite())]))
    low, high = searched(quadratic([blocks;
                                    [across(-blocks[k].C; U = stacked(k))
                                     for k in 1:K]]))
    # A core with a zero eigenvalue, stored as a diagonal and as a product,
    # and columns that depend on each other.
    v = rnd(rng, T, 2, 1)
    searched(quadratic([onBlocks(() -> diagonal(1, 0));
                        across(hermitian(v * v'))]))
    twice = rnd(rng, T, n, 1)
    searched(quadratic([onBlocks(indefinite);
                        across(indefinite(); U = [twice 2twice])]))
    # An eigenvalue of a chunk and of F at the search's shifts: F's extremes
    # are ±1, on blocks that the group across does not reach, or meets on
    # other rows, and the norm bound is 2, so that the bracket's middle is
    # an eigenvalue at which a chunk is singular.
    unit(i) = (e = zeros(T, m, 2); e[i, 1] = e[i+1, 2] = 1; e)
    flat = zeros(T, n, 1)
    flat[3:m:end] .= 1 / sqrt(RT(K))
    plain = [LowRank(unit(1), diagonal(1, -1); support = [k]) for k in 1:K]
    low, high = searched(quadratic([plain; across(diagonal(1); U = flat)]))
    @test within(low, -1; atol = 4 * tolerance)
    @test within(high, 1; atol = 4 * tolerance)
    searched(quadratic([plain; across(diagonal(-1); U = flat)]))
    # Equality groups add nothing, and neither do a diagonal and couplings
    # to the factored part: the same bounds as without them.
    groups = [onBlocks(indefinite); across(indefinite())]
    equalities = Quadratics.Equalities(rnd(rng, T, n, 2))
    coupling = PointwiseCoupling(1, 2, 1:m, 1:m, rnd(rng, T, m))
    held = quadratic([groups; equalities]; D = Diagonal(rnd(rng, RT, n)),
                     couplings = [coupling])
    @test searched(held) == searched(quadratic(groups))
    # A core that is not finite bounds nothing.
    broken = Quadratics._factorsAlone(B.to(quadratic(
        [groups; across(fill(T(Inf), 1, 1))])))
    @test Quadratics._searchedFactorBounds(
        broken, blockPlan(quadratic(groups); path = :grouped)) == (-Inf, Inf)
end

DEBUGGING &&
@testset "spectrumBounds: the search where the columns are many: \
          $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # 800 blocks of three rows with two columns each and a column over all
    # of them, 1601 columns: the search is taken (`_joinedFactorBounds`),
    # also where a coupling or a rule part beside the groups leaves the
    # quadratic no block path of its own; below `_SEARCHED_COLUMNS`, and
    # where the border is as wide as the blocks, the Gram matrix of all the
    # columns. (That the time grows with the blocks is measured, developer
    # notes §9, and not tested: a timing here would be flaky.)
    rng = Xoshiro(85)
    joined(K; across = 1, m = 3, options...) = B.to(Quadratic{T}(
        K * m; blockSizes = fill(m, K), options...,
        lowRank = [[LowRank(rnd(rng, T, m, 2), Matrix{T}(Diagonal([1, -2]));
                            support = [k]) for k in 1:K];
                   LowRank(rnd(rng, T, K * m, across) ./ sqrt(K * m),
                           Matrix{T}(4I, across, across))]))
    K = 800
    q = joined(K; D = Diagonal(ones(real(T), 3K)))
    factors = Quadratics._factorsAlone(q)
    plan = blockPlan(factors; path = :grouped)
    bounds = Quadratics._searchedFactorBounds(factors, plan)
    @test spectrumBounds(q) == 1 .+ bounds
    gram = Quadratics._wholeFactorBounds(q)
    @test bounds != gram
    close = 2 * Quadratics._SEARCH_TOLERANCE *
            Quadratics._plannedFactoredNorm(factors, plan)
    @test all(within.(bounds, gram; atol = close))
    coupled = Quadratic{T}(3K; blockSizes = fill(3, K), lowRank = q.lowRank,
                           couplings = [PointwiseCoupling(
                               1, 2, B.to(ones(T, 3)))])
    @test Quadratics._factorBounds(coupled) == bounds
    ruled = B.to(Quadratic{T}(
        3K; blockSizes = fill(3, K), lowRank = adapt(Array, q).lowRank,
        rules = RuleTerm(1, DenseRule(Matrix{T}(I, 3, 3)),
                         DiagonalParameter(1.0, zeros(3)))))
    @test Quadratics._factorBounds(ruled) == bounds
    @test Quadratics._joinedFactorBounds(q; searchedFrom = 2K + 2) == gram
    # The search's two limits are `spectrumBounds`' keywords.
    @test spectrumBounds(q; searchedFrom = 2K + 2) == 1 .+ gram
    loose = Quadratics._searchedFactorBounds(factors, plan; tolerance = 1e-3)
    @test spectrumBounds(q; tolerance = 1e-3) == 1 .+ loose
    @test all(within.(loose, gram; atol = 1000 * close))
    @test_throws ArgumentError spectrumBounds(q; tolerance = 0)
    @test_throws ArgumentError spectrumBounds(q; searchedFrom = -1)
    wide = joined(20; across = 40)
    @test Quadratics._joinedFactorBounds(wide; searchedFrom = 0) ==
          Quadratics._wholeFactorBounds(wide)
end

DEBUGGING &&
@testset "outer products with sides on blocks: $(B.name), $T" for B in BACKENDS,
                                                                  T in B.eltypes
    rng = Xoshiro(9)
    sizes = [3, 2, 4]
    n = sum(sizes)
    u1, u3, v2 = (B.to(rnd(rng, T, k)) for k in (3, 4, 2))
    full = B.to(rnd(rng, T, n))
    l = rnd(rng, real(T))
    # Block sides only: the support is the union of their blocks.
    pairs = [(1 => u1, 3 => u3), ((2 => v2, l), (2 => v2, l)),
             (3 => u3, 3 => u3)]
    α = [0.5, -2.0, 1.5]
    lowRank = LowRank(pairs; weights = α)
    # u1, (v2, l), u3
    @test lowRank.support == [1, 2, 3] && size(lowRank.U) == (n, 3)
    @test B.name == "CPU" || lowRank.U isa B.array
    onlyTwo = LowRank([(1 => u1, 3 => u3)])
    @test onlyTwo.support == [1, 3] && size(onlyTwo.U) == (7, 2)
    # (Uᴴx + β)ᴴ C (Uᴴx + β) = Σₖ αₖ Re[conj(aₖ) bₖ] for the affine forms aₖ,
    # bₖ.
    xc = rnd(rng, T, n)
    blockOf(k) = xc[blockRange(BlockLayout(sizes), k)]
    form(side) = side isa Tuple ? form(side[1]) + side[2] :
                 dot(Array(side.second), blockOf(side.first))
    expected = sum(α[k] * real(conj(form(pairs[k][1])) * form(pairs[k][2]))
                   for k in eachindex(pairs))
    q = Quadratic{T}(n; lowRank, blockSizes = sizes)
    @test within(evaluate(q, B.to(xc)), -expected) rtol = tolerance(T)
    expectedTwo = real(conj(form(pairs[1][1])) * form(pairs[1][2]))
    @test within(evaluate(Quadratic{T}(n; lowRank = onlyTwo,
                                       blockSizes = sizes), B.to(xc)),
                 -expectedTwo) rtol = tolerance(T)

    # Full vectors mixed with block sides need the layout; the support is every
    # block.
    mixed = LowRank([(full, 2 => v2)]; blockSizes = sizes)
    @test mixed.support == [1, 2, 3]
    qm = Quadratic{T}(n; lowRank = mixed, blockSizes = sizes)
    @test within(evaluate(qm, B.to(xc)),
                 -real(conj(dot(Array(full), xc)) * form(2 => v2))) rtol =
        tolerance(T)
    @test_throws ArgumentError LowRank([(full, 2 => v2)])
    # two sizes for block 1
    @test_throws DimensionMismatch LowRank([(1 => u1, 1 => u3)])
    @test_throws DimensionMismatch LowRank([(1 => u1, 3 => u3)];
                                           blockSizes = [3, 2, 5])
    @test_throws ArgumentError LowRank([(1 => u1, 3 => u3)];
                                       blockSizes = [3, 2])
    @test_throws ArgumentError LowRank([(0 => u1, 1 => u1)])
    @test_throws ArgumentError LowRank([(1 => "not a vector", 1 => u1)])
end

DEBUGGING &&
@testset "one block or two: bit-identical ($(B.name), \
          $T)" for B in REAL_BACKENDS, T in machineTypes(B)
    # Splitting [n] into [n₁, n₂] without couplings, with the factored part on
    # every block, changes no operation, solve or definiteCheck by a single bit.
    rng = Xoshiro(10)
    n = 12
    M = rnd(rng, T, 3, 3)
    lowRank = LowRank(rnd(rng, T, n, 3), rnd(rng, T, 3), Hermitian(M * M'))
    b, D = rnd(rng, T, n), Diagonal(2 .+ rand(rng, n))
    one = B.to(Quadratic{T}(n; c = 0.7, b, D, lowRank))
    two = B.to(Quadratic{T}(n; c = 0.7, b, D, lowRank, blockSizes = [5, 7]))
    x, Y, W = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 3)),
              B.to(rnd(rng, T, n, 2))
    F̂ = Lifted(B.to(rnd(rng, T, 2)), B.to(rnd(rng, T, n, 2)))
    same(a, b) = Array(a) == Array(b)
    @test evaluate(one, x) == evaluate(two, x)
    @test pair(one, x, Y) == pair(two, x, Y)
    @test hPair(one, F̂) == hPair(two, F̂)
    @test same(hMul(one, F̂).body, hMul(two, F̂).body) &&
          same(hMul(one, F̂).top, hMul(two, F̂).top)
    @test same(applyA(one, W), applyA(two, W))
    @test normBound(one) == normBound(two)
    @test traceInner(one, one) == traceInner(two, two)
    @test same(homogeneousMatrix(one), homogeneousMatrix(two))
    @test same(homogeneousMatrix(weightedSum([0.3, -1.2], [one, one])),
               homogeneousMatrix(weightedSum([0.3, -1.2], [two, two])))
    for (r1, r2) in ((solve(one), solve(two)), (solve(one, W), solve(two, W)),
                     (solve(one; method = ConjugateGradient(T)),
                      solve(two; method = ConjugateGradient(T))))
        @test same(r1.x, r2.x) &&
              r1.residual == r2.residual &&
              r1.status === r2.status &&
              r1.negativeCount == r2.negativeCount &&
              r1.products == r2.products
    end
    for method in (DirectEigen(T), PreconditionedLanczos(T))
        e1, e2 = definiteCheck(one; method), definiteCheck(two; method)
        @test e1.λ == e2.λ &&
              same(e1.w, e2.w) &&
              e1.residual == e2.residual &&
              e1.products == e2.products
    end
end

# =============================================================================
# Pointwise couplings
# =============================================================================

# A random one-to-one partial map of m indices from 1:nk to 1:nl.
randomMap(rng, nk, nl, m) = (randperm(rng, nk)[1:m], randperm(rng, nl)[1:m])

# Coupling cases: a layout, factor groups, and couplings given as
# (k, l, kind) with kind :identity (equal sizes), :partial, :empty or a length
# m. Reversed pairs (k > l), several couplings on one pair, and chains across
# three blocks are all present.
const COUPLING_CASES = [(sizes = [5], supports = [nothing], couplings = []),
                        (sizes = [4, 4], supports = [[1]],
                         couplings = [(1, 2, :identity), (2, 1, 2)]),
                        (sizes = [3, 2, 4], supports = [[1, 3], [2]],
                         couplings = [(1, 2, :partial), (2, 3, :partial),
                                      (1, 2, 1), (3, 1, :partial),
                                      (1, 3, :empty)]),
                        (sizes = [2, 3, 2, 3],
                         supports = [[1, 3], [2, 4], nothing],
                         couplings = [(1, 2, 2), (2, 3, 2), (3, 4, 2),
                                      (4, 1, 2), (2, 4, :identity), (3, 2, 1)])]

function randomCouplings(rng, T, sizes, specs)
    return map(specs) do (k, l, kind)
        nk, nl = sizes[k], sizes[l]
        m = kind === :identity ? nk :
            kind === :partial ? rand(rng, 1:min(nk, nl)) :
            kind === :empty ? 0 : kind
        kind === :identity && return PointwiseCoupling(k, l, rnd(rng, T, m))
        rows, cols = randomMap(rng, nk, nl, m)
        return PointwiseCoupling(k, l, rows, cols, rnd(rng, T, m))
    end
end

function randomCoupled(rng, T, case; linear = true, diagonal = true)
    q = randomBlocked(rng, T, case.sizes, case.supports; linear, diagonal)
    couplings = randomCouplings(rng, T, case.sizes, case.couplings)
    return Quadratic{T}(q.n; c = q.c, b = q.b, D = q.D, lowRank = q.lowRank,
                        blockSizes = case.sizes,
                        couplings = isempty(couplings) ? nothing : couplings)
end

DEBUGGING &&
@testset "couplings: construction" begin
    ξ = [1.0 + 2im, 3.0 - 1im]
    x = PointwiseCoupling(1, 2, [2, 1], [3, 4], ξ)
    @test (x.k, x.l, x.rows, x.cols, x.ξ) == (1, 2, [2, 1], [3, 4], ξ)
    ξ[1] = 0
    @test x.ξ[1] == 1.0 + 2im                            # copied
    # Given with k > l: the maps swap and ξ is conjugated, the same entries of
    # A.
    y = PointwiseCoupling(2, 1, [3, 4], [2, 1], [1.0 - 2im, 3.0 + 1im])
    @test (y.k, y.l, y.rows, y.cols) == (1, 2, [2, 1], [3, 4]) &&
          y.ξ == [1.0 + 2im, 3.0 - 1im]
    # The identity map.
    z = PointwiseCoupling(3, 1, [0.5, 0.25])
    @test (z.k, z.l, z.rows, z.cols, z.ξ) == (1, 3, [1, 2], [1, 2], [0.5, 0.25])

    sizes = [2, 4, 2]
    q = ComplexQuadratic(8; couplings = [x, y, z], blockSizes = sizes)
    # x and y have one pattern and merge
    @test length(q.couplings) == 2
    @test q.couplings[1].ξ == [2.0 + 4im, 6.0 - 2im]
    @test Array(q.couplings[1].globalRows) == [2, 1] &&
          Array(q.couplings[1].globalCols) == [3 + 2, 4 + 2]
    @test Array(q.couplings[2].globalCols) == [7, 8]
    @test sprint(show, q) ==
          "Quadratic{ComplexF64}(n = 8 in 3 blocks of sizes [2, 4, 2]: " *
          "c + 2 pointwise couplings (largest component 3))"
    @test eltype(Quadratic(8; couplings = z, blockSizes = sizes)) == Float64
    @test eltype(Quadratic(8; couplings = x, blockSizes = sizes)) == ComplexF64

    # Construction errors.
    # k = l
    @test_throws ArgumentError PointwiseCoupling(2, 2, [1.0])
    # repeated rows
    @test_throws ArgumentError PointwiseCoupling(1, 2, [1, 1], [1, 2],
                                                 [1.0, 2.0])
    # repeated cols
    @test_throws ArgumentError PointwiseCoupling(1, 2, [1, 2], [2, 2],
                                                 [1.0, 2.0])
    @test_throws DimensionMismatch PointwiseCoupling(1, 2, [1, 2], [1],
                                                     [1.0, 2.0])
    @test_throws DimensionMismatch PointwiseCoupling(1, 2, [1, 2], [1, 2],
                                                     [1.0])
    @test_throws ArgumentError PointwiseCoupling(0, 2, [1.0])
    @test_throws ArgumentError PointwiseCoupling(1, 2, [0], [1], [1.0])
    @test_throws ArgumentError Quadratic(8;
                                         couplings = PointwiseCoupling(1, 4,
                                                                       [1.0]),
                                         blockSizes = sizes)
    @test_throws ArgumentError Quadratic(8;
                                         couplings = PointwiseCoupling(1, 2,
                                                                       [3], [1],
                                                                       [1.0]),
                                         blockSizes = sizes)
    @test_throws ArgumentError Quadratic(8;
                                         couplings = PointwiseCoupling(1, 3,
                                                                       [1], [3],
                                                                       [1.0]),
                                         blockSizes = sizes)
    # complex values
    @test_throws ArgumentError Quadratic{Float64}(8; couplings = x,
                                                  blockSizes = sizes)
    @test_throws ArgumentError Quadratic(8; couplings = [z, "not a coupling"],
                                         blockSizes = sizes)
    # one block
    @test_throws ArgumentError Quadratic(8; couplings = z)
end

DEBUGGING &&
@testset "factor groups and couplings: every operation against dense \
          BigFloat: $(B.name), $T" for B in BACKENDS,
                                       T in (B.name == "CPU" && EXTENDED ?
                                             (Float64, ComplexF64, Twice64) :
                                             machineTypes(B))
    rng = Xoshiro(6)
    tol = tolerance(T)
    # The groups' layouts without couplings, then the couplings' layouts.
    cases = [[(; case..., couplings = []) for case in GROUP_CASES];
             COUPLING_CASES]
    for case in cases,
        structure in
        ((linear = true, diagonal = true), (linear = false, diagonal = false))
        n = sum(case.sizes)
        qc = randomCoupled(rng, T, case; structure...)
        q = B.to(qc)
        Q, _ = denseHomogeneous(qc)
        A = -Q[2:end, 2:end]
        scaleQ = Float64(norm(Q))
        # Coupling indices live on the device, or are ranges (contiguous maps),
        # which serve any device.
        @test B.name == "CPU" ||
              qc.couplings === nothing ||
              all(x -> x.globalRows isa Union{B.array,UnitRange{Int}},
                  q.couplings)

        @test Array(homogeneousMatrix(q)) ≈ Q rtol = tol
        xc, Yc = rnd(rng, T, n), rnd(rng, T, n, 3)
        F = vcat(hcat(1, zeros(1, 3)), hcat(xc, Yc))
        x, Y = B.to(xc), B.to(Yc)
        x̂ = vcat(1, xc)
        @test agree(evaluate(q, x), real(x̂' * Q * x̂), scaleQ * norm(x̂)^2, T)
        @test agree(pair(q, x, Y), real(tr(Q * F * F')), scaleQ * norm(F)^2, T)
        tc, Bc = rnd(rng, T, 2), rnd(rng, T, n, 2)
        F̂ = Lifted(B.to(tc), B.to(Bc))
        Fd = vcat(transpose(tc), Bc)
        @test agree(hPair(q, F̂), real(tr(Q * Fd * Fd')),
                    scaleQ * norm(Fd)^2, T)
        Ĝ = hMul(q, F̂)
        @test dense(Ĝ) ≈ Q * Fd rtol = tol
        @test B.name == "CPU" || Ĝ.body isa B.array
        V = rnd(rng, T, n, 2)
        AV = applyA(q, B.to(V))
        @test Array(AV) ≈ A * V rtol = tol
        @test Array(applyA(q, B.to(V[:, 1]))) ≈ A * V[:, 1] rtol = tol

        # normBound bounds ‖A‖₂, and is the bound of the zero-padded single
        # group; spectrumBounds holds the spectrum, within ∓normBound but
        # for its widening (`holdsSpectrum`).
        @test normBound(q) >=
              Float64(maximum(abs, hermitianEigen(JuliaBackend(), A)[1])) *
              (1 - 1e-12)
        @test holdsSpectrum(q, A)

        # The trace inner product against a second quadratic on the layout,
        # its groups on the supports reversed and its couplings sharing some
        # patterns and entries with the first's, and its symmetry.
        q2c = randomCoupled(rng, T,
                            (; case..., supports = reverse(case.supports)))
        Q2, _ = denseHomogeneous(q2c)
        q2 = B.to(q2c)
        traceScale = scaleQ * Float64(norm(Q2))
        @test agree(traceInner(q, q2), real(tr(Q * Q2)), traceScale, T)
        @test agree(traceInner(q2, q), traceInner(q, q2), traceScale, T)
        @test agree(traceInner(q, q), real(tr(Q * Q)), scaleQ^2, T)

        # Weighted sums: one group per distinct support and one coupling per
        # distinct pattern, in order of first appearance.
        α = [0.7, -1.3]
        s = weightedSum(α, [q, q2])
        @test Array(homogeneousMatrix(s)) ≈ α[1] * Q + α[2] * Q2 rtol = tol
        supports(q) = q.lowRank === nothing ? [] :
                      [g.support for g in q.lowRank]
        @test supports(s) == unique(vcat(supports(qc), supports(q2c)))
        patterns(q) = q.couplings === nothing ? [] :
                      [Quadratics._pattern(x) for x in q.couplings]
        @test patterns(s) == unique(vcat(patterns(qc), patterns(q2c)))
        @test B.name == "CPU" || first(s.lowRank).U isa B.array
        dest = weightedSum([1.0, 1.0], [q, q2])
        @test weightedSum!(dest, α, [q, q2]) === dest
        @test Array(homogeneousMatrix(dest)) ≈ α[1] * Q + α[2] * Q2 rtol = tol
        @test Array(homogeneousMatrix(scale(-2.5, q))) ≈ -2.5 * Q rtol = tol
        @test Array(homogeneousMatrix(copy(q))) == Array(homogeneousMatrix(q))
    end
end

DEBUGGING &&
@testset "couplings: weightedSum! checks the patterns" begin
    rng = Xoshiro(12)
    sizes = [3, 3]
    q1 = Quadratic(6; D = ones(6),
                   couplings = PointwiseCoupling(1, 2, randn(rng, 3)),
                   blockSizes = sizes)
    q2 = Quadratic(6; D = ones(6),
                   couplings = PointwiseCoupling(1, 2, [1], [2], randn(rng, 1)),
                   blockSizes = sizes)
    dest = weightedSum([1, 1], [q1, q2])
    @test length(dest.couplings) == 2
    before = homogeneousMatrix(dest)
    # patterns in another order
    @test_throws ArgumentError weightedSum!(dest, [1, 1], [q2, q1])
    @test_throws ArgumentError weightedSum!(dest, [1], [q1])
    @test homogeneousMatrix(dest) == before
    # dest among the terms.
    expected = denseHomogeneous(q1)[1]                     # 2q₁ − q₁
    weightedSum!(q1, [2, -1], [q1, q1])
    @test homogeneousMatrix(q1) ≈ expected rtol = 1e-15
end

# =============================================================================
# Placement and weighted sums
# =============================================================================

# The dense homogeneous matrix of a term placed into a container: the term's
# Q̂ scattered to the container's rows (the homogeneous row stays first).
function denseEmbedding(Q, source::BlockLayout, container::BlockLayout, into)
    indices = vcat(1,
                   1 .+ reduce(vcat,
                               [collect(blockRange(container, into[k]))
                                for k in 1:blockCount(source)]))
    out = zeros(eltype(Q), sum(container.sizes) + 1, sum(container.sizes) + 1)
    out[indices, indices] .= Q
    return out
end

DEBUGGING &&
@testset "placement: place, embed and weightedSum against \
          dense embeddings: $(B.name), $T" for B in BACKENDS,
                                               T in machineTypes(B)
    rng = Xoshiro(13)
    tol = tolerance(T)
    container = BlockLayout([2, 3, 4, 2, 3])
    # Terms on two and three blocks, with groups on every block and on parts,
    # and couplings; the maps reorder blocks, so supports re-sort and pairs
    # reverse.
    small = (sizes = [3, 2], supports = [nothing, [2]], couplings = [(1, 2, 2)])
    large = (sizes = [4, 3, 2], supports = [[1, 3], [2]],
             couplings = [(1, 2, 2), (3, 2, :partial)])
    t1, t2, t3 = randomCoupled(rng, T, small), randomCoupled(rng, T, large),
                 randomCoupled(rng, T, small)
    maps = ([2, 1], [3, 5, 4], [5, 4])
    terms = [B.to(t1), B.to(t2), B.to(t3)]
    placed = [place(term, map) for (term, map) in zip(terms, maps)]
    Qs = [denseEmbedding(denseHomogeneous(t)[1], t.layout, container, map)
          for (t, map) in zip((t1, t2, t3), maps)]

    # embed is exact: copies only.
    for (term, map, Q) in zip(terms, maps, Qs)
        e = embed(term, container.sizes, map)
        @test e.layout == container
        @test Array(homogeneousMatrix(e)) ≈ Q rtol = tol
        @test B.name == "CPU" || first(e.lowRank).U isa B.array
    end
    e1 = embed(terms[1], container.sizes, maps[1])
    # Block 1 (size 3) went to container block 2 and block 2 (size 2) to block
    # 1: the group on every block re-sorts its rows exactly, and the coupling
    # reverses.
    g = only(group for group in e1.lowRank if group.support == [1, 2])
    source = only(group for group in t1.lowRank if group.support == [1, 2])
    @test Array(g.U) == vcat(source.U[4:5, :], source.U[1:3, :]) &&
          Array(g.β) == source.β &&
          Array(g.C) == source.C
    x = only(e1.couplings)
    @test (x.k, x.l) == (1, 2) &&
          x.rows == only(t1.couplings).cols &&
          x.cols == only(t1.couplings).rows
    @test Array(x.ξ) == conj.(only(t1.couplings).ξ)

    # A plain term on the container joins the placed ones.
    plainCase = (sizes = container.sizes, supports = [[2, 4], [1]],
                 couplings = [(4, 5, 2), (2, 3, 1)])
    t4 = randomCoupled(rng, T, plainCase)
    Q4, _ = denseHomogeneous(t4)
    α = [0.5, -1.25, 2.0, 0.75]
    all4 = [placed..., B.to(t4)]
    s = weightedSum(α, all4)
    expected = sum(α[k] * Q for (k, Q) in enumerate([Qs..., Q4]))
    @test Array(homogeneousMatrix(s)) ≈ expected rtol = tol
    @test s.layout == container
    # Equal supports and patterns merge across terms (t1 and t3 share the
    # support [4] of their group on block 2; t3's coupling joins t4's on blocks
    # (4, 5)).
    supports = [group.support for group in s.lowRank]
    @test allunique(supports)
    patterns = [Quadratics._pattern(x) for x in s.couplings]
    @test allunique(patterns)
    # Without blockSizes the container is the plain term's layout; all placed
    # needs it.
    @test Array(homogeneousMatrix(weightedSum(α, all4;
                                              blockSizes = container.sizes))) ≈
          expected rtol = tol
    @test_throws ArgumentError weightedSum(α[1:3], placed)
    @test Array(homogeneousMatrix(weightedSum(α[1:3], placed;
                                              blockSizes = container.sizes))) ≈
          sum(α[k] * Qs[k] for k in 1:3) rtol = tol

    # weightedSum! reproduces weightedSum.
    dest = weightedSum(ones(4), all4)
    @test weightedSum!(dest, α, all4) === dest
    @test Array(homogeneousMatrix(dest)) ≈ expected rtol = tol
    # A wrong structure is refused before anything is written.
    before = Array(homogeneousMatrix(dest))
    @test_throws ArgumentError weightedSum!(dest, α[[2, 1, 3, 4]],
                                            all4[[2, 1, 3, 4]])
    @test_throws ArgumentError weightedSum!(dest, α[1:3], placed)
    @test Array(homogeneousMatrix(dest)) == before
end

DEBUGGING &&
@testset "placement: dest among the terms" begin
    rng = Xoshiro(14)
    case = (sizes = [3, 3], supports = [nothing, [2]],
            couplings = [(1, 2, :identity)])
    q = randomCoupled(rng, Float64, case)
    other = randomCoupled(rng, Float64,
                          (sizes = [3], supports = [nothing], couplings = []))
    # The sum's structure equals q's when the other term adds a new group only
    # if q's groups come first; here the other term's group lands on block 2,
    # which q already has, so the structure differs from q's and is refused.
    @test_throws ArgumentError weightedSum!(q, [1, 1], [q, place(other, [2])])
    # With zero-rank extras (no groups), dest = q works, also reading itself.
    plainOther = Quadratic(3; b = randn(rng, 3), D = Diagonal(rand(rng, 3)))
    expected = 2 * denseHomogeneous(q)[1] +
               denseEmbedding(denseHomogeneous(plainOther)[1],
                              plainOther.layout, q.layout, [2])
    weightedSum!(q, [2, 1], [q, place(plainOther, [2])])
    @test homogeneousMatrix(q) ≈ expected rtol = 1e-14
end

DEBUGGING &&
@testset "placement: weightedSum! refuses a complex \
          sum into a real dest before writing" begin
    rng = Xoshiro(15)
    real₀ = Quadratic(4; b = randn(rng, 4), D = Diagonal(rand(rng, 4)),
                      lowRank = LowRank(randn(rng, 4), 0.5, 1.0),
                      blockSizes = [2, 2])
    dest = weightedSum([1.0], [real₀])
    before = homogeneousMatrix(dest)
    complex₀ = ComplexQuadratic(4; b = randn(rng, ComplexF64, 4),
                                D = Diagonal(rand(rng, 4)),
                                lowRank = LowRank(randn(rng, ComplexF64, 4),
                                                  0.5, 1.0),
                                blockSizes = [2, 2])
    @test_throws ArgumentError weightedSum!(dest, [1.0], [complex₀])
    @test homogeneousMatrix(dest) == before
end

DEBUGGING &&
@testset "placement: checks" begin
    q = Quadratic(5; b = ones(5), blockSizes = [3, 2])
    @test_throws DimensionMismatch place(q, [1])
    # not injective
    @test_throws ArgumentError place(q, [1, 1])
    @test_throws ArgumentError place(q, [0, 1])
    @test_throws ArgumentError weightedSum([1], [place(q, [1, 4])];
                                           blockSizes = [3, 2, 1])
    # sizes differ
    @test_throws DimensionMismatch weightedSum([1], [place(q, [1, 2])];
                                               blockSizes = [2, 3])
    @test_throws DimensionMismatch weightedSum([1, 1], [q, place(q, [2, 1])];
                                               blockSizes = [2, 3])
    @test_throws ArgumentError weightedSum([1], ["not a term"])
    @test occursin("place(", sprint(show, place(q, [2, 1])))
    # One layout for the operators; the error points to place and weightedSum.
    err = try
        q + Quadratic(5; b = ones(5))
    catch caught
        caught
    end
    @test err isa DimensionMismatch &&
          occursin("place", sprint(showerror, err)) &&
          occursin("weightedSum", sprint(showerror, err))
    @test_throws DimensionMismatch q - Quadratic(5; b = ones(5),
                                                 blockSizes = [2, 3])
    @test (2 * q).layout == q.layout &&
          scale(2, q).layout == q.layout &&
          (-q).layout == q.layout
    # Rules cannot be weighted.
    ruled = Quadratic(5; b = ones(5), blockSizes = [3, 2],
                      labels = [:matrix :rule; :rule :matrix])
    @test_throws RuleUndefinedError weightedSum([1], [place(ruled, [2, 1])];
                                                blockSizes = [2, 3])
    @test_throws RuleUndefinedError embed(ruled, [2, 3], [2, 1])
end

DEBUGGING &&
@testset "placement: a term's rows go in runs of the blocks that stay \
          adjacent" begin
    # `_placedRuns`, which a sum's diagonal and offsets are summed by: the
    # term's rows and the container's in pairs of ranges, one per run of
    # blocks that stay adjacent and in order.
    source = BlockLayout([2, 3, 1, 2])
    target = BlockLayout([1, 2, 3, 1, 2, 4])
    runs(map, blocks) = Quadratics._placedRuns(source, target, map, blocks)
    @test runs([2, 3, 4, 5], 1:4) == [(1:8, 2:9)]
    @test runs([2, 3, 1, 5], 1:4) == [(1:5, 2:6), (6:6, 1:1), (7:8, 8:9)]
    @test runs([5, 3, 4, 2], 1:4) == [(1:2, 8:9), (3:6, 4:7), (7:8, 2:3)]
    @test runs([2, 3, 4, 5], [1, 3]) == [(1:2, 2:3), (6:6, 7:7)]
    @test isempty(runs([2, 3, 4, 5], Int[]))
    # A term on the container is one run.
    @test Quadratics._placedRuns(target, target, 1:6, 1:6) == [(1:13, 1:13)]
    # Whatever the map, the runs cover the blocks' rows in order, as a copy
    # per block would.
    rows(layout, ks) = reduce(vcat, (collect(blockRange(layout, k))
                                     for k in ks); init = Int[])
    for map in ([2, 3, 4, 5], [5, 3, 1, 2], [2, 3, 1, 5]),
        blocks in ([1, 2, 3, 4], [2, 4], [3], [4, 1])
        found = runs(map, blocks)
        @test reduce(vcat, collect.(first.(found)); init = Int[]) ==
              rows(source, blocks)
        @test reduce(vcat, collect.(last.(found)); init = Int[]) ==
              rows(target, map[blocks])
    end
end
