# Tests for mixed real and complex quadratics: layouts with a field for each
# block, the conversions between coordinates and realified rows, and every
# operation on a mixed quadratic (developer notes §3, with their
# mathematics). A mixed quadratic's element type is real, and
# each battery runs in the real types of a backend's element types
# (`mixedTypes`).

using Quadratics: blockField, blockSize, coordinates, isMixed,
    realified, DenseRule, DiagonalParameter, RuleTerm, crossPairings!,
    pairings!, PointwiseFamily, BarrierOptions, updateBarrier!,
    underlyingQuadratic!, errorsAlong!, gradientNorms!, Equalities,
    equalityCount, equalityErrors, equalityProjector, ontoEqualities!

# =============================================================================
# Layouts with fields
# =============================================================================

DEBUGGING &&
@testset "mixed layouts" begin
    layout = BlockLayout([2, 3, 1]; fields = [:real, :complex, :complex])
    @test isMixed(layout) && !isMixed(BlockLayout([2, 3, 1]))
    @test blockCount(layout) == 3
    # The layout keeps rows: a complex block of nₖ coordinates has 2nₖ.
    @test layout.sizes == [2, 6, 2] && layout.offsets == [0, 2, 8]
    @test blockRange(layout, 2) == 3:8 && blockRange(layout, 3) == 9:10
    @test [blockSize(layout, k) for k in 1:3] == [2, 3, 1]
    @test [blockField(layout, k) for k in 1:3] == [:real, :complex, :complex]
    @test blockField(BlockLayout([2]), 1) === nothing
    @test_throws BoundsError blockSize(layout, 4)
    @test_throws BoundsError blockField(layout, 0)

    # Equality and hashing see the fields; printing gives coordinates.
    @test layout ==
          BlockLayout([2, 3, 1]; fields = [:real, :complex, :complex])
    @test layout != BlockLayout([2, 6, 2]) &&
          hash(layout) != hash(BlockLayout([2, 6, 2]))
    @test BlockLayout([2]; fields = [:real]) != BlockLayout([2])
    @test sprint(show, layout) ==
          "BlockLayout([2, 3, 1]; fields = [:real, :complex, :complex])"
    @test sprint(show, BlockLayout([2, 3])) == "BlockLayout([2, 3])"

    @test_throws ArgumentError BlockLayout([2]; fields = [:quaternion])
    @test_throws ArgumentError BlockLayout([2]; fields = :real)
    @test_throws DimensionMismatch BlockLayout([2, 3]; fields = [:real])
    @test_throws ArgumentError BlockLayout([0]; fields = [:complex])

    # Runs of blocks of one field that follow one another: (coordinates of
    # the support's stacking, rows, complex?).
    runs = Quadratics._fieldRuns
    @test runs(layout, nothing) == [(1:2, 1:2, false), (3:6, 3:10, true)]
    @test runs(layout, [1, 3]) == [(1:2, 1:2, false), (3:3, 9:10, true)]
    @test runs(layout, [2, 3]) == [(1:4, 3:10, true)]
    gapped = BlockLayout([1, 1, 1]; fields = [:complex, :real, :complex])
    @test runs(gapped, [1, 3]) == [(1:1, 1:2, true), (2:2, 4:5, true)]

    # A layout without fields: every block has the quadratic's field.
    q = Quadratic(5; blockSizes = [2, 3])
    @test !isMixed(q) && blockField(q, 2) === :real && blockSize(q, 2) == 3
    qc = ComplexQuadratic(5; blockSizes = [2, 3])
    @test blockField(qc, 1) === :complex && blockSize(qc, 1) == 2
end

# =============================================================================
# Coordinates and realified rows
# =============================================================================

DEBUGGING &&
@testset "coordinates and realified rows ($(B.name))" for B in BACKENDS
    rng = MersenneTwister(1)
    to = B.to
    layout = BlockLayout([2, 3, 1, 2]; fields = [:real, :complex, :complex,
                                                 :real])
    # Coordinates by hand: real values on real blocks.
    Z = randn(rng, ComplexF64, 8, 3)
    Z[[1, 2, 7, 8], :] .= real.(Z[[1, 2, 7, 8], :])
    X = zeros(12, 3)
    X[1:2, :] .= real.(Z[1:2, :])
    X[3:2:9, :] .= real.(Z[3:6, :])
    X[4:2:10, :] .= imag.(Z[3:6, :])
    X[11:12, :] .= real.(Z[7:8, :])

    gather = Quadratics._gatherCoordinates
    @test Array(gather(to(X), layout, nothing)) == Z
    @test Array(gather(to(X[:, 1]), layout, nothing)) == Z[:, 1]
    @test Array(gather(to(X), layout, [2, 4])) == Z[[3, 4, 5, 7, 8], :]
    @test gather(to(X), layout, nothing) isa B.array{ComplexF64}

    # The scatter adds α·Π(W): real parts alone on real blocks.
    out = to(zeros(12, 3))
    W = randn(rng, ComplexF64, 4, 3)               # blocks 3 and 4
    Quadratics._addRealified!(out, layout, [3, 4], to(W), 2.0)
    expect = zeros(12, 3)
    expect[9, :] .= 2 .* real.(W[1, :])
    expect[10, :] .= 2 .* imag.(W[1, :])
    expect[11:12, :] .= 2 .* real.(W[2:3, :])
    @test Array(out) == expect
    @test out isa B.array{Float64}

    # A pure complex quadratic's coordinates are its vectors; its realified
    # arrays interleave every block.
    qc = ComplexQuadratic(4; blockSizes = [3, 1])
    z = randn(rng, ComplexF64, 4, 2)
    x = realified(qc, to(z))
    @test x isa B.array{Float64} && Array(x)[1:2:end, :] == real.(z) &&
          Array(x)[2:2:end, :] == imag.(z)
    @test Array(coordinates(qc, x)) == z
    @test Array(realified(qc, to(z[:, 1]))) == vec(Array(x[:, 1]))
    @test_throws DimensionMismatch realified(qc, to(z[1:3, :]))
    @test_throws DimensionMismatch coordinates(qc, to(zeros(7)))
    @test_throws ArgumentError coordinates(qc, to(zeros(ComplexF64, 8)))

    # A pure real quadratic's are its vectors either way, and refuse
    # imaginary parts, naming the block.
    q = Quadratic(4; blockSizes = [3, 1])
    xr = randn(rng, 4)
    @test Array(realified(q, to(xr))) == xr
    @test coordinates(q, to(xr)) isa B.array{Float64} &&
          Array(coordinates(q, to(xr))) == xr
    err = try
        realified(q, to(ComplexF64[1, 2, 3, 4im]))
    catch e
        e
    end
    @test err isa ArgumentError && occursin("block 2", err.msg)
end

# =============================================================================
# Construction
# =============================================================================

DEBUGGING &&
@testset "mixed construction" begin
    rng = MersenneTwister(2)
    sizes, fields = [2, 3, 1], [:real, :complex, :complex]
    n = 10                                         # 2 + 2·3 + 2·1 rows
    z = vcat(randn(rng, 2), randn(rng, ComplexF64, 4))
    d = rand(rng, 6)

    # The vector and diagonal parts, per coordinate or on the rows.
    q = Quadratic(n; b = z, D = d, blockSizes = sizes, fields)
    @test eltype(q) == Float64 && q.n == n && isMixed(q)
    @test q.b == realified(q, z)
    @test q.D.diag == [d[1], d[2], d[3], d[3], d[4], d[4], d[5], d[5], d[6],
                       d[6]]
    rows = randn(rng, n)
    q = Quadratic(n; b = rows, D = abs.(rows), blockSizes = sizes, fields)
    @test q.b == rows && q.D.diag == abs.(rows)
    # One complex block by default, of n/2 coordinates.
    @test blockSize(Quadratic(4; fields = [:complex]), 1) == 2
    @test_throws DimensionMismatch Quadratic(5; fields = [:complex])

    # Groups in their fields: complex data and real data on coordinates are
    # complex groups (proper), real data on the rows a real one (improper on
    # its complex blocks); one support and one field merge.
    groups = [LowRank(randn(rng, ComplexF64, 4, 2), randn(rng, ComplexF64, 2),
                      [2.0 0.5im; -0.5im 1.0]; support = [2, 3]),
              LowRank(randn(rng, 5, 1), [0.1], ones(1, 1); support = [1, 2]),
              LowRank(randn(rng, 8, 2), zeros(2), Matrix(1.0I, 2, 2);
                      support = [1, 2]),
              LowRank(randn(rng, ComplexF64, 4, 1), [0im], ones(1, 1);
                      support = [2, 3])]
    q = Quadratic(n; lowRank = groups, blockSizes = sizes, fields)
    @test [eltype(g) for g in q.lowRank] == [ComplexF64, ComplexF64, Float64]
    @test [size(g.U) for g in q.lowRank] == [(4, 3), (5, 1), (8, 2)]
    @test q.lowRank[2].U == complex.(groups[2].U)
    # The realification: one group per support, a complex group's 2r
    # columns.
    R = Quadratics._realification(q)
    @test !isMixed(R) && R.layout == BlockLayout([2, 6, 2])
    @test [size(g.U) for g in R.lowRank] == [(8, 6), (8, 4)]

    # Couplings join coordinates: complex where a block is complex.
    couplings = [PointwiseCoupling(1, 2, [1, 2], [3, 1], [0.5, -0.25]),
                 PointwiseCoupling(3, 2, [1], [2], [0.3 + 0.2im])]
    q = Quadratic(n; couplings, blockSizes = sizes, fields)
    @test [eltype(x) for x in q.couplings] == [ComplexF64, ComplexF64]
    @test q.couplings[2].k == 2 && q.couplings[2].ξ == [0.3 - 0.2im]
    # Their global indices are coordinates: block 2 starts at coordinate 3.
    @test collect(q.couplings[1].globalCols) == [5, 3]
    @test q.pointwise isa Quadratics._MixedStructure
    # Its pairs, real–complex and complex–complex, are phase-normalized: real
    # pairs, where the plain realification has a component of four rows.
    @test Quadratics._pointwiseOf(q).largest == 2
    @test Quadratics._realification(q; phases = false).pointwise.largest == 4

    # Completed squares on real groups only: −4 + 4sᵀr − (sᵀr)² is
    # −(sᵀr − 2)², and a complex group keeps its terms.
    s = randn(rng, 2)
    square = LowRank(reshape(s, 2, 1), [0.0], ones(1, 1); support = [1])
    q = Quadratic(n; c = -4.0, b = vcat(2 .* s, zeros(8)), lowRank = square,
                  blockSizes = sizes, fields)
    @test q.lowRank[1].β ≈ [-2.0] && abs(q.c) < 1e-12 &&
          maximum(abs, q.b) < 1e-12
    qz = Quadratic(n; c = -1.0, b = vcat(zeros(2), 1.0, zeros(7)),
                   lowRank = LowRank(randn(rng, ComplexF64, 3, 1), [0im],
                                     ones(1, 1); support = [2]),
                   blockSizes = sizes, fields)
    @test qz.c == -1 && qz.lowRank[1].β == [0im]

    # copy, adapt and show keep the fields.
    q = Quadratic(n; b = z, lowRank = groups, couplings, blockSizes = sizes,
                  fields)
    q2 = copy(q)
    @test q2.b == q.b && q2.b !== q.b && q2.lowRank[1].U !== q.lowRank[1].U
    @test [eltype(g) for g in q2.lowRank] == [eltype(g) for g in q.lowRank]
    qd = adapt(JLArray, q)
    @test qd.b isa JLArray{Float64} && qd.lowRank[1].U isa JLArray{ComplexF64}
    @test qd.couplings[1].ξ isa JLArray{ComplexF64} && isMixed(qd)
    @test Array(adapt(Array, qd).lowRank[3].U) == q.lowRank[3].U
    @test occursin("mixed: 2 real and 4 complex coordinates", sprint(show, q))

    # The pure complex quadratic as a mixed one, every block complex.
    qc = ComplexQuadratic(4; b = randn(rng, ComplexF64, 4), D = rand(rng, 4),
                          blockSizes = [3, 1],
                          couplings = PointwiseCoupling(1, 2, [2], [1],
                                                        [0.4 - 0.1im]))
    qr = realified(qc)
    @test isMixed(qr) && eltype(qr) == Float64 && qr.n == 8
    @test all(k -> blockField(qr, k) === :complex, 1:2)
    @test qr.b == realified(qc, qc.b)
    @test realified(qr) === qr && realified(q) === q
    @test realified(Quadratic(3)) isa Quadratic{Float64}

    # Refusals, each naming what is wrong.
    @test_throws ArgumentError Quadratic{ComplexF64}(n; blockSizes = sizes,
                                                     fields)
    @test_throws ArgumentError ComplexQuadratic(n; blockSizes = sizes, fields)
    @test_throws DimensionMismatch Quadratic(9; blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(n; b = vcat(1im, zeros(5)),
                                         blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(n; b = complex(randn(n)),
                                         blockSizes = sizes, fields)
    @test_throws DimensionMismatch Quadratic(n; b = randn(7),
                                             blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(n; D = vcat(1im, ones(5)),
                                         blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(
        n; lowRank = LowRank(randn(rng, ComplexF64, 8, 1), [0im], ones(1, 1);
                             support = [1, 2]),
        blockSizes = sizes, fields)
    @test_throws DimensionMismatch Quadratic(
        n; lowRank = LowRank(randn(rng, 6, 1), [0.0], ones(1, 1);
                             support = [1, 2]),
        blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(
        n; couplings = PointwiseCoupling(1, 2, [1], [4], [0.5]),
        blockSizes = sizes, fields)
    @test_throws ArgumentError Quadratic(
        5; couplings = PointwiseCoupling(1, 2, [1], [1], [0.5im]),
        blockSizes = [2, 3], fields = [:real, :real])
    @test_throws RuleUndefinedError evaluate(
        Quadratic(n; blockSizes = sizes, fields, labels = fill(:rule, 3, 3)),
        zeros(n))
    # Mixed vectors are real.
    q = Quadratic(n; b = z, blockSizes = sizes, fields)
    @test_throws ArgumentError evaluate(q, complex(zeros(n)))
    @test_throws ArgumentError applyA(q, complex(zeros(n)))
    # A complex rule on a real block (test_mixedRules.jl has the rest).
    rule = DenseRule(Matrix{ComplexF64}(I, 2, 2))
    @test_throws ArgumentError Quadratic(
        n; rules = RuleTerm(1, rule, DiagonalParameter(1.0, zeros(2))),
        blockSizes = sizes, fields)
end

# =============================================================================
# Every operation against the reference
# =============================================================================

# The reference's own self-check (mixedReference.jl): its two routes, the
# polarization of the value and the realified entries one by one, agree at
# 256 bits, on two seeds (all twenty in the extended tier).
DEBUGGING &&
@testset "the mixed reference's self-check" begin
    worst = checkMixedReference(; seeds = EXTENDED ? (1:20) : (1:2),
                                verbose = false)
    @test all(≤(1e-60), values(worst))
end

DEBUGGING &&
@testset "mixed operations against the reference ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    for seed in 1:(EXTENDED ? 16 : 4)
        rng = MersenneTwister(seed)
        data = mixedData(rng, T; rows = isodd(seed))
        Q, M = denseMixed(data)
        scale = maximum(M)
        q = B.to(mixedQuadratic(data, T))
        n = q.n
        # The stored parts, through the realification, against the data:
        # equal but for the rounding of parts that merge (and of the data
        # to T).
        R, _ = denseHomogeneous(Quadratics._realification(q))
        @test maximum(abs, R - Q) <= tol * scale
        @test maximum(abs, BigFloat.(Array(homogeneousMatrix(q))) - Q) <=
              tol * scale

        # The pairings and products, at random points.
        x, Y = rnd(rng, T, n), rnd(rng, T, n, 2)
        t, body = rnd(rng, T, 2), rnd(rng, T, n, 2)
        x̂ = vcat(1, big.(x))
        F̂ = vcat(transpose(big.(t)), big.(body))
        magnitude(f̂) = sum(abs.(f̂) .* (M * abs.(f̂)))
        @test within(evaluate(q, B.to(x)), dot(x̂, Q * x̂);
                     atol = tol * magnitude(x̂))
        Ŷ = vcat(zeros(BigFloat, 1, 2), big.(Y))
        @test within(pair(q, B.to(x), B.to(Y)),
                     dot(x̂, Q * x̂) + sum(Ŷ .* (Q * Ŷ));
                     atol = tol * (magnitude(x̂) + magnitude(Ŷ)))
        @test within(hPair(q, Lifted(B.to(t), B.to(body))), sum(F̂ .* (Q * F̂));
                     atol = tol * magnitude(F̂))
        Ĝ = hMul(q, Lifted(B.to(t), B.to(body)))
        @test Ĝ.body isa B.array && eltype(Ĝ.body) == T
        @test all(abs.(dense(Ĝ) - Q * F̂) .<= tol .* (M * abs.(F̂)))
        V = rnd(rng, T, n, 2)
        AV = applyA(q, B.to(V))
        @test AV isa B.array{T}
        @test all(abs.(Array(AV) + Q[2:end, 2:end] * V) .<=
                  tol .* (M[2:end, 2:end] * abs.(V)))
        @test all(abs.(Array(linearTerm(q)) - Q[2:end, 1]) .<=
                  tol .* M[2:end, 1])
        @test within(constantTerm(q), Q[1, 1]; atol = tol * M[1, 1])
        @test within(traceInner(q, q), sum(Q .^ 2); atol = tol * sum(M .^ 2))

        # The bounds bound the spectrum of the realified A.
        λ = eigvals(Symmetric(Float64.(-Q[2:end, 2:end])))
        lower, upper = spectrumBounds(q)
        width = maximum(abs, λ)
        @test lower <= minimum(λ) + 1e-12 * width &&
              upper >= maximum(λ) - 1e-12 * width
        @test normBound(q) >= width * (1 - 1e-12)
    end
end

# =============================================================================
# Solves and definiteness checks, on the realification
# =============================================================================

DEBUGGING &&
@testset "mixed solves and checks ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    for seed in 1:(EXTENDED ? 8 : 3)
        rng = MersenneTwister(100 + seed)
        data = mixedData(rng, T; rows = isodd(seed))
        Q, _ = denseMixed(data)
        A = -Q[2:end, 2:end]
        # In BigFloat, as the high-precision types need.
        λ = jacobiEigenvalues(A)
        # Shifted to definite by a diagonal on the rows, so that the solve
        # has one stationary point.
        shift = ceil(Float64(max(0, -minimum(λ)))) + 1        # exact in T
        rows = something(mixedPart(data, :DRows), zeros(size(A, 1)))
        definite = merge(data, (DRows = rows .+ shift,))
        Qd, _ = denseMixed(definite)
        Ad, ℓ = -Qd[2:end, 2:end], Qd[2:end, 1]
        stationary = Ad \ ℓ
        q = B.to(mixedQuadratic(definite, T))
        n = q.n

        result = solve(q)
        @test result.status == :converged && result.x isa B.array{T}
        @test norm(BigFloat.(Array(result.x)) - stationary) <=
              sqrt(tol) * norm(stationary)
        # Counts in real dimensions: none negative.
        @test result.negativeCount === nothing || result.negativeCount == 0
        x = B.to(zeros(T, n))
        @test solve!(x, q).x === x && Array(x) == Array(result.x)
        W = rnd(rng, T, n, 2)
        fields = solve(q, B.to(W))
        @test norm(BigFloat.(Array(fields.x)) - Ad \ big.(W)) <=
              sqrt(tol) * norm(Ad \ big.(W))
        # By the merged solve (the machine's floats; it declines the
        # others), against the same references, its count none.
        merged = DirectSolve(T; merged = true)
        machine = T <: Union{Float32, Float64}
        solved = solve(q; method = merged)
        @test haskey(solved.details, :merged) == machine
        @test solved.status == :converged && solved.negativeCount == 0
        @test norm(BigFloat.(Array(solved.x)) - stationary) <=
              sqrt(tol) * norm(stationary)
        fields = solve(q, B.to(W); method = merged)
        @test norm(BigFloat.(Array(fields.x)) - Ad \ big.(W)) <=
              sqrt(tol) * norm(Ad \ big.(W))
        # Conjugate gradients to their relative residual ε^(2/3), so to κ
        # times it.
        cg = solve(q; method = ConjugateGradient(T))
        λd = jacobiEigenvalues(Ad)
        κ = maximum(λd) / minimum(λd)
        @test cg.status == :converged &&
              norm(BigFloat.(Array(cg.x)) - stationary) <=
              10 * κ * eps(T)^(2 / 3) * norm(stationary)

        # The minimum eigenvalue, with every method, on the unshifted
        # quadratic, and the realified count of negative eigenvalues.
        q = B.to(mixedQuadratic(data, T))
        check = definiteCheck(q)
        @test within(check.λ, minimum(λ); atol = sqrt(tol) * maximum(abs, λ))
        @test check.w isa B.array{T}
        lanczos = definiteCheck(q; method = PreconditionedLanczos(T))
        @test within(lanczos.λ, minimum(λ);
                     atol = sqrt(sqrt(tol)) * maximum(abs, λ))
        # The inertia count's status, where λ_min is clear of its window.
        inertia = definiteCheck(q; method = InertiaCount(T))
        abs(minimum(λ)) > 1e-6 * maximum(abs, λ) &&
            @test inertia.status === (minimum(λ) > 0 ? :definite : :notConcave)
        minimum(λ) > 1e-3 * maximum(abs, λ) &&
            @test countsAbove(method -> definiteCheck(q; method), minimum(λ),
                              T)
        counted = solve(q; method = DirectSolve(T; statusCounts = true))
        @test counted.negativeCount == count(<(0), λ)
        # By the merged counts, the same.
        @test solve(q; method = merged).negativeCount == count(<(0), λ)
        counting = definiteCheck(q; method = InertiaCount(T; merged = true))
        @test haskey(counting.details, :merged) == machine
        abs(minimum(λ)) > 1e-6 * maximum(abs, λ) &&
            @test counting.status === inertia.status
        # (A block plan with several chunks: the testset below.)
    end
end

# A plan with a border: block 2's complex group and the real group on its
# rows merge in the realification, so q's global group 5 is its group 4.
# Blocks 1 and 3 are coupled, and the global group joins every block, so
# setting it aside leaves the chunks {1, 3}, {2} and {4}, and block 5
# loose.
DEBUGGING &&
@testset "a mixed block plan and its border ($(B.name))" for B in BACKENDS
    rng = Xoshiro(95)
    core(r) = (M = randn(rng, r, r); Hermitian(M * M' / r))
    groups = [LowRank(randn(rng, ComplexF64, 3, 2), randn(rng, ComplexF64, 2),
                      core(2); support = [2]),
              LowRank(randn(rng, 6, 1), randn(rng, 1), core(1);
                      support = [2]),
              LowRank(randn(rng, 3, 2), randn(rng, 2), core(2);
                      support = [3]),
              LowRank(randn(rng, ComplexF64, 3, 1), randn(rng, ComplexF64, 1),
                      core(1); support = [4]),
              LowRank(randn(rng, ComplexF64, 15, 1) ./ 2,
                      randn(rng, ComplexF64, 1), ones(1, 1))]
    q = B.to(Quadratic(21; D = 8 .+ rand(rng, 15), b = randn(rng, 21),
                       lowRank = groups, blockSizes = fill(3, 5),
                       fields = [:real, :complex, :real, :complex, :real],
                       couplings = [PointwiseCoupling(1, 3,
                                                      randn(rng, 3) ./ 4)]))
    @test Quadratics._realifiedBorder(q, [5]) == [4]
    @test Quadratics._realifiedBorder(q, [1, 2]) == [1]
    plan = blockPlan(q; path = :blocks)
    @test plan.border == [4]
    @test sort([chunk.blocks for chunk in plan.chunks]) == [[1, 3], [2], [4]]
    @test plan.loose == [5]
    @test blockPlan(q; path = :blocks, border = [5]).border == [4]
    @test isempty(blockPlan(q; path = :blocks, border = Int[]).border)
    @test_throws ArgumentError blockPlan(q; path = :blocks, border = [6])
    x = solve(q).x
    @test norm(solve(q; plan).x - x) <= 1e-12 * norm(x)
    @test definiteCheck(q; plan).λ ≈ definiteCheck(q).λ
    # Chunk {4} is proper (a complex block and one complex group), and runs
    # as a complex quadratic beside the border (the testset below).
    @test [chunk.lens !== nothing for chunk in plan.chunks] ==
          [chunk.blocks == [4] for chunk in plan.chunks]
end

# Five chunks, one of each kind (developer notes §6, "Mixed chunks"): the
# complex blocks 1 and 2 joined in pairs with a complex group on both
# (proper, with phase-normalized pairs); the complex blocks 3 and 4 in
# pairs and block 4 paired with the real block 5 (mixed, with phases); the
# real blocks 6 and 7, coupled, with a group on their rows; the complex
# block 8 with a complex group (proper); and the complex block 9 with a
# complex group and a real one on its rows (improper). In the reference's
# format.
function chunkData(rng, T)
    C = complex(T)
    hermitian(r) = (G = rnd(rng, C, r, r); (G + G') / 2)
    couplings = [
        (k = 1, l = 2, rows = [1, 2, 4], cols = [3, 1, 2],
         ξ = C[0.3 - 0.2im, -0.1im, 0.25]),
        (k = 3, l = 4, rows = [1, 3], cols = [2, 1], ξ = C[0.2 + 0.3im, -0.4]),
        (k = 4, l = 5, rows = [2], cols = [3], ξ = C[0.1 - 0.35im]),
        (k = 6, l = 7, rows = [1, 2], cols = [2, 1], ξ = T[0.3, -0.2])]
    groups = [(U = rnd(rng, C, 7, 2), β = rnd(rng, C, 2), C = hermitian(2),
               support = [1, 2]),
              (U = rnd(rng, C, 3, 1), β = rnd(rng, C, 1), C = hermitian(1),
               support = [3]),
              (U = rnd(rng, C, 4, 2), β = rnd(rng, C, 2), C = hermitian(2),
               support = [8]),
              (U = rnd(rng, C, 2, 1), β = rnd(rng, C, 1), C = hermitian(1),
               support = [9])]
    groupsRows = [(U = rnd(rng, T, 5, 1), β = rnd(rng, T, 1),
                   C = ones(T, 1, 1), support = [6, 7]),
                  (U = rnd(rng, T, 4, 1), β = rnd(rng, T, 1),
                   C = -ones(T, 1, 1), support = [9])]
    return (sizes = [4, 3, 3, 2, 3, 3, 2, 4, 2],
            fields = [:complex, :complex, :complex, :complex, :real, :real,
                      :real, :complex, :complex],
            c = T(1 // 2), bRows = rnd(rng, T, 44), D = rnd(rng, T, 26),
            groups, groupsRows, couplings)
end

# The chunks' lenses, the quadratics a call makes of them, and the block
# path's counts, λ_min and solves against the reference; then a diagonal
# improper on a pair of chunk 1, and the guards: a plain real quadratic of
# the realification's pattern, its values realified and not, given complex
# columns, and a complex quadratic of that pattern.
DEBUGGING &&
@testset "block plans of mixed quadratics: phases and proper chunks \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    rng = Xoshiro(29)
    data = chunkData(rng, T)
    q = B.to(mixedQuadratic(data, T))
    n = q.n
    plan = blockPlan(q; path = :blocks)
    @test [chunk.blocks for chunk in plan.chunks] ==
          [[1, 2], [3, 4, 5], [6, 7], [8], [9]]
    phased(chunk) = chunk.lens !== nothing && chunk.lens.phased !== nothing
    proper(chunk) = chunk.lens !== nothing && chunk.lens.complex !== nothing
    @test phased.(plan.chunks) == [true, true, false, false, false]
    @test proper.(plan.chunks) == [true, false, false, true, false]
    # A call's chunks: the proper ones complex, the mixed one with its
    # phases, which its own pairs hold whatever the others'.
    R = Quadratics._realification(q)
    quadratics = first(Quadratics._chunkQuadratics(R, plan))
    @test [eltype(x) <: Complex for x in quadratics] ==
          [true, false, false, true, false]
    @test phaseNormalized(quadratics[2])

    # Counts at shifts between eigenvalues (a constant shift keeps every
    # chunk proper; a proper chunk's eigenvalues are double, so the shifts
    # lie between distinct ones), λ_min and its bracket, against the
    # spectrum.
    Q, _ = denseMixed(data)
    λ = jacobiEigenvalues(-Q[2:end, 2:end])
    width = maximum(abs, λ)
    splits = [i for i in 1:n-1 if λ[i+1] - λ[i] > width / 1000]
    for σ in (λ[1] - 1,
              ((λ[i] + λ[i+1]) / 2 for i in splits[[1, end ÷ 2, end]])...)
        shifted = B.to(mixedQuadratic(merge(data, (DRows = fill(-T(σ), n),)),
                                      T))
        planned = blockPlan(shifted; path = :blocks)
        @test definiteCheck(shifted; method = InertiaCount(T),
                            plan = planned).negativeCount == count(<(σ), λ)
        @test solve(shifted; method = DirectSolve(T; statusCounts = true),
                    plan = planned).negativeCount == count(<(σ), λ)
    end
    e = definiteCheck(q; method = DirectEigen(T), plan)
    @test within(e.λ, λ[1]; atol = tol * width)
    @test e.bracket[1] <= λ[1] + tol * width &&
          λ[1] <= e.bracket[2] + tol * width
    @test (B.name == "CPU" || e.w isa B.array) && eltype(e.w) == T
    @test within(norm(e.w), one(T); atol = tol) && e.residual <= tol
    # The proper chunks' ranks doubled: the whole path's realified rank (the
    # complex groups' 2 + 1 + 2 + 1 columns twice, and the real groups' 2).
    whole = definiteCheck(q; method = DirectEigen(T),
                          plan = blockPlan(q; path = :whole))
    @test e.coreRank == whole.coreRank == 14

    # Solves at a definite point, against the reference.
    shift = ceil(Float64(max(0, -λ[1]))) + 1                   # exact in T
    definite = merge(data, (DRows = fill(T(shift), n),))
    qd = B.to(mixedQuadratic(definite, T))
    Qd, _ = denseMixed(definite)
    Ad, W = -Qd[2:end, 2:end], rnd(rng, T, n, 2)
    stationary, fields = Ad \ Qd[2:end, 1], Ad \ big.(W)
    κ = (λ[end] + shift) / (λ[1] + shift)
    planned = blockPlan(qd; path = :blocks)
    result = solve(qd; plan = planned)
    @test result.status == :converged && result.factorizationError <= tol
    @test (B.name == "CPU" || result.x isa B.array) && eltype(result.x) == T
    @test norm(BigFloat.(Array(result.x)) - stationary) <=
          κ * tol * norm(stationary)
    @test result.coreRank == 14
    Y = solve(qd, B.to(W); plan = planned).x
    @test norm(BigFloat.(Array(Y)) - fields) <= κ * tol * norm(fields)
    # A direct method's call without a plan makes q's, with its lenses
    # (`_mixedPlan`), and gives the results of q's plan given, bit for bit;
    # the methods that read no plan are given none.
    Rq = Quadratics._realification(qd)
    made = Quadratics._mixedPlan(qd, Rq, nothing, DirectSolve(T))
    auto = blockPlan(qd)
    @test [(chunk.blocks, chunk.path, chunk.lens !== nothing)
           for chunk in made.chunks] ==
          [(chunk.blocks, chunk.path, chunk.lens !== nothing)
           for chunk in auto.chunks]
    @test Quadratics._mixedPlan(qd, Rq, nothing,
                                ConjugateGradient(T)) === nothing
    @test Quadratics._mixedPlan(qd, Rq, planned, DirectSolve(T)) === planned
    @test Array(solve(qd).x) == Array(solve(qd; plan = auto).x)
    @test definiteCheck(qd; method = DirectEigen(T)).λ ==
          definiteCheck(qd; method = DirectEigen(T), plan = auto).λ

    # A diagonal unequal on the rows of a coordinate of chunk 1, paired: the
    # chunk is realified, without its phases, and the results stay.
    rows = fill(T(shift), n)
    rows[1] += T(1 // 4)
    improper = merge(data, (DRows = rows,))
    qi = B.to(mixedQuadratic(improper, T))
    Ri = Quadratics._realification(qi)
    chunks = first(Quadratics._chunkQuadratics(Ri, planned))
    @test [eltype(x) <: Complex for x in chunks] ==
          [false, false, false, true, false]
    @test !phaseNormalized(chunks[1]) && phaseNormalized(chunks[2])
    Qi, _ = denseMixed(improper)
    exact = -Qi[2:end, 2:end] \ Qi[2:end, 1]
    @test norm(BigFloat.(Array(solve(qi; plan = planned).x)) - exact) <=
          κ * tol * norm(exact)

    # A plain real quadratic of the realification's pattern: with its
    # values, the plan's lenses apply and solve as for qd; with the iU half
    # of a group's column moved, or one :twist entry, they do not, and the
    # results are its own (its whole path's).
    Rd = Quadratics._realification(qd)
    function plain(; U = nothing, ξ = nothing)
        groups = [LowRank(g === Rd.lowRank[1] && U !== nothing ? U : g.U,
                          g.β, g.C; support = g.support) for g in Rd.lowRank]
        couplings = [PointwiseCoupling(x.k, x.l, x.rows, x.cols,
                                       i == 2 && ξ !== nothing ? ξ : x.ξ)
                     for (i, x) in enumerate(Rd.couplings)]
        return Quadratic{T}(n; b = Rd.b, D = Rd.D, lowRank = groups,
                            couplings, blockSizes = Rd.layout.sizes,
                            completeSquares = false)
    end
    callTypes(p) = [eltype(x) <: Complex
                    for x in first(Quadratics._chunkQuadratics(p, planned))]
    P = plain()
    @test callTypes(P) == [true, false, false, true, false]
    @test norm(Array(solve(P; plan = planned).x) - Array(result.x)) <=
          κ * tol * norm(stationary)
    # Complex columns of a real quadratic: their real and imaginary parts.
    Wc = rnd(rng, complex(T), n, 2)
    Yc = solve(P, B.to(Wc); plan = planned).x
    @test (B.name == "CPU" || Yc isa B.array) && eltype(Yc) == complex(T)
    exactC = Ad \ (big.(real.(Wc)) + im * big.(imag.(Wc)))
    @test norm(Complex{BigFloat}.(Array(Yc)) - exactC) <=
          κ * tol * norm(exactC)
    U = Array(Rd.lowRank[1].U)
    U[1, 3] += T(1 // 8)
    ξ = Array(Rd.couplings[2].ξ)
    ξ[1] += T(1 // 16)
    for moved in (plain(; U = B.to(U)), plain(; ξ = B.to(ξ)))
        @test callTypes(moved) == [false, false, false, true, false]
        own = solve(moved; plan = blockPlan(moved; path = :whole)).x
        @test norm(Array(solve(moved; plan = planned).x) - Array(own)) <=
              κ * tol * norm(Array(own))
    end
    complexPattern = Quadratic{complex(T)}(
        n; D = Diagonal(Array(Rd.D.diag)),
        lowRank = [LowRank(complex(T).(Array(g.U)), complex(T).(Array(g.β)),
                           Array(g.C); support = g.support)
                   for g in Rd.lowRank],
        couplings = [PointwiseCoupling(x.k, x.l, x.rows, x.cols,
                                       complex(T).(Array(x.ξ)))
                     for x in Rd.couplings],
        blockSizes = Rd.layout.sizes)
    @test_throws ArgumentError solve(complexPattern; plan = planned)
end

# A mixed Lagrangian of three chunks: the complex blocks 1 and 2 coupled,
# each with a complex group (proper, with phases), the real block 3 with a
# real group, and the complex block 4 with nothing but its family (proper);
# a binary family on every block. With `border`, the objective has a
# complex group over every block, its plan's border, which leaves block 4
# loose.
function mixedChunkedLagrangian(rng, T, to; path, border = false)
    C = complex(T)
    groups = [LowRank(rnd(rng, C, 4, 2), rnd(rng, C, 2),
                      -T[1.0 0.2; 0.2 0.5]; support = [1]),
              LowRank(rnd(rng, C, 4, 1), rnd(rng, C, 1), -ones(T, 1, 1);
                      support = [2]),
              LowRank(rnd(rng, T, 4, 1), rnd(rng, T, 1), -ones(T, 1, 1);
                      support = [3])]
    border && push!(groups, LowRank(rnd(rng, C, 15, 1) ./ 4, rnd(rng, C, 1),
                                    -ones(T, 1, 1)))
    objective = Quadratic{T}(
        26; lowRank = groups, D = T.(-rand(rng, 15) ./ 10), b = rnd(rng, T, 26),
        couplings = [PointwiseCoupling(1, 2, rnd(rng, C, 4) ./ 4)],
        blockSizes = [4, 4, 4, 3],
        fields = [:complex, :complex, :real, :complex])
    families = (binaryFamily(C, 4; into = [1]), binaryFamily(C, 4; into = [2]),
                binaryFamily(T, 4; into = [3]), binaryFamily(C, 3; into = [4]))
    return Lagrangian(to(objective), families; multipliers = fill(T(20), 4),
                      wallCapacity = 3, blockPath = path)
end

DEBUGGING &&
@testset "a mixed Lagrangian by chunks, proper ones complex \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    # Its solves, moments, Hessian, checks and certificates against the
    # whole path's, with and without a border; the proper chunks' quadratics
    # complex in the kept setup.
    for border in (false, true)
        byChunks = mixedChunkedLagrangian(Xoshiro(31), T, B.to;
                                          path = :blocks, border)
        whole = mixedChunkedLagrangian(Xoshiro(31), T, B.to; path = :whole,
                                       border)
        plan = blockPlan(byChunks)
        @test [chunk.blocks for chunk in plan.chunks] ==
              (border ? [[1, 2], [3]] : [[1, 2], [3], [4]])
        @test plan.border == (border ? [4] : Int[])
        W = rnd(Xoshiro(3), T, 26, 2)
        for L in (byChunks, whole)
            foreach(k -> addWallSource!(L, B.to(W[:, k]); μ = T(1 // 5)),
                    1:2)
            assemble!(L, 1)
        end
        kept = SolveSetup()
        results = solve!(byChunks, 1; setup = kept), solve!(whole, 1)
        setup = kept.setup
        @test setup isa Quadratics._ChunkedSetup
        @test [eltype(x) <: Complex for x in setup.quadratics] ==
              (border ? [true, false] : [true, false, true])
        (x, Y), (xWhole, YWhole) = moments(byChunks, 1), moments(whole, 1)
        @test B.name == "CPU" || x isa B.array
        @test relativeError(Array(x), Array(xWhole)) <= 100 * ε(T)
        @test relativeError(Array(Y), Array(YWhole)) <= 100 * ε(T)
        for (chunked, reference) in zip(results...)
            @test chunked.status === reference.status === :converged
            @test chunked.negativeCount == reference.negativeCount == 0
            @test chunked.coreRank == reference.coreRank
            @test chunked.residual <= 100 * ε(T)
        end
        H, HWhole = columnsHessian(byChunks, 1; setup = kept),
                    columnsHessian(whole, 1)
        @test norm(H - HWhole) <= 100 * ε(T) * norm(HWhole)
        # A slot's solve of complex columns, which a proper chunk takes as
        # their real and imaginary parts.
        G = B.to(rnd(Xoshiro(4), complex(T), 26, 2))
        solved, reference = (solve!(B.to(zeros(complex(T), 26, 2)), L, 1, G)
                             for L in (byChunks, whole))
        @test solved.status === reference.status === :converged
        @test relativeError(Array(solved.x), Array(reference.x)) <=
              100 * ε(T)
        for method in (DirectEigen(T), InertiaCount(T))
            check, reference = (definiteCheck!(L, 1; method)
                                for L in (byChunks, whole))
            @test check.status === reference.status
            @test check.negativeCount == reference.negativeCount == 0
            @test check.coreRank == reference.coreRank
            method isa DirectEigen &&
                @test within(check.λ, reference.λ;
                             atol = 100 * ε(T) * abs(reference.λ))
        end
        c, cWhole = certificates(byChunks, 1), certificates(whole, 1)
        @test c.certified && cWhole.certified
        @test within(c.dual, cWhole.dual; atol = 100 * ε(T) * abs(cWhole.dual))
    end
end

DEBUGGING &&
@testset "a mixed Lagrangian at the wall: the span on the realified rows \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    # A mixed slot takes the wall's span on its rows, the realified ones,
    # and its direct methods eliminate it on the realification (developer
    # notes §6, "The wall's span eliminated"). The wall is put on the
    # complex chunk of blocks 1 and 2, at 10³ε‖A‖, by their families'
    # multiplier t: A_λ = A₀ + tP on the realified rows, P those of the two
    # blocks, and Newton's iteration on the concave λ_min(t) in BigFloat.
    # Without the border the chunk is complex-linear, the wall a double
    # eigenvalue of the realification, and its span both of its columns (a
    # direction and i times it); the span's columns are then one more
    # group beside the chunk's couplings, and with the border they lie in
    # it. Against the realified matrix of the stored parts
    # (`denseMixed`): λ_min in the bracket, the point, the fields'
    # energies, the Hessian against the exact compression of its columns,
    # and the slot's solve of complex columns.
    tol = tolerance(T)
    for path in (:whole, :blocks), border in (false, true)
        L = mixedChunkedLagrangian(Xoshiro(31), T, B.to; path, border)
        W = rnd(Xoshiro(3), T, 26, 2)
        foreach(k -> addWallSource!(L, B.to(W[:, k]); μ = T(1 // 5)), 1:2)
        system(q) = (Q̂ = denseMixed(mixedDataOf(q))[1];
                     (-Q̂[2:end, 2:end], Q̂[2:end, 1]))
        m = multipliers(L, 1)
        m[1:2] .= 0
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        # (ε outside `exactly`: inside, BigFloat's is that of the
        # reference's precision, and the wall would lie below the
        # type's rounding.)
        unit = ε(T)
        t = exactly(T) do
            A₀, _ = system(quadratic(L, 1))
            P = Diagonal([i <= 16 for i in 1:26])
            t = -hermitianEigenvalues(JuliaBackend(), A₀)[end]
            for _ in 1:200
                values, vectors = hermitianEigen(JuliaBackend(), A₀ + t * P)
                gap = values[1] - 1e3 * unit * values[end]
                abs(gap) <= unit * values[end] && break
                t -= gap / sum(abs2, vectors[1:16, 1])
            end
            t
        end
        m[1:2] .= T(t) + zero(T)
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        A, b, values, vectors = exactly(T) do
            A, b = system(quadratic(L, 1))
            A, b, hermitianEigen(JuliaBackend(), A)...
        end
        K = count(<=(10 * values[1]), values)
        @test K == (border ? 1 : 2) && values[1] > 0
        wall = B.to(T.(vectors[:, 1:K]) .+ zero(T))
        check = definiteCheck!(L, 1; wall)
        @test check.bracket[1] <= values[1] <= check.bracket[2] &&
              definiteness(L, 1) === :verified
        setup = SolveSetup()
        stationary, fields = solve!(L, 1; wall, setup)
        @test stationary.status === fields.status === :converged
        @test setup.setup isa Quadratics._WallSetup
        x, Ŷ = moments(L, 1)
        @test B.name == "CPU" || x isa B.array
        H = columnsHessian(L, 1; setup)
        active = findall(activeMultipliers(L))
        G = hessianColumns!(B.to(zeros(T, 26, length(active) * 3)), L, 1)
        C = B.to(rnd(Xoshiro(4), complex(T), 26, 2))
        solved = solve!(B.to(zeros(complex(T), 26, 2)), L, 1, C; setup)
        @test solved.status === :converged
        errors = exactly(T) do
            factored = lu(A)
            Ŵ, _ = storedSources(L)
            Y, Gb = factored \ Ŵ, big.(Array(G))
            energy(X) = real.(vec(sum(Ŵ .* X; dims = 1)))
            Zb = factored \ Gb
            blocks = [(0:2) .* length(active) .+ j for j in eachindex(active)]
            R = [2 * sum(dot(Gb[:, blocks[i][k]], Zb[:, blocks[j][k]])
                         for k in 1:3) for i in eachindex(active),
                 j in eachindex(active)]
            scale = sqrt.(abs.(diag(R)))
            (; x = relativeError(x, factored \ b),
             energy = Float64(maximum(abs.(energy(big.(Array(Ŷ))) .-
                                           energy(Y)) ./ abs.(energy(Y)))),
             hessian = Float64(maximum(abs.(big.(H[active, active]) .- R) ./
                                       (scale .* scale'))),
             columns = relativeError(solved.x, factored \ big.(Array(C))))
        end
        @test errors.x <= tol && errors.energy <= tol
        @test errors.hessian <= tol
        @test errors.columns <= tol
    end
end

# =============================================================================
# Phase-normalized pairs
# =============================================================================

# Pairs with a complex coordinate, which the realification makes real pairs
# by a phase (developer notes §5): between the complex blocks 2 and 3 (one
# with a real negative ξ, one with an imaginary ξ, one joined by two
# couplings), from the real block 1 to block 3 and from block 3 to the real
# block 4; beside a real pair and a component of four rows on the sparse
# path, with groups that reach them all. In the reference's format.
function phasePairData(rng, T)
    C = complex(T)
    hermitian(r) = (G = rnd(rng, C, r, r); (G + G') / 2)
    couplings = [
        (k = 2, l = 3, rows = [1, 2], cols = [2, 1], ξ = C[-0.7, 0.4 - 0.3im]),
        (k = 2, l = 3, rows = [3], cols = [3], ξ = C[0.2 + 0.5im]),
        (k = 2, l = 3, rows = [4, 3], cols = [4, 3],
         ξ = C[-0.3im, 0.25 + 0.1im]),
        (k = 1, l = 3, rows = [1], cols = [5], ξ = C[0.6 - 0.2im]),
        (k = 3, l = 4, rows = [6], cols = [1], ξ = C[-0.1 + 0.45im]),
        (k = 1, l = 4, rows = [2], cols = [2], ξ = T[0.35]),
        (k = 1, l = 2, rows = [3], cols = [5], ξ = C[0.3 + 0.3im]),
        (k = 2, l = 4, rows = [5], cols = [3], ξ = C[-0.2 + 0.1im])]
    groups = [(U = rnd(rng, C, 5, 2), β = rnd(rng, C, 2), C = hermitian(2),
               support = [2]),
              (U = rnd(rng, C, 10, 1), β = rnd(rng, C, 1), C = hermitian(1),
               support = [1, 3])]
    groupsRows = [(U = rnd(rng, T, 3, 1), β = rnd(rng, T, 1),
                   C = ones(T, 1, 1), support = [4])]
    return (sizes = [4, 5, 6, 3], fields = [:real, :complex, :complex, :real],
            c = T(1 // 2), bRows = rnd(rng, T, 29), D = rnd(rng, T, 18),
            groups, groupsRows, couplings)
end

# The structure, the factor basis against the reference's D + Ξ (the pivots
# of complex–complex pairs paired bitwise), and solves, counts and λ_min
# against the plain realification and the reference; then D unequal on the
# rows of a paired coordinate, which takes the plain structure.
DEBUGGING &&
@testset "phase-normalized pairs ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    rng = Xoshiro(23)
    data = phasePairData(rng, T)
    q = B.to(mixedQuadratic(data, T))
    n = q.n
    R = Quadratics._realification(q)
    plain = Quadratics._realification(q; phases = false)
    phases = R.pointwise.phases
    # Six coordinates take phases, and the eight of the four complex–complex
    # pairs pair their pivots: eleven real pairs, where the plain structure
    # has the real pair and seven components of three or four rows.
    @test phaseNormalized(R) && !phaseNormalized(plain)
    @test length(phases.re) == 6 && length(phases.paired) == 8
    @test Quadratics._pairCount(R.pointwise.pairs) == 11 &&
          R.pointwise.sparse.components == 1
    @test Quadratics._pairCount(plain.pointwise.pairs) == 1 &&
          plain.pointwise.sparse.components == 7

    # The factor basis, P − σ = T D_T Tᴴ, against P = D + Ξ of the data.
    P = -denseMixed(merge(data, (c = zero(T), bRows = nothing, groups = [],
                                 groupsRows = [])))[1][2:end, 2:end]
    normP = maximum(sum(abs, P; dims = 2))
    Id = B.to(Matrix{T}(I, n, n))
    for σ in (zero(T), T(-0.6), T(1.3))
        f = Quadratics._factorPointwise(R, σ, PointwiseFactorization())
        @test f.backwardError <= tol
        d = Array(f.d)
        @test all(r -> d[r] == d[r+1], phases.paired)
        transform(which) = BigFloat.(Array(Quadratics._transform(
            f, R.pointwise, Id, which)))
        Tm, Ti = transform(:multiply), transform(:inverse)
        @test maximum(abs, Tm * Diagonal(BigFloat.(d)) * Tm' - (P - σ * I)) <=
              tol * normP
        @test maximum(abs, Ti * Tm - I) <= tol
        @test maximum(abs, transform(:adjoint) - Tm') <= tol
        @test maximum(abs, transform(:inverseAdjoint) - Ti') <= tol
        # The groups in the factor basis: T⁻¹EU on their closures.
        onPairs = Quadratics._groupsOnPairs(R, f.pairs)
        for (g, (group, closure)) in enumerate(zip(R.lowRank,
                                                   R.pointwise.closures))
            E = zeros(BigFloat, n, size(group.U, 2))
            E[Quadratics._globalRows(R.layout, group.support), :] .=
                Array(group.U)
            rows = Quadratics._globalRows(R.layout, closure.support)
            Z = Array(Quadratics._groupInFactorBasis(f, closure, onPairs[g]))
            @test maximum(abs, (Ti * E)[rows, :] - Z) <= tol * maximum(abs, E)
        end
    end

    # Counts at shifts between eigenvalues (D − σ on every row keeps the
    # phases), λ_min and its bracket, against the plain path and the
    # spectrum.
    Q, _ = denseMixed(data)
    λ = jacobiEigenvalues(-Q[2:end, 2:end])
    width = maximum(abs, λ)
    counted(q) = solve(q; method = DirectSolve(T; statusCounts = true)
                       ).negativeCount
    @test counted(q) == counted(plain) == count(<(0), λ)
    for σ in (λ[1] - 1, (λ[2] + λ[3]) / 2, (λ[14] + λ[15]) / 2)
        shifted = B.to(mixedQuadratic(merge(data, (DRows = fill(-T(σ), n),)),
                                      T))
        @test phaseNormalized(Quadratics._realification(shifted))
        @test definiteCheck(shifted; method = InertiaCount(T)).negativeCount ==
              count(<(σ), λ)
    end
    e = definiteCheck(q; method = DirectEigen(T))
    @test within(e.λ, λ[1]; atol = tol * width) &&
          within(e.λ, definiteCheck(plain; method = DirectEigen(T)).λ;
                 atol = tol * width)
    @test e.bracket[1] <= λ[1] + tol * width &&
          λ[1] <= e.bracket[2] + tol * width
    @test e.factorizationError <= tol
    @test within(definiteCheck(q).λ, λ[1]; atol = sqrt(tol) * width)

    # Solves at a definite point, against the plain path and the reference.
    shift = ceil(Float64(max(0, -λ[1]))) + 1                   # exact in T
    definite = merge(data, (DRows = fill(T(shift), n),))
    qd = B.to(mixedQuadratic(definite, T))
    Qd, _ = denseMixed(definite)
    Ad, W = -Qd[2:end, 2:end], rnd(rng, T, n, 2)
    stationary, fields = Ad \ Qd[2:end, 1], Ad \ big.(W)
    κ = (λ[end] + shift) / (λ[1] + shift)
    result = solve(qd)
    @test result.status == :converged && result.factorizationError <= tol
    @test norm(BigFloat.(Array(result.x)) - stationary) <=
          κ * tol * norm(stationary)
    @test norm(Array(result.x) -
               Array(solve(Quadratics._realification(qd; phases = false)).x)
               ) <= κ * tol * norm(stationary)
    @test norm(BigFloat.(Array(solve(qd, B.to(W)).x)) - fields) <=
          κ * tol * norm(fields)

    # D unequal on the rows of a paired coordinate (improper data): the call
    # takes the plain structure, built once and kept, also where the
    # quadratic moves to a device, and its results are the reference's.
    rows = zeros(T, n)
    rows[first(phases.paired)] = T(1 // 4)
    improper = merge(data, (DRows = rows,))
    q₂ = B.to(mixedQuadratic(improper, T))
    R₂ = Quadratics._realification(q₂)
    @test !phaseNormalized(R₂) &&
          Quadratics._realification(q₂).pointwise === R₂.pointwise
    if jlArraysHold(T)
        moved = adapt(JLArray, q₂)
        @test Quadratics._realification(moved).pointwise ===
              moved.pointwise.plain[]
    end
    λ₂ = jacobiEigenvalues(-denseMixed(improper)[1][2:end, 2:end])
    @test counted(q₂) == count(<(0), λ₂)
    @test within(definiteCheck(q₂; method = DirectEigen(T)).λ, λ₂[1];
                 atol = tol * maximum(abs, λ₂))
end

# =============================================================================
# The complex-path oracle
# =============================================================================

# A pure complex quadratic and its realification, `realified(q)`, the mixed
# quadratic with every block complex, must agree on every value, solve and
# eigenvalue, the realified counts doubling the complex ones (plan §5).
DEBUGGING &&
@testset "the complex-path oracle ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    rng = MersenneTwister(7)
    for qc in (coupledQuadratic(rng, Complex{T}, 0.5),
               randomQuadratic(rng, Complex{T}, 6))
        qc = B.to(qc)
        qr = realified(qc)
        @test isMixed(qr) && eltype(qr) == T && qr.n == 2 * qc.n
        z = B.to(rnd(rng, Complex{T}, qc.n))
        x = realified(qc, z)
        scale = sum(abs, Array(homogeneousMatrix(qc))) * (1 + norm(z))^2
        @test within(evaluate(qr, x), evaluate(qc, z); atol = tol * scale)
        @test Array(coordinates(qc, applyA(qr, x))) ≈ Array(applyA(qc, z))
        sc, sr = solve(qc), solve(qr)
        @test sr.status == sc.status
        @test Array(coordinates(qc, sr.x)) ≈ Array(sc.x) rtol = sqrt(tol)
        counted(q) = solve(q; method = DirectSolve(T; statusCounts = true))
        @test counted(qr).negativeCount == 2 * counted(qc).negativeCount
        ec, er = definiteCheck(qc), definiteCheck(qr)
        @test within(er.λ, ec.λ; atol = sqrt(tol) * normBound(qc))
    end
end

# =============================================================================
# The false violation of plan §1.3
# =============================================================================

# On V = ℝ² ⊕ ℂ, a complex group on the real block, −C|uᴴr|² with u = (1, i)
# and C = −γ, is γ|r|² on real r but has the eigenvalues 0 and 2γ on ℂ²:
# the all-complex embedding of the form, treating the real block as complex,
# has λ_min = 1 − 2γ < 0 where the form on V has λ_min = 1 − γ > 0. The
# mixed quadratic must certify what the embedding calls violated, by every
# method (in a real core every coefficient is real; plan §1.3).
DEBUGGING &&
@testset "the false violation of plan §1.3" begin
    γ, d, ξ = 0.6, 2.0, 0.1 + 0.05im
    group = LowRank(reshape([1.0, 1.0im], 2, 1), [0im], fill(-γ, 1, 1);
                    support = [1])
    coupling = PointwiseCoupling(1, 2, [1], [1], [ξ])
    mixed = Quadratic(4; D = [1.0, 1.0, d], lowRank = group,
                      couplings = coupling, blockSizes = [2, 1],
                      fields = [:real, :complex])
    embedding = ComplexQuadratic(3; D = [1.0, 1.0, d], lowRank = group,
                                 couplings = coupling, blockSizes = [2, 1])
    data = (sizes = [2, 1], fields = [:real, :complex], D = [1.0, 1.0, d],
            groups = [(U = reshape([1.0, 1.0im], 2, 1), β = nothing,
                       C = fill(-γ + 0im, 1, 1), support = [1])],
            couplings = [(k = 1, l = 2, rows = [1], cols = [1], ξ = [ξ])])
    Q, _ = denseMixed(data)
    λV = minimum(eigvals(Symmetric(Float64.(-Q[2:end, 2:end]))))
    @test λV > 0.3 && definiteCheck(embedding).λ < -0.1
    for method in (DirectEigen(Float64), PreconditionedLanczos(Float64),
                   SplitLanczos(Float64))
        @test definiteCheck(mixed; method).λ ≈ λV rtol = 1e-6
    end
    @test solve(mixed; method = DirectSolve(Float64; statusCounts = true)
                ).negativeCount == 0
end

# =============================================================================
# Sums, placement and embedding
# =============================================================================

DEBUGGING &&
@testset "mixed sums and placement ($(B.name))" for B in BACKENDS
    rng = MersenneTwister(11)
    sizes, fields = [2, 3, 1], [:real, :complex, :complex]
    n = 10
    term() = B.to(Quadratic(
        n; c = randn(rng), b = vcat(randn(rng, 2), randn(rng, ComplexF64, 4)),
        D = rand(rng, 6),
        lowRank = [LowRank(randn(rng, ComplexF64, 4, 2),
                           randn(rng, ComplexF64, 2), [2.0 0.5im; -0.5im 1.0];
                           support = [2, 3]),
                   LowRank(randn(rng, 8, 1), [0.3], ones(1, 1);
                           support = [1, 2])],
        couplings = [PointwiseCoupling(1, 2, [1, 2], [3, 1], randn(rng, 2)),
                     PointwiseCoupling(2, 3, [2], [1], [0.3 + 0.2im])],
        blockSizes = sizes, fields))
    q1, q2 = term(), term()
    x = B.to(randn(rng, n))
    value(q) = evaluate(q, x)
    # A sum keeps the fields, a group per support and field, and a coupling
    # per pattern.
    s = weightedSum([0.5, -2.0], [q1, q2])
    @test isMixed(s) && s.layout == q1.layout
    @test [eltype(g) for g in s.lowRank] == [ComplexF64, Float64]
    @test [size(g.U, 2) for g in s.lowRank] == [4, 2]
    @test length(s.couplings) == 2 && eltype(s.couplings[2]) == ComplexF64
    @test value(s) ≈ 0.5 * value(q1) - 2 * value(q2)
    @test Array(applyA(s, x)) ≈ 0.5 * Array(applyA(q1, x)) -
                                2 * Array(applyA(q2, x))
    @test value(q1 + q2) ≈ value(q1) + value(q2)
    @test value(-q1) ≈ -value(q1) && value(2 * q1) ≈ 2 * value(q1)
    # In place, from the terms or from a plan.
    weightedSum!(s, [1.0, 1.0], [q1, q2])
    @test value(s) ≈ value(q1) + value(q2)
    plan = sumPlan([q1, q2])
    s2 = weightedSum([2.0, 3.0], plan)
    weightedSum!(s2, [1.5, -0.5], plan)
    @test value(s2) ≈ 1.5 * value(q1) - 0.5 * value(q2)
    # The sum's realification is the sum of the realifications.
    sR = weightedSum([1.5, -0.5], [Quadratics._realification(q1),
                                   Quadratics._realification(q2)])
    @test Array(homogeneousMatrix(s2)) ≈ Array(homogeneousMatrix(sR))

    # Embedded into a larger mixed container, its blocks reordered: block k
    # of q1 becomes block into[k], and the other blocks are free.
    into = [2, 1, 4]
    big4 = embed(q1, [3, 2, 1, 1], into;
                 fields = [:complex, :real, :real, :complex])
    @test isMixed(big4) && big4.n == 11
    y = randn(rng, 11)
    yq = vcat(y[7:8], y[1:6], y[10:11])       # q1's blocks, from big4's rows
    @test evaluate(big4, B.to(y)) ≈ evaluate(q1, B.to(yq))
    # A pure complex term enters as realified(q), every block complex; a
    # real one onto real blocks.
    qc = B.to(ComplexQuadratic(4; b = randn(rng, ComplexF64, 4),
                               D = rand(rng, 4), blockSizes = [3, 1]))
    qr = Quadratic(2; b = randn(rng, 2)) |> B.to
    s3 = weightedSum([1, 1, 1], [q1, place(realified(qc), [2, 3]),
                                 place(qr, [1])])
    z = vcat(Array(x)[3:8], Array(x)[9:10])
    @test evaluate(s3, x) ≈ value(q1) + evaluate(realified(qc), B.to(z)) +
                            evaluate(qr, x[1:2])
    # Blocks match by coordinates, then by field: a real block of one
    # coordinate does not go onto a complex block of one, nor a complex
    # block of two onto a real one of two.
    @test_throws DimensionMismatch weightedSum([1, 1], [q1, place(qr, [3])])
    qr1 = B.to(Quadratic(1; b = randn(rng, 1)))
    qc2 = B.to(ComplexQuadratic(3; b = randn(rng, ComplexF64, 3),
                                blockSizes = [2, 1]))
    @test_throws ArgumentError weightedSum([1, 1], [q1, place(qr1, [3])])
    @test_throws ArgumentError weightedSum([1, 1], [q1, place(qc2, [1, 3])])

    # A pure complex term placed as it is adds what its realification adds,
    # every part included (offsets, a group, a coupling), in a new sum and
    # in place, and into a sum that does not merge it with q1's parts.
    qo = B.to(ComplexQuadratic(4; c = 0.5, b = randn(rng, ComplexF64, 4),
                               D = OffsetDiagonal(rand(rng, 4) .+ 1,
                                                  randn(rng, ComplexF64, 4)),
                               lowRank = LowRank(randn(rng, ComplexF64, 4, 2),
                                                 randn(rng, ComplexF64, 2),
                                                 [1.0 0.3; 0.3 -0.5]),
                               couplings = [PointwiseCoupling(
                                   1, 2, [2], [1], [0.25 - 0.5im])],
                               blockSizes = [3, 1]))
    direct = weightedSum([1, 2], [q1, place(qo, [2, 3])])
    through = weightedSum([1, 2], [q1, place(realified(qo), [2, 3])])
    @test Array(homogeneousMatrix(direct)) ≈
          Array(homogeneousMatrix(through))
    @test evaluate(direct, x) ≈ evaluate(through, x)
    plan = sumPlan([q1, place(qo, [2, 3])])
    again = weightedSum!(copy(direct), [3, -1], plan)
    @test Array(homogeneousMatrix(again)) ≈ Array(homogeneousMatrix(
        weightedSum([3, -1], [q1, place(realified(qo), [2, 3])])))
    alone = weightedSum([2], [place(qo, [2, 3])]; blockSizes = [2, 3, 1],
                        fields)
    @test isMixed(alone) && eltype(alone) == Float64
    @test evaluate(alone, x) ≈ 2 * evaluate(realified(qo), B.to(z))
    @test_throws ArgumentError embed(q1, [2, 6, 2], [1, 2, 3])
    @test_throws ArgumentError weightedSum([1], [q1]; fields)

    # A coupling given from a complex block to a real one, with complex ξ,
    # adds what its mirror from the real block does.
    forward = B.to(Quadratic(
        n; D = ones(6),
        couplings = [PointwiseCoupling(1, 2, [1], [2], [0.4 - 0.3im])],
        blockSizes = sizes, fields))
    backward = B.to(Quadratic(
        n; D = ones(6),
        couplings = [PointwiseCoupling(2, 1, [2], [1], [0.4 + 0.3im])],
        blockSizes = sizes, fields))
    @test Array(homogeneousMatrix(weightedSum([1, 1], [q1, forward]))) ≈
          Array(homogeneousMatrix(weightedSum([1, 1], [q1, backward])))
    # Rule parts enter a mixed sum, placed or embedded, onto blocks of
    # their field (test_mixedRules.jl tests them further).
    qrule = B.to(Quadratic(2; b = ones(2), D = ones(2),
                           rules = RuleTerm(1, DenseRule(Matrix(2.0I, 2, 2)),
                                            DiagonalParameter(1.0,
                                                              zeros(2)))))
    Hrule = Array(homogeneousMatrix(qrule))
    H = Array(homogeneousMatrix(q1))
    H[1:3, 1:3] .+= Hrule
    @test Array(homogeneousMatrix(
        weightedSum([1, 1], [q1, place(qrule, [1])]))) ≈ H
    embedded = embed(qrule, [2, 1], [1]; fields = [:real, :complex])
    @test isMixed(embedded) && length(embedded.rules) == 1
    H = zeros(5, 5)
    H[1:3, 1:3] .= Hrule
    @test Array(homogeneousMatrix(embedded)) ≈ H
    # The trace inner product pairs quadratics of the same blocks and fields:
    # not ℝ ⊕ ℝ² with ℝ ⊕ ℂ, whose rows agree, nor a mixed quadratic with a
    # pure complex one, which pairs as realified(q).
    plain = B.to(Quadratic(3; D = ones(3), blockSizes = [1, 2]))
    twoFields = B.to(Quadratic(3; D = ones(2), blockSizes = [1, 1],
                               fields = [:real, :complex]))
    pure = B.to(ComplexQuadratic(3; D = ones(3), blockSizes = [1, 2]))
    @test_throws DimensionMismatch traceInner(plain, twoFields)
    @test_throws DimensionMismatch traceInner(twoFields, pure)
    @test traceInner(realified(pure), realified(pure)) ≈
          sum(abs2, Array(homogeneousMatrix(realified(pure))))
end

# =============================================================================
# Lagrangians of mixed quadratics
# =============================================================================

# A complex objective on blocks of 3 and 2 coordinates, and complex families
# on them: a diagonal family on each block, a product family across the
# blocks, written on block 2, and a scalar constraint. (The second family
# was the squared differences across the blocks until their structure,
# `DifferenceFamily`, was retired on 2026-12-21: it has their two
# constraints and their place in the layout.)
function complexProblem(rng, T)
    C, n, sizes = complex(T), 5, [3, 2]
    objective = Quadratic{C}(
        n; c = T(3 // 10), b = rnd(rng, C, n), D = T.(4 .+ rand(rng, n)),
        lowRank = LowRank(rnd(rng, C, n, 2) ./ 2, rnd(rng, C, 2),
                          T[1 0.25; 0.25 0.5]),
        couplings = [PointwiseCoupling(1, 2, [2], [1], C[0.3 - 0.2im])],
        blockSizes = sizes)
    families = [
        DiagonalFamily{C}(fill(-one(T), 3), rnd(rng, C, 3) ./ 4, ones(T, 3);
                          label = :inequality, into = [1]),
        DiagonalFamily{C}(zeros(T, 2), fill(C(1 // 4), 2), ones(T, 2);
                          label = :equality, into = [2]),
        ProductFamily{C}(ones(C, 2), zeros(C, 2), rnd(rng, C, n),
                         C(0.5 + 0.1im); label = :equality,
                         blockSizes = sizes, written = [2]),
        ScalarConstraint(Quadratic{C}(n; c = one(T), D = ones(T, n),
                                      blockSizes = sizes);
                         label = :inequality)]
    return objective, families
end

# The same Lagrangian twice: complex, and with its objective realified, the
# mixed one with every block complex, whose complex families read the
# complex coordinates of their blocks. Every operation agrees to rounding,
# vectors realified: the oracle of the family boundary (developer notes §3).
DEBUGGING &&
@testset "a complex Lagrangian and its mixed form ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(41)
    tol = tolerance(T)
    objective, families = complexProblem(rng, T)
    rows(z) = realified(objective, z)               # coordinates to rows
    build(q) = Lagrangian(B.to(q), families; multipliers = T[0.4, 0.3, 0.2,
                                                              0.5],
                          instances = [2, 1, 1, 1], wallCapacity = 2)
    Lc, Lm = build(objective), build(realified(objective))
    @test isMixed(quadratic(Lm, 1)) && eltype(Lm.representatives[1]) <: Complex
    w = rnd(rng, complex(T), 5)
    r = T.(0.5 .+ rand(rng, 3))
    for (L, direction) in ((Lc, w), (Lm, rows(w)))
        addWallSource!(L, B.to(direction); μ = T(1 // 5))
        # A second instance written and folded into the store.
        updateRepresentative!(L, 1, r; instance = 2)
        setMultipliers!(L, 1, T[0.4, 0.1, 0.3, 0.2, 0.5, 0, 0, 0, 0])
        compress!(L; families = [1])
        setMultipliers!(L, 1, T[0.2, 0.15, 0.3, 0.2, 0.5, 1, 0, 0, 0])
        assemble!(L, 1)
        solve!(L, 1)
        definiteCheck!(L, 1; method = DirectEigen(T))
    end
    cc, cm = certificates(Lc, 1), certificates(Lm, 1)
    @test cc.certified && cm.certified
    for name in (:dual, :rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        a, b = getproperty(cc, name), getproperty(cm, name)
        @test within(a, b; atol = tol * (1 + abs(a)))
    end
    @test within(Lc.evalSlots[1].check.λ, Lm.evalSlots[1].check.λ;
                 atol = tol * normBound(quadratic(Lc, 1)))
    (xc, Ŷc), (xm, Ŷm) = moments(Lc, 1), moments(Lm, 1)
    @test xm isa B.array{T} && within(rows(Array(xc)), Array(xm); rtol = tol)
    @test within(rows(Array(Ŷc)), Array(Ŷm); rtol = tol)
    layout = length(Lc.representatives) + length(Lc.compressed)
    gc, gm = gradient!(zeros(T, layout), Lc, 1), gradient!(zeros(T, layout),
                                                            Lm, 1)
    @test within(gc, gm; rtol = tol)
    Hc, Hm = columnsHessian(Lc, 1), columnsHessian(Lm, 1)
    @test within(Hc, Hm; rtol = tol)
    # (The draw that the Hessian's product took here until 2026-12-21: the
    # vectors below stay those of before.)
    rnd(rng, T, layout)
    m = count(activeMultipliers(Lc))
    Gc = hessianColumns!(B.to(zeros(complex(T), 5, 2m)), Lc, 1)
    Gm = hessianColumns!(B.to(zeros(T, 10, 2m)), Lm, 1)
    @test within(rows(Array(Gc)), Array(Gm); rtol = tol)
    for f in eachindex(families)
        nf = Lc.families[f].count
        Ec = errors!(B.to(zeros(T, nf, 2)), Lc, 1, f)
        Em = errors!(B.to(zeros(T, nf, 2)), Lm, 1, f)
        @test within(Array(Ec), Array(Em); rtol = tol, atol = tol)
        @test within(crossPairings!(zeros(T, 1, 1), Lc, 1, f),
                     crossPairings!(zeros(T, 1, 1), Lm, 1, f);
                     rtol = tol, atol = tol)
        Pc = pairings!(B.to(zeros(T, nf, 2, 2)), Lc, 1, f)
        Pm = pairings!(B.to(zeros(T, nf, 2, 2)), Lm, 1, f)
        @test within(Array(Pc), Array(Pm); rtol = tol, atol = tol)
    end
    # The direction quadratic, and the solve of a slot for given columns.
    d = rnd(rng, T, layout)
    Qc, Qm = directionQuadratic!(Lc, d), directionQuadratic!(Lm, d)
    @test isMixed(Qm) && within(evaluate(Qc, B.to(xc)), evaluate(Qm, B.to(xm));
                                atol = tol * (1 + abs(evaluate(Qc, B.to(xc)))))
    G = rnd(rng, complex(T), 5, 2)
    Zc = solve!(B.to(zeros(complex(T), 5, 2)), Lc, 1, B.to(G))
    Zm = solve!(B.to(zeros(T, 10, 2)), Lm, 1, B.to(rows(G)))
    @test within(rows(Array(Zc.x)), Array(Zm.x); rtol = tol)
    # The full dual's operations: the derivative of the point errors along a
    # motion of the factor, the norms of their gradients, and the quadratic
    # of a direction in the underlying multipliers.
    own = Xoshiro(42)
    motion = rnd(own, complex(T), 5, 2)
    for f in eachindex(families)
        nf = Lc.families[f].count
        dc = errorsAlong!(B.to(zeros(T, nf, 2)), Lc, 1, f, B.to(motion))
        dm = errorsAlong!(B.to(zeros(T, nf, 2)), Lm, 1, f,
                          B.to(rows(motion)))
        @test dm isa B.array{T} && within(Array(dc), Array(dm); rtol = tol,
                                          atol = tol)
        Nc = gradientNorms!(B.to(zeros(T, nf, 2)), Lc, 1, f)
        Nm = gradientNorms!(B.to(zeros(T, nf, 2)), Lm, 1, f)
        @test within(Array(Nc), Array(Nm); rtol = tol, atol = tol)
    end
    v = [rnd(own, T, family.count) for family in Lc.families]
    Uc, Um = underlyingQuadratic!(Lc, v), underlyingQuadratic!(Lm, v)
    @test isMixed(Um) && within(evaluate(Uc, B.to(xc)), evaluate(Um, B.to(xm));
                                atol = tol * (1 + abs(evaluate(Uc, B.to(xc)))))
    @test within(rows(Array(applyA(Uc, B.to(motion)))),
                 Array(applyA(Um, B.to(rows(motion)))); rtol = tol)
end

# A real density ρ (block 1) beside a complex field p (block 2), each of
# three coordinates: the objective spans both fields, and the families are a
# real one on ρ, ρᵢ(1 − ρᵢ) = 0, a complex one on p, M² − |pᵢ|² ≥ 0, the
# mixed envelope M²ρᵢ − |pᵢ|² ≥ 0 as a family of one's own on the rows, a
# mixed scalar constraint, and a PointwiseFamily across the two with every
# datum. Against the dense Lagrangian built piece by piece
# from the stored parts (`denseHomogeneous` of each realified piece, placed
# by index): the dual value and its bracket, x⊛, the gradient's identity
# g = Σᵢ eᵢ, the Hessian's columns and the Hessian itself.
function envelopeFamily(T, M²)
    fields = [:real, :complex]
    R = Quadratic{T}(9; b = vcat(fill(M² / 2, 3), zeros(T, 6)),
                     D = vcat(zeros(T, 3), ones(T, 3)), blockSizes = [3, 3],
                     fields)
    update!(R, r) = (view(R.b, 1:3) .= r .* (M² / 2);
                     view(R.D.diag, 4:2:9) .= r; view(R.D.diag, 5:2:9) .= r;
                     R)
    function combine!(Q, λ, R, ν, S)
        Q.c = λ * R.c + ν * S.c
        Q.b .= λ .* R.b .+ ν .* S.b
        Q.D.diag .= λ .* R.D.diag .+ ν .* S.D.diag
        return Q
    end
    function errors!(E, x, Y)
        view(E, :, 1) .= M² .* view(x, 1:3) .- view(x, 4:2:9) .^ 2 .-
                         view(x, 5:2:9) .^ 2
        size(Y, 2) > 0 && (view(E, :, 2:size(E, 2)) .=
            .-view(Y, 4:2:9, :) .^ 2 .- view(Y, 5:2:9, :) .^ 2)
        return E
    end
    return ConstraintFamily(R, update!, combine!, errors!; count = 3,
                            label = :inequality)
end

# The problem: the objective, the families and their multipliers. With
# `equalities` the objective is held to two, with offsets: a complex one on
# the field's coordinates (two real ones on its rows) and a real one on
# every row, drawn after the rest.
function densityAndField(rng, T; equalities = false)
    C, M², fields = complex(T), T(2), [:real, :complex]
    b = rnd(rng, T, 9)
    groups = LowRank[LowRank(rnd(rng, C, 6, 1), rnd(rng, C, 1),
                             fill(T(1 // 2), 1, 1)),
                     LowRank(rnd(rng, T, 3, 1), rnd(rng, T, 1),
                             fill(-T(3 // 10), 1, 1); support = [1])]
    parts = (; c = T(1 // 10), b,
             D = vcat(fill(T(1 // 2), 3), fill(T(3 // 2), 3)),
             couplings = [PointwiseCoupling(1, 2, [1, 3], [2, 1],
                                            C[0.2 - 0.1im, 0.1im])],
             blockSizes = [3, 3], fields)
    families = [
        DiagonalFamily{T}(zeros(T, 3), fill(T(1 // 2), 3), ones(T, 3);
                          label = :equality, into = [1]),
        DiagonalFamily{C}(fill(M², 3), zeros(C, 3), ones(T, 3);
                          label = :inequality, into = [2]),
        envelopeFamily(T, M²),
        ScalarConstraint(Quadratic{T}(9; c = one(T),
                                      b = vcat(fill(-T(1 // 4), 3),
                                               zeros(T, 6)),
                                      blockSizes = [3, 3], fields);
                         label = :inequality),
        PointwiseFamily{T}(3; fields, c = rnd(rng, T, 3),
                           b = [rnd(rng, T, 3), rnd(rng, C, 3)],
                           d = [T(1 // 4), T(1 // 2)],
                           couplings = [(1, 2) => rnd(rng, C, 3) ./ 4],
                           label = :equality)]
    equalities && append!(groups, [
        Equalities(rnd(rng, C, 3, 1), rnd(rng, C, 1) ./ 4; support = [2]),
        Equalities(rnd(rng, T, 9, 1), rnd(rng, T, 1) ./ 4)])
    objective = Quadratic{T}(9; parts..., lowRank = groups)
    return objective, families, T[3 // 10, 3 // 5, 2 // 5, 1 // 5, 1 // 10]
end

@testset "a mixed Lagrangian against the dense reference ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(43)
    tol = tolerance(T)
    objective, families, λ = densityAndField(rng, T)
    L = Lagrangian(B.to(objective), families; multipliers = λ,
                   wallCapacity = 1)
    @test isMixed(quadratic(L, 1)) && L.objective.n == 9
    addWallSource!(L, B.to(rnd(rng, T, 9)); μ = T(3 // 10))
    assemble!(L, 1)
    solve!(L, 1)
    definiteCheck!(L, 1; method = DirectEigen(T))
    c = certificates(L, 1)
    @test c.certified

    # The dense Lagrangian: each piece's homogeneous matrix, realified, on
    # the rows of its blocks (ρ is rows 1:3 and p rows 4:9 of x), and the
    # magnitudes of the sum's terms; the slot's own matrix from its stored
    # parts; the dual of the sum and the exact solution of the slot's
    # quadratic. All far above T's precision (`exactly`), since a BigFloat
    # slot's certificates are tight to its own rounding.
    pieces, Q, magnitudes, slot, A, D, xExact = exactly(T) do
        pieces, Q = Any[], zeros(BigFloat, 10, 10)
        magnitudes = zeros(BigFloat, 10, 10)
        function add!(q, λᵢ, rows)
            P, M = denseHomogeneous(isMixed(q) ?
                                    Quadratics._realification(q) :
                                    realified(q))
            indices = vcat(1, 1 .+ rows)
            piece = zeros(BigFloat, 10, 10)
            piece[indices, indices] .= P
            push!(pieces, piece)
            Q .+= big(λᵢ) .* piece
            magnitudes[indices, indices] .+= abs(big(λᵢ)) .* M
        end
        add!(adapt(Array, L.objective), 1, 1:9)
        add!(adapt(Array, L.representatives[1]), λ[1], 1:3)
        add!(adapt(Array, L.representatives[2]), λ[2], 4:9)
        add!(adapt(Array, L.representatives[3]), λ[3], 1:9)
        add!(adapt(Array, L.representatives[4]), λ[4], 1:9)
        add!(adapt(Array, L.representatives[5]), λ[5], 1:9)
        slot, _ = denseHomogeneous(Quadratics._realification(
            adapt(Array, quadratic(L, 1))))
        A, b = -Q[2:end, 2:end], Q[2:end, 1]
        D = real(Q[1, 1]) + dot(b, A \ b)
        xExact = slot[2:end, 2:end] \ -slot[2:end, 1]
        (pieces, Q, magnitudes, slot, A, D, xExact)
    end
    # The slot's quadratic is the sum across the fields, entry by entry, to
    # the rounding of its assembly (six terms).
    @test all(abs.(slot - Q) .<= 8 * eps(T) .* magnitudes)
    # The dual of the sum, the Lagrangian's: the rounding allowance covers
    # the assembly's rounding, which moves it only to second order (developer
    # notes §1, "Rounding").
    x, Ŷ = moments(L, 1)
    @test c.rawDual - D <= c.dualRounding && D <= c.dual
    # The displacement bounds the distance from the slot's own x⊛, which the
    # assembly's rounding moves by up to κ times it: the exact solution of
    # the slot's quadratic, from its stored parts.
    @test norm(big.(Array(x)) - xExact) <= c.displacement
    # Refined in the extended precision, on the host: the bounds hold too,
    # and are no looser.
    refined = certificates(L, 1; refine = true)
    @test D <= refined.dual &&
          norm(big.(Array(x)) - xExact) <= refined.displacement
    @test refined.displacement <= c.displacement
    # g = Σᵢ eᵢ for each family (each representative's weights are ones).
    layout = length(L.representatives) + length(L.compressed)
    g = gradient!(zeros(T, layout), L, 1)
    for f in 1:5
        E = errors!(B.to(zeros(T, L.families[f].count, 2)), L, 1, f)
        @test within(g[f], sum(Array(E)); atol = tol * (1 + abs(g[f])))
    end
    # The Hessian's columns: ĝ_{j,0} = b_j − A_jx and ĝ_{j,1} = −A_jy from
    # the dense pieces, and H = 2 Σₖ Gₖᵀ A⁻¹ Gₖ.
    m = count(activeMultipliers(L))
    G = Array(hessianColumns!(B.to(zeros(T, 9, 2m)), L, 1))
    xb, y = big.(Array(x)), big(only(wallSources(L)[2])) .* big.(Array(Ŷ)[:, 1])
    for j in 1:m
        P = pieces[1 + j]
        @test norm(G[:, j] - (P[2:end, 1] + P[2:end, 2:end] * xb)) <=
              sqrt(tol) * (1 + norm(G[:, j]))
        @test norm(G[:, m + j] - P[2:end, 2:end] * y) <=
              sqrt(tol) * (1 + norm(G[:, m + j]))
    end
    H = columnsHessian(L, 1)
    Gb = big.(G)
    HExact = 2 .* (Gb[:, 1:m]' * (A \ Gb[:, 1:m]) +
                   Gb[:, m+1:2m]' * (A \ Gb[:, m+1:2m]))
    @test norm(H[1:m, 1:m] - HExact) <= sqrt(tol) * norm(HExact)
    # By the merged solve through a setup (the machine's floats; it
    # declines the others): the slot's own x⊛ within its displacement.
    setup = SolveSetup()
    stationary, _ = solve!(L, 1; setup, method = DirectSolve(
        T; merged = true, statusCounts = false))
    @test haskey(stationary.details, :merged) == (T <: Union{Float32, Float64})
    @test norm(big.(Array(moments(L, 1)[1])) - xExact) <=
          certificates(L, 1; setup).displacement
end

# The dense pieces of `densityAndField`'s Lagrangian, realified, each on the
# rows of its blocks (ρ on rows 1:3, p on rows 4:9), the objective's first
# and then each family's representative's, with their sum at the
# multipliers λ: homogeneous matrices in BigFloat.
function densityPieces(L, λ)
    pieces, Q = Matrix{BigFloat}[], zeros(BigFloat, 10, 10)
    quadratics = [L.objective; L.representatives[1:5]]
    for (q, rows, weight) in zip(quadratics, (1:9, 1:3, 4:9, 1:9, 1:9, 1:9),
                                 [one(eltype(λ)); λ])
        host = adapt(Array, q)
        P, _ = denseHomogeneous(isMixed(host) ?
                                Quadratics._realification(host) :
                                realified(host))
        indices = vcat(1, 1 .+ rows)
        piece = zeros(BigFloat, 10, 10)
        piece[indices, indices] .= P
        push!(pieces, piece)
        Q .+= big(weight) .* piece
    end
    return pieces, Q
end

@testset "a mixed Lagrangian held to equalities, against the program on S \
          ($(B.name), $T, $(products ? "by products" : "direct"))" for
        B in BACKENDS, T in mixedTypes(B),
        products in (DEBUGGING ? (false, true) : (false,))
    # The program above with its objective held to a complex equality on
    # the field and a real one on every row (developer notes §10,
    # "Equalities", on mixed layouts): the Lagrangian holds them on the
    # realified rows, three real equalities, by its direct methods and by
    # products. Against the dense sum of the realified pieces reduced to S
    # (`programOnS`, helpers.jl): the point and the field, the equalities
    # at the point, the dual and its bound, the check, the gradient, the
    # Hessian and the refined certificates.
    rng = Xoshiro(43)
    objective, families, λ = densityAndField(rng, T; equalities = true)
    lanczos = PreconditionedLanczos(T)
    options = products ? (; solveMethod = ConjugateGradient(T),
                          eigenMethod = lanczos) : (;)
    L = Lagrangian(B.to(objective), families; multipliers = λ,
                   wallCapacity = 1, options...)
    @test isMixed(quadratic(L, 1)) &&
          equalityCount(L.objective) == (real = 1, complex = 1)
    addWallSource!(L, B.to(rnd(rng, T, 9)); μ = T(3 // 10))
    solved!(L, 1)
    check = definiteCheck!(L, 1)
    c = certificates(L, 1)
    ref, own = exactly(T) do
        pieces, Q = densityPieces(L, λ)
        F̂ = denseEqualities(Quadratics._realification(
            adapt(Array, L.objective)))
        programOnS(Q, [(j, pieces[1 + j]) for j in 1:5], F̂,
                   storedSources(L)...),
        onS(heldReference(Quadratics._realification(
            adapt(Array, quadratic(L, 1)))))
    end
    (; F, φ, condition, scale, active) = ref
    @test ref.count == 3 && ref.values[1] > 0
    tol = 1e3 * condition *
          (products ? ConjugateGradient(T).tolerance : ε(T))
    x, Ŷ = moments(L, 1)
    @test B.name == "CPU" || x isa B.array
    @test c.status === :converged && c.certified
    @test relativeError(x, ref.x) <= tol && relativeError(Ŷ, ref.Ŷ) <= tol
    # On S: the equalities at the point, in the objective's own form (the
    # complex one's error complex) and as the solve reports them; and the
    # source kept on S's directions.
    terms = Float64(maximum(abs.(F)' * abs.(ref.x) .+ abs.(φ)))
    @test maximum(abs, Array(equalityErrors(quadratic(L, 1), x))) <=
          100 * ε(T) * terms &&
          c.stationary.equalityError <= 100 * ε(T) * terms
    @test maximum(abs, F' * big.(Array(wallSources(L)[1]))) <= 100 * ε(T)
    # The dual on S and its bound, the energy, and the check.
    @test ref.D <= c.dual &&
          within(c.rawDual, T(ref.D); atol = tol * scale) &&
          within(c.energy, T(ref.R); atol = tol * Float64(ref.R))
    @test abs(check.λ - ref.values[1]) <=
          (products ? 10 * lanczos.tolerance : 1e3 * ε(T)) *
          normBound(quadratic(L, 1))
    # The displacement bounds the distance from the maximizer on S of the
    # slot's quadratic as it is assembled; refined on the host, no looser.
    @test norm(big.(Array(x)) - own) <= c.displacement
    refined = certificates(L, 1; refine = true)
    @test refined.refined && ref.D <= refined.dual &&
          norm(big.(Array(x)) - own) <= refined.displacement &&
          refined.displacement <= c.displacement
    # The gradient and the Hessian of the penalized dual on S.
    layout = length(multipliers(L, 1))
    g = gradient!(zeros(T, layout), L, 1)
    H = columnsHessian(L, 1)
    gScale = maximum(i -> abs(ref.g[i]), active)
    HScale = maximum(abs(ref.H[i, j]) for i in active, j in active)
    @test maximum(i -> abs(g[i] - ref.g[i]), active) <= tol * max(1, gScale)
    @test maximum(abs(H[i, j] - ref.H[i, j]) for i in active, j in active) <=
          tol * HScale
    # The Lagrangian's projector is its objective's on the rows, the
    # realification's: the point is on S, so it moves it by rounding.
    projector = equalityProjector(L)
    moved = ontoEqualities!(copy(x), projector; offsets = true)
    @test relativeError(moved, big.(Array(x))) <= 100 * condition * ε(T)
    @test Array(ontoEqualities!(copy(x), equalityProjector(L.objective);
                                offsets = true)) == Array(moved)
end

# The barrier model on the mixed Lagrangian above, as "the update at a
# wall" of test_barrierModel.jl runs it on one field: a trial point past the
# wall (the density's binary multiplier negative) alerts, and the update adds
# the trial's bottom eigenvector, a vector of the rows, as a source and
# solves the anchor inside the wall again, with the energy at the budget.
DEBUGGING &&
@testset "the barrier model on a mixed Lagrangian ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(43)
    tol = tolerance(T)
    objective, families, λ = densityAndField(rng, T)
    L = Lagrangian(B.to(objective), families; multipliers = λ,
                   evalSlots = 2, wallCapacity = 2,
                   barrier = BarrierOptions(budget = 1e-2,
                                            memoryCapacity = 6))
    assemble!(L, 1)
    solve!(L, 1)
    definiteCheck!(L, 1; method = DirectEigen(T))
    @test definiteness(L, 1) === :verified
    @test !updateBarrier!(L, 1).wall
    trial = multipliers(L, 1)
    trial[1] = -3
    setMultipliers!(L, 2, trial)
    assemble!(L, 2)
    solve!(L, 2)
    @test definiteness(L, 2) === :violated
    update = updateBarrier!(L, 2)
    @test update.wall && !update.covered && update.appended &&
          update.anchor == 1
    Ŵ, μ = wallSources(L)
    w = B.to(Array(Ŵ)[:, 1])
    λmin = update.check.λ
    @test λmin < 0 && eltype(Ŵ) == T
    residual = applyA(quadratic(L, 2), w) .- λmin .* w
    @test norm(Array(residual)) <= sqrt(tol) * normBound(quadratic(L, 2))
    @test L.evalSlots[1].stage === :solved &&
          definiteness(L, 1) === :verified
    @test within(certificates(L, 1).energy, 1e-2; rtol = 1e2 * tol)
end

# A complex Lagrangian embedded into a mixed layout, as when a real density
# joins a complex field: its families read coordinates, its wall directions
# are realified, and a decoupled real block of zero linear part leaves the
# dual where it was.
DEBUGGING &&
@testset "a complex Lagrangian embedded into a mixed layout ($(B.name))" for
        B in BACKENDS
    rng = Xoshiro(47)
    objective, families = complexProblem(rng, Float64)
    Lc = Lagrangian(B.to(objective), families;
                    multipliers = [0.4, 0.3, 0.2, 0.5], wallCapacity = 1)
    addWallSource!(Lc, B.to(randn(rng, ComplexF64, 5)); μ = 0.2)
    fields = [:complex, :real, :complex]
    larger = B.to(weightedSum([1, 1], [place(realified(objective), [1, 3]),
                                       place(Quadratic(2; D = ones(2)), [2])];
                              blockSizes = [3, 2, 2], fields))
    E = embed(Lc, [3, 2, 2], [1, 3]; fields, objective = larger)
    @test isMixed(quadratic(E, 1))
    for L in (Lc, E)
        assemble!(L, 1)
        solve!(L, 1)
        definiteCheck!(L, 1)
    end
    @test certificates(E, 1).dual ≈ certificates(Lc, 1).dual
    Ŵc, Ŵe = Array(wallSources(Lc)[1]), Array(wallSources(E)[1])
    @test eltype(Ŵe) == Float64 && iszero(Ŵe[7:8, 1]) &&
          Ŵe[[1:6; 9:12], 1] == realified(objective, Ŵc[:, 1])
    xc, xe = Array(moments(Lc, 1)[1]), Array(moments(E, 1)[1])
    @test xe[[1:6; 9:12]] ≈ realified(objective, xc) && norm(xe[7:8]) < 1e-12
    # Block 2 of Lc is complex, block 2 of the layout real.
    @test_throws DimensionMismatch embed(Lc, [3, 2, 2], [1, 2]; fields,
                                         objective = larger)
end

DEBUGGING &&
@testset "mixed Lagrangians: what is refused" begin
    fields = [:real, :complex]
    q = Quadratic(6; D = ones(4), blockSizes = [2, 2], fields)
    # A complex family on a real block, and a mixed one in a Lagrangian
    # without fields.
    family = DiagonalFamily{ComplexF64}(zeros(2), zeros(ComplexF64, 2),
                                        ones(2); label = :equality,
                                        into = [1])
    @test_throws ArgumentError Lagrangian(q, family; multipliers = [1.0])
    @test_throws ArgumentError Lagrangian(
        Quadratic(4; D = ones(4), blockSizes = [2, 2]),
        ScalarConstraint(q; label = :equality); multipliers = [1.0])
    # Sizes are coordinates: a block of 2 coordinates is not one of 4 rows.
    @test_throws DimensionMismatch Lagrangian(
        q, DiagonalFamily(zeros(4), zeros(4), ones(4); label = :equality,
                          into = [2]); multipliers = [1.0])
    # A mixed Lagrangian into a layout without fields, whose blocks are of
    # one field: refused, its objective given or not.
    L = Lagrangian(q, DiagonalFamily(zeros(2), zeros(2), ones(2);
                                     label = :equality, into = [1]);
                   multipliers = [1.0])
    @test_throws ArgumentError embed(L, [2, 2], [1, 2])
    @test_throws ArgumentError embed(
        L, [2, 2], [1, 2]; objective = Quadratic(4; D = ones(4),
                                                 blockSizes = [2, 2]))
end

# =============================================================================
# The pointwise family across fields
# =============================================================================

# A PointwiseFamily on a real density (block 1) beside a field of two
# complex components (blocks 2 and 3), three coordinates each, every kind of
# datum given (vectors and numbers, a coupled pair given as (3, 1)): its
# point errors against each constraint written out from the data in
# BigFloat, its representative for r against Σᵢ rᵢqᵢ, its combine rule
# against the sum of the parts, and its closed-form cross pairings against
# the polarization of its point errors; then families of one field, the
# envelope, and the refusals.
DEBUGGING &&
@testset "PointwiseFamily across fields ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(53)
    tol = tolerance(T)
    C, n, fields = complex(T), 3, [:real, :complex, :complex]
    c = rnd(rng, T, n)
    b = [rnd(rng, T, n), rnd(rng, C, n), T(1 // 2)]
    d = [T.(rand(rng, n)), T(1 // 3), T.(rand(rng, n))]
    couplings = [(1, 2) => rnd(rng, C, n), (3, 1) => rnd(rng, C, n) ./ 2,
                 (2, 3) => T(1 // 4)]
    host = PointwiseFamily{T}(n; fields, c, b, d, couplings,
                              label = :equality)
    family = B.to(host)
    R = family.representative
    @test host isa PointwiseFamily{T} && isMixed(R) && R.n == 15
    @test [(x.k, x.l) for x in R.couplings] == [(1, 2), (1, 3), (2, 3)]
    @test all(x -> eltype(x) == C, R.couplings)
    # Each constraint from the data as given, at a point and at fields.
    entry(v, i) = v isa Number ? big(v) : big(v[i])
    quadraticPart(i, z) =
        -sum(entry(d[k], i) * abs2(z[k][i]) for k in 1:3) -
        2 * sum(real(conj(z[k][i]) * entry(ξ, i) * z[l][i])
                for ((k, l), ξ) in couplings)
    constraint(i, z) =
        big(c[i]) + 2 * sum(real(conj(entry(b[k], i)) * z[k][i])
                            for k in 1:3) + quadraticPart(i, z)
    complexRows(v) = complex.(big.(v[1:2:end]), big.(v[2:2:end]))
    parts(v) = (big.(v[1:3]), complexRows(v[4:9]), complexRows(v[10:15]))
    x, Y = rnd(rng, T, 15), rnd(rng, T, 15, 2)
    E = Array(family.errors!(B.to(zeros(T, n, 3)), B.to(x), B.to(Y)))
    scale = 1 + norm(x)^2 + norm(Y)^2
    @test within(E[:, 1], [constraint(i, parts(x)) for i in 1:n];
                 atol = tol * scale)
    for k in 1:2
        @test within(E[:, 1 + k],
                     [quadraticPart(i, parts(Y[:, k])) for i in 1:n];
                     atol = tol * scale)
    end
    # The representative for r, and λR + νQ by the combine rule.
    r = T.(1 // 2 .+ rand(rng, n))
    family.update!(R, B.to(r))
    @test within(evaluate(R, B.to(x)),
                 sum(r[i] * constraint(i, parts(x)) for i in 1:n);
                 atol = tol * scale)
    Q, S = copy(R), copy(R)
    family.update!(Q, B.to(ones(T, n)))
    family.combine!(S, T(2), R, T(3), Q)
    @test within(evaluate(S, B.to(x)),
                 2 * evaluate(R, B.to(x)) + 3 * evaluate(Q, B.to(x));
                 atol = tol * scale * 10)
    # The closed-form cross pairings against the polarization.
    workspace = Quadratics.Workspace()
    closed = Quadratics._crossPairings!(zeros(T, 2, 2), family.data,
                                        family, B.to(x), B.to(Y), workspace)
    polarized = invoke(Quadratics._crossPairings!,
                       Tuple{AbstractMatrix, Any, Any, AbstractVector,
                             AbstractMatrix, Quadratics.Workspace},
                       zeros(T, 2, 2), family.data, family, B.to(x),
                       B.to(Y), workspace)
    @test within(closed, polarized; atol = sqrt(tol) * scale)
    # The pairings of [x̂ ŷ₁ ŷ₂] with each constraint, in closed form,
    # against the polarization of the constraints written out in BigFloat:
    # P[i, 1, 1] = qᵢ(x), P[i, 1, 1 + l] = (qᵢ(x + yₗ) − qᵢ(x) − aᵢ(yₗ))/2 and
    # P[i, 1 + k, 1 + l] = (aᵢ(yₖ + yₗ) − aᵢ(yₖ) − aᵢ(yₗ))/2, aᵢ the
    # quadratic part; the diagonal is errors!'s to the bit.
    P = Array(Quadratics._pairings!(B.to(zeros(T, n, 3, 3)), family.data,
                                    family, B.to(x), B.to(Y), workspace))
    zs = (parts(x), parts(Y[:, 1]), parts(Y[:, 2]))
    plus(u, v) = map(.+, u, v)
    for i in 1:n
        q(z) = constraint(i, z)
        a(z) = quadraticPart(i, z)
        reference = zeros(BigFloat, 3, 3)
        reference[1, 1] = q(zs[1])
        for l in 2:3
            reference[1, l] = reference[l, 1] =
                (q(plus(zs[1], zs[l])) - q(zs[1]) - a(zs[l])) / 2
            reference[l, l] = a(zs[l])
        end
        reference[2, 3] = reference[3, 2] =
            (a(plus(zs[2], zs[3])) - a(zs[2]) - a(zs[3])) / 2
        @test within(P[i, :, :], reference; atol = tol * scale)
    end
    @test [P[i, k, k] for i in 1:n, k in 1:3] == E
    # The derivative of the point errors along a motion of the factor,
    # against the constraints' differences at [x Y] ± Z in BigFloat (exact
    # for a quadratic), and the norms of their gradients, against the
    # derivatives along every row of the family's vectors (one row for a
    # real block's coordinate, two for a complex one's).
    motion = rnd(Xoshiro(54), T, 15, 3)
    dE = Array(Quadratics._errorsAlong!(
        B.to(zeros(T, n, 3)), family.data, family, B.to(x), B.to(Y),
        B.to(motion), workspace))
    norms = Array(Quadratics._gradientNorms!(
        B.to(zeros(T, n, 3)), family.data, family, B.to(x), B.to(Y),
        workspace))
    minus(u, v) = map(.-, u, v)
    column(k) = k == 1 ? x : Y[:, k - 1]
    value(i, k, z) = k == 1 ? constraint(i, z) : quadraticPart(i, z)
    along(i, k, δ) = (value(i, k, plus(parts(column(k)), parts(δ))) -
                      value(i, k, minus(parts(column(k)), parts(δ)))) / 2
    for i in 1:n, k in 1:3
        @test within(dE[i, k], along(i, k, motion[:, k]); atol = tol * scale)
        gradient = [along(i, k, T.(1:15 .== j)) / 2 for j in 1:15]
        @test within(norms[i, k], sum(abs2, gradient); atol = tol * scale)
    end
    # One field: complex blocks make a complex representative on
    # coordinates, real ones a real one.
    complexOnes = PointwiseFamily{T}(n; fields = [:complex, :complex], c,
                                     b = b[2:3], d = d[2:3],
                                     couplings = [(2, 1) => couplings[1][2]],
                                     label = :equality)
    @test eltype(complexOnes.representative) == C &&
          !isMixed(complexOnes.representative)
    z = rnd(rng, C, 6)
    Ec = complexOnes.errors!(zeros(T, n, 1), z, zeros(C, 6, 0))
    reference(i) = big(c[i]) +
        sum(2 * real(conj(entry(b[k + 1], i)) * big(z[3k-2:3k][i])) -
            entry(d[k + 1], i) * abs2(big(z[3k-2:3k][i])) for k in 1:2) -
        2 * real(conj(big(z[4:6][i])) * big(couplings[1][2][i]) *
                 big(z[1:3][i]))
    @test within(Ec[:, 1], [reference(i) for i in 1:n];
                 atol = tol * (1 + norm(z)^2))
    realOnes = PointwiseFamily{T}(n; fields = [:real, :real], c,
                                  b = [b[1], 0], d = d[1:2],
                                  couplings = [(1, 2) => T(1 // 5)],
                                  label = :equality)
    @test eltype(realOnes.representative) == T &&
          only(realOnes.representative.couplings).ξ == fill(T(1 // 5), n)
    # The envelope M²ρᵢ − |pᵢ|² ≥ 0, M = 2: no coupling, and its errors.
    envelope = PointwiseFamily(n; fields = [:real, :complex],
                               b = [2.0, 0], d = [0, 1],
                               label = :inequality)
    @test envelope.representative.couplings === nothing
    ρp = rnd(rng, Float64, 9)
    @test envelope.errors!(zeros(n, 1), ρp, zeros(9, 0))[:, 1] ≈
          4 .* ρp[1:3] .- ρp[4:2:9] .^ 2 .- ρp[5:2:9] .^ 2
    # What real blocks would not see, and malformed data, are refused.
    two = [:real, :complex]
    @test_throws ArgumentError PointwiseFamily(n; fields = two, b = [1im, 0],
                                               label = :equality)
    @test_throws ArgumentError PointwiseFamily(
        n; fields = [:real, :complex, :real], couplings = [(1, 3) => 1im],
        label = :equality)
    @test_throws ArgumentError PointwiseFamily(n; fields = [:real, :maybe],
                                               label = :equality)
    @test_throws ArgumentError PointwiseFamily(n; fields = two,
                                               couplings = [(1, 1) => 1],
                                               label = :equality)
    @test_throws ArgumentError PointwiseFamily(
        n; fields = two, couplings = [(1, 2) => 1, (2, 1) => 1],
        label = :equality)
    @test_throws ArgumentError PointwiseFamily{ComplexF64}(
        n; fields = [:real, :real], label = :equality)
    @test_throws DimensionMismatch PointwiseFamily(n; fields = two,
                                                   b = [ones(2), 0],
                                                   label = :equality)
    @test_throws DimensionMismatch PointwiseFamily(n; fields = two,
                                                   d = [1, 2, 3],
                                                   label = :equality)
    # On real blocks alone, data of a complex type are real by value, as on
    # a mixed family's real blocks.
    realTyped = PointwiseFamily(n; fields = [:real, :real],
                                b = [Complex{T}(1), 0], label = :equality)
    @test eltype(realTyped.representative) == T
    @test_throws ArgumentError PointwiseFamily(n; fields = [:real, :real],
                                               b = [1im, 0],
                                               label = :equality)
    # One block: a vector b is the block's column, on its device.
    bOne = B.to(rnd(rng, C, n))
    single = PointwiseFamily(n; fields = [:complex], b = bOne, d = T(1),
                             label = :equality)
    @test Array(single.representative.b) == Array(bOne) &&
          (B.name == "CPU" || single.representative.b isa B.array)
end
