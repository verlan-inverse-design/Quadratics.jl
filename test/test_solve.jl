# Tests for src/solve.jl: solve and definiteCheck, direct and iterative.
#
# References are exact for the stored data: the quadratic's components are
# converted to BigFloat (256 bits) and the dense A and right-hand side formed
# from them, so rounding in the reference is ~1e-77, far below anything tested
# in Float64 and Twice64. That is BigFloat's own working precision, so where
# BigFloat results are held to a few ε, the references are formed at four
# times that precision (`exactly`). Direct methods are checked against these
# references; iterative methods
# against the direct ones. Everything runs on CPU arrays in every precision tier
# and on JLArrays with scalar indexing disabled (runtests.jl).


# The negative-curvature direction (or any vector) as a Rayleigh quotient of the
# exact A, in BigFloat: rounded to Float64 it could not check Twice64's.
rayleigh(q, p) = (A = exactSystem(q)[1]; pc = big.(Array(p));
                  real(dot(pc, A * pc)) / real(dot(pc, pc)))

# =============================================================================
# The operator
# =============================================================================

DEBUGGING &&
@testset "applyA! and normBound: $(B.name), $T" for B in BACKENDS,
                                                    T in precisionTypes(B)
    rng = Xoshiro(30)
    n = 6
    # A alone: a linear part would add a structure to compile, nothing to test.
    for s in filter(s -> !s.linear, STRUCTURES)
        qc = randomQuadratic(rng, T, n; s...)
        q = B.to(qc)
        A = -denseHomogeneous(qc)[1][2:end, 2:end]
        Vc = rnd(rng, T, n, 3)
        V = B.to(Vc)
        AV = applyA(q, V)
        @test B.name == "CPU" || AV isa B.array
        @test Array(AV) ≈ A * Vc rtol = tolerance(T)
        out = B.to(fill(T(NaN), n, 3))
        # overwritten without being read
        @test applyA!(out, q, V) === out
        @test Array(out) ≈ A * Vc rtol = tolerance(T)
        @test Array(applyA(q, B.to(Vc[:, 1]))) ≈
              A * Vc[:, 1] rtol = tolerance(T)

        # normBound bounds the spectral norm.
        values = Float64.(exactEigen(q)[1])
        @test normBound(q) >= maximum(abs, values) * (1 - 1e-12)
    end
    q = B.to(randomQuadratic(rng, T, n; linear = false))
    V = B.to(rnd(rng, T, n, 2))
    @test_throws ArgumentError applyA!(V, q, V)
    @test_throws DimensionMismatch applyA(q, B.to(rnd(rng, T, n + 1, 2)))
    @test_throws DimensionMismatch applyA!(B.to(rnd(rng, T, n, 3)), q, V)
    @test normBound(Quadratic(3; c = 1)) == 0
end

DEBUGGING &&
@testset "normBound of a diagonal core: its largest entry, exactly: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # An objective stored by its eigendecomposition has an n × n diagonal
    # core. With orthonormal columns (here the unit vectors) ‖A‖ is the
    # largest |cᵢ|, which the bound now reads off the core: faer's
    # eigenvalues of the core missed it by an ulp in 2 to 5 of these 30.
    rng = Xoshiro(32)
    n = 40
    exact = map(1:30) do _
        c = ldexp.(real.(rnd(rng, T, n)), rand(rng, -20:20, n))
        q = B.to(Quadratic{T}(n; lowRank = LowRank(Matrix{T}(I, n, n),
                                                     zeros(T, n),
                                                     Matrix{T}(Diagonal(c)))))
        normBound(q) == maximum(abs, c)
    end
    @test all(exact)
    # A core that is not finite has an infinite norm, which the direct
    # methods refuse alike on every backend (faer's eigensolver threw an
    # ErrorException where LAPACK's threw an ArgumentError of its own).
    for C in (T[Inf 0; 0 1], T[1 0.5; 0.5 Inf])
        q = B.to(Quadratic{T}(3; D = Diagonal(real(T)[1, 2, 3]),
                              lowRank = LowRank(T[1 0; 0 1; 1 1], zeros(T, 2),
                                                C)))
        @test normBound(q) == Inf
        @test_throws ArgumentError solve(q)
        @test_throws ArgumentError definiteCheck(q)
    end
end

DEBUGGING &&
@testset "core compression is exact: $(B.name), $T" for B in BACKENDS,
                                                        T in precisionTypes(B)
    # weightedSum keeps the columns of zero-weight terms, so the core is
    # singular.
    rng = Xoshiro(31)
    n = 7
    qs = [randomQuadratic(rng, T, n; rank = 2) for _ in 1:3]
    q = B.to(weightedSum([1.0, 0.0, -0.5], qs))
    compressed = Quadratics._compress(q, 100 * ε(T))
    # the zero block is dropped
    @test length(compressed.Λhost) == 4
    x = rnd(rng, T, n)
    lowRank = only(adapt(Array, q).lowRank)
    original = real(dot(lowRank.U' * x + lowRank.β,
                        lowRank.C * (lowRank.U' * x + lowRank.β)))
    ζ = Array(only(compressed.groups).U)' * x + Array(only(compressed.groups).β)
    @test real(dot(ζ, compressed.Λhost .* ζ)) ≈
          original rtol = 10 * tolerance(T)

    # A diagonal core needs no rotation: U is kept exactly.
    s = B.to(rnd(rng, T, n))
    # every part on one device
    q1 = Quadratic{T}(n; D = B.to(ones(real(T), n)),
                      lowRank = LowRank(s, T(2), 3))
    @test Array(only(Quadratics._compress(q1, 100 * ε(T)).groups).U) ==
          reshape(Array(s), :, 1)
end

# =============================================================================
# Direct solve
# =============================================================================

DEBUGGING &&
@testset "direct solve against exact references: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(32)
    n = 8
    for s in STRUCTURES, trial in 1:2
        # A = 0 is tested below
        (s.diagonal || s.rank > 0) || continue
        # rank-deficient A: singular
        (!s.diagonal && s.rank < n) && continue
        q = B.to(randomQuadratic(rng, T, n; s...))
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))

        result = solve(q)
        @test B.name == "CPU" || result.x isa B.array
        @test result.x isa AbstractVector && length(result.x) == n
        @test relativeError(result.x, A \ rhs) <= 1e3 * condition * ε(T)
        @test result.residual <= 100 * ε(T)
        @test result.direction === nothing
        @test result.iterations <= 1 && result.products >= 1

        # Inertia: the exact count, and the status that follows from it.
        separated = minimum(abs, λexact) > 1e6 * ε(T) * normBound(q)
        if separated
            @test result.negativeCount == count(<(0), λexact)
            @test result.status ===
                  (result.negativeCount > 0 ? :notConcave : :converged)
        end

        # Fields of wall sources, as a block and as a vector.
        Wc = rnd(rng, T, n, 3)
        fields = solve(q, B.to(Wc))
        @test size(fields.x) == (n, 3)
        @test relativeError(fields.x, A \ big.(Wc)) <= 1e3 * condition * ε(T)
        @test fields.residual <= 100 * ε(T)
        @test fields.negativeCount == result.negativeCount
        single = solve(q, B.to(Wc[:, 2]))
        @test single.x isa AbstractVector
        @test relativeError(single.x, A \ big.(Wc[:, 2])) <=
              1e3 * condition * ε(T)
    end
    q = B.to(randomQuadratic(rng, T, n))
    @test_throws DimensionMismatch solve(q, B.to(rnd(rng, T, n + 1, 2)))
end

DEBUGGING &&
@testset "direct solve: λₖ → 0, the small set S: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    # Diagonal entries from exact zero to 1e-6 next to entries of order one: the
    # removable singularity of subsetSum.tex. A stays well conditioned because
    # the factored part couples the small coordinates.
    rng = Xoshiro(33)
    n = 10
    R = real(T)
    for tiny in (0, 1e-300, 1e-12, 1e-9, 1e-6)
        d = R.(1 .+ rand(rng, n))
        d[[2, 7]] .= R(tiny)
        M = rnd(rng, T, 3, 3)
        qc = Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                          lowRank = LowRank(rnd(rng, T, n, 3), rnd(rng, T, 3),
                                            Hermitian(M * M' + I)))
        q = B.to(qc)
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(λexact[end] / λexact[1])
        compressed = Quadratics._compress(q, 100 * ε(T))
        S = Quadratics._partition(compressed, 0,
                                  DirectSolve(T).smallDiagonal *
                                  compressed.dMax).S
        @test length(S) == (tiny <= sqrt(ε(T)) * 2 ? 2 : 0)

        result = solve(q)
        @test result.status === :converged && result.negativeCount == 0
        @test relativeError(result.x, A \ rhs) <= 100 * condition * ε(T)
        Wc = rnd(rng, T, n, 2)
        @test relativeError(solve(q, B.to(Wc)).x, A \ big.(Wc)) <=
              100 * condition * ε(T)
    end
end

DEBUGGING &&
@testset "direct solve: refinement and the small-diagonal threshold" begin
    # Eliminating a coordinate through dᵢ = 1e-12 amplifies rounding by ~1e12:
    # without the small set and without refinement the error shows, and the
    # reported residual shows it too; refinement or the small set removes it.
    n = 20
    d = ones(n)
    d[1] = 1e-12
    q = Quadratic(n; D = Diagonal(d), lowRank = LowRank(ones(n)))
    W = [ones(n) randn(Xoshiro(34), n)]
    reference = exactSystem(q)[1] \ big.(W)
    plain = solve(q, W;
                  method = DirectSolve(smallDiagonal = 0, refinementSteps = 0))
    @test relativeError(plain.x, reference) > 1e-9
    @test plain.residual > 1e-9
    refined = solve(q, W;
                    method = DirectSolve(smallDiagonal = 0,
                                         refinementSteps = 3))
    @test relativeError(refined.x, reference) <= 1e-14
    @test refined.iterations >= 1
    @test relativeError(solve(q, W).x, reference) <= 1e-14
    # smallDiagonal = Inf: every coordinate in the small system (dense bordered
    # solve).
    @test relativeError(solve(q, W;
                              method = DirectSolve(smallDiagonal = Inf)).x,
                        reference) <= 1e-14
    # Where elimination fails outright (d₁ = 1e-300, no small set), the
    # certificate says so rather than reporting a converged solve.
    d[1] = 1e-300
    q = Quadratic(n; D = Diagonal(d), lowRank = LowRank(ones(n)))
    broken = solve(q, W; method = DirectSolve(smallDiagonal = 0))
    @test broken.residual > 1e-3 || broken.status === :singular
    @test solve(q, W).residual <= 1e-15
end

@testset "direct methods: the small set's pivot test (smallPivot)" begin
    # d₁ = 1e-6 lies above the threshold √ε·d_max but is 1e-8 of what
    # eliminating coordinate 1 couples (a₁ = 101), and A is within 3e-11 of
    # singular along a direction through it: the elimination loses that
    # direction, and the refinement, by the same elimination, does not
    # restore it (in Float64 the solve's error is about 60%, and the count
    # and λ_min move with it). With the pivot test coordinate 1 stays in
    # the bordered system, and the solve, the counts and λ_min are accurate
    # to the conditioning; at 0 the test is off, bit for bit.
    δ, w = 1e-6, 100.0
    d₃ = (1 + w) / ((δ + w) * (1 + w) - w^2) * (1 + 1e-10)
    q = Quadratic(3; D = Diagonal([δ, 1.0, d₃]),
                  lowRank = [LowRank(reshape([1.0, -1.0, 0.0], 3, 1), [0.0],
                                     fill(w, 1, 1)),
                             LowRank([1.0 0.0; 0.0 0.0; 0.0 1.0], [0.0, 0.0],
                                     [0.0 -1.0; -1.0 0.0])])
    A = exactSystem(q)[1]
    λ = Float64(first(hermitianEigenvalues(JuliaBackend(), A)))
    normA = Float64(last(hermitianEigenvalues(JuliaBackend(), A)))
    W = [1.0 0.3; -0.5 1.0; 0.7 -0.2]
    @test solve(q, W; method = DirectSolve(; smallPivot = 0)).x ==
          solve(q, W).x
    for τ in (1e-4, 1e-3, 1e-2)
        result = solve(q, W; method = DirectSolve(; smallPivot = τ))
        @test result.status === :converged && result.negativeCount == 0
        for k in 1:2
            x = big.(result.x[:, k])
            @test Float64(norm(A * x - big.(W[:, k])) / (normA * norm(x))) <=
                  10 * eps()
        end
        check = definiteCheck(q; method = DirectEigen(; smallPivot = τ))
        @test abs(check.λ - λ) <= 100 * eps() * normA
        @test definiteCheck(q; method = InertiaCount(; smallPivot = τ)
                            ).status === :definite
    end
    @test DirectSolve().smallPivot == 0
    @test DirectSolve(; smallPivot = 1e-3).smallPivot == 1e-3
    @test_throws ArgumentError DirectSolve(; smallPivot = -1)
end

DEBUGGING &&
@testset "direct solve: subset sum, level zero ($(B.name))" for
        B in REAL_BACKENDS
    # The closed form of subsetSum.tex: x⊛ = ½ + (v − h)/(1 + v_λ)·[λ]⁻¹s and
    # D = a_λ/4 − (v − h)²/(1 + v_λ), evaluated in BigFloat.
    rng = Xoshiro(35)
    n = 40
    for κ in (0.25, 1.0), trial in 1:3
        s = Float64.(rand(rng, 1:2^round(Int, κ * n), n))
        # off the partition, so D ≠ a_λ/4
        v = floor(sum(s) / 2) + trial
        λ = exp10.(rand(rng, -3:0.5:3)) .* (0.5 .+ rand(rng, n))
        q = B.to(subsetSumLagrangian(s, v, λ))
        result = solve(q)
        @test result.status === :converged && result.negativeCount == 0
        sb, λb, vb = big.(s), big.(λ), big(v)
        h = sum(sb) / 2
        vλ = sum(sb .^ 2 ./ λb)
        xClosed = (vb - h) / (1 + vλ) .* sb ./ λb .+ big(1) / 2
        x = Array(result.x)
        @test maximum(abs.(big.(x) .- xClosed) ./ (abs.(xClosed) .+ 1)) <=
              10 * eps()
        # The dual value. Evaluating q at a point stored in Float64 costs
        # (sᵀδx)² with |δxᵢ| ≲ ε|xᵢ|, which at κ = 1 is far above ε·D; the
        # bound says so explicitly.
        dual = sum(λb) / 4 - (vb - h)^2 / (1 + vλ)
        δζ = 4 * eps() * (sum(abs.(s .* x)) + abs(v))
        ζ = Float64((h - vb) / (1 + vλ))
        @test abs(evaluate(q, result.x) - dual) <=
              2 * abs(ζ) * δζ + δζ^2 + 1e-13 * (abs(dual) + sum(λ))
    end

    # The negative branch: s = (10, 1), v = 5, λ = (−80, 8) is positive definite
    # with one negative multiplier and certifies D = −16 = P_Σ.
    q = B.to(subsetSumLagrangian([10.0, 1.0], 5.0, [-80.0, 8.0]))
    result = solve(q)
    @test result.status === :converged && result.negativeCount == 0
    @test Array(result.x) ≈ [0.0, 1.0] atol = 1e-15
    @test evaluate(q, result.x) ≈ -16 rtol = 1e-15

    # λₖ = 0 exactly with the others positive: inside the feasible domain, and
    # x⊛ is the limit (½ + (v − h)/sₖ at k, ½ elsewhere).
    s, v = [3.0, 5.0, 7.0, 11.0], 9.0
    q = B.to(subsetSumLagrangian(s, v, [0.0, 2.0, 1.0, 4.0]))
    result = solve(q)
    @test result.status === :converged && result.negativeCount == 0
    @test Array(result.x) ≈
          [0.5 + (v - sum(s) / 2) / s[1], 0.5, 0.5, 0.5] rtol = 1e-15
    @test evaluate(q, result.x) ≈ 7 / 4 rtol = 1e-15                # a_λ/4
end

@testset "direct solve: a long stiff column whose offset cancels its \
          measurement" begin
    # Level zero of subset sum on 300 000 rows, weights of 40 bits: x is one
    # half to its last place, sᵀx and v agree to their last digits, and the
    # solution's error is that of the one sum sᵀx over all the rows. In
    # pieces of rows, their sums added in pairs, it is right to its last
    # places; as one inner product of the host's it was not from 2¹⁸ rows
    # (54 ε here before a refinement in BigFloat over the rows; developer
    # notes §6, "A measurement in pieces").
    rng = Xoshiro(1)
    n = 300_000
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    λ = 0.5 .+ rand(rng, n)
    q = subsetSumLagrangian(s, v, λ)
    xClosed = setprecision(BigFloat, 256) do
        sb, λb = big.(s), big.(λ)
        (big(v) - sum(sb) / 2) / (1 + sum(sb .^ 2 ./ λb)) .* sb ./ λb .+
            big(1) / 2
    end
    for method in (DirectSolve(refinementSteps = 0), DirectSolve())
        result = solve(q; method)
        @test result.status === :converged
        @test !haskey(result.details, :refinement)
        @test norm(big.(result.x) .- xClosed) / norm(xClosed) <= 4 * eps()
    end
    # A complex group on the coordinates of a mixed quadratic's block is
    # measured the same way: its sum over 300 000 coordinates to rounding,
    # which one inner product missed by 20 ε.
    rng = Xoshiro(3)
    s, φ = Float64.(rand(rng, 1:2^40, n)), 2π .* rand(rng, n)
    u, z = s .* cis.(φ), rand(rng, n) .* cis.(φ)
    group = LowRank(reshape(u, n, 1), [0.0im], fill(1.0, 1, 1);
                    support = [2])
    mixed = Quadratic(2 + 2n; D = ones(2 + 2n), lowRank = group,
                      blockSizes = [2, n], fields = [:real, :complex])
    measured = Quadratics._measure(
        mixed.layout, mixed.lowRank[1],
        Quadratics.realified(mixed, vcat(zeros(2), z)))[1]
    exact = setprecision(BigFloat, 256) do
        sum(conj.(Complex{BigFloat}.(u)) .* Complex{BigFloat}.(z))
    end
    @test abs(measured - exact) <= 2 * eps() * abs(exact)
    # The pieces: at most 4096 rows each, the runs' rows in their order; one
    # piece of them all for a shorter group, and on a device.
    pieces = Quadratics._measuredPieces(
        zeros(10_000, 1), [(1:3000, 11:3010), (3001:10_000, 4001:11_000)])
    @test pieces == [[(1:3000, 11:3010), (3001:4096, 4001:5096)],
                     [(4097:8192, 5097:9192)], [(8193:10_000, 9193:11_000)]]
    short = [(1:4096, 5:4100)]
    @test Quadratics._measuredPieces(zeros(4096, 2), short) == [short]
    long = [(1:10_000, 1:10_000)]
    @test Quadratics._measuredPieces(JLArray(zeros(10_000, 1)), long) ==
          [long]
    @test Quadratics._addedInPairs(i -> [i, 1], 1:11) == [66, 11]
end

@testset "a method with some of its options replaced (withFields)" begin
    # The named options replaced, every other one kept, on every method;
    # the constructor's checks; and a parametric method's type following
    # its new field.
    cg = ConjugateGradient(; maxIterations = 500)
    loose = Quadratics.withFields(cg; tolerance = 1e-6)
    @test loose.tolerance == 1e-6 && loose.maxIterations == 500
    @test all(getfield(loose, f) == getfield(cg, f)
              for f in fieldnames(ConjugateGradient) if f !== :tolerance)
    split = Quadratics.SplitLanczos()
    carried = Quadratics.CarriedSplit(split, nothing, 1.0, 0.0, 0.5, 0.02)
    for method in (DirectSolve(), cg, DirectEigen(), PreconditionedLanczos(),
                   split, InertiaCount(), Quadratics.TwoPathDavidson(),
                   Quadratics.CertifiedDavidson(),
                   Quadratics.ShiftInvertDavidson(),
                   Quadratics.WallComplement(), carried)
        copy = Quadratics.withFields(method)
        @test typeof(copy) === typeof(method)
        @test all(isequal(getfield(copy, f), getfield(method, f))
                  for f in fieldnames(typeof(method)))
    end
    moved = Quadratics.withFields(carried; Q = zeros(3, 1))
    @test moved isa Quadratics.CarriedSplit && moved.Q == zeros(3, 1)
    @test_throws ArgumentError Quadratics.withFields(cg; tolerence = 1e-6)
    @test_throws ArgumentError Quadratics.withFields(cg; tolerance = -1.0)
end

DEBUGGING &&
@testset "direct solve: status and edge cases" begin
    # A = 0: singular, and the solve reports it instead of throwing.
    result = solve(Quadratic(3; b = [1.0, 2.0, 3.0]))
    @test result.status === :singular &&
          all(isnan, result.x) &&
          result.residual == Inf
    # A rank-deficient factored part without a diagonal is singular too.
    @test solve(Quadratic(4; b = ones(4),
                          lowRank = LowRank(randn(Xoshiro(36), 4, 2),
                                            [1.0 0; 0 1]))).status === :singular
    # n = 1, positive and negative.
    @test solve(Quadratic(1; b = [2.0], D = [4.0])).x ≈ [0.5]
    @test solve(Quadratic(1; b = [2.0], D = [-4.0])).status === :notConcave
    # A diagonal-only quadratic needs no small system.
    q = Quadratic(4; b = [1.0, 2, 3, 4], D = [1.0, 2, -4, 8])
    result = solve(q)
    @test result.x ≈ [1.0, 1, -0.75, 0.5] &&
          result.negativeCount == 1 &&
          result.status === :notConcave
    # Singular to the tolerance: an eigenvalue within singularTolerance·max|dᵢ|
    # of zero.
    q = Quadratic(3; b = ones(3), D = [1.0, 1.0, 1e-17],
                  lowRank = LowRank([1.0, 1.0, 0.0]))
    @test solve(q).status === :singular
    @test solve(q; method = DirectSolve(singularTolerance = 0)).status ===
          :converged
end

@testset "solve(q, W) without a column has none to state \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(45)
    q = B.to(Quadratic{T}(8; b = rnd(rng, T, 8), D = 1 .+ rand(rng, 8),
                          blockSizes = [4, 4],
                          lowRank = LowRank(rnd(rng, T, 8, 2), ones(T, 2),
                                            T[2 0; 0 3])))
    for method in (DirectSolve(T), ConjugateGradient(T)),
        wall in (nothing, B.to(rnd(rng, T, 8, 1)))

        result = solve(q, B.to(zeros(T, 8, 0)); method, wall)
        @test result.status === :converged && iszero(result.residual)
        @test size(result.x) == (8, 0) && eltype(result.x) === T
    end
end

# =============================================================================
# Direct eigenvalue method
# =============================================================================

DEBUGGING &&
@testset "direct definiteCheck against exact references: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(40)
    n = 8
    # A alone, as for applyA!: as many instances, on half the structures.
    for s in filter(s -> !s.linear, STRUCTURES), trial in 1:4
        (s.diagonal || s.rank > 0) || continue
        q = B.to(randomQuadratic(rng, T, n; s...))
        values, vectors = exactEigen(q)
        result = definiteCheck(q)
        @test result.status === :converged
        @test result.λ isa real(T)
        @test B.name == "CPU" || result.w isa B.array
        @test abs(result.λ - values[1]) <= 1e3 * ε(T) * normBound(q)
        @test within(norm(Array(result.w)), 1) rtol = 10 * ε(T)
        @test result.residual <= 1e3 * ε(T)
        if minimum(abs, values) > 1e6 * ε(T) * normBound(q)
            @test result.negativeCount == count(<(0), values)
        end
        # The eigenvector, where the eigenvalue is well separated.
        if values[2] - values[1] > 1e-3 * normBound(q)
            @test abs(dot(big.(Array(result.w)), vectors[:, 1])) ≈ 1 rtol =
                1e3 * ε(T) * normBound(q) / Float64(values[2] - values[1])
        end
    end
end

@testset "direct methods: counts certified where the bordered systems' \
          signs lie below their rounding" begin
    # Squares of differences at weight 10¹⁰ beside a diagonal whose mean, the
    # soft mode's value, is a few 10⁻⁷ (level two's stress test in small):
    # on the dense path the bordered systems have eigenvalues near 10⁻¹⁷ of
    # their norm, whose signs the working precision's factorization got
    # wrong, so that the bracket missed λ_min by about its own size: the
    # first two were certified inside the wall, the third outside it. Their
    # counts are certified now (developer notes §6, "Certified counts"): on
    # the dense path, where the working precision's certificate fails on
    # these bordered systems of order 3 to 6, by B formed again from its
    # pieces in Twice64 ("B formed again"), so that both paths decide
    # λ_min's sign; up to a Lagrangian's label.
    difference(n, i) = [j == i ? 1.0 : j == i + 1 ? -1.0 : 0.0 for j in 1:n]
    stiff(d) = Quadratic(length(d); D = Diagonal(d), lowRank = [
        LowRank(difference(length(d), i), 0, 1e10) for i in 1:length(d)-1])
    for d in ([1.75, -0.826, -0.9240006000000001],
              [0.731, -1.991, 1.666, -0.4060001999999997],
              [-1.39, 0.867, -0.477, 0.972, 1.546, -1.5179997000000003])
        q = stiff(d)
        A = setprecision(BigFloat, 256) do
            applyA(q, Matrix{BigFloat}(I, q.n, q.n))
        end
        λmin = minimum(hermitianEigenvalues(JuliaBackend(), (A + A') / 2))
        label = λmin > 0 ? :verified : :violated
        for (dense, method) in ((true, DirectEigen(Float64;
                                                   smallDiagonal = Inf)),
                                (false, DirectEigen(Float64)))
            check = definiteCheck(q; method)
            @test check.bracket[1] <= λmin <= check.bracket[2]
            @test Quadratics._definitenessLabel(check) === label
            # The bisection's last shifts lie within the rounding of λ_min
            # on both paths, and their bordered systems were formed again.
            @test check.reformations > 0
        end
        for (dense, path) in ((true, (; smallDiagonal = Inf)), (false, (;)))
            count = definiteCheck(q; method = InertiaCount(Float64; path...))
            @test count.status === (λmin > 0 ? :definite : :notConcave)
            result = solve(q; method = DirectSolve(Float64; path...))
            @test (result.status, result.negativeCount) ==
                  (λmin > 0 ? (:converged, 0) : (:notConcave, 1))
            # The counts about zero need nothing formed again: on the
            # dense path, where the working precision's certificate fails
            # on the system's own matrix, the count with the small set
            # emptied goes first, the small set holding at least as many
            # coordinates as there are columns, and is certain ("The count
            # where the diagonal is flat").
            @test count.reformations == 0 && result.reformations == 0
        end
    end
    # Up the chain: a Lagrangian whose slot is the first, its diagonal a
    # family's, labels the slot by λ_min's sign (−2.0 × 10⁻⁷).
    d = [1.75, -0.826, -0.9240006000000001]
    objective = Quadratic(3; lowRank = [LowRank(difference(3, i), 0, 1e10)
                                        for i in 1:2])
    family = DiagonalFamily(zeros(3), zeros(3), d; label = :equality)
    for path in ((; smallDiagonal = Inf), (;))
        L = Lagrangian(objective, [family]; multipliers = [1.0],
                       eigenMethod = DirectEigen(Float64; path...))
        assemble!(L, 1)
        identity = Matrix(1.0I, 3, 3)
        @test applyA(quadratic(L, 1), identity) ≈ applyA(stiff(d), identity)
        definiteCheck!(L, 1)
        @test definiteness(L, 1) === :violated
    end
end

DEBUGGING &&
@testset "direct methods: the count where the diagonal is flat: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # D + UCUᴴ of 24 and of 96 rows with a diagonal that is flat, or a
    # cluster of a relative width down to 10⁻¹⁵, two columns and
    # C = Diag(±2ᵏ): within √ε·d_max of the diagonal every row is in the
    # bordered system's small set, a matrix of the order of the rows whose
    # n − 2 eigenvalues at d − σ lie under a dense factorization's backward
    # error. The count is taken with the small set emptied first there,
    # whatever the rows, since the small set holds more coordinates than
    # there are columns (developer notes §6, "The count where the diagonal
    # is flat"): at shifts on the flat value, one
    # and two roundings beside it, and below, inside and above a cluster,
    # it is certain, and the exact count of the quadratic as stored (in
    # rational arithmetic: the rows with dᵢ ≠ σ leave the arrow
    # [D − σ U; Uᴴ −C⁻¹] through the diagonal, the rest is counted exactly,
    # and C's positive eigenvalues come off, by Haynsworth's formula),
    # taken alone and read off a system built for solving. In the working
    # precision's own numbers: the diagonal, the columns and the shifts are
    # Float64's in every type.
    Q = Rational{BigInt}
    exact(x) = x isa Complex ? complex(Q(Float64(real(x))),
                                       Q(Float64(imag(x)))) : Q(Float64(x))
    # The inertia of a Hermitian matrix of rationals, exactly: a nonzero
    # diagonal entry as the pivot where there is one, else a 2 × 2 pivot on
    # an entry off the diagonal, which has one eigenvalue of each sign.
    function exactInertia(A::Matrix)
        A, rows, plus, minus = copy(A), collect(axes(A, 1)), 0, 0
        while !isempty(rows)
            k = findfirst(i -> !iszero(A[i, i]), rows)
            if k !== nothing
                i = rows[k]
                a = real(A[i, i])
                a > 0 ? (plus += 1) : (minus += 1)
                deleteat!(rows, k)
                for r in rows, c in rows
                    A[r, c] -= A[r, i] * A[i, c] / a
                end
                continue
            end
            pairs = [(rows[x], rows[y]) for x in eachindex(rows)
                     for y in x+1:length(rows)
                     if !iszero(A[rows[x], rows[y]])]
            isempty(pairs) && break
            i, j = first(pairs)
            plus, minus, b = plus + 1, minus + 1, A[i, j]
            rows = setdiff(rows, [i, j])
            for r in rows, c in rows
                A[r, c] -= A[r, i] * A[j, c] / conj(b) + A[r, j] * A[i, c] / b
            end
        end
        return plus, minus, size(A, 1) - plus - minus
    end
    function exactBelow(d, U, c, σ)
        δ, Ue = exact.(d) .- exact(σ), exact.(U)
        core = Matrix{eltype(Ue)}(Diagonal(-1 .// exact.(c)))
        kept = findall(iszero, δ)
        for i in setdiff(eachindex(δ), kept)
            core .-= (conj.(Ue[i, :]) * transpose(Ue[i, :])) ./ δ[i]
        end
        m₀, p = length(kept), length(c)
        arrow = zeros(eltype(Ue), m₀ + p, m₀ + p)
        arrow[1:m₀, m₀+1:end] .= Ue[kept, :]
        arrow[m₀+1:end, 1:m₀] .= Ue[kept, :]'
        arrow[m₀+1:end, m₀+1:end] .= core
        return count(<(0), δ) + exactInertia(arrow)[2] - count(>(0), c)
    end
    rng = Xoshiro(47)
    machine = T <: Complex ? ComplexF64 : Float64
    for n in (96, 24), width in (0.0, 1e-15, 1e-9, 1e-3),
        signs in ((1, 1), (1, -1), (-1, -1))

        d = 0.2 .* (1 .+ width .* rand(rng, n))
        U = [ones(machine, n) randn(rng, machine, n)]
        c = [signs[k] * 2.0^rand(rng, -1:1) for k in 1:2]
        q = B.to(Quadratic{T}(n; D = Diagonal(real(T).(d)),
                              lowRank = [LowRank{T}(T.(U), zeros(T, 2),
                                                    Matrix{T}(Diagonal(c)))]))
        lo, hi = extrema(d)
        shifts = width == 0 ?
                 [lo + k * eps(lo) for k in (-4096, -2, -1, 0, 1, 2, 4096)] :
                 [lo + place * (hi - lo) for place in (-0.5, 0.3, 0.7, 1.5)]
        for σ in shifts
            reference = exactBelow(d, U, c, σ)
            method = InertiaCount(real(T))
            systems = Quadratics._ShiftedSystems(q, method, Workspace())
            alone = Quadratics._countBelowAt(systems, σ)
            solving = Quadratics._inertiaCount(
                Quadratics._structureAt(systems, σ))
            for found in (alone, solving)
                @test found.low <= reference <= found.high
                # Certain, but inside a cluster 10⁻¹⁵ wide, where
                # eliminated entries of both signs a rounding from the shift
                # cancel in the core: open there, and never wrong.
                (width == 1e-15 && lo < σ < hi) ||
                    @test Quadratics._isCertain(found)
                Quadratics._isCertain(found) &&
                    @test found.value == reference
            end
        end
        # Up the chain: where C is positive the least eigenvalue is the flat
        # value itself, n − 2 fold, and the check's bracket holds it.
        if width == 0 && signs == (1, 1)
            check = definiteCheck(q; method = DirectEigen(real(T)))
            @test check.status === :converged
            @test check.bracket[1] <= lo <= check.bracket[2]
            @test definiteCheck(q; method = InertiaCount(real(T))).status ===
                  :definite
        end
    end
    # A cluster smaller than the columns: three rows 10⁻¹³ of their value
    # apart beside five columns, the other rows far off. The system's own
    # matrix goes first there, with the three small pivots as they are, and
    # the counts are certain and exact inside the cluster and beside it.
    n, p = 96, 5
    d = 0.3 .+ rand(rng, n)
    cluster = [7, 40, 81]
    d[cluster] .= 0.2 .* (1 .+ 1e-13 .* rand(rng, 3))
    U = [ones(machine, n) randn(rng, machine, n, p - 1)]
    c = [(-1.0)^k * 2.0^rand(rng, -1:1) for k in 1:p]
    q = B.to(Quadratic{T}(n; D = Diagonal(real(T).(d)),
                          lowRank = [LowRank{T}(T.(U), zeros(T, p),
                                                Matrix{T}(Diagonal(c)))]))
    lo, hi = extrema(d[cluster])
    for σ in (lo - 0.5 * (hi - lo), lo + 0.3 * (hi - lo),
              lo + 0.7 * (hi - lo), hi + 0.5 * (hi - lo), lo * (1 - 1e-9),
              lo * (1 + 1e-9))
        reference = exactBelow(d, U, c, σ)
        systems = Quadratics._ShiftedSystems(q, InertiaCount(real(T)),
                                             Workspace())
        for found in (Quadratics._countBelowAt(systems, σ),
                      Quadratics._inertiaCount(
                          Quadratics._structureAt(systems, σ)))
            @test Quadratics._isCertain(found) && found.value == reference
        end
    end
    # The order of the two matrices (`_countInOrder`), on that structure of
    # five columns: one matrix where the small set is empty; the emptied
    # one first from five coordinates up, and the system's own where it is
    # open; the system's own first below five, and the emptied one where it
    # is open, or the first's bounds where both are.
    compressed = Quadratics._structureAt(
        Quadratics._ShiftedSystems(q, InertiaCount(real(T)), Workspace()),
        lo).compressed
    @test length(compressed.Λhost) == p
    certain, unsure = Quadratics._Count(3), Quadratics._Count(3, 2, 4, 0)
    other = Quadratics._Count(4)
    function inOrder(m, own, emptied)
        calls = Symbol[]
        found = Quadratics._countInOrder(
            compressed, m, () -> (push!(calls, :own); own),
            () -> (push!(calls, :emptied); emptied))
        return found, calls
    end
    @test inOrder(0, certain, other) == (certain, [:own])
    @test inOrder(0, unsure, other) == (unsure, [:own])
    @test inOrder(p, certain, other) == (other, [:emptied])
    @test inOrder(p + 60, unsure, nothing) == (unsure, [:emptied, :own])
    @test inOrder(p - 1, certain, other) == (certain, [:own])
    @test inOrder(1, unsure, other) == (other, [:own, :emptied])
    @test inOrder(p - 1, unsure, nothing) == (unsure, [:own, :emptied])
    # The rank that the count on the flat value rests on (`_fullColumnRank`):
    # certain for columns that are independent, and refused for a column of
    # zeros, for columns dependent to rounding and for fewer rows than
    # columns.
    host = T <: Complex ? Complex{real(T)} : T
    full = host.([ones(machine, 70) randn(rng, machine, 70)])
    @test Quadratics._fullColumnRank(full)
    @test Quadratics._fullColumnRank(zeros(host, 70, 0))
    @test !Quadratics._fullColumnRank(hcat(full, zeros(host, 70)))
    @test !Quadratics._fullColumnRank(hcat(full, full[:, 1] .+ full[:, 2]))
    @test !Quadratics._fullColumnRank(full[1:1, :])
    # Without a diagonal every row lies on the flat value, zero: a solve
    # of UCUᴴ, which is singular with fewer columns than rows, reports the
    # count of C's negative eigenvalues where the columns are independent
    # (by their rank, with the small set emptied; the bordered matrix's
    # own count is open there, its zeros under its factorization's
    # rounding), and a count that is that one or none where a column
    # repeats another.
    for (signs, columns) in (((1, -1), 2), ((-1, -1), 2), ((1, -1, -1), 3))
        U = host.(randn(rng, machine, 12, columns))
        core = Matrix{T}(Diagonal(collect(T, signs)))
        q = B.to(Quadratic{T}(12; lowRank = [LowRank{T}(T.(U),
                                                       zeros(T, columns),
                                                       core)]))
        result = solve(q)
        @test result.status === :singular
        @test result.negativeCount == count(<(0), signs)
        twice = B.to(Quadratic{T}(
            12; lowRank = [LowRank{T}(T.(hcat(U, U[:, 1])),
                                      zeros(T, columns + 1),
                                      Matrix{T}(Diagonal(collect(
                                          T, (signs..., signs[1])))))]))
        @test solve(twice).negativeCount in (nothing, count(<(0), signs))
    end
end

DEBUGGING &&
@testset "direct methods: a count beside an eigenvalue is the count of \
          the structure held: $(B.name), $T" for B in BACKENDS,
                                                 T in B.eltypes
    # A count is certified for the compressed structure that the direct
    # methods hold, d, U₊ and Λ as stored (developer notes §6, "What a
    # certificate covers"): with an eigenvalue beside the shift it is that
    # structure's exact count, whatever the quadratic as given has, and the
    # given quadratic's too from a few roundings of the shifted diagonal's
    # scale. Four families of two columns on 24 rows, their weights over
    # ten decades and of either sign, in one group; an eigenvalue of the
    # quadratic as given placed δ·max d from zero on either side, δ from
    # √ε down to ε. The references are eigenvalues in BigFloat of the
    # quadratic as given and of the structure, each from its stored
    # numbers.
    rng = Xoshiro(533)
    RealT = real(T)
    n, r, families = 24, 2, 4
    negatives(M) = count(<(0), first(hermitianEigen(JuliaBackend(), M)))
    # The structure as the solve compresses it, on the solve's own device
    # and in its own precision; its matrix and the count above that (a
    # BigFloat's operations round to the precision in force).
    function structureCount(q)
        form = Quadratics._solvedForm(q)
        c = Quadratics._compress(
            form, 100 * eps(RealT);
            pairs = blockPlan(form; path = :whole).pairs)
        return exactly(T) do
            M = Matrix(Diagonal(big.(Array(c.d)))) .+ zero(big(T))
            for g in c.groups
                rows = Quadratics._globalRows(c.layout, g.support)
                U = big.(Array(g.U))
                M[rows, rows] .+= U * Diagonal(big.(c.Λhost[g.columns])) * U'
            end
            negatives((M .+ M') ./ 2)
        end
    end
    structures = given = 0
    for trial in 1:4
        d = 1 .+ rand(rng, n)
        U = Matrix(qr(rnd(rng, T, n, r * families)).Q)[:, 1:r*families]
        C = zeros(T, r * families, r * families)
        for f in 1:families
            G = rnd(rng, T, r, r)
            weight = (f > 1 && rand(rng) < 0.5 ? -1 : 1) * 10.0^(10 * rand(rng))
            block = (f-1)*r+1:f*r
            C[block, block] .= weight .* (G * G' ./ 3 + I)
        end
        C[1:r, 1:r] .*= -1                    # one negative family at least
        C = (C + C') / 2
        b, β = rnd(rng, T, n), rnd(rng, T, r * families)
        q = Quadratic{T}(n; b, D = d, lowRank = LowRank{T}(U, β, C))
        λ = exactly(T) do
            values = first(exactEigen(q))
            below = filter(<(minimum(d) - 0.1), values)
            below[argmin(abs.(below))]
        end
        for δ in (sqrt(eps(RealT)), 1e3 * eps(RealT), 30 * eps(RealT),
                  eps(RealT)), side in (-1, 1)
            σ = RealT(λ + side * δ * maximum(d))
            qσ = B.to(Quadratic{T}(n; b, D = d .- σ,
                                   lowRank = LowRank{T}(U, β, C)))
            result = solve(qσ)
            result.negativeCount === nothing && continue
            @test result.negativeCount == structureCount(qσ)
            structures += 1
            gap = δ * maximum(d) / maximum(abs, d .- σ)
            gap >= 64 * eps(RealT) || continue
            @test result.negativeCount ==
                  exactly(() -> negatives(exactSystem(qσ)[1]), T)
            given += 1
        end
    end
    # Counts came back, and some stood for the quadratic as given.
    @test structures >= 24 && given >= 4
end

DEBUGGING &&
@testset "direct methods with the wall's span: the counts' reformations \
          reported" begin
    # Two chains of squared differences at weight 10¹⁰, each with a soft
    # mode near 10⁻⁷ (the instances above, side by side), moved down by the
    # upper mode's value, so that it lies on zero to a rounding, and the
    # span the lower one's vector: the complement keeps the mode on zero,
    # whose counts at zero neither matrix certifies in the working
    # precision, the system's own or the one with the small set emptied,
    # so that they are formed again in the extended one (developer notes
    # §6, "B formed again"), on the dense path and on the default one. The
    # check, the count and the solve with the span report those, as the
    # plain ones do (until 2026-12-21 a check with the span reported none).
    ds = ([1.75, -0.826, -0.9240006000000001],
          [0.731, -1.991, 1.666, -0.4060001999999997])
    n = sum(length, ds)
    groups, offset = LowRank[], 0
    for d in ds
        for i in 1:length(d)-1
            u = zeros(n)
            u[offset+i], u[offset+i+1] = 1.0, -1.0
            push!(groups, LowRank(u, 0, 1e10))
        end
        offset += length(d)
    end
    exactEigen(q) = setprecision(BigFloat, 256) do
        A = applyA(q, Matrix{BigFloat}(I, n, n))
        hermitianEigen(JuliaBackend(), (A + A') / 2)
    end
    values, vectors = exactEigen(Quadratic(n; D = Diagonal(vcat(ds...)),
                                           lowRank = groups))
    q = Quadratic(n; D = Diagonal(vcat(ds...) .- Float64(values[2])),
                  lowRank = groups)
    λmin = exactEigen(q)[1][1]
    wall = reshape(Float64.(vectors[:, 1]), :, 1)
    for path in ((; smallDiagonal = Inf), (;))
        check = definiteCheck(q; method = DirectEigen(Float64; path...), wall)
        @test check.bracket[1] <= λmin <= check.bracket[2] &&
              check.reformations > 0
        count = definiteCheck(q; wall, method = InertiaCount(
            Float64; singularTolerance = 0, path...))
        result = solve(q; method = DirectSolve(Float64; path...), wall)
        @test result.status === :notConcave && count.reformations > 0 &&
              result.reformations > 0
    end
end

@testset "the wall's structure at a shift where the border is singular: \
          no solve, by blocks as on the whole path" begin
    # A = I + Σₖ e₁⁽ᵏ⁾e₁⁽ᵏ⁾ᵀ + vvᵀ on four blocks of four, a group on the
    # first coordinate of each block and v = Σₖ e₂⁽ᵏ⁾ over all four, the
    # block plan's border. On the span of the e₂⁽ᵏ⁾, A = I + 11ᵀ, with the
    # eigenvalue 5 along v: at ν = 5 the border's 1 × 1 matrix is exactly
    # zero (every term a power of two), and every chunk is regular there.
    # The held quadratic's structure at that shift gives its count and no
    # solve, by the block plan's composition as by the whole quadratic's
    # bordered system; until 2026-12-22 the composition's solve threw
    # there (found in the consolidation's read, the plan's W22).
    n = 16
    unit(i) = (e = zeros(n, 1); e[i] = 1; e)
    groups = [LowRank(unit(4k - 3)[4k-3:4k, :], [0.0], ones(1, 1);
                      support = [k]) for k in 1:4]
    push!(groups, LowRank(sum(unit(4k - 2) for k in 1:4), [0.0], ones(1, 1)))
    q = Quadratic(n; D = ones(n), lowRank = groups, blockSizes = fill(4, 4))
    A = Matrix(applyA(q, Matrix(1.0I, n, n)))
    rhs = reshape(collect(1.0:n), n, 1)
    method = InertiaCount(Float64)
    for path in (:blocks, :whole)
        shifts = Quadratics._wallShifts(nothing, q, method, Workspace(),
                                        blockPlan(q; path))
        @test (shifts.chunked !== nothing) == (path === :blocks)
        count, solve = Quadratics._wallShifted(shifts, 5.0, true)
        @test solve(rhs) === nothing
        count, solve = Quadratics._wallShifted(shifts, 4.5, true)
        X = solve(rhs)
        @test norm(A * X .- 4.5 .* X .- rhs) <= 100 * eps() * norm(rhs)
    end
end

DEBUGGING &&
@testset "the span's counts by inertia: the extended type of $T" for T in
        (Float32, Float64, BigFloat, ComplexF32, ComplexF64,
         Complex{BigFloat})
    # The number of S̃'s eigenvalues below a threshold, which is all that a
    # count beside the wall reads of them, by the inertia of S̃ less the
    # threshold, beside the eigenvalues' own count: at thresholds 64
    # roundings of ‖S̃‖ to either side of every eigenvalue, on matrices of
    # eigenvalues of both signs, of one scale and graded over twelve orders
    # of magnitude, in the extended type that a count's S̃ has and at its
    # precision. BigFloat's extended type is itself at twice the precision
    # in force (`_extended`), so that S̃, its eigenvalues and the thresholds
    # are made there, as a count's parts are, and the counts are asked for
    # outside, as a count asks: at the working precision the difference
    # S̃ − tI would lose the thresholds' offsets.
    RealT = real(T)
    RX = Quadratics._extendedType(RealT)
    X = T <: Complex ? Complex{RX} : RX
    rng = Xoshiro(41)
    for K in (1, 2, 5, 12), graded in (false, true)
        S, λ, thresholds = Quadratics._extended(RealT) do
            Q = X.(Matrix(qr(randn(rng, T <: Complex ? ComplexF64 : Float64,
                                     K, K)).Q))
            values = graded ? [(-1)^k * exp10(-k) for k in 1:K] :
                              randn(rng, K)
            S = hermitianPart(Q * Diagonal(RX.(values)) * Q')
            λ = hermitianEigenvalues(JuliaBackend(), S)
            scale = maximum(abs, λ)
            S, λ, [[θ + s * eps(RX) * scale for θ in λ for s in (-64, 64)];
                   2 * scale; -2 * scale]
        end
        for t in thresholds
            @test Quadratics._spanBelow(S, t, RealT) == count(<(t), λ)
        end
    end
    @test Quadratics._spanBelow(zeros(X, 0, 0), 0, RealT) == 0
end

DEBUGGING &&
@testset "a count's readings from below: $T" for T in (Float64, ComplexF64)
    # The two readings that a search takes of a count (`_wallReadings`): the
    # quotient μ + θ₁/‖Ṽu₁‖² of S̃'s least eigenpair and the reach
    # e/‖Ṽu₀‖² of its eigenvalue nearest zero, from the eigenvectors of S̃
    # rounded to the working precision with a step of inverse iteration in
    # S̃'s type, and from the rotations where those pairs do not stand
    # (developer notes §6, "The readings from below"). Beside the readings
    # of S̃'s eigenpairs in BigFloat, on S̃ = G W Λ Wᴴ G and Ṽ = Q G in the
    # extended type: W unitary, Q of orthonormal columns, G a grading of g
    # orders of magnitude, and Λ with its least eigenvalue at −1, the next
    # at −1 + 10⁻ᶜ where a cluster is asked, one at 10⁻³ and the rest of
    # size 0.1 to 2 with either sign. At μ = 0, where nothing of the
    # quotient hides behind the shift.
    RX = Quadratics._extendedType(Float64)
    X = T <: Complex ? Complex{RX} : RX
    rng = Xoshiro(43)
    unitary(n, k) = X.(Matrix(qr(randn(rng, T, n, k)).Q)[:, 1:k])
    function made(K, grading, cluster)
        Λ = [(rand(rng, Bool) ? 1 : -1) * (0.1 + 1.9 * rand(rng)) for _ in 1:K]
        Λ[1] = -1.0
        K > 1 && (Λ[2] = cluster === nothing ? 1e-3 : -1 + exp10(-cluster))
        K > 2 && cluster !== nothing && (Λ[3] = 1e-3)
        G = Diagonal(RX[exp10(-big(grading) * (k - 1) / max(K - 1, 1))
                        for k in 1:K])
        W = unitary(K, K)
        S = hermitianPart(G * (W * Diagonal(RX.(Λ)) * W') * G)
        V = Matrix(unitary(2K, K) * G)
        return (; λ = nothing, rotations = nothing, S, V, ρ² = RX(1e-20),
                allowance = RX(1e-28) * sum(abs2, V))
    end
    # The readings of the eigenpairs in BigFloat, as `_wallReadings` forms
    # them of its own.
    function reference(parts, μ, δ)
        TB = T <: Complex ? Complex{BigFloat} : BigFloat
        S, V = TB.(parts.S), TB.(parts.V)
        λ, U = hermitianEigen(JuliaBackend(), S)
        rate(k) = sum(abs2, V * view(U, :, k))
        nearest = rate(argmin(abs.(λ)))
        bound = big(parts.ρ²) / δ + big(parts.allowance)
        return μ + λ[1] / rate(1),
               sum(abs2, V) <= Quadratics._WALL_REACH_SCALE * length(λ) *
                                nearest ? bound / nearest : big(0.0)
    end
    μ, δ = 0.0, 1e-9
    stood = Dict(false => 0, true => 0)
    for K in (2, 3, 6, 12), (grading, cluster, resolved) in
            ((0, nothing, true), (10, nothing, true), (30, nothing, true),
             (0, 6, true), (10, 6, true), (0, 13, false), (0, 20, false)),
        _ in 1:3
        parts = made(K, grading, cluster)
        quotient, reach = Quadratics._wallReadings(parts, μ, δ)
        exact = reference(parts, μ, δ)
        @test within(quotient, exact[1]; rtol = 4 * eps())
        @test within(reach, exact[2]; rtol = 4 * eps())
        # From below wherever the working precision's decomposition
        # resolves the two pairs; where it does not, the rotations'
        # wherever the step has not reached a pair. A cluster 10⁻¹³ apart
        # or less is resolved by neither backend. A graded S̃'s eigenvalue
        # nearest zero is far below ε‖S̃‖: faer's decomposition resolves it
        # with the grading as it runs here, from the first row down, and
        # LAPACK's does not (developer notes §6, "The readings from below").
        below = Quadratics._pairsFromBelow(parts.S, Float64)
        if !resolved
            stood[below !== nothing] += 1
        elseif onFaer() || grading == 0
            @test below !== nothing
        end
        below === nothing && continue
        θ, u₁, u₀ = below
        tolerance = Quadratics._BELOW_ROUNDINGS * K * eps(RX) *
                    opnorm(parts.S, 1)
        @test norm(parts.S * u₁ .- θ .* u₁) <= tolerance
        @test within(norm(u₁), 1; rtol = 64 * eps(RX))
        @test within(norm(u₀), 1; rtol = 64 * eps(RX))
        @test Quadratics._spanBelow(parts.S, θ - 2 * tolerance, Float64) == 0
    end
    # Clusters that the working precision does not resolve are left to the
    # rotations in some of the cases at least: a step from a vector that
    # mixes the two lands on neither.
    @test stood[false] > 0
    # Nothing from below for an S̃ of order 1, for one that is zero (no
    # factorization of the step holds), and in single precision.
    one = made(1, 0, nothing)
    @test Quadratics._pairsFromBelow(one.S, Float64) === nothing
    @test Quadratics._wallReadings(one, μ, δ)[1] ==
          Float64(one.S[1, 1] / sum(abs2, one.V))
    @test Quadratics._pairsFromBelow(zeros(X, 3, 3), Float64) === nothing
    X32 = T <: Complex ? ComplexF64 : Float64
    @test Quadratics._pairsFromBelow(X32.(made(4, 0, nothing).S), Float32) ===
          nothing
end

@testset "direct methods: the wall's span eliminated: $T" for T in
        (Float64, ComplexF64)
    # A = M − γvvᴴ, M = D + local groups on six blocks of four, v M's least
    # eigenvector (rounded), γ so that Av = τv: λ_min = τ, the wall at
    # 10⁻¹³‖A‖ above or below zero. With the wall's span named (`wall`), the
    # solves, counts and checks run on A held to the span's complement, the
    # span's columns as equalities, and on the span's Schur complement
    # (developer notes §6, "The wall's span eliminated"): the fields'
    # energies against BigFloat, λ_min in DirectEigen's bracket, the
    # verdicts of InertiaCount and of the solve's count, on the whole path
    # and by blocks, from the exact span and one rotated by 10⁻⁸, on the CPU
    # and on the devices (JLArrays, and a GPU in a run that has one).
    rng = Xoshiro(71)
    n, sizes = 24, fill(4, 6)
    d = 1 .+ 9 .* rand(rng, n)
    locals = [LowRank(randn(rng, T, 4, 1), [zero(T)],
                      fill(T(1 + 9rand(rng)), 1, 1); support = [k])
              for k in 1:6]
    function exactOf(q)
        A = setprecision(BigFloat, 256) do
            applyA(q, Matrix{BigFloat}(I, q.n, q.n))
        end
        return (A + A') / 2
    end
    M = Quadratic(n; D = Diagonal(d), lowRank = locals, blockSizes = sizes)
    setprecision(BigFloat, 256) do
        values, vectors = hermitianEigen(JuliaBackend(), exactOf(M))
        v = T.(vectors[:, 1])
        normA = Float64(values[end])
        for sign in (1, -1)
            τ = sign * 1e-13 * normA
            γ = (Float64(values[1]) - τ) / real(dot(v, v))
            wallGroup = LowRank(reshape(v, :, 1), [zero(T)],
                                fill(T(-γ), 1, 1))
            q = Quadratic(n; D = Diagonal(d), blockSizes = sizes,
                          lowRank = [locals; wallGroup])
            A = exactOf(q)
            λmin = minimum(hermitianEigenvalues(JuliaBackend(), A))
            sources = [v randn(rng, T, n, 2)]
            fields = A \ big.(sources)
            energy = [dot(big.(sources[:, k]), fields[:, k]) for k in 1:3]
            energyError(X) = maximum(abs(dot(big.(sources[:, k]),
                                              big.(X[:, k])) - energy[k]) /
                                     abs(energy[k]) for k in 1:3)
            θ = 1e-8
            other = randn(rng, T, n)
            other .-= v .* (dot(v, other) / dot(v, v))
            rotated = cos(θ) .* normalize(v) .+ sin(θ) .* normalize(other)
            # (The span's columns need not be orthonormal, nor of one
            # scale: v at 10⁻⁸ of its length beside a column a thousandth
            # of a radian from it.)
            skewed = [1e-8 .* v  v .+ 1e-3 .* other]
            for Z in (v, rotated, skewed), path in (:whole, :blocks)
                plan = blockPlan(q; path)
                r = solve(q, sources; wall = Z, plan)
                @test r.status === (sign > 0 ? :converged : :notConcave)
                @test r.negativeCount == (sign > 0 ? 0 : 1)
                @test energyError(r.x) <= 1e-10
                check = definiteCheck(q; method = DirectEigen(T), wall = Z,
                                      plan)
                @test check.bracket[1] <= λmin <= check.bracket[2]
                @test check.bracket[2] - check.bracket[1] <= 1e-15 * normA
                @test check.negativeCount == (sign > 0 ? 0 : 1)
                @test abs(dot(normalize(T.(vectors[:, 1])), check.w)) >=
                      1 - 1e-6
                count = definiteCheck(q; method = InertiaCount(T), wall = Z,
                                      plan)
                @test count.status === (sign > 0 ? :definite : :notConcave)
            end
            # On the devices, the solve and the check as on the CPU.
            for B in BACKENDS[2:end]
                qd = B.to(q)
                rd = solve(qd, B.to(sources); wall = B.to(v))
                @test rd.x isa B.array &&
                      rd.negativeCount == (sign > 0 ? 0 : 1)
                @test energyError(Array(rd.x)) <= 1e-10
                checkd = definiteCheck(qd; method = DirectEigen(T),
                                       wall = B.to(v))
                @test checkd.w isa B.array &&
                      checkd.bracket[1] <= λmin <= checkd.bracket[2]
            end
        end
        # Without its span the call is the call without the keyword, bit for
        # bit; a span of dependent columns or with a zero one, with the
        # wrong rows, or complex for a real quadratic, is refused.
        q = Quadratic(n; D = Diagonal(d), lowRank = locals, blockSizes = sizes)
        sources = randn(rng, T, n, 2)
        @test solve(q, sources; wall = nothing).x == solve(q, sources).x
        @test_throws ArgumentError solve(q, sources; wall = [v v])
        @test_throws ArgumentError solve(q, sources; wall = [v zero(v)])
        @test_throws DimensionMismatch solve(q, sources; wall = v[1:end-1])
        T <: Real &&
            @test_throws ArgumentError solve(q, sources; wall = complex.(v))
    end
    # Beside couplings and without a group on every block the span's group
    # is one more than the pointwise structure holds closures for: it takes
    # the group's (`_withGroupClosure`; until 2026-12-20 the block path
    # threw there and the whole path lost the group, `:singular` for a span
    # turned from the wall). Pairs between blocks 1 and 2 and between 3 and
    # 4, groups on block 1 and on blocks 3 and 4, the wall 10⁻¹²‖A‖ inside
    # by a shift of the diagonal; the span exact and turned by a tenth of a
    # radian, on the whole path and by blocks.
    let rng = Xoshiro(77), n = 14
        couplings = [PointwiseCoupling(1, 2, rnd(rng, T, 4)),
                     PointwiseCoupling(3, 4, [1, 3], [2, 1], rnd(rng, T, 2))]
        M = rnd(rng, T, 2, 2)
        groups = [LowRank(rnd(rng, T, 4, 2), rnd(rng, T, 2),
                          Hermitian(M * M'); support = [1]),
                  LowRank(rnd(rng, T, 6, 1), rnd(rng, T, 1), ones(1, 1);
                          support = [3, 4])]
        d, b = rand(rng, n), rnd(rng, T, n)
        coupled(shift) = Quadratic{T}(n; b, D = Diagonal(shift .+ d),
                                      lowRank = groups, couplings,
                                      blockSizes = [4, 4, 3, 3])
        setprecision(BigFloat, 256) do
            values = hermitianEigenvalues(JuliaBackend(), exactOf(coupled(0)))
            q = coupled(Float64(1e-12 * (values[end] - values[1]) -
                                values[1]))
            A = exactOf(q)
            values, vectors = hermitianEigen(JuliaBackend(), A)
            v = T.(vectors[:, 1])
            sources = rnd(rng, T, n, 2)
            fields = A \ big.(sources)
            energy = [dot(big.(sources[:, k]), fields[:, k]) for k in 1:2]
            energyError(X) = maximum(abs(dot(big.(sources[:, k]),
                                             big.(X[:, k])) - energy[k]) /
                                     abs(energy[k]) for k in 1:2)
            other = rnd(rng, T, n)
            other .-= v .* (dot(v, other) / dot(v, v))
            coarse = cos(0.1) .* normalize(v) .+ sin(0.1) .* normalize(other)
            for Z in (v, coarse), path in (:whole, :blocks)
                plan = blockPlan(q; path)
                r = solve(q, sources; wall = Z, plan)
                @test r.status === :converged && r.negativeCount == 0
                @test energyError(r.x) <= 1e-10
                check = definiteCheck(q; method = DirectEigen(T), wall = Z,
                                      plan)
                @test check.bracket[1] <= values[1] <= check.bracket[2]
                @test Quadratics._definitenessLabel(check) === :verified
            end
        end
    end
    # The stiff cases of the testset above (counts certified where the
    # bordered systems' ...) on the dense path, which left them undecided
    # before the counts formed B again: with their soft mode named,
    # decided too.
    difference(n, i) = [j == i ? 1.0 : j == i + 1 ? -1.0 : 0.0 for j in 1:n]
    for d in (T <: Real ? ([1.75, -0.826, -0.9240006000000001],
                           [-1.39, 0.867, -0.477, 0.972, 1.546,
                            -1.5179997000000003]) : ())
        q = Quadratic(length(d); D = Diagonal(d), lowRank = [
            LowRank(difference(length(d), i), 0, 1e10) for i in 1:length(d)-1])
        A = setprecision(BigFloat, 256) do
            applyA(q, Matrix{BigFloat}(I, q.n, q.n))
        end
        λmin = minimum(hermitianEigenvalues(JuliaBackend(), (A + A') / 2))
        soft = ones(length(d))
        check = definiteCheck(q; method = DirectEigen(Float64;
                                                      smallDiagonal = Inf),
                              wall = soft)
        @test check.bracket[1] <= λmin <= check.bracket[2]
        @test Quadratics._definitenessLabel(check) ===
              (λmin > 0 ? :verified : :violated)
    end
    # A stiff column in the span's complement (2026-12-20; developer notes
    # §6, "A stiff direction beside the span"): an objective's column with
    # its offset, (uᴴx + β)² at a weight of c‖u‖² = 10¹⁴, beside D of order
    # one on three blocks and the wall, λ_min = 10⁻⁷, far below
    # ε‖A‖ = 2 × 10⁻²: the counts' residual along u would leave every count
    # near λ_min undecided, the span's Schur complement would take the
    # solve's rounding along u, 10⁵ for λ_min, and the right-hand side of
    # solve(q) holds c·β·u, 10¹⁷ beside a b of order one. The spans: the
    # wall's eigenvector, it turned by a tenth of a radian, and three random
    # columns, neither invariant nor orthogonal to u; on the whole path and
    # by blocks.
    let rng = Xoshiro(83), n = 12, sizes = fill(4, 3)
        d = 1 .+ 9 .* rand(rng, n)
        u, b = randn(rng, T, n), randn(rng, T, n)
        c = 1e14 / real(dot(u, u))
        stiff(γ, v) = Quadratic(n; b, D = Diagonal(d), blockSizes = sizes,
                                lowRank = [LowRank([u v], T[1e3, 0],
                                                   Diagonal(T[c, -γ]))])
        setprecision(BigFloat, 512) do
            values, vectors = hermitianEigen(JuliaBackend(),
                                             exactOf(stiff(0, zero(u))))
            v = T.(vectors[:, 1])
            q = stiff((Float64(values[1]) - 1e-7) / real(dot(v, v)), v)
            A, linear = exactSystem(q)
            λmin = minimum(hermitianEigenvalues(JuliaBackend(), A))
            @test 0.9e-7 < λmin < 1.1e-7
            sources = [v randn(rng, T, n, 2)]
            fields = A \ big.(sources)
            energy = [dot(big.(sources[:, k]), fields[:, k]) for k in 1:3]
            energyError(X) = maximum(abs(dot(big.(sources[:, k]),
                                              big.(X[:, k])) - energy[k]) /
                                     abs(energy[k]) for k in 1:3)
            x = A \ linear                  # the stationary point
            other = randn(rng, T, n)
            other .-= v .* (dot(v, other) / dot(v, v))
            coarse = cos(0.1) .* normalize(v) .+ sin(0.1) .* normalize(other)
            for Z in (v, coarse, randn(rng, T, n, 3)),
                path in (:whole, :blocks)
                plan = blockPlan(q; path)
                check = definiteCheck(q; method = DirectEigen(T), wall = Z,
                                      plan)
                @test check.status === :converged
                @test check.bracket[1] <= λmin <= check.bracket[2]
                @test check.bracket[2] - check.bracket[1] <= 1e-6 * λmin
                @test check.negativeCount == 0
                @test Quadratics._definitenessLabel(check) === :verified
                # (The search's counts: from 0, below B's spectrum, the
                # quotients fall to λ_min; bisection from the Rayleigh–Ritz
                # value, at 10¹⁰ for the turned span, took 80.)
                @test check.iterations <= 8
                count = definiteCheck(q; method = InertiaCount(T), wall = Z,
                                      plan)
                @test count.status === :definite
                @test countsAbove(λmin, T) do method
                    definiteCheck(q; method, wall = Z, plan)
                end
                r = solve(q, sources; wall = Z, plan)
                @test r.status === :converged && r.negativeCount == 0
                @test energyError(r.x) <= 1e-12
                point = solve(q; wall = Z, plan)
                @test point.status === :converged
                @test relativeError(point.x, x) <= 1e-14
            end
        end
    end
    # The least eigenvector outside the span (2026-12-20; developer notes
    # §6, "The walled check's search"): a span that names the second
    # eigenvector, alone or with a millionth of the least one. B then holds
    # λ_min, or lies 10⁻¹¹ above it, and the span's Schur complement says
    # nothing of it, or has a pole beside its root: the complement's
    # iterate finds it, in a fraction of bisection's fifty counts, and the
    # check returns its vector, which Ṽ alone does not reach (until then
    # the span's own, at a residual of |λ₂ − λ₁|/‖A‖). λ_min at ±10⁻⁸, on
    # the whole path and by blocks, on the CPU and on the devices.
    let rng = Xoshiro(89), n = 12, sizes = fill(4, 3)
        d = 1 .+ 9 .* rand(rng, n)
        U = randn(rng, T, n, 2)
        outside(shift) = Quadratic(n; D = Diagonal(d .+ shift),
                                   blockSizes = sizes,
                                   lowRank = [LowRank(U, zeros(T, 2),
                                                      Diagonal(T[1, -3]))])
        setprecision(BigFloat, 256) do
            least = minimum(hermitianEigenvalues(JuliaBackend(),
                                                 exactOf(outside(0))))
            for τ in (1e-8, -1e-8)
                q = outside(τ - Float64(least))
                values, vectors = hermitianEigen(JuliaBackend(), exactOf(q))
                λmin = values[1]
                v₁, v₂ = T.(vectors[:, 1]), T.(vectors[:, 2])
                for (Z, counts, residual) in ((v₂, 16, 1e-14),
                                              (v₂ .+ 1e-6 .* v₁, 35, 1e-9)),
                    path in (:whole, :blocks)
                    check = definiteCheck(q; method = DirectEigen(T),
                                          wall = Z, plan = blockPlan(q; path))
                    @test check.status === :converged
                    @test check.bracket[1] <= λmin <= check.bracket[2]
                    @test check.negativeCount == (τ > 0 ? 0 : 1)
                    @test check.iterations <= counts
                    @test check.residual <= residual
                    @test abs(dot(normalize(v₁), check.w)) >= 1 - 1e-12
                end
                for B in BACKENDS[2:end]
                    check = definiteCheck(B.to(q); method = DirectEigen(T),
                                          wall = B.to(v₂))
                    @test check.w isa B.array && check.residual <= 1e-14
                    @test check.bracket[1] <= λmin <= check.bracket[2]
                end
            end
        end
    end
end

@testset "direct methods: the bordered matrix's formation and the bound \
          of its rounding" begin
    # B is formed from the compressed structure's pieces in the working
    # precision, and a count is certified for the matrix B* of the pieces in
    # exact arithmetic: B lies within the bound E of its formation's
    # rounding (developer notes §6, "The bordered matrix's formation"). Graded
    # diagonals beside cores of up to 10⁶, at shifts on A's eigenvalues so
    # that the core cancels, S empty or not, one group on every block or two
    # sharing one, the systems that count and those that solve; and product
    # terms taken off the core, as a coupled system's rule blocks and a
    # border's chunks are, real or complex (a real B taking a complex
    # product's real part, as a border takes a chunk's in complex
    # coordinates), their factors graded.
    Q = Quadratics
    function exactB(compressed, σ, S)
        (; layout, d, groups, Λhost) = compressed
        n, p, m = length(d), length(Λhost), length(S)
        T = eltype(compressed.prototype) <: Complex ? Complex{BigFloat} :
                                                     BigFloat
        U = zeros(T, n, p)
        for g in groups
            U[Q._globalRows(layout, g.support), g.columns] .= Array(g.U)
        end
        dd = big.(Array(d)) .- big(σ)
        rest = setdiff(1:n, S)
        B = zeros(T, m + p, m + p)
        B[1:m, 1:m] .= Diagonal(dd[S])
        B[1:m, m+1:end] .= U[S, :]
        B[m+1:end, 1:m] .= U[S, :]'
        G = U[rest, :]' * Diagonal(inv.(dd[rest])) * U[rest, :]
        for i in 1:p
            G[i, i] += inv(big(Λhost[i]))
        end
        B[m+1:end, m+1:end] .= .-G
        return B
    end
    # E as a matrix.
    bound(formation, T, N) =
        Q._formationTimes(formation, T, Matrix{real(T)}(I, N, N))
    rng = Xoshiro(53)
    setprecision(BigFloat, 256) do
        for T in (Float64, ComplexF64), shared in (false, true)
            n = 12
            d = 10.0 .^ (4 .* rand(rng, n) .- 2) .* rand(rng, (-1, 1), n)
            core() = Diagonal(10.0 .^ (6 .* rand(rng, 2)))
            q = shared ?
                Quadratic(n; blockSizes = [4, 4, 4], D = Diagonal(d),
                          lowRank = [LowRank(rnd(rng, T, 8, 2), zeros(T, 2),
                                             core(); support = [1, 2]),
                                     LowRank(rnd(rng, T, 8, 2), zeros(T, 2),
                                             core(); support = [2, 3])]) :
                Quadratic(n; D = Diagonal(d),
                          lowRank = LowRank(rnd(rng, T, n, 2), zeros(T, 2),
                                            core()))
            values = eigvals(Hermitian(applyA(q, Matrix{T}(I, n, n))))
            systems = Q._ShiftedSystems(q, DirectEigen(Float64),
                                        Q.Workspace())
            for σ in (values[1], values[5], d[3]), forSolving in (true, false)
                _, compressed, σᵦ = Q._shifted(systems, σ)
                system = Q._borderedSystem(compressed, σᵦ,
                                           Q._threshold(systems),
                                           systems.workspace; forSolving)
                (; B, equilibration, formation, S) = system
                N = size(B, 1)
                exact = exactB(compressed, σᵦ, Array(S))
                stored = big.(B ./ (equilibration .* equilibration'))
                @test all(abs.(stored .- exact) .<=
                          big.(bound(formation, T, N)))
                forSolving && continue
                # And again in twice the precision, by that one's bound.
                TE = Q._extendedType(T)
                again = Q._formedAgain(formation, equilibration,
                                       collect(1:N), TE)
                again = big.(again) ./ (equilibration .* equilibration')
                @test all(abs.(again .- exact) .<=
                          big.(bound(formation, TE, N)))
                # And its product with a V without it, by the bound of sums
                # over its columns too.
                V = rnd(rng, T, N, 2)
                KV = Q._formedTimes(formation, equilibration, V, TE)
                scaled = exact .* equilibration .* equilibration'
                a, b = Q._formationUnits(TE)
                terms = formation.terms + N
                within = Q._formationBound(formation, equilibration,
                                           collect(1:N), TE, terms)
                @test all(abs.(big.(KV) .- scaled * big.(V)) .<=
                          big.(within(abs.(V))) .+
                          (a * terms + b) * eps(real(TE)) .*
                          (abs.(scaled) * abs.(big.(V))))
                p = length(compressed.Λhost)
                columns = N - p .+ (1:p)
                for TP in (T <: Real ? (Float64, ComplexF64) : (T,))
                    L = rnd(rng, TP, 30, p) .* 10.0 .^ (3 .* rand(rng, 30))
                    R = rnd(rng, TP, 30, p)
                    f = formation
                    products = Q._Formation(f.compressed, f.σ, f.small,
                                            f.loose, f.S, f.dS, f.terms,
                                            Any[(L, R, columns)],
                                            f.workspace, f.runs)
                    term = Array(Q.multiply(L', R))
                    termExact = big.(L)' * big.(R)
                    if T <: Real
                        term, termExact = real.(term), real.(termExact)
                    end
                    formed = B ./ (equilibration .* equilibration')
                    view(formed, columns, columns) .-= (term .+ term') ./ 2
                    exactP = copy(exact)
                    exactP[columns, columns] .-= (termExact .+ termExact') ./
                                                 2
                    @test all(abs.(big.(formed) .- exactP) .<=
                              big.(bound(products, T, N)))
                end
            end
        end
    end
end

@testset "products in twice the precision, their sums as pairs of numbers, \
          are within their bound" begin
    # `_addTimes!`, of graded rows onto sums that are there already, into a
    # part of an array and from an adjoint, as the counts' products and
    # weighted Gram matrices take it; and rows that two arrays share, by
    # panels of them (`_panels`).
    Q, rng = Quadratics, Xoshiro(57)
    for (TM, T) in ((Float64, Float64), (ComplexF64, ComplexF64),
                    (Float64, ComplexF64), (Float32, Float32),
                    (ComplexF32, ComplexF32), (Twice64, Twice64)),
        (rows, terms) in ((1, 3), (3, 100), (9, 1)), adjoint in (false, true)
        TE = Q._extendedType(T)
        M = rnd(rng, TM, rows, terms) .*
            real(TM).(10.0 .^ (4 .* rand(rng, rows) .- 2))
        X = TE.(rnd(rng, T, terms, 2)) ./ 3
        Y = TE.(rnd(rng, T, rows + 2, 2))
        exact, magnitudes = big.(Y), abs.(big.(Y))
        exact[2:rows+1, :] .+= big.(M) * big.(X)
        magnitudes[2:rows+1, :] .+= abs.(big.(M)) * abs.(big.(X))
        Q._addTimes!(view(Y, 2:rows+1, :), adjoint ? Matrix(M')' : M, X)
        a, b = Q._formationUnits(TE)
        @test all(abs.(big.(Y) .- exact) .<=
                  (a * terms + b) * eps(real(TE)) .* magnitudes)
    end
    k = Q._PANEL
    @test Q._panels([(1:2k+7, 11:2k+17), (2k+8:2k+8, 1:1)]) ==
          [(1:k, 11:k+10), (k+1:2k, k+11:2k+10), (2k+1:2k+7, 2k+11:2k+17),
           (2k+8:2k+8, 1:1)]
end

DEBUGGING &&
@testset "direct definiteCheck: structured families \
          ($T)" for T in (Float64, ComplexF64)
    # The dense families of test_linalg.jl as quadratics with U = I, so that
    # A = D + C is the family matrix: an indefinite or singular full-rank core.
    for family in FAMILIES, n in (1, 2, 12)
        H = structuredMatrix(family, Xoshiro(41), T, n)
        d = real.(diag(H))
        q = Quadratic{T}(n; D = Diagonal(d),
                         lowRank = LowRank(Matrix{T}(I, n, n),
                                           Hermitian(H - Diagonal(d))))
        values = eigvals(Hermitian(H))
        result = definiteCheck(q)
        @test abs(result.λ - values[1]) <= 100n * ε(T) * opnorm(H)
        @test result.negativeCount ==
              count(<(-100n * ε(T) * opnorm(H)), values) ||
              any(v -> abs(v) <= 100n * ε(T) * opnorm(H), values)
        @test result.residual <= 100n * ε(T)
        rhs = randn(Xoshiro(42), T, n)
        x = solve(q, rhs)
        if values[1] / values[end] > 1e-8
            @test x.x ≈ H \ rhs rtol = 100 * n * values[end] / values[1] * ε(T)
        end
    end
end

DEBUGGING &&
@testset "direct definiteCheck: trivial structures" begin
    # No factored part: λ = min dᵢ with a coordinate vector.
    result = definiteCheck(Quadratic(4; D = [3.0, -1.0, 2.0, 5.0]))
    @test result.λ == -1 &&
          result.w == [0, 1, 0, 0] &&
          result.negativeCount == 1 &&
          result.residual == 0
    # No diagonal: A = UΛUᴴ of rank 2 < n has the eigenvalue 0 (positive core)
    # ...
    U = randn(Xoshiro(43), 6, 2)
    result = definiteCheck(Quadratic(6; lowRank = LowRank(U, [2.0 0; 0 1])))
    @test result.λ == 0 && result.negativeCount == 0 && result.residual <= 1e-15
    # orthogonal to the range of U
    @test norm(U' * result.w) <= 1e-14
    # ... or a negative one (indefinite core).
    q = Quadratic(6; lowRank = LowRank(U, [2.0 0; 0 -1]))
    result = definiteCheck(q)
    @test result.λ ≈ eigvals(Symmetric(U * [2.0 0; 0 -1] * U'))[1] rtol = 1e-14
    @test result.negativeCount == 1 && result.residual <= 1e-15
    # Full rank without a diagonal (r ≥ n).
    M = randn(Xoshiro(44), 3, 3)
    q = Quadratic(3; lowRank = LowRank(Matrix(1.0I, 3, 3), Hermitian(M + M')))
    @test definiteCheck(q).λ ≈ eigvals(Hermitian(M + M'))[1] rtol = 1e-14
    @test_throws ArgumentError definiteCheck(Quadratic(0; c = 1))
end

# (The battery is test/test_mergedEigen.jl.)
@testset "direct definiteCheck by the merged points: $(B.name), $T" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(45)
    check(q, merged) = definiteCheck(q; method = DirectEigen(T; merged))
    host = randomQuadratic(rng, T, 20)
    λ, q = first(first(exactEigen(host))), B.to(host)
    by, other = check(q, true), check(q, false)
    @test haskey(by.details, :merged) && by.status === :converged
    @test big(by.bracket[1]) <= λ <= big(by.bracket[2])
    # (Not the brackets' overlap: the bordered one is to the rounding of its
    # systems' formation, and can miss λ by a few ulps where this one holds
    # it.)
    @test within(by.λ, other.λ; rtol = tolerance(T))
    @test B.name == "CPU" || by.w isa B.array
    @test by.residual <= tolerance(T)
    # Rule parts are left to the bordered systems, to the bit.
    ruled = B.to(ruleQuadratic(rng, T; first(RULE_SHAPES)..., shift = 6.0))
    by, other = check(ruled, true), check(ruled, false)
    @test all(name -> sameStructure(getfield(by, name),
                                    getfield(other, name)),
              fieldnames(typeof(by)))
end

DEBUGGING &&
@testset "direct definiteCheck: graded problems keep relative accuracy" begin
    # Subset sum at κ = 1: ‖ssᵀ‖ ≈ 2⁸⁴ against multipliers from 1e-6 to 1e6. A
    # dense eigensolver resolves λ_min only to ε‖A‖ ≈ 1e9; the inertia counts
    # resolve it to relative precision, and the eigenvector componentwise.
    rng = Xoshiro(45)
    n = 40
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2)
    for scale in (1e6, 1.0, 1e-6)
        λ = scale .* (0.5 .+ rand(rng, n))
        q = subsetSumLagrangian(s, v, λ)
        exact = hermitianEigen(JuliaBackend(),
                               Matrix(Diagonal(big.(λ))) +
                               big.(s) * big.(s)')[1][1]
        result = definiteCheck(q)
        @test abs(result.λ - exact) <= 10 * eps() * exact
        @test result.iterations <= 60
        # The exact eigenvector of D + ssᵀ for the eigenvalue σ is ∝ (D − σ)⁻¹s.
        w = big.(result.w)
        secular = big.(s) ./ (big.(λ) .- exact)
        secular .*= sign(dot(secular, w)) / norm(secular)
        @test maximum(abs.(w .- secular) ./ abs.(secular)) <= 100 * eps()
    end
end

DEBUGGING &&
@testset "direct definiteCheck: the wall (1 + v_λ⁽ᵏ⁾)λₖ \
          + sₖ² = 0 ($(B.name))" for B in REAL_BACKENDS
    # On the negative branch the wall is at λ₁ = −s₁²/(1 + v_λ⁽¹⁾), with v_λ⁽¹⁾
    # the sum Σⱼ sⱼ²/λⱼ without its first term (subsetSum.tex). The count
    # changes exactly there, and λ_min changes sign.
    s = [10.0, 1.0, 3.0, 7.0]
    λ = [NaN, 8.0, 2.0, 5.0]
    vλ⁽¹⁾ = sum(s[2:end] .^ 2 ./ λ[2:end])
    wall = -s[1]^2 / (1 + vλ⁽¹⁾)
    for δ in (1e-3, 1e-8, 1e-11, -1e-11, -1e-8, -1e-3)
        # δ > 0 inside the domain
        λ[1] = wall * (1 - δ)
        q = B.to(subsetSumLagrangian(s, 5.0, λ))
        exact = exactEigen(q)[1][1]
        result = definiteCheck(q)
        @test result.negativeCount == (δ > 0 ? 0 : 1)
        @test sign(result.λ) == sign(δ)
        @test abs(result.λ - exact) <=
              10 * eps() * max(abs(exact), maximum(abs, λ))
        @test solve(q).status === (δ > 0 ? :converged : :notConcave)
    end
    # at the wall, to rounding
    λ[1] = wall * (1 - 1e-16)
    @test solve(B.to(subsetSumLagrangian(s, 5.0, λ))).status === :singular
end

DEBUGGING &&
@testset "direct methods: a graded core component's small value decides \
          λ_min ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # A group joining a column of ones to one 5·10⁻¹⁰ as long, with the core
    # of a product family's sides: its balanced core [4 −4.7·10⁻¹⁰;
    # −4.7·10⁻¹⁰ 0] has the value −5.4·10⁻²⁰, far below ε times the other.
    # A normwise eigensolver returned it as 0, and −1/Λᵢ = ∞ broke every
    # count; dropping it moved λ_min by 5·10⁻²⁰, which at D = 3·10⁻²⁰ I made
    # an indefinite A definite. It is kept to a few ε of itself, and with it
    # three such written sides sharing the fixed side, a star of rank two
    # (developer notes §6). The exact λ_min is that of the stored data.
    RealT = real(T)
    n = 11
    rng = Xoshiro(46)
    short = [T.(normalize(randn(rng, n)) .* scale)
             for scale in (4.7e-10, 1e-9, 3e-10)]
    pair = [1.0 -0.5; -0.5 0.0]
    star = [1.0 -0.5 -0.5 -0.5; -0.5 0 0 0; -0.5 0 0 0; -0.5 0 0 0]
    for (columns, core) in ((hcat(ones(T, n), short[1]), pair),
                            (hcat(ones(T, n), short...), star)),
        t in (1.0, 1e-4, 1.7e-8, 1e-12, 1e-19, 3e-20, 1e-20)
        offsets = zeros(T, size(core, 1))
        q = B.to(Quadratic{T}(n; D = fill(RealT(t), n),
                              lowRank = LowRank(columns, offsets, T.(core))))
        exact = exactly(T) do
            exactEigen(q)[1][1]
        end
        scale = max(abs(exact), t)
        result = definiteCheck(q)
        @test result.status === :converged
        @test abs(result.λ - exact) <= 10 * ε(T) * scale
        lo, hi = result.bracket
        @test lo - 2 * ε(T) * scale <= exact <= hi + 2 * ε(T) * scale
        @test result.negativeCount == (exact < 0) &&
              result.coreRank == 2
        @test solve(q).status === (exact > 0 ? :converged : :notConcave)
        @test definiteCheck(q; method = InertiaCount(T)).status ===
              (exact > 0 ? :definite : :notConcave)
    end
end

@testset "direct definiteCheck: a search whose solves are off stays near \
          twice bisection's counts: $T" for T in (Float64, Float32, Twice64)
    # An operator with its one eigenvalue at λ. What the solve at a shift
    # gives of the vector w is `solve(σ)·w`, so that w's Rayleigh quotient
    # reads as σ + 1/solve(σ).
    λ, start = T(0.3), fill(one(T), 1, 1)
    resolution(x...) = 64 * ε(T) * max(maximum(abs, x), 1)
    function search(solve, missing = _ -> false)
        count(σ) = Quadratics._Count(σ > λ ? 1 : 0)
        return Quadratics._acceleratedSearch(
            T, σ -> missing(σ) ? nothing :
                    (count(σ), solve === nothing ? nothing :
                               w -> solve(σ) .* w),
            count, resolution, T(0), T(1), start, 1000)
    end
    function closed((lo, hi, counts, w, settled))
        @test settled && lo <= λ < hi && hi - lo <= resolution(lo, hi)
        return counts
    end
    bisections = closed(search(nothing))
    # Exact solves (to rounding, at λ itself): the quotient is λ at once, and
    # two counts close on it.
    @test closed(search(σ -> σ == λ ? inv(ε(T)) : inv(λ - σ))) <= 5
    # Solves whose quotients creep along the bracket, always a step of 1e-5
    # below the shift.
    creeping = closed(search(σ -> -T(1e5)))
    @test bisections < creeping <=
          2 * bisections + Quadratics._QUOTIENT_LEAD
    # Solves whose quotients settle where there is no eigenvalue: one a step
    # beside the shift, and there one that stays, with two counts around it.
    # They took three counts for each of bisection's.
    aside = Ref(false)
    settling = closed(search() do σ
        aside[] = !aside[]
        return aside[] ? copysign(inv(2 * resolution(σ)), λ - σ) : inv(ε(T)^2)
    end)
    @test settling <= 2 * bisections + Quadratics._QUOTIENT_LEAD + 2
    # No structure at the quotients (their systems singular), each a step
    # towards λ beside the shift, inside the bracket to the end: two counts
    # around it in its place, which are to count against the bound as well.
    aside[] = true
    around = closed(search(σ -> copysign(inv(4 * resolution(σ)), λ - σ),
                           _ -> (aside[] = !aside[])))
    @test around <= 2 * bisections + Quadratics._QUOTIENT_LEAD + 2
end

DEBUGGING &&
@testset "direct definiteCheck: inverse iteration beyond the bracket's \
          scale ($(B.name))" for B in REAL_BACKENDS
    # The ladder of shifts below the bracket, scaled by d_max, goes on from
    # ε‖A‖ (developer notes §6). It was reached by three product families'
    # sides whose written sides are zero, next to D = 4·10⁻¹⁹ I, before the
    # compression removed such columns: in the bordered system the rows of
    # each pair coincided within ~10⁻²² of the bracket, and every shifted
    # system was singular. Now A = D is found exactly.
    n = 10
    a = normalize(randn(Xoshiro(3), n))
    U = [-ones(n) zeros(n) a -a zeros(n) zeros(n)]
    core = [0 -0.5 0 0 0 0; -0.5 0 0 0 0 0; 0 0 0 0 -0.5 0;
            0 0 0 0 0 -0.5; 0 0 -0.5 0 0 0; 0 0 0 -0.5 0 0]
    q = B.to(Quadratic(n; D = fill(4e-19, n),
                       lowRank = LowRank(U, [7.5, 0, 0.6, 1.1, 0, 0], core)))
    result = definiteCheck(q)
    @test result.status === :converged && result.coreRank == 0
    @test result.λ == 4e-19 && result.negativeCount == 0
    @test result.residual <= 1e3 * eps()
    @test norm(Array(result.w)) ≈ 1 rtol = 10 * eps()
end

# =============================================================================
# Conjugate gradients
# =============================================================================

DEBUGGING &&
@testset "conjugate gradients: $(B.name), $T" for B in BACKENDS,
                                                  T in precisionTypes(B)
    # CG in BigFloat: see the next testset
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    rng = Xoshiro(50)
    n = 12
    q = B.to(definiteQuadratic(rng, T, n))
    direct = solve(q)
    A, rhs = exactSystem(q)
    values = hermitianEigen(JuliaBackend(), A)[1]
    condition = Float64(values[end] / values[1])
    for preconditioner in (:none, :diagonal)
        method = ConjugateGradient(T; preconditioner)
        result = solve(q; method)
        @test result.status === :converged
        @test result.negativeCount === nothing && result.direction === nothing
        @test B.name == "CPU" || result.x isa B.array
        @test relativeError(result.x, A \ rhs) <=
              10 * condition * method.tolerance
        @test result.residual <= 10 * method.tolerance
        # one column, plus the final residual
        @test result.products == result.iterations + 1

        Wc = rnd(rng, T, n, 3)
        # a zero column is solved exactly
        Wc[:, 2] .= 0
        fields = solve(q, B.to(Wc); method)
        @test fields.status === :converged
        @test all(iszero, Array(fields.x)[:, 2])
        @test relativeError(fields.x, A \ big.(Wc)) <=
              10 * condition * method.tolerance
        # Only the active columns are multiplied: the zero column never, the
        # other two at every iteration (a last one beside a stale one), and
        # all three for the final residual.
        @test fields.products == 2 * fields.iterations + 3
    end
    # With |D| preconditioning, A = D + (rank r), D ≻ 0, converges in about r +
    # 1 steps.
    @test solve(q; method = ConjugateGradient(T; preconditioner = :diagonal)
                ).iterations <= 2 + 2
    # The default, :auto: |D| where D ≻ 0, as :diagonal to the bit; where D
    # has entries of both signs none, as :none to the bit (developer notes
    # §7, "The preconditioner"). Lanczos's preconditioner has no :auto.
    @test ConjugateGradient(T).preconditioner === :auto
    auto = solve(q; method = ConjugateGradient(T))
    diagonal = solve(q; method = ConjugateGradient(T; preconditioner =
                                                         :diagonal))
    @test Array(auto.x) == Array(diagonal.x) &&
          auto.iterations == diagonal.iterations
    signs = real(T).([isodd(i) ? 1 : -1 for i in 1:n] .*
                     (0.1 .+ rand(rng, n)))
    qs = B.to(Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(signs)))
    auto = solve(qs; method = ConjugateGradient(T))
    none = solve(qs; method = ConjugateGradient(T; preconditioner = :none))
    @test auto.status === none.status &&
          auto.iterations == none.iterations &&
          Array(auto.x) == Array(none.x)
    @test_throws ArgumentError PreconditionedLanczos(T; preconditioner =
                                                         :auto)

    # Indefinite: negative curvature, with a direction of negative Rayleigh
    # quotient.
    M = rnd(rng, T, 2, 2)
    qi = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                           D = Diagonal(real(T).(0.1 .+ rand(rng, n))),
                           lowRank = LowRank(rnd(rng, T, n, 2),
                                             Hermitian(-M * M' - I))))
    result = solve(qi; method = ConjugateGradient(T; preconditioner = :none))
    @test result.status === :negativeCurvature
    @test within(norm(Array(result.direction)), 1) rtol = 10 * ε(T)
    @test B.name == "CPU" || result.direction isa B.array
    @test rayleigh(qi, result.direction) <= 100 * ε(T) * normBound(qi)
    # the direct method agrees
    @test solve(qi).status === :notConcave

    # Out of iterations: ambiguous.
    result = solve(q;
                   method = ConjugateGradient(T; preconditioner = :none,
                                              maxIterations = 2))
    @test result.status === :maxIterations && result.iterations == 2
end

@testset "conjugate gradients off the columns: $(B.name), $T" for
        B in BACKENDS, T in machineTypes(B)
    # The option `complement` (developer notes §7, "The columns'
    # complement"; its battery is test_complement.jl): beside a stiff core
    # the solution to a few roundings, where without it the solve is
    # `:converged` and off by orders; and what the form declines, here a
    # quadratic without a column, solved as without the option, to the bit.
    rng = Xoshiro(3200)
    n = 20
    d = real(T).(10.0 .^ (-4 .* rand(rng, n)))
    host = Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                        lowRank = LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                                          Matrix{T}(Diagonal([1e10, 1e3]))))
    A, rhs = exactSystem(host)
    reference = A \ rhs
    today = ConjugateGradient(T)
    asked = ConjugateGradient(T; complement = true)
    plain, result = (solve(B.to(host); method) for method in (today, asked))
    @test plain.status === result.status === :converged
    @test relativeError(result.x, reference) <= 8ε(T)
    @test relativeError(plain.x, reference) > 64ε(T)
    @test result.details.complement.columns == 2
    @test B.name == "CPU" || result.x isa B.array
    bare = B.to(Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d)))
    plain, result = (solve(bare; method) for method in (today, asked))
    @test isequal(Array(result.x), Array(plain.x))
    @test result.products == plain.products && result.details == plain.details
end

DEBUGGING &&
@testset "conjugate gradients in BigFloat" begin
    rng = Xoshiro(51)
    q = definiteQuadratic(rng, BigFloat, 6)
    method = ConjugateGradient(BigFloat; preconditioner = :none)
    @test method.tolerance < 1e-40
    result = solve(q; method)
    @test result.status === :converged
    @test solve(q).x ≈ result.x rtol = 1e-40
end

# A graded quadratic: a stiff column of subset-sum weights of `bits` bits with
# its large offset −⌊Σs/2⌋, a moderate column with an offset of its own, and
# a diagonal of order one (developer notes §7).
function stiffQuadratic(rng, T, n, bits)
    s = real(T).(rand(rng, 1:2^bits, n))
    phase = T <: Complex ? cis(real(T)(0.3)) : one(T)
    v = T(-floor(sum(s) / 2))
    return Quadratic{T}(n; b = rnd(rng, T, n),
                        D = Diagonal(real(T).(0.5 .+ rand(rng, n))),
                        lowRank = [LowRank(T.(s) .* phase, v),
                                   LowRank(rnd(rng, T, n), T(0.3), 0.7)])
end

DEBUGGING &&
@testset "conjugate gradients hold the stiff columns: a graded \
          quadratic, $(B.name), $T" for B in BACKENDS,
                                        T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    rng = Xoshiro(52)
    n = 40
    # Products round at ε‖A‖, far above d_max: with the stiff column in the
    # iteration CG's solve(q) was half wrong and its fields stopped on
    # curvature it cannot resolve; deflated (until 2026-12-22), its error
    # was the complement's through the column's rounding, about
    # ε²‖A‖/d_max, 10⁻⁹ at 30 bits in Float64. Held as an equality the
    # column is in no product, and the error is the iteration's tolerance,
    # ε where that is asked: in every precision, at 20 bits and at 30. The
    # columns are held in every precision (Twice64's own stiffness, 1/√ε,
    # leaves the 20-bit one to the plain iteration).
    for bits in (20, 30)
        tolerance = 1e3 * ε(T)
        q = B.to(stiffQuadratic(rng, T, n, bits))
        A, rhs = exactSystem(q)
        W = rnd(rng, T, n, 2)
        method = ConjugateGradient(T; stiffness = inv(sqrt(eps())),
                                   tolerance = 100 * ε(T))
        x = solve(q; method)
        fields = solve(q, B.to(W); method)
        @test x.status === :converged && fields.status === :converged
        @test x.details.stiffColumns == fields.details.stiffColumns == 1
        @test relativeError(x.x, A \ rhs) <= tolerance
        @test relativeError(fields.x, A \ big.(W)) <= tolerance
        @test x.iterations <= 20 && fields.iterations <= 20
        @test x.residual <= 10 * method.tolerance
        @test B.name == "CPU" || (x.x isa B.array && fields.x isa B.array)
        if bits == 30 && real(T) == Float64
            plain = solve(q, B.to(W);
                          method = ConjugateGradient(T; stiffness = Inf))
            @test plain.status === :unresolvedCurvature &&
                  plain.direction === nothing
        end
    end
end

DEBUGGING &&
@testset "conjugate gradients at 30 bits in $T: one answer on both CPU \
          backends" for T in singleTypes(BACKENDS[1])
    # The stiff column's Gram and coarse matrices, about ‖s‖² and |Λ|‖s‖⁴,
    # overflow Float32 when formed from the column as given: faer's
    # eigenvalues of the coarse one were NaN, and the solve went on with
    # the column in it (a residual NaN), where LAPACK's refused it with an
    # ArgumentError. Formed from the column scaled by a power of two they
    # are finite on both. Deflated, the column left Float32 no curvature
    # to resolve on the complement, at 30 bits as at 20; held as an
    # equality it is in no product, and both backends converge, to
    # Float32's rounding (developer notes §7).
    rng = Xoshiro(52)
    q = stiffQuadratic(rng, T, 40, 30)
    W = rnd(rng, T, 40, 2)
    A, rhs = exactSystem(q)
    results = map(CPU_BACKENDS) do backend
        previous = setCPUBackend!(backend)
        try
            method = ConjugateGradient(T)
            (solve(q; method), solve(q, W; method))
        finally
            setCPUBackend!(previous)
        end
    end
    for (x, fields) in results
        @test x.status === fields.status === :converged
        @test x.details.stiffColumns == 1
        @test relativeError(x.x, A \ rhs) <= 1e3 * ε(T) &&
              relativeError(fields.x, A \ big.(W)) <= 1e3 * ε(T)
    end
end

DEBUGGING &&
@testset "the stiff columns' test by groups is that of all the groups at \
          once: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # Whether a column is stiff is read from the groups compressed each on
    # its own (`_noneStiff`; developer notes §7, "The stiff columns on a
    # basis of their own", *The test, by groups first*), with no Gram
    # matrix of every group's columns stacked.
    # That rests on a group's compression being the same in a batch of its
    # own as among all the groups: the columns and the core values are
    # compared to the bit, and the test's answer at a stiffness on either
    # side of the two largest weights. Groups on a block each and on two,
    # cores of both signs, a zero column and a column twice in a full core,
    # one group far larger than the others; with couplings, and without a
    # diagonal, where the scale is ‖A‖'s bound.
    rng = Xoshiro(1231)
    RealT = real(T)
    sizes = [4, 4, 3, 6]
    n = sum(sizes)
    for couplings in (false, true), diagonal in (true, false)
        groups = LowRank[
            LowRank(rnd(rng, T, m, 2) .* exp2(k == 3 ? 12 : 0),
                    rnd(rng, T, 2), Matrix(Diagonal(RealT[1.5, -0.5]));
                    support = [k]) for (k, m) in enumerate(sizes)]
        U = rnd(rng, T, sizes[2] + sizes[3], 4)
        U[:, 2] .= 0
        U[:, 4] .= U[:, 1]
        C = rnd(rng, T, 4, 4)
        push!(groups, LowRank(U, rnd(rng, T, 4), (C .+ C') ./ 2;
                              support = [2, 3]))
        q = B.to(Quadratic{T}(
            n; b = rnd(rng, T, n), lowRank = groups, blockSizes = sizes,
            D = diagonal ? Diagonal(RealT.(0.5 .+ rand(rng, n))) : nothing,
            couplings = couplings ?
                        [PointwiseCoupling(1, 2, rnd(rng, T, 4) ./ 8)] :
                        nothing))
        normA = RealT(normBound(q))
        pointwiseNorm = Quadratics._pointwiseNorm(q)
        dScale = pointwiseNorm > 0 ? pointwiseNorm : normA
        tolerance = ConjugateGradient(T).coreTolerance
        whole = Quadratics._compress(q, tolerance; bracket = false, normA,
                                     dMax = dScale)
        pieces = Quadratics._groupwiseCompressed(q, q.lowRank, tolerance,
                                                 normA; dMax = dScale)
        @test length(pieces) == length(whole.groups)
        @test reduce(vcat, [piece.Λ for piece in pieces]) == whole.Λhost
        @test all(isequal(Array(piece.U), Array(group.U)) &&
                  piece.support == group.support
                  for (piece, group) in zip(pieces, whole.groups))
        weights = sort(reduce(vcat, [
            abs.(whole.Λhost[group.columns]) .*
            RealT.(Quadratics._columnNorms(group.U)) .^ 2
            for group in whole.groups]); rev = true)
        @test weights[1] > 0
        # The two tests agree on either side of the two largest weights:
        # above the largest no column is stiff, and below it one is.
        for weight in weights[1:2], side in (0.999, 1.001)
            method = ConjugateGradient(
                T; stiffness = Float64(weight) / Float64(dScale) * side)
            none = Quadratics._noneStiff(method, q, normA, dScale)
            found = Quadratics._stiffColumns(method, q, normA)
            @test none == (found === nothing)
            @test weight != weights[1] || none == (side > 1)
        end
        # An equality group is left to the test of all the groups at once.
        hard = B.to(Quadratic{T}(
            n; D = Diagonal(RealT.(0.5 .+ rand(rng, n))),
            lowRank = [groups[1], Equalities(rnd(rng, T, n, 1),
                                             rnd(rng, T, 1))],
            blockSizes = sizes))
        @test !Quadratics._noneStiff(ConjugateGradient(T), hard, normA,
                                     dScale)
    end
end

DEBUGGING &&
@testset "the direct methods beyond their range, rescaled by powers of \
          two: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    real(T) <: Union{Float32, Float64} || continue
    # An indefinite quadratic with a core of one component (factored by
    # pivots, whose Schur updates multiply two of its entries): A·2ˢ beyond
    # the range, where squares of A's scale overflow (or underflow), and the
    # columns U·2ᵏ beside the core C·2⁻²ᵏ (A unchanged), where the Gram
    # matrix's squares overflow. Before, A·2ˢ gave a λ_min wrong by a factor
    # of two or three (above zero in ComplexF64) and solutions wrong by 3% to
    # 55%, every one :converged, and U·2ᵏ threw. Rescaled by powers of two
    # the results are those at the scale of one, to rounding (bit for bit in
    # Float64 for A·2ˢ; developer notes §6, "The range by powers of two").
    rng = Xoshiro(33)
    n, r = 12, 3
    RealT = real(T)
    emax = exponent(floatmax(RealT))
    M = rnd(rng, T, r, r)
    C = (M + M') / 2
    D = RealT(0.5) .+ rand(rng, RealT, n)
    U, b, W = rnd(rng, T, n, r), rnd(rng, T, n), rnd(rng, T, n, 2)
    build(s, k) = B.to(Quadratic{T}(
        n; b = b .* exp2(RealT(s)), D = Diagonal(D .* exp2(RealT(s))),
        lowRank = LowRank(U .* exp2(RealT(k)), zeros(T, r),
                          C .* exp2(RealT(s - 2k)))))
    x₀, fields₀ = solve(build(0, 0)), solve(build(0, 0), B.to(W))
    check₀ = definiteCheck(build(0, 0))
    @test check₀.λ < 0 && x₀.status === :notConcave
    a = 2 * ((3 * Quadratics._rangeLimit(RealT)) ÷ 8)
    close(x, y) = norm(x - y) <= 100 * eps(RealT) * norm(y)
    for (s, k) in ((a, 0), (-a, 0), (0, (emax - 3) ÷ 2))
        q = build(s, k)
        # The rescaling centres A's scales: 2⁻ᵃ takes A·2ˢ back to about one.
        iszero(k) && @test abs(Quadratics._rangeExponent(q) - s) <= 2
        x, fields, check = solve(q), solve(q, B.to(W)), definiteCheck(q)
        @test x.status === x₀.status && close(Array(x.x), Array(x₀.x))
        @test close(Array(fields.x) .* exp2(RealT(s)), Array(fields₀.x))
        @test close(ldexp(check.λ, -s), check₀.λ) &&
              check.bracket[1] <= check.λ <= check.bracket[2]
        @test check.negativeCount == check₀.negativeCount
        @test definiteCheck(q; method = InertiaCount(T)).status === :notConcave
        # By the merged solve, which takes the rescaled quadratic, and its
        # counts, the same.
        merged = solve(q; method = DirectSolve(T; merged = true))
        @test haskey(merged.details, :merged)
        @test merged.status === x.status && close(Array(merged.x), Array(x₀.x))
        @test definiteCheck(q; method = InertiaCount(T; merged = true)
                            ).status === :notConcave
        # A shift that a count is asked for is in q's scale too.
        raised = weightedSum([1, 1], [q, B.to(Quadratic{T}(
            n; D = Diagonal(fill(RealT(ldexp(-2 * check₀.λ, s)), n))))])
        @test countsAbove(method -> definiteCheck(raised; method),
                          ldexp(-check₀.λ, s), T)
    end
    # A Lagrangian's slots keep their setup unscaled: beyond the range they
    # refuse to solve.
    L = Quadratics.Lagrangian(build(a, 0),
                              Quadratics.DiagonalFamily(ones(n), zeros(n),
                                                        ones(n);
                                                        label = :equality);
                              multipliers = [1.0])
    Quadratics.assemble!(L, 1)
    @test_throws ArgumentError Quadratics.solve!(L, 1)
    # With the merged solve asked for too: it leaves such a slot to them.
    @test_throws "rescale the objective" Quadratics.solve!(
        L, 1; method = DirectSolve(T; merged = true))
end

@testset "a quadratic without factor groups beyond the direct methods' range \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # A diagonal, alone and with pairs, at scales whose squares leave the
    # type: the results are those at the scale of one, bit for bit.
    rng, R, n = Xoshiro(34), real(T), 4
    D, ξ = R.(1 .+ rand(rng, 2n)), rnd(rng, T, n) ./ 4
    b, W = rnd(rng, T, 2n), rnd(rng, T, 2n, 2)
    far = 2 * ((3 * Quadratics._rangeLimit(R)) ÷ 8)
    for pairs in (false, true)
        at(s) = B.to(Quadratic{T}(
            2n; b = b .* exp2(R(s)), D = Diagonal(D .* exp2(R(s))),
            blockSizes = [n, n], couplings = pairs ?
                [PointwiseCoupling(1, 2, 1:n, 1:n, ξ .* exp2(R(s)))] : []))
        here(s) = (solve(at(s)), solve(at(s), B.to(W .* exp2(R(s)))),
                   definiteCheck(at(s)))
        x, fields, check = here(0)
        @test check.negativeCount == 0 && x.status === :converged
        for s in (far, -far)
            xₛ, fieldsₛ, checkₛ = here(s)
            @test Array(xₛ.x) == Array(x.x) && xₛ.status === x.status
            @test Array(fieldsₛ.x) == Array(fields.x)
            @test checkₛ.bracket == ldexp.(check.bracket, s) &&
                  checkₛ.negativeCount == 0
        end
    end
end

@testset "a check where one group's core on another's columns leaves the \
          range ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # Every group is within the range and its term of order one, but the
    # second one's core times the square of the first one's columns is not:
    # the first bracket reached down to −∞, and the check threw.
    RealT = real(T)
    p = exponent(floatmax(RealT)) ÷ 4 + 2
    scale(e) = ldexp(one(RealT), e)
    group(u, e, core, support) =
        LowRank(reshape(T.(u) .* scale(e), :, 1), zeros(T, 1),
                fill(T(core), 1, 1); support)
    q = B.to(Quadratic{T}(
        3; b = ones(T, 3), D = Diagonal(ones(RealT, 3)), blockSizes = [2, 1],
        lowRank = LowRank[group([1, 1 / 2], p, scale(-2p), [1]),
                          group([1], -p - 7, -scale(2p + 13), [2]),
                          group([1, 1 / 4, 1 / 2], 0, 1 / 2, [1, 2])]))
    λ = exactEigen(q)[1][1]
    checked = definiteCheck(q; plan = blockPlan(q; path = :whole))
    @test checked.status === :converged && checked.negativeCount == 0
    @test checked.bracket[1] - 8 * ε(T) <= λ <= checked.bracket[2] + 8 * ε(T)
end

DEBUGGING &&
@testset "the scale without a diagonal is the factored part's own: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # A large core value on a short column: A = diag(±1, 10¹², 100), whose
    # ‖C‖‖U‖² is 10³⁰. With that for d_max the singular window was ±2·10¹⁶
    # in Float64, above ‖A‖, so InertiaCount and solve called A singular, and
    # its indefinite twin too (developer notes §6, "The scale without a
    # diagonal").
    RealT = real(T)
    U = Matrix{T}(Diagonal(RealT[1, 1e-9, 1e-6]))
    for (λ₁, status, solveStatus) in ((1, :definite, :converged),
                                      (-1, :notConcave, :notConcave))
        C = Matrix{T}(Diagonal(RealT[λ₁, 1e30, 1e14]))
        q = B.to(Quadratic{T}(3; b = T[1, 2, 3],
                              lowRank = LowRank(U, zeros(T, 3), C)))
        @test definiteCheck(q; method = InertiaCount(T)).status === status
        @test solve(q).status === solveStatus
    end
end

DEBUGGING &&
@testset "conjugate gradients deflate a caller's space: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    rng = Xoshiro(911)
    n, r = 40, 4
    method = ConjugateGradient(T)
    for θ in (1e-4, 1e-8)
        q, (values, vectors) = wallQuadratic(rng, T, n, r, θ)
        q = B.to(q)
        A, rhs = exactSystem(q)
        W = rnd(rng, T, n, 3)
        Wd = B.to(W)
        # The two bottom eigenvectors, and a nearby space (a field of the
        # wall sources at a nearby point would be one).
        Q = B.to(T.(vectors[:, 1:2]))
        nearby = B.to(T.(vectors[:, 1:2]) .+ T(1e-6) .* rnd(rng, T, n, 2))
        plain = solve(q, Wd; method)
        # Products resolve A's action to ε‖A‖: along the bottom eigenvector
        # that is a relative error of ε‖A‖/θ, deflated or not (in Float64
        # 1e-10 at θ = 1e-4 and 1e-6 at θ = 1e-8; measured within it).
        floor = 10 * ε(T) * normBound(q) / θ + 1e3 * ε(T)
        for space in (Q, nearby)
            fields = solve(q, Wd; method, deflation = space)
            x = solve(q; method, deflation = space)
            @test fields.status === :converged && x.status === :converged
            @test fields.residual <= 10 * method.tolerance
            @test x.residual <= 10 * method.tolerance
            @test relativeError(fields.x, A \ big.(W)) <= floor
            @test relativeError(x.x, A \ rhs) <= floor
            @test fields.iterations <= plain.iterations
            # The setup's products: the space's two columns.
            @test fields.products == 2 + 3 * (fields.iterations + 1)
            @test B.name == "CPU" || (x.x isa B.array && fields.x isa B.array)
        end
        # In Float64 the iteration takes half the steps: it no longer
        # resolves the bottom of the spectrum by rounding (8 to 13 plain, 4
        # deflated, measured).
        real(T) == Float64 &&
            @test solve(q, Wd; method, deflation = Q).iterations <=
                  max(5, plain.iterations ÷ 2)
        # The span is what counts: dependent and zero columns are dropped,
        # and a vector names a space of one.
        Qhost = T.(vectors[:, 1:2])
        padded = B.to(hcat(Qhost, 3 .* Qhost[:, 1], zeros(T, n)))
        once = solve(q, Wd; method, deflation = padded)
        @test relativeError(once.x, A \ big.(W)) <= floor
        @test once.iterations <= plain.iterations
        one = solve(q, Wd; method, deflation = B.to(Qhost[:, 1]))
        @test one.status === :converged && one.products == 1 + 3 *
                                                         (one.iterations + 1)
        # The direct solve ignores the space: bit for bit.
        @test Array(solve(q, Wd; deflation = Q).x) == Array(solve(q, Wd).x)
        @test_throws DimensionMismatch solve(q, Wd; method,
                                             deflation = B.to(zeros(T, 3)))
    end
    # A space of negative curvature proves A indefinite before any iteration:
    # the solve ends there with its unit direction, as the iteration's own
    # test would.
    q, (values, vectors) = wallQuadratic(rng, T, n, r, -1e-3)
    q = B.to(q)
    for result in (solve(q, B.to(rnd(rng, T, n, 2)); method,
                         deflation = B.to(T.(vectors[:, 1:2]))),
                   solve(q; method, deflation = B.to(T.(vectors[:, 1:2]))))
        @test result.status === :negativeCurvature
        @test result.iterations == 0
        @test rayleigh(q, result.direction) ≈ -1e-3 rtol = 1e-6
        @test within(norm(result.direction), 1) rtol = 10 * ε(T)
    end
    # Curvature that products cannot resolve proves nothing: such directions
    # are dropped, and the solve is the plain one, bit for bit.
    q, (values, vectors) = wallQuadratic(rng, T, n, r, 0.0)
    q = B.to(q)
    Wd = B.to(rnd(rng, T, n, 2))
    flat = solve(q, Wd; method, deflation = B.to(T.(vectors[:, 1:1])))
    plain = solve(q, Wd; method)
    @test Array(flat.x) == Array(plain.x) && flat.status === plain.status
    @test flat.products == plain.products + 1
end

DEBUGGING &&
@testset "conjugate gradients deflate a caller's space beside the stiff \
          columns: $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    rng = Xoshiro(912)
    n = 40
    # The 30-bit graded quadratic of the stiff columns' testset, deflated by
    # its bottom eigenvectors as well: the stiff column is held as an
    # equality, the caller's directions go to the held system's iteration
    # on its directions, and the solution keeps the held solve's accuracy.
    q = B.to(stiffQuadratic(rng, T, n, 30))
    A, rhs = exactSystem(q)
    values, vectors = exactEigen(q)
    W = rnd(rng, T, n, 2)
    method = ConjugateGradient(T; stiffness = inv(sqrt(eps())),
                               tolerance = 100 * ε(T))
    tolerance = 1e3 * ε(T)
    stiffOnly = solve(q, B.to(W); method)
    for k in (1, 3)
        space = B.to(T.(vectors[:, 1:k]))
        x = solve(q; method, deflation = space)
        fields = solve(q, B.to(W); method, deflation = space)
        @test x.status === :converged && fields.status === :converged
        @test relativeError(x.x, A \ rhs) <= tolerance
        @test relativeError(fields.x, A \ big.(W)) <= tolerance
        @test fields.iterations <= stiffOnly.iterations
        @test B.name == "CPU" || (x.x isa B.array && fields.x isa B.array)
    end
end

# A wall's face: diagonal entries δ and 1.3δ on two coordinates that the
# factored part does not touch, beside entries on [0.5, 2], and the bottom
# eigenvalue of the coupled block lowered to δ/2 along its eigenvector v (in
# BigFloat). Returns q and the near-null basis [e₁ e₂ v].
function faceQuadratic(rng, T, n, r, δ)
    RealT = real(T)
    d = RealT.(0.5 .+ 1.5 .* rand(rng, n))
    d[1:2] .= RealT.(δ .* [1.0, 1.3])
    U = rnd(rng, T, n, r) ./ RealT(sqrt(n))
    U[1:2, :] .= 0
    values, vectors = exactEigen(Quadratic{T}(
        n; D = Diagonal(d), lowRank = LowRank(U, Matrix{RealT}(I, r, r))))
    # The coupled block's bottom eigenpair is the third: e₁ and e₂ are the
    # first two.
    v = T.(vectors[:, 3])
    v[1:2] .= 0
    core = Matrix(Diagonal(vcat(ones(RealT, r),
                                -RealT(values[3] - big(δ) / 2))))
    q = Quadratic{T}(n; D = Diagonal(d), lowRank = LowRank(hcat(U, v), core))
    return q, hcat(Matrix{T}(I, n, 2), v)
end

DEBUGGING &&
@testset "deflated conjugate gradients: a preconditioner that is large on \
          the deflated space: $(B.name), $T" for B in BACKENDS,
                                                 T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    # |D|⁻¹ is 1/δ on the two coordinates of the face, which the space
    # deflates, and the right-hand sides lie in its image but for parts of
    # 10⁻⁵ to 10⁻⁷: the coarse solve leaves the rest with a part along the
    # space at the rounding of the coarse matrix, ε‖A‖/δ of what it removed.
    # The recurrence's inner products once took that part times 1/δ for
    # most of eᴴM⁻¹e, a first step far too long (in Float64 35 to 1000
    # iterations, the limit, on twelve such quadratics, against 15 to 21
    # without the preconditioner); from the projected M⁻¹e they are the
    # line search's, and the preconditioner helps as it should (5 to 8).
    n, r, δ = 24, 3, 1e-8
    for seed in (1, 5, 8, 10)
        rng = Xoshiro(seed)
        q, basis = faceQuadratic(rng, T, n, r, δ)
        A = exactSystem(q)[1]
        space = B.to(basis * rnd(rng, T, 3, 3))
        G = reduce(hcat, [basis * ones(T, 3) .+ T(η) .* rnd(rng, T, n)
                          for η in (1e-5, 1e-6, 1e-7)])
        q = B.to(q)
        results = map((:diagonal, :none)) do preconditioner
            method = ConjugateGradient(T; preconditioner)
            result = solve(q, B.to(G); method, deflation = space)
            @test result.status === :converged
            @test result.residual <= 10 * method.tolerance
            # Products resolve A's action along the space to ε‖A‖, a
            # relative error of ε‖A‖/(δ/2) in the solution.
            @test relativeError(result.x, A \ big.(G)) <=
                  20 * ε(T) * normBound(q) / δ + 1e3 * ε(T)
            @test B.name == "CPU" || result.x isa B.array
            result
        end
        @test results[1].iterations <= results[2].iterations
    end
end

DEBUGGING &&
@testset "conjugate gradients: columns of the factored part in the \
          preconditioner: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # M = P + U₁Λ₁U₁ᴴ, the pointwise part with columns of the factored
    # part kept, signed, applied by the direct solve of that thinned
    # quadratic and taken under its count (developer notes §7, "Columns in
    # the preconditioner"). A diagonal, alone and beside couplings, under
    # four positive columns and three small negative ones; with `flip`,
    # that many diagonal entries made negative, each under a positive
    # column of its own that makes A definite all the same.
    rng = Xoshiro(2291)
    RealT = real(T)
    tolerance = ConjugateGradient(T).tolerance
    n, sizes = 24, [8, 8, 8]
    Λ = RealT[40, 30, 20, 10]
    function instance(structure, flip)
        d = RealT.(1 .+ rand(rng, n))
        Up = rnd(rng, T, n, 4)
        for i in 1:flip
            d[i] = -d[i]
            Up[:, i] .= 0
            Up[i, i] = 2
        end
        Un = rnd(rng, T, n, 3) ./ RealT(4 * sqrt(n))
        couplings = structure === :none ? nothing :
            [PointwiseCoupling(1, 3, [2, 5], [3, 7], rnd(rng, T, 2) ./ 4)]
        parts = (; D = d, couplings, blockSizes = sizes)
        groups = [LowRank(Up, zeros(T, 4), Matrix(Diagonal(Λ))),
                  LowRank(Un, zeros(T, 3),
                          Matrix(Diagonal(-RealT[1, 2, 3] ./ 10)))]
        return Quadratic{T}(n; b = rnd(rng, T, n), parts..., lowRank = groups),
               Quadratic{T}(n; parts...), Up
    end
    # M⁻¹ as conjugate gradients with `method` apply it, on the host, and
    # the setup it comes from.
    function applied(method, q)
        workspace = Workspace()
        setup = Quadratics._cgSetup(method, q, workspace)
        E = B.to(Matrix{T}(I, n, n))
        Z = similar(E, Quadratics._preconditionedEltype(setup, E), size(E)...)
        Quadratics._precondition!(Z, E, setup, q, workspace)
        @test B.name == "CPU" || Z isa B.array
        return Array(Z), setup
    end
    for structure in (:none, :pairs), flip in (0, 3)
        host, pointwise, Up = instance(structure, flip)
        q = B.to(host)
        # The reference: the stored parts in BigFloat. The columns a number
        # keeps are those of the largest shares Λᵢ‖uᵢ‖², the positive ones
        # first.
        shares = Λ .* vec(sum(abs2, Up; dims = 1))
        byShare = sortperm(shares; rev = true)
        A, P, x, κ = exactly(T) do
            (A, b), P = exactSystem(host), exactSystem(pointwise)[1]
            values = hermitianEigenvalues(JuliaBackend(), Hermitian(A))
            A, P, A \ b, Float64(values[end] / values[1])
        end
        @test 0 < κ < Inf
        # M with the positive columns `kept`, and with every column, the
        # negative ones too, where `every`: A itself.
        thinned(kept, every) = exactly(T) do
            U = big.(Up[:, kept])
            M = every ? A : P + U * Diagonal(big.(Λ[kept])) * U'
            M, hermitianEigenvalues(JuliaBackend(), Hermitian(M))
        end
        plain = solve(q; method = ConjugateGradient(T))
        # (A number beyond the positive columns takes negative ones too,
        # by share: all seven at nine.)
        for (rule, kept, every) in ((:positive, 1:4, false),
                                    (2, byShare[1:2], false),
                                    (0, Int[], false), (4, 1:4, false),
                                    (9, 1:4, true))
            method = ConjugateGradient(T; preconditionerColumns = rule)
            M, values = thinned(kept, every)
            H, setup = applied(method, q)
            result = solve(q; method)
            @test result.status === :converged &&
                  relativeError(result.x, x) <= 1e3 * κ * tolerance
            if values[1] < 0
                # Refused by its count: the preconditioner is the one
                # without the option, and so is the solve, bit for bit.
                @test setup.columns === :refused
                @test result.details ==
                      (; preconditionerColumns = :refused) &&
                      Array(result.x) == Array(plain.x) &&
                      result.iterations == plain.iterations
                continue
            end
            @test setup.columns.kept == (every ? 7 : length(kept)) &&
                  setup.columns.negativeCount == 0
            exact = exactly(() -> inv(M), T)
            condition = Float64(values[end] / values[1])
            @test norm(H .- exact) <= 1e3 * ε(T) * condition * norm(exact)
            @test result.details.preconditionerColumns ==
                  (; kept = setup.columns.kept, negativeCount = 0)
            # With the positive columns kept, A − M is the three negative
            # columns: four steps in exact arithmetic; with every column,
            # M is A.
            rule === :positive && @test result.iterations <= 5
            every && @test result.iterations <= 2
        end
        # The stiff columns' test at a stiffness that the positive columns
        # pass and the negative ones do not; no preconditioner of the
        # pointwise part, none with columns.
        _, setup = applied(ConjugateGradient(T; stiffness = 5,
                                             preconditionerColumns = :stiff),
                           q)
        @test setup.columns.kept == 4 && setup.columns.negativeCount == 0
        _, setup = applied(ConjugateGradient(T; preconditioner = :none,
                                             preconditionerColumns =
                                                 :positive), q)
        @test setup.columns === :refused
        @test applied(ConjugateGradient(T), q)[2].columns === nothing
    end
    @test_throws ArgumentError ConjugateGradient(T; preconditionerColumns =
                                                     :diagonal)
    @test_throws ArgumentError ConjugateGradient(T; preconditionerColumns =
                                                     -1)
end

@testset "conjugate gradients: columns in the preconditioner of a \
          quadratic that a block plan splits: $(B.name), $T" for
        B in BACKENDS, T in machineTypes(B)
    # The kept columns stay in their groups, so that the thinned
    # quadratic's setup is the direct methods' by its block plan (developer
    # notes §7, "The set-up by the block plan"): by chunks, with a border
    # where columns on every block are kept (`wide`). M⁻¹ and the solve
    # against the stored parts; M's count where the diagonal has large
    # negative entries, each in a chunk of its own, by the chunks' counts
    # or through the border; and no preconditioner where M is singular (a
    # zero diagonal on a block that fewer columns touch than it has
    # coordinates) or has eigenvalues within the window of zero (a faint
    # one there), alone or beside the negative entries.
    rng = Xoshiro(6113)
    tolerance = ConjugateGradient(T).tolerance
    method = ConjugateGradient(T; preconditionerColumns = :positive)
    package(host) = Quadratics._columnsPreconditioner(
        method, B.to(host.q), Workspace(), normBound(host.q))
    condition(M) = (values = eigvals(Hermitian(ComplexF64.(M)));
                    values[end] / values[1])
    for wide in (false, true)
        host = splitQuadratic(rng, T; wide)
        q, n = B.to(host.q), host.q.n
        workspace = Workspace()
        setup = Quadratics._cgSetup(method, q, workspace)
        kept = setup.columns
        @test kept.setup isa Quadratics._ChunkedSetup &&
              (kept.setup.border !== nothing) == wide
        @test kept.kept == host.positive && kept.negativeCount == 0
        E = B.to(rnd(rng, T, n, 3))
        Z = similar(E, Quadratics._preconditionedEltype(setup, E), size(E)...)
        Quadratics._precondition!(Z, E, setup, q, workspace)
        @test B.name == "CPU" || Z isa B.array
        # M is A less the column left out.
        x, exact, κA, κM = exactly(T) do
            A, b = exactSystem(host.q)
            U, C = big.(host.left.U), big.(host.left.C)
            M = A .- U * C * U'
            A \ b, M \ big.(Array(E)), condition(A), condition(M)
        end
        @test 0 < κA < Inf && 0 < κM < Inf
        @test relativeError(Z, exact) <= 1e3 * ε(T) * κM
        result = solve(q; method)
        @test result.status === :converged && result.iterations <= 4 &&
              relativeError(result.x, x) <= 1e3 * κA * tolerance
        @test result.details.preconditionerColumns ==
              (; kept = host.positive, negativeCount = 0)
        flipped = package(splitQuadratic(rng, T; wide, flips = 3))
        @test flipped.setup isa Quadratics._ChunkedSetup &&
              flipped.setup.status === :notConcave &&
              flipped.negativeCount == 3
        @test package(splitQuadratic(rng, T; wide, empty = true)) === nothing
        @test package(splitQuadratic(rng, T; wide, flips = 3,
                                     empty = true)) === nothing
        faint = splitQuadratic(rng, T; wide, flips = 3, faint = true)
        @test package(faint) === nothing
        if !wide
            # Only the chunks' own counts refuse it: M's setup has the
            # count, the faint chunk's certified, and the composed status
            # is the negative chunks', which says nothing of that one.
            M = Quadratic{T}(n; faint.parts...,
                             lowRank = faint.groups[1:end-1])
            direct = DirectSolve(T; method.coreTolerance, method.pointwise)
            setup = Quadratics._directSetup(direct, B.to(M), Workspace(),
                                            blockPlan(M))
            @test setup isa Quadratics._ChunkedSetup &&
                  setup.border === nothing &&
                  setup.status === :notConcave && setup.negativeCount == 3
            @test first(setup.setups).status === :singular
        end
    end
end

DEBUGGING &&
@testset "conjugate gradients: a curvature's sign, resolved or not \
          ($(B.name))" for B in REAL_BACKENDS
    # A = diag(1, −1): the first direction is |D|⁻¹b.
    method = ConjugateGradient()
    clear = solve(B.to(Quadratic(2; b = [1.0, 2.0], D = [1.0, -1.0])); method)
    @test clear.status === :negativeCurvature
    @test Array(clear.direction) ≈ [1, 2] ./ sqrt(5) rtol = 10 * eps()
    # pᴴAp = 1 − 1 = 0: no proof either way.
    flat = solve(B.to(Quadratic(2; b = [1.0, 1.0], D = [1.0, -1.0])); method)
    @test flat.status === :unresolvedCurvature && flat.direction === nothing
end

DEBUGGING &&
@testset "conjugate gradients: the curvature split on a column of given \
          right-hand sides ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A stop on the curvature tells a negative one, which proves A
    # indefinite, from one within rounding of zero, which proves nothing
    # (`_curvatureStop`). With v = (1, 1)/√2 and w = (1, −1)/√2:
    # A = I − vvᵀ is singular along v, where the second direction from
    # G = (1, 0) points, and A = I + 2wwᵀ − 2vvᵀ is indefinite along v, G's
    # direction. Both have a unit diagonal, so the Jacobi preconditioner
    # changes nothing.
    RealT = real(T)
    v = RealT[1, 1] ./ sqrt(RealT(2))
    w = RealT[1, -1] ./ sqrt(RealT(2))
    singular = Quadratic{T}(2; D = Diagonal(ones(RealT, 2)),
                            lowRank = LowRank(T.(reshape(v, 2, 1)),
                                              zeros(T, 1), -ones(RealT, 1, 1)))
    indefinite = Quadratic{T}(2; D = Diagonal(ones(RealT, 2)),
                              lowRank = LowRank(T.([w v]), zeros(T, 2),
                                                RealT[2 0; 0 -2]))
    method = ConjugateGradient(T)
    for (q, g, status) in ((singular, T[1, 0], :unresolvedCurvature),
                           (indefinite, T[1, 1], :negativeCurvature))
        q, G = B.to(q), B.to(reshape(g, 2, 1))
        workspace = Workspace()
        setup = Quadratics._cgSetup(method, q, workspace)
        result = Quadratics._cgIteration!(B.to(zeros(T, 2, 1)), setup,
                                          method, q, G, workspace)
        @test result.status === status
        @test (result.direction === nothing) ==
              (status === :unresolvedCurvature)
    end
end

DEBUGGING &&
@testset "conjugate gradients: the block of active columns \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Only the active columns are multiplied: a column that stops leaves the
    # block, and the block's last column takes its place (`_cgIteration!`,
    # developer notes §10). Solved together, each column gives the results
    # of the column solved beside a zero column, which is never multiplied
    # (a last active column goes beside a stale one either way), to
    # rounding, each iterate in its own column, and the block holds, at each
    # iteration, the columns that have not stopped yet. The quadratic has
    # pairs (blocks 1 and 2), chains of three (blocks 3 to 5) and a free
    # block 6 that U misses, where the preconditioner is A: the two columns
    # on block 6 stop after one step, while the others iterate.
    rng = Xoshiro(344)
    RealT = real(T)
    k = 8
    n = 6k
    d = 1 .+ rand(rng, n)
    rows(b) = (b - 1)*k+1:b*k
    ξ(a, b) = T.(0.4 .* sqrt.(d[rows(a)] .* d[rows(b)]) .*
                 sign.(randn(rng, k)))
    U = rnd(rng, T, n, 3) .* transpose([0.1, 1.0, 10.0])
    U[rows(6), :] .= 0
    q = B.to(Quadratic{T}(n; D = Diagonal(RealT.(d)),
                          couplings = [PointwiseCoupling(1, 2, ξ(1, 2)),
                                       PointwiseCoupling(3, 4, ξ(3, 4)),
                                       PointwiseCoupling(4, 5, ξ(4, 5))],
                          lowRank = LowRank(U, zeros(T, 3),
                                            Matrix{RealT}(I, 3, 3)),
                          blockSizes = fill(k, 6)))
    onFree = [false, true, false, false, true, false, false]
    c = length(onFree)
    G = rnd(rng, T, n, c)
    G[setdiff(1:n, rows(6)), onFree] .= 0
    method = ConjugateGradient(T)
    # The setup in one workspace and the solve in another, whose arrays are
    # then the solve's alone.
    function solved(columns)
        setupWorkspace, solveWorkspace = Workspace(), Workspace()
        setup = Quadratics._cgSetup(method, q, setupWorkspace)
        iterates = similar(q.D.diag, T, size(columns)...)
        solution = Quadratics._cgIteration!(iterates, setup, method, q,
                                            B.to(columns), solveWorkspace)
        return solution, Array(iterates), solveWorkspace
    end
    result, Z, workspace = solved(G)
    @test result.status === :converged && result.direction === nothing
    stopped = zeros(Int, c)
    for j in 1:c
        alone, Zalone, _ = solved([G[:, j] zeros(T, n)])
        @test alone.status === :converged
        stopped[j] = alone.iterations
        # On LAPACK the block's products round by its width, and the
        # iterates drift apart by that rounding over the iterations: there
        # they agree to the solve's tolerance.
        @test Z[:, j] ≈ Zalone[:, 1] rtol =
            onFaer() ? 1e3 * eps(RealT) : 1e3 * method.tolerance
        @test iszero(Zalone[:, 2])
    end
    @test all(stopped[onFree] .== 1) && minimum(stopped[.!onFree]) > 2
    @test result.iterations == maximum(stopped)
    # A column is multiplied until it stops (a last one beside a stale one).
    @test result.products ==
          sum(max(count(>=(i), stopped), 2) for i in 1:result.iterations)
    @test Array(applyA(q, B.to(Z))) ≈ G rtol = 1e3 * method.tolerance
    # The block's arrays in the workspace keep every column, one of each
    # role, whatever the block's size.
    blockArrays = [key for key in keys(workspace.arrays)
                   if first(key) in (:preconditionerInner, :sparseRows)]
    @test length(blockArrays) == 2 &&
          all(key -> key[3][2] == c, blockArrays)
end

# =============================================================================
# Iterative eigenvalue methods
# =============================================================================

# A quadratic with a moderate spectrum (bottom gaps not tiny against ‖A‖), on
# which every iterative method converges in a modest number of products.
function moderateQuadratic(rng, T, n)
    M = rnd(rng, T, 2, 2)
    d = real(T).(range(1, 3; length = n)) .+ real(T).(0.01 .* rand(rng, n))
    return Quadratic{T}(n; D = Diagonal(d),
                        lowRank = LowRank(rnd(rng, T, n, 2) ./ sqrt(n),
                                          Hermitian(M + M')))
end

const ITERATIVE_METHODS = [
    ("Lanczos, none", T -> PreconditionedLanczos(T; preconditioner = :none)),
    ("Lanczos, diagonal", T -> PreconditionedLanczos(T)),
    ("Lanczos, one column", T -> PreconditionedLanczos(T; blockSize = 1)),
]

DEBUGGING &&
@testset "iterative definiteCheck against direct: \
          $(B.name), $T, $name" for B in BACKENDS,
                                    T in precisionTypes(B),
                                    (name, makeMethod) in ITERATIVE_METHODS
    # see the Twice64 testset
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    rng = Xoshiro(60)
    n = 24
    q = B.to(moderateQuadratic(rng, T, n))
    direct = definiteCheck(q)
    method = makeMethod(T)
    result = definiteCheck(q; method)
    @test result.status === :converged
    @test result.negativeCount === nothing
    @test B.name == "CPU" || result.w isa B.array
    # Ritz values lie above λ_min, by at most the residual.
    @test -100 * ε(T) * normBound(q) <=
          result.λ - direct.λ <=
          10 * method.tolerance * normBound(q)
    @test result.residual <= 10 * method.tolerance
    @test within(norm(Array(result.w)), 1) rtol = 100 * ε(T)
    @test result.products > result.iterations
end

DEBUGGING &&
@testset "iterative definiteCheck: clustered \
          bottom spectrum and warm starts" begin
    # A cluster of K + 1 = 3 eigenvalues within 1e-9 at the bottom, as near the
    # optimum where the fields settle into the null space of A_λ.
    rng = Xoshiro(61)
    n = 60
    d = vcat(1 .+ 1e-9 .* rand(rng, 3), 2 .+ rand(rng, n - 3))
    U = randn(rng, n, 2) .* vcat(zeros(3), ones(n - 3)) ./ sqrt(n)
    q = Quadratic(n; D = Diagonal(d), lowRank = LowRank(U, [1.0 0; 0 2.0]))
    direct = definiteCheck(q)
    @test direct.λ ≈ minimum(d) rtol = 1e-15
    # a perturbed cluster basis
    warm = vcat(Matrix(1.0I, 3, 3), 1e-3 .* randn(rng, n - 3, 3))
    for method in (PreconditionedLanczos(),
                   PreconditionedLanczos(; preconditioner = :none))
        cold = definiteCheck(q; method)
        hot = definiteCheck(q; method, warmStart = warm)
        @test cold.status === :converged && hot.status === :converged
        @test abs(hot.λ - direct.λ) <= 10 * method.tolerance * normBound(q)
        # The warm start helps: it takes no more outer iterations. The
        # products are not compared: the cluster's runs end where rounding
        # says, and the start of three warm columns costs three products
        # where a cold block's costs two. On faer the cold start took 39
        # products in 5 iterations and the warm one 25 in 3 at Julia's
        # default optimization level, and at -O1, the level of a push's
        # tests, 30 in 4 against 33 in 3. On LAPACK the cold start took 27
        # to 60 products by OpenBLAS's kernels for the processor and the
        # warm one 23 to 60, sometimes more than the cold one (31 against
        # 27), and no claim is made there.
        @test !onFaer() || hot.iterations <= cold.iterations
        # The eigenvector lies in the cluster.
        @test norm(hot.w[4:end]) <=
              10 * method.tolerance * normBound(q) / (2 - 1)
    end
    # A warm start with more columns than the block is reduced by Rayleigh–Ritz.
    result = definiteCheck(q; method = PreconditionedLanczos(; blockSize = 2),
                           warmStart = hcat(warm, randn(rng, n, 4)))
    @test result.status === :converged && abs(result.λ - direct.λ) <= 1e-9
    @test_throws DimensionMismatch definiteCheck(
        q; method = PreconditionedLanczos(), warmStart = randn(n + 1, 2))
end

DEBUGGING &&
@testset "the split certificate: tight where Lanczos's bracket is not: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    rng = Xoshiro(913)
    n, r = 60, 4
    method = SplitLanczos(T)
    for θ in (1e-6, 1e-9)
        q, (values, vectors) = wallQuadratic(rng, T, n, r, θ)
        q = B.to(q)
        λmin, normA = values[1], normBound(q)
        # A start from the bottom eigenvectors, perturbed, and none.
        start = B.to(T.(vectors[:, 1:2]) .+ T(1e-4) .* rnd(rng, T, n, 2))
        for warmStart in (nothing, start)
            result = definiteCheck(q; method, warmStart)
            lower, upper = result.bracket
            @test result.status === :converged
            # A lower bound, short of λ_min by the products' allowance
            # (100ε‖A‖ per direction) and Kato and Temple's ‖b₁‖²/γ: 4e-12
            # at θ = 1e-9 in Float64, 0.4% of λ_min, where Lanczos's own
            # lower end is below zero.
            @test lower <= λmin
            @test λmin - lower <= 300 * ε(T) * normA + 1e-3 * θ
            @test upper >= λmin - 100 * ε(T) * normA
            @test result.λ == upper
            # Never below the lower end of its own Lanczos run (the same
            # start and random draws as this one).
            @test lower >= definiteCheck(q; method = method.lanczos,
                                         warmStart).bracket[1]
            @test within(norm(result.w), 1) rtol = 100 * ε(T)
            # The upper end is a Rayleigh quotient from products, rounded
            # at ε‖A‖ as Lanczos's is.
            @test within(rayleigh(q, result.w), upper) atol = 100 * ε(T) * normA
            split = result.details.split
            @test split.γ <= values[2] && split.γ > 0.5 * values[2]
            @test length(split.θ) == size(split.Q, 2) >= 1
            @test B.name == "CPU" || (result.w isa B.array &&
                                      split.Q isa B.array)
        end
        if real(T) == Float64 && θ == 1e-9
            plain = definiteCheck(q; method = PreconditionedLanczos(
                T; signCounts = false))
            @test plain.bracket[1] < 0 < definiteCheck(q; method).bracket[1]
        end
    end
    # A Ritz value below the allowance proves A indefinite: no split, and
    # the bracket is the Lanczos run's.
    q, (values, vectors) = wallQuadratic(rng, T, n, r, -1e-6)
    result = definiteCheck(B.to(q); method)
    @test result.bracket[1] <= result.bracket[2] < 0
    @test result.details.split.γ == -Inf
    @test within(result.λ, values[1]) rtol = 1e-6
    # Products cannot resolve λ_min below the allowance: nothing certified.
    q, (values, vectors) = wallQuadratic(rng, T, n, r, 0.0)
    @test definiteCheck(B.to(q); method).bracket[1] < 0
end

DEBUGGING &&
@testset "the split certificate: a pair at the wall" begin
    # Two eigenvalues near the wall, the second within Lanczos's resolution
    # of the first: the cluster of Lanczos's vector leaves the second to the
    # lifted run, whose bound γ falls below θ₁ (0.82 θ₁ measured), and the
    # lifted run's vector joins the cluster.
    rng = Xoshiro(914)
    n = 50
    Qr = Matrix(qr(randn(rng, n, 3)).Q)[:, 1:3]
    for (λs, augmented) in (([1e-9, 1.0001e-9, 0.3], true),
                            ([1e-7, 1e-5, 1e-3], false))
        q = Quadratic(n; D = Diagonal(ones(n)),
                      lowRank = LowRank(Qr, Matrix(Diagonal(λs .- 1))))
        result = definiteCheck(q; method = SplitLanczos())
        @test result.status === :converged
        @test (result.details.split.augmentations > 0) == augmented
        @test λs[1] * (1 - 1e-3) <= result.bracket[1] <= λs[1]
        @test result.bracket[2] ≈ λs[1] rtol = 1e-6
    end
end

DEBUGGING &&
@testset "the split certificate at a wall's face: the warm start's \
          cluster" begin
    # Ten eigenvalues at the bottom (a wall's face), below what a Lanczos
    # run on the lifted operator resolves once one of them is left out, and
    # more than Lanczos's vector and the augmentations cover one at a time.
    # A dual loop's fields, one step of inverse iteration from its sources,
    # span them: as a warm start they seed the cluster, which then holds the
    # face, and the bound is tight. Without them it is valid only.
    rng = Xoshiro(915)
    n, k = 60, 10
    Qr = Matrix(qr(randn(rng, n, k)).Q)[:, 1:k]
    λs = sort(1e-11 .* (1 .+ 4 .* rand(rng, k)))
    q = Quadratic(n; D = Diagonal(ones(n)),
                  lowRank = LowRank(Qr, Matrix(Diagonal(λs .- 1))))
    A⁻¹ = Qr * Diagonal(1 ./ λs) * Qr' + (I - Qr * Qr')
    fields = A⁻¹ * randn(rng, n, k + 2)
    method = SplitLanczos()
    seeded = definiteCheck(q; method, warmStart = fields)
    split = seeded.details.split
    @test split.start === :seeded && length(split.θ) >= k
    @test split.γ > 0.5
    # Short of λ_min by the products' allowance, 100ε‖A‖√k (1% of λ_min
    # here), and Kato and Temple's ‖b₁‖²/γ.
    allowance = 100 * eps() * normBound(q) * sqrt(length(split.θ))
    @test 0 <= λs[1] - seeded.bracket[1] <= 2 * allowance + 1e-3 * λs[1]
    @test seeded.bracket[2] ≈ λs[1] rtol = 1e-3
    for warmStart in (nothing, fields[:, 1:1])
        plain = definiteCheck(q; method, warmStart)
        @test plain.bracket[1] <= λs[1]
        @test plain.bracket[1] >= definiteCheck(
            q; method = method.lanczos, warmStart).bracket[1]
    end
end

DEBUGGING &&
@testset "the split certificate below the products' resolution: the \
          counts' bracket stands" begin
    # The corner of "preconditioned Lanczos: the sign by structured counts":
    # λ_min = 4·10⁻¹⁹ under ‖A‖ ≈ 10¹⁴, where a product's rounding is ten
    # orders above λ_min. The cluster's Ritz values are that rounding, and
    # from a warm start the smallest falls below the lower end that the
    # Lanczos run's counts certified, of either sign: the result is then the
    # Lanczos run's, whose bracket holds λ_min, and never one inverted.
    rng = Xoshiro(916)
    n = 12
    s = collect(1.0:n) .* 2.0^20
    q = Quadratic(n; D = fill(4e-19, n), lowRank = LowRank(s, 0.0))
    λexact = Float64(exactEigen(q)[1][1])
    method = SplitLanczos(;
                          lanczos = PreconditionedLanczos(; signCounts = true))
    window = method.lanczos.singularTolerance * 4e-19
    fellBack = 0
    # Six warm starts, and one from a sweep of 200 (on Julia 1.13) whose
    # cluster's smallest Ritz value, 2.6·10⁻¹⁹, lies between the counts'
    # lower end and λ_min, below the first run's upper end: a count finds
    # nothing below it, and the first run's ends stand.
    starts = [(randn(rng, n, 3), Xoshiro(trial)) for trial in 1:6]
    push!(starts, (randn(Xoshiro(10_054), n, 3), Xoshiro(54)))
    for (warmStart, trialRng) in starts
        result = definiteCheck(q; method, warmStart, rng = trialRng)
        lower, upper = result.bracket
        # Both ends hold λ_min to the counts' window: the upper one the
        # cluster's where the first run's upper end or a count confirms it,
        # and the first run's where a count contradicts it.
        @test window <= lower && lower - window <= λexact <= upper + window
        @test lower <= result.λ <= upper
        fellBack += result.details.split.θ[1] < lower
    end
    @test fellBack > 0
end

DEBUGGING &&
@testset "the split's bound and correction against dense references" begin
    rng = Xoshiro(915)
    # _splitBound is the bottom of M = [diag(θ) Bᴴ; B γI], with ‖B‖² from
    # BᴴB: against M's eigenvalues, with B of k columns in n = k + 3 rows.
    for k in (1, 3), trial in 1:20
        θ = sort(10 .^ (-3 .* rand(rng, k)))
        γ = 2.0 + rand(rng)
        B = 0.5 .* randn(rng, k + 3, k)
        M = [Diagonal(θ) B'; B γ*I(k + 3)]
        bound = Quadratics._splitBound(θ, Matrix(1.0I, k, k), B' * B, γ)
        @test bound ≈ eigmin(Symmetric(M)) atol = 1e-12
    end
    @test Quadratics._splitBound([1.0], ones(1, 1), zeros(1, 1), -Inf) == -Inf
    # The search (`_schurBound`, `_bracketedBound`): every point returned
    # is met, and it ends within the resolution of a point that is not. A
    # split of one column has its bound in closed form, the root of the
    # 2 × 2 norms: the search starts there and ends in a few evaluations,
    # far from the pole γ, beside it and with γ below θ₁.
    counted(margin, count) = x -> (count[] += 1; margin(x))
    for RealT in (Float64, BigFloat), (θ, γ, b²) in
        ((1.0, 3.0, 0.25), (1.0, 1.0 + 1e-9, 1e-12), (2.0, 1.0, 1e-20))
        θ, γ, b² = RealT(θ), RealT(γ), RealT(b²)
        root = ((θ + γ) - sqrt((γ - θ)^2 + 4b²)) / 2
        resolution = 2 * eps(RealT) * max(θ, γ)
        count = Ref(0)
        margin = counted(ℓ -> ℓ >= γ ? RealT(-Inf) :
                              (θ - ℓ) - b² / (γ - ℓ), count)
        bound = Quadratics._schurBound(margin, θ, γ, b², max(θ, γ))
        evaluations = count[]
        @test margin(bound) >= 0
        @test within(bound, root; atol = 8 * resolution)
        @test evaluations <= 8
        # From a guess far below, the same bound.
        far = Quadratics._bracketedBound(margin, min(θ, γ) - 4, min(θ, γ),
                                         resolution, γ)
        @test margin(far) >= 0 && within(far, root; atol = 8 * resolution)
    end
    # Whatever the margin, the bisection's count of evaluations at the
    # most, beyond the secant's steps: on a step, which no secant reads.
    for edge in (0.3, 1 - 1e-13, 1e-9 - 1), secantSteps in (0, 20)
        count = Ref(0)
        step = counted(x -> x <= edge ? 1.0 : -1e200, count)
        resolution = 2 * eps()
        bound = Quadratics._bracketedBound(step, -1.0, 1.0, resolution, 1.0;
                                           secantSteps)
        @test bound <= edge && edge - bound <= resolution
        @test count[] <= secantSteps + ceil(Int, log2(2 / resolution)) + 3
    end
    # A margin that is met in pieces: the point returned is met.
    pieces(x) = isodd(floor(Int, 8x)) ? 1.0 : -1.0
    bound = Quadratics._bracketedBound(pieces, 0.2, 0.8, 2 * eps(), 1.0)
    @test pieces(bound) >= 0
    # The guess lowered until it is met, from a point where the margin is
    # short and from the pole, where it is not finite; hi itself where it
    # is met; the guess where hi is not above it; nothing where no point is
    # met.
    lowered = Quadratics._bracketedBound(x -> -1.0 - x, 5.0, 6.0, 2 * eps(),
                                         7.0)
    @test lowered <= -1 && -1 - lowered <= 2 * eps()
    beside = Quadratics._bracketedBound(x -> x < 1 ? 2.0 - x : -Inf, 1.0,
                                        1.0, 2 * eps(), 1.0)
    @test beside < 1 && 1 - beside <= 2 * eps()
    @test Quadratics._bracketedBound(x -> 1.0, 0.0, 2.0, 2 * eps(), 3.0) ==
          2.0
    @test Quadratics._bracketedBound(x -> 1.0 - x, 0.5, 0.25, 2 * eps(),
                                     3.0) == 0.5
    @test Quadratics._bracketedBound(x -> -1.0, 0.0, 2.0, 2 * eps(), 3.0) ==
          -Inf
    # The correction bounds rᴴA⁻¹r, against the exact value in BigFloat, for
    # residuals across the cluster, along it and both.
    q, (values, vectors) = wallQuadratic(rng, Float64, 40, 3, 1e-7)
    A = exactSystem(q)[1]
    result = definiteCheck(q; method = SplitLanczos())
    split = result.details.split
    v₁ = Float64.(vectors[:, 1])
    for R in (randn(rng, 40, 2), hcat(v₁, v₁ .+ 1e-3 .* randn(rng, 40)),
              1e-9 .* randn(rng, 40, 1))
        bounds = Quadratics._splitCorrection(split, R)
        for j in axes(R, 2)
            exact = Float64(dot(big.(R[:, j]), A \ big.(R[:, j])))
            @test exact <= bounds[j]
            # Across the cluster the bound divides by γ, not by λ_min:
            # within a factor two of the exact value where the cluster's
            # part dominates or is absent.
            @test bounds[j] <= 2 * exact + 1e-30
        end
    end
end

# A = I + Q(diag(λs) − I)Qᴴ for orthonormal columns Q: the eigenvalues λs on
# their span (a wall's face, for λs near zero) and 1 on its complement.
function faceQuadratic(T, Q, λs)
    RealT = real(T)
    return Quadratic{T}(size(Q, 1); D = Diagonal(ones(RealT, size(Q, 1))),
                        lowRank = LowRank(Q, Matrix(Diagonal(
                            RealT.(λs) .- 1))))
end

# ‖A − A′‖₂ of two quadratics' operators, exactly, from their stored parts.
function exactMove(q, q′)
    values = hermitianEigen(JuliaBackend(),
                            exactSystem(q)[1] - exactSystem(q′)[1])[1]
    return max(abs(first(values)), abs(last(values)))
end

# The bottom of a quadratic's operator on the complement of the columns of
# Q, exactly (the complement's basis from a QR factorization in BigFloat).
function exactComplementBottom(q, Q)
    Qb = big.(Array(Q))
    n, k = size(Qb)
    complement = (qr(Qb).Q * Matrix{eltype(Qb)}(I, n, n))[:, k+1:n]
    A = exactSystem(q)[1]
    return hermitianEigen(JuliaBackend(), complement' * A * complement)[1][1]
end

DEBUGGING &&
@testset "the split certificate with Lanczos's vector first: \
          $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # `lanczosFirst`: a first round of Lanczos's vector alone before the
    # seeded cluster, and that start's augmentations after it (developer
    # notes §7). Three eigenvalues at the bottom on the span of Qr, 1 on its
    # complement, and a warm start of the bottom two perturbed by 10⁻³.
    rng = Xoshiro(920)
    n = 50
    RealT = real(T)
    Qr = Matrix(qr(randn(rng, n, 3)).Q)[:, 1:3]
    warmStart = B.to(T.(Qr[:, 1:2] .+ 1e-3 .* randn(rng, n, 2)))
    first, seeded = SplitLanczos(T; lanczosFirst = true), SplitLanczos(T)
    # Inside the wall: the second and third eigenvalues, within the
    # cluster's ratio of the first, keep the warm start's directions in the
    # seeded cluster, whose residuals, 10⁻³, are far from small against
    # √(θ₁γ); it spends its augmentations, where Lanczos's vector alone is
    # tight at its first round. The same bound, at a sixth of the products
    # here.
    λs = [1e-7, 1e-5, 1e-3]
    q = B.to(faceQuadratic(T, Qr, λs))
    plain = definiteCheck(q; method = seeded, warmStart, rng = Xoshiro(1))
    result = definiteCheck(q; method = first, warmStart, rng = Xoshiro(1))
    split = result.details.split
    @test split.start === :lanczos && split.augmentations == 0
    @test 2 * result.products < plain.products
    # How the seeded cluster's search ended, which is a matter of rounding
    # here: loose, and the certificate Lanczos's, or tight after a few
    # augmentations. With Lanczos's vector first it is not made.
    ended = plain.details.split
    @test (ended.seeded, ended.start) in ((:loose, :lanczos),
                                          (:tight, :seeded))
    @test split.seeded === :none
    @test (1 - first.tightness) * λs[1] <= result.bracket[1] <= λs[1]
    @test within(result.bracket[1], plain.bracket[1]) rtol = 1e-6
    @test within(result.bracket[2], λs[1]) rtol = 1e-6
    @test B.name == "CPU" || (result.w isa B.array && split.Q isa B.array)
    # At a wall's face, a pair below Lanczos's resolution of each other:
    # the first round's bound is not tight, and the seeded cluster's, which
    # holds the pair, is, at one lifted run more than the seeded start
    # alone.
    λs = [1e-9, 1.0001e-9, 0.3]
    q = B.to(faceQuadratic(T, Qr, λs))
    plain = definiteCheck(q; method = seeded, warmStart, rng = Xoshiro(1))
    result = definiteCheck(q; method = first, warmStart, rng = Xoshiro(1))
    split = result.details.split
    @test split.start === :seeded === plain.details.split.start
    @test split.seeded === :tight === plain.details.split.seeded
    @test result.products > plain.products
    @test λs[1] * (1 - 1e-3) <= result.bracket[1] <= λs[1]
    @test within(result.bracket[2], λs[1]) rtol = 1e-6
    # The start's augmentations resumed: the first round, then the rounds
    # from its cluster widened by its lifted run's vector, with one stream
    # of random draws, are the start's rounds uninterrupted, to the bit.
    normA = normBound(q)
    unit = RealT(first.roundingUnits) * ε(T) * normA
    single = B.to(T.(Qr[:, 1:1] .+ 1e-6 .* randn(rng, n, 1)))
    single ./= norm(single)
    ws = Workspace()
    whole = Quadratics._splitRounds(first, q, single, unit, normA,
                                    Xoshiro(2), ws)
    stream = Xoshiro(2)
    once = Quadratics._splitRounds(first, q, single, unit, normA, stream,
                                   ws; augmentations = 0)
    @test !once.tight && whole.rounds >= 1
    resumed = Quadratics._splitRounds(
        first, q, Quadratics._resumedCluster(first, once), unit, normA,
        stream, ws; rounds = 1)
    @test resumed.ℓ == whole.ℓ && resumed.γ == whole.γ
    @test resumed.rounds == whole.rounds && resumed.tight == whole.tight
    @test once.products + resumed.products == whole.products
    @test Quadratics._resumedCluster(SplitLanczos(T; augmentations = 0),
                                     once) === nothing
    # Without a warm start there is one start, and the switch changes
    # nothing.
    alone = definiteCheck(q; method = first, rng = Xoshiro(3))
    @test alone.bracket ==
          definiteCheck(q; method = seeded, rng = Xoshiro(3)).bracket
    @test alone.details.split.seeded === :none
end

# A quadratic whose bottom eigenvalues are `λs`, the others between 0.5 and
# 3: D + UUᴴ with the bottom eigenvectors V of that (from the dense matrix
# in Float64) moved to λs by a factor group on V, and V. λ_min is λs[1] to
# the rounding of V, which the tests take from the exact reference.
# `extra`: more groups (equalities); `b` and `β`: a linear part, and
# offsets of U's group, for the solves.
function plantedQuadratic(rng, T, n, λs; extra = [], b = nothing,
                          β = nothing)
    RealT = real(T)
    d = RealT.(0.5 .+ rand(rng, n))
    U = rnd(rng, T, n, 3) ./ RealT(sqrt(n))
    M = Matrix(Diagonal(d)) + U * U'
    values, vectors = eigen(Hermitian(ComplexF64.(M)))
    k = length(λs)
    V = T <: Real ? T.(real.(vectors[:, 1:k])) : T.(vectors[:, 1:k])
    core = Matrix(Diagonal(RealT.(λs .- values[1:k])))
    identity = Matrix{RealT}(I, 3, 3)
    q = Quadratic{T}(n; b, D = Diagonal(d),
                     lowRank = [β === nothing ? LowRank(U, identity) :
                                                LowRank(U, β, identity),
                                LowRank(V, core), extra...])
    return q, V
end

DEBUGGING &&
@testset "the check on the wall's complement: $(B.name), $T" for
        B in BACKENDS, T in machineTypes(B)
    # `WallComplement` (developer notes §7, "The check on the wall's
    # complement"): A held to the complement of the span named (`wall`),
    # checked there, the span corrected by the complement's solves, and the
    # bound from both, against the exact λ_min. Two eigenvalues planted far
    # below the rest, and the wall their vectors perturbed by 10⁻³.
    rng = Xoshiro(930)
    n = 60
    RealT = real(T)
    λs = [1e-6, 3e-6]
    q, V = plantedQuadratic(rng, T, n, λs)
    λmin = first(exactEigen(q)[1])
    # The upper ends are Ritz values, λ_min to the rounding of products.
    resolution = 100 * ε(T) * normBound(q)
    q = B.to(q)
    wall = B.to(V .+ T.(1e-3 .* rnd(rng, T, n, 2)))
    method = WallComplement(T)
    result = definiteCheck(q; method, wall, rng = Xoshiro(1))
    lower, upper = result.bracket
    details = result.details.wallComplement
    @test details.fallback === :none && details.rank == 2
    @test details.solve.status === :converged
    # The complement's bottom lies above the wall's eigenvalues, at the
    # rest of the spectrum's.
    @test details.ℓB > 0.4
    @test lower <= λmin <= upper + resolution
    @test lower >= (1 - 1e-3) * λmin
    @test within(upper, λmin; rtol = 1e-6)
    @test result.λ == upper && result.negativeCount === nothing
    @test within(norm(result.w), 1; rtol = 100ε(T))
    @test result.residual < 1e-6
    @test B.name == "CPU" || result.w isa B.array
    # The span as given, without the solves: still a lower bound, which
    # gives up the square of the span's residuals over the gap (here, all
    # of the bound).
    given = definiteCheck(q; method = WallComplement(T; solver = nothing),
                          wall, rng = Xoshiro(1))
    @test given.details.wallComplement.fallback === :none
    @test given.bracket[1] <= λmin <= given.bracket[2] + resolution
    @test given.products < result.products
    # With the split on the complement, the same bound to its rounding.
    byTheSplit = definiteCheck(
        q; method = WallComplement(T; inner = SplitLanczos(T)), wall,
        rng = Xoshiro(1))
    @test byTheSplit.bracket[1] <= λmin
    @test within(byTheSplit.bracket[1], lower; rtol = 1e-6)
    # Without the span, the inner check on A, bit for bit.
    lanczos = PreconditionedLanczos(T; signCounts = false)
    alone = definiteCheck(q; method, rng = Xoshiro(2))
    inner = definiteCheck(q; method = lanczos, rng = Xoshiro(2))
    @test alone.bracket == inner.bracket && alone.λ == inner.λ
    @test Array(alone.w) == Array(inner.w)
    # The solves put AṼ in the span, so Ṽ spans A⁻¹ applied to it: one
    # step of inverse iteration, which finds the bottom eigenvectors from a
    # random span (here θ_V is λ_min to about 10⁻³).
    random = B.to(rnd(rng, T, n, 2))
    result = definiteCheck(q; method, wall = random, rng = Xoshiro(1))
    @test result.details.wallComplement.fallback === :none
    @test result.bracket[1] <= λmin <= result.bracket[2] + resolution
    @test within(result.λ, λmin; rtol = 1e-2)
    @test result.λ == result.details.wallComplement.θV
    # A span orthogonal to the bottom eigenvectors misses them, solves or
    # not: the complement holds λ_min, whose check gives the upper end and
    # its vector, and the bound stays below.
    W = rnd(rng, T, n, 2)
    missed = B.to(W .- V * (V' * W))
    result = definiteCheck(q; method, wall = missed, rng = Xoshiro(1))
    @test result.details.wallComplement.fallback === :none
    @test result.bracket[1] <= λmin <= result.bracket[2] + resolution
    @test within(result.λ, λmin; rtol = 1e-6)
    @test result.details.wallComplement.θB < result.details.wallComplement.θV
    # Beyond the wall: a negative eigenvalue in the span gives a negative
    # upper end by the span's Ritz value; one on the complement, by the
    # complement's check, with no lower end.
    q, V = plantedQuadratic(rng, T, n, [-1e-4, 1e-6])
    λmin = first(exactEigen(q)[1])
    q = B.to(q)
    wall = B.to(V .+ T.(1e-3 .* rnd(rng, T, n, 2)))
    result = definiteCheck(q; method, wall, rng = Xoshiro(1))
    @test result.bracket[1] <= λmin <= result.bracket[2] + resolution
    @test result.bracket[2] < 0
    @test within(result.λ, λmin; rtol = 1e-6)
    result = definiteCheck(q; method, wall = wall[:, 2:2], rng = Xoshiro(1))
    @test result.details.wallComplement.ℓB < 0
    @test result.bracket[1] == -Inf && result.bracket[2] < 0
    @test result.bracket[2] + resolution >= λmin
    # A quadratic held to equalities of its own takes the span on S, the
    # columns' parts on its directions: the bound is one on λ_min of A
    # there, against the restriction's spectrum on a basis of S's
    # directions, and the vector a unit direction of S. (The equalities'
    # columns are orthogonal to the planted vectors, so that S's
    # directions hold them and the wall is the restriction's too.)
    _, V = plantedQuadratic(Xoshiro(931), T, n, λs)
    F = rnd(rng, T, n, 2)
    F .-= V * (V' * F)
    held, V = plantedQuadratic(Xoshiro(931), T, n, λs;
                               extra = [Quadratics.Equalities(F)])
    λS = exactly(T) do
        A = exactSystem(held)[1]
        Z = (qr(big.(F)).Q * Matrix{eltype(A)}(I, n, n))[:, 3:n]
        restricted = Z' * A * Z
        hermitianEigenvalues(JuliaBackend(),
                             (restricted .+ restricted') ./ 2)[1]
    end
    held = B.to(held)
    wall = B.to(V .+ T.(1e-3 .* rnd(rng, T, n, 2)))
    result = definiteCheck(held; method, wall, rng = Xoshiro(3))
    @test result.details.wallComplement.fallback === :none &&
          result.details.wallComplement.rank == 2
    @test result.bracket[1] <= λS <= result.bracket[2] + resolution
    @test result.bracket[1] >= (1 - 1e-3) * λS
    @test within(result.λ, Float64(λS); rtol = 1e-6)
    w = big.(Array(result.w))
    @test within(Float64(norm(w)), 1.0; rtol = 100ε(T)) &&
          maximum(abs, big.(F)' * w) <= 100 * ε(T) * sqrt(n) &&
          result.details.equalityError <= 100 * ε(T) * sqrt(n)
    @test B.name == "CPU" || result.w isa B.array
    # A span that is all of S's directions leaves no complement.
    every = definiteCheck(held; method, wall = B.to(rnd(rng, T, n, n - 2)),
                          rng = Xoshiro(3))
    @test every.details.wallComplement.fallback === :span
    # The method's options are checked.
    @test_throws ArgumentError WallComplement(DirectEigen(T), nothing, 1)
    @test_throws ArgumentError WallComplement(SplitLanczos(T), nothing, -1)
end

DEBUGGING &&
@testset "conjugate gradients with the wall's span: $(B.name), $T" for
        B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    # The span eliminated by products (developer notes §7, "The wall's
    # span by products"): x = X_R + VΘ⁻¹VᴴR, the complement's part by
    # conjugate gradients on A held to the span's complement, and the
    # span's from its Schur complement in the extended precision. Two
    # eigenvalues planted at 10⁻⁹ and 3 × 10⁻⁹ below a spectrum from 0.5
    # up, the span their vectors turned by 10⁻³ and by a tenth, against
    # the exact solutions from the stored parts: the errors are those of a
    # solve on the complement, whose condition number is a few units,
    # where the wall's 1/λ_min is 10⁹.
    rng = Xoshiro(932)
    n = 60
    RealT = real(T)
    λs = [1e-9, 3e-9]
    q, V = plantedQuadratic(rng, T, n, λs; b = rnd(rng, T, n),
                            β = rnd(rng, T, 3))
    W = rnd(rng, T, n, 3)
    exact = exactly(T) do
        A, b = exactSystem(q)
        values = hermitianEigenvalues(JuliaBackend(), A)
        (; A, x = A \ b, Y = A \ big.(W),
         condition = Float64(values[end] / values[3]))
    end
    @test exact.condition < 10
    q, Wd = B.to(q), B.to(W)
    method = ConjugateGradient(T)
    allowed = 1e3 * exact.condition * method.tolerance
    for turn in (1e-3, 1e-1)
        span = V .+ T.(turn .* rnd(rng, T, n, 2))
        wall = B.to(span)
        fields = solve(q, Wd; method, wall)
        point = solve(q; method, wall)
        @test fields.status === point.status === :converged
        @test fields.residual <= 10 * method.tolerance &&
              point.residual <= 10 * method.tolerance
        @test B.name == "CPU" ||
              (fields.x isa B.array && point.x isa B.array)
        @test relativeError(fields.x, exact.Y) <= allowed &&
              relativeError(point.x, exact.x) <= allowed
        # What the solve reports of the span: its rank, its own solve, and
        # Θ, the eigenvalues of the span's Schur complement (ZᴴA⁻¹Z)⁻¹ for
        # an orthonormal basis Z of the span, at their own precision.
        found = fields.details.wall
        θ = exactly(T) do
            Z = Matrix(qr(big.(span)).Q)[:, 1:2]
            S = inv(Z' * (exact.A \ Z))
            hermitianEigenvalues(JuliaBackend(), (S .+ S') ./ 2)
        end
        @test found.rank == 2 && found.spanSolve.status === :converged &&
              found.coupling <= 10 * method.tolerance * normBound(q)
        @test maximum(abs.(sort(found.θ) .- θ) ./ θ) <= 1e-10
        @test !haskey(fields.details, :preconditioner)
        # Both from one setup, whose products are counted once.
        x!, Y! = B.to(zeros(T, n)), B.to(zeros(T, n, 3))
        both = solve!(x!, Y!, q, Wd; method, wall)
        @test both[1].status === both[2].status === :converged &&
              relativeError(x!, exact.x) <= allowed &&
              relativeError(Y!, exact.Y) <= allowed
        @test both[2].products < fields.products
        # A caller's directions are deflated on the complement.
        deflated = solve(q, Wd; method, wall,
                         deflation = B.to(rnd(rng, T, n, 2)))
        @test deflated.status === :converged &&
              relativeError(deflated.x, exact.Y) <= allowed
    end
    # Without the span the call is the call without the keyword, bit for
    # bit, and a span of dependent columns is refused.
    method = ConjugateGradient(T)
    @test Array(solve(q, Wd; method, wall = nothing).x) ==
          Array(solve(q, Wd; method).x)
    @test_throws ArgumentError solve(q, Wd; method,
                                     wall = B.to([V[:, 1] V[:, 1]]))
    # Beyond the wall: Θ's negative entry is the solve's verdict, its
    # column of V a direction of negative curvature, whatever the
    # iteration on the complement met.
    beyond, V = plantedQuadratic(rng, T, n, [-1e-6, 1e-9])
    A = exactSystem(beyond)[1]
    result = solve(B.to(beyond), Wd; method,
                   wall = B.to(V .+ T.(1e-3 .* rnd(rng, T, n, 2))))
    @test result.status === :negativeCurvature &&
          minimum(result.details.wall.θ) < 0
    @test B.name == "CPU" || result.direction isa B.array
    d = big.(Array(result.direction))
    @test within(Float64(norm(d)), 1.0; rtol = 100ε(T)) &&
          real(d' * A * d) < 0
end

@testset "conjugate gradients with the wall's span beside a stiff \
          column: $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    # A stiff column beside the span (developer notes §7, "The wall's span
    # by products": stiff columns first). The wall's vectors are orthogonal
    # to the column by cancellation, so that a span's part formed from
    # products with A, or measured against a right-hand side that holds the
    # column's offset, rounds at the column's scale: until 2026-12-22 the
    # solve returned `:converged` beside a stationary point off by 10⁻² at
    # a weight of 10¹⁴ and by all of itself above. The stiff columns are
    # held first and the span eliminated on the quadratic that holds them:
    # the errors are those of a solve on the complement without the column,
    # at any weight.
    n = 60
    RealT = real(T)
    λs = [1e-9, 3e-9]
    planted(extra = []) = (r = Xoshiro(933);
                           plantedQuadratic(r, T, n, λs; extra,
                                            b = rnd(r, T, n),
                                            β = rnd(r, T, 3)))
    base, V = planted()
    condition = exactly(T) do
        values = hermitianEigenvalues(JuliaBackend(), exactSystem(base)[1])
        Float64(values[end] / values[3])
    end
    @test condition < 10
    rng = Xoshiro(934)
    W = rnd(rng, T, n, 3)
    Wd = B.to(W)
    # The column: off the wall's vectors, which keeps the wall where it
    # was planted, with an offset of its own size.
    direction = rnd(rng, T, n)
    direction .-= V * (V' * direction)
    direction ./= norm(direction)
    for weight in (1e10, 1e20), turn in (1e-3, 1e-1)
        u = T.(RealT(sqrt(weight)) .* direction)
        q, _ = planted([LowRank(u, T(sqrt(weight) / 2))])
        exact = exactly(T) do
            A, b = exactSystem(q)
            (; A, x = A \ b, Y = A \ big.(W))
        end
        q = B.to(q)
        method = ConjugateGradient(T)
        allowed = 1e3 * condition * method.tolerance
        span = V .+ T.(turn .* rnd(rng, T, n, 2))
        wall = B.to(span)
        point = solve(q; method, wall)
        fields = solve(q, Wd; method, wall)
        @test point.status === fields.status === :converged
        @test B.name == "CPU" ||
              (fields.x isa B.array && point.x isa B.array)
        @test relativeError(point.x, exact.x) <= allowed &&
              relativeError(fields.x, exact.Y) <= allowed
        # The column is held where it is stiff for the type (10¹⁰ is not
        # in twice the working precision, whose solve meets it as it is).
        held = haskey(point.details, :stiffColumns)
        @test held == haskey(fields.details, :stiffColumns) ==
              (weight > 10 / sqrt(ε(T)))
        @test !held || point.details.stiffColumns == 1
        # Θ is the span's Schur complement's spectrum at its own precision:
        # of the span taken off the stiff column, where that is held.
        found = fields.details.wall
        θ = exactly(T) do
            off = !held ? big.(span) :
                  big.(span) .- big.(direction) *
                                (big.(direction)' * big.(span))
            Z = Matrix(qr(off).Q)[:, 1:2]
            S = inv(Z' * (exact.A \ Z))
            hermitianEigenvalues(JuliaBackend(), (S .+ S') ./ 2)
        end
        @test found.rank == 2 && found.spanSolve.status === :converged
        @test maximum(abs.(sort(found.θ) .- θ) ./ θ) <= 1e-8
        # Both from one setup, and a caller's directions deflated.
        x!, Y! = B.to(zeros(T, n)), B.to(zeros(T, n, 3))
        both = solve!(x!, Y!, q, Wd; method, wall)
        @test both[1].status === both[2].status === :converged &&
              relativeError(x!, exact.x) <= allowed &&
              relativeError(Y!, exact.Y) <= allowed
        deflated = solve(q, Wd; method, wall,
                         deflation = B.to(rnd(rng, T, n, 2)))
        @test deflated.status === :converged &&
              relativeError(deflated.x, exact.Y) <= allowed
    end
    # Beyond the wall, the stiff column beside it: Θ's negative entry is
    # the verdict, and the direction one of A's negative curvature.
    u = T.(RealT(1e7) .* direction)
    method = ConjugateGradient(T)
    beyond(extra) = (r = Xoshiro(935);
                     plantedQuadratic(r, T, n, [-1e-6, 1e-9]; extra))
    _, Vb = beyond([])
    off = rnd(rng, T, n)
    off .-= Vb * (Vb' * off)
    stiff = LowRank(T.(RealT(1e7) .* off ./ norm(off)), T(1e7))
    q, _ = beyond([stiff])
    A = exactSystem(q)[1]
    result = solve(B.to(q), Wd; method,
                   wall = B.to(Vb .+ T.(1e-3 .* rnd(rng, T, n, 2))))
    @test result.status === :negativeCurvature &&
          minimum(result.details.wall.θ) < 0
    @test B.name == "CPU" || result.direction isa B.array
    d = big.(Array(result.direction))
    @test within(Float64(norm(d)), 1.0; rtol = 100ε(T)) &&
          real(d' * A * d) < 0
    # A stiff column of negative core: the direction it gives, as without
    # the span.
    negative = LowRank(reshape(T.(RealT(1e7) .* off ./ norm(off)), :, 1),
                       fill(-one(RealT), 1, 1))
    q, _ = beyond([negative])
    A = exactSystem(q)[1]
    result = solve(B.to(q), Wd; method,
                   wall = B.to(Vb .+ T.(1e-3 .* rnd(rng, T, n, 2))))
    @test result.status === :negativeCurvature
    d = big.(Array(result.direction))
    @test real(d' * A * d) < 0
end

@testset "conjugate gradients with the wall's span beside a stiff column: \
          the wall's digits kept, on equalities, with the column stated \
          twice or joined to another: $(B.name), $T" for
        B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    # The stiff columns follow the span into its arithmetic (developer
    # notes §7, "The wall's span by products"). The quadratic that holds
    # them is stored in the working precision, so that its wall is A's to
    # ε·d_max alone, and on equalities, whose projection rounds the stiff
    # column's direction, the solution was right to ε·d_max/λ_min: off by
    # 10⁻¹⁰ to 8 × 10⁻⁶ on these instances until 2026-12-22. Read from A's
    # parts in the extended precision it is right to rounding, whose size
    # a column stated twice, with two offsets that no point meets both of,
    # does not raise.
    n = 60
    RealT = real(T)
    method = ConjugateGradient(T)
    for (bottom, weight) in ((1e-9, 1e20), (1e-12, 1e27)),
        shape in (:held, :twice, :joined)

        planted(extra = []) = (r = Xoshiro(933);
                               plantedQuadratic(r, T, n, [bottom, 3bottom];
                                                extra, b = rnd(r, T, n),
                                                β = rnd(r, T, 3)))
        _, V = planted()
        rng = Xoshiro(936)
        W = rnd(rng, T, n, 3)
        # Columns off the wall's vectors, which keep the wall as planted.
        off() = (v = rnd(rng, T, n); v .-= V * (V' * v); v ./ norm(v))
        size = RealT(sqrt(weight))
        u = size .* off()
        extra = shape === :held ?
                [LowRank(u, T(size / 2)),
                 Quadratics.Equalities([off() off()], rnd(rng, T, 2))] :
                shape === :twice ?
                [LowRank([u u], T[size / 2, size / 3], RealT[1 0; 0 2])] :
                [LowRank([u off()], T[size / 2, 1],
                         RealT[1 0.5; 0.5 3])]
        q, _ = planted(extra)
        exact = exactly(T) do
            shape === :held && return (r = heldReference(q);
                                       (; x = onS(r), Y = fieldsOnS(r, W)))
            A, b = exactSystem(q)
            (; x = A \ b, Y = A \ big.(W))
        end
        # Of the solution's norm, 1/λ_min, the complement's part, which has
        # the iteration's tolerance, is λ_min times a few units.
        allowed = 1e4 * (ε(T) + 10 * method.tolerance * bottom)
        wall = B.to(V .+ T.(1e-3 .* rnd(rng, T, n, 2)))
        q, Wd = B.to(q), B.to(W)
        x, Y = B.to(zeros(T, n)), B.to(zeros(T, n, 3))
        point, fields = solve!(x, Y, q, Wd; method, wall)
        @test point.status === fields.status === :converged &&
              point.details.stiffColumns == 1
        @test relativeError(x, exact.x) <= allowed &&
              relativeError(Y, exact.Y) <= allowed
        # The setup's ‖A‖ is A's own, not that of the quadratic which
        # holds the stiff column: a Lagrangian's certificates read it.
        setup = Quadratics._wallSetup(method, q, wall, Workspace(), nothing)
        @test Quadratics._setupNormA(setup) == normBound(q) >= weight / 2
    end
end

DEBUGGING &&
@testset "conjugate gradients: a column the preconditioner does not \
          resolve is not converged: $(B.name), $T" for B in BACKENDS,
                                                       T in machineTypes(B)
    # Level zero of subset sum with weights of 40 bits, the stiff column
    # kept in the preconditioner and its deflation off (found by
    # subSetSum-playground's `preconditionerColumns.jl`, T9): M⁻¹ of the
    # stationary right-hand side, 10²⁵ in size beside a solution of order
    # one, comes out zero in Float64, the column has no direction, and the
    # solve reported `:converged` at x = 0 beside a residual certificate of
    # 1. Whatever the arithmetic makes of it, a solve that says
    # `:converged` has solved its system.
    rng = Xoshiro(5310)
    n = 40
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    d = 0.5 .+ rand(rng, n)
    q = B.to(Quadratic{T}(n; b = T.(d ./ 2), D = real(T).(d),
                          lowRank = LowRank(T.(s), T(-v))))
    for options in ((; stiffness = Inf, preconditionerColumns = :positive),
                    (; stiffness = Inf, preconditionerColumns = :stiff),
                    (; preconditionerColumns = :positive), (;))
        result = solve(q; method = ConjugateGradient(T; options...))
        @test result.status !== :converged || result.residual <= sqrt(ε(T))
        @test result.status in (:converged, :unresolvedCurvature,
                                :negativeCurvature, :maxIterations)
    end
end

DEBUGGING &&
@testset "conjugate gradients: stiff columns held as equalities: \
          $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # A stiff factored column is an equality with a finite core (developer
    # notes §7, "Stiff columns held"): conjugate gradients solve on the
    # columns' complement, the products without the stiff terms and the
    # preconditioner held to the directions, and restore the cores by a
    # system of the columns' order. Two stiff columns, one just
    # above the threshold, whose finite core counts for 1/stiffness of the
    # solution, and one far above it, beside three that are not stiff.
    RealT = real(T)
    rng = Xoshiro(5320)
    n = 120
    stiffness = inv(sqrt(eps(RealT)))
    d = RealT.(0.5 .+ rand(rng, n))
    U = rnd(rng, T, n, 5) ./ RealT(sqrt(n))
    core = Matrix(Diagonal(RealT[8 * stiffness, 1e4 * stiffness, 3, 1 // 2,
                                 2]))
    q = Quadratic{T}(n; b = rnd(rng, T, n), D = d,
                     lowRank = LowRank(U, rnd(rng, T, 5), core))
    W = rnd(rng, T, n, 3)
    exact = exactly(T) do
        A, b = exactSystem(q)
        values = hermitianEigenvalues(JuliaBackend(), A)
        (; x = A \ b, Y = A \ big.(W),
         condition = Float64(values[end-2] / values[1]))
    end
    qd, Wd = B.to(q), B.to(W)
    cg = ConjugateGradient(T)
    allowance = 1e3 * exact.condition * cg.tolerance
    point, fields = solve(qd; method = cg), solve(qd, Wd; method = cg)
    @test point.status === fields.status === :converged
    @test point.details.stiffColumns == fields.details.stiffColumns == 2
    @test B.name == "CPU" || fields.x isa B.array
    @test relativeError(point.x, exact.x) <= allowance &&
          relativeError(fields.x, exact.Y) <= allowance
    # The solves of solve!(x, Y, q, W) share the held system.
    x, Y = similar(point.x), similar(fields.x)
    both = solve!(x, Y, qd, Wd; method = cg)
    @test both[1].status === both[2].status === :converged &&
          relativeError(x, exact.x) <= allowance &&
          relativeError(Y, exact.Y) <= allowance
    # Whatever the lengths the columns are given with: the same A from
    # columns 2ᵏ longer or shorter, k up to ±30, under cores 2⁻²ᵏ as large.
    lengths = RealT(2) .^ [30, -30, 0, 10, -10]
    rescaled = solve(B.to(Quadratic{T}(
        n; b = q.b, D = d, lowRank = LowRank(
            U .* transpose(lengths), only(q.lowRank).β .* lengths,
            core ./ (lengths .* transpose(lengths))))); method = cg)
    @test rescaled.status === :converged &&
          rescaled.details.stiffColumns == 2 &&
          relativeError(rescaled.x, exact.x) <= allowance
    # The regular columns kept in the preconditioner beside it: the
    # complement is then the identity, to the cores' correction.
    columns = ConjugateGradient(T; preconditionerColumns = :positive)
    kept = solve(qd, Wd; method = columns)
    @test kept.status === :converged && kept.iterations <= 2 &&
          kept.iterations <= fields.iterations &&
          relativeError(kept.x, exact.Y) <= allowance
    # Held to equalities of its own, the quadratic takes the stiff
    # columns into them: the solves are those on S, against the
    # saddle-point system, and the equalities hold.
    F, φ = rnd(rng, T, n, 2), rnd(rng, T, 2)
    β = rnd(rng, T, 5)
    ownGroups(columns) = [LowRank(U, β, core),
                          Quadratics.Equalities(columns, φ)]
    qS = Quadratic{T}(n; b = rnd(rng, T, n), D = d,
                      lowRank = ownGroups(F))
    onSExact = exactly(T) do
        ref = heldReference(qS)
        (; x = onS(ref), Y = fieldsOnS(ref, W),
         condition = Float64(ref.values[end-2] / ref.values[1]))
    end
    allowanceS = 1e3 * onSExact.condition * cg.tolerance
    qSd = B.to(qS)
    pointS, fieldsS = solve(qSd; method = cg), solve(qSd, Wd; method = cg)
    @test pointS.status === fieldsS.status === :converged
    @test pointS.details.stiffColumns ==
          fieldsS.details.stiffColumns == 2
    @test relativeError(pointS.x, onSExact.x) <= allowanceS &&
          relativeError(fieldsS.x, onSExact.Y) <= allowanceS
    @test pointS.equalityError <= 100 * ε(T) &&
          fieldsS.equalityError <= 100 * ε(T)
    xS, YS = similar(pointS.x), similar(fieldsS.x)
    bothS = solve!(xS, YS, qSd, Wd; method = cg)
    @test bothS[1].status === bothS[2].status === :converged &&
          relativeError(xS, onSExact.x) <= allowanceS &&
          relativeError(YS, onSExact.Y) <= allowanceS
    # A stiff column that the equalities hold already (it lies in
    # their span) has no weight on S's directions, and the other is
    # held alone. (The column is a group of its own, which the
    # compression keeps as it is.)
    others = [1, 3, 4, 5]
    spanned = Quadratic{T}(
        n; b = rnd(rng, T, n), D = d,
        lowRank = [LowRank(U[:, others], β[others],
                           core[others, others]),
                   LowRank(U[:, 2:2], β[2:2], core[2:2, 2:2]),
                   Quadratics.Equalities(hcat(U[:, 2], F[:, 1]), φ)])
    spannedExact = exactly(T) do
        ref = heldReference(spanned)
        (; Y = fieldsOnS(ref, W),
         condition = Float64(ref.values[end-1] / ref.values[1]))
    end
    onSpanned = solve(B.to(spanned), Wd; method = cg)
    @test onSpanned.status === :converged &&
          onSpanned.details.stiffColumns == 1 &&
          relativeError(onSpanned.x, spannedExact.Y) <=
          1e3 * spannedExact.condition * cg.tolerance
    # A stiff column of negative core makes A indefinite: the coarse
    # matrix E holds the direction, which the solve returns before any
    # iteration, a negative curvature of the stored A. (The deflated
    # solve of before converged there, to the saddle's stationary point.)
    negative = copy(core)
    negative[2, 2] = -core[2, 2]
    indefinite = Quadratic{T}(n; D = d,
                              lowRank = LowRank(U, zeros(T, 5), negative))
    held = solve(B.to(indefinite), Wd; method = cg)
    curvature = exactly(T) do
        A, _ = exactSystem(indefinite)
        p = big.(Array(held.direction))
        Float64(real(p' * A * p))
    end
    @test held.status === :negativeCurvature &&
          held.details.stiffColumns == 2 && held.iterations == 0 &&
          curvature < 0
    # `stiffness = Inf` holds no column: the iteration meets them as they
    # are.
    plain = solve(qd, Wd; method = ConjugateGradient(T; stiffness = Inf))
    @test !haskey(plain.details, :stiffColumns)
end

@testset "conjugate gradients hold the stiff columns by the chunks: \
          $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # Blocks that nothing joins hold their stiff columns chunk by chunk
    # (developer notes §7, "Held columns by the chunks"; its battery is
    # below), the solution and the fields from one call.
    rng = Xoshiro(3301)
    host = stiffBlocksQuadratic(rng, T)
    W = rnd(rng, T, host.n, 2)
    A, rhs = exactSystem(host)
    method = ConjugateGradient(T)
    q, x = B.to(host), B.to(zeros(T, host.n))
    Y = similar(x, host.n, 2)
    for (result, reference) in zip(solve!(x, Y, q, B.to(W); method),
                                   (A \ rhs, A \ big.(W)))
        @test result.status === :converged
        @test relativeError(result.x, reference) <= 1e4 * method.tolerance
        @test result.details.chunks > 1
        @test result.details.stiffColumns == 7
    end
end

DEBUGGING &&
@testset "conjugate gradients by the chunks: what goes by them and what \
          stays whole: $(B.name), $T" for B in BACKENDS,
                                            T in machineTypes(B)
    # Where stiff columns are held and nothing joins the chunks, each chunk
    # is a solve of its own (developer notes §7, "Held columns by the
    # chunks"): by the structure's grouped chunks, or by the plan given.
    rng = Xoshiro(3302)
    method = ConjugateGradient(T)
    allowed = 1e4 * method.tolerance
    for offsets in (false, true)
        host = stiffBlocksQuadratic(rng, T; offsets)
        A, rhs = exactSystem(host)
        q = B.to(host)
        reference = A \ rhs
        grouped = blockPlan(q; path = :grouped, border = Int[])
        plans = (nothing => length(grouped.chunks), grouped =>
                 length(grouped.chunks),
                 blockPlan(q; path = :blocks, border = Int[]) => 8)
        for (plan, chunks) in plans
            x = solve(q; method, plan)
            @test x.status === :converged && x.direction === nothing
            @test x.details == (; chunks, stiffColumns = 7)
            @test relativeError(x.x, reference) <= allowed
            @test x.residual <= method.tolerance
            @test B.name == "CPU" || x.x isa B.array
            # The fields, several and one as a vector, complex ones of a
            # real quadratic, and those from one call with the solution.
            fields = Any[rnd(rng, T, q.n, 3), rnd(rng, T, q.n)]
            T <: Real && push!(fields, rnd(rng, Complex{T}, q.n, 2))
            for W in fields
                Y = solve(q, B.to(W); method, plan)
                @test Y.status === :converged
                @test Y.details == (; chunks, stiffColumns = 7)
                @test relativeError(Y.x, A \ big.(W)) <= allowed
                both = solve!(similar(x.x), similar(Y.x), q, B.to(W); method,
                              plan)
                @test relativeError(both[1].x, reference) <= allowed
                @test relativeError(both[2].x, A \ big.(W)) <= allowed
                @test all(result -> result.status === :converged &&
                                    result.details.chunks == chunks, both)
            end
        end
        # What lies over every row keeps the solve whole, and so does a plan
        # that does not split; on the same solution.
        directions = B.to(rnd(rng, T, q.n, 2))
        for options in ((; deflation = directions), (; wall = directions),
                        (; plan = blockPlan(q; path = :whole)))
            whole = solve(q; method, options...)
            @test whole.status === :converged
            @test !haskey(whole.details, :chunks)
            @test relativeError(whole.x, reference) <= allowed
        end
        held = Quadratic{T}(
            q.n; b = host.b, D = something(host.offsets, host.D),
            lowRank = LowRank[host.lowRank...,
                              Equalities(rnd(rng, T, 5, 1), rnd(rng, T, 1);
                                         support = [4])],
            blockSizes = host.layout.sizes, completeSquares = false)
        whole = solve(B.to(held); method)
        @test whole.status === :converged &&
              !haskey(whole.details, :chunks) &&
              relativeError(whole.x, onS(heldReference(held))) <= allowed
        # Without a stiff column the iteration runs on every row at once.
        soft = solve(q; method = ConjugateGradient(T; stiffness = Inf))
        @test !haskey(soft.details, :chunks)
        # A right-hand side that is not finite is the fields' alone.
        W = rnd(rng, T, q.n, 2)
        W[3, 2] = NaN
        x, Y = solve!(similar(whole.x), similar(whole.x, q.n, 2), q,
                      B.to(W); method)
        @test x.status === :converged && Y.status === :singular
        @test relativeError(x.x, reference) <= allowed
        @test all(isnan, Array(Y.x))
    end
    # Columns kept in the preconditioner: each chunk keeps its own of those
    # that are not held.
    host = stiffBlocksQuadratic(rng, T)
    A, rhs = exactSystem(host)
    kept = solve(B.to(host); method = ConjugateGradient(
        T; preconditionerColumns = :positive))
    @test kept.status === :converged
    @test relativeError(kept.x, A \ rhs) <= allowed
    @test kept.details.preconditionerColumns ==
          (; kept = 25 - 7, negativeCount = 0, kept.details.chunks)
    # A plan of another structure is refused.
    other = blockPlan(B.to(coupledQuadratic(rng, T, 8.0)); path = :whole)
    @test_throws ArgumentError solve(B.to(host); method, plan = other)
end

DEBUGGING &&
@testset "conjugate gradients by the chunks: a stiff column of negative \
          core: $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # The chunk that holds it has the direction, which is A's: it is zero on
    # every other chunk.
    rng = Xoshiro(3303)
    host = stiffBlocksQuadratic(rng, T; sign = -1)
    A, _ = exactSystem(host)
    q = B.to(host)
    plan = blockPlan(q; path = :blocks, border = Int[])
    rows = blockRange(host.layout, 9)
    for complement in (false, true)
        method = ConjugateGradient(T; complement)
        x, Y = solve!(similar(q.b), similar(q.b, q.n, 2), q,
                      B.to(rnd(rng, T, q.n, 2)); method, plan)
        for result in (x, Y)
            @test result.status === :negativeCurvature
            @test result.details.chunks == 8
            @test B.name == "CPU" || result.direction isa B.array
            d = big.(Array(result.direction))
            @test within(norm(d), 1; rtol = 10ε(T))
            @test all(iszero, d[setdiff(1:q.n, rows)])
            @test real(d' * A * d) < 0
        end
    end
end

DEBUGGING &&
@testset "a chunk's quadratic with its linear part: $(B.name), $T" for
        B in BACKENDS, T in machineTypes(B)
    # On vectors that vanish off the chunk it is q but for the constant: its
    # A and linear part, the offsets' share with it, are q's on the chunk's
    # rows, and its values differ from q's by one constant.
    rng = Xoshiro(3304)
    for offsets in (false, true)
        host = stiffBlocksQuadratic(rng, T; offsets)
        q = B.to(host)
        A, rhs = exactSystem(host)
        plan = blockPlan(q; path = :blocks, border = Int[])
        for chunk in plan.chunks
            Q = Quadratics._chunkQuadratic(q, chunk; linear = true)
            rows = Array(chunk.rows)
            # (The parts' rows summed apart round in BigFloat alone.)
            own, ownRhs = exactSystem(Q)
            @test norm(own - A[rows, rows]) <= 1e-60 * norm(A[rows, rows])
            @test norm(ownRhs - rhs[rows]) <= 1e-60 * norm(rhs[rows])
            @test B.name == "CPU" || Q.b isa B.array
            z = rnd(rng, T, length(rows))
            x = zeros(T, q.n)
            x[rows] .= z
            change(f, v) = evaluate(f, B.to(v)) - evaluate(f, B.to(zero(v)))
            @test within(change(Q, z), change(q, x);
                         atol = tolerance(T) * normBound(q) * sum(abs2, z))
            # Without it, as every other caller has it.
            bare = Quadratics._chunkQuadratic(q, chunk)
            @test bare.b === nothing && bare.offsets === nothing
        end
    end
end

DEBUGGING &&
@testset "conjugate gradients by the chunks: the details composed" begin
    # Each key from the chunks that report it, a key that none reports left
    # out (`_composedDetails`).
    composed(details...) = Quadratics._composedDetails(
        [(; details = one) for one in details])
    @test composed((;), (;)) == (; chunks = 2)
    @test composed((; preconditioner = :refused), (; stiffColumns = 2),
                   (; stiffColumns = 1)) ==
          (; chunks = 3, stiffColumns = 3, preconditioner = :refused)
    refused = (; preconditionerColumns = :refused)
    kept(k, c) = (; preconditionerColumns = (; kept = k, negativeCount = c))
    @test composed(refused, refused) == (; chunks = 2, refused...)
    @test composed(refused, kept(2, 0), kept(3, 1)).preconditionerColumns ==
          (; kept = 5, negativeCount = 1, chunks = 2)
    refinement(c) = (; refinement = (; cancellation = c, rounds = 0,
                                     outcome = :extended))
    @test composed(refinement(3.0), (;), refinement(7.0)) ==
          (; chunks = 3, refinement(7.0)...)
    form(columns, products, rounds, estimate) =
        (; complement = (; columns, named = 0, products, rounds, estimate))
    @test composed(form(3, 9, 2, 1e-17), (;), form(4, 12, 1, 1e-16)) ==
          (; chunks = 3, complement = (; columns = 7, named = 0,
                                       products = 21, rounds = 1,
                                       estimate = 1e-16, chunks = 2))
end

DEBUGGING &&
@testset "the wall's span's arithmetic, by the structure: \
          $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # The span's part is formed in twice the working precision wherever
    # A's products can be had in it, and in the working precision beside
    # rule parts, which is all a rule's products give (developer notes §6,
    # "The span's part in the working precision"). A wall planted at 10⁻⁶:
    # without rule parts the solves with the span are right to the
    # complement's conditioning; beside rule parts the methods by products
    # take the span, with the digits the wall takes lost, ε‖A‖/λ_min, as
    # by a solve without a span, and the direct methods refuse it by name.
    rng = Xoshiro(934)
    n = 60
    θ = 1e-6
    q, V = plantedQuadratic(rng, T, n, θ .* [1, 3]; b = rnd(rng, T, n))
    W = rnd(rng, T, n, 3)
    exact = exactly(T) do
        A, b = exactSystem(q)
        values = hermitianEigenvalues(JuliaBackend(), A)
        (; x = A \ b, Y = A \ big.(W), values,
         condition = Float64(values[end] / values[3]))
    end
    span = V .+ T.(1e-3 .* rnd(rng, T, n, 2))
    @test Quadratics._spanArithmetic(q) === Quadratics._extendedType(T)
    q, Wd, wall = B.to(q), B.to(W), B.to(span)
    cg = ConjugateGradient(T)
    direct = solve(q, Wd; wall)
    products = solve(q, Wd; method = cg, wall)
    check = definiteCheck(q; method = DirectEigen(T), wall)
    @test direct.status === products.status === :converged
    @test B.name == "CPU" || direct.x isa B.array
    @test check.bracket[1] <= exact.values[1] <= check.bracket[2]
    @test relativeError(direct.x, exact.Y) <= 1e3 * exact.condition * ε(T) &&
          relativeError(products.x, exact.Y) <=
          1e3 * exact.condition * cg.tolerance

    # Beside rule parts: a rule quadratic whose two lowest eigenvalues are
    # moved to θ and 3θ by a factor group on their vectors.
    base = ruleQuadratic(Xoshiro(8200), T; shift = 8.0)
    values, vectors = eigen(Hermitian(ComplexF64.(
        exactly(() -> exactSystem(base)[1], T))))
    Vr = T <: Real ? T.(real.(vectors[:, 1:2])) : T.(vectors[:, 1:2])
    core = Matrix(Diagonal(real(T).(θ .* [1, 3] .- values[1:2])))
    ruled = ruleQuadratic(Xoshiro(8200), T; shift = 8.0,
                          extra = sizes -> [LowRank(Vr, core)])
    Wr = rnd(rng, T, ruled.n, 2)
    exact = exactly(T) do
        A, _ = exactSystem(ruled)
        values = hermitianEigenvalues(JuliaBackend(), A)
        (; Y = A \ big.(Wr), values,
         lost = Float64(ε(T) * values[end] / values[1]),
         condition = Float64(values[end] / values[3]))
    end
    @test Quadratics._spanArithmetic(ruled) === T
    span = B.to(Vr .+ T.(1e-3 .* rnd(rng, T, ruled.n, 2)))
    ruled, Wr = B.to(ruled), B.to(Wr)
    complement = WallComplement(T)
    fields = solve(ruled, Wr; method = cg, wall = span)
    @test fields.status === :converged &&
          fields.details.wall.rank == 2 &&
          relativeError(fields.x, exact.Y) <=
          1e3 * exact.condition * cg.tolerance + 10 * exact.lost
    @test B.name == "CPU" || fields.x isa B.array
    check = definiteCheck(ruled; method = complement, wall = span)
    scale = normBound(ruled)
    @test check.status === :converged &&
          check.bracket[1] - 1e3 * ε(T) * scale <= exact.values[1] <=
          check.bracket[2] + 1e3 * ε(T) * scale
    # The direct methods refuse it there, by name.
    @test_throws "with rule parts" solve(ruled, Wr; wall = span)
    @test_throws "with rule parts" definiteCheck(
        ruled; method = DirectEigen(T), wall = span)
end

DEBUGGING &&
@testset "the carried split: a certificate moved with its operator: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    # A split's cluster Q and its complement's bound γ certify a nearby
    # operator from products with the cluster alone (developer notes §7,
    # "The carried split"): the complement's bound moves down by no more
    # than the operator does.
    rng = Xoshiro(917)
    n, r = 60, 4
    RealT = real(T)
    fresh = SplitLanczos(T)
    θ = 1e-6
    q₀, (values₀, vectors₀) = wallQuadratic(rng, T, n, r, θ)
    normA = normBound(q₀)
    resolution = 1000 * ε(T) * normA
    first = definiteCheck(B.to(q₀); method = fresh)
    k₀ = length(first.details.split.θ)
    # The same operator: the cluster's products, no Lanczos run, and the
    # fresh bound to the allowance.
    same = definiteCheck(B.to(q₀); method = CarriedSplit(fresh, first, 0))
    @test same.status === :converged
    @test same.details.split.start === :carried
    @test same.products == k₀ < first.products
    @test same.bracket[1] <= values₀[1]
    @test values₀[1] - same.bracket[1] <= resolution + 1e-3 * θ
    @test within(same.bracket[2], first.bracket[2]) atol = resolution
    @test same.negativeCount === nothing && same.coreRank === nothing
    # The details are a split's, from which the next check carries.
    again = definiteCheck(B.to(q₀); method = CarriedSplit(fresh, same, 0))
    @test again.details.split.start === :carried
    @test again.bracket[1] <= values₀[1] <= again.bracket[2] + resolution
    @test again.details.split.γ <= same.details.split.γ <=
          first.details.split.γ
    # The operator moved by δ·diag(d′), |d′| ≤ 1 (and the sum's rounding):
    # by a third of λ_min, and by far more with d′ ≥ 0, away from the wall.
    d′ = RealT.(2 .* rand(rng, n) .- 1)
    for (δ, direction) in ((0.3 * θ, d′), (1e-3, abs.(d′)))
        p = Quadratic{T}(n; D = Diagonal(direction))
        q = weightedSum([one(RealT), RealT(δ)], [q₀, p])
        λmin = exactEigen(q)[1][1]
        moved = RealT(δ) + 4 * ε(T) * normA
        @test exactMove(q, q₀) <= moved
        result = definiteCheck(B.to(q);
                               method = CarriedSplit(fresh, first, moved))
        lower, upper = result.bracket
        split = result.details.split
        @test split.start === :carried && result.products == k₀
        @test 0 < lower <= λmin
        # At least the share of λ_min that the carry accepts, and here
        # nearly all of it.
        @test lower >= 0.5 * λmin - resolution
        @test λmin - lower <= resolution + 2e-2 * λmin
        @test upper >= λmin - resolution && result.λ == upper
        @test within(rayleigh(q, result.w), upper) atol = resolution
        @test within(norm(result.w), 1) rtol = 100 * ε(T)
        # The carried bound of the complement: the old one less the move,
        # and a bound of the new operator on the cluster's complement.
        @test split.γ <= first.details.split.γ - moved
        @test split.γ <= exactComplementBottom(q, split.Q)
        @test B.name == "CPU" || (result.w isa B.array &&
                                  split.Q isa B.array)
    end
    # A move as large as the complement's bound carries nothing: the
    # certificate is refreshed, by one lifted run for the cluster, without
    # the Lanczos run that finds a first direction.
    far = definiteCheck(
        B.to(q₀);
        method = CarriedSplit(fresh, first, 2 * first.details.split.γ))
    @test far.details.split.start === :refreshed
    @test far.products < first.products
    @test far.bracket[1] <= values₀[1]
    @test values₀[1] - far.bracket[1] <= resolution + 1e-3 * θ
    @test far.details.split.γ <= exactComplementBottom(q₀,
                                                        far.details.split.Q)
    # Beyond the wall the bracket lies below zero: the complement's bound
    # stands on either side, so the cluster's products certify the
    # negative eigenvalue, to the share, with its vector; and the next
    # check carries from that certificate, here back inside.
    p = Quadratic{T}(n; D = Diagonal(-abs.(d′)))
    q = weightedSum([one(RealT), RealT(1e-3)], [q₀, p])
    λmin = exactEigen(q)[1][1]
    @test λmin < 0
    outside = definiteCheck(
        B.to(q); method = CarriedSplit(fresh, first, 1e-3 + resolution))
    lower, upper = outside.bracket
    @test outside.details.split.start === :carried
    @test outside.products < first.products ÷ 3
    @test lower <= λmin <= upper + resolution
    @test upper < 0 && outside.λ == upper
    @test upper - lower <= 0.5 * abs(upper) + resolution
    @test within(rayleigh(q, outside.w), upper) atol = resolution
    @test 0 < outside.details.split.γ <=
          exactComplementBottom(q, outside.details.split.Q)
    back = definiteCheck(
        B.to(q₀); method = CarriedSplit(fresh, outside, 1e-3 + resolution))
    @test back.details.split.start === :carried
    @test 0 < back.bracket[1] <= values₀[1] <= back.bracket[2] + resolution
    # A bound on the move that is too small is found out where the products
    # contradict it, and certifies nothing false here: the operator moved
    # up by 1 on the cluster's complement's side changes nothing below, and
    # one moved down by 10⁻³ (claimed: 10⁻⁹) ends below zero all the same.
    wrong = definiteCheck(B.to(q); method = CarriedSplit(fresh, first, 1e-9))
    @test wrong.bracket[2] < 0
    # At the wall to the products' allowance neither side is decided: the
    # result is the fresh check's, after the cluster's products.
    identity = Quadratic{T}(n; D = Diagonal(ones(RealT, n)))
    atWall = weightedSum([one(RealT), -RealT(values₀[1])], [q₀, identity])
    edge = definiteCheck(
        B.to(atWall); method = CarriedSplit(fresh, first, θ + resolution))
    freshEdge = definiteCheck(B.to(atWall); method = fresh)
    @test edge.details.split.start in (:seeded, :lanczos)
    @test edge.bracket == freshEdge.bracket
    @test edge.products == freshEdge.products + k₀
    # Without a certificate to carry (a Lanczos result, a split that
    # certified nothing, or none) the check is the fresh one.
    plain = definiteCheck(B.to(q₀); method = fresh.lanczos)
    beyond = definiteCheck(B.to(q); method = fresh)
    @test beyond.bracket[2] < 0
    @test beyond.details.split.start in (:seeded, :lanczos)
    for from in (plain, beyond, nothing)
        method = CarriedSplit(fresh, from, 0)
        @test method.Q === nothing
        result = definiteCheck(B.to(q₀); method)
        @test result.bracket == first.bracket
        @test result.products == first.products
    end
    @test_throws ArgumentError CarriedSplit(fresh, first, -1.0)
    @test_throws ArgumentError CarriedSplit(fresh, first, 0; share = 0)
    @test_throws ArgumentError CarriedSplit(fresh, first, 0; foldLoss = 1)
    short = CarriedSplit(fresh, (; Q = B.to(rnd(rng, T, n + 1, 1)), γ = 1.0),
                         0)
    @test_throws DimensionMismatch definiteCheck(B.to(q₀); method = short)
end

DEBUGGING &&
@testset "the carried split along a walk of a wall's face: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    # Three eigenvalues near the wall, whose vectors turn from one operator
    # to the next by much more than their eigenvalues, over a bulk spread
    # between 1 and 2: the carried cluster's own directions are no longer
    # soft, and the fields (one step of inverse iteration, the warm start
    # of a dual loop's slot) and the bottom pair's residuals complete the
    # working space, where the bound holds them harmless. Every bracket
    # holds λ_min, the cluster follows the face without growing, and the
    # carried checks take a fraction of the fresh check's products.
    rng = Xoshiro(918)
    n, f = 48, 3
    RealT = real(T)
    fresh = SplitLanczos(T)
    bulk = collect(range(1, 2; length = n - f))
    basis(M) = Matrix(qr(M).Q)[:, 1:size(M, 2)]
    # The operator V·diag(λs, bulk)·Vᴴ of a unitary V, as the diagonal 1
    # with a factored part.
    operator(V, λs) = Quadratic{T}(
        n; D = Diagonal(ones(RealT, n)),
        lowRank = LowRank(V, Matrix(Diagonal(RealT.(vcat(λs, bulk)) .- 1))))
    V = basis(rnd(rng, T, n, n))
    λs = [1e-7, 3e-7, 1e-6]
    q′ = operator(V, λs)
    from = definiteCheck(B.to(q′); method = fresh)
    freshProducts = from.products
    carried, tight, products, steps = 0, 0, 0, 6
    for step in 1:steps
        # A turn of the whole basis by 10⁻² to 10⁻⁴.
        δ = 10.0^(-1.5 - step / 2)
        V = basis(V .+ T(δ) .* rnd(rng, T, n, n))
        moving = λs .* (0.7 .+ 0.6 .* rand(rng, f))
        q = operator(V, moving)
        A = exactSystem(q)[1]
        λmin = exactEigen(q)[1][1]
        moved = RealT(exactMove(q, q′) * (1 + 1e-6))
        fields = T.(A \ big.(rnd(rng, T, n, 4)))
        result = definiteCheck(B.to(q); warmStart = B.to(fields),
                               method = CarriedSplit(fresh, from, moved))
        lower, upper = result.bracket
        normA = normBound(q)
        @test result.status === :converged
        @test 0 < lower <= λmin
        @test upper >= λmin - 100 * ε(T) * normA
        # At least the share of λ_min that the carry accepts.
        @test lower >= 0.45 * λmin
        split = result.details.split
        @test split.γ <= exactComplementBottom(q, split.Q)
        if split.start === :carried
            carried += 1
            products += result.products
            tight += λmin - lower <= 0.05 * λmin
            # The face, and no more.
            @test length(split.θ) == f
            @test split.γ > 0.5
        end
        q′, from = q, result
    end
    @test carried >= steps - 1
    @test tight >= carried - 1
    @test products <= carried * freshProducts / 3
end

DEBUGGING &&
@testset "the carried split's model and bounds against dense \
          references" begin
    rng = Xoshiro(919)
    n = 30
    # A Hermitian A with two eigenvalues near the wall, one between, and the
    # rest in [1, 2].
    vectors = Matrix(qr(randn(rng, n, n)).Q)
    values = vcat([1e-6, 3e-6, 1e-2], range(1, 2; length = n - 3))
    A = Symmetric(vectors * Diagonal(values) * vectors')
    orthonormal(M) = Matrix(qr(M).Q)[:, 1:size(M, 2)]
    # The bottom of A on the complement of the columns of X.
    function complementBottom(X)
        N = nullspace(Matrix(X'))
        return eigmin(Symmetric(N' * A * N))
    end
    # _outsideColumns: an orthonormal basis of the part outside a span, and
    # nothing where nothing is outside.
    S = vectors[:, 1:4]
    W = hcat(vectors[:, 2] .+ 1e-12 .* randn(rng, n), randn(rng, n, 2),
             zeros(n))
    N = Quadratics._outsideColumns(S, W)
    @test size(N, 2) == 2
    @test N' * N ≈ I atol = 1e-13
    @test norm(S' * N) <= 1e-14
    @test rank(hcat(S, N, W); atol = 1e-8) == 6
    @test Quadratics._outsideColumns(S, S * randn(rng, 4, 3)) === nothing
    @test Quadratics._outsideColumns(S, zeros(n, 2)) === nothing
    @test size(Quadratics._outsideColumns(zeros(n, 0), W), 2) == 3
    # The split of a cluster: the bottom of M = [E Bᴴ; B γI], a lower bound
    # of λ_min(A) for γ the bottom of A on the cluster's complement, tight
    # where the cluster holds the bottom of the spectrum to 10⁻⁷.
    X = orthonormal(vectors[:, 1:3] .+ 1e-7 .* randn(rng, n, 3))
    γ = complementBottom(X) * (1 - 1e-12)
    cluster = Quadratics._clusterBound(X, A * X, γ, 0.0)
    complement = nullspace(Matrix(cluster.Q'))
    B = complement' * A * cluster.Q
    M = [Diagonal(cluster.θ) B'; B γ*I(n - 3)]
    @test cluster.ℓ ≈ eigmin(Symmetric(M)) rtol = 1e-6
    @test cluster.ℓ <= values[1] && cluster.ℓ >= 0.99 * values[1]
    # With the products' allowance the bound is lower, and still positive.
    unit = 100 * eps() * opnorm(A)
    allowed = Quadratics._clusterBound(X, A * X, γ, unit)
    @test 0 < allowed.ℓ < cluster.ℓ
    @test Quadratics._clusterBound(X, A * X, γ, 1.0).ℓ == -Inf
    # The model of a working space: the projected operator, its Ritz pairs
    # and a factor of the residual's Gram.
    model = Quadratics._spaceModel(X, A * X, unit)
    @test model.H ≈ X' * A * X atol = 1e-14
    @test model.Z * Diagonal(model.Θ) * model.Z' ≈ model.H atol = 1e-13
    R = A * X - X * model.H
    @test model.L' * model.L ≈ R' * R atol = 1e-13
    @test model.allowance == 3 * unit * sqrt(3)
    # The carry: a cluster Q₀ that held the two soft directions before they
    # turned by 10⁻², with the bound γ₀ of A on its complement; the working
    # space joins the two directions as they are now and one more. In the
    # basis [S, P] of the space and its complement, A is at least the
    # carry's matrix M⁺ = [H Rᴴ; R γ₀I + R_N(H_NN − γ₀I)⁻¹R_Nᴴ], whose
    # bottom the bound is: tight, where the split's bound of the same
    # space, with γ₀I alone, is below zero.
    Q₀ = orthonormal(vectors[:, 1:2] .+ 1e-2 .* randn(rng, n, 2))
    γ₀ = complementBottom(Q₀) * (1 - 1e-12)
    S = hcat(Q₀, Quadratics._outsideColumns(
        Q₀, hcat(vectors[:, 1:2] .+ 1e-7 .* randn(rng, n, 2),
                 randn(rng, n))))
    k = size(S, 2)
    @test k == 5
    exactModel = Quadratics._spaceModel(S, A * S, 0.0)
    bound = Quadratics._carriedBound(exactModel, 2, γ₀, opnorm(A))
    P = nullspace(Matrix(S'))
    H, R = S' * A * S, P' * A * S
    stiff = γ₀ * I + R[:, 3:k] * ((H[3:k, 3:k] - γ₀ * I) \ R[:, 3:k]')
    M⁺ = Symmetric([H R'; R stiff])
    inBasis = Symmetric([S P]' * A * [S P])
    @test eigmin(inBasis - M⁺) >= -1e-10
    @test bound.ℓ ≈ eigmin(M⁺) rtol = 1e-6
    @test bound.ℓ <= values[1] && bound.ℓ >= 0.99 * values[1]
    @test bound.ceiling == γ₀
    @test Quadratics._clusterBound(S, A * S, γ₀, 0.0).ℓ < 0
    # Q₀ alone, from its own products: valid, and far from tight.
    alone = Quadratics._carriedBound(
        Quadratics._spaceModel(Q₀, A * Q₀, 0.0), 2, γ₀, opnorm(A))
    @test alone.ℓ < 0.5 * values[1]
    # The complement of the space's lowest Ritz vectors: bounds of A there,
    # for every number kept; with the two soft ones kept, nearly all of γ₀
    # (the old directions fold back into the complement), with one, no more
    # than the second soft value; with all, γ₀.
    for kept in 0:k
        γkept = Quadratics._complementBound(bound, exactModel.Θ, kept)
        kept == 0 && @test γkept == bound.ℓ
        kept > 0 && @test γkept <= complementBottom(
            S * exactModel.Z[:, 1:kept]) + 1e-12
        kept == 1 && @test γkept <= 1.01 * values[2]
        kept == 2 && @test γkept >= 0.98 * γ₀
        kept == k && @test γ₀ * (1 - 1e-12) <= γkept <= γ₀
    end
    # With the allowance: lower by it twice, in γ and in the bound.
    withAllowance = Quadratics._carriedBound(
        Quadratics._spaceModel(S, A * S, unit), 2, γ₀, opnorm(A))
    @test withAllowance.ceiling ≈ γ₀ - 6 * unit * sqrt(k) rtol = 1e-12
    @test 0 < withAllowance.ℓ < bound.ℓ
    # Beyond the wall the same matrix bounds the negative eigenvalue: the
    # bottom eigenvalue lowered to −10⁻⁶ along its vector, which leaves the
    # bound of Q₀'s complement in place.
    Aout = Symmetric(Matrix(A) - (values[1] + 1e-6) .* vectors[:, 1] *
                                 vectors[:, 1]')
    outModel = Quadratics._spaceModel(S, Aout * S, 0.0)
    γout = eigmin(Symmetric(nullspace(Matrix(Q₀'))' * Aout *
                            nullspace(Matrix(Q₀')))) * (1 - 1e-12)
    outBound = Quadratics._carriedBound(outModel, 2, γout, opnorm(Aout))
    @test outModel.Θ[1] < 0
    @test outBound.ℓ <= eigmin(Aout) + 1e-18
    @test outBound.ℓ >= 1.01 * eigmin(Aout)
    # Products that contradict the bound carried (an operator that moved
    # by more than was said): no bound.
    @test Quadratics._carriedBound(exactModel, 2, 2.5, opnorm(A)) === nothing
    @test Quadratics._carriedBound(exactModel, 2, 0.0, opnorm(A)) === nothing
    @test Quadratics._carriedBound(
        Quadratics._spaceModel(S, A * S, unit), 2, 5 * unit, opnorm(A)) ===
          nothing
    # A stiff direction in the working space, as a warm start brings one:
    # its residual is 10⁹ times the soft Ritz vectors', and the factor holds
    # every column's couplings to that column's own rounding. (From the
    # Gram of R itself the soft columns were lost, to ε of the stiff one's
    # square, and the bound's validity with them: a refreshed carry's lower
    # end stood above λ_min on subset-sum corners.)
    stiffValues = vcat([0.2, 0.21, 0.22], range(1, 2; length = n - 4), 1e8)
    Astiff = Symmetric(vectors * Diagonal(stiffValues) * vectors')
    X = orthonormal(hcat(vectors[:, 1:3] .+ 1e-3 .* randn(rng, n, 3),
                         vectors[:, n] .+ 0.3 .* randn(rng, n)))
    S = X * eigen(Symmetric(X' * Astiff * X)).vectors
    stiffModel = Quadratics._spaceModel(S, Astiff * S, 0.0)
    R = Astiff * S - S * stiffModel.H
    ρ = [norm(R[:, j]) for j in 1:4]
    @test ρ[4] > 1e9 * maximum(ρ[1:3])
    @test (stiffModel.L' * stiffModel.L) ./ (ρ * ρ') ≈
          (R' * R) ./ (ρ * ρ') atol = 1e-12
    # The bound for the three soft Ritz vectors as the cluster: the bottom
    # of the carry's matrix from the exact blocks (in BigFloat), a lower
    # bound of λ_min, and nearly all of it.
    softComplement = nullspace(Matrix(S[:, 1:3]'))
    γstiff = eigmin(Symmetric(softComplement' * Astiff * softComplement)) *
             (1 - 1e-6)
    stiffBound = Quadratics._carriedBound(stiffModel, 3, γstiff,
                                          opnorm(Astiff))
    Ab, Sb = big.(Matrix(Astiff)), big.(S)
    Hb = Sb' * Ab * Sb
    Hb = (Hb + Hb') / 2
    Lb = Matrix(qr(Ab * Sb - Sb * Hb).R)
    cornerb = big(γstiff) * I + Lb[:, 4:4] * Lb[:, 4:4]' ./
                                (Hb[4, 4] - big(γstiff))
    exactBottom = hermitianEigen(JuliaBackend(),
                                 [Hb Lb'; Lb cornerb])[1][1]
    @test stiffBound.ℓ ≈ Float64(exactBottom) rtol = 1e-6
    @test 0.99 * eigmin(Astiff) <= stiffBound.ℓ <= eigmin(Astiff)
end


DEBUGGING &&
@testset "iterative definiteCheck: indefinite, \
          small and high-precision problems" begin
    rng = Xoshiro(62)
    # An indefinite A: the minimum eigenvalue is negative.
    M = randn(rng, 3, 3)
    q = Quadratic(30; D = Diagonal(1 .+ rand(rng, 30)),
                  lowRank = LowRank(randn(rng, 30, 3), Hermitian(M + M')))
    direct = definiteCheck(q)
    @test direct.negativeCount >= 1
    for method in (PreconditionedLanczos(),
                   PreconditionedLanczos(; preconditioner = :none))
        @test definiteCheck(q; method).λ ≈ direct.λ rtol = 1e-9
    end
    # n smaller than the block.
    q = Quadratic(2; D = [1.0, 3.0], lowRank = LowRank([1.0, 1.0]))
    for method in
        (PreconditionedLanczos(), PreconditionedLanczos(; blockSize = 1))
        @test definiteCheck(q; method).λ ≈ (6 - sqrt(8)) / 2 rtol = 1e-12
    end
    # Twice64: converges to its own (much smaller) default tolerance.
    q = moderateQuadratic(rng, Twice64, 16)
    method = PreconditionedLanczos(Twice64)
    result = definiteCheck(q; method)
    @test result.status === :converged && method.tolerance < 1e-20
    @test abs(result.λ - definiteCheck(q).λ) <=
          10 * method.tolerance * normBound(q)
    # Out of iterations.
    result = definiteCheck(
        moderateQuadratic(rng, Float64, 40);
        method = PreconditionedLanczos(;
            maxIterations = 1, preconditioner = :none))
    @test result.status === :maxIterations && result.iterations == 1
end

# Structured families of quadratics A = D + UCUᴴ, including the hard ones for
# product-based methods: isolated outliers far above a finely spaced bottom, a
# diagonal spanning eight orders, A_λ.
function familyQuadratic(name, rng, n)
    # D in [1, 2], rank 3 with ‖UCUᴴ‖ ≈ 2000
    if name == :outliers
        M = randn(rng, 3, 3)
        return Quadratic(n; D = Diagonal(1 .+ rand(rng, n)),
                         lowRank = LowRank(randn(rng, n, 3), M * M'))
    elseif name == :psdWall
        return Quadratic(n; D = Diagonal(exp10.(range(0, -8; length = n))),
                         lowRank = LowRank(randn(rng, n, 2), [1.0 0; 0 1]))
    elseif name == :repeated
        return Quadratic(n; D = Diagonal([i <= n ÷ 2 ? 1.0 : 2.0 for i in 1:n]),
                         lowRank = LowRank(randn(rng, n, 2), [1.0 0; 0 1]))
    elseif name == :indefinite
        M = randn(rng, 3, 3)
        return Quadratic(n; D = Diagonal(randn(rng, n)),
                         lowRank = LowRank(randn(rng, n, 3), M + M'))
    elseif name == :lagrangian
        return subsetSumLagrangian(Float64.(rand(rng, 1:(2^10), n)), 0.0,
                                   0.1 .+ rand(rng, n))
    end
end

DEBUGGING &&
@testset "preconditioned Lanczos: reliability" begin
    method = PreconditionedLanczos()
    agrees(q, result) = result.status === :converged &&
                        abs(result.λ - definiteCheck(q).λ) <=
                        10 * method.tolerance * normBound(q)
    # Every family, several seeds and sizes: it finds λ_min itself, not just an
    # eigenvalue.
    for family in (:outliers, :psdWall, :repeated, :indefinite, :lagrangian),
        n in (50, 200), seed in 1:3
        q = familyQuadratic(family, Xoshiro(seed), n)
        result = definiteCheck(q; method)
        @test agrees(q, result)
        @test result.products <= 150
    end

    # Subset sum: the preconditioned operator is sign(Λ − σ) + ttᵀ, so every
    # Lanczos run ends within a few blocks, on both branches and at any κ.
    for κ in (0.25, 0.5, 1.0), seed in 1:3
        rng = Xoshiro(seed)
        n = 40
        s = Float64.(rand(rng, 1:2^round(Int, κ * n), n))
        v = floor(sum(s) / 2)
        for scale in (1e-3, 1.0, 1e3)
            q = subsetSumLagrangian(s, v, scale .* (0.5 .+ rand(rng, n)))
            result = definiteCheck(q; method)
            @test agrees(q, result) && result.products <= 60
        end
        λ = 0.5 .+ rand(rng, n)
        k = rand(rng, 1:n)
        vλ⁽ᵏ⁾ = sum(s[j]^2 / λ[j] for j in 1:n if j != k)
        # inside and outside the wall
        for δ in (0.5, 1e-6, -1e-6, -0.5)
            λ[k] = -s[k]^2 / (1 + vλ⁽ᵏ⁾) * (1 - δ)
            q = subsetSumLagrangian(s, v, λ)
            result = definiteCheck(q; method)
            @test agrees(q, result)
            # The sign is resolved wherever |λ_min| exceeds what products with
            # A can resolve (tolerance·‖A‖; near the wall at κ ≥ 0.5 it does
            # not, and only the direct method's inertia count decides).
            if abs(definiteCheck(q).λ) > 10 * method.tolerance * normBound(q)
                @test (result.λ < 0) == (δ < 0)
            end
        end
    end

    # No lock-in: started exactly on an eigenvector of a higher eigenvalue (the
    # top of a decoupled cluster, or the second and the top eigenvector of a
    # coupled problem), with one column per block, it still finds λ_min.
    for seed in 1:3, width in (1e-9, 1e-3), preconditioner in (:diagonal, :none)
        rng = Xoshiro(seed)
        n = 80
        d = vcat(1 .+ width .* sort(rand(rng, 6)), 2 .+ rand(rng, n - 6))
        q = Quadratic(n; D = Diagonal(d),
                      lowRank = LowRank(randn(rng, n, 2) .*
                                        vcat(zeros(6), ones(n - 6)),
                                        [1.0 0; 0 3.0]))
        top = zeros(n)
        top[6] = 1
        oneColumn = PreconditionedLanczos(; blockSize = 1, preconditioner)
        result = definiteCheck(q; method = oneColumn, warmStart = top)
        @test result.status === :converged &&
              abs(result.λ - minimum(d)) <=
              10 * oneColumn.tolerance * normBound(q)
    end
    rng = Xoshiro(4)
    M = randn(rng, 2, 2)
    q = Quadratic(60; D = Diagonal(1 .+ rand(rng, 60)),
                  lowRank = LowRank(randn(rng, 60, 2), Hermitian(M + M')))
    vectors = eigen(Symmetric(-homogeneousMatrix(q)[2:end, 2:end])).vectors
    for warm in (vectors[:, 2], vectors[:, end])
        @test agrees(
            q,
            definiteCheck(
                q;
                method = PreconditionedLanczos(; blockSize = 1),
                warmStart = warm))
    end
    # Started exactly on a higher eigenvector of a subset-sum Lagrangian, the
    # confirming run found θ₁ ≈ −1, but through a congruence that mapped it to a
    # decrease below the tolerance, and returned that eigenvalue as converged
    # (9 of 540 such starts, eigenvectors 5 to 15). Run at σ − resolvable, the
    # confirming run is an inertia test and finds the eigenvalues below.
    for (seed, n, k, blockSize) in
        ((1, 50, 9, 1), (1, 200, 10, 2), (2, 200, 15, 1), (3, 200, 7, 2),
         (3, 200, 15, 1))
        qk = familyQuadratic(:lagrangian, Xoshiro(seed), n)
        warm = eigen(Symmetric(-homogeneousMatrix(qk)[2:end, 2:end])).vectors[:,
                                                                              k]
        result = definiteCheck(qk; method = PreconditionedLanczos(; blockSize),
                               warmStart = warm)
        @test agrees(qk, result)
    end
    # The same mechanism with a floor far below the gaps of a decoupled cluster
    # (six eigenvalues within 1e-10, smallDiagonal = 1e-14): started on the top
    # member, the old confirming run returned the fifth.
    rngCluster = Xoshiro(3)
    dc = vcat(1 .+ 1e-10 .* sort(rand(rngCluster, 6)),
              2 .+ rand(rngCluster, 74))
    qc = Quadratic(80; D = Diagonal(dc),
                   lowRank = LowRank(randn(rngCluster, 80, 2) .*
                                     vcat(zeros(6), ones(74)), [1.0 0; 0 3.0]))
    top = zeros(80)
    top[6] = 1
    for blockSize in (1, 2)
        tinyFloor = PreconditionedLanczos(; tolerance = 1e-14,
                                          smallDiagonal = 1e-14, blockSize)
        result = definiteCheck(qc; method = tinyFloor, warmStart = top)
        @test result.status === :converged &&
              abs(result.λ - minimum(dc)) <= 1000 * eps() * normBound(qc)
    end
    # An exactly repeated minimum, zero diagonal entries, and no diagonal at
    # all.
    d = vcat(fill(0.5, 3), 1 .+ rand(rng, 57))
    q = Quadratic(60; D = Diagonal(d),
                  lowRank = LowRank(randn(rng, 60, 3) .*
                                    vcat(zeros(3), ones(57)),
                                    Matrix(1.0I, 3, 3)))
    @test definiteCheck(q; method = PreconditionedLanczos(; blockSize = 1)).λ ≈
          0.5 rtol = 1e-9
    d[1:5] .= 0
    q = Quadratic(60; D = Diagonal(d),
                  lowRank = LowRank(randn(rng, 60, 2), [1.0 0; 0 1]))
    @test agrees(q, definiteCheck(q; method))
    q = Quadratic(
        60;
        lowRank = LowRank(
            randn(rng, 60, 4), Hermitian(M[[1, 2, 1, 2], [1, 2, 2, 1]] + I)))
    @test agrees(q, definiteCheck(q; method))

    # A tolerance below rounding: the runs stop decreasing the shift, or move
    # it by rounding noise, and without the no-decrease rule the loop restarts
    # until maxIterations (it did: 200 iterations). It must stop early instead,
    # at λ_min to rounding, and say the tolerance was out of reach.
    rng = Xoshiro(1)
    s = Float64.(rand(rng, 1:2^20, 40))
    graded = subsetSumLagrangian(s, floor(sum(s) / 2), 0.5 .+ rand(rng, 40))
    M = randn(rng, 3, 3)
    outliers = Quadratic(60; D = Diagonal(1 .+ rand(rng, 60)),
                         lowRank = LowRank(randn(rng, 60, 3), M * M'))
    for q in (graded, outliers)
        unreachable = PreconditionedLanczos(; tolerance = 1e-18)
        result = definiteCheck(q; method = unreachable)
        @test result.status === :stagnated && result.iterations <= 30
        @test result.residual > unreachable.tolerance
        @test abs(result.λ - definiteCheck(q).λ) <= 100 * eps() * normBound(q)
    end
    # The rule must not fire early on a graded problem, whose shift moves by
    # less than ε‖A‖ per run while the vector still improves: 1e-16 is
    # reachable.
    result = definiteCheck(graded;
                           method = PreconditionedLanczos(; tolerance = 1e-16))
    @test result.status === :converged && result.residual <= 1e-16

    # λ is the Rayleigh quotient of w, to the rounding of one product with A.
    # Uᴴw is computed to about ε|U|ᴴ|w|, and that error enters the quotient
    # once against Uᴴw and once against itself, so the scale is
    # |w|ᴴ|D||w| + ‖C‖‖|U|ᴴ|w|‖(‖Uᴴw‖ + ε‖|U|ᴴ|w|‖); near the wall of a graded
    # problem Uᴴw is small, and the scale is far below ε‖A‖. The last shift,
    # reported before, is computed through the Krylov basis and was off the
    # quotient of its own vector by up to 4e-4 here.
    Mc = randn(rng, ComplexF64, 3, 3)
    complexOutliers = Quadratic{ComplexF64}(60;
                                            D = Diagonal(1 .+ rand(rng, 60)),
                                            lowRank = LowRank(randn(rng,
                                                                    ComplexF64,
                                                                    60, 3),
                                                              Hermitian(Mc *
                                                                        Mc')))
    rngWide = Xoshiro(4)                       # weights up to 2⁴⁰ (κ = 1)
    s = Float64.(rand(rngWide, 1:2^40, 40))
    rand(rngWide, 40)
    wide = subsetSumLagrangian(s, floor(sum(s) / 2), 0.5 .+ rand(rngWide, 40))
    for q in (graded, wide, outliers, complexOutliers),
        tolerance in (1e-18, 1e-16, 1e-12, ε(eltype(q))^(2 / 3))
        result = definiteCheck(q;
                               method = PreconditionedLanczos(eltype(q);
                                                              tolerance))
        w = result.w
        group = only(q.lowRank)
        absUw = abs.(group.U)' * abs.(w)
        scale = sum(abs.(q.D.diag) .* abs2.(w)) +
                opnorm(Array(group.C)) *
                norm(absUw) *
                (norm(group.U' * w) + ε(eltype(q)) * norm(absUw))
        @test abs(result.λ - rayleigh(q, w)) <= 10 * ε(eltype(q)) * scale
        # The status agrees with the residual it reports: a confirmed fixed
        # point is :stagnated only if its final residual misses the tolerance
        # (`wide` at 1e-18 used to report :stagnated with a residual of
        # 1.7e-26).
        @test result.status in (:converged, :stagnated)
        @test (result.status === :converged) == (result.residual <= tolerance)
        @test abs(result.λ - definiteCheck(q).λ) <=
              max(10 * tolerance, 100 * ε(eltype(q))) * normBound(q)
    end

    # A = 0 stored with a zero diagonal: the floor of M_σ falls back to 1
    # (it was 0, which made M_σ^(−1/2) infinite and the run empty).
    for q in (Quadratic(3; D = Diagonal(zeros(3))),
              Quadratic(4; D = Diagonal(zeros(4)),
                        lowRank = LowRank(randn(rng, 4, 1), zeros(1, 1))))
        result = definiteCheck(q; method)
        @test result.status === :converged &&
              result.λ == 0 &&
              result.residual == 0
    end
end

DEBUGGING &&
@testset "preconditioned Lanczos on the device: \
          $T" for T in (Float64, ComplexF64)
    rng = Xoshiro(63)
    M = rnd(rng, T, 3, 3)
    qc = Quadratic{T}(60; D = Diagonal(1 .+ rand(rng, 60)),
                      lowRank = LowRank(rnd(rng, T, 60, 3), Hermitian(M * M')))
    q = adapt(JLArray, qc)
    result = definiteCheck(q; method = PreconditionedLanczos(T))
    @test result.w isa JLArray && result.status === :converged
    @test abs(result.λ - definiteCheck(qc).λ) <=
          10 * PreconditionedLanczos(T).tolerance * normBound(qc)
end

# =============================================================================
# Methods, results and certificates
# =============================================================================

DEBUGGING &&
@testset "preconditioned Lanczos: the sign by structured counts \
          ($(B.name))" for B in REAL_BACKENDS
    # A = D + ssᵀ with ‖ssᵀ‖ ≈ 10¹⁴ and d_max = 4·10⁻¹⁹: the confirming shift,
    # 100ε‖A‖ below λ, certifies nothing about the sign; the counts at
    # ±singularTolerance·d_max do (developer notes §7).
    n = 12
    s = collect(1.0:n) .* 2.0^20
    for t in (4e-19, -1e-19)
        d = fill(4e-19, n)
        d[1] = t
        q = B.to(Quadratic(n; D = d, lowRank = LowRank(s, 0.0)))
        λexact = Float64(exactEigen(q)[1][1])
        counted = definiteCheck(q; method = PreconditionedLanczos())
        uncounted = definiteCheck(q; method = PreconditionedLanczos(;
                                                     signCounts = false))
        window = PreconditionedLanczos().singularTolerance * 4e-19
        @test counted.status === :converged
        @test uncounted.negativeCount === nothing &&
              uncounted.bracket[1] < -window
        @test counted.bracket[1] <= λexact <= counted.bracket[2]
        if t > 0
            @test counted.negativeCount == 0 && counted.bracket[1] == window
        else
            @test counted.negativeCount == 1 && counted.bracket[2] == -window
        end
        @test counted.coreRank == 1
    end
end

DEBUGGING &&
@testset "preconditioned Lanczos: an end of its bracket that contradicts \
          the counts" begin
    # The ends the counts leave are the products': the confirming shift and
    # λ, a Rayleigh quotient, each right to a product's rounding, which here
    # (d_max = 4·10⁻¹⁹ under ‖A‖ ≈ 10¹⁴) is far above the window. Julia
    # 1.10's random start gave the quotient 0.0 for λ_min = 4·10⁻¹⁹, and the
    # bracket, clamped to the count's lower end, became
    # (window, window), which excludes λ_min. The structure's bound takes
    # the place of an end that contradicts a count.
    n = 12
    s = collect(1.0:n) .* 2.0^20
    method = PreconditionedLanczos()
    sign(q, bracket) = Quadratics._lanczosSign(method, q, bracket, 4e-19,
                                               normBound(q), Workspace())
    window = method.singularTolerance * 4e-19
    definite = Quadratic(n; D = fill(4e-19, n), lowRank = LowRank(s, 0.0))
    bracket, negativeCount, _ = sign(definite, (-1.0, 0.0))
    @test bracket == (window, 4e-19) && negativeCount == 0
    @test sign(definite, (-1.0, 1e-17))[1] == (window, 1e-17)   # no conflict
    # An upper end above the lower one but below λ_min, which no count had
    # checked: a run from one warm start in eleven gave 2.71·10⁻¹⁹ for
    # λ_min = 4·10⁻¹⁹. A count at that end finds nothing below it, and the
    # structure's bound takes its place.
    @test sign(definite, (-1.0, 2.710505431213761e-19))[1] == (window, 4e-19)
    # A quotient below −window but within a product's rounding of it
    # (100ε‖A‖ ≈ 16 here) is that rounding as well: Julia 1.10's start gave
    # −2.2·10⁻¹⁹ for λ_min = 4·10⁻¹⁹, the counts were skipped, and the
    # bracket (−resolvable, −2.2·10⁻¹⁹) excluded λ_min. The counts decide
    # there; an upper end farther below than the rounding stands.
    bracket, negativeCount, _ = sign(definite, (-26206.0, -2.2e-19))
    @test bracket == (window, 4e-19) && negativeCount == 0
    rounding = 100 * eps() * normBound(definite)
    @test sign(definite, (-26206.0, -2rounding)) ==
          ((-26206.0, -2rounding), nothing, nothing)
    d = fill(4e-19, n)
    d[1] = -1e-19
    violated = Quadratic(n; D = d, lowRank = LowRank(s, 0.0))
    λexact = Float64(exactEigen(violated)[1][1])
    bracket, negativeCount, _ = sign(violated, (window / 2, 1e-17))
    @test negativeCount == 1 && bracket[2] == -window
    @test bracket[1] <= λexact <= bracket[2]
    # Below −window too a quotient stands only where a count finds an
    # eigenvalue below it; −window, which the counts certify, takes the
    # place of one below λ_min (−9.9·10⁻²⁰ here).
    @test sign(violated, (-26206.0, λexact / 2))[1] == (-26206.0, λexact / 2)
    @test sign(violated, (-26206.0, 2λexact))[1] == (-26206.0, -window)
    d[1] = d[2] = 0                  # λ_min = 0 exactly, by interlacing
    atWall = Quadratic(n; D = d, lowRank = LowRank(s, 0.0))
    bracket, negativeCount, _ = sign(atWall, (window / 2, window / 4))
    @test bracket == (-window, window) && negativeCount == 0
end

# A zero diagonal entry under a factored part that is not small there, at
# the wall: d₁ = 0 beside entries on [0.05, 1], a positive semidefinite
# factored part of rank r, and the bottom eigenvalue of their sum lowered to
# δ along its eigenvector (in BigFloat). Returns q and the exact eigenvalues
# of its operator, ascending.
function flooredQuadratic(rng, T, n, r, δ)
    RealT = real(T)
    d = RealT.(vcat(0, range(0.05, 1; length = n - 1)))
    U = rnd(rng, T, n, r) ./ RealT(sqrt(n))
    values, vectors = exactEigen(Quadratic{T}(
        n; D = Diagonal(d), lowRank = LowRank(U, Matrix{RealT}(I, r, r))))
    core = Matrix(Diagonal(vcat(ones(RealT, r),
                                -RealT(values[1] - big(δ)))))
    q = Quadratic{T}(n; D = Diagonal(d),
                     lowRank = LowRank(hcat(U, T.(vectors[:, 1])), core))
    return q, exactEigen(q)[1]
end

DEBUGGING &&
@testset "preconditioned Lanczos: a diagonal entry at the congruence's \
          floor: $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    T <: Union{BigFloat, Complex{BigFloat}} && continue
    # M_σ holds its floor on the zero entry's coordinate, N_σ an entry of
    # 1/smallDiagonal times the factored part's there, and the runs' Ritz
    # values round at ε‖N‖, in Float64 above the margin of the confirming
    # run at a tolerance of 10⁻¹³. Its shift then stood above λ_min (on
    # these two seeds by 7·10⁻¹³ for λ_min = 10⁻⁹: a bracket with its ends
    # in the wrong order, which the split took for its own). The lower end
    # carries the congruence's rounding, so Lanczos's bracket holds λ_min,
    # loosely; the split's bound, from products with A alone, stays tight.
    n, r, δ = 32, 3, 1e-9
    lanczos = PreconditionedLanczos(T; tolerance = 1e-13, signCounts = false)
    for seed in (7, 8)
        q, values = flooredQuadratic(Xoshiro(seed), T, n, r, δ)
        q = B.to(q)
        λmin, normA = values[1], normBound(q)
        rounding = 100 * ε(T) * normA
        plain = definiteCheck(q; method = lanczos)
        lower, upper = plain.bracket
        @test lower <= λmin <= upper + rounding
        @test plain.λ == upper
        @test within(rayleigh(q, plain.w), upper) atol = rounding
        for method in (SplitLanczos(T; lanczos), SplitLanczos(T))
            result = definiteCheck(q; method)
            lower, upper = result.bracket
            @test 0 < lower <= λmin <= upper + rounding
            @test λmin - lower <= 3 * rounding + 1e-3 * δ
        end
    end
end

DEBUGGING &&
@testset "preconditioned Lanczos: the confirming run keeps the vector it \
          confirms: $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    # λ_min = 1 on e₁, where M_σ sits at its floor, and the next eigenvalue,
    # 1 + gap, on (e₂ + e₃)/√2, where M_σ ≈ 10⁶ (the third is 10⁶). At the
    # confirming shift the pencil (A − σ, M_σ) is least on the second, which
    # was the confirming run's lowest Ritz vector and replaced the converged
    # one: λ = 1 + gap, :converged, from every start (developer notes §7,
    # "The confirming run's vector").
    method = PreconditionedLanczos(T)
    RealT = real(T)
    resolvable = max(method.tolerance, 100 * ε(T)) * 10^6
    u = T[0, 1, 1] ./ sqrt(RealT(2))
    for gap in (10, 10^4) .* resolvable, seed in 1:3
        core = fill(1 + RealT(gap) - 10^6, 1, 1)
        q = B.to(Quadratic(3; D = Diagonal(RealT[1, 10^6, 10^6]),
                           lowRank = LowRank(reshape(u, 3, 1), core)))
        result = definiteCheck(q; method, rng = Xoshiro(seed))
        lower, upper = result.bracket
        @test result.status === :converged
        @test within(result.λ, 1; atol = resolvable)
        @test lower <= 1 <= upper + 100 * ε(T) * 10^6
    end
end

@testset "preconditioned Lanczos: a run's blocks stay orthogonal to its \
          basis: $(B.name)" for B in REAL_BACKENDS
    # An exhaustive run on a diagonal of five values, one of them a cluster
    # split by 10⁻⁷. Toward the invariant subspace a block's columns come
    # out of the projection nearly parallel; their normalization keeps the
    # small difference and scales up what the projection left along the
    # basis, which one pass left orthonormal to 10⁻⁹ only in half of these
    # runs (developer notes §7, "The run's blocks, against the basis"). The
    # basis is the run's buffer in its workspace, a column for each product.
    T = Float64
    n = 64
    for blockSize in (2, 3, 4), seed in 1:8
        rng = Xoshiro(seed)
        d = ones(T, n)
        d[1:2] .= 6.5e-3
        d[n-2:n] .= (1.5, 2.2, 3.4)
        d[3:n-3] .+= 1e-7 .* randn(rng, n - 5)
        diagonal = B.to(d)
        workspace = Workspace()
        θ, _, _, _, products = Quadratics._lanczosRun(
            X -> diagonal .* X, B.to(randn(rng, n, blockSize)),
            PreconditionedLanczos(T; blockSize), workspace; exhaustive = true)
        basis = Array(only(buffer for (key, buffer) in workspace.arrays
                           if key isa Tuple && first(key) === :krylovBasis)
                      )[:, 1:products]
        @test opnorm(basis' * basis - I) <= 1e3 * ε(T)
        @test abs(θ - minimum(d)) <= 1e3 * ε(T)
    end

    # The check that found it (the playground's heldCongruence.jl, T10): a
    # wall at θ = 10⁻¹⁰ on two equal diagonal entries μ = 10⁻⁶, under the
    # congruence's floor, held to the complement of its turned eigenvector
    # with the congruence held too. The confirming run went on from such a
    # block to a singular basis, whose projected matrix has an eigenvalue of
    # −10⁻¹⁵ on a combination of columns that is zero; the check took it as
    # found, and ended :stagnated with a lower end 10⁸ times the method's
    # resolution below λ_min of the complement, in 4 of these 40 starts.
    if B.name == "CPU"
        rng = Xoshiro(3)
        μ, θ, weight = 1e-6, 1e-10, 0.1
        d = 1 .+ rand(rng, n)
        U = randn(rng, n, 3) ./ sqrt(n)
        b = randn(rng, n)
        U[1:2, :] .= 0
        b[1:2] .= 0
        b ./= norm(b)
        d[1:2] .= μ
        s = zeros(n)
        s[1:2] .= 1 / sqrt(2)
        shifted = cholesky(Symmetric(Diagonal(d) + U * U' - θ * I))
        t = weight / (1 - weight) * (μ - θ)^2 * sum(abs2, shifted \ b)
        v = sqrt(t / (1 + t)) .* s .+ sqrt(1 / (1 + t)) .* b
        x = shifted \ v
        core = fill(-1 / dot(v, x), 1, 1)
        q = Quadratic(n; D = d, lowRank = [LowRank(U, Matrix{T}(I, 3, 3)),
                                           LowRank(reshape(v, :, 1), core)])
        turned = randn(Xoshiro(3), n, 1)
        Z = Matrix(qr(x ./ norm(x) .+ 1e-3 .* turned ./ norm(turned)).Q)[:, 1:1]
        complement = nullspace(Z')
        λB = eigmin(Symmetric(complement' * (Diagonal(d) + U * U' +
                                             core[1] .* v * v') * complement))
        held = Quadratics._heldToSpan(q, Quadratics._wallBasis(q, Z))
        method = PreconditionedLanczos(T; signCounts = false)
        resolvable = max(method.tolerance, ε(T)) * normBound(held)
        for seed in 0:39
            check = definiteCheck(held; method, rng = Xoshiro(seed))
            @test check.status === :converged
            @test -1e3 * ε(T) * normBound(held) <= λB - check.bracket[1] <=
                  10 * resolvable
            @test abs(check.λ - λB) <= 10 * resolvable
        end
    end
end

DEBUGGING &&
@testset "method objects" begin
    # Defaults follow the precision, and every tolerance is a visible field.
    @test DirectSolve(BigFloat).smallDiagonal <
          DirectSolve(Twice64).smallDiagonal <
          DirectSolve().smallDiagonal
    @test DirectEigen(Twice64).tolerance == 4 * eps(Twice64)
    @test ConjugateGradient().tolerance ≈ eps()^(2 / 3)
    @test DirectSolve(; smallDiagonal = 0.5).smallDiagonal == 0.5
    @test_throws ArgumentError DirectSolve(; smallDiagonal = -1)
    @test_throws ArgumentError DirectEigen(; inverseIterations = -1)
    @test_throws ArgumentError ConjugateGradient(; preconditioner = :ilu)
    @test PreconditionedLanczos(Twice64).tolerance <
          PreconditionedLanczos().tolerance
    @test PreconditionedLanczos().preconditioner === :diagonal &&
          PreconditionedLanczos().blockSize == 2
    @test_throws ArgumentError PreconditionedLanczos(; blockSize = 0)
    @test_throws ArgumentError PreconditionedLanczos(; blockSize = 4,
                                                     krylovDimension = 6)
    @test_throws ArgumentError PreconditionedLanczos(; preconditioner = :ilu)
    @test_throws ArgumentError PreconditionedLanczos(; innerTolerance = -1)
    @test ConjugateGradient().stiffness ≈ 1 / sqrt(eps()) &&
          ConjugateGradient(; stiffness = Inf).stiffness == Inf
    @test_throws ArgumentError ConjugateGradient(; stiffness = -1)
    @test PreconditionedLanczos().signCounts &&
          PreconditionedLanczos().singularTolerance ≈ 100 * eps()
    @test_throws ArgumentError PreconditionedLanczos(; singularTolerance = -1)
end

DEBUGGING &&
@testset "certificates are consistent" begin
    rng = Xoshiro(80)
    q = definiteQuadratic(rng, Float64, 10)
    A, rhs = exactSystem(q)
    # The reported residual is the normwise backward error, recomputed exactly.
    for method in (DirectSolve(), ConjugateGradient(; preconditioner = :none))
        result = solve(q; method)
        xb = big.(result.x)
        backward = Float64(norm(A * xb - rhs) /
                           (normBound(q) * norm(xb) + norm(rhs)))
        @test result.residual ≈ backward rtol = 0.5 atol = 10 * eps()
    end
    # ‖Aw − λw‖/‖A‖ for the eigenpair, recomputed exactly.
    for method in (DirectEigen(), PreconditionedLanczos(),
                   PreconditionedLanczos(; preconditioner = :none))
        result = definiteCheck(q; method)
        wb = big.(result.w)
        @test result.residual ≈
              Float64(norm(A * wb - result.λ * wb) /
                      normBound(q)) rtol = 0.5 atol = 10 * eps()
    end
    @test occursin("status = :converged", sprint(show, solve(q)))
    @test occursin("negativeCount = 0", sprint(show, definiteCheck(q)))
    @test occursin(
        "direction found",
        sprint(
            show,
            solve(-q; method = ConjugateGradient(; preconditioner = :none))))
end

@testset "high-precision tiers: every operation once \
          ($T)" for T in (EXTENDED ? () :
                          (Twice64, BigFloat, Complex{BigFloat}))
    # The debugging tier runs the batteries above in Float64 and ComplexF64;
    # this covers Twice64 and BigFloat once per operation (Complex{Twice64}
    # meets the new code in test_pointwise.jl; the extended tier runs the
    # batteries in all of them).
    rng = Xoshiro(90)
    n = 6
    q = randomQuadratic(rng, T, n)
    Q, _ = denseHomogeneous(q)
    @test homogeneousMatrix(q) ≈ Q rtol = tolerance(T)
    x, Y = rnd(rng, T, n), rnd(rng, T, n, 2)
    x̂, F = dense(lift(x)), dense(lift(x, Y))
    @test agree(evaluate(q, x), real(dot(x̂, Q * x̂)), norm(Q) * norm(x̂)^2, T)
    @test agree(pair(q, x, Y), real(tr(Q * F * F')), norm(Q) * norm(F)^2, T)
    @test dense(hMul(q, lift(x, Y))) ≈ Q * F rtol = tolerance(T)
    @test applyA(q, Y) ≈ -Q[2:end, 2:end] * Y rtol = tolerance(T)
    p = randomQuadratic(rng, T, n)
    P, _ = denseHomogeneous(p)
    @test agree(traceInner(q, p), real(tr(Q * P)), norm(Q) * norm(P), T)
    @test homogeneousMatrix(weightedSum([0.5, -2], [q, p])) ≈
          0.5 * Q - 2 * P rtol = tolerance(T)
    definite = definiteQuadratic(rng, T, n)
    A, rhs = exactSystem(definite)
    @test relativeError(solve(definite).x, A \ rhs) <= 1e5 * ε(T)
    @test abs(definiteCheck(definite).λ - exactEigen(definite)[1][1]) <=
          1e3 * ε(T) * normBound(definite)
end

@testset "non-finite data: the direct methods refuse it" begin
    # A NaN in D made DirectEigen's bracket widening loop forever.
    for bad in (NaN, Inf)
        q = Quadratic(3; b = ones(3), D = [1.0, bad, 2.0],
                      lowRank = LowRank(ones(3)))
        @test_throws ArgumentError definiteCheck(q)
        @test_throws ArgumentError definiteCheck(q; method = InertiaCount())
        @test_throws ArgumentError solve(q)
        coupled = Quadratic(4; D = [1.0, bad, 2.0, 1.0], blockSizes = [2, 2],
                            couplings = PointwiseCoupling(1, 2, [0.1, 0.1]))
        @test_throws ArgumentError definiteCheck(coupled)
    end
end

@testset "PreconditionedLanczos keeps a Float32 problem in Float32" begin
    # Its tolerance (a Float64 field) had promoted the confirming runs, and
    # in some instances the returned λ, w and bracket, to Float64.
    rng = Xoshiro(612)
    for _ in 1:40
        n = 30
        q = Quadratic{Float32}(n; D = 0.1f0 .+ rand(rng, Float32, n),
                               lowRank = LowRank(randn(rng, Float32, n, 2),
                                                 zeros(Float32, 2),
                                                 Matrix{Float32}(I, 2, 2)))
        result = definiteCheck(q; method = PreconditionedLanczos(Float32))
        @test result.λ isa Float32 && result.w isa Vector{Float32} &&
              result.bracket isa Tuple{Float32, Float32}
        @test result.status === :converged
    end
end

# =============================================================================
# Soft spots found by stress tests on small instances
# =============================================================================

DEBUGGING &&
@testset "the bordered system with more stiff columns than coordinates: \
          the core equilibrated on its own" begin
    # Six columns on two coordinates without a diagonal, so both coordinates
    # are in S and the core −Λ⁻¹ alone makes the bordered system nonsingular
    # once they have pivoted; the core in blocks of orders 1, 2 and 3, scaled
    # by s (a stress instance, rounded). Scaled by the largest entry of its
    # whole row, the core stayed far below U_S and the elimination lost it:
    # from s = 10¹⁶ on the solve of this system of condition 1.7 × 10³ was
    # wrong by 4 × 10⁻² to 2.2, :converged with a residual of 10⁻⁵.
    U = [1.5 -1.2e-6 -1530.7 -1.04 1.13 -1.48;
         -0.166 1.49e-6 793.9 0.19 0.9 -0.256]
    C = zeros(6, 6)
    C[1, 1] = -1.2e-7
    C[2:3, 2:3] = [8.9e-5 9.9e-4; 9.9e-4 1.8e-3]
    C[4:6, 4:6] = [1.73 -0.72 2.16; -0.72 2.2 1.04; 2.16 1.04 -0.13]
    β = [-0.41, -0.44, 0.16, 1.32, -1.21, 0.06]
    for s in (1.0, 1e12, 1e16, 1e50, 1e100), T in (Float64, ComplexF64)
        q = Quadratic{T}(2; b = T[1.37, 1.05],
                         lowRank = LowRank(T.(U), T.(β), T.(s .* C)))
        A, rhs = exactSystem(q)
        values = Float64.(abs.(exactEigen(q)[1]))
        condition = maximum(values) / minimum(values)
        @test condition < 2e3
        result = solve(q)
        @test relativeError(result.x, A \ rhs) <= 1e3 * eps() * condition
        @test result.residual <= 1e3 * eps()
        @test result.negativeCount == 0 && result.status === :converged
        # The counts, through the same systems: below, between and above
        # the two eigenvalues.
        λ₁, λ₂ = Float64.(exactEigen(q)[1])
        systems = Quadratics._ShiftedSystems(q, DirectEigen(T), Workspace())
        @test [Quadratics._certainValue(Quadratics._countBelow(systems, σ))
               for σ in (λ₁ / 2, (λ₁ + λ₂) / 2, 2λ₂)] == [0, 1, 2]
    end
    rng = Xoshiro(701)
    # Without S the scaling is the one of a core alone: the largest entry of
    # each row, to the last bit.
    B = randn(rng, 5, 5) .* 10.0 .^ rand(rng, -8:8, 5)
    B = (B + B') / 2
    @test Quadratics._equilibration(B, 0) ==
          [2.0^(-fld(exponent(maximum(abs, B[i, :])), 2)) for i in 1:5]
    # With S, the core rows by their own block and the rows of S against it.
    scaling = Quadratics._equilibration(B, 2)
    @test scaling[3:5] ==
          [2.0^(-fld(exponent(maximum(abs, B[i, 3:5])), 2)) for i in 3:5]
    scaled = scaling .* B .* scaling'
    @test all(i -> 0.5 <= max(sqrt(abs(scaled[i, i])),
                              maximum(abs, scaled[i, 3:5])) < 2, 1:2)
end

DEBUGGING &&
@testset "the bordered system's row of S at a zero pivot beside a \
          subnormal border" begin
    # A coordinate whose dᵢ − σ is zero beside a subnormal row of U_S: the
    # power of two that equilibrates its row, the reciprocal of its largest
    # entry, overflowed to Inf, and the counts there refused the system as
    # not finite (found on a mixed quadratic's realification: a complex
    # coordinate whose only coupling was subnormal, at σ on its diagonal).
    # A = [10⁻⁶²² 10⁻³¹¹; 10⁻³¹¹ 2], λ ≈ 5 × 10⁻⁶²³ and 2.
    q = Quadratic(2; D = [0.0, 1.0],
                  lowRank = LowRank(reshape([1e-311, 1.0], 2, 1), [0.0],
                                    fill(1.0, 1, 1)))
    systems = Quadratics._ShiftedSystems(q, DirectEigen(Float64),
                                         Workspace())
    @test [Quadratics._certainValue(Quadratics._countBelow(systems, σ))
           for σ in (0.0, 1.0, 3.0)] == [0, 1, 2]
    result = definiteCheck(q; method = DirectEigen())
    @test abs(result.λ) <= 4 * eps() &&
          result.bracket[1] <= 4 * eps() && result.bracket[2] >= -4 * eps()
    scaling = Quadratics._equilibration([0.0 1e-311; 1e-311 -2.0], 1)
    @test scaling == [2.0^1023, 1.0]
end

DEBUGGING &&
@testset "DirectEigen without a diagonal: nearly parallel columns of \
          opposite signs, each eigenvalue to its own accuracy: $(B.name), \
          $T" for B in BACKENDS, T in B.eltypes
    # u and v at an angle θ = 10⁻⁴ under the cores 10⁶ and −1: λ_min is
    # about −10⁻⁸ beside about 10⁶, which the Gram matrix of U gave only to
    # ε·10⁶ (off by 0.7% in Float64, and by a factor of 6100 under 10¹²);
    # hyperbolic Jacobi on U|Λ|^½ gives it to about ε/θ relative, inside its
    # bracket (developer notes §6, "Without a diagonal").
    rng = Xoshiro(41)
    n = 5
    RealT = real(T)
    u = rnd(rng, T, n)
    u ./= norm(u)
    w = rnd(rng, T, n)
    w .-= dot(u, w) .* u
    w ./= norm(w)
    θ = RealT(1e-4)
    v = cos(θ) .* u .+ sin(θ) .* w
    q = B.to(Quadratic{T}(n; lowRank = LowRank(
        hcat(u, v), zeros(T, 2), Matrix{T}(Diagonal(RealT[1e6, -1])))))
    λexact = exactly(T) do
        exactEigen(q)[1][1]
    end
    result = definiteCheck(q)
    @test result.negativeCount == 1
    @test result.bracket[1] <= λexact <= result.bracket[2]
    @test abs(result.λ - λexact) <= 1e3 * ε(T) / θ * abs(λexact)
    @test B.name == "CPU" || result.w isa B.array
end

DEBUGGING &&
@testset "DirectEigen without a diagonal: dependent and cancelling \
          columns: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # A column that depends on those before it leaves Q a zero column and B
    # a zero row, and the eigenvalues are those of B̂JB̂ᴴ on the other rows,
    # inside λ ∓ 300ε‖B‖²_F (developer notes §6, "Without a diagonal"). Five
    # columns on three coordinates under a dense core gave λ = NaN, and
    # three on two under a positive core λ = 0 for a positive λ_min, from a
    # column of rounding; the same direction in two groups on different
    # supports, under cores that cancel, has λ_min = 0 beside 1, which the
    # bracket holds to the scale of what cancels. So does the bracket of
    # independent columns that nearly cancel, 100ε‖B‖₂²: through the Gram
    # matrix, with 100ε‖A‖, λ_min was off by 2.5 × 10⁻³ relative, in a
    # bracket of relative width 4 × 10⁻¹⁴.
    rng = Xoshiro(42)
    RealT = real(T)
    M = rnd(rng, T, 5, 5)
    large = fill(T(1e6), 1, 1)
    u, v, w = rnd(rng, T, 3), rnd(rng, T, 3), rnd(rng, T, 3)
    cancelling = Matrix{T}(Diagonal(RealT[1e6, -1e6, 1]))
    cases = [
        Quadratic{T}(3; lowRank = LowRank(hcat(u, u .+ RealT(1e-6) .* w, v),
                                          zeros(T, 3), cancelling)),
        Quadratic{T}(3; lowRank = LowRank(rnd(rng, T, 3, 5), zeros(T, 5),
                                          M + M')),
        Quadratic{T}(2; lowRank = LowRank(rnd(rng, T, 2, 3), zeros(T, 3),
                                          Matrix{T}(Diagonal(RealT[1, 2, 3])))),
        Quadratic{T}(2; blockSizes = [1, 1], lowRank = [
            LowRank(ones(T, 1, 1), zeros(T, 1), large; support = [1]),
            LowRank(Matrix{T}(I, 2, 2), zeros(T, 2),
                    Matrix{T}(Diagonal(RealT[-1e6, 1])); support = [1, 2])])]
    for qc in cases
        exact = exactly(T) do
            exactEigen(qc)[1]
        end
        result = definiteCheck(B.to(qc))
        @test result.bracket[1] <= exact[1] <= result.bracket[2]
        @test result.negativeCount == count(<(0), exact)
        @test isfinite(result.λ) && Float64(norm(result.w)) ≈ 1
        @test result.residual <= 100 * ε(T)
        @test B.name == "CPU" || result.w isa B.array
    end
end

DEBUGGING &&
@testset "DirectEigen without a diagonal: graded columns, an honest \
          bracket, the count by Sylvester's law" begin
    # A = UΛUᴴ alone. A short column with a large negative core value was
    # dropped as dependent (λ_min = −10¹² reported as 0, of zero width); a
    # graded one came back wrong by a factor of five, again of zero width.
    n = 5
    U = zeros(n, 2)
    U[1, 1], U[2, 2] = 1, 1e-9
    cases = [LowRank(U, zeros(2), [1.0 0; 0 -1e30])]
    V = randn(Xoshiro(1), n, 3)
    V[:, 3] .*= 1e-7
    push!(cases, LowRank(V, zeros(3), Matrix(Diagonal([1.0, 2.0, -1e20]))))
    # A small negative eigenvalue under a large positive one, nearly
    # parallel: through the Gram matrix of U it lay below the large one's
    # rounding, which the bracket said; hyperbolic Jacobi on U|Λ|^½ gives it
    # to its own relative accuracy (developer notes §6), and the count is
    # exact.
    u₁ = normalize(randn(Xoshiro(2), n))
    u₂ = normalize(u₁ .+ 1e-3 .* randn(Xoshiro(3), n))
    push!(cases, LowRank(hcat(u₁, u₂), zeros(2), [1e12 0; 0 -1.0]))
    for lowRank in cases
        q = Quadratic(n; lowRank)
        λmin = Float64(exactEigen(q)[1][1])
        result = definiteCheck(q)
        lower, upper = result.bracket
        @test lower <= λmin <= upper && upper - lower > 0
        @test result.negativeCount == 1 && result.status === :converged
        @test norm(result.w) ≈ 1
    end
    for lowRank in cases                 # resolved to the eigenvalue's rounding
        q = Quadratic(n; lowRank)
        result = definiteCheck(q)
        @test result.λ ≈ Float64(exactEigen(q)[1][1]) rtol = 1e-12
        @test result.residual <= 1e-12
    end
    # A diagonal that is identically zero is no diagonal: on the general
    # path the bisection's floor was 4ε·normBound(q), 10³⁰ here for
    # ‖A‖ = 10¹², and the bracket (−1.8 × 10¹⁴, −10¹²).
    given = Quadratic(n; D = zeros(n), lowRank = cases[1])
    result, absent = definiteCheck(given),
                     definiteCheck(Quadratic(n; lowRank = cases[1]))
    @test result.λ == absent.λ && result.bracket == absent.bracket
    @test result.λ ≈ -1e12 rtol = 1e-12
    # Positive semidefinite with a null space: λ_min = 0 exactly, the count
    # zero, the vector orthogonal to the columns.
    psd = Quadratic(n; lowRank = LowRank(V, zeros(3),
                                         Matrix(Diagonal([1.0, 2.0, 1e20]))))
    result = definiteCheck(psd)
    @test result.λ == 0 && result.bracket == (0.0, 0.0) &&
          result.negativeCount == 0
    @test norm(V' * result.w) <= 1e-12 * opnorm(V)
    # Columns whose squares underflow: the matrix is zero to the type's
    # range (this threw a BoundsError), and one a large core value keeps in
    # range is resolved.
    tiny = Quadratic(4; lowRank = LowRank(1e-200 .* [1.0, 2, 3, 4], 0.0, 1.0))
    result = definiteCheck(tiny)
    @test result.λ == 0 && result.status === :converged
    kept = Quadratic(4; lowRank = LowRank(1e-200 .* [1.0, 2, 3, 4], 0.0,
                                          -1e300))
    result = definiteCheck(kept)
    @test result.λ ≈ -30e-100 rtol = 1e-12
    @test result.negativeCount == 1
    # Complex columns, against the exact eigenvalues.
    rng = Xoshiro(702)
    for _ in 1:20
        p = rand(rng, 1:4)
        W = randn(rng, ComplexF64, 6, p) .* 10.0 .^ rand(rng, -6:6, 1, p)
        Λ = randn(rng, p) .* 10.0 .^ rand(rng, -6:6, p)
        q = Quadratic{ComplexF64}(6; lowRank = LowRank(
            W, zeros(ComplexF64, p), Matrix{ComplexF64}(Diagonal(Λ))))
        values = Float64.(exactEigen(q)[1])
        result = definiteCheck(q)
        # (The reference's own zero eigenvalues round at its precision.)
        slack = 1e-40 * maximum(abs, values)
        @test result.bracket[1] - slack <= values[1] <=
              result.bracket[2] + slack
        @test result.negativeCount == count(<(0), Λ)
    end
end

DEBUGGING &&
@testset "conjugate gradients: stiff columns that span all the \
          right-hand side asks for" begin
    # Where the stiff columns span all that the right-hand side asks for,
    # nothing is left for the iteration but rounding. Deflated (until
    # 2026-12-22), the iteration took that for a direction: 92 and 145
    # iterations on noise at these scales, and at 10⁶⁰ a step that
    # overflowed into a SingularException, until an error at that rounding
    # ended its column before any iteration. Held as equalities, the
    # columns leave the held system a right-hand side of rounding on
    # directions that are none, where its operator is σ: one iteration, on
    # either backend, and the solution is the coarse system's.
    rng = Xoshiro(703)
    U₂, β₂, b₂ = 1e5 .* randn(rng, 2, 2), randn(rng, 2), randn(rng, 2)
    for scale in (1.0, 1e60)
        one = Quadratic(1; b = [0.3], D = [scale],
                        lowRank = LowRank([1e5], 0.3, scale))
        two = Quadratic(2; b = b₂, D = scale .* [1.0, 2.0],
                        lowRank = LowRank(U₂, β₂, scale .* [1.0 0; 0 2.0]))
        for q in (one, two)
            result = solve(q; method = ConjugateGradient())
            @test result.status === :converged && result.iterations <= 1
            A, rhs = exactSystem(q)
            @test relativeError(result.x, A \ rhs) <= 1e3 * eps()
            @test result.residual <= 1e3 * eps()
        end
    end
    # Fields in the range of the stiff column, beside one that is not.
    s = 1e5 .* randn(rng, 4)
    q = Quadratic(4; D = 1 .+ rand(rng, 4), lowRank = LowRank(s, 0.4, 1.0))
    W = hcat(applyA(q, s), randn(rng, 4))
    result = solve(q, W; method = ConjugateGradient())
    @test result.status === :converged && result.iterations <= 4
    @test result.residual <= 1e3 * eps()
    # A field in that range but for a part δ of its size. The part is
    # resolved to ε/δ, and the iteration, on the three coordinates the stiff
    # column leaves, ends where its error meets the rounding (at δ = 10⁻¹²
    # and 10⁻¹⁵ it went on for 4 and 5 iterations, the last ones on noise).
    As, w = applyA(q, s), randn(rng, 4)
    for δ in (1e-9, 1e-12, 1e-15)
        result = solve(q, As .+ δ .* norm(As) .* w;
                       method = ConjugateGradient())
        @test result.status === :converged && result.iterations <= 3
        @test result.residual <= 1e3 * eps()
    end
    # Stiff columns that are nearly parallel, as many as coordinates. The
    # error the deflation's coarse solve left was then its own, far above
    # the rounding of its subtraction, and was iterated on as noise: 1000
    # iterations to :maxIterations, with errors from 10⁻⁷ to 5, until a
    # step of refinement removed it. Held, the solution is the coarse
    # system's, as accurate as the columns' conditioning allows, in an
    # iteration or two.
    for δ in (3e-2, 1e-2, 3e-3)
        q = Quadratic(2; b = randn(rng, 2), D = [1.0, 2.0],
                      lowRank = LowRank(1e5 .* [1.0 1.0; 1.0 1.0 + δ],
                                        randn(rng, 2), [1.0 0; 0 2.0]))
        result = solve(q; method = ConjugateGradient())
        @test result.status === :converged && result.iterations <= 2
        A, rhs = exactSystem(q)
        @test relativeError(result.x, A \ rhs) <= 1e3 * eps() / δ^2
        @test result.residual <= 1e4 * eps()
    end
end

DEBUGGING &&
@testset "what is not finite is never a count or a converged solve" begin
    # Finite parts whose scales overflow in the bordered system (u₁²/d₁ here):
    # the factorization's pivots are then not numbers, each backend's its own
    # way, and a count of the negative ones was returned as if it were one.
    # A bordered system that is not finite is refused; the direct methods
    # rescale such a quadratic by powers of two since 2026-12-12 (developer
    # notes §6, "The range by powers of two") and count it right: A is
    # diag(10⁻⁶ + 10⁴, 1) but for 10⁻¹⁴⁸ off the diagonal.
    q = Quadratic(2; D = [1e-6, 1.0],
                  lowRank = LowRank([1e152, 1.0], 0.0, 1e-300))
    @test isfinite(normBound(q))
    @test_throws ArgumentError Quadratics._negativeInertia([1.0 Inf; Inf 1.0])
    @test definiteCheck(q; method = InertiaCount()).status === :definite
    check = definiteCheck(q)
    @test check.bracket[1] <= 1 <= check.bracket[2] && abs(check.λ - 1) <= 1e-15
    @test solve(q).status === :converged
    # Conjugate gradients never entered a column whose right-hand side is not
    # finite, and returned zero as its converged solution.
    definite = Quadratic(3; D = [1.0, 1.0, 2.0], b = [1.0, NaN, 1.0])
    for method in (ConjugateGradient(), ConjugateGradient(; stiffness = Inf))
        result = solve(definite; method)
        @test result.status === :singular && all(isnan, result.x)
        fields = solve(Quadratic(3; D = [1.0, 1.0, 2.0]),
                       [1.0 1.0; Inf 1.0; 1.0 1.0]; method)
        @test fields.status === :singular && all(isnan, fields.x)
    end
    stiff = Quadratic(3; D = [1.0, 1.0, 2.0], b = [1.0, NaN, 1.0],
                      lowRank = LowRank([1.0, 2.0, 3.0], 0.0, 1e12))
    result = solve(stiff; method = ConjugateGradient())
    @test result.status === :singular && all(isnan, result.x)
end
