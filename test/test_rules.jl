# Tests for rule parts (src/rules/): the reference rules, rule terms in
# quadratics, every operation of a quadratic with rule parts against an
# independent dense reference (built on the host from the raw parts, by
# loops), weighted sums and placement. On plain arrays and on JLArrays with
# scalar indexing disabled (runtests.jl). The solvers with rule parts are
# tested in test_ruleSolve.jl.

# =============================================================================
# The reference rules and the parameters
# =============================================================================

@testset "rule parameters: $T" for T in (Float64, ComplexF64)
    rng = Xoshiro(400)
    m = 5
    d = randn(rng, m)
    ϑ = DiagonalParameter(2, d)
    @test ϑ.weight === 2.0 && ϑ.d == d && ϑ.d !== d          # copied
    @test DiagonalParameter(d).weight == 1
    @test parameterSize(ϑ) == m
    @test_throws ArgumentError DiagonalParameter(1.0, [1.0im, 2.0])
    blocks = randomPortBlocks(rng, T, m, 3)
    p = PortParameter(blocks)
    @test p.blocks == blocks && p.blocks !== blocks && parameterSize(p) == m
    bad = copy(blocks)
    bad[2, 1, 2] += 1
    @test_throws ArgumentError PortParameter(bad)       # not Hermitian
    T <: Complex && (bad = copy(blocks); bad[1, 2, 2] += 1im;
                     @test_throws ArgumentError PortParameter(bad))
    @test_throws DimensionMismatch PortParameter(zeros(T, m, 2, 3))

    # Absorption: R(ϑ) gains Lⱼᴴ diag(v) Lₗ (and the adjoint).
    @test absorbsPorts(ϑ, (1,)) && !absorbsPorts(ϑ, (1, 2))
    @test absorbsPorts(p, (1, 3)) && !absorbsPorts(p, (4,))
    v = randn(rng, m)
    @test absorb!(copy(ϑ), 1, 1, v).d ≈ d .+ v
    @test_throws ArgumentError absorb!(copy(ϑ), 1, 2, v)
    w = rnd(rng, T, m)
    absorbed = absorb!(copy(p), 1, 3, w)
    @test absorbed.blocks[:, 1, 3] ≈ blocks[:, 1, 3] .+ w
    @test absorbed.blocks[:, 3, 1] ≈ conj.(absorbed.blocks[:, 1, 3])
    @test_throws ArgumentError absorb!(copy(p), 3, 1, w)

    # Linear combinations, also into one of the sources.
    ϑ2 = DiagonalParameter(-1.0, randn(rng, m))
    c = combineParameters!(copy(ϑ), [0.5, 2.0], [ϑ, ϑ2])
    @test c.weight ≈ 0.5 * 2 + 2 * (-1) && c.d ≈ 0.5 .* d .+ 2 .* ϑ2.d
    into = copy(ϑ)
    combineParameters!(into, [3.0], [into])
    @test into.d ≈ 3 .* d && into.weight ≈ 6
    p2 = PortParameter(randomPortBlocks(rng, T, m, 3))
    pc = combineParameters!(copy(p), [1.0, -1.0], [p, p2])
    @test pc.blocks ≈ blocks .- p2.blocks
end

@testset "reference rules: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(401)
    m = 6
    R₀ = randomHermitian(rng, T, m)
    rule = B.to(DenseRule(R₀))
    @test rule isa OperatorRule && hasRuleFactorization(rule)
    @test !hasRuleFactorization(DenseRule(R₀; factorization = false))
    # Not Hermitian.
    @test_throws ArgumentError DenseRule(rnd(rng, T, m, m) .+ 1)
    @test_throws ArgumentError DenseRule(R₀; preconditioner = :nope)
    ϑ = B.to(DiagonalParameter(1.5, randn(rng, m)))
    X = B.to(rnd(rng, T, m, 3))
    Y = applyRule!(similar(X), rule, ϑ, X)
    reference = denseRule(DenseRule(R₀), DiagonalParameter(1.5, Array(ϑ.d)))
    @test Array(Y) ≈ reference * Array(X) rtol = tolerance(T)
    @test ruleNormBound(rule, ϑ) >= opnorm(reference) * (1 - 1e-12)

    # The factorization: solves and the exact inertia at a shift.
    σ = 0.3
    F = ruleFactorization(rule, ϑ, σ)
    shifted = reference - σ * I
    Z = similar(X)
    ldiv!(Z, F, X)
    @test Array(Z) ≈ shifted \ Array(X) rtol = 1e3 * tolerance(T)
    values = eigvals(Hermitian(ComplexF64.(shifted)))
    @test ruleInertia(F) == (count(>(0), values), count(<(0), values), 0)
    @test Quadratics.perturbedPivots(F) == 0
    @test Quadratics.backwardError(F) < 1e3 * eps(real(T))

    # The preconditioners: positive definite, and the spectral one is |R − σ|⁻¹.
    for kind in (:spectral, :diagonal, :identity)
        M = rulePreconditioner(B.to(DenseRule(R₀; preconditioner = kind)), ϑ,
                               σ)
        V = similar(X)
        ldiv!(V, M, X)
        @test all(>(0), real.(diag(Array(X)' * Array(V))))
        kind === :spectral && @test Array(V) ≈
            (sqrt(Hermitian(ComplexF64.(shifted)^2)) \ Array(X)) rtol = 1e-8
    end

    # A port rule: R(ϑ) = Σⱼₗ Lⱼᴴ diag(ϑⱼₗ) Lₗ.
    L₂, L₃ = rnd(rng, T, m, m), rnd(rng, T, m, m)
    prule = B.to(DensePortRule(L₂, L₃))
    @test portCount(prule) == 3
    blocks = randomPortBlocks(rng, T, m, 3)
    pϑ = B.to(PortParameter(blocks))
    reference = denseRule(DensePortRule(L₂, L₃), PortParameter(blocks))
    @test Array(applyRule!(similar(X), prule, pϑ, X)) ≈
          reference * Array(X) rtol = tolerance(T)
    @test ruleNormBound(prule, pϑ) >= opnorm(reference) * (1 - 1e-12)
    F = ruleFactorization(prule, pϑ, -0.2)
    values = eigvals(Hermitian(ComplexF64.(reference + 0.2I)))
    @test ruleInertia(F) == (count(>(0), values), count(<(0), values), 0)
    # A vector, and a view of a matrix, are products too.
    x = B.to(rnd(rng, T, m))
    @test Array(applyRule!(similar(x), prule, pϑ, x)) ≈
          reference * Array(x) rtol = tolerance(T)
end

# =============================================================================
# Rule terms in quadratics
# =============================================================================

@testset "rule terms: construction and labels" begin
    rng = Xoshiro(402)
    m = 4
    rule = DenseRule(randomHermitian(rng, Float64, m))
    ϑ = DiagonalParameter(randn(rng, m))
    q = Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3],
                  rules = RuleTerm(1, rule, ϑ))
    @test q.labels == [:rule :matrix; :matrix :matrix]
    @test only(q.rules).rule === rule && only(q.rules).ϑ.d == ϑ.d &&
          only(q.rules).ϑ.d !== ϑ.d
    @test occursin("DenseRule on block 1", sprint(show, q))
    @test !occursin(":rule label without", sprint(show, q))
    @test eltype(Quadratic(m; rules = RuleTerm(1, DenseRule(
        randomHermitian(rng, ComplexF64, m)), ϑ))) == ComplexF64
    # The checks.
    @test_throws DimensionMismatch Quadratic(m + 3; blockSizes = [m, 3],
        rules = RuleTerm(2, rule, ϑ))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        rules = [RuleTerm(1, rule, ϑ), RuleTerm(1, rule, ϑ)])
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        rules = RuleTerm(3, rule, ϑ))
    @test_throws ArgumentError Quadratic(m; rules = RuleTerm(1, rule,
        PortParameter(randomPortBlocks(rng, Float64, m, 1))))
    @test_throws ArgumentError Quadratic{Float64}(m; rules = RuleTerm(1,
        DenseRule(randomHermitian(rng, ComplexF64, m)), ϑ))
    prule = DensePortRule(randn(rng, m, m))
    @test_throws DimensionMismatch Quadratic(m; rules = RuleTerm(1, prule,
        PortParameter(randomPortBlocks(rng, Float64, m, 3))))
    @test_throws ArgumentError Quadratic(m; rules = "rule")
    # Ports beyond 1 only on a block with a port rule that has them.
    pϑ = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        couplings = PointwiseCoupling(2, 1, [1], [1], [1.0]; ports = (1, 3)),
        rules = RuleTerm(1, prule, pϑ))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        couplings = PointwiseCoupling(2, 1, [1], [1], [1.0]; ports = (2, 1)),
        rules = RuleTerm(1, prule, pϑ))
    @test_throws ArgumentError Quadratic(m + 3; blockSizes = [m, 3],
        couplings = PointwiseCoupling(2, 1, [1], [1], [1.0]; ports = (1, 2)),
        rules = RuleTerm(1, rule, ϑ))
    # A coupling given with k > l swaps its ports with its maps.
    x = PointwiseCoupling(2, 1, [1, 2], [3, 4], [1.0, 2.0]; ports = (1, 2))
    @test (x.k, x.l, x.rows, x.cols, x.ports) == (1, 2, [3, 4], [1, 2], (2, 1))

    # A label without a rule term is an undefined rule, as before; so is a
    # label between two blocks.
    for labels in ([:matrix :matrix; :matrix :rule],
                   [:matrix :rule; :rule :matrix])
        undefined = Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3],
                              labels, rules = RuleTerm(1, rule, ϑ))
        @test_throws RuleUndefinedError evaluate(undefined, ones(m + 3))
        @test_throws RuleUndefinedError solve(undefined)
        # (By the merged solve and the check by its counts too, which make
        # no solved form; and of a quadratic with the label alone, which
        # has no rule part for either to decline.)
        bare = Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3],
                         labels)
        for q in (undefined, bare)
            @test_throws RuleUndefinedError solve(
                q; method = DirectSolve(Float64; merged = true))
            @test_throws RuleUndefinedError definiteCheck(
                q; method = InertiaCount(Float64; merged = true))
        end
        @test occursin(":rule label without a rule term",
                       sprint(show, undefined))
    end
    # traceInner does not take rules.
    @test_throws RuleUnsupportedError traceInner(q, q)
    @test_throws RuleUnsupportedError traceInner(
        Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3]), q)

    # copy shares the rule and copies the parameter; adapt moves both.
    qc = copy(q)
    @test only(qc.rules).rule === rule
    @test only(qc.rules).ϑ.d == only(q.rules).ϑ.d &&
          only(qc.rules).ϑ.d !== only(q.rules).ϑ.d
    qd = adapt(JLArray, q)
    @test only(qd.rules).ϑ.d isa JLArray && only(qd.rules).rule.R₀ isa JLArray
    @test Array(only(adapt(Array, qd).rules).ϑ.d) == only(q.rules).ϑ.d

    # A port coupling whose values meet the other parts on the device keeps
    # its ports (it was stored as a plain coupling).
    ported = PointwiseCoupling(2, 1, [1, 2], [1, 3], [0.3, -0.2];
                               ports = (1, 2))
    onHost = Quadratic(m + 3; D = ones(m + 3), blockSizes = [m, 3],
                       couplings = ported, rules = RuleTerm(1, prule, pϑ))
    mixed = @test_logs (:warn, r"different devices") match_mode = :any (
        Quadratic(m + 3; D = adapt(JLArray, ones(m + 3)), blockSizes = [m, 3],
                  couplings = ported,
                  rules = RuleTerm(1, adapt(JLArray, prule), pϑ)))
    @test only(mixed.couplings).ξ isa JLArray
    @test only(mixed.couplings).ports == only(onHost.couplings).ports == (2, 1)
    x₀ = randn(rng, m + 3)
    @test evaluate(mixed, adapt(JLArray, x₀)) ≈ evaluate(onHost, x₀)
end

@testset "operations with rule parts against dense references: \
          $(B.name), $T, $kind" for B in BACKENDS, T in B.eltypes,
                                    kind in (:operator, :ports)
    rng = Xoshiro(403)
    for (n₄, pairs, groups) in ((0, true, true), (2, true, true),
                                (0, false, false))
        qc = ruleQuadratic(rng, T; kind, n₄, pairs, groups)
        q = B.to(qc)
        A = denseRuleA(qc)
        @test A ≈ A' atol = 10 * eps(real(T)) * norm(A)
        Q = Array(homogeneousMatrix(q))
        @test Q[2:end, 2:end] ≈ -A rtol = tolerance(T)
        @test Q[2:end, 1] ≈ denseLinear(qc) rtol = tolerance(T)
        n = qc.n
        x, Y = rnd(rng, T, n), rnd(rng, T, n, 3)
        value = real(denseHomogeneous(qc)[1][1, 1]) +
                2 * real(dot(denseLinear(qc), x)) - real(dot(x, A * x))
        scale = norm(A) * (1 + norm(x))^2
        @test agree(evaluate(q, B.to(x)), value, scale, T)
        @test agree(pair(q, B.to(x), B.to(Y)),
                    value - real(tr(Y' * A * Y)), scale * (1 + norm(Y))^2, T)
        F̂ = lift(B.to(x), B.to(Y))
        @test agree(hPair(q, F̂), pair(q, B.to(x), B.to(Y)),
                    scale * (1 + norm(Y))^2, T)
        @test Array(applyA(q, B.to(Y))) ≈ A * Y rtol = tolerance(T)
        @test Array(applyA(q, B.to(x))) ≈ A * x rtol = tolerance(T)
        Ĝ = hMul(q, lift(B.to(x)))
        @test vec(Array(Ĝ.body)) ≈ denseLinear(qc) - A * x rtol = tolerance(T)
        @test normBound(q) >= opnorm(A) * (1 - 1e-12)
        @test B.name == "CPU" || Ĝ.body isa B.array
    end
end

# A port rule's products with its ports, counted (`PortCounting`): a product
# with A takes one with port 2 and one with its adjoint per column, the
# coupling on port 2 sharing them with the rule's own (until 2026-12-14 it
# took as many again, its adjoint's input zero for a vector on the rule's
# block alone), and an energy one with port 2 alone (it took one with the
# adjoint too, and the coupling one more with the port); the results against
# the dense reference.
@testset "port values shared by a rule and its port couplings: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(405)
    m, n₂ = 6, 4
    rule = PortCounting(DensePortRule(0.5 .* rnd(rng, T, m, m)))
    qc = Quadratic{T}(m + n₂; c = randn(rng), b = rnd(rng, T, m + n₂),
                      D = real(T).(1 .+ rand(rng, m + n₂)),
                      couplings = PointwiseCoupling(
                          2, 1, 1:n₂, 1:n₂, 0.5 .* rnd(rng, T, n₂);
                          ports = (1, 2)),
                      blockSizes = [m, n₂],
                      rules = RuleTerm(1, rule,
                                       PortParameter(randomPortBlocks(
                                           rng, T, m, 2))))
    q = B.to(qc)
    A = denseRuleA(qc)
    X = rnd(rng, T, m + n₂, 3)
    X[m+1:end, 2] .= 0                  # a column on the rule's block alone
    resetPortCounts!(rule)
    @test Array(applyA(q, B.to(X))) ≈ A * X rtol = tolerance(T)
    @test portCounts(rule) == (3, 3)
    x = rnd(rng, T, m + n₂)
    value = real(denseHomogeneous(qc)[1][1, 1]) +
            2 * real(dot(denseLinear(qc), x)) - real(dot(x, A * x))
    resetPortCounts!(rule)
    @test agree(evaluate(q, B.to(x)), value, norm(A) * (1 + norm(x))^2, T)
    @test portCounts(rule) == (1, 0)
    resetPortCounts!(rule)
    @test agree(pair(q, B.to(x), B.to(X)), value - real(tr(X' * A * X)),
                norm(A) * (1 + norm(x) + norm(X))^2, T)
    @test portCounts(rule) == (4, 0)
end

# =============================================================================
# Weighted sums and placement
# =============================================================================

@testset "weighted sums with rule parts: $(B.name), $T" for B in BACKENDS,
                                                            T in B.eltypes
    rng = Xoshiro(404)
    for kind in (:operator, :ports)
        q1c = ruleQuadratic(rng, T; kind)
        q1 = B.to(q1c)
        # A second term with the same rule and another parameter, and a term
        # without rules on the same layout.
        rule = only(q1.rules).rule
        ϑ2 = kind === :operator ?
             DiagonalParameter(-0.5, randn(rng, 6)) :
             PortParameter(randomPortBlocks(rng, T, 6, 2))
        q2 = Quadratic{T}(q1.n; b = B.to(rnd(rng, T, q1.n)),
                          blockSizes = q1.layout.sizes,
                          rules = RuleTerm(1, rule, B.to(ϑ2)))
        q3 = B.to(Quadratic{T}(q1.n; D = randn(rng, q1.n),
                               blockSizes = q1.layout.sizes))
        α = [0.7, -1.3, 2.0]
        s = weightedSum(α, [q1, q2, q3])
        @test only(s.rules).rule === rule
        As = α[1] * denseRuleA(q1c) + α[2] * denseRuleA(q2) +
             α[3] * denseRuleA(q3)
        @test denseRuleA(s) ≈ As rtol = tolerance(T)
        @test Array(homogeneousMatrix(s))[2:end, 2:end] ≈ -As rtol =
            tolerance(T)
        # In place, from a plan, and into one of the terms.
        plan = sumPlan([q1, q2, q3])
        dest = weightedSum(α, plan)
        weightedSum!(dest, [1.0, 1.0, 1.0], plan)
        @test denseRuleA(dest) ≈ denseRuleA(q1c) + denseRuleA(q2) +
                                 denseRuleA(q3) rtol = tolerance(T)
        q2copy = copy(q2)
        weightedSum!(q2copy, [2.0, 1.0], [q2copy, q2])
        @test denseRuleA(q2copy) ≈ 3 * denseRuleA(q2) rtol = tolerance(T)
        @test denseRuleA(scale(-2, q1)) ≈ -2 * denseRuleA(q1c) rtol =
            tolerance(T)
        @test denseRuleA(q1 - q2) ≈ denseRuleA(q1c) - denseRuleA(q2) rtol =
            tolerance(T)
        # Different rules on one block do not combine; a destination without
        # the rule term is refused.
        other = Quadratic{T}(q1.n; blockSizes = q1.layout.sizes,
                             rules = RuleTerm(1, kind === :operator ?
                                 B.to(DenseRule(randomHermitian(rng, T, 6))) :
                                 B.to(DensePortRule(rnd(rng, T, 6, 6))),
                                 B.to(ϑ2)))
        @test_throws ArgumentError weightedSum([1, 1], [q1, other])
        @test_throws ArgumentError weightedSum!(copy(q3), [1, 1], [q1, q3])
        # A copy of the rule (equal matrices, another object, as adapting
        # terms one by one makes) combines, by ==; the sum keeps the lead's.
        copied = Quadratic{T}(q1.n; blockSizes = q1.layout.sizes,
                              rules = RuleTerm(1, B.to(deepcopy(adapt(
                                  Array, rule))), B.to(ϑ2)))
        @test only(copied.rules).rule !== rule
        @test only(copied.rules).rule == rule
        s2 = weightedSum([1.0, 1.0], [q1, copied])
        @test only(s2.rules).rule === rule
        @test denseRuleA(s2) ≈ denseRuleA(q1c) + denseRuleA(copied) rtol =
            tolerance(T)
    end
end

@testset "weighted sums in place into a narrower type: the sum, rounded \
          once: $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # Part by part, weightedSum! into a destination of a narrower type gives
    # weightedSum's sum rounded once: b, the diagonal's parts with offsets,
    # the factor groups (merged columns accumulate their cores), the
    # couplings and the rule parameters. Until 2026-12-12 the offsets, the
    # merged cores and the parameters accumulated in the destination's type,
    # rounding at every term (the review of 2026-11-28, developer notes §9).
    rng = Xoshiro(405)
    S = T <: Complex ? ComplexF32 : Float32
    narrowed(q) = Quadratic{S}(q.n; c = q.c, b = q.b,
                               D = something(q.offsets, Some(q.D)),
                               lowRank = q.lowRank, couplings = q.couplings,
                               blockSizes = q.layout.sizes, rules = q.rules,
                               completeSquares = false)
    host(a) = Array(a)
    for kind in (:operator, :ports)
        q1 = B.to(ruleQuadratic(rng, T; kind))
        rule = only(q1.rules).rule
        x = first(q1.couplings)
        sizes = q1.layout.sizes
        # The same group as q1's first (merged as fixed columns), a coupling
        # of the same pattern, offsets on block 2, and another parameter.
        q2 = Quadratic{T}(q1.n; blockSizes = sizes,
            D = OffsetDiagonal(B.to(rand(rng, q1.n)), B.to(rnd(rng, T, q1.n));
                               support = [2]),
            lowRank = first(q1.lowRank),
            couplings = PointwiseCoupling(x.k, x.l, x.rows, x.cols,
                                          B.to(rnd(rng, T, length(x.ξ)))),
            rules = RuleTerm(1, rule, B.to(kind === :operator ?
                DiagonalParameter(-0.5, randn(rng, sizes[1])) :
                PortParameter(randomPortBlocks(rng, T, sizes[1], 2)))))
        # A plain diagonal, whose part merges with q1's (both without
        # offsets), so that its entries accumulate.
        q3 = Quadratic{T}(q1.n; blockSizes = sizes,
                          D = B.to(randn(rng, q1.n)))
        terms = [q1, q2, q3]
        plan = sumPlan(terms; fixedColumns = fill(:all, 3))
        α = [0.7, -1.3, 2.1]
        fresh = weightedSum(α, plan)
        @test size(first(fresh.lowRank).U, 2) <
              size(first(q1.lowRank).U, 2) + size(first(q2.lowRank).U, 2)
        dest = narrowed(fresh)
        @test weightedSum!(dest, α, plan) === dest
        @test dest.c == S(fresh.c)
        @test host(dest.b) == S.(host(fresh.b))
        @test length(dest.offsets) == length(fresh.offsets) == 2
        for (part, f) in zip(dest.offsets, fresh.offsets)
            @test host(part.d) == real(S).(host(f.d))
            @test host(part.o) == S.(host(f.o))
        end
        @test host(dest.D.diag) ≈ host(fresh.D.diag) rtol = 4 * eps(Float32)
        for (group, f) in zip(dest.lowRank, fresh.lowRank)
            @test host(group.U) == S.(host(f.U)) &&
                  host(group.β) == S.(host(f.β)) &&
                  host(group.C) == S.(host(f.C))
        end
        for (coupling, f) in zip(dest.couplings, fresh.couplings)
            @test host(coupling.ξ) == S.(host(f.ξ))
        end
        ϑ, ϑf = only(dest.rules).ϑ, only(fresh.rules).ϑ
        if kind === :operator
            @test ϑ.weight == Float32(ϑf.weight) &&
                  host(ϑ.d) == Float32.(host(ϑf.d))
        else
            @test host(ϑ.blocks) == S.(host(ϑf.blocks))
        end
    end
end

@testset "placement of rule parts and port couplings: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(405)
    qc = ruleQuadratic(rng, T; kind = :ports, groups = false)
    q = B.to(qc)
    # Reverse the blocks: the rule moves to block 3, the couplings reverse
    # (maps swapped, ξ conjugated, ports swapped).
    into = [3, 2, 1]
    e = embed(q, reverse(q.layout.sizes), into)
    @test only(e.rules).blocks == 3:3
    A, Ae = denseRuleA(qc), denseRuleA(e)
    permutation = vcat((collect(Quadratics.blockRange(qc.layout, k))
                        for k in sortperm(into))...)
    @test Ae ≈ A[permutation, permutation] rtol = tolerance(T)
    # Stored (1, 3) with the rule first, ports (2, 1); reversed, the rule is
    # the second block, ports (1, 2).
    @test all(x -> x.k < x.l, e.couplings)
    @test any(x -> x.ports == (2, 1), q.couplings)
    @test any(x -> x.ports == (1, 2), e.couplings)
    # Into a larger container with an extra block, summed with a term there.
    big = weightedSum([1.0], [place(q, [1, 3, 4])];
                      blockSizes = [q.layout.sizes[1], 2,
                                    q.layout.sizes[2:3]...])
    @test only(big.rules).blocks == 1:1
    @test denseRuleA(big)[[1:6; 9:15], [1:6; 9:15]] ≈ A rtol = tolerance(T)
end

@testset "port rules: Jacobi's preconditioner from the ports' diagonals" begin
    rng = Xoshiro(405)
    m = 7
    L = randn(rng, ComplexF64, m, m)
    blocks = randomPortBlocks(rng, ComplexF64, m, 2)
    blocks[:, 2, 2] .= 0.7          # a constant ϑ₂₂: the diagonal is exact
    ϑ = PortParameter(blocks)
    σ = 0.3
    d = real.(diag(denseRule(DensePortRule(L), ϑ))) .- σ
    expected = 1 ./ max.(abs.(d), sqrt(eps()) * maximum(abs, d))
    X = randn(rng, ComplexF64, m, 2)
    Y = similar(X)
    ldiv!(Y, rulePreconditioner(DiagonalKnowingPortRule(L), ϑ, σ), X)
    @test Y ≈ expected .* X
    # With a parameter of another kind, the identity.
    @test rulePreconditioner(DiagonalKnowingPortRule(L),
                             DiagonalParameter(ones(m)), σ) isa
          Quadratics._IdentityPreconditioner
end

# An operator rule from products that knows R₀'s diagonal: its default
# preconditioner is Jacobi's, on the diagonal of R(ϑ) = w·R₀ + Diagonal(d).
struct DiagonalKnowingOperatorRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::DiagonalKnowingOperatorRule, X) =
    multiply!(Y, rule.R₀, X)
Quadratics.operatorDiagonal(rule::DiagonalKnowingOperatorRule) =
    real.(view(rule.R₀, 1:(size(rule.R₀, 1) + 1):length(rule.R₀)))
Adapt.adapt_structure(to, rule::DiagonalKnowingOperatorRule) =
    DiagonalKnowingOperatorRule(adapt(to, rule.R₀))

@testset "operator rules: Jacobi's preconditioner from the operator's \
          diagonal ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # |w·diag(R₀) + d − σ|, floored at √ε of its largest entry, on the
    # rule's device; with a parameter of another kind, the identity.
    rng = Xoshiro(408)
    m = 7
    R₀ = randomHermitian(rng, T, m)
    weight, d, σ = real(T)(1.5), real(T).(randn(rng, m)), real(T)(0.3)
    rule = B.to(DiagonalKnowingOperatorRule(R₀))
    M = rulePreconditioner(rule, B.to(DiagonalParameter(weight, d)), σ)
    @test M isa Quadratics._DiagonalPreconditioner
    v = weight .* real.(diag(R₀)) .+ d .- σ
    expected = 1 ./ max.(abs.(v), sqrt(eps(real(T))) * maximum(abs, v))
    X = rnd(rng, T, m, 2)
    Y = B.to(zeros(T, m, 2))
    @test ldiv!(Y, M, B.to(X)) === Y
    @test B.name == "CPU" || Y isa B.array
    @test Array(Y) ≈ expected .* X rtol = tolerance(T)
    @test rulePreconditioner(rule, B.to(PortParameter(randomPortBlocks(
              rng, T, m, 1))), σ) isa Quadratics._IdentityPreconditioner
end

# Rules whose own methods take untyped arguments, as a student writes them:
# an operator rule with a fused product of its own, and a port rule with
# every optional method. None may meet the generic defaults in an ambiguity.
struct FusedOperatorRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::FusedOperatorRule, X) =
    multiply!(Y, rule.R₀, X)
Quadratics.applyRule!(Y, rule::FusedOperatorRule, ϑ, X) =
    (multiply!(Y, rule.R₀, X); Y .= ϑ.weight .* Y .+ ϑ.d .* X; Y)
Quadratics.rulePreconditioner(rule::FusedOperatorRule, ϑ, σ) =
    Quadratics._IdentityPreconditioner()
Quadratics.ruleWitnesses(rule::FusedOperatorRule, ϑ, count) =
    ones(size(rule.R₀, 1), 1)
struct UntypedPortRule{TM} <: PortRule
    L::TM
end
Quadratics.portCount(rule::UntypedPortRule) = 2
Quadratics.applyPort!(Y, rule::UntypedPortRule, j, X) = multiply!(Y, rule.L, X)
Quadratics.applyPortAdjoint!(Y, rule::UntypedPortRule, j, X) =
    multiply!(Y, rule.L', X)
Quadratics.portNormBound(rule::UntypedPortRule, j) = opnorm(rule.L)
Quadratics.portDiagonal(rule::UntypedPortRule, j) = diag(rule.L)
Quadratics.portColumnNorms(rule::UntypedPortRule, j) =
    vec(sum(abs2, rule.L; dims = 1))
Quadratics.ruleWitnesses(rule::UntypedPortRule, ϑ, count) = nothing

@testset "a rule's own untyped methods meet no ambiguity" begin
    rng = Xoshiro(406)
    m = 6
    R₀ = randomHermitian(rng, Float64, m)
    fused = FusedOperatorRule(R₀)
    ϑ = DiagonalParameter(0.5, randn(rng, m))
    X = randn(rng, m, 2)
    @test applyRule!(similar(X), fused, ϑ, X) ≈ 0.5 .* (R₀ * X) .+ ϑ.d .* X
    @test rulePreconditioner(fused, ϑ, 0.1) isa
          Quadratics._IdentityPreconditioner
    @test Quadratics.ruleWitnesses(fused, ϑ, 1) == ones(m, 1)
    port = UntypedPortRule(randn(rng, m, m))
    pϑ = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    @test ruleNormBound(port, pϑ) > 0
    @test rulePreconditioner(port, pϑ, 0.1) isa
          Quadratics._DiagonalPreconditioner
    @test Quadratics.ruleWitnesses(port, pϑ, 2) === nothing
    # And in a quadratic: TwoPathDavidson starts from the witness.
    q = Quadratic(m + 2; D = vcat(zeros(m), ones(2)), blockSizes = [m, 2],
                  rules = RuleTerm(1, fused, DiagonalParameter(1.0,
                                                               fill(5.0, m))))
    check = definiteCheck(q; method = TwoPathDavidson())
    A = cat(R₀ + 5I, Matrix(1.0I, 2, 2); dims = (1, 2))
    @test check.λ ≈ eigmin(Hermitian(A)) rtol = 1e-10
end

@testset "hasNormBound: whether the norm's bound is one" begin
    rng = Xoshiro(407)
    m = 6
    R₀ = randomHermitian(rng, Float64, m)
    L = randn(rng, m, m)
    ϑ = DiagonalParameter(0.5, randn(rng, m))
    pϑ = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    quadratic(rule, parameter) =
        Quadratic(m + 2; D = vcat(zeros(m), ones(2)), blockSizes = [m, 2],
                  rules = RuleTerm(1, rule, parameter))
    # Without rule parts the bounds are the structure's.
    @test hasNormBound(Quadratic(3; D = ones(3)))
    # An operator rule bounds with its ‖R₀‖ (the reference gives it), or
    # where its weight is zero; from products alone its norm is an estimate.
    @test hasNormBound(quadratic(DenseRule(R₀), ϑ))
    @test !hasNormBound(quadratic(FusedOperatorRule(R₀), ϑ))
    @test hasNormBound(quadratic(FusedOperatorRule(R₀),
                                 DiagonalParameter(0.0, ϑ.d)))
    # A port rule bounds with every port's norm.
    @test hasNormBound(quadratic(DensePortRule(L), pϑ))
    @test hasNormBound(quadratic(UntypedPortRule(L), pϑ))
    @test !hasNormBound(quadratic(DiagonalKnowingPortRule(L), pϑ))
    # Where it holds, the bounds hold the dense spectrum.
    for q in (quadratic(DenseRule(R₀), ϑ),
              quadratic(DensePortRule(L), pϑ))
        lower, upper = spectrumBounds(q)
        extremes = extrema(eigvals(Hermitian(denseRuleA(q))))
        slack = 1e-12 * normBound(q)
        @test lower <= extremes[1] + slack && upper >= extremes[2] - slack
    end
end

@testset "the norm estimate from products: $(B.name), $T" for B in BACKENDS,
                                                              T in B.eltypes
    # A rule known by its products has its norms estimated by fifteen
    # Lanczos steps, one product a step, times 1.1 (`_normEstimate`): within
    # [0.9676, 1]·1.1‖A‖, the range fifteen steps reached from 50 starts on
    # the operators rules meet (developer notes §11). Here on operators of
    # known norm: indefinite, its extremes crowded as at the ends of a path
    # graph's spectrum, ±2cos(π/41); and the circulant second difference,
    # semidefinite with norm 4 and a crowded top. Fewer steps where the
    # space is exhausted (m < 15) or invariant (β zero to the type's
    # resolution), and then 1.1‖A‖ to rounding.
    rng = Xoshiro(408)
    RealT = real(T)
    m = 40
    like = B.to(zeros(T, 0))
    products = Ref(0)
    function estimate(A)
        products[] = 0
        onDevice = B.to(A)
        return Quadratics._normEstimate(
            X -> (products[] += size(X, 2); multiply(onDevice, X)), like,
            size(A, 1), T <: Real)
    end
    unitary(k) = Matrix(qr(rnd(rng, T, k, k)).Q)
    spectral(Λ) = (Q = unitary(length(Λ)); A = Q * Diagonal(T.(Λ)) * Q';
                   (A + A') / 2)
    path = 2 .* cospi.(RealT.(1:m) ./ (m + 1))
    circulant = Matrix{T}(2I, m, m)
    for i in 1:m
        circulant[i, mod1(i + 1, m)] -= 1
        circulant[i, mod1(i - 1, m)] -= 1
    end
    lowest, factor = RealT(0.9676), RealT(1.1)
    slack = 1 + 1e2 * eps(RealT)
    for (A, normA) in ((spectral(path), maximum(abs, path)),
                       (circulant, RealT(4)))
        value = estimate(A)
        @test products[] == 15
        @test lowest * factor * normA <= value <= factor * normA * slack
    end
    # The space exhausted after six steps, and invariant after two.
    Λ = RealT[-5, -2, 0, 1, 2, 4] ./ 2
    @test within(estimate(spectral(Λ)), factor * 5 / 2;
                 rtol = 1e2 * eps(RealT))
    @test products[] == 6
    Λ = RealT.(vcat(fill(-1, m ÷ 2), fill(2, m ÷ 2)))
    @test within(estimate(spectral(Λ)), factor * 2; rtol = 1e2 * eps(RealT))
    @test products[] == 2
    # A first product that is zero or not finite ends the estimate with its
    # norm, as does a space of dimension zero.
    filled(value) = X -> fill!(similar(X), value)
    @test iszero(Quadratics._normEstimate(filled(0), like, m, T <: Real))
    @test Quadratics._normEstimate(filled(Inf), like, m, T <: Real) == Inf
    @test isnan(Quadratics._normEstimate(filled(NaN), like, m, T <: Real))
    @test iszero(Quadratics._normEstimate(filled(1), like, 0, T <: Real))

    # The rules' norms from it: ‖R₀‖ of an operator rule, and a port's ‖L‖,
    # the root of the estimate of ‖LᴴL‖ (singular values 0.1 to 2).
    ϑ = B.to(DiagonalParameter(RealT(1), zeros(RealT, m)))
    @test lowest * factor * maximum(abs, path) <=
          Quadratics._operatorNorm(ProductsOnlyRule(B.to(spectral(path))),
                                   ϑ, like) <=
          factor * maximum(abs, path) * slack
    σ = RealT.(range(1, 20; length = m)) ./ 10
    L = unitary(m) * Diagonal(T.(σ)) * unitary(m)
    pϑ = B.to(PortParameter(randomPortBlocks(rng, T, m, 2)))
    @test sqrt(lowest * factor) * 2 <=
          Quadratics._portNorm(DiagonalKnowingPortRule(B.to(L)), pϑ, 2,
                               like) <= sqrt(factor) * 2 * slack
end
