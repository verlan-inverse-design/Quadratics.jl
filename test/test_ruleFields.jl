# The rule over variable fields (developer notes §11, "The rule over variable
# fields"): a port rule acting on the m + 1 blocks of a range at once through
# a parameter of order (m + 1)r, checked against the dense operator built
# from its port matrices (`denseTermRule`, helpers.jl).

using Quadratics: RuleTerm, DensePortRule, DenseRule, PortParameter,
    DiagonalParameter, RuleUnsupportedError, homogeneousMatrix, retract

# A quadratic with a package block of np coordinates and a port rule with
# r ports over `fields` variable fields of m pixels each (blocks 2 to
# fields + 1), definite: the fields' diagonal lifted above the rule's norm.
function fieldsQuadratic(rng, T; m = 5, r = 2, fields = 3, np = 3)
    ports = [rnd(rng, T, m, m) for _ in 2:r]
    rule = DensePortRule(ports...)
    ϑ = PortParameter(randomPortBlocks(rng, T, m, fields * r))
    term = RuleTerm(2:(1 + fields), rule, ϑ)
    lift = 1 + opnorm(Float64.(abs.(denseTermRule(term))))
    n = np + fields * m
    D = vcat(1 .+ rand(rng, np), fill(lift, fields * m))
    q = Quadratic(n; c = 0.5, b = rnd(rng, T, n), D,
                  blockSizes = [np; fill(m, fields)], rules = term)
    return q, rule
end

@testset "a rule over variable fields: products, energy, dense form, norm \
          bound, sums and the methods of products: $(B.name), $T" for
          B in BACKENDS, T in B.eltypes
    rng = Xoshiro(1301)
    m, r, fields, np = 5, 2, 3, 3
    host, rule = fieldsQuadratic(rng, T; m, r, fields, np)
    q = B.to(host)
    term = only(q.rules)
    @test term.blocks == 2:4 && term.rule isa DensePortRule &&
          size(term.ϑ.blocks) == (m, fields * r, fields * r)
    @test q.labels[2:4, 2:4] == fill(:rule, 3, 3) &&
          all(==(:matrix), q.labels[1, :])
    @test occursin("on blocks 2:4", sprint(show, q))
    A = denseRuleA(host)                # first principles, rounded once
    n = size(A, 1)
    x, X = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 4))
    @test Array(applyA(q, x)) ≈ A * Array(x) rtol = tolerance(T)
    @test Array(applyA(q, X)) ≈ A * Array(X) rtol = tolerance(T)
    @test Array(homogeneousMatrix(q)) ≈
          eltype(q).(denseHomogeneous(host)[1]) rtol = tolerance(T)
    b, xh = denseLinear(host), Array(x)
    @test evaluate(q, x) ≈ real(-xh' * A * xh + 2 * real(b' * xh) + 0.5) rtol =
          tolerance(T)
    @test normBound(q) >= opnorm(A) * (1 - 1e-12)

    # A weighted sum on one rule: the parameters combine at order (m + 1)r.
    other = Quadratic(host.n; D = zeros(host.n),
                      blockSizes = host.layout.sizes,
                      rules = RuleTerm(2:4, rule, PortParameter(
                          randomPortBlocks(rng, T, m, fields * r))))
    sum = weightedSum([2.0, -0.5], [q, B.to(other)])
    @test Array(applyA(sum, X)) ≈
          (2 * A - 0.5 * denseRuleA(other)) * Array(X) rtol = tolerance(T)

    # The methods of products alone: conjugate gradients, and the default
    # check (PreconditionedLanczos), which brackets λ_min.
    s = solve(q; method = ConjugateGradient(T))
    @test Array(s.x) ≈ A \ b rtol = 1e-8
    λ = minimum(eigvals(Hermitian(ComplexF64.(A))))
    check = definiteCheck(q)
    @test check.bracket[1] <= λ * (1 + 1e-8) &&
          λ <= check.bracket[2] * (1 + 1e-8)

    # The direct methods and Davidson do not take it yet.
    @test_throws RuleUnsupportedError solve(q)
    @test_throws RuleUnsupportedError definiteCheck(q; method = DirectEigen())
end

@testset "a rule over variable fields: placement, retraction and what it \
          refuses" begin
    rng = Xoshiro(1302)
    T = Float64
    m, r, fields, np = 4, 2, 2, 2
    q, rule = fieldsQuadratic(rng, T; m, r, fields, np)
    A = denseRuleA(q)
    # Embedded with its fields adjacent, in order: the term on blocks 3:4;
    # with a block of another size between them, refused (a block of the
    # fields' size between them is a field of the rule too, the next
    # testset).
    placed = embed(q, [np, 2, m, m], [1, 3, 4])
    @test only(placed.rules).blocks == 3:4
    Ap = denseRuleA(placed)
    keep = [1:np; np + 2 .+ (1:2m)]
    @test Ap[keep, keep] ≈ A rtol = tolerance(T)
    @test_throws ArgumentError embed(q, [np, m, 2, m], [1, 2, 4])
    # Retracted keeping every field (the package block fixed at zero), and
    # keeping one, which leaves a rule on one block with that field's ports.
    kept = retract(q, [2, 3])
    @test only(kept.rules).blocks == 1:2
    @test denseRuleA(kept) ≈ A[np+1:end, np+1:end] rtol = tolerance(T)
    one = retract(q, [1, 2])
    @test only(one.rules).blocks == 2:2 &&
          size(only(one.rules).ϑ.blocks) == (m, r, r)
    @test denseRuleA(one) ≈ A[1:np+m, 1:np+m] rtol = tolerance(T)
    # Refused at construction: an operator rule, a parameter of one field's
    # order, fields of different sizes, a coupling to a field's port 2, two
    # terms on one block, a mixed quadratic.
    sizes = [np, m, m]
    ϑ = PortParameter(randomPortBlocks(rng, T, m, fields * r))
    @test_throws ArgumentError Quadratic(np + 2m; blockSizes = sizes,
        rules = RuleTerm(2:3, DenseRule(randomHermitian(rng, T, m)),
                         DiagonalParameter(randn(rng, m))))
    @test_throws DimensionMismatch Quadratic(np + 2m; blockSizes = sizes,
        rules = RuleTerm(2:3, rule, PortParameter(
            randomPortBlocks(rng, T, m, r))))
    @test_throws DimensionMismatch Quadratic(np + 2m + 1;
        blockSizes = [np, m, m + 1], rules = RuleTerm(2:3, rule, ϑ))
    @test_throws ArgumentError Quadratic(np + 2m; blockSizes = sizes,
        rules = RuleTerm(2:3, rule, ϑ),
        couplings = PointwiseCoupling(1, 3, 1:2, 1:2, randn(rng, 2);
                                      ports = (1, 2)))
    @test_throws ArgumentError Quadratic(np + 2m; blockSizes = sizes,
        rules = [RuleTerm(2:3, rule, ϑ),
                 RuleTerm(3, rule, PortParameter(
                     randomPortBlocks(rng, T, m, r)))])
    @test_throws ArgumentError Quadratic{Float64}(np + 4m;
        blockSizes = [np, m, m], fields = [:real, :complex, :complex],
        rules = RuleTerm(2:3, DensePortRule(randn(rng, ComplexF64, m, m)),
                         PortParameter(randomPortBlocks(rng, ComplexF64, m,
                                                        fields * r))))
    # A coupling on port 1 between the package and a field is a pointwise
    # entry: the products take it, and the direct methods' closure does not
    # yet (its eliminations write across the fields).
    coupled = Quadratic(np + 2m; D = vcat(ones(np), fill(100.0, 2m)),
                        blockSizes = sizes, rules = RuleTerm(2:3, rule, ϑ),
                        couplings = PointwiseCoupling(1, 3, 1:2, 1:2,
                                                      randn(rng, 2)))
    x = randn(rng, np + 2m)
    @test applyA(coupled, x) ≈ denseRuleA(coupled) * x rtol = tolerance(T)
    @test_throws RuleUnsupportedError solve(coupled)
end

@testset "a rule over variable fields: a field's entry by a sum and its \
          retirement by retract" begin
    rng = Xoshiro(1303)
    T = Float64
    m, r, np = 4, 2, 2
    rule = DensePortRule(randn(rng, m, m))
    sizes = [np, m, m, m]
    n = np + 3m
    # x's rule (block 2) beside a family's over x and one field (blocks 2:3)
    # and another's over all three fields: the sum is the rule over 2:4,
    # each parameter at its own fields' ports.
    q₁ = Quadratic(n; D = ones(n), blockSizes = sizes,
                   rules = RuleTerm(2, rule, PortParameter(
                       randomPortBlocks(rng, T, m, r))))
    q₂ = Quadratic(n; blockSizes = sizes,
                   rules = RuleTerm(2:3, rule, PortParameter(
                       randomPortBlocks(rng, T, m, 2r))))
    q₃ = Quadratic(n; blockSizes = sizes,
                   rules = RuleTerm(2:4, rule, PortParameter(
                       randomPortBlocks(rng, T, m, 3r))))
    α = [1.0, 0.5, -0.25]
    sum = weightedSum(α, [q₁, q₂, q₃])
    @test only(sum.rules).blocks == 2:4
    A = α[1] * denseRuleA(q₁) + α[2] * denseRuleA(q₂) + α[3] * denseRuleA(q₃)
    @test denseRuleA(sum) ≈ A rtol = tolerance(T)
    x = randn(rng, n)
    @test applyA(sum, x) ≈ A * x rtol = tolerance(T)
    # In place, by the sum's plan, to the bit.
    plan = sumPlan([q₁, q₂, q₃])
    again = weightedSum(α, plan)
    weightedSum!(again, [2.0, -1.0, 0.5], plan)
    @test only(again.rules).ϑ.blocks ==
          only(weightedSum([2.0, -1.0, 0.5], plan).rules).ϑ.blocks
    # Terms with different rules that overlap are refused.
    other = Quadratic(n; blockSizes = sizes,
                      rules = RuleTerm(3, DensePortRule(randn(rng, m, m)),
                                       PortParameter(
                                           randomPortBlocks(rng, T, m, r))))
    @test_throws ArgumentError weightedSum([1.0, 1.0], [q₃, other])

    # A field's retirement: the rule over 2:4 retracted onto x and the last
    # field, the middle one fixed at v; the value is q's at every point.
    q = Quadratic(n; c = 0.3, b = randn(rng, n), D = 40 .+ rand(rng, n),
                  blockSizes = sizes,
                  rules = RuleTerm(2:4, rule, PortParameter(
                      randomPortBlocks(rng, T, m, 3r))),
                  couplings = PointwiseCoupling(1, 2, 1:2, 1:2,
                                                randn(rng, 2)))
    at = randn(rng, n)
    for kept in ([1, 2, 4], [2, 4], [3, 4], [2])
        fixed = retract(q, kept; at)
        @test only(fixed.rules).blocks == (kept == [1, 2, 4] ? (2:3) :
                                           length(kept) == 1 ? (1:1) : (1:2))
        y = copy(at)
        rows = reduce(vcat, [collect(blockRange(q, k)) for k in kept])
        z = randn(rng, length(rows))
        y[rows] .= z
        @test evaluate(fixed, z) ≈ evaluate(q, y) rtol = 1e-12
    end
end

DEBUGGING &&
@testset "a rule over variable fields: a term's fields placed apart, with \
          fields between them" begin
    rng = Xoshiro(1304)
    T = Float64
    m, r, np = 4, 2, 2
    rule = DensePortRule(randn(rng, m, m))
    sizes = [np, m, m, m]
    n = np + 3m
    # A term over two fields placed on blocks 2 and 4 of a sum: the rule
    # over 2:4, its parameter at the first and third fields' ports and
    # zero at the second's, where a term on block 3 meets it (a lifted
    # copy between x and the second field, beside the first).
    pair = Quadratic(np + 2m; b = randn(rng, np + 2m),
                     blockSizes = [np, m, m],
                     rules = RuleTerm(2:3, rule, PortParameter(
                         randomPortBlocks(rng, T, m, 2r))))
    middle = Quadratic(n; D = 10 .+ rand(rng, n), blockSizes = sizes,
                       rules = RuleTerm(3, rule, PortParameter(
                           randomPortBlocks(rng, T, m, r))))
    rows = [1:np + m; np + 2m + 1:n]
    A = zeros(n, n)
    A[rows, rows] .= denseRuleA(pair)
    α = [0.5, 2.0]
    A = α[1] .* A .+ α[2] .* denseRuleA(middle)
    terms = [place(pair, [1, 2, 4]), middle]
    sum = weightedSum(α, terms)
    @test only(sum.rules).blocks == 2:4 &&
          size(only(sum.rules).ϑ.blocks) == (m, 3r, 3r)
    @test denseRuleA(sum) ≈ A rtol = tolerance(T)
    x = randn(rng, n)
    @test applyA(sum, x) ≈ A * x rtol = tolerance(T)
    # In place by the sum's plan, to the bit; and the term alone, embedded,
    # is the rule over the three fields, zero on the middle one.
    plan = sumPlan(terms)
    again = weightedSum(α, plan)
    weightedSum!(again, [2.0, -1.0], plan)
    @test only(again.rules).ϑ.blocks ==
          only(weightedSum([2.0, -1.0], plan).rules).ϑ.blocks
    alone = embed(pair, sizes, [1, 2, 4])
    @test only(alone.rules).blocks == 2:4 &&
          all(iszero, only(alone.rules).ϑ.blocks[:, r+1:2r, :]) &&
          all(iszero, only(alone.rules).ϑ.blocks[:, :, r+1:2r])
    @test denseRuleA(alone)[rows, rows] ≈ denseRuleA(pair) rtol = tolerance(T)
    # Refused: fields out of order, and a block between them of another size.
    @test_throws ArgumentError embed(pair, [np, m, m], [1, 3, 2])
    @test_throws ArgumentError embed(pair, [np, m, 2, m], [1, 2, 4])
end
