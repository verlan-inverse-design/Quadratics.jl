# Tests for the solvers with rule parts (src/rules/coupled.jl and the
# methods for rules without a factorization): counts at shifts across the
# spectrum against dense eigenvalues, solves against dense solves, the
# minimum eigenvalue, the definite checks, the structured errors, and the
# routes a rule's traits allow. The helpers (ruleQuadratic, denseRuleA, …)
# are in helpers.jl.

# Shifts across the spectrum: between the eigenvalues, near them (10⁻⁶ of
# the spread away), at the package's diagonal entries (which puts them in the
# small set S) and outside.
function testShifts(values, packageDiagonal)
    spread = maximum(abs, values) + 1
    middles = (values[1:end-1] .+ values[2:end]) ./ 2
    near = vcat(values .- 1e-6 * spread, values .+ 1e-6 * spread)
    return vcat(values[1] - spread, middles, near, packageDiagonal,
                values[end] + spread)
end

@testset "coupled counts against dense eigenvalues: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(500)
    for shape in RULE_SHAPES
        qc = ruleQuadratic(rng, T; shape...)
        q = B.to(qc)
        values = sort(Float64.(real.(eigvals(Hermitian(ComplexF64.(
            denseRuleA(qc)))))))
        ruleRows = Quadratics.blockRange(qc.layout, 1)
        package = setdiff(1:qc.n, ruleRows)
        systems = Quadratics._ShiftedSystems(q, DirectEigen(T), Workspace())
        resolution = 1e-12 * (maximum(abs, values) + 1)
        for σ in testShifts(values, Float64.(qc.D.diag[package]))
            # Counts are exact wherever no eigenvalue is within the
            # resolution of the shift.
            minimum(abs, values .- σ) > resolution || continue
            @test Quadratics._certainValue(Quadratics._countBelow(
                      systems, real(T)(σ))) == count(<(σ), values)
        end
    end
end

# An operator rule around another whose factorization reports the backward
# error `error`, or its inner one's where that is nothing, and which keeps
# the shifts of its factorizations in `made`: for what the counts beside
# rule parts make of the errors. Its products are not known to hold in the
# wide type (`_wideProducts`), as a user's rule's are not.
struct ReportingRule{TR} <: OperatorRule
    inner::TR
    error::Union{Nothing, Float64}
    made::Vector{Any}
end
struct ReportingFactorization{F}
    inner::F
    error::Union{Nothing, Float64}
end
Quadratics.applyOperator!(Y, rule::ReportingRule, X) =
    Quadratics.applyOperator!(Y, rule.inner, X)
Quadratics.operatorNormBound(rule::ReportingRule) =
    Quadratics.operatorNormBound(rule.inner)
Quadratics.hasRuleFactorization(::ReportingRule) = true
function Quadratics.ruleFactorization(rule::ReportingRule, ϑ, σ)
    push!(rule.made, σ)
    return ReportingFactorization(ruleFactorization(rule.inner, ϑ, σ),
                                  rule.error)
end
LinearAlgebra.ldiv!(Y, F::ReportingFactorization, X) = ldiv!(Y, F.inner, X)
Quadratics.ruleInertia(F::ReportingFactorization) =
    Quadratics.ruleInertia(F.inner)
Quadratics.perturbedPivots(F::ReportingFactorization) =
    Quadratics.perturbedPivots(F.inner)
Quadratics.backwardError(F::ReportingFactorization) =
    F.error === nothing ? Quadratics.backwardError(F.inner) : F.error
Adapt.adapt_structure(to, rule::ReportingRule) =
    ReportingRule(adapt(to, rule.inner), rule.error, rule.made)
denseRule(rule::ReportingRule, ϑ, W = nothing) = denseRule(rule.inner, ϑ, W)

# q, whose one rule is an operator's, with that rule reporting, and the
# shifts of its factorizations.
function reportingRule(q::Quadratic{T}; error = nothing)::Tuple where {T}
    term, made = only(q.rules), Any[]
    rules = RuleTerm(term.blocks, ReportingRule(term.rule, error, made),
                     term.ϑ)
    return Quadratic{T}(q, q.c, q.b, q.D, q.lowRank, q.couplings, q.offsets,
                        [rules]), made
end

@testset "counts beside rule parts hold for the rules' errors: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng, RealT = Xoshiro(503), real(T)
    for shape in RULE_SHAPES
        qc = ruleQuadratic(rng, T; shape...)
        q = B.to(qc)
        values = exactly(() -> heldReference(qc).values, T)
        scale = maximum(abs, values)
        systems = Quadratics._ShiftedSystems(q, DirectEigen(T), Workspace())
        # Down to the couplings' and the compression's own rounding, a count
        # that is certain is the count, however near an eigenvalue; and far
        # from every eigenvalue it is certain.
        for λ in values, k in (8, 64, 1e3, 1e5, 1e8), side in (-1, 1)
            σ = RealT(λ + side * k * ε(T) * scale)
            count = Quadratics._countBelow(systems, σ)
            @test count.low <= sum(values .< σ) <= count.high
        end
        for (below, above) in zip(values, values[2:end])
            above - below > 1e-6 * scale || continue
            σ = RealT((below + above) / 2)
            @test Quadratics._certainValue(Quadratics._countBelow(
                      systems, σ)) == sum(values .< σ)
        end
    end
    # A factorization that reports a large error: near an eigenvalue no
    # count is certain, and what rests on the counts says so.
    qc, _ = reportingRule(ruleQuadratic(rng, T; first(RULE_SHAPES)...);
                          error = 1e-2)
    q, values = B.to(qc), heldReference(qc).values
    systems = Quadratics._ShiftedSystems(q, DirectEigen(T), Workspace())
    near = Quadratics._countBelow(systems, RealT(first(values) + 1e-6))
    @test near.low <= 0 && near.high >= 1
    λ, far = first(values), 1e3 * maximum(abs, values)
    @test Quadratics._certainValue(
              Quadratics._countBelow(systems, RealT(-far))) == 0
    # (The least eigenvalue moved to 1e-6: positive, and not certified.)
    moved = Quadratic{T}(qc, qc.c, qc.b,
                         Diagonal(qc.D.diag .+ RealT(1e-6 - λ)), qc.lowRank,
                         qc.couplings, qc.offsets, qc.rules)
    check = definiteCheck(B.to(moved); method = InertiaCount(T))
    @test check.status === :singular && check.negativeCount === nothing
    @test check.bracket == (-RealT(Inf), RealT(Inf))
    r = solve(B.to(moved); method = DirectSolve(T))
    @test r.status === :singular && r.negativeCount === nothing
end

@testset "coupled solves against dense solves: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(501)
    for shape in RULE_SHAPES, shift in (0.0, 6.0)
        qc = ruleQuadratic(rng, T; shape..., shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        b = denseLinear(qc)
        values = eigvals(Hermitian(ComplexF64.(A)))
        r = solve(q)
        @test Array(r.x) ≈ A \ b rtol = 1e5 * eps(real(T))
        @test r.residual < 10 * eps(real(T))
        @test r.negativeCount == count(<(0), real.(values))
        @test r.status === (any(<(0), real.(values)) ? :notConcave :
                            :converged)
        W = rnd(rng, T, qc.n, 3)
        fields = solve(q, B.to(W))
        @test Array(fields.x) ≈ A \ W rtol = 1e5 * eps(real(T))
        # The combined solve, bit for bit the separate ones.
        x, Y = B.to(zeros(T, qc.n)), B.to(zeros(T, qc.n, 3))
        stationary, both = solve!(x, Y, q, B.to(W))
        @test Array(x) == Array(r.x) && Array(Y) == Array(fields.x)
        @test stationary.negativeCount == r.negativeCount
        # Without the status counts: the same x.
        quick = solve(q; method = DirectSolve(T; statusCounts = false))
        @test Array(quick.x) == Array(r.x)
        @test quick.negativeCount == r.negativeCount
    end
end

@testset "coupled minimum eigenvalue and definite checks: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(502)
    for shape in RULE_SHAPES, shift in (0.0, 8.0)
        qc = ruleQuadratic(rng, T; shape..., shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        # The reference eigenvalues in T (the pure-Julia Jacobi method for
        # the high-precision tiers).
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin = minimum(values)
        check = definiteCheck(q)
        scale = max(abs(λmin), 1)
        @test abs(check.λ - λmin) <= 1e3 * eps(real(T)) * scale
        @test check.bracket[1] <= λmin + 1e3 * eps(real(T)) * scale
        @test check.bracket[2] >= λmin - 1e3 * eps(real(T)) * scale
        w = Array(check.w)
        @test norm(A * w - λmin * w) <= 1e4 * eps(real(T)) * opnorm(A)
        @test check.negativeCount == count(<(0), values)
        counts = definiteCheck(q; method = InertiaCount(T))
        @test counts.status === (λmin > 0 ? :definite : :notConcave)
        λmin < 0 && @test counts.negativeCount == count(<(0), values)
        λmin > 0 && @test countsAbove(method -> definiteCheck(q; method),
                                      λmin, T)
    end
end

# A rule of m pixels beside two package blocks, block 2 coupled to it and
# block 3 to nothing, whose two least eigenvalues are δ apart: the rule
# block's own (with the coupling κ = 0) and the least entry of block 3.
function closePair(rng, T; m = 8, δ = 1e-8, κ = 0.0)
    RealT = real(T)
    R₀, d₁ = randomHermitian(rng, T, m), RealT.(0.3 .* randn(rng, m))
    least = exactly(() -> RealT(first(hermitianEigen(
        JuliaBackend(), big.(R₀) + Diagonal(big.(d₁)))[1])), T)
    d₂ = least + RealT(δ + 0.5) .+ RealT.(rand(rng, 4))
    d₃ = [least + RealT(δ + 0.25), least + RealT(δ)]
    couplings = κ == 0 ? nothing :
                PointwiseCoupling(2, 1, 1:4, 1:4, κ .* rnd(rng, T, 4))
    return Quadratic{T}(m + 6; b = rnd(rng, T, m + 6), D = [d₁; d₂; d₃],
                        couplings, blockSizes = [m, 4, 2],
                        rules = RuleTerm(1, DenseRule(R₀), DiagonalParameter(
                            one(RealT), zeros(RealT, m))))
end

# The eigenvalues of A (on the equalities' directions) that a bracket is
# held to: computed far above T's precision (`exactly`), since a bracket in
# BigFloat is narrower than a reference at BigFloat's own precision is right.
exactValues(qc, T) = exactly(() -> heldReference(qc).values, T)

# What a check beside rule parts says of λ_min, `values` the eigenvalues of
# A (on the equalities' directions) in BigFloat: its bracket holds the least
# and its λ, and where the lower end is the enclosure's it is no wider than
# the allowance at both ends with the rounding of the ends and the vector's
# part, which a residual of `residual`·‖A‖ leaves.
function enclosureChecks(check, values, T; residual = 0)
    lower, upper = check.bracket
    (; enclosure) = check.details
    scale = maximum(abs, values)
    @test lower <= first(values) <= upper
    @test lower <= check.λ <= upper
    @test upper - check.λ <= 2 * enclosure.allowance + 2 * ε(T) * scale
    enclosure.lower === :enclosed && @test upper - lower <=
        8 * enclosure.allowance + (8 * ε(T) + residual) * scale
    return enclosure
end

@testset "the bracket beside rule parts holds λ_min: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(504)
    methods = (DirectEigen(T), ShiftInvertDavidson(T))
    for shape in RULE_SHAPES, shift in (0.0, 8.0)
        qc = ruleQuadratic(rng, T; shape..., shift)
        q, values = B.to(qc), exactValues(qc, T)
        for method in methods
            check = definiteCheck(q; method)
            @test check.status === :converged
            enclosure = enclosureChecks(check, values, T)
            @test enclosure.lower === :enclosed
            @test enclosure.margin > check.λ
            # (The dense rules' products are the wide type's.)
            @test enclosure.allowance <= ε(T)
            method isa DirectEigen &&
                @test check.negativeCount == sum(values .< 0)
        end
    end
    # On the directions of equalities, which the methods that count refuse
    # beside rule parts: the Ritz values of a vector at hand.
    qc = ruleQuadratic(rng, T; extra = sizes ->
        [Equalities(rnd(rng, T, sum(sizes), 2), rnd(rng, T, 2))])
    ref = exactly(() -> heldReference(qc), T)
    w = T.(ref.vectors[:, 1])
    ritz = Quadratics._ritzValues(qc, w)
    @test abs(only(ritz.θ) - first(ref.values)) <= ritz.allowance +
          (ε(T) * maximum(abs, ref.values))^2 * 1e6
    @test ritz.ρ <= 1e3 * ε(T) * maximum(abs, ref.values)
    # Two eigenvalues 1e-8 apart and together: where no count finds one
    # alone, the lower end is counted, and either method closes it to its
    # resolution. `ShiftInvertDavidson`'s start is an eigenvector already
    # where the two are together (block 3's entry is the least eigenvalue
    # to the bit): its first solve adds no direction, and the pass after
    # it takes the closing count, where the iteration used to end on the
    # count of its first shift, `minimumMargin` below the Ritz value.
    for δ in (1e-8, 0.0)
        qc = closePair(rng, T; δ)
        q, values = B.to(qc), exactValues(qc, T)
        for method in methods
            check = definiteCheck(q; method)
            enclosure = enclosureChecks(check, values, T)
            δ == 0 && @test enclosure.lower === :counted
            @test first(values) - first(check.bracket) <=
                  1e6 * method.tolerance * maximum(abs, values)
            # (The closing count's lower end: within the iteration's own
            # resolution, which the first shift's margin is far beyond in
            # double precision and wider.)
            if method isa ShiftInvertDavidson && δ == 0
                @test check.status === :converged
                @test first(values) - first(check.bracket) <=
                      8 * method.tolerance * maximum(abs, values)
            end
        end
    end
end

@testset "a counted lower end where a rule block is singular: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    RealT = real(T)
    # A rule block whose two least eigenvalues are both r + d, which rounds
    # upward: the block is singular at the rounded sum σ, above them both,
    # and a count there is one just below σ. (The factor group leaves them
    # alone; it gives the block a column to solve for, where the
    # factorization finds itself singular.)
    # (r and d with every digit of their type, so that the sum rounds in a
    # wide type as well, at the working precision; the sum itself exactly.)
    r = RealT(-13) / 10
    d = first(d for d in (RealT(1) / 10 * (1 + RealT(k) / 64) for k in 0:63)
              if exactly(() -> big(r) + big(d), T) < big(r + d))
    σ = r + d
    R = Matrix{T}(Diagonal(RealT[r, r, 0.5, 0.75]))
    qc = Quadratic{T}(7; D = RealT[d, d, 0, 0, 1e3, 2e3, 3e3],
                      b = ones(T, 7), blockSizes = [4, 3],
                      lowRank = LowRank(T[0, 0, 1, 1, 0, 0, 0], 0, 1),
                      rules = RuleTerm(1, DenseRule(R), DiagonalParameter(
                          one(RealT), zeros(RealT, 4))))
    q, least = B.to(qc), exactly(() -> first(heldReference(qc).values), T)
    @test least < σ
    systems = Quadratics._ShiftedSystems(q, DirectEigen(T), Workspace())
    count, at = Quadratics._countAt(systems, σ)
    @test at < σ && count.low <= 0
    nudge = Quadratics._shiftNudge(systems, σ)
    counted = Quadratics._countedEnd(systems, Quadratics._RuleSearch{RealT}(),
                                     σ, nudge, RealT(-1e4))
    @test σ - 1e3 * nudge < counted < least
    for method in (DirectEigen(T), ShiftInvertDavidson(T))
        check = definiteCheck(q; method)
        @test first(check.bracket) <= least <= last(check.bracket)
        @test check.details.enclosure.lower === :counted
    end
end

@testset "a lower end that no count certifies: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    # The rule's factorization reports an error of its own norm, so no count
    # within the norm's bound is certain.
    qc, _ = reportingRule(ruleQuadratic(Xoshiro(506), T;
                                        first(RULE_SHAPES)...); error = 1.0)
    q, values = B.to(qc), exactValues(qc, T)
    check = definiteCheck(q; method = DirectEigen(T))
    @test check.details.enclosure.lower === :bound
    @test check.details.enclosure.margin === nothing
    @test first(check.bracket) < first(values) <= last(check.bracket)
    @test check.negativeCount === nothing
    check = definiteCheck(q; method = ShiftInvertDavidson(T))
    @test check.details.enclosure.lower === :none
    @test first(check.bracket) == -real(T)(Inf)
    @test first(values) <= last(check.bracket)
end

@testset "the bracket beside a rule in the working precision: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(505)
    for shape in RULE_SHAPES[1:3], shift in (0.0, 8.0)
        qc, made = reportingRule(ruleQuadratic(rng, T; shape..., shift))
        q, values = B.to(qc), exactValues(qc, T)
        empty!(made)
        check = definiteCheck(q; method = DirectEigen(T))
        # The search steers by counts that take the rule as exact (a search
        # by certified ones takes several times its shifts), and those that
        # are certified are taken at its shifts, in place: no more than one
        # factorization beside one for each shift.
        @test check.iterations <= (real(T) <: BigFloat ? 120 : 40)
        @test length(made) <= length(unique(made)) + 1
        enclosure = enclosureChecks(check, values, T)
        @test enclosure.lower === :enclosed
        @test 8 * qc.n * ε(T) < enclosure.allowance <
              1e5 * ε(T) * maximum(abs, values)
        enclosureChecks(definiteCheck(q; method = ShiftInvertDavidson(T)),
                        values, T)
    end
end

@testset "rule parts: the small set, two rules, a lone rule block" begin
    rng = Xoshiro(503)
    T = Float64
    # A package coordinate whose diagonal sits at the shift: it joins S, and
    # its coupling to the rule becomes a column of the border.
    qc = ruleQuadratic(rng, T; kind = :ports, pairs = false)
    qc.D.diag[7] = 0.0                  # block 2's first coordinate, coupled
    A = denseRuleA(qc)
    @test solve(qc).x ≈ A \ denseLinear(qc) rtol = 1e-10
    values = eigvals(Hermitian(A))
    systems = Quadratics._ShiftedSystems(qc, DirectEigen(), Workspace())
    _, compressed, σᵦ = Quadratics._shifted(systems, 0.0)
    system = Quadratics._solvingSystem(systems, nothing, compressed, σᵦ, 0.0)
    @test 7 in Array(system.package.S)
    for σ in (-1e-9, 0.0, 1e-9, 0.5)
        @test Quadratics._certainValue(Quadratics._countBelow(systems, σ)) ==
              count(<(σ), values)
    end

    # Two rules, on blocks 1 and 3, with block 2 coupled to each at
    # different coordinates and a factor group across all three.
    m₁, n₂, m₃ = 4, 5, 3
    rules = [RuleTerm(1, DenseRule(randomHermitian(rng, T, m₁)),
                      DiagonalParameter(randn(rng, m₁))),
             RuleTerm(3, DensePortRule(randn(rng, m₃, m₃)),
                      PortParameter(randomPortBlocks(rng, T, m₃, 2)))]
    couplings = [PointwiseCoupling(1, 2, 1:2, 1:2, randn(rng, 2)),
                 PointwiseCoupling(2, 3, 3:5, 1:3, randn(rng, 3);
                                   ports = (1, 2))]
    n = m₁ + n₂ + m₃
    q2 = Quadratic(n; b = randn(rng, n), D = randn(rng, n), rules, couplings,
                   blockSizes = [m₁, n₂, m₃],
                   lowRank = LowRank(randn(rng, n, 2), randn(rng, 2),
                                     [1.0 0; 0 -1]))
    A2 = denseRuleA(q2)
    @test solve(q2).x ≈ A2 \ denseLinear(q2) rtol = 1e-10
    @test definiteCheck(q2).λ ≈ eigmin(Hermitian(A2)) rtol = 1e-12
    systems2 = Quadratics._ShiftedSystems(q2, DirectEigen(), Workspace())
    values2 = eigvals(Hermitian(A2))
    for σ in values2[1:end-1] .+ diff(values2) ./ 2
        @test Quadratics._certainValue(
                  Quadratics._countBelow(systems2, σ)) == count(<(σ), values2)
    end

    # A quadratic that is only a rule block (with a factored part).
    m = 6
    lone = Quadratic(m; b = randn(rng, m),
                     rules = RuleTerm(1, DenseRule(randomHermitian(rng, T, m)),
                                      DiagonalParameter(0.5, randn(rng, m))),
                     lowRank = LowRank(randn(rng, m), 1.0, 2.0))
    Al = denseRuleA(lone)
    @test solve(lone).x ≈ Al \ denseLinear(lone) rtol = 1e-10
    @test definiteCheck(lone).λ ≈ eigmin(Hermitian(Al)) rtol = 1e-12
    # A rule term with weight 0: only its diagonal.
    zero₀ = Quadratic(m; b = randn(rng, m), rules = RuleTerm(1,
        DenseRule(randomHermitian(rng, T, m)),
        DiagonalParameter(0.0, 1 .+ rand(rng, m))))
    @test solve(zero₀).x ≈ denseRuleA(zero₀) \ denseLinear(zero₀) rtol = 1e-12
end

# A rule block that is singular at a shift the direct methods take, exactly:
# its factorization's solve throws there, and the elimination has neither a
# count nor a system (developer notes §11, "A rule block singular at the
# shift"). One pixel of a rule with the value v on block 2, a package of two
# coordinates with a factor group, and nothing between them unless
# `coupled`, when the group is on both blocks: uncoupled, v is an
# eigenvalue of A that the Rayleigh quotient reaches to the last bit.
@testset "a rule block singular at a shift the direct methods take: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    RealT = real(T)
    function instance(v; coupled = false)
        columns = coupled ? [1, 3] : [1, 2]
        group = coupled ?
                LowRank(T[1, 0, 1], zero(T), RealT(0.5); support = [1, 2]) :
                LowRank(ones(T, 2), zero(T), RealT(0.5); support = [1])
        q = Quadratic(3; blockSizes = [2, 1], D = RealT[1, 2, 0],
                      b = ones(T, 3), lowRank = group,
                      rules = RuleTerm(2, DenseRule(fill(T(v), 1, 1)),
                                       DiagonalParameter(one(RealT),
                                                         zeros(RealT, 1))))
        A = diagm(RealT[1, 2, v])
        A[columns, columns] .+= RealT(0.5)
        return B.to(q), A
    end
    tight = 1e3 * eps(RealT)

    # Uncoupled, at λ_min = −3: the bisection lands on the eigenvalue.
    q, A = instance(-3)
    check = definiteCheck(q; method = DirectEigen(T))
    @test check.status === :converged && check.negativeCount == 1
    @test check.bracket[1] <= -3 <= check.bracket[2]
    @test check.bracket[2] - check.bracket[1] <= 3 * tight
    @test within(check.λ, -3; rtol = tight)
    @test within(abs(Array(check.w)[3]), 1; rtol = tight)
    @test definiteCheck(q; method = InertiaCount(T)).status === :notConcave
    r = solve(q; method = DirectSolve(T))
    @test r.status === :notConcave && r.negativeCount == 1
    @test Array(r.x) ≈ A \ ones(RealT, 3) rtol = tight

    # Uncoupled, at 0: A is singular, and the count at 0 is the count just
    # below it.
    q, A = instance(0)
    check = definiteCheck(q; method = DirectEigen(T))
    @test check.negativeCount == 0
    @test check.bracket[1] <= 0 <= check.bracket[2]
    @test check.bracket[2] - check.bracket[1] <= 2 * tight
    @test definiteCheck(q; method = InertiaCount(T)).status === :singular
    r = solve(q; method = DirectSolve(T))
    @test r.status === :singular && all(isnan, Array(r.x))

    # Coupled by the factor group, the rule block zero: A is positive
    # definite, λ_min = 1 − 1/√2, and the counts hold; the solve's
    # elimination breaks down at 0, which it reports as it does a singular
    # A, with no solution.
    q, A = instance(0; coupled = true)
    check = definiteCheck(q; method = DirectEigen(T))
    @test check.status === :converged && check.negativeCount == 0
    @test within(check.λ, 1 - 1 / sqrt(RealT(2)); rtol = tight)
    @test definiteCheck(q; method = InertiaCount(T)).status === :definite
    r = solve(q; method = DirectSolve(T))
    @test r.status === :singular && all(isnan, Array(r.x))
end

@testset "rule parts: the precision of the direct methods (BigFloat)" begin
    # A stiff factored direction across the rule block and a graded package
    # side: the subset-sum shape with a rule. The coupled solve keeps the
    # factored offset, as §6's solve does, and its λ_min the relative
    # accuracy of the counts.
    rng = Xoshiro(504)
    m, n₂ = 6, 6
    n = m + n₂
    s = Float64.(rand(rng, 1:2^20, n))
    v = sum(s) / 2
    λ = 10.0 .^ range(-3, 3; length = n)
    R₀ = randomHermitian(rng, Float64, m) ./ 10
    rule = RuleTerm(1, DenseRule(R₀), DiagonalParameter(1.0, zeros(m)))
    q = Quadratic(n; b = λ ./ 2, D = λ, blockSizes = [m, n₂],
                  lowRank = LowRank(s, -v), rules = rule,
                  couplings = PointwiseCoupling(1, 2, 0.1 .* sqrt.(λ[1:m] .*
                                                                  λ[m+1:n])))
    A = denseRuleA(q; W = BigFloat)
    b = denseLinear(q; W = BigFloat)
    x = solve(q).x
    reference = A \ b
    @test Float64(norm(big.(x) - reference, Inf) / norm(reference, Inf)) <
          1e-13
    # λ_min to the relative accuracy of the counts, checked by the counts of
    # the exact matrix (the pure-Julia Bunch–Kaufman in BigFloat), since a
    # dense Float64 eigensolver resolves it only to ε‖A‖ ≈ 10⁻⁴ here.
    λmin = definiteCheck(q).λ
    δ = 1e-12 * abs(λmin)
    count(σ) = hermitianInertia(JuliaBackend(), A - big(σ) * I)[2]
    @test count(λmin - δ) == 0 && count(λmin + δ) >= 1
    systems = Quadratics._ShiftedSystems(q, DirectEigen(), Workspace())
    @test Quadratics._noneBelow(Quadratics._countBelow(systems, λmin - δ))
    @test Quadratics._someBelow(Quadratics._countBelow(systems, λmin + δ))
end

@testset "rule parts: structured errors and the routes of the traits" begin
    rng = Xoshiro(505)
    m = 4
    rule = DenseRule(randomHermitian(rng, Float64, m))
    ϑ = DiagonalParameter(randn(rng, m))
    # A coupling between two rule blocks: products work, solvers refuse.
    q = Quadratic(2m; D = ones(2m), blockSizes = [m, m],
                  rules = [RuleTerm(1, rule, ϑ), RuleTerm(2, rule, ϑ)],
                  couplings = PointwiseCoupling(1, 2, ones(m)))
    @test applyA(q, ones(2m)) ≈ denseRuleA(q) * ones(2m)
    @test_throws RuleCouplingError solve(q)
    @test_throws RuleCouplingError definiteCheck(q)
    # A package component that touches two pixels of a rule: one coupling
    # cannot (its maps are one-to-one), two can.
    @test_throws ArgumentError PointwiseCoupling(2, 1, [1, 1], [1, 2],
                                                 [1.0, 1.0])
    q = Quadratic(m + 2; D = ones(m + 2), blockSizes = [m, 2],
                  rules = RuleTerm(1, rule, ϑ),
                  couplings = [PointwiseCoupling(2, 1, [1], [1], [1.0]),
                               PointwiseCoupling(2, 1, [1], [2], [1.0])])
    err = try solve(q) catch caught; caught end
    @test err isa RuleCouplingError && occursin("pixels 1 and 2",
                                                sprint(showerror, err))
    # Port couplings that an operator rule's parameter cannot absorb are
    # refused at construction (no such port); a port rule absorbs them.

    # A rule without a factorization: the counting methods name the route,
    # and the default check is the one from products (CertifiedDavidson).
    plain = Quadratic(m; b = ones(m),
                      rules = RuleTerm(1, ProductsOnlyRule(randomHermitian(
                          rng, Float64, m)),
                          DiagonalParameter(4 .+ rand(rng, m))))
    @test definiteCheck(plain).λ ==
          definiteCheck(plain; method = CertifiedDavidson()).λ
    err = try definiteCheck(plain; method = DirectEigen()) catch caught
        caught
    end
    @test err isa RuleUnsupportedError && occursin("TwoPathDavidson",
                                                   sprint(showerror, err))
    @test_throws RuleUnsupportedError definiteCheck(plain;
                                                    method = InertiaCount())

    # A factorization with a perturbed pivot: solves, but counts nothing.
    perturbing = Quadratic(m; b = ones(m), rules = RuleTerm(1,
        PerturbingRule(rule), DiagonalParameter(4 .+ rand(rng, m))))
    r = solve(perturbing)
    @test r.x ≈ denseRuleA(Quadratic(m; b = ones(m), rules = RuleTerm(1,
        rule, only(perturbing.rules).ϑ))) \ ones(m) rtol = 1e-12
    @test r.negativeCount === nothing && r.status === :converged
    @test_throws RuleUnsupportedError definiteCheck(perturbing;
                                                    method = InertiaCount())
end

# =============================================================================
# Rules without a factorization
# =============================================================================


@testset "preconditioned MINRES on indefinite systems: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(510)
    m = 30
    # An indefinite Hermitian matrix with a spread spectrum, and the spectral
    # absolute value of a perturbation of it as the preconditioner.
    Qm = Matrix(qr(rnd(rng, T, m, m)).Q)
    values = vcat(-(10.0 .^ range(-1, 2; length = 10)),
                  10.0 .^ range(-1, 3; length = 20))
    A = Qm * Diagonal(real(T).(values)) * Qm'
    A = (A + A') / 2
    apply!(Y, X) = (Y .= B.to(A) * X)
    Bm = rnd(rng, T, m, 3)
    for preconditioner in (Quadratics._IdentityPreconditioner(),
                           Quadratics._jacobiPreconditioner(
                               B.to(real.(diag(A)))))
        X = B.to(zeros(T, m, 3))
        iterations, converged = Quadratics._minres!(
            X, apply!, preconditioner, B.to(Bm); tolerance = 1e-10,
            maxIterations = 200)
        @test converged
        @test norm(A * Array(X) - Bm) <= 1e-8 * norm(Bm) * cond(A)^0
        @test Array(X) ≈ A \ Bm rtol = 1e-6
    end
    # A zero column stays zero; a column met exactly stops at once.
    Bz = hcat(Bm[:, 1], zeros(T, m))
    X = B.to(zeros(T, m, 2))
    Quadratics._minres!(X, apply!, Quadratics._IdentityPreconditioner(),
                        B.to(Bz); tolerance = 1e-12, maxIterations = 100)
    @test all(iszero, Array(X)[:, 2])
    # A real right-hand side for a complex operator (the buffers take the
    # promoted type; it had thrown an InexactError), and a non-finite column,
    # which is not converged.
    if T <: Complex
        Br = real.(Bm)
        Xr = B.to(zeros(T, m, 3))
        Quadratics._minres!(Xr, apply!, Quadratics._IdentityPreconditioner(),
                            B.to(Br); tolerance = 1e-10, maxIterations = 200)
        @test Array(Xr) ≈ A \ Br rtol = 1e-6
    end
    X = B.to(zeros(T, m, 2))
    _, converged = Quadratics._minres!(
        X, apply!, Quadratics._IdentityPreconditioner(),
        B.to(hcat(Bm[:, 1], fill(T(NaN), m))); tolerance = 1e-10,
        maxIterations = 200)
    @test !converged
end

@testset "elimination solve without a factorization: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(511)
    for shape in RULE_SHAPES[[1, 3, 4, 5]],
        preconditioner in (:spectral, :diagonal, :identity), shift in (0.0, 6.0)
        qc = ruleQuadratic(rng, T; shape..., factorization = false,
                           preconditioner, shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        r = solve(q)
        @test Array(r.x) ≈ A \ denseLinear(qc) rtol = 1e5 * eps(real(T))
        @test r.negativeCount === nothing && r.status === :converged
        @test r.residual <= 10 * eps(real(T))
        W = rnd(rng, T, qc.n, 2)
        fields = solve(q, B.to(W))
        @test Array(fields.x) ≈ A \ W rtol = 1e5 * eps(real(T))
    end
    # A MINRES that cannot reach its tolerance in its iterations reports it.
    qc = ruleQuadratic(rng, T; kind = :operator, m = 20, factorization = false,
                       preconditioner = :identity)
    r = solve(B.to(qc);
              method = DirectSolve(T; ruleIterations = 1,
                                   ruleRefinementSteps = 1))
    @test r.status === :maxIterations && r.residual > eps(real(T))
end

@testset "conjugate gradients and Lanczos with rule parts: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(512)
    for shape in RULE_SHAPES[[1, 3, 4]]
        qc = ruleQuadratic(rng, T; shape..., factorization = false,
                           preconditioner = :diagonal, shift = 10.0)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = real.(eigvals(Hermitian(ComplexF64.(A))))
        if minimum(values) > 0
            cg = solve(q; method = ConjugateGradient(T; tolerance = 1e-12))
            @test cg.status === :converged
            @test Array(cg.x) ≈ A \ denseLinear(qc) rtol = 1e-9
        end
        lanczos = definiteCheck(q; method = PreconditionedLanczos(T))
        @test lanczos.status === :converged
        @test abs(lanczos.λ - minimum(values)) <=
              1e-9 * max(abs(minimum(values)), 1)
        @test lanczos.bracket[1] <= minimum(values) + 1e-9
    end
end

@testset "two-path Davidson: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(513)
    tolerance = real(T) <: Union{Float32, Float64} ? 1e-10 : 1e-14
    for shape in RULE_SHAPES, shift in (0.0, 8.0),
        paths in (:both, :reduced, :blockwise)
        qc = ruleQuadratic(rng, T; shape..., m = 10, factorization = false,
                           preconditioner = :diagonal, shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin = minimum(values)
        check = definiteCheck(q; method = TwoPathDavidson(T; tolerance,
                                                          paths))
        @test check.status === :converged
        @test abs(check.λ - λmin) <= 1e2 * tolerance * opnorm(A)
        @test check.residual <= tolerance
        @test check.bracket == (-Inf, check.λ)
        w = Array(check.w)
        @test norm(w) ≈ 1
        @test norm(A * w - check.λ * w) <= 10 * tolerance * opnorm(A)
        # The default path is :reduced (the group's decision of
        # 2026-12-13, developer notes §11).
        if paths === :reduced
            default = definiteCheck(q; method = TwoPathDavidson(T; tolerance))
            @test default.λ == check.λ && default.products == check.products
        end
    end
    @test TwoPathDavidson(T).paths === :reduced
end

@testset "two-path Davidson: the Rayleigh functional's root" begin
    # The smallest root of λ_min(VᴴT(σ)V) is the Rayleigh–Ritz value of A over
    # V ⊕ ℂ^{n_y}, and never above that of the vectors lifted at any shift.
    rng = Xoshiro(514)
    for shape in RULE_SHAPES[[2, 3, 4]], trial in 1:3
        q = ruleQuadratic(rng, Float64; shape..., m = 10, shift = 4.0)
        A = denseRuleA(q)
        method = TwoPathDavidson()
        workspace = Workspace()
        systems = Quadratics._ShiftedSystems(q, method, workspace)
        side = Quadratics._ruleSide(q, systems.rules)
        Qy = Quadratics._packageQuadratic(q)
        rows, package = Array(side.rules), Array(side.package)
        @test denseRuleA(Qy) ≈ A[package, package]
        Qsystems = Quadratics._ShiftedSystems(Qy, method, Workspace())
        V = Matrix(qr(randn(rng, side.nx, 3)).Q)
        AV = Quadratics._embeddedProducts(q, side, V)
        H = Hermitian(V' * AV[rows, :])
        CV = AV[package, :]
        packageError = Ref(0.0)
        below = Quadratics._packageLowerBound(Qy, method, systems.dMax,
                                              workspace, packageError)
        # The package's check reports its factorization error to the caller.
        @test 0 <= packageError[] < 1e-10
        θ, c, Z = Quadratics._rayleighFunctionalRoot(
            Matrix(H), CV, Qsystems, Qy, min(eigmin(H), below), eigmin(H),
            method, systems.dMax, workspace)
        projected = Hermitian([H CV'; CV A[package, package]])
        @test θ ≈ eigmin(projected) rtol = 1e-12
        lifted = vcat(V, -(A[package, package] - 0.5I) \ CV)
        basis = Matrix(qr(lifted).Q)[:, 1:3]
        full = zeros(q.n, 3)
        full[rows, :] .= basis[1:side.nx, :]
        full[package, :] .= basis[side.nx+1:end, :]
        @test θ <= eigmin(Hermitian(full' * A * full)) + 1e-12
    end
end

@testset "two-path Davidson: the package's spectrum, a lone rule block" begin
    rng = Xoshiro(515)
    # The wall direction on the package side: a package diagonal entry far
    # below everything else, weakly coupled, so that the bottom eigenvector
    # is the package's own and the root sits at the pole: the method
    # deflates the package's bottom eigenvector and converges in a few
    # products (the handover to Lanczos had taken 50).
    qc = ruleQuadratic(rng, Float64; kind = :operator, m = 8,
                       factorization = false, shift = 5.0,
                       couplingScale = 1e-3, groups = false)
    qc.D.diag[qc.n] = -50.0
    A = denseRuleA(qc)
    check = definiteCheck(qc; method = TwoPathDavidson())
    @test check.λ ≈ eigmin(Hermitian(A)) rtol = 1e-10
    @test check.status === :converged && check.products < 20
    # Only rule blocks: Rayleigh–Ritz on the rule side.
    m = 12
    lone = Quadratic(m; rules = RuleTerm(1, DenseRule(randomHermitian(
        rng, Float64, m); factorization = false),
        DiagonalParameter(randn(rng, m))),
        lowRank = LowRank(randn(rng, m), 0.0, 1.0))
    check = definiteCheck(lone; method = TwoPathDavidson())
    @test check.λ ≈ eigmin(Hermitian(denseRuleA(lone))) rtol = 1e-10
    # Without rule parts the method refuses; with them DirectEigen without a
    # factorization names it.
    @test_throws ArgumentError definiteCheck(Quadratic(3; D = ones(3));
                                             method = TwoPathDavidson())
end

# The deflated instance with a stronger coupling (0.1), so that the deflated
# iteration takes several steps, of a rule block of 30 pixels.
function deflatedInstance(rng, T)
    qc = ruleQuadratic(rng, T; kind = :operator, m = 30,
                       factorization = false, preconditioner = :diagonal,
                       shift = 5.0, couplingScale = 0.1, groups = false)
    qc.D.diag[qc.n] = -50.0
    return qc
end

@testset "two-path Davidson: the deflated restart keeps the Ritz vector" begin
    # One step by hand: the deflated root over a basis of 8, then a restart
    # to 2 from the bordered T̃(θ), whose basis holds the Ritz vector's rule
    # part V c; the eigenvectors of T(θ) without the border need not.
    rng = Xoshiro(522)
    q = deflatedInstance(rng, Float64)
    method = TwoPathDavidson()
    workspace = Workspace()
    systems = Quadratics._ShiftedSystems(q, method, workspace)
    side = Quadratics._ruleSide(q, systems.rules)
    Qy = Quadratics._packageQuadratic(q)
    Qsystems = Quadratics._ShiftedSystems(Qy, method, Workspace())
    rows, package = Array(side.rules), Array(side.package)
    V = Matrix(qr(randn(rng, side.nx, 8)).Q)
    AV = Quadratics._embeddedProducts(q, side, V)
    H = V' * AV[rows, :]
    H = (H + H') / 2
    CV = AV[package, :]
    deflation = Quadratics._packageBottom(Qy, Qsystems, method, systems.dMax,
                                          workspace, Ref(0.0))
    θ, c, _, PCV, Z = Quadratics._deflatedRoot(
        H, CV, deflation, Qsystems, Qy, eigmin(Hermitian(H)), method,
        systems.dMax, workspace)
    u = V * c
    border = (CV' * deflation[1], deflation[2])
    Vb, AVb = Quadratics._davidsonRestart(V, AV, H, PCV, Z, θ, 2; border)
    @test size(Vb, 2) == 2 && Vb' * Vb ≈ I
    @test norm(u - Vb * (Vb' * u)) <= 1e-12 * norm(u)
    @test AVb ≈ AV * (V' * Vb)
    Vt, _ = Quadratics._davidsonRestart(V, AV, H, PCV, Z, θ, 2)
    @test norm(u - Vt * (Vt' * u)) > 1e-3 * norm(u)
end

@testset "two-path Davidson: restarts in deflated mode: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    # A basis of 6 restarted to 2 restarts in deflated mode (both paths, two
    # directions a step). Restarted from T(θ) without its border, the method
    # had dropped the Ritz vector and handed over to Lanczos (84 products,
    # and Lanczos's bracket); from the bordered T̃(θ) it converges in 8 or 9.
    rng = Xoshiro(523)
    tolerance = real(T) <: Union{Float32, Float64} ? 1e-10 : 1e-14
    for trial in 1:2
        qc = deflatedInstance(rng, T)
        A = denseRuleA(qc)
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin = minimum(values)
        check = definiteCheck(B.to(qc); method = TwoPathDavidson(
            T; tolerance, basisSize = 6, restartSize = 2, paths = :both))
        @test check.status === :converged
        @test abs(check.λ - λmin) <= 1e2 * tolerance * opnorm(A)
        @test check.residual <= tolerance
        # Davidson's own result, no handover.
        @test check.bracket == (-Inf, check.λ)
        @test check.products < 30
    end
end

# A cluster at the bottom of the package by a symmetry: `copies` equal
# package blocks of four coordinates beside a rule block of m pixels (Q has
# every eigenvalue `copies` times), coupled alike to the rule's first pixels
# at scale κ (not at all for κ = 0), their lowest entry δ above the rule
# block's lowest eigenvalue.
function equalBlocksCase(rng, T; m, κ, δ, copies = 2,
                         preconditioner = :diagonal)
    RealT = real(T)
    n₀ = 4
    R₀ = randomHermitian(rng, T, m) ./ sqrt(m)
    d₁ = 0.3 .* randn(rng, m)
    λrule = eigmin(Hermitian(ComplexF64.(R₀) + Diagonal(d₁)))
    rule = DenseRule(R₀; factorization = false, preconditioner)
    d₀ = λrule + δ .+ vcat(0.0, 0.25 .+ rand(rng, n₀ - 1))
    ξ = κ .* rnd(rng, T, n₀)
    couplings = κ == 0 ? nothing :
                [PointwiseCoupling(1 + c, 1, 1:n₀, 1:n₀, ξ) for c in 1:copies]
    n = m + copies * n₀
    return Quadratic{T}(n; b = rnd(rng, T, n),
                        D = RealT.(vcat(d₁, repeat(d₀, copies))), couplings,
                        blockSizes = vcat(m, fill(n₀, copies)),
                        rules = RuleTerm(1, rule, DiagonalParameter(
                            RealT(1), zeros(RealT, m))))
end

@testset "two-path Davidson: the package's bottom cluster" begin
    # The package's bottom eigenpairs within poleMargin of its lowest, one
    # at a time with those before deflated: Q₁ orthonormal, an invariant
    # subspace of Q to rounding, Q + τQ₁Q₁ᴴ the deflated package; one vector
    # where the package's bottom is simple, DirectEigen's.
    rng = Xoshiro(535)
    method = TwoPathDavidson()
    for (copies, qc) in ((3, equalBlocksCase(rng, Float64; m = 8, κ = 0.0,
                                             δ = -0.6, copies = 3)),
                         (1, deflatedInstance(rng, Float64)))
        workspace = Workspace()
        systems = Quadratics._ShiftedSystems(qc, method, workspace)
        Qy = Quadratics._packageQuadratic(qc)
        Qsystems = Quadratics._ShiftedSystems(Qy, method, Workspace())
        packageError = Ref(0.0)
        Q₁, Λ, Qd, _ = Quadratics._packageBottom(Qy, Qsystems, method,
                                                 systems.dMax, workspace,
                                                 packageError)
        Ay = denseRuleA(Qy)
        @test size(Q₁, 2) == copies && length(Λ) == copies
        @test Q₁' * Q₁ ≈ I
        @test norm(Ay * Q₁ - Q₁ * Diagonal(Λ)) <= 1e-12 * opnorm(Ay)
        @test Λ ≈ eigvals(Hermitian(Ay))[1:copies] rtol = 1e-12
        @test denseRuleA(Qd) ≈ Ay + max(systems.dMax, 1) * Q₁ * Q₁'
        @test 0 <= packageError[] < 1e-10
        w = definiteCheck(Qy; method = DirectEigen(),
                          workspace = Workspace()).w
        copies == 1 && @test vec(Q₁) == w ./ norm(w)
    end
end

@testset "two-path Davidson: a cluster at the bottom of the package: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # The package's lowest eigenvalue two or three times (equal blocks), or
    # twice within 10⁻⁹ (two entries at −50, weakly coupled, both within
    # the window), at the pole of the root. With one vector deflated, an
    # equal block's left the deflated pole on the root, and the method
    # handed over to Lanczos (its bracket, at about ten times the products:
    # developer notes §11); the cluster deflated as a block converges in
    # its own iteration, the package's own vectors verified on the rule
    # side.
    rng = Xoshiro(536)
    machine = real(T) <: Union{Float32, Float64}
    tolerance = machine ? 1e-10 : 1e-14
    near = ruleQuadratic(rng, T; kind = :operator, m = 8,
                         factorization = false, preconditioner = :diagonal,
                         shift = 5.0, couplingScale = 1e-3, groups = false)
    near.D.diag[near.n] = -50.0
    near.D.diag[near.n - 1] = -50.0 + 1e-9
    for qc in (equalBlocksCase(rng, T; m = 8, κ = 0.0, δ = -0.6),
               equalBlocksCase(rng, T; m = 8, κ = 1e-9, δ = -0.6,
                               copies = 3),
               equalBlocksCase(rng, T; m = 8, κ = 0.0, δ = 0.6), near)
        A = denseRuleA(qc)
        values = machine ? real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        normA = maximum(abs, values)
        check = definiteCheck(B.to(qc);
                              method = TwoPathDavidson(T; tolerance))
        @test check.status === :converged
        @test abs(check.λ - values[1]) <= 1e2 * tolerance * normA
        @test check.residual <= tolerance
        @test check.bracket == (-Inf, check.λ)       # its own: no handover
        @test check.products < 40
    end
end

@testset "two-path Davidson: the rules' witnesses" begin
    rng = Xoshiro(516)
    m, ny = 40, 4
    R₀ = 2I - circshift(Matrix(1.0I, m, m), (1, 0)) -
         circshift(Matrix(1.0I, m, m), (-1, 0))
    ξ = 0.1 .* randn(rng, ny)
    Dy = 3 .+ rand(rng, ny)
    b = randn(rng, m + ny)
    function build(witnesses, d)
        rule = CirculantRule(m, witnesses)
        ϑ = DiagonalParameter(-1.0, fill(d, m))
        return Quadratic(m + ny; b, D = vcat(zeros(m), Dy),
                         blockSizes = [m, ny], rules = RuleTerm(1, rule, ϑ),
                         couplings = PointwiseCoupling(2, 1, 1:ny, 1:ny, ξ))
    end
    function dense(d)
        A = zeros(m + ny, m + ny)
        A[1:m, 1:m] .= -R₀ + d * I
        A[m+1:end, m+1:end] .= Diagonal(Dy)
        for i in 1:ny
            A[m + i, i] = A[i, m + i] = ξ[i]
        end
        return A
    end
    # R = 5 − R₀ ∈ [1, 5], its bottom the alternating mode: the witness
    # starts Davidson there.
    method = TwoPathDavidson(; blockSize = 1)
    without = definiteCheck(build(false, 5.0); method)
    with = definiteCheck(build(true, 5.0); method)
    λmin = eigmin(Symmetric(dense(5.0)))
    @test without.λ ≈ λmin rtol = 1e-10
    @test with.λ ≈ λmin rtol = 1e-10
    @test with.products < without.products
    # d = 3: the alternating mode has R's eigenvalue −1, a violation that
    # the witness shows in the first Rayleigh–Ritz step.
    violated = definiteCheck(build(true, 3.0); method)
    @test violated.λ < 0
    @test violated.λ ≈ eigmin(Symmetric(dense(3.0))) rtol = 1e-10
end

# A dense operator rule that offers the columns of W, kept on its device, as
# witnesses for its bottom when `offers` says so. It bounds ‖R₀‖₂ (2 below):
# the estimate from products probes R₀ with real vectors, which a complex
# R₀ cannot take (an InexactError on the CPU, a kernel that never returns on
# JLArrays; reported 2026-12-12).
struct WitnessRule{TM, TW} <: OperatorRule
    R₀::TM
    W::TW
    offers::Bool
end
Quadratics.applyOperator!(Y, rule::WitnessRule, X) = multiply!(Y, rule.R₀, X)
Quadratics.operatorNormBound(::WitnessRule) = 2.5
Quadratics.ruleWitnesses(rule::WitnessRule, ϑ, count) =
    rule.offers ? rule.W[:, 1:min(count, size(rule.W, 2))] : nothing
Adapt.adapt_structure(to, rule::WitnessRule) =
    WitnessRule(adapt(to, rule.R₀), adapt(to, rule.W), rule.offers)
denseRule(rule::WitnessRule, ϑ::DiagonalParameter, W = nothing) =
    _as(W, ϑ.weight) .* _as(W, Array(rule.R₀)) + Diagonal(_as(W, Array(ϑ.d)))

@testset "the Davidson methods start from the rules' witnesses \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # R₀ = QΛQᴴ with its bottom, −1, on Q's first column, the witness; a
    # package block above it, coupled to the rule's first pixels. Both
    # methods, from one vector (blockSize = 1; ShiftInvertDavidson without
    # its start method), converge to λ_min from the witness in fewer
    # products than from a random vector, on every device.
    rng = Xoshiro(517)
    m, ny = 12, 3
    RealT = real(T)
    Q = Matrix(qr(rnd(rng, T, m, m)).Q)
    R₀ = Q * Diagonal(T.([-1; range(1, 2; length = m - 1)])) * Q'
    R₀ = (R₀ + R₀') / 2
    build(offers) = Quadratic{T}(
        m + ny; b = rnd(Xoshiro(1), T, m + ny),
        D = vcat(zeros(RealT, m), RealT.(3 .+ rand(Xoshiro(2), ny))),
        blockSizes = [m, ny],
        couplings = PointwiseCoupling(2, 1, 1:ny, 1:ny,
                                      T.(0.1 .* rnd(Xoshiro(3), T, ny))),
        rules = RuleTerm(1, WitnessRule(R₀, Q[:, 1:1], offers),
                         DiagonalParameter(RealT(1), zeros(RealT, m))))
    values = hermitianEigen(JuliaBackend(), denseRuleA(build(false);
                                                      W = BigFloat))[1]
    λmin, normA = values[1], maximum(abs, values)
    # Float64's √ε in every type: at Twice64's the search fills all 15
    # coordinates from either start, in as many products.
    tolerance = RealT(sqrt(eps()))
    for method in (TwoPathDavidson(T; tolerance, blockSize = 1),
                   ShiftInvertDavidson(T; tolerance, blockSize = 1,
                                       startMethod = nothing))
        with, without = (definiteCheck(B.to(build(offers)); method)
                         for offers in (true, false))
        @test with.status === :converged && without.status === :converged
        @test abs(with.λ - λmin) <= 1e2 * tolerance * normA
        @test abs(without.λ - λmin) <= 1e2 * tolerance * normA
        @test with.products < without.products
        @test B.name == "CPU" || with.w isa B.array
    end
end

@testset "two-path Davidson: the package's own vector is verified on the \
          rule side: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # The package side is wholly in the search space, so an eigenvector of A
    # on the package alone is a Ritz vector with a zero residual whatever the
    # rule-side basis holds: the method had stopped there at its first step
    # (4 products), also when the rule block held the minimum.
    rng = Xoshiro(531)
    machine = real(T) <: Union{Float32, Float64}
    tolerance = machine ? 1e-10 : 1e-14
    reference(qc) = (A = denseRuleA(qc);
                     (A, machine ? real.(eigvals(Hermitian(A))) :
                         hermitianEigen(JuliaBackend(), A)[1]))
    trapped = 0
    for m in (8, 40), κ in (0.0, 1e-9), preconditioner in (:diagonal, :identity)
        # The rule block holds the minimum, below the package's own vector.
        qc = ownVectorCase(rng, T; m, κ, δ = 0.6, preconditioner)
        A, values = reference(qc)
        normA = maximum(abs, values)
        check = definiteCheck(B.to(qc);
                              method = TwoPathDavidson(T; tolerance))
        @test check.status === :converged
        @test abs(check.λ - values[1]) <= 1e2 * tolerance * normA
        @test check.residual <= tolerance
        @test sum(abs2, Array(check.w)[1:m]) > 0.99
        # Without the verification the method stops at the package's vector
        # wherever the start's two vectors miss the rule's bottom, after 4
        # products.
        blind = definiteCheck(B.to(qc); method = TwoPathDavidson(
            T; tolerance, ownWeight = -1))
        @test blind.status === :converged && isempty(blind.details)
        if blind.λ > values[1] + 0.1
            trapped += 1
            @test blind.products == 4
        end
        # The package's own vector is the bottom eigenvector: verified, with
        # the rule side's margin above it, λ_min(A_xx) − λ without a
        # coupling: resolved to a tenth of itself from above (a Ritz value)
        # by default, and exactly when carried to the tolerance.
        qc = ownVectorCase(rng, T; m, κ, δ = -0.6, preconditioner)
        A, values = reference(qc)
        normA = maximum(abs, values)
        check = definiteCheck(B.to(qc);
                              method = TwoPathDavidson(T; tolerance))
        @test check.status === :converged
        @test abs(check.λ - values[1]) <= 1e2 * tolerance * normA
        @test sum(abs2, Array(check.w)[1:m]) <= 1e-12
        @test check.details.verificationSteps >= 1
        ruleBottom = machine ? eigmin(Hermitian(A[1:m, 1:m])) :
                     hermitianEigen(JuliaBackend(), A[1:m, 1:m])[1][1]
        margin = ruleBottom - values[1]
        @test margin * (1 - 1e-6) <= check.details.ruleMargin <= 2 * margin
        exact = definiteCheck(B.to(qc); method = TwoPathDavidson(
            T; tolerance, marginResolution = 0))
        @test exact.status === :converged && exact.λ ≈ check.λ
        @test abs(exact.details.ruleMargin - margin) <=
              (κ == 0 ? 1e2 * tolerance * normA : 1e-6)
        @test exact.details.verificationSteps >=
              check.details.verificationSteps
        # Started by it, shift-and-invert Davidson inherits the answer.
        started = definiteCheck(B.to(qc);
                                method = ShiftInvertDavidson(T; tolerance))
        @test abs(started.λ - values[1]) <= 1e2 * tolerance * normA
    end
    @test trapped >= 4                  # of the 8 instances with δ > 0
end

@testset "two-path Davidson: the verification's options" begin
    @test_throws ArgumentError TwoPathDavidson(; ownWeight = NaN)
    @test TwoPathDavidson(; tolerance = 1e-8).ownWeight == 1e-8
    @test TwoPathDavidson(; ownWeight = -1).ownWeight == -1
    @test TwoPathDavidson().marginResolution == 0.1
    @test_throws ArgumentError TwoPathDavidson(; marginResolution = 1)
    @test_throws ArgumentError TwoPathDavidson(; marginResolution = -0.1)
end

@testset "two-path Davidson: the verification's vector starts the next \
          check: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # At a nearby quadratic (the rule block's diagonal moved by 10⁻² of
    # itself), the last eigenvector is the package's own again, and alone
    # it starts the verification cold; beside it, the last verification's
    # vector (details.ruleVector) starts it near the rule side's bottom.
    rng = Xoshiro(537)
    machine = real(T) <: Union{Float32, Float64}
    tolerance = machine ? 1e-10 : 1e-14
    method = TwoPathDavidson(T; tolerance)
    steps = zeros(Int, 2)
    for m in (8, 40), κ in (0.0, 1e-3)
        qc = ownVectorCase(rng, T; m, κ, δ = -0.6)
        last = definiteCheck(B.to(qc); method)
        v = Array(last.details.ruleVector)
        @test length(v) == qc.n && norm(v) ≈ 1
        @test sum(abs2, v[1:m]) > 0.5                   # on the rule side
        qc.D.diag[1:m] .*= 1 .+ 1e-2 .* randn(rng, m)
        A = denseRuleA(qc)
        λmin = machine ? eigmin(Hermitian(A)) :
               hermitianEigen(JuliaBackend(), A)[1][1]
        q = B.to(qc)
        cold = definiteCheck(q; method, warmStart = last.w)
        start = similar(last.w, qc.n, 2)
        view(start, :, 1) .= last.w
        view(start, :, 2) .= last.details.ruleVector
        carried = definiteCheck(q; method, warmStart = start)
        for check in (cold, carried)
            @test check.status === :converged
            @test abs(check.λ - λmin) <= 1e2 * tolerance * opnorm(A)
        end
        steps .+= (cold.details.verificationSteps,
                   carried.details.verificationSteps)
    end
    @test steps[2] < steps[1]
end

@testset "the Davidson methods' expansions stay orthonormal: $(B.name)" for
        B in REAL_BACKENDS
    # Two nearly parallel directions (the two paths' on a weak coupling):
    # the normalization keeps their difference, of relative size 10⁻⁶, and
    # scales the projection's rounding up with it. One pass left the basis
    # orthonormal to 10⁻¹⁰ only, a floor under every residual after it.
    rng = Xoshiro(532)
    host = Matrix(qr(randn(rng, 20, 5)).Q)
    V = B.to(host)
    t = randn(rng, 20)
    pair = B.to(hcat(t, t .+ 1e-6 .* randn(rng, 20)))
    once = Quadratics._orthonormalize(Quadratics._projectOut(pair, V))
    @test size(once, 2) == 2 && norm(Array(V)' * Array(once)) > 1e-12
    new = Quadratics._orthonormalAgainst(V, pair)
    @test size(new, 2) == 2 && Array(new)' * Array(new) ≈ I
    @test norm(Array(V)' * Array(new)) <= 100 * eps()
    # A basis that spans the whole space leaves rounding only, which one
    # pass normalized into unit vectors (‖VᴴV − I‖ = 2 after two of them,
    # and Ritz values below λ_min): nothing is added.
    full = B.to(Matrix(qr(randn(rng, 8, 8)).Q))
    directions = B.to(randn(rng, 8, 2))
    noise = Quadratics._orthonormalize(Quadratics._projectOut(directions,
                                                               full))
    @test size(noise, 2) == 2 && norm(Array(full)' * Array(noise)) > 0.1
    @test size(Quadratics._orthonormalAgainst(full, directions), 2) == 0
    # Where one pass is enough the result is that pass's, bit for bit.
    fresh = B.to(randn(rng, 20, 2))
    @test Array(Quadratics._orthonormalAgainst(V, fresh)) ==
          Array(Quadratics._orthonormalize(Quadratics._projectOut(fresh, V)))
    # A basis that spans the whole rule side: nothing is added, and the
    # method converges there (a stress instance: 8 pixels, no preconditioner,
    # a coupling of 10⁻³, both paths, whose directions are the nearly
    # parallel pair above).
    qc = ownVectorCase(Xoshiro(533), Float64; m = 8, κ = 1e-3, δ = 0.6,
                       preconditioner = :identity)
    λmin = eigmin(Hermitian(denseRuleA(qc)))
    check = definiteCheck(B.to(qc); method = TwoPathDavidson(; paths = :both))
    @test check.status === :converged && check.iterations <= 12
    @test check.λ ≈ λmin rtol = 1e-10
end

# =============================================================================
# Shift-and-invert Davidson
# =============================================================================

@testset "shift-and-invert Davidson, products only: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(517)
    tolerance = real(T) <: Union{Float32, Float64} ? 1e-10 : 1e-14
    for shape in RULE_SHAPES, shift in (0.0, 8.0),
        (innerIterations, cold) in ((1, true), (5, true), (2, false))
        qc = ruleQuadratic(rng, T; shape..., m = 10, factorization = false,
                           preconditioner = :diagonal, shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin = minimum(values)
        method = cold ?
                 ShiftInvertDavidson(T; tolerance, innerIterations,
                                     startMethod = nothing) :
                 ShiftInvertDavidson(T; tolerance, innerIterations)
        check = definiteCheck(q; method)
        @test check.status === :converged
        @test abs(check.λ - λmin) <= 1e2 * tolerance * opnorm(A)
        @test check.residual <= tolerance
        @test check.bracket == (-Inf, check.λ)
        @test check.negativeCount === nothing
        w = Array(check.w)
        @test norm(w) ≈ 1
        @test norm(A * w - check.λ * w) <= 10 * tolerance * opnorm(A)
        # The products: those with A and the rule products of MINRES (each
        # expansion takes innerIterations of them per column). A start that
        # met the tolerance on its own leaves no shift to take.
        d = check.details
        @test d.factorizations == 0 && d.counts == 0
        @test d.innerIterations <= innerIterations * check.iterations
        @test d.ruleProducts < check.products
        @test cold == (d.startProducts == 0)
        if cold
            @test d.shifts >= 1 && d.borderIterations > 0 &&
                  d.ruleProducts > 0
        end
    end
end

@testset "shift-and-invert Davidson, factored: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(518)
    tolerance = real(T) <: Union{Float32, Float64} ? 1e-10 : 1e-14
    for shape in RULE_SHAPES, shift in (0.0, 8.0)
        qc = ruleQuadratic(rng, T; shape..., m = 10, shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin = minimum(values)
        check = definiteCheck(q; method = ShiftInvertDavidson(T; tolerance))
        scale = max(abs(λmin), 1)
        @test check.status === :converged
        @test abs(check.λ - λmin) <= 1e2 * tolerance * opnorm(A)
        # The bracket is certified by a count (to the rounding of the counts
        # and of the Rayleigh quotient), and as narrow as the residual.
        lower, upper = check.bracket
        @test lower <= λmin + 1e3 * eps(real(T)) * scale
        @test upper >= λmin - 1e3 * eps(real(T)) * scale
        @test upper - lower <= 10 * tolerance * opnorm(A)
        # λ is the Rayleigh quotient, and the upper end is that with the
        # allowance for its rounding.
        @test check.λ <= upper
        @test upper - check.λ <= 2 * check.details.enclosure.allowance +
                                 2 * eps(real(T)) * opnorm(A)
        lower > 0 && @test check.negativeCount == 0
        # At least the closing count (a start that met the tolerance leaves
        # no shift to take), each with its factorization.
        d = check.details
        @test d.counts >= 1 && d.factorizations >= d.counts
        @test d.innerIterations == 0 && d.borderIterations == 0
        @test check.factorizationError < 1e3 * eps(real(T))
    end
end

@testset "shift-and-invert Davidson below its type's resolution: \
          $(B.name), $T" for B in SINGLE_BACKENDS, T in singleTypes(B)
    # Asked for 10⁻⁹ in Float32 the method cannot converge. Its directions
    # then lie in the basis's span to rounding, and appended after
    # normalization they let the basis drift from orthonormal: over its
    # shifts it reported uᴴAu of a Ritz vector no longer unit, λ = −209 to
    # −702 against λ_min ≈ −4, below λ_min and outside its own counted
    # bracket (developer notes §11). Now it stagnates at λ_min, its λ a
    # Rayleigh quotient and its bracket holding λ_min.
    rng = Xoshiro(524)
    for shape in RULE_SHAPES
        qc = ruleQuadratic(rng, T; shape..., m = 7, shift = 0.0)
        A = denseRuleA(qc)
        λmin = Float64(minimum(real.(eigvals(Hermitian(ComplexF64.(A))))))
        check = definiteCheck(B.to(qc);
                              method = ShiftInvertDavidson(T; tolerance = 1e-9))
        slack = 1e3 * eps(Float32) * opnorm(ComplexF64.(A))
        @test check.status in (:stagnated, :maxIterations, :converged)
        @test check.λ >= λmin - slack
        @test abs(check.λ - λmin) <= 1e-3 * opnorm(ComplexF64.(A))
        lower, upper = check.bracket
        @test lower <= λmin + slack && upper >= λmin - slack
        @test lower <= upper
    end
end

@testset "shift-and-invert Davidson without rule parts: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    # Exact shift-and-invert through the bordered systems of DirectEigen,
    # with or without couplings, and its counts.
    rng = Xoshiro(519)
    tolerance = real(T) <: Union{Float32, Float64} ? 1e-10 : 1e-14
    for structure in (:groups, :pairs, :chains, :diagonal)
        n = 24
        couplings = structure === :pairs ?
                    PointwiseCoupling(1, 2, 1:6, 1:6, rnd(rng, T, 6)) :
                    structure === :chains ?
                    [PointwiseCoupling(1, 2, 1:6, 1:6, rnd(rng, T, 6)),
                     PointwiseCoupling(2, 3, 1:6, 1:6, rnd(rng, T, 6))] :
                    nothing
        lowRank = structure === :diagonal ? nothing :
                  LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                          T[1 0; 0 -1])
        qc = Quadratic{T}(n; b = rnd(rng, T, n),
                          D = real(T).(randn(rng, n)), lowRank, couplings,
                          blockSizes = [8, 8, 8])
        q = B.to(qc)
        reference = definiteCheck(qc)
        check = definiteCheck(q; method = ShiftInvertDavidson(T; tolerance))
        A = homogeneousMatrix(qc)[2:end, 2:end]
        normA = opnorm(Matrix{T}(A))
        @test check.status === :converged
        @test abs(check.λ - reference.λ) <= 1e2 * tolerance * normA
        # The brackets overlap, the upper end (a Rayleigh quotient) to the
        # rounding of one product.
        slack = 1e2 * eps(real(T)) * normA
        lower, upper = check.bracket
        @test lower <= reference.bracket[2] + slack
        @test upper >= reference.bracket[1] - slack
        @test isfinite(lower)
        @test check.details.factorizations == 0
    end
end

@testset "shift-and-invert Davidson: the pole, a cluster, a missed one" begin
    rng = Xoshiro(520)
    # The bottom eigenvector the package's own, weakly coupled (where
    # TwoPathDavidson deflates), and a cluster of two at the bottom of the
    # package (where it hands over to Lanczos): full vectors need neither.
    for cluster in (false, true), factorization in (false, true)
        qc = ruleQuadratic(rng, Float64; kind = :operator, m = 8,
                           factorization, preconditioner = :diagonal,
                           shift = 5.0, couplingScale = 1e-3, groups = false)
        qc.D.diag[qc.n] = -50.0
        cluster && (qc.D.diag[qc.n - 1] = -50.0 + 1e-9)
        A = denseRuleA(qc)
        λmin = eigmin(Hermitian(A))
        # From a cold start (a start by TwoPathDavidson would bring its own
        # deflation and, for the cluster, its handover).
        check = definiteCheck(qc; method = ShiftInvertDavidson(
            ; startMethod = nothing))
        @test check.status === :converged
        @test check.λ ≈ λmin rtol = 1e-10
        slack = 1e2 * eps() * opnorm(A)
        factorization &&
            @test check.bracket[1] - slack <= λmin <= check.bracket[2] + slack
        @test check.iterations < 50 && check.details.startProducts == 0
        started = definiteCheck(qc; method = ShiftInvertDavidson())
        @test started.λ ≈ λmin rtol = 1e-10
    end
    # A warm start exactly on a higher eigenvector of a factored quadratic:
    # the residual vanishes at once, and the closing count finds the missed
    # minimum below it and carries on.
    qc = ruleQuadratic(rng, Float64; kind = :ports, m = 10, shift = 3.0)
    A = Hermitian(denseRuleA(qc))
    F = eigen(A)
    check = definiteCheck(qc; method = ShiftInvertDavidson(
        ; blockSize = 1, startMethod = nothing), warmStart = F.vectors[:, 3])
    @test check.status === :converged
    @test check.λ ≈ F.values[1] rtol = 1e-10
    slack = 1e2 * eps() * opnorm(A)
    @test check.bracket[1] - slack <= F.values[1] <= check.bracket[2] + slack
    @test check.details.counts >= 3
end

@testset "shift-and-invert Davidson started by another method" begin
    # Started by TwoPathDavidson at a loose tolerance: its vector starts the
    # basis, its products are counted, and the shifts lock in.
    rng = Xoshiro(521)
    for factorization in (false, true), shift in (0.0, 8.0)
        qc = ruleQuadratic(rng, Float64; kind = :ports, m = 12,
                           factorization, preconditioner = :diagonal, shift)
        A = denseRuleA(qc)
        λmin = eigmin(Hermitian(A))
        startMethod = TwoPathDavidson(; tolerance = 1e-3)
        check = definiteCheck(qc; method = ShiftInvertDavidson(
            ; tolerance = 1e-10, startMethod))
        @test check.status === :converged
        @test abs(check.λ - λmin) <= 1e-8 * opnorm(A)
        d = check.details
        @test d.startIterations >= 1 && d.startProducts >= 1
        @test check.products >= d.startProducts + d.ruleProducts
        slack = 1e2 * eps() * opnorm(A)
        factorization &&
            @test check.bracket[1] - slack <= λmin <= check.bracket[2] + slack
        factorization || @test check.bracket[1] == -Inf
    end
end

@testset "shift-and-invert Davidson: options and the Lagrangian's label" begin
    @test_throws ArgumentError ShiftInvertDavidson(; innerIterations = 0)
    @test_throws ArgumentError ShiftInvertDavidson(; restartSize = 30)
    @test_throws ArgumentError ShiftInvertDavidson(; gapFraction = 0)
    @test_throws ArgumentError ShiftInvertDavidson(; tolerance = -1)
    products = EigenResult(1.0, zeros(2), 0.0, :converged, 3, 10, nothing,
                           0.0, nothing, (-Inf, 1.0))
    @test isempty(products.details)
    @test Quadratics._definitenessLabel(products, ShiftInvertDavidson()) ===
          :unverified
    counted = EigenResult(1.0, zeros(2), 0.0, :converged, 3, 10, 0, 0.0,
                          nothing, (0.9, 1.0), (shifts = 1,))
    @test Quadratics._definitenessLabel(counted, ShiftInvertDavidson()) ===
          :verified
    unconverged = EigenResult(1.0, zeros(2), 0.0, :maxIterations, 200, 10,
                              nothing, 0.0, nothing, (-0.5, 1.0))
    @test Quadratics._definitenessLabel(unconverged,
                                        ShiftInvertDavidson()) === :unverified
    wall = EigenResult(1e-12, zeros(2), 0.0, :converged, 3, 10, nothing, 0.0,
                       nothing, (-1e-12, 1e-12))
    @test Quadratics._definitenessLabel(wall, ShiftInvertDavidson()) ===
          :singular
    negative = EigenResult(-1.0, zeros(2), 0.0, :converged, 3, 10, nothing,
                           0.0, nothing, (-Inf, -1.0))
    @test Quadratics._definitenessLabel(negative, ShiftInvertDavidson()) ===
          :violated
    @test occursin("details", sprint(show, counted))
    # Kept, and tagged experimental until its use case, the factored regime
    # on a real problem, decides (developer notes §11, "The group's call").
    @test occursin("Experimental: kept until its use case",
                   string(@doc ShiftInvertDavidson))
end

@testset "a complex operator rule known by products: $(B.name), $T" for
        B in BACKENDS, T in unique(complex.(machineTypes(B)))
    # Its norm is estimated on vectors of the quadratic's element type. On
    # those of its real diagonal parameter (until 2026-12-12) a complex R₀
    # threw, an InexactError on the host and a kernel's on a device, in
    # every operation that reads the norm: the solves, the bounds and the
    # kit's checks.
    rng = Xoshiro(613)
    m, n = 12, 15
    R₀ = randomHermitian(rng, T, m)
    d = 3 .+ rand(rng, m)
    rule = ProductsOnlyRule(B.to(R₀))
    ϑ = DiagonalParameter(1.5, B.to(d))
    b = rnd(rng, T, n)
    q = Quadratic(n; D = B.to(ones(n)), b = B.to(b), blockSizes = [m, 3],
                  rules = RuleTerm(1, rule, ϑ))
    A = Matrix{T}(I, n, n)
    A[1:m, 1:m] .+= 1.5 .* R₀ .+ Diagonal(d)
    # The estimate of ‖R₀‖ is a scale: fifteen Lanczos steps and a factor
    # 1.1.
    @test 0.5 * opnorm(A) <= normBound(q) <= 2 * (1 + 1.5 * opnorm(R₀) +
                                                 maximum(d))
    r = solve(q)
    @test r.status === :converged
    @test Array(r.x) ≈ A \ b rtol = 1e-8
    @test Quadratics.checkRule(rule, ϑ; T).passed
end

@testset "the default definite check by structure: $(B.name), $T" for
          B in BACKENDS, T in B.eltypes
    # With a rule known only by its products the default definite check is
    # certified both ways (CertifiedDavidson): TwoPathDavidson's negative λ
    # stands, and a positive one is certified below by the certificate from
    # its vector. With a factorization of every rule, or without rules, the
    # default stays DirectEigen, bit for bit (developer notes §11, "Defaults
    # by structure").
    rng = Xoshiro(517)
    RealT = real(T)
    for shape in RULE_SHAPES[[1, 4]], shift in (0.0, 8.0)
        qc = ruleQuadratic(rng, T; shape..., m = 10, factorization = false,
                           preconditioner = :diagonal, shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = RealT <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin, normA = minimum(values), maximum(abs, values)
        check = definiteCheck(q)
        @test check.λ == definiteCheck(q; method = CertifiedDavidson(T)).λ
        search = definiteCheck(q; method = TwoPathDavidson(T))
        @test check.details.searchProducts == search.products
        @test abs(check.λ - λmin) <= 1e-6 * normA
        if λmin > 0
            # Certified definite: the lower end is the certificate's.
            certificate = check.details.certificate
            @test certificate isa EigenResult
            @test check.products == search.products + certificate.products
            @test 0 < check.bracket[1] <= λmin + 1e-8 * normA
            @test check.bracket[2] == check.λ
        else
            # A negative Rayleigh quotient: the search's result stands.
            @test check.details.certificate === nothing
            @test check.λ == search.λ && check.products == search.products
            @test check.bracket == (-Inf, check.λ) && check.λ < 0
        end
    end
    # Explicit stages, and the methods' own checks.
    @test CertifiedDavidson(T).certificate isa SplitLanczos
    method = CertifiedDavidson(TwoPathDavidson(T), PreconditionedLanczos(T))
    @test method.search isa TwoPathDavidson &&
          method.certificate isa PreconditionedLanczos
    qc = ruleQuadratic(rng, T; m = 10, factorization = false, shift = 40.0)
    @test eigmin(Hermitian(ComplexF64.(denseRuleA(qc)))) > 0
    @test definiteCheck(B.to(qc); method).bracket[1] > 0
    # The slot's label: one-sided where the certificate certified nothing.
    label(bracket) = Quadratics._definitenessLabel(
        EigenResult(1.0, ones(4) ./ 2, NaN, :converged, 1, 1, nothing, 0.0,
                    nothing, bracket), CertifiedDavidson())
    @test label((-Inf, 1.0)) === :unverified
    @test label((0.25, 1.0)) === :verified
    @test label((-Inf, -1.0)) === :violated
    # Factored, or without rules: DirectEigen, bit for bit.
    for q in (B.to(ruleQuadratic(rng, T; m = 10, shift = 8.0)),
              B.to(randomQuadratic(rng, T, 12)))
        check, direct = definiteCheck(q), definiteCheck(q; method =
                                                         DirectEigen(T))
        @test check.λ == direct.λ && check.bracket == direct.bracket &&
              check.products == direct.products
    end
end
