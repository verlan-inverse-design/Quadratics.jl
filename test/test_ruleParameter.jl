# Tests for a rule with a parameter of its own, the third way to write a rule
# (manual §7.1, developer notes §11): R(ϑ) = s·R₀ + Diagonal(d) with
# ϑ = OwnParameter(s, d), a struct of the tests' own that implements the
# parameter's protocol and, unless asked to, does not declare its arrays
# (`parameterArrays`), so that the device and element type of the norm
# estimates and the solvers' buffers come from the quadratic. Every
# operation the built-in kinds are tested with, on plain arrays and on
# JLArrays with scalar indexing disabled, against dense references built from
# the parts on the host. Helpers (rnd, BACKENDS, tolerance, agree,
# randomHermitian, _as, denseRuleA, denseLinear, binaryFamily, solved!) come
# from helpers.jl.

using Quadratics: RuleParameter, parameterArrays, ruleWitnesses, Lagrangian,
    ConstraintFamily, assemble!, certificates, gradient!, moments,
    multipliers, setMultipliers!, addWallSource!, quadratic, definiteness

# =============================================================================
# The rule and its parameter
# =============================================================================

# ϑ = (s, d): R(ϑ) = s·R₀ + Diagonal(d), with the real weight s and the real
# vector d over the rule's block. It absorbs updates on port 1 into d.
# `declares` says whether it declares its arrays (`parameterArrays`).
mutable struct OwnParameter{RealT<:Real, TD<:AbstractVector{RealT}} <:
               RuleParameter
    s::RealT
    const d::TD
    declares::Bool
end
OwnParameter(s::Real, d::AbstractVector; declares::Bool = false) =
    OwnParameter(eltype(d)(s), d, declares)
Base.copy(ϑ::OwnParameter) = OwnParameter(ϑ.s, copy(ϑ.d), ϑ.declares)
Adapt.adapt_structure(to, ϑ::OwnParameter) =
    OwnParameter(ϑ.s, adapt(to, ϑ.d), ϑ.declares)
Quadratics.parameterArrays(ϑ::OwnParameter) = ϑ.declares ? (ϑ.d,) : ()
Quadratics.parameterSize(ϑ::OwnParameter) = length(ϑ.d)
Quadratics.absorbsPorts(ϑ::OwnParameter, ports) = ports == (1,)
Quadratics.absorb!(ϑ::OwnParameter, j, l, values) =
    (ϑ.d .+= real.(values); ϑ)
function Quadratics.combineParameters!(dest::OwnParameter, α, sources)
    # Read every source before writing: dest may be one of them.
    s = sum(α[t] * sources[t].s for t in eachindex(sources))
    d = fill!(similar(dest.d), 0)
    for (αₜ, source) in zip(α, sources)
        d .+= αₜ .* source.d
    end
    dest.d .= d
    dest.s = s
    return dest
end

# The rule: the product, and optionally a factorization (a host
# eigendecomposition) and Jacobi's preconditioner. Two copies of the rule are
# the same rule when their matrices and options are (as for the reference
# rules), so that terms moved to a device one by one still combine.
struct OwnRule{TM} <: RulePart
    R₀::TM
    factorization::Bool
    jacobi::Bool
end
OwnRule(R₀; factorization = false, jacobi = false) =
    OwnRule(R₀, factorization, jacobi)
Adapt.adapt_structure(to, rule::OwnRule) =
    OwnRule(adapt(to, rule.R₀), rule.factorization, rule.jacobi)
Base.:(==)(a::OwnRule, b::OwnRule) =
    (a.factorization, a.jacobi) == (b.factorization, b.jacobi) &&
    Array(a.R₀) == Array(b.R₀)
Base.hash(rule::OwnRule, h::UInt) = hash(size(rule.R₀), hash(:OwnRule, h))

# The same products with a norm bound of the rule's own, |s|·‖R₀‖ + max|dᵢ|
# (times `factor`: below 1 it is not a bound), which the operations must take
# in place of their estimate on the quadratic's device.
struct BoundedOwnRule{TM} <: RulePart
    R₀::TM
    factor::Float64
end
Quadratics.ruleNormBound(rule::BoundedOwnRule, ϑ) =
    rule.factor * (abs(ϑ.s) * opnorm(Array(rule.R₀)) + maximum(abs, ϑ.d))

function Quadratics.applyRule!(Y, rule::Union{OwnRule, BoundedOwnRule}, ϑ,
                               X)
    multiply!(Y, rule.R₀, X)
    Y .= ϑ.s .* Y .+ ϑ.d .* X
    return Y
end

# The factorization of R(ϑ) − σ: an eigendecomposition on the host, its
# solves copied to the device of the right-hand side, its inertia from the
# eigenvalues.
struct OwnFactorization{T, RealT}
    vectors::Matrix{T}
    values::Vector{RealT}
end
Quadratics.hasRuleFactorization(rule::OwnRule) = rule.factorization
function Quadratics.ruleFactorization(rule::OwnRule, ϑ, σ)
    R = ϑ.s .* Array(rule.R₀) + Diagonal(Array(ϑ.d)) - σ * I
    values, vectors = hermitianEigen(Matrix(Hermitian((R + R') / 2)))
    return OwnFactorization(vectors, values)
end
function LinearAlgebra.ldiv!(Y, F::OwnFactorization, X)
    copyto!(Y, F.vectors * ((F.vectors' * Array(X)) ./ F.values))
    return Y
end
Quadratics.ruleInertia(F::OwnFactorization) =
    (count(>(0), F.values), count(<(0), F.values), count(iszero, F.values))
Quadratics.perturbedPivots(::OwnFactorization) = 0

# Jacobi's preconditioner |s·diag(R₀) + d − σ|, floored, by broadcasts (the
# identity without `jacobi`).
struct OwnJacobi{TV}
    inverse::TV
end
LinearAlgebra.ldiv!(Y, M::OwnJacobi, X) = (Y .= M.inverse .* X; Y)
function Quadratics.rulePreconditioner(rule::OwnRule, ϑ, σ)
    rule.jacobi || return OwnJacobi(fill!(similar(ϑ.d), 1))
    m = size(rule.R₀, 1)
    v = abs.(ϑ.s .* real.(view(rule.R₀, 1:(m + 1):m^2)) .+ ϑ.d .- σ)
    floor = sqrt(eps(eltype(v))) * max(maximum(v), 1)
    return OwnJacobi(inv.(max.(v, floor)))
end

# The dense R(ϑ) for denseRuleA (test_rules.jl).
denseRule(rule::Union{OwnRule, BoundedOwnRule}, ϑ::OwnParameter,
          W = nothing) =
    _as(W, ϑ.s) .* _as(W, Array(rule.R₀)) + Diagonal(_as(W, Array(ϑ.d)))

# A quadratic of the shape of ruleQuadratic's :operator (test_rules.jl) with
# the rule on block 1: block 2 coupled to block 3 and to the rule's pixels,
# a diagonal, a linear part, a factor group on every block and one with an
# indefinite core on blocks 1 and 3. The parameter is in real(T).
function ownQuadratic(rng, T; m = 6, n₂ = 4, n₃ = 3, shift = 0.0,
                      declares = false, kwargs...)
    RealT = real(T)
    n = m + n₂ + n₃
    couplings = [PointwiseCoupling(2, 3, 1:3, 1:3, 0.5 .* rnd(rng, T, 3)),
                 PointwiseCoupling(2, 1, 1:4, 1:4, 0.5 .* rnd(rng, T, 4))]
    M = rnd(rng, T, 2, 2)
    lowRank = [LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2), Hermitian(M * M')),
               LowRank(rnd(rng, T, m + n₃, 2), rnd(rng, T, 2),
                       T[1 0; 0 -1] ./ 2; support = [1, 3])]
    rule = OwnRule(randomHermitian(rng, T, m); kwargs...)
    ϑ = OwnParameter(RealT(1.5), RealT.(shift .+ randn(rng, m)); declares)
    return Quadratic{T}(n; c = randn(rng), b = rnd(rng, T, n),
                        D = RealT.(shift .+ randn(rng, n)), lowRank,
                        couplings, blockSizes = [m, n₂, n₃],
                        rules = RuleTerm(1, rule, ϑ))
end

# =============================================================================
# The protocol, the devices and the norm
# =============================================================================

@testset "a parameter of its own: the protocol, devices and norm bounds" begin
    rng = Xoshiro(800)
    m = 5
    R₀ = randomHermitian(rng, Float64, m)
    rule = OwnRule(R₀)
    ϑ = OwnParameter(1.5, 2 .+ rand(rng, m))
    # Copied into the quadratic in its own element type; arrays undeclared.
    q = Quadratic(m + 2; D = ones(m + 2), blockSizes = [m, 2],
                  rules = RuleTerm(1, rule, ϑ))
    @test only(q.rules).ϑ isa OwnParameter && only(q.rules).ϑ.d == ϑ.d &&
          only(q.rules).ϑ.d !== ϑ.d
    @test q.labels == [:rule :matrix; :matrix :matrix]
    @test isempty(parameterArrays(ϑ))
    # The element type the arrays bring: none undeclared, theirs declared.
    single = OwnRule(Float32.(R₀))
    @test eltype(Quadratic(m; rules = RuleTerm(1, single, OwnParameter(
        1, rand(Float32, m))))) === Float64
    @test eltype(Quadratic(m; rules = RuleTerm(1, single, OwnParameter(
        1, rand(Float32, m); declares = true)))) === Float32

    # The norm estimate: beside a quadratic on vectors like its arrays (an
    # array `like` of its device and element type), alone like the declared
    # arrays; alone without them it names the ways out.
    R = denseRule(rule, ϑ)
    err = try ruleNormBound(rule, ϑ) catch caught; caught end
    @test err isa ArgumentError &&
          occursin("parameterArrays", sprint(showerror, err))
    for estimate in (Quadratics._ruleNormBound(rule, ϑ, zeros(0)),
                     Quadratics._ruleNormBound(adapt(JLArray, rule),
                                               adapt(JLArray, ϑ),
                                               adapt(JLArray, zeros(0))),
                     ruleNormBound(rule, OwnParameter(ϑ.s, ϑ.d;
                                                      declares = true)))
        @test 0.5 * opnorm(R) <= estimate <= 1.1 * opnorm(R) * (1 + 1e-12)
    end
    @test normBound(q) >= opnorm(denseRuleA(q)) * (1 - 1e-12)

    # A norm bound of the rule's own is the one the operations take, and the
    # kit checks it as a bound.
    bounded = BoundedOwnRule(R₀, 1.0)
    qb = Quadratic(m + 2; b = ones(m + 2), D = ones(m + 2),
                   blockSizes = [m, 2], rules = RuleTerm(1, bounded, ϑ),
                   couplings = PointwiseCoupling(2, 1, [1, 2], [1, 2],
                                                 [0.3, 0.3]))
    @test Quadratics._rulesNormBound(qb) == ruleNormBound(bounded, ϑ)
    @test normBound(qb) >= opnorm(denseRuleA(qb)) * (1 - 1e-12)
    # The spectrum's bounds take the rule's bound on both sides of the
    # pointwise part's interval: Gershgorin's, the diagonal 1 with the
    # coupling's 0.3 in its rows.
    lower, upper = spectrumBounds(qb)
    extremes = extrema(eigvals(Hermitian(denseRuleA(qb))))
    slack = 1e-12 * normBound(qb)
    @test lower <= extremes[1] + slack && upper >= extremes[2] - slack
    @test -normBound(qb) - slack <= lower && upper <= normBound(qb) + slack
    @test upper - lower ≈ 2 * (Quadratics._rulesNormBound(qb) + 0.3)
    @test upper + lower ≈ 2
    # They are bounds with the rule's own bound, and scales with the
    # generic estimate.
    @test hasNormBound(qb) && !hasNormBound(q)
    @test solve(qb).x ≈ denseRuleA(qb) \ denseLinear(qb) rtol = 1e-10
    ϑ₂ = OwnParameter(-0.7, randn(rng, m))
    check(rule) = only(c for c in checkRule(rule, ϑ; ϑ₂).checks
                       if c.name === :normBound)
    @test check(bounded).passed && isfinite(check(bounded).threshold)
    @test !check(BoundedOwnRule(R₀, 0.1)).passed
    @test occursin("estimate", check(rule).detail)

    # Devices: a declared parameter on the host meets a part on the device
    # there; a quadratic whose only arrays are a declared parameter's lives
    # where they do.
    declared = OwnParameter(ϑ.s, ϑ.d; declares = true)
    mixed = @test_logs (:warn, r"different devices") match_mode = :any (
        Quadratic(m; D = adapt(JLArray, ones(m)),
                  rules = RuleTerm(1, adapt(JLArray, rule), declared)))
    @test only(mixed.rules).ϑ.d isa JLArray
    lone = Quadratic(m; rules = RuleTerm(1, adapt(JLArray, rule),
                                         adapt(JLArray, declared)))
    @test Quadratics._deviceArray(lone) isa JLArray
    @test solve(lone).x isa JLArray
    @test Array(solve(lone).x) ≈ zeros(m)
    @test Quadratics._deviceArray(Quadratic(m; rules = RuleTerm(1, rule,
                                                                ϑ))) ===
          nothing
end

# =============================================================================
# The operations
# =============================================================================

@testset "a parameter of its own: operations against dense references: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(801)
    for declares in (false, true)
        qc = ownQuadratic(rng, T; declares)
        q = B.to(qc)                            # adapt, rule and parameter
        term = only(q.rules)
        @test term.ϑ isa OwnParameter
        @test B.name == "CPU" || (term.ϑ.d isa B.array &&
                                  term.rule.R₀ isa B.array)
        A = denseRuleA(qc)
        n = qc.n
        x, Y = rnd(rng, T, n), rnd(rng, T, n, 3)
        @test Array(applyA(q, B.to(Y))) ≈ A * Y rtol = tolerance(T)
        value = real(denseHomogeneous(qc)[1][1, 1]) +
                2 * real(dot(denseLinear(qc), x)) - real(dot(x, A * x))
        magnitude = norm(A) * (1 + norm(x))^2
        @test agree(evaluate(q, B.to(x)), value, magnitude, T)
        @test agree(pair(q, B.to(x), B.to(Y)), value - real(tr(Y' * A * Y)),
                    magnitude * (1 + norm(Y))^2, T)
        Q = Array(homogeneousMatrix(q))
        @test Q[2:end, 2:end] ≈ -A rtol = tolerance(T)
        # The norm: an estimate of the rule's (a scale, not a bound) beside
        # the bounds of the other parts.
        @test opnorm(A) / 2 <= normBound(q) <= 10 * opnorm(A)
        @test 0.5 * opnorm(denseRule(term.rule, term.ϑ)) <=
              Quadratics._ruleNormBound(term.rule, term.ϑ, B.to(zeros(T, 0)))

        # Weighted sums: the parameters combine (combineParameters!), the
        # rule is shared; from a plan, in place, into one of the terms.
        q2 = Quadratic{T}(n; b = B.to(rnd(rng, T, n)),
                          blockSizes = q.layout.sizes,
                          rules = RuleTerm(1, term.rule, B.to(OwnParameter(
                              real(T)(-0.5), real(T).(randn(rng, 6));
                              declares))))
        q3 = B.to(Quadratic{T}(n; D = randn(rng, n),
                               blockSizes = q.layout.sizes))
        α = [0.7, -1.3, 2.0]
        s = weightedSum(α, [q, q2, q3])
        @test only(s.rules).rule === term.rule
        @test only(s.rules).ϑ isa OwnParameter
        expected = α[1] * A + α[2] * denseRuleA(q2) + α[3] * denseRuleA(q3)
        @test denseRuleA(s) ≈ expected rtol = tolerance(T)
        plan = sumPlan([q, q2, q3])
        dest = weightedSum(α, plan)
        weightedSum!(dest, [1.0, 1.0, 1.0], plan)
        @test denseRuleA(dest) ≈ A + denseRuleA(q2) + denseRuleA(q3) rtol =
            tolerance(T)
        into = copy(q2)
        weightedSum!(into, [2.0, 1.0], [into, q2])
        @test denseRuleA(into) ≈ 3 * denseRuleA(q2) rtol = tolerance(T)
        @test denseRuleA(scale(-2, q)) ≈ -2 * A rtol = tolerance(T)
        # Placement: the rule moves with its block.
        e = embed(q, reverse(q.layout.sizes), [3, 2, 1])
        @test only(e.rules).blocks == 3:3 && only(e.rules).ϑ isa OwnParameter
        permutation = vcat((collect(Quadratics.blockRange(qc.layout, k))
                            for k in [3, 2, 1])...)
        @test denseRuleA(e) ≈ A[permutation, permutation] rtol = tolerance(T)
        # Back to the host.
        @test denseRuleA(adapt(Array, q)) ≈ A rtol = tolerance(T)
    end
end

# =============================================================================
# The solvers
# =============================================================================

@testset "a parameter of its own: solves and definite checks: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(802)
    tolerance = real(T) <: Union{Float32, Float64} ? 1e-10 : 1e-14
    for factorization in (true, false), shift in (0.0, 8.0)
        qc = ownQuadratic(rng, T; m = 8, factorization, jacobi = true, shift)
        q = B.to(qc)
        A = denseRuleA(qc)
        values = real(T) <: Union{Float32, Float64} ?
                 real.(eigvals(Hermitian(A))) :
                 hermitianEigen(JuliaBackend(), A)[1]
        λmin = minimum(values)
        scale = max(abs(λmin), 1)

        # The direct solve: factored, exact with its counts; otherwise by
        # MINRES, without counts.
        r = solve(q)
        @test Array(r.x) ≈ A \ denseLinear(qc) rtol = 1e5 * eps(real(T))
        @test r.residual <= 10 * eps(real(T))
        if factorization
            @test r.negativeCount == count(<(0), values)
            @test r.status === (λmin < 0 ? :notConcave : :converged)
        else
            @test r.negativeCount === nothing && r.status === :converged
        end
        W = rnd(rng, T, qc.n, 2)
        @test Array(solve(q, B.to(W)).x) ≈ A \ W rtol = 1e5 * eps(real(T))

        # The minimum eigenvalue: by DirectEigen and the counts with a
        # factorization (refused without one, where the default check is
        # CertifiedDavidson), by the two Davidson methods.
        if factorization
            check = definiteCheck(q)
            @test abs(check.λ - λmin) <= 1e3 * eps(real(T)) * scale
            @test check.negativeCount == count(<(0), values)
            counts = definiteCheck(q; method = InertiaCount(T))
            @test counts.status === (λmin > 0 ? :definite : :notConcave)
        else
            @test_throws RuleUnsupportedError definiteCheck(
                q; method = DirectEigen(T))
            @test Quadratics._defaultEigenMethod(q) isa CertifiedDavidson
        end
        two = definiteCheck(q; method = TwoPathDavidson(T; tolerance))
        @test two.status === :converged
        @test abs(two.λ - λmin) <= 1e2 * tolerance * opnorm(A)
        si = definiteCheck(q; method = ShiftInvertDavidson(T; tolerance))
        @test si.status === :converged
        @test abs(si.λ - λmin) <= 1e2 * tolerance * opnorm(A)
        if factorization                      # a bracket certified by counts
            @test si.bracket[1] <= λmin + 1e3 * eps(real(T)) * scale
            @test si.bracket[2] >= λmin - 1e3 * eps(real(T)) * scale
        else
            @test si.bracket[1] == -Inf
        end

        # The iterative methods, with the rule's preconditioner on its rows.
        if shift > 0 && real(T) <: Float64
            λmin > 0 && @test Array(solve(q; method = ConjugateGradient(
                T; tolerance = 1e-12)).x) ≈ A \ denseLinear(qc) rtol = 1e-9
            lanczos = definiteCheck(q; method = PreconditionedLanczos(T))
            @test lanczos.status === :converged
            @test abs(lanczos.λ - λmin) <= 1e-9 * scale
        end
    end
end

# =============================================================================
# The conformance kit
# =============================================================================

@testset "a parameter of its own: the conformance kit passes: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(803)
    m = 7
    for factorization in (true, false), declares in (false, true)
        RealT = real(T)
        rule = B.to(OwnRule(randomHermitian(rng, T, m); factorization,
                            jacobi = true))
        ϑ = B.to(OwnParameter(RealT(1.3), RealT.(randn(rng, m)); declares))
        ϑ₂ = B.to(OwnParameter(RealT(-0.6), RealT.(randn(rng, m));
                               declares))
        # The device of an undeclared parameter, and the element type of a
        # complex rule with a real parameter, are the kit's to be told.
        report = checkRule(rule, ϑ; σ = 0.4, rng, ϑ₂, T,
                           like = declares ? nothing : B.to(zeros(T, 0)))
        @test report.passed
        report.passed || @info "OwnRule" factorization declares report
        names = Set(c.name for c in report.checks)
        @test issubset([:hermitian, :linear, :absorb, :preconditioner,
                        :normBound, :coupledProducts, :coupledSolve,
                        :coupledEigen, :shiftInvertEigen], names)
        @test factorization == issubset([:factorization, :inertia,
                                         :perturbedPivots, :coupledCounts],
                                        names)
        @test !occursin("skipped", only(c for c in report.checks
                                        if c.name === :linear).detail)
    end
end

# =============================================================================
# The Lagrangian
# =============================================================================

# Two families on the rule's block, against the same program written with
# the built-in rule (DenseRule with a DiagonalParameter): the local
# constraints qᵢ(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) − e₀ᵢ|xᵢ|², whose representative
# for r carries the parameter (0, r ∘ e₀), and the one constraint
# c₁ − xᴴR₀x, whose representative for r carries (r₁, 0). Each writes the
# parameter's weight through `setWeight!`, the one difference of the forms.
setWeight!(ϑ::OwnParameter, s) = (ϑ.s = s; ϑ)
setWeight!(ϑ::DiagonalParameter, s) = (ϑ.weight = s; ϑ)

struct LocalOwnUpdate{TC, TB, TE}
    c₀::TC
    b₀::TB
    e₀::TE
end
Adapt.@adapt_structure LocalOwnUpdate
function (u::LocalOwnUpdate)(R::Quadratic, r::AbstractVector)
    R.c = sum(r .* u.c₀)
    R.b .= r .* u.b₀
    ϑ = only(R.rules).ϑ
    setWeight!(ϑ, 0)
    ϑ.d .= r .* u.e₀
    return R
end

struct LocalOwnErrors{TC, TB, TE}
    c₀::TC
    b₀::TB
    e₀::TE
end
Adapt.@adapt_structure LocalOwnErrors
function (e::LocalOwnErrors)(E::AbstractMatrix, x::AbstractVector,
                             Y::AbstractMatrix)
    view(E, :, 1) .= e.c₀ .+ 2 .* real.(conj.(e.b₀) .* x) .-
                     e.e₀ .* abs2.(x)
    view(E, :, 2:size(E, 2)) .= .-e.e₀ .* abs2.(Y)
    return E
end

struct OperatorUpdate{RealT}
    c₁::RealT
end
function (u::OperatorUpdate)(R::Quadratic, r::AbstractVector)
    R.c = sum(r) * u.c₁
    ϑ = only(R.rules).ϑ
    setWeight!(ϑ, sum(r))
    fill!(ϑ.d, 0)
    return R
end

struct OperatorErrors{RealT, TM}
    c₁::RealT
    R₀::TM
end
Adapt.@adapt_structure OperatorErrors
function (e::OperatorErrors)(E::AbstractMatrix, x::AbstractVector,
                             Y::AbstractMatrix)
    X = similar(Y, size(Y, 1), 1 + size(Y, 2))
    view(X, :, 1) .= x
    view(X, :, 2:size(X, 2)) .= Y
    energies = real.(sum(conj.(X) .* multiply(e.R₀, X); dims = 1))
    view(E, 1:1, 1:1) .= e.c₁ .- view(energies, :, 1:1)
    view(E, 1:1, 2:size(E, 2)) .= .-view(energies, :, 2:size(X, 2))
    return E
end

struct OwnCombine end
function (::OwnCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                        Q::Quadratic)
    T.c = λ * R.c + ν * Q.c
    T.b === nothing || (T.b .= λ .* R.b .+ ν .* Q.b)
    combineParameters!(only(T.rules).ϑ, [λ, ν],
                       [only(R.rules).ϑ, only(Q.rules).ϑ])
    return T
end

# The program on blocks (m, n₂) in the rule's form (`own`) or the built-in
# one, with the same draws: the objective (a positive diagonal, a linear
# part, a coupling of block 2 to the rule's block, the group −|sᴴx + β|²,
# and the rule term), the two families on block 1, the binary family on
# block 2; at the multipliers given, with one wall source. On the device of
# `to`: the families' representatives hold only a constant (and a linear
# part) beside the rule term, so their parameters declare their arrays.
function ownLagrangian(seed, T, to; own)
    rng = Xoshiro(seed)
    RealT = real(T)
    m, n₂ = 6, 4
    n = m + n₂
    R₀ = randomHermitian(rng, T, m) ./ 2
    rule = own ? OwnRule(R₀; factorization = true, jacobi = true) :
                 DenseRule(R₀)
    parameter(s, d; declares = false) =
        own ? OwnParameter(RealT(s), RealT.(d); declares) :
              DiagonalParameter(RealT(s), RealT.(d))
    objective = Quadratic{T}(n; c = RealT(randn(rng)), b = rnd(rng, T, n),
                             D = RealT.(3 .+ rand(rng, n)),
                             couplings = PointwiseCoupling(
                                 2, 1, 1:4, 1:4, 0.3 .* rnd(rng, T, 4)),
                             lowRank = LowRank(0.3 .* rnd(rng, T, n),
                                               T(0.4)),
                             blockSizes = [m, n₂],
                             rules = RuleTerm(1, rule, parameter(
                                 0.2, 0.1 .* randn(rng, m))))
    c₀, b₀, e₀ = RealT.(randn(rng, m)), rnd(rng, T, m),
                 RealT.(0.5 .+ rand(rng, m))
    r = RealT.(0.5 .+ rand(rng, m))
    local₀ = Quadratic{T}(m; c = sum(r .* c₀), b = r .* b₀,
                          rules = RuleTerm(1, rule, parameter(
                              0, r .* e₀; declares = true)))
    localFamily = ConstraintFamily(local₀, LocalOwnUpdate(c₀, b₀, e₀),
                                   OwnCombine(), LocalOwnErrors(c₀, b₀, e₀);
                                   count = m, label = :equality, into = [1])
    c₁ = RealT(1.5)
    operator₀ = Quadratic{T}(m; c = c₁, rules = RuleTerm(1, rule, parameter(
        1, zeros(m); declares = true)))
    operatorFamily = ConstraintFamily(operator₀, OperatorUpdate(c₁),
                                      OwnCombine(), OperatorErrors(c₁, R₀);
                                      count = 1, label = :inequality,
                                      into = [1])
    families = [localFamily, operatorFamily,
                binaryFamily(T, n₂; weights = 0.5 .+ rand(rng, n₂),
                             into = [2])]
    L = Lagrangian(to(objective), families; multipliers = [0.3, 0.2, 0.5],
                   wallCapacity = 1)
    addWallSource!(L, to(rnd(rng, T, n)); μ = RealT(0.2))
    return L
end

@testset "a parameter of its own: in a Lagrangian, as the built-in rule: \
          $(B.name), $T" for B in BACKENDS, T in B.eltypes
    own, builtin = (ownLagrangian(804, T, B.to; own = form)
                    for form in (true, false))
    @test only(quadratic(own, 1).rules).ϑ isa OwnParameter
    @test B.name == "CPU" ||
          only(own.representatives[1].rules).ϑ.d isa B.array
    c, cᵇ = solved!(own, 1), solved!(builtin, 1)
    @test c.status === cᵇ.status === :converged
    tolerance = 1e4 * eps(real(T))
    for name in (:rawDual, :energy, :gap, :pointErrors)
        a, b = getfield(c, name), getfield(cᵇ, name)
        @test abs(a - b) <= tolerance * max(1, abs(b))
    end
    (x, Ŷ), (xᵇ, Ŷᵇ) = moments(own, 1), moments(builtin, 1)
    @test norm(Array(x) - Array(xᵇ)) <= tolerance * norm(Array(xᵇ))
    @test norm(Array(Ŷ) - Array(Ŷᵇ)) <= tolerance * norm(Array(Ŷᵇ))
    A, Aᵇ = denseRuleA(quadratic(own, 1)), denseRuleA(quadratic(builtin, 1))
    @test norm(A - Aᵇ) <= tolerance * norm(Aᵇ)
    k = length(multipliers(own, 1))
    g, gᵇ = gradient!(zeros(real(T), k), own, 1),
            gradient!(zeros(real(T), k), builtin, 1)
    @test norm(g - gᵇ) <= tolerance * max(1, norm(gᵇ))
    H, Hᵇ = columnsHessian(own, 1), columnsHessian(builtin, 1)
    @test norm(H - Hᵇ) <= tolerance * norm(Hᵇ)
    # The definite checks label the slot as the built-in rule's do.
    for method in (DirectEigen(T), TwoPathDavidson(; tolerance = 1e-10))
        definiteCheck!(own, 1; method)
        definiteCheck!(builtin, 1; method)
        @test definiteness(own, 1) === definiteness(builtin, 1)
    end
end
