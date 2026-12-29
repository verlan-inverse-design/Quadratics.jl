# The conformance kit (developer notes §11): the checks every new rule runs
# first, against references built from its own products. The type
# (RuleReport) is in src/types/.

"""
    checkRule(rule, ϑ; σ = 0, T = nothing, rng = Xoshiro(0), tolerance,
              denseLimit = 300, ϑ₂ = nothing, like = nothing) -> RuleReport

Check a rule at the parameter `ϑ` (and the shift σ where a method takes
one) against references built from its own products, and return a
[`RuleReport`](@ref): every check with its measured value and threshold
(relative errors, by default `tolerance = 1e4·ε` of the rule's element
type). Run it on every new rule, on the device it will run on, before using
the rule in a quadratic; a new variation passes it as changes pass the
bit-identity harness (developer notes §11). The checks:

- `:hermitian`: ⟨X, R(ϑ)Y⟩ = ⟨R(ϑ)X, Y⟩ for random blocks, relative to
  ‖R‖‖X‖‖Y‖ (‖R‖ from [`ruleNormBound`](@ref)).
- `:linear`: R(αϑ + βϑ₂) = αR(ϑ) + βR(ϑ₂), the property weighted sums rely
  on ([`combineParameters!`](@ref)), with ϑ₂ a random parameter of the kind
  of ϑ (built in for the built-in parameters; give `ϑ₂` for another kind, or
  the check is skipped).
- `:absorb`: for each pair of ports (j, l) the parameter absorbs
  ([`absorbsPorts`](@ref)), [`absorb!`](@ref) adds Lⱼᴴ Diagonal(v) Lₗ (and
  its adjoint): the closure the eliminations rely on.
- `:ports` (a [`PortRule`](@ref)): each port's adjoint,
  ⟨LⱼX, Y⟩ = ⟨X, LⱼᴴY⟩.
- `:preconditioner`: [`rulePreconditioner`](@ref) at (ϑ, σ) is Hermitian,
  positive definite (the smallest Re⟨x, M⁻¹x⟩/(‖x‖‖M⁻¹x‖) over random x, which
  must be positive), and a fixed linear map (linear, and the same twice).
- `:normBound`: [`ruleNormBound`](@ref) at least ‖R(ϑ)‖₂ (dense when
  m ≤ `denseLimit`, else estimated), unless it is itself an estimate.
- `:witnesses` (with [`ruleWitnesses`](@ref)): an m × k block of finite
  vectors, k at most the count asked for, the best Rayleigh quotient against
  λ_min(R) in the detail.
- `:factorization`, `:inertia`, `:perturbedPivots` (with
  [`hasRuleFactorization`](@ref)): the residual of its solves, its inertia
  against the dense count of R(ϑ) − σ (m ≤ `denseLimit`), and no perturbed
  pivots (a count from perturbed pivots certifies nothing).
- `:coupledSolve`, `:coupledCounts`, `:coupledEigen` (m ≤ `denseLimit`): the
  rule in a small coupled quadratic, an auxiliary block coupled to it on
  every port its parameter absorbs, with a factor group across both, solved
  by the direct methods (the elimination into ϑ_eff, the border and B), with
  the rule's factorization and with it withheld (MINRES), and its minimal
  eigenvalue by [`TwoPathDavidson`](@ref) (and the counts at shifts across
  the spectrum, with a factorization), against the dense quadratic.
- `:shiftInvertEigen` (m ≤ `denseLimit`): its minimal eigenvalue by
  [`ShiftInvertDavidson`](@ref), whose solves eliminate into the rule's
  reduced parameter and take MINRES with the rule's preconditioner there
  (and with a factorization, exact solves and a bracket that must hold the
  dense λ_min).
- `:realifiedHermitian`, `:realifiedProducts`, `:realifiedLinear`,
  `:realifiedNormBound` (a complex rule): the rule as a complex block of a
  mixed quadratic takes it, realified (real-linear on 2m interleaved rows),
  at an [`ImproperParameter`](@ref) with a random symmetric improper part K
  on the port pairs ϑ absorbs (or `ϑ`'s own, given as one): symmetric for
  the real inner product, its products against the dense realification of
  R(ϑ)x + Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘ conj(Lₗx)) from the rule's dense products and
  ports (m ≤ `denseLimit`), linear in (ϑ, K), and its norm bound.
- `:improperPreconditioner` (with [`hasImproperPreconditioner`](@ref)): the
  preconditioner at the improper parameter, symmetric, positive definite and
  a fixed linear map on realified vectors, and not the package's identity
  where the rule's own preconditioner is not (a method for the rule's own
  parameter alone, which the trait misreports).
- `:improperFactorization`, `:improperInertia`, `:improperPerturbedPivots`
  (with [`hasImproperFactorization`](@ref)): the factorization at the
  improper parameter: the residual of its solves, its inertia in real
  dimensions against the dense count, and no perturbed pivots.
- `:mixedProducts`, `:mixedSolve`, `:mixedCounts`, `:mixedEigen`,
  `:mixedShiftInvert` (a complex rule, m ≤ `denseLimit`): the rule at the
  improper parameter on the complex block of a mixed quadratic, beside a
  real block coupled to it on every port ϑ absorbs (whose eliminations make
  the reduced parameter improper), with a complex factor group across both,
  against its dense form (the complex form's realification restricted to
  the real coordinates, the improper part added): its products, the direct
  solve (factored where the rule factors improper parameters, and by
  MINRES), the counts at shifts across the spectrum (with an improper
  factorization), and the minimal eigenvalue by TwoPathDavidson and by
  ShiftInvertDavidson.

The checks run on the device of `like`, an array there, by default that of
the parameter's arrays ([`parameterArrays`](@ref)), and on the host for a
parameter that declares none. `T` is the element type of the checks and the
coupled quadratic (by default promoted from the rule's, the parameter's and
`like`'s); give it for a complex rule with a real parameter. The kit converts
the built-in parameters to T, as a quadratic converts its rule terms' (a
Float64 parameter of a rule in a wider type is checked in that type); a
parameter of
another kind is checked as it is, so one that rounds to a coarser type than
T fails `:linear` and `:absorb`, as it would lose those digits in the
solves.
"""
function checkRule(rule::RulePart, ϑ; σ::Real = 0, T = nothing,
                   rng::AbstractRNG = Xoshiro(0), tolerance = nothing,
                   denseLimit::Integer = 300, ϑ₂ = nothing,
                   like = nothing)::RuleReport
    # An improper parameter: its improper part is the mixed checks' (else a
    # random one), its proper part the parameter of the rest.
    K = nothing
    if ϑ isa ImproperParameter
        isempty(ϑ.K) || (K = ϑ.K)
        ϑ = ϑ.proper
    end
    # The device: `like`'s, or the parameter's, or the host.
    like = something(like, _parameterArray(ϑ), Some(nothing))
    T = something(T, float(promote_type(_ruleEltype(rule),
                                        _parameterEltype(ϑ),
                                        like === nothing ? Bool :
                                                           eltype(like))))
    like = something(like, Vector{T}())
    RealT = real(T)
    tolerance = something(tolerance, 1e4 * eps(RealT))
    ϑ = _parameterAs(T, ϑ, like)
    ϑ₂ === nothing || (ϑ₂ = _parameterAs(T, ϑ₂, like))
    # The norm estimates of a parameter of one's own take the device and T.
    probe = similar(like, T, 0)
    m = parameterSize(ϑ)
    checks = NamedTuple{(:name, :value, :threshold, :passed, :detail),
                        Tuple{Symbol, Float64, Float64, Bool, String}}[]
    record(name, value, threshold, detail = "") =
        push!(checks, (name = name, value = Float64(value),
                       threshold = Float64(threshold),
                       passed = isfinite(value) && value <= threshold,
                       detail = detail))
    # A check that throws is a failed check, with the error as its detail.
    guarded(name, threshold, check) =
        try
            check()
        catch err
            record(name, Inf, threshold, "threw: " * sprint(showerror, err))
        end
    apply(parameter, X) = _applied(applyRule!, similar(X), rule, parameter, X)
    random(k) = _randomBlock(rng, like, T, m, k)
    bound = RealT(_ruleNormBound(rule, ϑ, probe))
    dense = m <= denseLimit ? _denseOperator(X -> apply(ϑ, X), like, T, m) :
                              nothing
    normR = dense === nothing ? bound :
            RealT(_denseNorm(Hermitian((dense + dense') / 2)))
    scale = max(normR, floatmin(RealT))

    # The products: Hermitian, linear in ϑ, closed under the updates.
    X, Y = random(3), random(3)
    record(:hermitian,
           abs(sum(conj.(X) .* apply(ϑ, Y)) - sum(conj.(apply(ϑ, X)) .* Y)) /
           (scale * norm(X) * norm(Y)), tolerance)
    ϑ₂ = something(ϑ₂, _randomParameterLike(ϑ, rng), Some(nothing))
    if ϑ₂ === nothing
        record(:linear, 0, tolerance,
               "skipped: give ϑ₂, a second parameter of this kind")
    else
        α, β = RealT(0.7), RealT(-1.3)
        combined = combineParameters!(copy(ϑ), [α, β], [ϑ, ϑ₂])
        expected = α .* apply(ϑ, X) .+ β .* apply(ϑ₂, X)
        record(:linear, norm(apply(combined, X) .- expected) /
                        (max(normR, RealT(_ruleNormBound(rule, ϑ₂, probe))) *
                         norm(X) * (abs(α) + abs(β))), tolerance)
    end
    r = portCount(rule)
    absorbed = [(j, l) for j in 1:r for l in j:r
                if absorbsPorts(ϑ, Tuple(unique([j, l])))]
    worst = zero(RealT)
    for (j, l) in absorbed
        v = j == l ? real.(_randomBlock(rng, like, RealT, m, 1)) :
                     _randomBlock(rng, like, T, m, 1)
        v = vec(v)
        updated = absorb!(copy(ϑ), j, l, v)
        Lj = X -> _portProduct(rule, j, X, false)
        Ll = X -> _portProduct(rule, l, X, false)
        Lᴴ = (k, X) -> _portProduct(rule, k, X, true)
        expected = apply(ϑ, X) .+ Lᴴ(j, v .* Ll(X))
        j == l || (expected .+= Lᴴ(l, conj.(v) .* Lj(X)))
        worst = max(worst, norm(apply(updated, X) .- expected) /
                           ((scale + _maxAbs(v)) * norm(X)))
    end
    record(:absorb, worst, tolerance,
           "port pairs " * join(string.(absorbed), ", "))
    if r > 1
        worst = zero(RealT)
        for j in 2:r
            LX = _portProduct(rule, j, X, false)
            LᴴY = _portProduct(rule, j, Y, true)
            normL = RealT(_portNorm(rule, ϑ, j, probe))
            worst = max(worst, abs(sum(conj.(LX) .* Y) -
                                   sum(conj.(X) .* LᴴY)) /
                               (max(normL, floatmin(RealT)) * norm(X) *
                                norm(Y)))
        end
        record(:ports, worst, tolerance)
    end

    # The preconditioner: Hermitian, positive definite, a fixed linear map.
    M = rulePreconditioner(rule, ϑ, σ)
    precondition(Z) = (out = similar(Z); ldiv!(out, M, Z); out)
    P = random(8)
    MP = precondition(P)
    positivity = minimum(real.(_columnDots(P, MP)) ./
                         (_columnNorms(P) .* _columnNorms(MP)))
    record(:preconditioner, positivity > 0 ? zero(RealT) : RealT(Inf), 0,
           "smallest Re⟨x, M⁻¹x⟩/(‖x‖‖M⁻¹x‖) = $(positivity)")
    hermitian = abs(sum(conj.(X) .* precondition(Y)) -
                    sum(conj.(precondition(X)) .* Y)) /
                (norm(precondition(X)) * norm(Y) + norm(X) *
                 norm(precondition(Y)))
    record(:preconditionerHermitian, hermitian, tolerance)
    linear = norm(precondition(X .+ 2 .* Y) .- precondition(X) .-
                  2 .* precondition(Y)) / (3 * norm(precondition(X)) +
                                           3 * norm(precondition(Y)))
    record(:preconditionerLinear, linear, tolerance)
    record(:preconditionerFixed, norm(precondition(X) .- precondition(X)) /
                                 norm(precondition(X)), 0)

    # The norm bound.
    if dense !== nothing
        estimated = rule isa OperatorRule ?
                    operatorNormBound(rule) === nothing :
                    rule isa PortRule ? any(j -> portNormBound(rule, j) ===
                                                 nothing, 2:r) :
                    _genericNormBound(rule, ϑ)
        record(:normBound, normR > bound * (1 + 10 * eps(RealT)) ?
                           (normR - bound) / normR : zero(RealT),
               estimated ? RealT(Inf) : tolerance,
               estimated ? "an estimate (the rule gives no bounds)" : "")
    end

    # The witnesses: an m × k block of finite vectors, k ≤ the count asked
    # for; the detail compares the best Rayleigh quotient with λ_min(R).
    W = ruleWitnesses(rule, ϑ, 2)
    if W !== nothing
        Wh = Array(W)
        good = size(Wh, 1) == m && size(Wh, 2) <= 2 && all(isfinite, Wh)
        detail = ""
        if good && size(Wh, 2) > 0 && dense !== nothing
            quotients = [real(dot(w, Hermitian((dense + dense') / 2) * w)) /
                         real(dot(w, w)) for w in eachcol(Wh)]
            detail = "best Rayleigh quotient $(minimum(quotients)), λ_min " *
                     "$(_denseLeast(Hermitian((dense + dense') / 2)))"
        end
        record(:witnesses, good ? 0 : Inf, 0, detail)
    end

    # The factorization: residual, inertia, perturbed pivots.
    if hasRuleFactorization(rule)
        F = ruleFactorization(rule, ϑ, σ)
        Z = similar(X)
        ldiv!(Z, F, X)
        residual = norm(apply(ϑ, Z) .- σ .* Z .- X) /
                   (scale * norm(Z) + norm(X))
        record(:factorization, residual, tolerance)
        if dense !== nothing
            shifted = (dense + dense') / 2 - σ * I
            reference = hermitianInertia(shifted)
            record(:inertia, ruleInertia(F) == reference ? 0 : Inf, 0,
                   "the factorization's $(ruleInertia(F)), the dense " *
                   "count's $reference")
        end
        record(:perturbedPivots, perturbedPivots(F), 0)
    end

    # The rule in a coupled quadratic, against the dense quadratic.
    dense === nothing ||
        _checkCoupled!(record, guarded, rule, ϑ, T, dense, rng, tolerance,
                       like)
    # A complex rule on mixed layouts: realified at an improper parameter,
    # and on the complex block of a mixed quadratic.
    T <: Complex &&
        _checkRealified!(record, guarded, rule, ϑ, K, ϑ₂, T, dense, σ, rng,
                         tolerance, like, scale)
    return RuleReport(checks, all(check -> check.passed, checks))
end

function Base.show(io::IO, report::RuleReport)::Nothing
    println(io, "RuleReport: ", report.passed ? "passed" : "FAILED")
    for check in report.checks
        println(io, "  ", rpad(string(check.name), 24),
                rpad(check.passed ? "ok" : "FAIL", 6),
                rpad(string(round(check.value; sigdigits = 3)), 12), "≤ ",
                rpad(string(round(check.threshold; sigdigits = 3)), 10),
                check.detail)
    end
    return nothing
end

# =============================================================================
# Helpers
# =============================================================================

# The coupled checks: a quadratic of the rule's block and an auxiliary block
# of the same size coupled entrywise on every port the parameter absorbs (a
# separate auxiliary coordinate per port, all at the same pixel, so that the
# eliminations exercise every port pair), a diagonal, and a factor group
# across both blocks; solved and counted against its dense form.
function _checkCoupled!(record, guarded, rule::RulePart, ϑ, ::Type{T}, dense,
                        rng, tolerance, like)::Nothing where {T}
    RealT = real(T)
    m = parameterSize(ϑ)
    r = portCount(rule)
    ports = [j for j in 1:r if absorbsPorts(ϑ, (j,))]
    scale = max(RealT(_denseNorm(Hermitian((dense + dense') / 2))),
                one(RealT))
    k = length(ports)
    n = m + k * m
    # Block 1 is the rule; block 2 the auxiliaries, its g-th run of m coupled
    # to the rule's port ports[g] at pixel i: the term conj((Lⱼx)ᵢ) ξᵢ yᵢ.
    ξs = [(scale / 2) .* _hostRandom(rng, T, m) for _ in ports]
    couplings = [PointwiseCoupling(1, 2, 1:m, (g - 1) * m .+ (1:m),
                                   _onDeviceOf(like, ξs[g]); ports = (port, 1))
                 for (g, port) in enumerate(ports)]
    D = vcat(zeros(RealT, m), RealT(scale) .* (2 .+ rand(rng, RealT, k * m)))
    U = _hostRandom(rng, T, n, 2)
    β = _hostRandom(rng, T, 2)
    C = Matrix{T}([1 0; 0 -1] .* scale / n)
    b = _hostRandom(rng, T, n)
    build(route) = Quadratic{T}(n; b = _onDeviceOf(like, b),
                                D = _onDeviceOf(like, D),
                                lowRank = LowRank(_onDeviceOf(like, U),
                                                  _onDeviceOf(like, β),
                                                  _onDeviceOf(like, C)),
                                couplings, blockSizes = [m, k * m],
                                rules = RuleTerm(1, route, ϑ),
                                completeSquares = false)
    q = build(rule)
    withheld = build(_WithoutFactorization(rule))
    # The dense quadratic: the rule's dense matrix, its dense ports, the
    # couplings as the columns Lⱼᴴeᵢξᵢ (rule rows) and their mirrors.
    A = zeros(T, n, n)
    A[1:m, 1:m] .= (dense + dense') / 2
    for i in 1:n
        A[i, i] += D[i]
    end
    A .+= U * C * U'
    for (g, port) in enumerate(ports)
        L = port == 1 ? Matrix{T}(I, m, m) :
            _denseOperator(X -> _portProduct(rule, port, X, false), like, T, m)
        for i in 1:m
            column = conj.(L[i, :]) .* ξs[g][i]
            A[1:m, m + (g - 1) * m + i] .+= column
            A[m + (g - 1) * m + i, 1:m] .+= conj.(column)
        end
    end
    product = Array(applyA(q, _identityOn(like, T, n)))
    record(:coupledProducts, norm(product - A) / norm(A), tolerance,
           "the quadratic's products against its dense form")
    reference = A \ (b .- U * (C * β))
    values = sort(real.(eigvals(Hermitian(ComplexF64.(A)))))
    condition = _denseCondition(A)
    guarded(:coupledSolve, tolerance * condition, () -> begin
        worst = zero(RealT)
        for route in (hasRuleFactorization(rule) ? (q, withheld) :
                                                   (withheld,))
            x = Array(solve(route).x)
            worst = max(worst, norm(x - reference) / norm(reference))
        end
        record(:coupledSolve, worst, tolerance * condition,
               "the direct solve" * (hasRuleFactorization(rule) ?
                                     " (factored and by MINRES)" :
                                     " (by MINRES)") *
               " against the dense one; threshold scaled by cond(A)")
    end)
    hasRuleFactorization(rule) && guarded(:coupledCounts, 0, () -> begin
        systems = _ShiftedSystems(q, DirectEigen(T), Workspace())
        spread = maximum(abs, values) + 1
        shifts = vcat(values[1] - spread,
                      (values[1:end-1] .+ values[2:end]) ./ 2)
        wrong = count(σ -> _countBelow(systems, RealT(σ)).value !=
                           count(<(σ), values), shifts)
        record(:coupledCounts, wrong, 0,
               "shifts with a count other than the dense one, of " *
               "$(length(shifts))")
    end)
    eigen = _eigenCheckTolerances(RealT)
    guarded(:coupledEigen, eigen.threshold, () -> begin
        check = definiteCheck(withheld; method = TwoPathDavidson(
            T; tolerance = eigen.tolerance))
        record(:coupledEigen, abs(check.λ - values[1]) /
                              max(abs(values[1]), scale), eigen.threshold,
               "TwoPathDavidson against the dense λ_min")
    end)
    # Shift-and-invert Davidson: the elimination with MINRES on the rule
    # block at its reduced parameter (the rule's preconditioner there, the
    # border and the coupled solve at shifts below λ_min), and with a
    # factorization exact, its bracket certified by counts.
    guarded(:shiftInvertEigen, eigen.threshold, () -> begin
        method = ShiftInvertDavidson(T; tolerance = eigen.tolerance)
        worst = zero(RealT)
        detail = "ShiftInvertDavidson against the dense λ_min"
        for route in (hasRuleFactorization(rule) ? (withheld, q) :
                                                   (withheld,))
            check = definiteCheck(route; method)
            worst = max(worst, abs(check.λ - values[1]) /
                               max(abs(values[1]), scale))
            lower, upper = check.bracket
            # A counted bracket must hold λ_min, to the rounding of the
            # counts, of the Rayleigh quotient at its upper end and of the
            # dense reference (in Float64).
            slack = 1e3 * max(eps(RealT), eps(Float64)) * scale
            isfinite(lower) &&
                !(lower <= values[1] + slack && upper >= values[1] - slack) &&
                (worst = RealT(Inf);
                 detail *= "; the counted bracket misses it")
        end
        record(:shiftInvertEigen, worst, eigen.threshold,
               detail * (hasRuleFactorization(rule) ?
                         " (by MINRES and factored)" : " (by MINRES)"))
    end)
    return nothing
end

# The checks of a complex rule on mixed layouts: the rule as a complex block
# of a mixed quadratic's realification takes it (`_RealifiedRule`), at an
# improper parameter, against the dense realified operator built from the
# rule's own products and ports; its preconditioner there with
# `hasImproperPreconditioner`, and its factorization with
# `hasImproperFactorization`; and the rule on the complex block
# of a mixed quadratic (`_checkMixedCoupled!`). K is the improper part, a
# random one on the port pairs ϑ absorbs when nothing.
function _checkRealified!(record, guarded, rule::RulePart, ϑ, K, ϑ₂,
                          ::Type{T}, dense, σ, rng, tolerance, like,
                          scale)::Nothing where {T}
    RealT = real(T)
    m = parameterSize(ϑ)
    r = portCount(rule)
    probe = similar(like, T, 0)
    realLike = similar(like, RealT, 0)
    absorbed = [(j, l) for j in 1:r for l in j:r
                if absorbsPorts(ϑ, Tuple(unique([j, l])))]
    ports² = one(RealT) + sum(j -> RealT(_portNorm(rule, ϑ, j, probe))^2,
                              2:r; init = zero(RealT))
    magnitude = scale / (2 * ports²)
    K === nothing &&
        (K = _randomImproper(rng, like, RealT, m, r, absorbed, magnitude))
    ρ = _RealifiedRule(rule)
    improper = ImproperParameter(ϑ, K)
    apply(parameter, X) = _applied(applyRule!, similar(X), ρ, parameter, X)
    random(k) = _randomBlock(rng, realLike, RealT, 2m, k)
    bound = RealT(_ruleNormBound(ρ, improper, realLike))
    X, Y = random(3), random(3)
    record(:realifiedHermitian,
           abs(sum(X .* apply(improper, Y)) - sum(apply(improper, X) .* Y)) /
           (bound * norm(X) * norm(Y)), tolerance)
    if ϑ₂ === nothing
        record(:realifiedLinear, 0, tolerance,
               "skipped: give ϑ₂, a second parameter of this kind")
    else
        improper₂ = ImproperParameter(ϑ₂, _randomImproper(
            rng, like, RealT, m, r, absorbed, magnitude))
        α, β = RealT(0.7), RealT(-1.3)
        combined = combineParameters!(copy(improper), [α, β],
                                      [improper, improper₂])
        expected = α .* apply(improper, X) .+ β .* apply(improper₂, X)
        bound₂ = RealT(_ruleNormBound(ρ, improper₂, realLike))
        record(:realifiedLinear, norm(apply(combined, X) .- expected) /
                                 (max(bound, bound₂) * norm(X) *
                                  (abs(α) + abs(β))), tolerance)
    end
    # The dense realified operator: R(ϑ) and the improper part's matrix B,
    # x ↦ Bx̄ = Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘ conj(Lₗx)), from the dense ports.
    if dense !== nothing
        Ls = [_denseOperator(X -> _portProduct(rule, j, X, false), like, T,
                             m) for j in 1:r]
        Kh = Array(K)
        B = zeros(T, m, m)
        for j in 1:r, l in 1:r
            B .+= Ls[j]' * Diagonal(conj.(Kh[:, j, l])) * conj.(Ls[l])
        end
        reference = _realifiedDense(dense, B)
        realified = _denseOperator(X -> apply(improper, X), realLike, RealT,
                                   2m)
        record(:realifiedProducts,
               norm(realified - reference) / norm(reference), tolerance,
               "against R(ϑ)x + Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘ conj(Lₗx)), dense")
        symmetric = Symmetric((reference + reference') / 2)
        normR̃ = RealT(_denseNorm(symmetric))
        estimated = !_ruleBounded(rule, improper)
        record(:realifiedNormBound, normR̃ > bound * (1 + 10 * eps(RealT)) ?
                                    (normR̃ - bound) / normR̃ : zero(RealT),
               estimated ? RealT(Inf) : tolerance,
               estimated ? "an estimate (the rule gives no bounds)" : "")
    end
    if hasImproperPreconditioner(rule)
        M = rulePreconditioner(ρ, improper, σ)
        precondition(Z) = (out = similar(Z); ldiv!(out, M, Z); out)
        P = random(8)
        MP = precondition(P)
        positivity = minimum(_columnDots(P, MP) ./
                             (_columnNorms(P) .* _columnNorms(MP)))
        MX, MY = precondition(X), precondition(Y)
        symmetry = abs(sum(X .* MY) - sum(MX .* Y)) /
                   (norm(MX) * norm(Y) + norm(X) * norm(MY))
        linearity = norm(precondition(X .+ 2 .* Y) .- MX .- 2 .* MY) /
                    (3 * norm(MX) + 3 * norm(MY))
        fixed = norm(precondition(X) .- MX) / norm(MX)
        # A method for the rule's own parameter alone leaves an improper one
        # to the package's fallback, the identity, where the rule's own
        # preconditioner is not: the trait claims what the rule lacks.
        fellBack = M.inner isa _IdentityPreconditioner &&
                   !(rulePreconditioner(rule, ϑ, σ) isa
                     _IdentityPreconditioner)
        record(:improperPreconditioner,
               positivity > 0 && fixed == 0 && !fellBack ?
                   max(symmetry, linearity) : RealT(Inf), tolerance,
               (fellBack ? "the identity at the improper parameter, where " *
                           "the rule's own is not: no method for an " *
                           "ImproperParameter; " : "") *
               "smallest ⟨x, M⁻¹x⟩/(‖x‖‖M⁻¹x‖) = $(positivity); " *
               "symmetry $(symmetry), linearity $(linearity), the same " *
               "twice to $(fixed)")
    end
    if hasImproperFactorization(rule)
        F = ruleFactorization(ρ, improper, σ)
        Z = similar(X)
        ldiv!(Z, F, X)
        record(:improperFactorization,
               norm(apply(improper, Z) .- σ .* Z .- X) /
               (bound * norm(Z) + norm(X)), tolerance)
        if dense !== nothing
            counts = hermitianInertia(Matrix(symmetric) - σ * I)
            record(:improperInertia, ruleInertia(F) == counts ? 0 : Inf, 0,
                   "the factorization's $(ruleInertia(F)), the dense " *
                   "count's $counts (real dimensions)")
        end
        record(:improperPerturbedPivots, perturbedPivots(F), 0)
    end
    dense === nothing ||
        _checkMixedCoupled!(record, guarded, rule, ϑ, K, T, dense, Ls, B,
                            rng, tolerance, like)
    return nothing
end

# The mixed checks: the rule on the complex block of a mixed quadratic (m
# coordinates, at the improper parameter (ϑ, K)) beside a real block of
# auxiliary coordinates, one per pixel and port that ϑ absorbs, coupled to
# the rule's port at their pixel (their eliminations leave the reduced
# parameter improper), with a diagonal and a complex factor group across
# both blocks; against its dense form, the complex form's realification
# restricted to the real coordinates, with the improper part B (from the
# dense ports `Ls`) on the rule's rows.
function _checkMixedCoupled!(record, guarded, rule::RulePart, ϑ, K,
                             ::Type{T}, dense, Ls, B, rng, tolerance,
                             like)::Nothing where {T}
    RealT = real(T)
    m = parameterSize(ϑ)
    r = portCount(rule)
    ports = [j for j in 1:r if absorbsPorts(ϑ, (j,))]
    scale = max(RealT(_denseNorm(Hermitian((dense + dense') / 2))),
                one(RealT))
    k = length(ports)
    auxiliary = max(k, 1) * m
    nc, n = m + auxiliary, 2m + auxiliary          # coordinates, rows
    realLike = similar(like, RealT, 0)
    ξs = [(scale / 2) .* _hostRandom(rng, T, m) for _ in ports]
    couplings = k == 0 ? nothing :
        [PointwiseCoupling(1, 2, 1:m, (g - 1) * m .+ (1:m),
                           _onDeviceOf(like, ξs[g]); ports = (port, 1))
         for (g, port) in enumerate(ports)]
    D = vcat(zeros(RealT, m),
             RealT(scale) .* (2 .+ rand(rng, RealT, auxiliary)))
    U = _hostRandom(rng, T, nc, 2)
    β = _hostRandom(rng, T, 2)
    C = Matrix{T}([1 0; 0 -1] .* scale / nc)
    b = _hostRandom(rng, RealT, n)
    build(route) = Quadratic{RealT}(n; b = _onDeviceOf(realLike, b),
                                    D = _onDeviceOf(realLike, D),
                                    lowRank = LowRank(_onDeviceOf(like, U),
                                                      _onDeviceOf(like, β),
                                                      _onDeviceOf(like, C)),
                                    couplings, blockSizes = [m, auxiliary],
                                    fields = [:complex, :real],
                                    rules = RuleTerm(1, route,
                                                     ImproperParameter(ϑ, K)),
                                    completeSquares = false)
    q = build(rule)
    withheld = build(_WithoutFactorization(rule))
    # The complex form on the coordinates, as `_checkCoupled!` builds it,
    # realified on interleaved rows and restricted to the auxiliaries' real
    # parts, with the improper part on the rule's rows.
    Ac = zeros(T, nc, nc)
    Ac[1:m, 1:m] .= (dense + dense') / 2
    for i in 1:nc
        Ac[i, i] += D[i]
    end
    Ac .+= U * C * U'
    for (g, port) in enumerate(ports), i in 1:m
        column = conj.(Ls[port][i, :]) .* ξs[g][i]
        Ac[1:m, m + (g - 1) * m + i] .+= column
        Ac[m + (g - 1) * m + i, 1:m] .+= conj.(column)
    end
    keep = vcat(1:2m, 2m .+ 2 .* (1:auxiliary) .- 1)
    A = _realifiedDense(Ac, zeros(T, nc, nc))[keep, keep]
    A[1:2m, 1:2m] .+= _realifiedDense(zeros(T, m, m), B)
    product = Array(applyA(q, _identityOn(realLike, RealT, n)))
    record(:mixedProducts, norm(product - A) / norm(A), tolerance,
           "the mixed quadratic's products against its dense form")
    v = U * (C * β)
    reference = A \ (b .- vcat(_realifiedDense(v[1:m]), real.(v[m+1:end])))
    values = sort(eigvals(Symmetric(Matrix{Float64}(A))))
    factored = hasImproperFactorization(rule)
    guarded(:mixedSolve, tolerance * cond(Matrix{Float64}(A)), () -> begin
        worst = zero(RealT)
        for route in (factored ? (q, withheld) : (withheld,))
            x = Array(solve(route).x)
            worst = max(worst, norm(x - reference) / norm(reference))
        end
        record(:mixedSolve, worst, tolerance * cond(Matrix{Float64}(A)),
               "the direct solve" * (factored ? " (factored and by MINRES)" :
                                                " (by MINRES)") *
               " against the dense one; threshold scaled by cond(A)")
    end)
    factored && guarded(:mixedCounts, 0, () -> begin
        systems = _ShiftedSystems(_realification(q), DirectEigen(RealT),
                                  Workspace())
        spread = maximum(abs, values) + 1
        shifts = vcat(values[1] - spread,
                      (values[1:end-1] .+ values[2:end]) ./ 2)
        wrong = count(σ -> _countBelow(systems, RealT(σ)).value !=
                           count(<(σ), values), shifts)
        record(:mixedCounts, wrong, 0,
               "shifts with a count other than the dense one, of " *
               "$(length(shifts)) (real dimensions)")
    end)
    eigen = _eigenCheckTolerances(RealT)
    guarded(:mixedEigen, eigen.threshold, () -> begin
        check = definiteCheck(withheld; method = TwoPathDavidson(
            RealT; tolerance = eigen.tolerance))
        record(:mixedEigen, abs(check.λ - values[1]) /
                            max(abs(values[1]), scale), eigen.threshold,
               "TwoPathDavidson against the dense λ_min")
    end)
    guarded(:mixedShiftInvert, eigen.threshold, () -> begin
        method = ShiftInvertDavidson(RealT; tolerance = eigen.tolerance)
        worst = zero(RealT)
        detail = "ShiftInvertDavidson against the dense λ_min"
        for route in (factored ? (withheld, q) : (withheld,))
            check = definiteCheck(route; method)
            worst = max(worst, abs(check.λ - values[1]) /
                               max(abs(values[1]), scale))
            lower, upper = check.bracket
            slack = 1e3 * max(eps(RealT), eps(Float64)) * scale
            isfinite(lower) &&
                !(lower <= values[1] + slack && upper >= values[1] - slack) &&
                (worst = RealT(Inf);
                 detail *= "; the counted bracket misses it")
        end
        record(:mixedShiftInvert, worst, eigen.threshold,
               detail * (factored ? " (by MINRES and factored)" :
                                    " (by MINRES)"))
    end)
    return nothing
end

# The eigenvalue checks' precision constants: the methods' tolerance (on
# ‖Aw − λw‖/‖A‖) and the threshold on |λ − λ_min|/max(|λ_min|, ‖R‖), 10⁻⁹
# and 10⁻⁷ where the working type resolves them, and otherwise (Float32) the
# methods' default tolerance ε^(2/3) and a hundred times it: a method cannot
# converge below its type's resolution.
function _eigenCheckTolerances(::Type{RealT})::NamedTuple where {RealT}
    resolvable = Float64(eps(RealT))^(2 / 3)
    return (tolerance = max(1e-9, resolvable),
            threshold = max(1e-7, 100 * resolvable))
end

# A rule with its factorization withheld forwards everything else to its
# rule.
applyRule!(Y, wrapper::_WithoutFactorization, ϑ, X)::AbstractVecOrMat =
    applyRule!(Y, wrapper.rule, ϑ, X)
portCount(wrapper::_WithoutFactorization)::Int = portCount(wrapper.rule)
applyPort!(Y, wrapper::_WithoutFactorization, j, X)::AbstractVecOrMat =
    applyPort!(Y, wrapper.rule, j, X)
applyPortAdjoint!(Y, wrapper::_WithoutFactorization, j,
                  X)::AbstractVecOrMat =
    applyPortAdjoint!(Y, wrapper.rule, j, X)
rulePreconditioner(wrapper::_WithoutFactorization, ϑ, σ)::Any =
    rulePreconditioner(wrapper.rule, ϑ, σ)
hasImproperPreconditioner(wrapper::_WithoutFactorization)::Bool =
    hasImproperPreconditioner(wrapper.rule)
ruleNormBound(wrapper::_WithoutFactorization, ϑ)::Real =
    ruleNormBound(wrapper.rule, ϑ)
_ruleNormBound(wrapper::_WithoutFactorization, ϑ, like,
               norms = nothing)::Real =
    _ruleNormBound(wrapper.rule, ϑ, like, norms)
_RuleNorms(wrapper::_WithoutFactorization, ϑ, like, ports = Int[];
           everyWeight::Bool = false)::_RuleNorms =
    _RuleNorms(wrapper.rule, ϑ, like, ports; everyWeight)
portNormBound(wrapper::_WithoutFactorization,
              j::Integer)::Union{Nothing, Real} =
    portNormBound(wrapper.rule, j)
portDiagonal(wrapper::_WithoutFactorization,
             j)::Union{Nothing, AbstractVector} =
    portDiagonal(wrapper.rule, j)
portColumnNorms(wrapper::_WithoutFactorization,
                j)::Union{Nothing, AbstractVector} =
    portColumnNorms(wrapper.rule, j)
ruleWitnesses(wrapper::_WithoutFactorization, ϑ,
              count)::Union{Nothing, AbstractMatrix} =
    ruleWitnesses(wrapper.rule, ϑ, count)
_ruleEltype(wrapper::_WithoutFactorization)::Type = _ruleEltype(wrapper.rule)
# Whether its norm is a bound is its rule's (the wrapper's own ruleNormBound
# only forwards, and would otherwise count as a bound of its own).
_ruleBounded(wrapper::_WithoutFactorization, ϑ)::Bool =
    _ruleBounded(wrapper.rule, ϑ)

# Y = LⱼX (or LⱼᴴX) for port j of any rule, X itself for port 1.
function _portProduct(rule::RulePart, j::Integer, X::AbstractVecOrMat,
                      adjoint::Bool)::AbstractVecOrMat
    j == 1 && return copy(X)
    return adjoint ? _applied(applyPortAdjoint!, similar(X), rule, j, X) :
                     _applied(applyPort!, similar(X), rule, j, X)
end

# The dense matrix of an operator on vectors of size m, from one product with
# the identity on the device of `like`, on the host.
function _denseOperator(apply, like, ::Type{T},
                        m::Integer)::Matrix{T} where {T}
    return Matrix{T}(Array(apply(_identityOn(like, T, m))))
end

# Random data in T on the host (drawn in Float64, as the tests draw it).
function _hostRandom(rng, ::Type{T}, dims...)::Array{T} where {T}
    return T.(randn(rng, T <: Complex ? ComplexF64 : Float64, dims...))
end

# A random parameter of the kind of ϑ (same size and device), for the
# linearity check; nothing for a kind the kit does not know.
function _randomParameterLike(ϑ::DiagonalParameter, rng)::DiagonalParameter
    d = _onDeviceOf(ϑ.d, _hostRandom(rng, real(eltype(ϑ.d)), length(ϑ.d)))
    return DiagonalParameter{eltype(d), typeof(d)}(eltype(d)(randn(rng)), d)
end

function _randomParameterLike(ϑ::PortParameter, rng)::PortParameter
    m, r = size(ϑ.blocks, 1), size(ϑ.blocks, 2)
    T = eltype(ϑ.blocks)
    blocks = zeros(T, m, r, r)
    for j in 1:r, l in j:r
        v = _hostRandom(rng, T, m)
        if j == l
            blocks[:, j, j] .= real.(v)
        else
            blocks[:, j, l] .= v
            blocks[:, l, j] .= conj.(v)
        end
    end
    device = _onDeviceOf(ϑ.blocks, blocks)
    return PortParameter{T, typeof(device)}(device)
end

_randomParameterLike(ϑ, rng)::Nothing = nothing

# A random improper part on the device of `like`, m × r × r in
# Complex{RealT} and symmetric at each pixel: entries of size `magnitude` on
# the port pairs `pairs` (j ≤ l), zero elsewhere.
function _randomImproper(rng, like, ::Type{RealT}, m::Integer, r::Integer,
                         pairs, magnitude)::AbstractArray where {RealT}
    K = zeros(Complex{RealT}, m, r, r)
    for (j, l) in pairs
        v = magnitude .* _hostRandom(rng, Complex{RealT}, m)
        K[:, j, l] .= v
        K[:, l, j] .= v
    end
    return _onDeviceOf(like, K)
end

# The dense realification of x ↦ Ax + B conj(x) on interleaved rows (the
# real and imaginary parts of each coordinate side by side), on the host:
# the 2 × 2 blocks [Re A + Re B  −Im A + Im B; Im A + Im B  Re A − Re B];
# of a vector, its interleaved parts.
function _realifiedDense(A::AbstractMatrix, B::AbstractMatrix)::Matrix
    m₁, m₂ = size(A)
    R = zeros(real(eltype(A)), 2m₁, 2m₂)
    R[1:2:end, 1:2:end] .= real.(A) .+ real.(B)
    R[1:2:end, 2:2:end] .= .-imag.(A) .+ imag.(B)
    R[2:2:end, 1:2:end] .= imag.(A) .+ imag.(B)
    R[2:2:end, 2:2:end] .= real.(A) .- real.(B)
    return R
end

function _realifiedDense(v::AbstractVector)::Vector
    R = zeros(real(eltype(v)), 2length(v))
    R[1:2:end] .= real.(v)
    R[2:2:end] .= imag.(v)
    return R
end

# ‖H‖₂ and λ_min of a dense Hermitian matrix on the host, and the condition
# number of one: LinearAlgebra's where it has the element type, and from
# the package's own eigenvalues (`hermitianEigenvalues`, the pure-Julia
# pipeline's) in the high-precision types, which LinearAlgebra does not
# factor.
const _DenseHermitian = Union{Hermitian, Symmetric}
_denseNorm(H::_DenseHermitian)::Real =
    eltype(H) <: LinearAlgebra.BlasFloat ? opnorm(H) :
    maximum(abs, hermitianEigenvalues(Matrix(H)))
_denseLeast(H::_DenseHermitian)::Real =
    eltype(H) <: LinearAlgebra.BlasFloat ? eigmin(H) :
    minimum(hermitianEigenvalues(Matrix(H)))
function _denseCondition(A::AbstractMatrix)::Real
    eltype(A) <: LinearAlgebra.BlasFloat && return cond(A)
    sizes = abs.(hermitianEigenvalues(Matrix(A)))
    return maximum(sizes) / minimum(sizes)
end
