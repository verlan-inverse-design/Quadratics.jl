# Tests for the Lagrangian with rule parts (src/qcqp/ on src/rules/). The
# instance has the shape of the photonic programs: families of local
# constraints, one per pixel, on a port rule with the ports I and G₀
# (q_i(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) − Σⱼₗ conj((Lⱼx)ᵢ) ϑ₀[i, j, l] (Lₗx)ᵢ, as
# the local energy constraints are), sharing the rule with the objective,
# beside a plain family on an auxiliary block coupled to the rule's.
# References: the same program with the rule written as a dense factor group
# (U = [I G₀ᴴ] with a core of per-pixel diagonal blocks), which the plain
# direct methods solve and whose Hessian is the energy split; central
# differences in Double64 and BigFloat; dense eigenvalues. Helpers (rnd,
# solved!, binaryFamily, randomPortBlocks, denseRuleA, localFamily, …) come
# from helpers.jl.

using Quadratics: Equalities, hessianReport

# The program on blocks (m, n₂): the objective (a positive diagonal, a
# linear part, the group −|sᴴx + β|² across both blocks, a coupling of
# block 2 to the rule's block, and a port part ϑ_obj on the rule's block),
# two port families on block 1 and a binary family on block 2. The same
# random draws for both forms. With `equalities`, the objective is held to
# that many, with offsets, on both blocks.
function localProgram(seed, T; m = 6, n₂ = 4, rule = true,
                      factorization = true, preconditioner = :spectral,
                      equalities = 0)
    rng = Xoshiro(seed)
    RealT = real(T)
    n = m + n₂
    G₀ = 0.5 .* rnd(rng, T, m, m) ./ sqrt(m)
    port = DensePortRule(G₀; factorization, preconditioner)
    ϑobj = randomPortBlocks(rng, T, m, 2; scale = 0.2)
    k = min(m, n₂)
    coupling = PointwiseCoupling(2, 1, 1:k, 1:k, 0.3 .* rnd(rng, T, k))
    s, β = 0.3 .* rnd(rng, T, n), T(0.4)
    common = (c = RealT(randn(rng)), b = rnd(rng, T, n),
              D = RealT.(2 .+ rand(rng, n)), couplings = coupling,
              blockSizes = [m, n₂])
    held = equalities == 0 ? LowRank[] :
           LowRank[Equalities(rnd(rng, T, n, equalities),
                              rnd(rng, T, equalities) ./ 4)]
    objective = rule ?
        Quadratic{T}(n; common..., lowRank = [LowRank(s, β); held],
                     rules = RuleTerm(1, port, PortParameter(ϑobj))) :
        Quadratic{T}(n; common...,
                     lowRank = [LowRank(s, β);
                                LowRank{T}(hcat(Matrix{T}(I, m, m),
                                                Matrix(G₀')),
                                           zeros(T, 2m), portCore(ϑobj);
                                           support = [1]); held])
    families = [localFamily(rng, T, m, port, G₀; rule,
                            weights = 0.5 .+ rand(rng, m)),
                localFamily(rng, T, m, port, G₀; rule,
                            weights = 0.5 .+ rand(rng, m)),
                binaryFamily(T, n₂; weights = 0.5 .+ rand(rng, n₂),
                             into = [2])]
    return objective, families
end

# The forms (the rule's, the factor group's) at the same multipliers: the
# first family folded once, two wall sources, assembled but not solved.
# `ruled`: the rule's form's Lagrangian options (its methods), the factor
# group's keeping the defaults.
function localLagrangians(seed, T, to = identity; forms = (true, false),
                          ruled = (;), kwargs...)
    rng = Xoshiro(seed + 1)
    n = 10
    W = rnd(rng, T, n, 2)
    return map(forms) do rule
        objective, families = localProgram(seed, T; rule, kwargs...)
        L = Lagrangian(to(objective), families;
                       multipliers = [0.3, -0.2, 0.5], evalSlots = 2,
                       wallCapacity = 2, (rule ? ruled : (;))...)
        compress!(L; families = [1])
        m = multipliers(L, 1)
        m[1:4] .= [0.25, -0.15, 0.6, 0.1]
        setMultipliers!(L, 1, m)
        addWallSource!(L, to(W[:, 1]); μ = real(T)(0.2))
        addWallSource!(L, to(W[:, 2]); μ = real(T)(0.1))
        L
    end
end

# =============================================================================
# Against the factor group's form
# =============================================================================

@testset "rule Lagrangian: the same certificates, gradient and Hessian as \
          the factor group's form ($T, factorization = $factorization)" for
        T in (EXTENDED ? (Float64, Double64, ComplexF64) : (Float64,)),
        factorization in (true, false)
    ruled, grouped = localLagrangians(700, T; factorization)
    c, cᵍ = solved!(ruled, 1), solved!(grouped, 1)
    @test c.status === cᵍ.status === :converged
    tolerance = 1e4 * eps(real(T))
    for name in (:rawDual, :energy, :penalizedDual, :gap, :pointErrors)
        a, b = getfield(c, name), getfield(cᵍ, name)
        @test abs(a - b) <= tolerance * max(1, abs(b))
    end
    x, Ŷ = moments(ruled, 1)
    xᵍ, Ŷᵍ = moments(grouped, 1)
    @test norm(x - xᵍ) <= tolerance * norm(xᵍ)
    @test norm(Ŷ - Ŷᵍ) <= tolerance * norm(Ŷᵍ)
    for f in 1:3
        count = f == 3 ? 4 : 6
        E, Eᵍ = errors!(zeros(real(T), count, 3), ruled, 1, f),
                errors!(zeros(real(T), count, 3), grouped, 1, f)
        @test norm(E - Eᵍ) <= tolerance * max(1, norm(Eᵍ))
    end
    g, gᵍ = gradient!(zeros(real(T), 6), ruled, 1),
            gradient!(zeros(real(T), 6), grouped, 1)
    @test norm(g - gᵍ) <= tolerance * max(1, norm(gᵍ))
    H, Hᵍ = hessian!(zeros(real(T), 6, 6), ruled, 1),
            hessian!(zeros(real(T), 6, 6), grouped, 1)
    @test hessianReport(ruled, 1).form === :solve
    @test hessianReport(grouped, 1).form === :energy
    # The solve-based form reports the inner products' condition, as the
    # quadrature does, and shows what it has: no NaN fields.
    report = hessianReport(ruled, 1)
    @test isfinite(report.cancellation) && report.cancellation >= 1
    @test isfinite(report.residual)
    @test isnan(report.errorBound) && isempty(report.bounds)
    @test !occursin("NaN", sprint(show, report))
    @test occursin("HessianReport(form = :solve", sprint(show, report))
    @test norm(H - Hᵍ) <= tolerance * norm(Hᵍ)
    @test H == H'
    active = findall(activeMultipliers(ruled))
    @test active == [1, 2, 3, 4]
    @test eigmin(Symmetric(Float64.(H[active, active]))) >=
          -1e-12 * norm(Float64.(H))
    rng = Xoshiro(701)
    for trial in 1:2
        v = randn(rng, real(T), 6)
        Hv = hessianTimes!(zeros(real(T), 6), ruled, 1, v)
        expected = H * ifelse.(activeMultipliers(ruled), v, zero(real(T)))
        @test norm(Hv - expected) <= tolerance * norm(H) * norm(v)
    end
    # The evaluation slot's quadratic is the dense sum of its terms.
    A, Aᵍ = denseRuleA(quadratic(ruled, 1)), denseRuleA(quadratic(grouped, 1))
    @test norm(A - Aᵍ) <= tolerance * norm(Aᵍ)
    # The Hessian by conjugate gradients: no certified node with rule parts,
    # so the columns stop on their residuals and the bounds are infinite.
    Hcg = hessian!(zeros(real(T), 6, 6), ruled, 1;
                   method = ConjugateGradient(T), tolerance = 1e-10)
    report = hessianReport(ruled, 1)
    @test report.form === :quadrature && report.status === :converged
    @test norm(Hcg - H) <= 1e-6 * norm(H)
end

@testset "rule Lagrangian: held to equalities, by products \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A program with rule parts whose objective is held to equalities
    # (developer notes §7, "Equalities by products", beside rule parts): the
    # slot's solves by conjugate gradients and its check by Lanczos run on
    # its restricted quadratic, which keeps the rule terms, against the
    # factor group's form of the same program, held to the same equalities
    # and solved by the direct methods on the host.
    byProducts = (; solveMethod = ConjugateGradient(T),
                  eigenMethod = PreconditionedLanczos(T))
    ruled, = localLagrangians(730, T, B.to; forms = (true,), equalities = 2,
                              ruled = byProducts)
    grouped, = localLagrangians(730, T; forms = (false,), equalities = 2)
    c, cᵍ = solved!(ruled, 1), solved!(grouped, 1)
    @test c.status === cᵍ.status === :converged
    @test ruled.evalSlots[1].restricted !== nothing
    # To the tolerance of the solves by products, on the scale of the
    # operator's condition on S (on this instance, of eight directions,
    # the two forms agree to rounding).
    values = exactly(() -> heldReference(adapt(Array, quadratic(grouped, 1))
                                         ).values, T)
    condition = Float64(maximum(abs, values) / minimum(abs, values))
    tolerance = 10 * condition * ConjugateGradient(T).tolerance
    for name in (:rawDual, :energy, :penalizedDual, :gap, :pointErrors)
        a, b = getfield(c, name), getfield(cᵍ, name)
        @test abs(a - b) <= tolerance * max(1, abs(b))
    end
    x, Ŷ = moments(ruled, 1)
    xᵍ, Ŷᵍ = moments(grouped, 1)
    @test B.name == "CPU" || (x isa B.array && Ŷ isa B.array)
    @test norm(Array(x) - xᵍ) <= tolerance * norm(xᵍ)
    @test norm(Array(Ŷ) - Ŷᵍ) <= tolerance * norm(Ŷᵍ)
    # The point on S and the fields on its directions.
    @test c.stationary.equalityError <= 100 * ε(T) * (1 + norm(xᵍ)) &&
          c.fields.equalityError <= 100 * ε(T) * (1 + norm(Ŷᵍ))
    g, gᵍ = gradient!(zeros(real(T), 6), ruled, 1),
            gradient!(zeros(real(T), 6), grouped, 1)
    @test norm(g - gᵍ) <= tolerance * max(1, norm(gᵍ))
    # The Hessian on S, by quadrature on the restricted quadratic (no
    # certified node with rule parts), and its products, against the
    # factor group's energy split on S.
    H = hessian!(zeros(real(T), 6, 6), ruled, 1; tolerance = 1e-10)
    Hᵍ = hessian!(zeros(real(T), 6, 6), grouped, 1)
    report = hessianReport(ruled, 1)
    @test report.form === :quadrature && report.status === :converged
    @test hessianReport(grouped, 1).form === :energy
    @test norm(H - Hᵍ) <= 1e-6 * norm(Hᵍ)
    v = randn(Xoshiro(731), real(T), 6)
    Hv = hessianTimes!(zeros(real(T), 6), ruled, 1, v)
    expected = Hᵍ * ifelse.(activeMultipliers(ruled), v, zero(real(T)))
    @test norm(Hv - expected) <= tolerance * norm(Hᵍ) * norm(v)
    # The check, on S, to the direct methods' eigenvalue and label.
    check, checkᵍ = definiteCheck!(ruled, 1), definiteCheck!(grouped, 1)
    scale = normBound(quadratic(grouped, 1))
    @test check.status === :converged &&
          abs(check.λ - checkᵍ.λ) <=
          10 * PreconditionedLanczos(T).tolerance * scale
    @test abs(checkᵍ.λ - values[1]) <= 1e3 * ε(T) * scale
    @test definiteness(ruled, 1) === definiteness(grouped, 1)
    # Those methods are such a program's defaults; a method whose
    # structure does not hold the columns beside rule parts refuses by
    # name, at the Lagrangian already.
    objective, families = localProgram(730, T; equalities = 2)
    default = Lagrangian(objective, families; multipliers = [0.3, -0.2, 0.5])
    @test default.solveMethod isa ConjugateGradient &&
          default.eigenMethod isa PreconditionedLanczos
    @test_throws "the Lanczos checks hold them, by products" Lagrangian(
        objective, families; multipliers = [0.3, -0.2, 0.5],
        solveMethod = DirectSolve(T))
end

# =============================================================================
# Derivatives against central differences
# =============================================================================

DEBUGGING &&
@testset "rule Lagrangian: the gradient and the Hessian against central \
          differences ($T)" for T in (EXTENDED ? (Double64, BigFloat) :
                                                  (Double64,))
    L, = localLagrangians(710, T; forms = (true,))
    @test solved!(L, 1).status === :converged
    m = multipliers(L, 1)
    g = gradient!(zeros(T, 6), L, 1)
    H = hessian!(zeros(T, 6, 6), L, 1)
    D̆(mm) = (setMultipliers!(L, 2, mm); solved!(L, 2).penalizedDual)
    gradientAt(mm) = (setMultipliers!(L, 2, mm); solved!(L, 2);
                      gradient!(zeros(T, 6), L, 2))
    h, tolerance = T === BigFloat ? (T(1e-30), T(1e-40)) : (T(1e-12), T(1e-16))
    for i in findall(activeMultipliers(L))
        e = zeros(T, 6)
        e[i] = h
        @test abs(g[i] - (D̆(m + e) - D̆(m - e)) / 2h) <=
              tolerance * max(1, abs(g[i]))
        Hcolumn = (gradientAt(m + e) - gradientAt(m - e)) / 2h
        @test maximum(abs, H[:, i] - Hcolumn) <=
              tolerance * max(1, maximum(abs, H[:, i]))
    end
end

# =============================================================================
# Definite checks, on the device
# =============================================================================

@testset "rule Lagrangian: definite checks on both sides of the wall, on \
          the device ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    L, = localLagrangians(720, T, B.to; forms = (true,))
    methods = [DirectEigen(T), InertiaCount(T),
               TwoPathDavidson(; tolerance = 1e-10), PreconditionedLanczos()]
    for scale in (1, 12)
        m = multipliers(L, 1)
        m[1:4] .= scale .* real(T)[0.25, -0.15, 0.6, 0.1]
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        λmin = eigmin(Hermitian(ComplexF64.(denseRuleA(
            adapt(Array, quadratic(L, 1))))))
        expected = λmin > 0 ? :verified : :violated
        # Far from the wall on either side: every method decides.
        @test abs(λmin) > 1e-2
        for method in methods
            definiteCheck!(L, 1; method)
            # From products a positive λ certifies nothing: the two-path
            # method leaves a definite slot unverified.
            @test definiteness(L, 1) === (method isa TwoPathDavidson &&
                                          expected === :verified ?
                                          :unverified : expected)
        end
        fresh = definiteCheck!(L, 1; method = DirectEigen(T))
        c = solved!(L, 1)
        @test c.status === :converged
        # The refinement's residuals in twice the working precision need
        # products a rule need not take: refused, whatever the check.
        @test_throws ArgumentError certificates(L, 1; refine = true)
        # Nor does a direct method take the wall's span on a slot with
        # rule parts: the methods by products do (developer notes §6, "The
        # span's part in the working precision").
        @test_throws "with rule parts" definiteCheck!(
            L, 1; method = DirectEigen(T), wall = moments(L, 1)[1])
        expected === :violated && @test definiteness(L, 1) === :violated
        # On the solved slot the direct check starts from the solve's kept
        # setup, with the result of a fresh start, bit for bit.
        kept = definiteCheck!(L, 1; method = DirectEigen(T))
        @test kept.λ == fresh.λ && kept.bracket == fresh.bracket
    end
end

DEBUGGING &&
@testset "rule Lagrangian: a rule without a factorization, its counts \
          refused on a solved slot as on an assembled one ($(B.name), $T)" for
          B in BACKENDS, T in B.eltypes
    # A solved slot keeps its solve's setup, which holds such a rule by
    # MINRES: the counting methods refuse it there as from the quadratic,
    # naming the routes that work (until 2026-12-11 the kept route threw a
    # MethodError inside the counts).
    L, = localLagrangians(720, T, B.to; forms = (true,),
                          factorization = false)
    m = multipliers(L, 1)
    m[1:4] .= real(T)[0.25, -0.15, 0.6, 0.1]
    setMultipliers!(L, 1, m)
    assemble!(L, 1)
    for solved in (false, true)
        solved && solve!(L, 1)
        for method in (DirectEigen(T), InertiaCount(T))
            err = try definiteCheck!(L, 1; method) catch caught; caught end
            @test err isa RuleUnsupportedError &&
                  occursin("SplitLanczos", sprint(showerror, err))
        end
    end
    # The checks by products it names label the slot, far from the wall.
    λmin = eigmin(Hermitian(ComplexF64.(denseRuleA(
        adapt(Array, quadratic(L, 1))))))
    @test abs(λmin) > 1e-2
    for method in (PreconditionedLanczos(), SplitLanczos())
        check = definiteCheck!(L, 1; method)
        @test definiteness(L, 1) === (λmin > 0 ? :verified : :violated)
        @test check.bracket[1] - 1e-10 <= λmin <= check.bracket[2] + 1e-8
    end
end

DEBUGGING &&
@testset "rule Lagrangian: the Davidson methods start from the slot's last \
          wall direction ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # definiteCheck!'s default start (warmStart = :auto) is the eigenvector
    # the slot found at its last multipliers, which setMultipliers! keeps for
    # this, exactly as when passed by hand; a fresh slot has none and starts
    # as the quadratic alone does; warmStart = nothing starts the method from
    # its own start. The same λ within the method's tolerance and no more
    # products (this instance converges in a few from any start; the saving
    # is measured on the photonic toy, developer notes §11), and from the new
    # point's own eigenvector fewer.
    for method in (TwoPathDavidson(T; tolerance = 1e-10),
                   ShiftInvertDavidson(T; tolerance = 1e-10))
        L, = localLagrangians(721, T, B.to; forms = (true,))
        m = copy(multipliers(L, 1))
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        fresh = definiteCheck!(L, 1; method)
        alone = definiteCheck(quadratic(L, 1); method)
        @test fresh.λ == alone.λ && fresh.products == alone.products
        previous = copy(fresh.w)
        setMultipliers!(L, 1, m .* real(T)(1.001))       # nearby
        assemble!(L, 1)
        @test wallDirection(L, 1) === nothing      # no wall at the new point
        auto = definiteCheck!(L, 1; method)
        byHand = definiteCheck!(L, 1; method, warmStart = previous)
        @test byHand.λ == auto.λ && byHand.products == auto.products
        cold = definiteCheck!(L, 1; method, warmStart = nothing)
        λmin = eigmin(Hermitian(ComplexF64.(denseRuleA(
            adapt(Array, quadratic(L, 1))))))
        @test auto.status === :converged
        @test abs(auto.λ - λmin) <= 1e-8 * max(abs(λmin), 1)
        @test auto.products <= cold.products
        # The slot's wall direction is the latest check's eigenvector.
        @test Array(wallDirection(L, 1)) ≈ Array(cold.w)
        exact = copy(definiteCheck!(L, 1; method = DirectEigen(T)).w)
        started = definiteCheck!(L, 1; method, warmStart = exact)
        @test started.products < cold.products
    end
    # A starting block of one vector: the last wall direction plus
    # startPerturbation of its norm along a random unit vector; a block of
    # two keeps it as it is (the second vector is the method's own).
    L, = localLagrangians(721, T, B.to; forms = (true,))
    m = copy(multipliers(L, 1))
    single = TwoPathDavidson(T; tolerance = 1e-10, blockSize = 1)
    setMultipliers!(L, 1, m)
    assemble!(L, 1)
    w = Array(copy(definiteCheck!(L, 1; method = single).w))
    setMultipliers!(L, 1, m .* real(T)(1.001))
    assemble!(L, 1)
    s, ws = L.evalSlots[1], Workspace()
    start(method, ρ) = Array(copy(Quadratics._automaticStart(
        L, s, method, ws, Xoshiro(0), ρ)))
    @test norm(start(single, 0.05) - w) ≈ 0.05 * norm(w)
    @test norm(start(ShiftInvertDavidson(T; startMethod = single), 0.1) -
               w) ≈ 0.1 * norm(w)
    @test start(TwoPathDavidson(T), 0.05) == reshape(w, :, 1)
    @test start(single, 0) == reshape(w, :, 1)
    λmin = eigmin(Hermitian(ComplexF64.(denseRuleA(
        adapt(Array, quadratic(L, 1))))))
    perturbed = definiteCheck!(L, 1; method = single)
    @test perturbed.status === :converged &&
          abs(perturbed.λ - λmin) <= 1e-8 * max(abs(λmin), 1)
end

DEBUGGING &&
@testset "rule Lagrangian: the slot carries the verification's vector to \
          its next check ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Where the slot's eigenvector is the package's own (a package block
    # below the rule block, which a diagonal family moves), the check
    # verifies the rule side and the slot keeps the verification's vector
    # (details.ruleVector) across new multipliers: the next check starts
    # from the wall direction and that vector, as they are (developer notes
    # §11, "The verification's vector, carried to the next point"), and its
    # verification takes fewer steps than from the wall direction alone.
    # ShiftInvertDavidson carries its start's vector; a check without the
    # vector drops it.
    rng = Xoshiro(723)
    machine = real(T) <: Union{Float32, Float64}
    tolerance = machine ? 1e-10 : 1e-14
    RealT = real(T)
    method = TwoPathDavidson(T; tolerance)
    steps = zeros(Int, 2)
    for m in (8, 40), κ in (0.0, 1e-3)
        objective = ownVectorCase(rng, T; m, κ, δ = -0.6)
        # A·(1 + λ·randn) on the rule block's diagonal.
        moves = RealT.(objective.D.diag[1:m] .* randn(rng, m))
        family = DiagonalFamily(zeros(RealT, m), zeros(T, m), moves;
                                label = :equality, into = [1])
        L = Lagrangian(B.to(objective), [family]; multipliers = [0.0],
                       evalSlots = 1)
        assemble!(L, 1)
        last = definiteCheck!(L, 1; method)
        s = L.evalSlots[1]
        @test last.details.verificationSteps >= 1
        @test s.hasRuleVector &&
              Array(s.ruleVector) == Array(last.details.ruleVector)
        @test B.name == "CPU" || s.ruleVector isa B.array
        w, v = Array(last.w), Array(last.details.ruleVector)
        setMultipliers!(L, 1, RealT[1e-2, 0])         # the next point
        @test wallDirection(L, 1) === nothing && s.hasRuleVector
        assemble!(L, 1)
        start = Array(Quadratics._automaticStart(L, s, method, Workspace(),
                                                 Xoshiro(0), 0.05))
        @test start == hcat(w, v)
        values = eigvals(Hermitian(ComplexF64.(denseRuleA(
            adapt(Array, quadratic(L, 1))))))
        λmin, normA = values[1], maximum(abs, values)
        carried = definiteCheck!(L, 1; method)
        alone = definiteCheck!(L, 1; method, warmStart = B.to(w))
        for check in (carried, alone)
            @test check.status === :converged
            @test abs(check.λ - λmin) <= 1e-8 * normA
        end
        steps .+= (carried.details.verificationSteps,
                   alone.details.verificationSteps)
        # Shift-and-invert Davidson, started by the two-path method,
        # carries its start's vector.
        shifted = definiteCheck!(L, 1; method = ShiftInvertDavidson(
            T; tolerance))
        @test s.hasRuleVector ==
              haskey(shifted.details, :ruleVector) == true
        @test abs(shifted.λ - λmin) <= 1e-8 * normA
        # A check that finds an eigenvector without the vector drops it.
        definiteCheck!(L, 1; method = PreconditionedLanczos())
        @test !s.hasRuleVector
        @test size(Quadratics._automaticStart(L, s, method, Workspace(),
                                              Xoshiro(0), 0.05), 2) == 1
    end
    @test steps[1] < steps[2]
end

DEBUGGING &&
@testset "rule Lagrangian: a family in another element type keeps its \
          rule" begin
    rng = Xoshiro(730)
    _, families = localProgram(730, Float64)
    objective = Quadratic{ComplexF64}(10; b = rnd(rng, ComplexF64, 10),
                                      D = 2 .+ rand(rng, 10),
                                      blockSizes = [6, 4])
    L = Lagrangian(objective, [families[1]]; multipliers = [0.3])
    R = L.representatives[1]
    @test eltype(R) === ComplexF64 && R.rules !== nothing
    @test only(R.rules).ϑ.blocks isa Array{ComplexF64}
    assemble!(L, 1)
    expected = denseRuleA(objective)
    expected[1:6, 1:6] .+= 0.3 .* denseRuleA(families[1].representative)
    @test denseRuleA(quadratic(L, 1)) ≈ expected rtol = 1e-13
end

DEBUGGING &&
@testset "rule Lagrangian: embedded in a larger layout" begin
    # An auxiliary block placed first, with a decoupled family on it
    # (−|x_aux|² at λ = 1): every certificate is the original's, and the
    # rule terms go with the objective and the families to their new block.
    L, = localLagrangians(740, Float64; forms = (true,))
    aux = DiagonalFamily(zeros(3), zeros(3), ones(3); label = :equality,
                         into = [1])
    E = embed(L, [3, 6, 4], [2, 3]; families = [aux], multipliers = [1.0])
    @test only(quadratic(E, 1).rules).blocks == 2:2
    @test only(E.representatives[1].rules).rule ===
          only(L.representatives[1].rules).rule
    for k in 1:2
        embedded, original = solved!(E, k), solved!(L, k)
        for name in (:rawDual, :energy, :penalizedDual, :gap, :pointErrors)
            @test isapprox(getfield(embedded, name), getfield(original, name);
                           rtol = 1e-12, atol = 1e-12 * abs(original.rawDual))
        end
    end
end

DEBUGGING &&
@testset "rule Lagrangian: the definite check's random start takes an rng \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # definiteCheck!(L, k; rng) draws the start's random vectors from rng, as
    # definiteCheck does (Xoshiro(0) by default, the same results as before
    # the keyword); another rng finds the same λ_min to the tolerance.
    L, = localLagrangians(722, T, B.to; forms = (true,))
    assemble!(L, 1)
    method = TwoPathDavidson(T; tolerance = 1e-10)
    first = definiteCheck!(L, 1; method, warmStart = nothing)
    again = definiteCheck!(L, 1; method, warmStart = nothing,
                           rng = Xoshiro(0))
    @test again.λ == first.λ && again.products == first.products
    other = definiteCheck!(L, 1; method, warmStart = nothing,
                           rng = Xoshiro(7))
    λmin = eigmin(Hermitian(ComplexF64.(denseRuleA(
        adapt(Array, quadratic(L, 1))))))
    @test other.status === :converged
    @test abs(other.λ - λmin) <= 1e-8 * max(abs(λmin), 1)
end

@testset "rule Lagrangian: the default eigenMethod by structure \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A rule known only by its products makes the default the check
    # certified both ways (CertifiedDavidson), which labels a definite slot
    # :verified with a finite dual and an indefinite one :violated; with a
    # factorization of every rule the default stays DirectEigen. The same
    # test of the structure chooses for definiteCheck(q) and for the
    # Lagrangian, which asks it of its objective and families before any
    # slot exists, and with rules of both kinds across them it is the
    # composite (developer notes §11, "Defaults by structure").
    factored, = localLagrangians(722, T, B.to; forms = (true,))
    @test factored.eigenMethod isa DirectEigen
    L, = localLagrangians(722, T, B.to; forms = (true,),
                          factorization = false)
    @test L.eigenMethod isa CertifiedDavidson
    @test Quadratics._defaultEigenMethod(quadratic(L, 1)) isa
          CertifiedDavidson
    objective, families = localProgram(722, T)
    objectiveP, familiesP = localProgram(722, T; factorization = false)
    @test Quadratics._defaultEigenMethod(objective, families) isa DirectEigen
    @test Quadratics._defaultEigenMethod(objective, familiesP) isa
          CertifiedDavidson
    @test Quadratics._defaultEigenMethod(objectiveP, families) isa
          CertifiedDavidson
    for scale in (1, 12)
        m = multipliers(L, 1)
        m[1:4] .= scale .* real(T)[0.25, -0.15, 0.6, 0.1]
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        λmin = eigmin(Hermitian(ComplexF64.(denseRuleA(
            adapt(Array, quadratic(L, 1))))))
        @test abs(λmin) > 1e-2
        check = definiteCheck!(L, 1)
        @test definiteness(L, 1) === (λmin > 0 ? :verified : :violated)
        c = solved!(L, 1)
        @test c.certified == (λmin > 0 && c.inCone)
        λmin > 0 && @test isfinite(c.dual)
        λmin > 0 && @test check.bracket[1] > 0
    end
end

@testset "rule Lagrangian: the label's probability, 0 by default and the \
          filtered certificate's ($(B.name), $T)" for B in BACKENDS,
                                                     T in B.eltypes
    # The default check from products certifies a definite slot by the split
    # certificate, deterministically: :verified with δ = 0 exactly, on the
    # slot, from the accessor and in DualCertificates. The filtered
    # certificate as the composite's stage labels it :verified with the
    # probability that the label is wrong, 10⁻¹⁰, beside it, and a finite
    # dual that bounds the primal except with that probability (developer
    # notes §11, "The label").
    L, = localLagrangians(722, T, B.to; forms = (true,),
                          factorization = false)
    @test definitenessFailureProbability(L, 1) === 0.0
    filter = CertifiedDavidson(T; certificate = FilteredCertificate(T))
    for scale in (1, 12)
        m = multipliers(L, 1)
        m[1:4] .= scale .* real(T)[0.25, -0.15, 0.6, 0.1]
        setMultipliers!(L, 1, m)
        @test definitenessFailureProbability(L, 1) === 0.0
        assemble!(L, 1)
        λmin = eigmin(Hermitian(ComplexF64.(denseRuleA(
            adapt(Array, quadratic(L, 1))))))
        check = definiteCheck!(L, 1)
        @test check.details.failureProbability === 0.0
        @test definitenessFailureProbability(L, 1) === 0.0
        if λmin > 0
            @test definiteness(L, 1) === :verified
            c = solved!(L, 1)
            @test c.definitenessFailureProbability === 0.0
            @test !occursin("except with probability", sprint(show, c))
            check = definiteCheck!(L, 1; method = filter)
            @test definiteness(L, 1) === :verified
            @test check.details.certificate isa CertificateReport
            # The level certified is the filter's, in Float64 (λ/4 there).
            below = check.details.certificate.below
            @test check.bracket[1] == below && below ≈ Float64(check.λ) / 4
            @test check.λ > 0
            @test definitenessFailureProbability(L, 1) == 1e-10
            c = certificates(L, 1)
            @test c.definitenessFailureProbability == 1e-10
            @test isfinite(c.dual) && c.certified == c.inCone
            @test occursin("except with probability", sprint(show, c)) ==
                  c.certified
            # New multipliers drop the label and its probability.
            setMultipliers!(L, 1, multipliers(L, 1))
            @test definitenessFailureProbability(L, 1) === 0.0
        else
            @test definiteness(L, 1) === :violated
            definiteCheck!(L, 1; method = filter)
            @test definiteness(L, 1) === :violated
            @test definitenessFailureProbability(L, 1) === 0.0
            @test solved!(L, 1).definitenessFailureProbability === 0.0
        end
    end
end
