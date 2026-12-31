# Tests for rule parts on mixed layouts (src/rules/realified.jl, and the
# rules' paths through src/mixed.jl, src/rules/structure.jl and
# src/rules/coupled.jl): a complex rule on a complex block of a mixed
# quadratic, beside real blocks coupled to its ports, whose eliminations
# leave an improper parameter (developer notes §11). The
# references: the dense reference of mixedReference.jl with its rules
# (denseMixed), the complex quadratic whose realification an all-complex
# mixed one is, and the Lagrangian with the rule written as a factor group.
# The photonic shape is the one of the programs this serves: a complex field
# with its rule (the volume integral's, known by products, or FDFD's, which
# factors) beside a real density coupled to the rule's port. Helpers
# (mixedQuadratic, complexQuadratic, ProperOnlyRule, …) come from helpers.jl.

using Quadratics: ImproperParameter, hasImproperFactorization, isMixed,
    realified, coordinates, ShiftInvertDavidson, CertifiedDavidson,
    TwoPathDavidson, RuleUnsupportedError

# The photonic shape on m pixels: a complex field p (block 1) with its port
# rule (ports I and G, per-pixel blocks Θ with Θ₁₁ about `shift`, and an
# improper part where `improper`), the density ρ (block 2, of the field
# `density`) coupled to the rule's port 2 at each pixel, a positive diagonal
# on ρ, and a complex group across both blocks. In the reference's format
# (mixedReference.jl).
function photonicData(rng, m; shift = 1.0, improper = false,
                      density = :real)
    G = randn(rng, ComplexF64, m, m) ./ sqrt(m)
    Θ = zeros(ComplexF64, m, 2, 2)
    Θ[:, 1, 1] .= shift .+ 0.5 .* randn(rng, m)
    v = 0.4 .* randn(rng, ComplexF64, m)
    Θ[:, 1, 2] .= v
    Θ[:, 2, 1] .= conj.(v)
    Θ[:, 2, 2] .= 0.3 .* randn(rng, m)
    K = nothing
    if improper
        K = zeros(ComplexF64, m, 2, 2)
        for j in 1:2, l in j:2
            K[:, j, l] .= K[:, l, j] .= 0.2 .* randn(rng, ComplexF64, m)
        end
    end
    complexDensity = density == :complex
    ξ = 0.5 .* randn(rng, ComplexF64, m)
    U = randn(rng, ComplexF64, 2m, 2) ./ sqrt(2m)
    bρ = complexDensity ? randn(rng, ComplexF64, m) : complex.(randn(rng, m))
    return (sizes = [m, m], fields = [:complex, density], c = randn(rng),
            b = vcat(randn(rng, ComplexF64, m), bρ),
            D = vcat(zeros(m), 1 .+ rand(rng, m)),
            groups = [(U = U, β = randn(rng, ComplexF64, 2),
                       C = [0.3 0.0; 0.0 -0.2], support = [1, 2])],
            couplings = [(k = 1, l = 2, rows = collect(1:m),
                          cols = collect(1:m), ξ = ξ, ports = (2, 1))],
            rules = [(block = 1, Θ = Θ, L = [G], K = K)])
end

# The dense A and the linear part of the data, and A's eigenvalues, in
# BigFloat.
function denseProblem(data)
    Q, _ = denseMixed(data)
    A = -Q[2:end, 2:end]
    return A, Q[2:end, 1], jacobiEigenvalues(A)
end

# The field's rule (block 1) with an auxiliary pair of complex blocks, each
# coordinate of block 3 coupled to the rule's port 2 at its pixel and to the
# coordinate of block 2 beside it: complex–complex pairs on the package side,
# which the phases make two real pairs of one closed form, pivots paired
# (developer notes §5). Their eliminations into the rule are proper, so the
# rule's pixels are, and a rule that factors proper parameters only counts;
# the plain realification (`phases = false`) pairs no pivots there, so its
# pixels are improper and the counting methods refuse. In the reference's
# format.
function phasedRuleData(rng, m)
    data = photonicData(rng, m; shift = 0.5, density = :complex)
    pairs = (k = 2, l = 3, rows = collect(1:m), cols = collect(1:m),
             ξ = 0.6 .* randn(rng, ComplexF64, m))
    toRule = (k = 1, l = 3, rows = collect(1:m), cols = collect(1:m),
              ξ = 0.5 .* randn(rng, ComplexF64, m), ports = (2, 1))
    return merge(data, (sizes = [m, m, m],
                        fields = [:complex, :complex, :complex],
                        b = vcat(data.b, randn(rng, ComplexF64, m)),
                        D = vcat(data.D, 1 .+ rand(rng, m)),
                        couplings = [pairs, toRule]))
end

# =============================================================================
# Every operation against the reference
# =============================================================================

DEBUGGING &&
@testset "mixed quadratics with rules against the reference ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    for seed in 1:(EXTENDED ? 8 : 2)
        rng = MersenneTwister(300 + seed)
        data = mixedData(rng, T; rules = true, rows = isodd(seed))
        Q, M = denseMixed(data)
        scale = maximum(M)
        q = B.to(mixedQuadratic(data, T))
        n = q.n
        # The stored parts, through the realification (its rules realified,
        # the improper part included), against the data.
        R, _ = denseHomogeneous(Quadratics._realification(q))
        @test maximum(abs, R - Q) <= tol * scale
        # A realification stays a real quadratic where it moves, on the
        # host and back on the device: its rules keep complex parameters,
        # which are not its element type.
        hosted = adapt(Array, Quadratics._realification(q))
        @test eltype(hosted) === T && eltype(B.to(hosted)) === T
        @test maximum(abs, BigFloat.(Array(homogeneousMatrix(q))) - Q) <=
              tol * scale
        # The pairings and products, natively.
        x, Y = rnd(rng, T, n), rnd(rng, T, n, 2)
        x̂ = vcat(1, big.(x))
        magnitude(f̂) = sum(abs.(f̂) .* (M * abs.(f̂)))
        @test within(evaluate(q, B.to(x)), dot(x̂, Q * x̂);
                     atol = tol * magnitude(x̂))
        Ŷ = vcat(zeros(BigFloat, 1, 2), big.(Y))
        @test within(pair(q, B.to(x), B.to(Y)),
                     dot(x̂, Q * x̂) + sum(Ŷ .* (Q * Ŷ));
                     atol = tol * (magnitude(x̂) + magnitude(Ŷ)))
        V = rnd(rng, T, n, 2)
        AV = applyA(q, B.to(V))
        @test AV isa B.array{T}
        @test all(abs.(Array(AV) + Q[2:end, 2:end] * V) .<=
                  tol .* (M[2:end, 2:end] * abs.(V)))
        @test all(abs.(Array(linearTerm(q)) - Q[2:end, 1]) .<=
                  tol .* M[2:end, 1])
        # The bounds bound the spectrum of the realified A, and are bounds:
        # the reference rules bound their ports.
        λ = eigvals(Symmetric(Float64.(-Q[2:end, 2:end])))
        lower, upper = spectrumBounds(q)
        width = maximum(abs, λ)
        @test lower <= minimum(λ) + 1e-12 * width &&
              upper >= maximum(λ) - 1e-12 * width
        @test normBound(q) >= width * (1 - 1e-12)
        @test hasNormBound(q)
    end
end

# =============================================================================
# The photonic shape, by every method
# =============================================================================

# With the rule's improper factorization (FDFD's case) every direct method
# applies, the counts in real dimensions included; known by products alone
# (the volume integral's case), the direct solves take MINRES on the rule's
# block and the counting methods refuse. Definite and indefinite, with and
# without a stored improper part.
DEBUGGING &&
@testset "the photonic shape: a field and its rule beside a real density \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    cases = [(shift = 2.0, factorization = true, improper = false),
             (shift = 2.0, factorization = false, improper = true),
             (shift = -0.5, factorization = true, improper = true),
             (shift = -0.5, factorization = false, improper = false)]
    for (c, case) in enumerate(cases)
        rng = MersenneTwister(400 + c)
        data = photonicData(rng, 6; case.shift, case.improper)
        A, ℓ, λ = denseProblem(data)
        # The reference's λ_min in BigFloat, as the BigFloat runs need it;
        # its width is a scale, and may be rounded.
        λmin, width = minimum(λ), Float64(maximum(abs, λ))
        stationary = A \ ℓ
        q = B.to(mixedQuadratic(data, T; case.factorization))
        rule = Quadratics._realification(q).rules[1].rule
        @test hasImproperFactorization(rule) == case.factorization
        result = solve(q)
        @test result.x isa B.array{T}
        @test norm(BigFloat.(Array(result.x)) - stationary) <=
              sqrt(tol) * norm(stationary)
        # By the merged solve, the same; its count in real dimensions where
        # the rule has its factorization.
        merged = solve(q; method = DirectSolve(T; merged = true))
        @test norm(BigFloat.(Array(merged.x)) - stationary) <=
              sqrt(tol) * norm(stationary)
        case.factorization &&
            @test merged.negativeCount == count(<(0), λ)
        if case.factorization
            counted = solve(q; method = DirectSolve(T; statusCounts = true))
            @test counted.negativeCount == count(<(0), λ)
            check = definiteCheck(q; method = DirectEigen(T))
            @test within(check.λ, λmin; atol = sqrt(tol) * width)
            @test check.bracket[1] <= λmin + sqrt(tol) * width <=
                  check.bracket[2] + 2 * sqrt(tol) * width
            @test definiteCheck(q; method = InertiaCount(T)).status ===
                  (λmin > 0 ? :definite : :notConcave)
        else
            # No counts: the solve leaves them out, the counting methods
            # refuse.
            @test solve(q; method = DirectSolve(T; statusCounts = true)
                        ).negativeCount === nothing
            for method in (DirectEigen(T), InertiaCount(T))
                @test_throws RuleUnsupportedError definiteCheck(q; method)
            end
        end
        # The methods from products, and shift-and-invert, whose solves
        # eliminate into the reduced parameter (factored, or by MINRES).
        davidson = definiteCheck(q; method = TwoPathDavidson(
            T; tolerance = 1e-10))
        @test within(davidson.λ, λmin; atol = 1e-7 * width)
        inverted = definiteCheck(q; method = ShiftInvertDavidson(
            T; tolerance = 1e-10))
        @test within(inverted.λ, λmin; atol = 1e-7 * width)
        lower, upper = inverted.bracket
        @test lower <= λmin + 1e-9 * width && upper >= λmin - 1e-9 * width
        @test isfinite(lower) == case.factorization
        lanczos = definiteCheck(q; method = PreconditionedLanczos(T))
        @test within(lanczos.λ, λmin; atol = sqrt(sqrt(tol)) * width)
        split = definiteCheck(q; method = SplitLanczos(T))
        @test split.bracket[1] <= λmin + 1e-9 * width
        # The default check (CertifiedDavidson where the rule gives only its
        # products), from products alone.
        default = definiteCheck(q)
        @test within(default.λ, λmin; atol = 1e-7 * width)
        @test default.bracket[1] <= λmin + 1e-9 * width
        λmin > 0 && @test default.bracket[1] > 0
        cg = solve(q; method = ConjugateGradient(T))
        λmin > 0 && @test norm(BigFloat.(Array(cg.x)) - stationary) <=
                          1e3 * eps(T)^(2 / 3) * norm(stationary) *
                          Float64(maximum(λ) / minimum(λ))
    end
end

# A density coupled to two of the rule's ports at each pixel, 1 and 2: its
# eliminations update the cross-port entries of the parameter, ΔΘ₁₂ and
# ΔK₁₂ (the branch j ≠ l of `_absorbRealFicPairs!`, which a density on one
# port leaves alone), whose conjugation the counts cannot see and λ can
# (the review's mutation of ΔΘ₁₂ moved λ by 0.7% to 2.4% of ‖A‖).
DEBUGGING &&
@testset "a density on two ports of the rule at each pixel \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    for (c, shift) in enumerate((2.0, -0.5))
        rng = MersenneTwister(450 + c)
        m = 6
        data = photonicData(rng, m; shift)
        onPort1 = (k = 1, l = 2, rows = collect(1:m), cols = collect(1:m),
                   ξ = 0.4 .* randn(rng, ComplexF64, m), ports = (1, 1))
        data = merge(data, (couplings = [data.couplings..., onPort1],))
        A, ℓ, λ = denseProblem(data)
        λmin, width = minimum(λ), Float64(maximum(abs, λ))
        stationary = A \ ℓ
        q = B.to(mixedQuadratic(data, T))
        @test norm(BigFloat.(Array(solve(q).x)) - stationary) <=
              sqrt(tol) * norm(stationary)
        check = definiteCheck(q; method = DirectEigen(T))
        @test within(check.λ, λmin; atol = sqrt(tol) * width)
        @test check.bracket[1] <= λmin + sqrt(tol) * width
        counted = solve(q; method = DirectSolve(T; statusCounts = true))
        @test counted.negativeCount == count(<(0), λ)
        inverted = definiteCheck(q; method = ShiftInvertDavidson(
            T; tolerance = 1e-10))
        @test within(inverted.λ, λmin; atol = 1e-7 * width)
    end
end

# The photonic shape's products with the rule's port 2, counted
# (`PortCounting`), with a stored improper part: on the mixed quadratic's
# coordinates and on its realification's rows alike, a product with A takes
# one with the port and one with its adjoint per column, the density's
# coupling sharing them with the rule's own, and an energy one with the port
# alone (developer notes §11, "Port values shared"); against the dense
# reference.
DEBUGGING &&
@testset "port values shared on mixed layouts ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    rng = MersenneTwister(406)
    data = photonicData(rng, 5; improper = true)
    counted = Ref{Any}(nothing)
    q = B.to(mixedQuadratic(data, T;
                            wrap = rule -> (counted[] = PortCounting(rule))))
    rule = counted[]
    Q, M = denseMixed(data)
    A = -Q[2:end, 2:end]
    X = rnd(rng, T, q.n, 3)
    x̂ = vcat(1, big.(X[:, 1]))
    for structure in (q, Quadratics._realification(q))
        resetPortCounts!(rule)
        product = BigFloat.(Array(applyA(structure, B.to(X))))
        @test norm(product - A * X) <= tol * Float64(norm(A)) * norm(X)
        @test portCounts(rule) == (3, 3)
        resetPortCounts!(rule)
        @test within(evaluate(structure, B.to(X[:, 1])), dot(x̂, Q * x̂);
                     atol = tol * sum(abs.(x̂) .* (M * abs.(x̂))))
        @test portCounts(rule) == (1, 0)
    end
end

# J without copies (TwoPathDavidson's `complexSpan`, developer notes §11):
# the real span of complex primaries P and their multiples by i, with a rule
# that counts its port products. Whether the stored parts commute with i on
# the rule block (not with an improper diagonal or a real group there); the
# span's products (one port product and one adjoint per primary, none for
# iP), its projected matrices and combinations against the dense A, with
# the stored parts' commutator Δ where they do not commute; the start (a
# column and its multiple by i make one primary), an expansion (of two
# directions related by i one is kept) and a restart (the kept vectors and
# their multiples by i stay); the method with the span and without it,
# restarted too, its λ against the dense λ_min; inert where a rule's own
# parameter is improper or a real rule block lies beside, the method there
# the real one bit for bit.
DEBUGGING &&
@testset "J without copies ($(B.name), $T)" for B in BACKENDS,
                                                   T in mixedTypes(B)
    tol = tolerance(T)
    rng = MersenneTwister(408)
    m = 6
    data = photonicData(rng, m; shift = 0.6)
    DRows = vcat(0.3 .* randn(rng, 2m), zeros(m))      # improper on block 1
    U = zeros(3m, 1)
    U[1:2m, 1] .= randn(rng, 2m) ./ sqrt(2m)
    groupsRows = [(U = U, C = fill(0.25, 1, 1), support = [1, 2])]
    # Real groups of two columns on the rule block alone: one of them, and
    # one of a complex group's realified form, [w Jw] with the core 0.25I.
    W = randn(rng, 2m, 2) ./ sqrt(2m)
    W[:, 2] .= vec(permutedims(hcat(-W[2:2:end, 1], W[1:2:end, 1])))
    groups(U) = [(U = U, C = [0.25 0.1; 0.1 0.25], support = [1])]
    formed = [(U = W, C = [0.25 0.0; 0.0 0.25], support = [1])]
    variants = (data, merge(data, (; DRows)), merge(data, (; groupsRows)),
                merge(data, (; DRows, groupsRows)),
                merge(data, (; groupsRows = groups(randn(rng, 2m, 2) ./ 4))),
                merge(data, (; groupsRows = formed)))
    # The realified rows of complex coordinates, and a rule-side block
    # embedded in the rows of A (the rule block's are 1:2m), in BigFloat.
    rows(Z) = (Z = big.(Array(Z)); X = zeros(BigFloat, 2size(Z, 1), size(Z, 2));
               X[1:2:end, :] .= real.(Z); X[2:2:end, :] .= imag.(Z); X)
    embedded(X) = vcat(X, zeros(BigFloat, m, size(X, 2)))
    for (v, variant) in enumerate(variants)
        counted = Ref{Any}(nothing)
        q = B.to(mixedQuadratic(variant, T; factorization = false,
                                wrap = r -> (counted[] = PortCounting(r))))
        rule = counted[]
        R = Quadratics._realification(q)
        side = Quadratics._ruleSide(R, Quadratics._ShiftedSystems(
            R, TwoPathDavidson(T), Workspace()).rules)
        @test Array(side.rules) == 1:2m && Quadratics._hasComplexSpan(R)
        commutes = Quadratics._commutesWithJ(R, side)
        @test commutes == (v in (1, 6))
        A, _, λ = denseProblem(variant)
        scale = Float64(norm(A))
        # The commutator itself, zero to rounding exactly where the parts
        # are found to commute.
        N = Quadratics._orthonormalize(B.to(rnd(rng, Complex{T}, m, 2)))
        Δ = Array(last(Quadratics._spanProducts(R, side, N, false)))
        @test commutes ? norm(Δ) <= tol * scale : norm(Δ) > sqrt(tol) * scale
        # A span's stored products against the dense A: AP and CP of P, CiP
        # of iP, and Δ the rest of iP's rule rows, zero to rounding where it
        # is not kept.
        function agrees(S)
            P = Array(S.P)
            AP, AiP = A * embedded(rows(P)), A * embedded(rows(im .* P))
            rest = AiP[1:2m, :] - rows(im .* Array(S.AP))
            return norm(rows(S.AP) - AP[1:2m, :]) <= tol * scale &&
                   norm(Array(S.CP) - AP[2m+1:end, :]) <= tol * scale &&
                   norm(Array(S.CiP) - AiP[2m+1:end, :]) <= tol * scale &&
                   norm(S.Δ === nothing ? rest : rows(S.Δ) - rest) <=
                   tol * scale
        end
        v in (1, 4, 6) || continue
        # The products of two primaries, against the dense A.
        resetPortCounts!(rule)
        AP, CP, CiP, Δ = Quadratics._spanProducts(R, side, N, commutes)
        @test portCounts(rule) == (2, 2)
        dense, denseI = A * embedded(rows(N)), A * embedded(rows(im .* N))
        @test norm(rows(AP) - dense[1:2m, :]) <= tol * scale
        @test norm(Array(CP) - dense[2m+1:end, :]) <= tol * scale
        @test norm(Array(CiP) - denseI[2m+1:end, :]) <= tol * scale
        @test commutes ? Δ === nothing :
              norm(rows(Δ) - (denseI[1:2m, :] - rows(im .* AP))) <=
              tol * scale
        # The start: a column and its multiple by i make one primary.
        x = Quadratics._orthonormalize(B.to(rnd(rng, T, 2m, 1)))
        resetPortCounts!(rule)
        ix = B.to(T.(rows(im .* Quadratics._complexRows(x))))
        S, formed = Quadratics._spanStart(R, side, hcat(x, ix))
        @test formed == 1 && size(S.P, 2) == 1 && portCounts(rule) == (1, 1)
        S, formed = Quadratics._spanStart(
            R, side, Quadratics._orthonormalize(B.to(rnd(rng, T, 2m, 2))))
        @test formed == 2 && Quadratics._searchDimension(S) == 4
        # An expansion by two directions and the first's multiple by i: two
        # primaries, orthonormal, the products the dense A's.
        d = rnd(rng, T, 2m, 2)
        directions = B.to(hcat(d, T.(rows(im .* Quadratics._complexRows(
            d[:, 1:1])))))
        resetPortCounts!(rule)
        S, _, formed = Quadratics._expanded(R, side, S, nothing, directions)
        @test formed == 2 && size(S.P, 2) == 4 && portCounts(rule) == (2, 2)
        P = Array(S.P)
        @test norm(P' * P - I) <= 100 * eps(T) && agrees(S)
        basis = hcat(rows(P), rows(im .* P))         # [P iP], orthonormal
        AB = A * embedded(basis)
        H, CV = Quadratics._projection(S, nothing, side)
        @test norm(H - basis' * AB[1:2m, :]) <= tol * scale
        @test norm(Array(CV) - AB[2m+1:end, :]) <= tol * scale
        c = normalize(randn(rng, 8))
        u, Au = Quadratics._combination(R, side, S, nothing, T.(c))
        @test norm(vec(Array(u)) - vec(embedded(basis * c))) <= tol
        @test norm(vec(Array(Au)) - AB * c) <= tol * scale
        # A restart from three coefficient vectors, the third the second's
        # multiple by i: their complex span, two primaries, holding them.
        keep = Matrix(qr(randn(rng, 8, 2)).Q)
        keep = hcat(keep, vcat(-keep[5:8, 2], keep[1:4, 2]))
        S₂ = Quadratics._spanRestarted(S, T.(keep))
        @test size(S₂.P, 2) == 2
        P₂ = Array(S₂.P)
        basis₂ = hcat(rows(P₂), rows(im .* P₂))
        @test norm(P₂' * P₂ - I) <= 100 * eps(T)
        kept = basis * keep
        @test norm(kept - basis₂ * (basis₂' * kept)) <= 100 * eps(T)
        AB₂ = A * embedded(basis₂)
        H₂, CV₂ = Quadratics._projection(S₂, nothing, side)
        @test norm(H₂ - basis₂' * AB₂[1:2m, :]) <= tol * scale
        @test norm(Array(CV₂) - AB₂[2m+1:end, :]) <= tol * scale
        @test agrees(S₂)
        c₂ = normalize(randn(rng, 4))
        u, Au = Quadratics._combination(R, side, S₂, nothing, T.(c₂))
        @test norm(vec(Array(Au)) - AB₂ * c₂) <= tol * scale
        # A deflated restart with a cluster of three package vectors keeps
        # its four vectors and two of the cluster's, unless `room` caps them:
        # each brings its multiple by i under the span.
        if v == 1
            S₅, _ = Quadratics._spanStart(
                R, side, Quadratics._orthonormalize(B.to(rnd(rng, T, 2m, 5))))
            H₅, CV₅ = Quadratics._projection(S₅, nothing, side)
            Q₁ = Matrix(qr(randn(rng, m, 3)).Q)
            border = (T.(Array(CV₅)' * Q₁), T.(sort(randn(rng, 3))))
            Z = B.to(T.(1e-3 .* randn(rng, m, 10)))
            restarted(room) = Quadratics._searchDimension(first(
                Quadratics._davidsonRestart(S₅, nothing, (H₅ + H₅') / 2,
                                            CV₅, Z, zero(T), 4; border,
                                            room)))
            @test restarted(2) == 4 && restarted(typemax(Int)) > 8
        end
        # The method, with the span and without it, and restarted with it.
        λmin, width = minimum(λ), Float64(maximum(abs, λ))
        for (complexSpan, basisSize) in ((false, 30), (true, 30), (true, 10))
            check = definiteCheck(q; method = TwoPathDavidson(
                T; tolerance = 1e-10, complexSpan, basisSize),
                rng = Xoshiro(5))
            @test within(check.λ, λmin; atol = 1e-7 * width)
            @test check.status === :converged && check.residual <= 1e-9
        end
    end
    # A rule's own parameter improper (its products do not commute with i),
    # and a real rule block beside the complex one (i is not defined there).
    improper = photonicData(rng, 6; shift = 0.6, improper = true)
    m₃ = 4
    Θ₃ = zeros(m₃, 2, 2)
    Θ₃[:, 1, 1] .= 1 .+ rand(rng, m₃)
    Θ₃[:, 2, 2] .= 0.3 .* randn(rng, m₃)
    beside = merge(data, (sizes = [6, 6, m₃],
                          fields = [:complex, :real, :real],
                          b = vcat(data.b, complex.(randn(rng, m₃))),
                          D = vcat(data.D, zeros(m₃)),
                          rules = [data.rules...,
                                   (block = 3, Θ = Θ₃,
                                    L = [randn(rng, m₃, m₃) ./ 2],
                                    K = nothing)]))
    for inert in (improper, beside)
        qi = B.to(mixedQuadratic(inert, T; factorization = false))
        @test !Quadratics._hasComplexSpan(Quadratics._realification(qi))
        plain, spanned = (definiteCheck(qi; method = TwoPathDavidson(
                              T; tolerance = 1e-10, complexSpan),
                                        rng = Xoshiro(5))
                          for complexSpan in (false, true))
        @test isequal(plain.λ, spanned.λ) &&
              isequal(Array(plain.w), Array(spanned.w))
    end
end

# =============================================================================
# The complex-path oracle with rules
# =============================================================================

# A complex field with its rule beside a complex auxiliary block: the
# realification of the complex quadratic, `realified(qc)`, is the mixed one
# of the same data with every block complex, and must agree with qc on every
# value, solve and eigenvalue, the counts doubled. Its eliminations are
# proper at every pixel (each complex coordinate's two rows pivot as a
# pair), so a rule that factors proper parameters only still counts.
DEBUGGING &&
@testset "the complex-path oracle with rules ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    rng = MersenneTwister(31)
    data = photonicData(rng, 5; shift = 0.5, density = :complex)
    _, _, λR = denseProblem(data)
    for wrap in (identity, ProperOnlyRule)
        qc = B.to(complexQuadratic(data, T; wrap))
        qr = realified(qc)
        @test isMixed(qr) && eltype(qr) == T && qr.n == 2 * qc.n
        qm = B.to(mixedQuadratic(data, T; wrap))
        @test Array(homogeneousMatrix(qr)) ≈ Array(homogeneousMatrix(qm))
        realification = Quadratics._realification(qr)
        @test all(realification.ruleStructure.properPixels[1])
        z = B.to(rnd(rng, Complex{T}, qc.n))
        x = realified(qc, z)
        scale = normBound(qc) * (1 + norm(z))^2
        @test within(evaluate(qr, x), evaluate(qc, z); atol = tol * scale)
        @test Array(coordinates(qc, applyA(qr, x))) ≈ Array(applyA(qc, z))
        sc, sr = solve(qc), solve(qr)
        @test Array(coordinates(qc, sr.x)) ≈ Array(sc.x) rtol = sqrt(tol)
        counted(q) = solve(q; method = DirectSolve(T; statusCounts = true))
        @test counted(qr).negativeCount == 2 * counted(qc).negativeCount ==
              count(<(0), λR)
        ec = definiteCheck(qc; method = DirectEigen(T))
        er = definiteCheck(qr; method = DirectEigen(T))
        @test within(er.λ, ec.λ; atol = sqrt(tol) * normBound(qc))
        @test within(er.λ, minimum(λR); atol = sqrt(tol) * normBound(qc))
    end
end

# =============================================================================
# A rule that factors proper parameters only
# =============================================================================

# A rule that factors proper parameters only beside a real density: the
# density's rows join the small set (`ruleSchurLimit`), so the rule's
# reduced parameter stays proper and factors, and every direct method
# counts, the solve exact (developer notes §11, "Counts at an improper
# reduced parameter"). With a limit below their number they are eliminated:
# the solve takes MINRES on the rule's block and the counts refuse, naming
# the limit. The counts at shifts between the dense eigenvalues, against
# them, and at both a definite and an indefinite rule block.
DEBUGGING &&
@testset "a rule that factors proper parameters only, on mixed layouts \
          ($(B.name))" for B in BACKENDS
    for (c, shift) in enumerate((2.0, -0.5))
        rng = MersenneTwister(40 + c)
        data = photonicData(rng, 5; shift)
        A, ℓ, λ = denseProblem(data)
        λmin, width = Float64(minimum(λ)), Float64(maximum(abs, λ))
        κ = Float64(maximum(abs, λ) / minimum(abs, λ))
        q = B.to(mixedQuadratic(data; wrap = ProperOnlyRule))
        R = Quadratics._realification(q)
        forced = Quadratics._forcedRows(R)
        @test forced.count == 5 && forced.rules == [true]
        @test Array(forced.rows) == vcat(falses(10), trues(5))
        stationary = A \ ℓ
        exact = solve(q; method = DirectSolve(statusCounts = true))
        @test norm(BigFloat.(Array(exact.x)) - stationary) <=
              100 * eps() * κ * norm(stationary)
        @test exact.negativeCount == count(<(0), λ)
        @test exact.status === (λmin > 0 ? :converged : :notConcave)
        check = definiteCheck(q; method = DirectEigen())
        @test within(check.λ, λmin; atol = 1e-13 * width)
        @test check.bracket[1] <= λmin + 1e-13 * width &&
              check.bracket[2] >= λmin - 1e-13 * width
        @test check.negativeCount == count(<(0), λ)
        @test definiteCheck(q; method = InertiaCount()).status ===
              (λmin > 0 ? :definite : :notConcave)
        systems = Quadratics._ShiftedSystems(R, InertiaCount(), Workspace())
        values = sort(Float64.(λ))
        shifts = vcat(values[1] - 1, (values[1:end-1] .+ values[2:end]) ./ 2,
                      values[end] + 1)
        @test all(σ -> Quadratics._certainValue(
                           Quadratics._countBelow(systems, σ)) ==
                       count(<(σ), λ), shifts)
        @test Quadratics._defaultEigenMethod(q) isa DirectEigen
        # ShiftInvertDavidson factors the rule at its shifts too, and counts
        # a certified bracket; below the rows' number it counts nothing, and
        # its bracket is products'.
        inverted = definiteCheck(q; method = ShiftInvertDavidson(
            tolerance = 1e-10))
        @test within(inverted.λ, λmin; atol = 1e-9 * width)
        @test isfinite(inverted.bracket[1]) &&
              inverted.bracket[1] <= λmin + 1e-12 * width &&
              inverted.bracket[2] >= λmin - 1e-12 * width
        @test inverted.details.innerIterations == 0 &&
              inverted.details.borderIterations == 0 &&
              inverted.details.factorizations > 0
        limited = definiteCheck(q; method = ShiftInvertDavidson(
            tolerance = 1e-10, ruleSchurLimit = 4))
        @test limited.bracket[1] == -Inf && limited.details.counts == 0
        @test within(limited.λ, λmin; atol = 1e-7 * width)
        # Below their number the density is eliminated: MINRES, no counts.
        err = try
            definiteCheck(q; method = DirectEigen(ruleSchurLimit = 4))
        catch caught
            caught
        end
        @test err isa RuleUnsupportedError
        message = sprint(showerror, err)
        @test occursin("ProperOnlyRule", message) &&
              occursin("ruleSchurLimit = 4", message) &&
              occursin("SplitLanczos", message)
        minres = solve(q; method = DirectSolve(statusCounts = true,
                                               ruleSchurLimit = 4))
        @test minres.negativeCount === nothing
        @test norm(BigFloat.(Array(minres.x)) - stationary) <=
              1e-10 * norm(stationary)
    end
    # A diagonal that differs between a complex coordinate's two rows makes
    # the rule's parameter improper by itself, with no real coordinate: no
    # rows keep it proper, whatever the limit.
    rng = MersenneTwister(41)
    complexData = photonicData(rng, 4; shift = 2.0, density = :complex)
    rows = 2 * sum(complexData.sizes)
    DRows = zeros(rows)
    DRows[1] = 0.25                   # the real row of the rule's pixel 1
    skewed = merge(complexData, (DRows = DRows,))
    qs = B.to(mixedQuadratic(skewed; wrap = ProperOnlyRule))
    @test Quadratics._forcedRows(Quadratics._realification(qs)) === nothing
    err = try definiteCheck(qs; method = DirectEigen()) catch caught; caught end
    @test err isa RuleUnsupportedError &&
          occursin("its block's diagonal is improper", sprint(showerror, err))
    @test Quadratics._defaultEigenMethod(qs) isa CertifiedDavidson
    As, ℓs, _ = denseProblem(skewed)
    @test norm(BigFloat.(Array(solve(qs).x)) - As \ ℓs) <=
          1e-10 * norm(As \ ℓs)
    # Without it the same quadratic counts, with no rows forced.
    qp = B.to(mixedQuadratic(complexData; wrap = ProperOnlyRule))
    _, _, λp = denseProblem(complexData)
    @test Quadratics._forcedRows(Quadratics._realification(qp)) === nothing
    @test Quadratics._defaultEigenMethod(qp) isa DirectEigen
    @test within(definiteCheck(qp; method = DirectEigen()).λ,
                 Float64(minimum(λp)); atol = 1e-10)
    # A stored improper part makes the rule's own parameter improper: refused
    # at any limit, solved by MINRES.
    improper = photonicData(rng, 4; shift = 2.0, improper = true)
    qi = B.to(mixedQuadratic(improper; wrap = ProperOnlyRule))
    @test Quadratics._forcedRows(Quadratics._realification(qi)) === nothing
    @test_throws RuleUnsupportedError definiteCheck(
        qi; method = DirectEigen(ruleSchurLimit = 10^6))
    Ai, ℓi, _ = denseProblem(improper)
    @test norm(BigFloat.(Array(solve(qi).x)) - Ai \ ℓi) <=
          1e-10 * norm(Ai \ ℓi)
end

# Each pixel touched by a proper component (a complex–complex pair, blocks 2
# and 3, block 3 on the rule's port 2, its pivots paired by the phases) and
# an improper one (a real density, block 4, on port 2 too): the density's
# rows alone join the small set, and the pair's eliminations stay proper
# beside them. The plain realification pairs no pivots: every row that
# touches the rule joins it there, with the same counts. In the reference's
# format.
function mixedPixelData(rng, m)
    data = phasedRuleData(rng, m)
    density = (k = 1, l = 4, rows = collect(1:m), cols = collect(1:m),
               ξ = 0.5 .* randn(rng, ComplexF64, m), ports = (2, 1))
    return merge(data, (sizes = [m, m, m, m],
                        fields = [:complex, :complex, :complex, :real],
                        b = vcat(data.b, complex.(randn(rng, m))),
                        D = vcat(data.D, 1 .+ rand(rng, m)),
                        couplings = vcat(data.couplings, [density])))
end

DEBUGGING &&
@testset "a pixel with a proper and an improper component \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    m = 4
    data = mixedPixelData(MersenneTwister(77), m)
    A, ℓ, λ = denseProblem(data)
    λmin, width = minimum(λ), Float64(maximum(abs, λ))
    stationary = A \ ℓ
    q = B.to(mixedQuadratic(data, T; wrap = ProperOnlyRule))
    R = Quadratics._realification(q)
    plain = Quadratics._realification(q; phases = false)
    @test Quadratics._forcedRows(R).count == m
    @test Array(Quadratics._forcedRows(R).rows) ==
          vcat(falses(6m), trues(m))
    @test Quadratics._forcedRows(plain).count == 5m
    x = BigFloat.(Array(solve(q).x))
    @test norm(x - stationary) <= sqrt(tol) * norm(stationary)
    counted = solve(q; method = DirectSolve(T; statusCounts = true))
    @test counted.negativeCount == count(<(0), λ)
    for structure in (q, plain)
        check = definiteCheck(structure; method = DirectEigen(T))
        @test within(check.λ, λmin; atol = sqrt(tol) * width)
        @test check.bracket[1] <= λmin + sqrt(tol) * width
        @test check.negativeCount == count(<(0), λ)
    end
end

# =============================================================================
# Phase-normalized pairs beside a rule
# =============================================================================

DEBUGGING &&
@testset "phase-normalized pairs beside a rule ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    tol = tolerance(T)
    rng = MersenneTwister(71)
    data = phasedRuleData(rng, 5)
    A, ℓ, λ = denseProblem(data)
    width = Float64(maximum(abs, λ))
    stationary = A \ ℓ
    for wrap in (identity, ProperOnlyRule)
        q = B.to(mixedQuadratic(data, T; wrap))
        R = Quadratics._realification(q)
        plain = Quadratics._realification(q; phases = false)
        @test phaseNormalized(R) &&
              length(R.pointwise.phases.paired) == 10
        @test all(Array(R.ruleStructure.properPixels[1]))
        @test plain.ruleStructure.properPixels[1] === nothing
        x = BigFloat.(Array(solve(q).x))
        @test norm(x - stationary) <= sqrt(tol) * norm(stationary)
        counted = solve(q; method = DirectSolve(T; statusCounts = true))
        @test counted.negativeCount == count(<(0), λ)
        e = definiteCheck(q; method = DirectEigen(T))
        @test within(e.λ, minimum(λ); atol = sqrt(tol) * width)
        @test e.bracket[1] <= minimum(λ) + sqrt(tol) * width
        # The plain realification pairs no pivots, so a rule that factors
        # proper parameters only keeps its reduced parameter proper by the
        # pairs' rows in the small set, and counts the same.
        @test within(definiteCheck(plain; method = DirectEigen(T)).λ,
                     e.λ; atol = sqrt(tol) * width)
        @test Quadratics._forcedRows(R) === nothing
        wrap === ProperOnlyRule &&
            @test Quadratics._forcedRows(plain).count == 20
    end
end

# =============================================================================
# What is refused
# =============================================================================

DEBUGGING &&
@testset "rules on mixed layouts: what is refused" begin
    m = 3
    rng = MersenneTwister(51)
    complexRule = DensePortRule(randn(rng, ComplexF64, m, m))
    realRule = DensePortRule(randn(rng, m, m))
    ϑc = PortParameter(randomPortBlocks(rng, ComplexF64, m, 2))
    ϑr = PortParameter(randomPortBlocks(rng, Float64, m, 2))
    K = zeros(ComplexF64, m, 2, 2)
    K[:, 1, 2] .= K[:, 2, 1] .= 0.5
    mixed(rules) = Quadratic(3m; blockSizes = [m, m],
                             fields = [:complex, :real], rules)
    # A complex rule needs a complex block, an improper part a complex block
    # of a mixed quadratic.
    @test_throws ArgumentError mixed(RuleTerm(2, complexRule, ϑc))
    @test_throws ArgumentError mixed(RuleTerm(2, realRule,
                                              ImproperParameter(ϑr, K)))
    @test_throws ArgumentError Quadratic{ComplexF64}(
        m; rules = RuleTerm(1, complexRule, ImproperParameter(ϑc, K)))
    # An improper part over the rule's ports, symmetric, of the parameter's
    # size, and not itself improper.
    @test_throws DimensionMismatch mixed(RuleTerm(1, complexRule,
        ImproperParameter(ϑc, zeros(ComplexF64, m, 3, 3))))
    asymmetric = copy(K)
    asymmetric[1, 1, 2] = 2
    @test_throws ArgumentError ImproperParameter(ϑc, asymmetric)
    @test_throws DimensionMismatch ImproperParameter(
        ϑc, zeros(ComplexF64, m + 1, 2, 2))
    @test_throws ArgumentError ImproperParameter(ImproperParameter(ϑc, K), K)
    # What is accepted: a real rule on the real block beside a complex one
    # with its improper part, which the quadratic stores in Complex{T}.
    q = mixed([RuleTerm(1, complexRule, ImproperParameter(ϑc, K)),
               RuleTerm(2, realRule, ϑr)])
    @test isMixed(q) && length(q.rules) == 2
    @test q.rules[1].ϑ isa ImproperParameter &&
          eltype(q.rules[1].ϑ.K) == ComplexF64
    @test eltype(q.rules[2].ϑ.blocks) == Float64
    @test occursin("ImproperParameter", sprint(show, q.rules[1].ϑ))
end

# =============================================================================
# Sums and placement
# =============================================================================

# A weighted sum of mixed quadratics with the same rules: the rule's
# parameters combine, the improper parts with them (a term without one
# counts as zero), and the sum's homogeneous matrix is the weighted sum of
# the terms' references.
DEBUGGING &&
@testset "mixed sums with rules ($(B.name))" for B in BACKENDS
    rng = MersenneTwister(61)
    data₁ = mixedData(rng, Float64; rules = true, rows = false)
    # The same rules (their ports) at other parameters, one without its
    # improper part.
    rules₂ = [merge(rule, (Θ = randomPortBlocks(rng, eltype(rule.Θ),
                                                 size(rule.Θ, 1),
                                                 size(rule.Θ, 2)),
                           K = nothing))
              for rule in data₁.rules]
    data₂ = merge(data₁, (c = 0.3, rules = rules₂, D = data₁.D .* 2))
    Q₁, M₁ = denseMixed(data₁)
    Q₂, M₂ = denseMixed(data₂)
    q₁ = B.to(mixedQuadratic(data₁))
    q₂ = B.to(mixedQuadratic(data₂))
    α = [0.7, -1.3]
    total = weightedSum(α, [q₁, q₂])
    @test isMixed(total)
    expected = α[1] .* Q₁ .+ α[2] .* Q₂
    scale = maximum(abs(α[1]) .* M₁ .+ abs(α[2]) .* M₂)
    @test maximum(abs, BigFloat.(Array(homogeneousMatrix(total))) -
                       expected) <= 1e3 * eps() * scale
    complexBlocks = findall(==(:complex), data₁.fields)
    complexTerm = only(term for term in total.rules
                       if only(term.blocks) in complexBlocks)
    @test complexTerm.ϑ isa ImproperParameter
    # Into a destination of the sum's structure, by its plan.
    plan = sumPlan([q₁, q₂])
    dest = weightedSum([1.0, 1.0], plan)
    weightedSum!(dest, α, plan)
    @test Array(homogeneousMatrix(dest)) == Array(homogeneousMatrix(total))
    # A dest of the sum's structure (a sum of two terms, their groups side
    # by side) whose parameter there has no improper part cannot hold the
    # sum's K: it is refused (until the review it took the proper part and
    # dropped K, silently). One with an improper part holds a sum of terms
    # without K, its K emptied (until the review that threw).
    proper = weightedSum([1.0, 1.0], [q₂, q₂])
    @test_throws "has no improper part" weightedSum!(proper, α, [q₁, q₂])
    emptied = weightedSum!(weightedSum([1.0, 1.0], [q₁, q₂]), α, [q₂, q₂])
    @test maximum(abs, BigFloat.(Array(homogeneousMatrix(emptied))) -
                       sum(α) .* Q₂) <= 1e3 * eps() * sum(abs, α) * maximum(M₂)
    @test isempty(only(term for term in emptied.rules
                       if term.ϑ isa ImproperParameter).ϑ.K)
    # A dest of another element type takes the sum through a fresh
    # parameter, copied over: a proper one into an improper parameter
    # empties its K.
    ϑ = complexTerm.ϑ
    fresh = Quadratics._parameterAs(ComplexF32, ϑ, nothing)
    @test isempty(Quadratics._copyParameter!(fresh, ϑ.proper).K) &&
          Array(fresh.proper.blocks) == ComplexF32.(Array(ϑ.proper.blocks))
end

# A complex quadratic with its rule embedded onto the complex block of a
# mixed layout adds what its realification would.
DEBUGGING &&
@testset "a complex quadratic with a rule embedded into a mixed layout \
          ($(B.name))" for B in BACKENDS
    rng = MersenneTwister(71)
    data = photonicData(rng, 4; density = :complex)
    qc = B.to(complexQuadratic(data))
    sizes, fields = [3, 4, 4], [:real, :complex, :complex]
    embedded = embed(qc, sizes, [2, 3]; fields)
    @test isMixed(embedded)
    qr = realified(qc)
    rows = 3 .+ (1:qr.n)
    E = Array(homogeneousMatrix(embedded))
    R = Array(homogeneousMatrix(qr))
    @test E[1 .+ rows, 1 .+ rows] ≈ R[2:end, 2:end]
    @test norm(E[2:4, :]) == 0
    @test E[1 .+ rows, 1] ≈ R[2:end, 1]
    x = randn(rng, embedded.n)
    @test evaluate(embedded, B.to(x)) ≈ evaluate(qr, B.to(x[rows]))
end

# =============================================================================
# The Lagrangian with rule families on a mixed layout
# =============================================================================

# The photonic program on a mixed layout: the field (block 1, complex) with
# its rule (`wrap` of it, shared by the objective and the families), the
# local families on it (complex, their functions reading the field's
# coordinates), and a binary family on a real block (block 2) coupled to
# the field. Against the same program with the rule written as a factor
# group, which the plain direct methods solve on the realification.
function mixedLocalProgram(seed; m = 6, n₂ = 4, rule = true,
                           factorization = true, wrap = identity)
    rng = Xoshiro(seed)
    T = ComplexF64
    G₀ = 0.5 .* rnd(rng, T, m, m) ./ sqrt(m)
    port = wrap(DensePortRule(G₀; factorization))
    ϑobj = randomPortBlocks(rng, T, m, 2; scale = 0.2)
    k = min(m, n₂)
    coupling = PointwiseCoupling(2, 1, 1:k, 1:k, 0.3 .* rnd(rng, T, k))
    s, β = 0.3 .* rnd(rng, T, m + n₂), T(0.4)
    common = (c = randn(rng), b = vcat(rnd(rng, T, m), randn(rng, n₂)),
              D = 2 .+ rand(rng, m + n₂), couplings = coupling,
              blockSizes = [m, n₂], fields = [:complex, :real])
    rows = 2m + n₂
    objective = rule ?
        Quadratic(rows; common..., lowRank = LowRank(s, β),
                  rules = RuleTerm(1, port, PortParameter(ϑobj))) :
        Quadratic(rows; common...,
                  lowRank = [LowRank(s, β),
                             LowRank{T}(hcat(Matrix{T}(I, m, m), Matrix(G₀')),
                                        zeros(T, 2m), portCore(ϑobj);
                                        support = [1])])
    families = [localFamily(rng, T, m, port, G₀; rule,
                            weights = 0.5 .+ rand(rng, m)),
                localFamily(rng, T, m, port, G₀; rule,
                            weights = 0.5 .+ rand(rng, m)),
                binaryFamily(Float64, n₂; weights = 0.5 .+ rand(rng, n₂),
                             into = [2])]
    return objective, families
end

@testset "a mixed rule Lagrangian against the factor group's form \
          (factorization = $factorization)" for factorization in (true, false)
    rng = Xoshiro(801)
    rows = 16
    W = randn(rng, rows, 2)
    ruled, grouped = map((true, false)) do rule
        objective, families = mixedLocalProgram(800; rule, factorization)
        L = Lagrangian(objective, families; multipliers = [0.3, -0.2, 0.5],
                       evalSlots = 2, wallCapacity = 2)
        compress!(L; families = [1])
        m = multipliers(L, 1)
        m[1:4] .= [0.25, -0.15, 0.6, 0.1]
        setMultipliers!(L, 1, m)
        addWallSource!(L, W[:, 1]; μ = 0.2)
        addWallSource!(L, W[:, 2]; μ = 0.1)
        L
    end
    c, cᵍ = solved!(ruled, 1), solved!(grouped, 1)
    @test c.status === cᵍ.status === :converged
    tolerance = 1e4 * eps()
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
        E, Eᵍ = errors!(zeros(count, 3), ruled, 1, f),
                errors!(zeros(count, 3), grouped, 1, f)
        @test norm(E - Eᵍ) <= tolerance * max(1, norm(Eᵍ))
    end
    g, gᵍ = gradient!(zeros(6), ruled, 1), gradient!(zeros(6), grouped, 1)
    @test norm(g - gᵍ) <= tolerance * max(1, norm(gᵍ))
    H, Hᵍ = columnsHessian(ruled, 1), columnsHessian(grouped, 1)
    @test norm(H - Hᵍ) <= tolerance * norm(Hᵍ)
    # The slot's checks: by counts with the improper factorization, from
    # products either way.
    λmin = eigmin(Symmetric(-homogeneousMatrix(quadratic(grouped, 1))[
        2:end, 2:end]))
    if factorization
        check = definiteCheck!(ruled, 1; method = DirectEigen())
        @test check.λ ≈ λmin rtol = 1e-8
    else
        @test_throws RuleUnsupportedError definiteCheck!(
            ruled, 1; method = DirectEigen())
    end
    check = definiteCheck!(ruled, 1; method = TwoPathDavidson(
        tolerance = 1e-10))
    @test check.λ ≈ λmin rtol = 1e-7
end

# The Lagrangian's default check, chosen before any slot exists: DirectEigen
# where the rule on the complex block factors improper parameters, and the
# composite where it factors proper parameters only (a slot's eliminations
# of the real block make its parameter improper, and the rows that keep it
# proper are not known before a slot is assembled) or is known by its
# products. A slot's DirectEigen counts with the real block's rows in the
# small set, and refuses with a ruleSchurLimit below their number.
DEBUGGING &&
@testset "a mixed rule Lagrangian's default definite check" begin
    methods = map(((true, identity), (true, ProperOnlyRule),
                   (false, identity))) do (factorization, wrap)
        objective, families = mixedLocalProgram(800; factorization, wrap)
        Lagrangian(objective, families;
                   multipliers = [0.3, -0.2, 0.5]).eigenMethod
    end
    @test methods[1] isa DirectEigen && methods[2] isa CertifiedDavidson &&
          methods[3] isa CertifiedDavidson
    ruled, grouped = map((ProperOnlyRule, nothing)) do wrap
        objective, families = wrap === nothing ?
            mixedLocalProgram(800; rule = false) :
            mixedLocalProgram(800; wrap)
        L = Lagrangian(objective, families; multipliers = [0.3, -0.2, 0.5])
        solved!(L, 1)
        L
    end
    λmin = eigmin(Symmetric(-homogeneousMatrix(quadratic(grouped, 1))[
        2:end, 2:end]))
    @test definiteCheck!(ruled, 1; method = DirectEigen()).λ ≈ λmin rtol = 1e-12
    @test_throws RuleUnsupportedError definiteCheck!(
        ruled, 1; method = DirectEigen(ruleSchurLimit = 3))
    @test definiteCheck!(ruled, 1).λ ≈ λmin rtol = 1e-7
end
