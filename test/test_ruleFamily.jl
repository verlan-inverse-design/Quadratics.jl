# A rule family, the constraints on a port rule's ports one at each of its
# pixels (RuleFamily, src/qcqp/families/rule.jl), and its lifted copies (a
# LiftedFamily of it, whose terms through the rule are a rule over variable
# fields; developer notes §11, "A rule family and its lifted copies"),
# against the copies formed densely from first principles in BigFloat, from
# the port matrices. Up the chain, in the standard tier: a lift in a
# Lagrangian, its slot's quadratic one rule over every field, solved by
# conjugate gradients and checked by preconditioned Lanczos against the
# dense system. In the debugging tier: the representative and the combine
# rule; every family's point errors, pairings, cross pairings, derivatives
# and gradient norms in the Lagrangian; the copies at lifted points; the
# kinds, labels and refusals. Two shapes: the toy's (r = 2 ports, m + 1 = 3
# fields of 5 pixels, x the rule's block alone) and one with r = 3 ports,
# m + 1 = 4 fields of 4 pixels and a package block of x before the rule's;
# in both, copies reach across fields between theirs.

using Quadratics: RuleFamily, LiftedFamily, errorsAlong!, gradientNorms!,
    crossPairings!

# Q̂ᵢ = [cᵢ conj(bᵢ)eᵢᵀ; bᵢeᵢ −Aᵢ] of a rule family's constraint i on its
# homogeneous variable (1, x), Aᵢ = Σⱼₗ Lⱼᴴeᵢ Θ[i, j, l] eᵢᵀLₗ (L₁ = I),
# entry by entry from the port matrices, with the magnitudes of each
# entry's terms.
function denseRuleStructure(data, i)
    (; c, b, Θ, ports) = data
    n, r = length(c), size(Θ, 2)
    W = all(A -> eltype(A) <: Real, (b, Θ, ports...)) ? BigFloat :
                                                        Complex{BigFloat}
    L = vcat([Matrix{W}(I, n, n)], [W.(Lⱼ) for Lⱼ in ports])
    Q, M = zeros(W, 1 + n, 1 + n), zeros(BigFloat, 1 + n, 1 + n)
    Q[1, 1], M[1, 1] = c[i], abs(big(c[i]))
    Q[1 + i, 1], Q[1, 1 + i] = b[i], conj(big(b[i]))
    M[1 + i, 1] = M[1, 1 + i] = abs(big(b[i]))
    for j in 1:r, l in 1:r
        term = conj.(L[j][i, :]) * transpose(big(Θ[i, j, l]) .* L[l][i, :])
        Q[2:end, 2:end] .-= term
        M[2:end, 2:end] .+= abs.(term)
    end
    return Q, M
end

# The lifted copies of a rule family's constraints between two columns, each
# as its homogeneous matrix on the family's variable (x of blocks `sizes`,
# the base on the last, then the fields' blocks),
# P̂ᵢ = ½(HₐᵀQ̂ᵢH_b + H_bᵀQ̂ᵢHₐ) with the maps of `columnMap` (helpers.jl),
# and the magnitudes of its entries' terms.
function denseRuleCopies(data, sizes, w, w′)
    n, nx = length(data.c), sum(sizes)
    at = [nx-n+1:nx]
    kind = w === nothing ? :point : w == w′ ? :square : :cross
    N = nx + (kind === :cross ? 2 : 1) * n
    Hₐ = kind === :point ? columnMap(n, 1, nx, N, at) :
                           columnMap(n, 1, nx, N, at; w, field = 1)
    H_b = columnMap(n, 1, nx, N, at; w = w′,
                    field = kind === :cross ? 2 : 1)
    return map(1:n) do i
        Q, M = denseRuleStructure(data, i)
        ((Hₐ' * Q * H_b + H_b' * Q * Hₐ) / 2,
         (abs.(Hₐ)' * M * abs.(H_b) + abs.(H_b)' * M * abs.(Hₐ)) / 2)
    end
end

# The two shapes: the pixels n, the ports r, x's blocks (the rule's last)
# and the copies, pairs (a, b) of columns, 0 the point's and f field f's.
const RULE_FAMILY_SHAPES = [
    (n = 5, r = 2, sizes = [5], fields = 2,
     copies = [(0, 1), (0, 2), (1, 1), (2, 2), (1, 2)]),
    (n = 4, r = 3, sizes = [2, 4], fields = 3,
     copies = [(0, 1), (0, 3), (2, 2), (1, 3), (2, 3)])]

# A rule family of real data on a DensePortRule of the shape's ports, its
# lifted copies along random directions on x, and the data, the rule and
# the directions. Each case is (name, family, its dense constraints, its
# blocks in the lifted variable [x; y¹; …; yᵐ], x's blocks and then each
# field's).
function ruleFamilies(rng, ::Type{RealT}, shape) where {RealT}
    (; n, r, sizes, fields, copies) = shape
    ports = [rnd(rng, RealT, n, n) ./ sqrt(n) for _ in 2:r]
    rule = DensePortRule(ports...)
    data = (c = rnd(rng, RealT, n), b = rnd(rng, RealT, n),
            Θ = randomPortBlocks(rng, RealT, n, r), ports)
    base = RuleFamily(rule, data.Θ; c = data.c, b = data.b,
                      label = :equality)
    nx, Kx = sum(sizes), length(sizes)
    ws = [rnd(rng, RealT, nx) for _ in 1:fields]
    cases = Any[("base", base, [denseRuleStructure(data, i) for i in 1:n],
                 [Kx])]
    for (a, b) in copies
        w = a == 0 ? nothing : ws[a]
        family = LiftedFamily(base, w, ws[b]; blockSizes = sizes, at = [Kx])
        blocks = [1:Kx; (a == 0 ? Int[] : [Kx + a]); (a == b ? Int[] :
                                                       [Kx + b])]
        push!(cases, ("($a, $b)", family,
                      denseRuleCopies(data, sizes, w, ws[b]), blocks))
    end
    return (; cases, data, rule, ws)
end

DEBUGGING &&
@testset "a rule family and its lifted copies: the representative, the \
          combine rule and the fixed columns against the copies formed \
          densely ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(1701)
    tol = 1e2 * eps(T)
    for shape in RULE_FAMILY_SHAPES
        (; cases, data) = ruleFamilies(rng, T, shape)
        # The Gram of the ports' rows at each pixel, against the matrices'.
        G = first(cases)[2].errors!.data.G
        L = vcat([Matrix{T}(I, shape.n, shape.n)], data.ports)
        @test all(abs(G[i, j, l] - dot(L[l][i, :], L[j][i, :])) <=
                  tol * dot(abs.(L[j][i, :]), abs.(L[l][i, :]))
                  for i in 1:shape.n, j in 1:shape.r, l in 1:shape.r)
        for (name, built, dense, _) in cases
            family = B.to(built)
            n = family.count
            @test n == length(dense) &&
                  (name == "base" ? family isa RuleFamily :
                                    family isa LiftedFamily)
            reference, terms = weighted(dense, ones(n))
            found, _ = exactly(() -> denseHomogeneous(family.representative),
                               T)
            @test all(abs.(found .- reference) .<= tol .* terms)
            r, r′ = rnd(rng, T, n), rnd(rng, T, n)
            R, Q = copy(family.representative), copy(family.representative)
            fixed(q) = [Array(group.U)[:, columns]
                        for (group, columns) in
                        zip(something(q.lowRank, ()),
                            something(family.fixedColumns, ()))]
            before = fixed(R)
            @test family.update!(R, B.to(r)) === R
            family.update!(Q, B.to(r′))
            reference, terms = weighted(dense, r)
            found, _ = exactly(() -> denseHomogeneous(R), T)
            @test all(abs.(found .- reference) .<= tol .* terms)
            @test fixed(R) == before && fixed(Q) == before
            @test B.name == "CPU" ||
                  only(R.rules).ϑ.blocks isa B.array
            # λR + νQ within the structure, into a third copy and into Q.
            λ, ν = T(0.7), T(-0.3)
            other, otherTerms = weighted(dense, r′)
            combined = λ .* reference .+ ν .* other
            scale = abs(λ) .* terms .+ abs(ν) .* otherTerms
            target = copy(family.representative)
            @test family.combine!(target, λ, R, ν, Q) === target
            found, _ = exactly(() -> denseHomogeneous(target), T)
            @test all(abs.(found .- combined) .<= tol .* scale)
            family.combine!(Q, λ, R, ν, Q)
            found, _ = exactly(() -> denseHomogeneous(Q), T)
            @test all(abs.(found .- combined) .<= tol .* scale)
            @test fixed(target) == before && fixed(Q) == before
        end
    end
end

DEBUGGING &&
@testset "a rule family and its lifted copies built from data on a device \
          ($(B.name), $T)" for B in BACKENDS[2:end], T in mixedTypes(B)
    # Built where their data live, as a program on a device builds them:
    # the rule, Θ, c and b on the device, the Gram formed there, and the
    # directions there or on the host, against the same dense copies.
    rng = Xoshiro(1706)
    tol = 1e2 * eps(T)
    n, r = 4, 2
    ports = [rnd(rng, T, n, n) ./ sqrt(n)]
    data = (c = rnd(rng, T, n), b = rnd(rng, T, n),
            Θ = randomPortBlocks(rng, T, n, r), ports)
    base = RuleFamily(B.to(DensePortRule(ports...)), B.to(data.Θ);
                      c = B.to(data.c), b = B.to(data.b), label = :equality)
    G = base.errors!.data.G
    L = vcat([Matrix{T}(I, n, n)], ports)
    @test G isa B.array &&
          all(abs(Array(G)[i, j, l] - dot(L[l][i, :], L[j][i, :])) <=
              tol * dot(abs.(L[j][i, :]), abs.(L[l][i, :]))
              for i in 1:n, j in 1:r, l in 1:r)
    w₁, w₂ = rnd(rng, T, n), rnd(rng, T, n)
    cases = (("base", base, [denseRuleStructure(data, i) for i in 1:n]),
             ("point", LiftedFamily(base, nothing, B.to(w₂)),
              denseRuleCopies(data, [n], nothing, w₂)),
             ("square, the device and the host",
              LiftedFamily(base, B.to(w₁), w₁),
              denseRuleCopies(data, [n], w₁, w₁)),
             ("cross", LiftedFamily(base, B.to(w₁), B.to(w₂)),
              denseRuleCopies(data, [n], w₁, w₂)))
    for (name, family, dense) in cases
        @test Quadratics._deviceArray(family.representative) isa B.array
        reference, terms = weighted(dense, ones(n))
        found, _ = exactly(() -> denseHomogeneous(family.representative), T)
        @test size(found) == size(reference) &&
              all(abs.(found .- reference) .<= tol .* terms)
    end
end

# A lift of a rule family in a Lagrangian on [x; y¹; …; yᵐ] (x's blocks,
# then each field's rule block): the objective a positive diagonal, a linear
# part, a factor group and a rule term on x's rule block, and the families
# of `ruleFamilies`, placed, at small multipliers of either sign.
function ruleLagrangian(rng, B, ::Type{T}, shape; K = 2) where {T}
    RealT = real(T)
    (; cases, rule) = ruleFamilies(rng, RealT, shape)
    (; n, r, sizes, fields) = shape
    layout = [sizes; fill(n, fields)]
    N, F = sum(layout), length(cases)
    objective = Quadratic{T}(N; blockSizes = layout, b = rnd(rng, T, N),
                             D = 30 .+ rand(rng, RealT, N),
                             lowRank = LowRank(rnd(rng, T, N), rnd(rng, T),
                                               RealT(0.5)),
                             rules = RuleTerm(length(sizes), rule,
                                              PortParameter(randomPortBlocks(
                                                  rng, T, n, r;
                                                  scale = 0.2))))
    families = [Quadratics._familyWith(family; into)
                for (_, family, _, into) in cases]
    λ = RealT.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(B.to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = K, solveMethod = ConjugateGradient(T))
    weights = [rnd(rng, RealT, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, weights[f]), 1:F)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    constraints = [placedConstraints(cases[f][3], L.objective.layout,
                                     L.into[f]) for f in 1:F]
    return (; L, constraints, λ, weights)
end

# A rule family of complex data in a complex Lagrangian, its own rule
# complex on one block beside a package block: its pairings, derivatives and
# gradient norms against its constraints formed densely.
function complexRuleFamilyChecks(rng, B, ::Type{T}; K, tol) where {T}
    RealT = real(T)
    n, r = 5, 2
    G₀ = rnd(rng, T, n, n) ./ sqrt(n)
    rule = DensePortRule(G₀)
    data = (c = rnd(rng, RealT, n), b = rnd(rng, T, n),
            Θ = randomPortBlocks(rng, T, n, r), ports = [G₀])
    family = RuleFamily(rule, data.Θ; c = data.c, b = data.b,
                        label = :inequality, into = [2])
    @test family isa RuleFamily{T}
    objective = Quadratic{T}(n + 3; blockSizes = [3, n],
                             b = rnd(rng, T, n + 3),
                             D = 30 .+ rand(rng, RealT, n + 3),
                             rules = RuleTerm(2, rule, PortParameter(
                                 randomPortBlocks(rng, T, n, r;
                                                  scale = 0.2))))
    L = Lagrangian(B.to(objective), [family]; multipliers = [RealT(0.05)],
                   evalSlots = 1, wallCapacity = K)
    updateRepresentative!(L, 1, rnd(rng, RealT, n))
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, n + 3)); μ = 0.2), 1:K)
    solved!(L, 1)
    constraints = placedConstraints(
        [denseRuleStructure(data, i) for i in 1:n], L.objective.layout, [2])
    xh, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, n + 3, 1 + K)
    ref = exactly(() -> denseOperations(constraints, xh, Y, Z), T)
    agrees(found, value, scale) =
        all(abs.(big.(Array(found)) .- value) .<= tol .* scale)
    P = pairings!(B.to(zeros(RealT, n, 1 + K, 1 + K)), L, 1, 1)
    @test agrees(P, ref.P, ref.Pterms)
    @test agrees(errorsAlong!(B.to(zeros(RealT, n, 1 + K)), L, 1, 1, B.to(Z)),
                 ref.dE, ref.dEterms)
    @test agrees(gradientNorms!(B.to(zeros(RealT, n, 1 + K)), L, 1, 1),
                 ref.N, ref.Nterms)
end

# The dense homogeneous matrix of a Lagrangian's slot: the objective's and
# the families' dense constraints, each weighted by its multiplier and its
# weights, with the magnitudes of each entry's terms.
function denseSlot(L, constraints, λ, weights, ::Type{T}) where {T}
    return exactly(T) do
        Q̂, M̂ = denseHomogeneous(L.objective)
        Q̂, M̂ = Matrix{Complex{BigFloat}}(Q̂), Matrix{BigFloat}(M̂)
        for f in eachindex(constraints), i in eachindex(weights[f])
            weight = big(λ[f]) * big(weights[f][i])
            Q̂ .+= weight .* constraints[f][i][1]
            M̂ .+= abs(weight) .* constraints[f][i][2]
        end
        Q̂, M̂
    end
end

@testset "a lift of a rule family in a Lagrangian: the slot's quadratic, \
          one rule over every field, solved by conjugate gradients and \
          checked by preconditioned Lanczos against the dense system \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(1702)
    tol = 1e2 * eps(real(T))
    shape = first(RULE_FAMILY_SHAPES)
    (; L, constraints, λ, weights) = ruleLagrangian(rng, B, T, shape)
    solved!(L, 1)
    # The objective and every family's term, the rule over every field
    # formed from the copies' blocks (the point's copy of the second field
    # across the first).
    @test only(quadratic(L, 1).rules).blocks == 1:1+shape.fields
    reference, terms = denseSlot(L, constraints, λ, weights, T)
    dense, _ = exactly(() -> denseHomogeneous(quadratic(L, 1)), T)
    @test all(abs.(dense .- reference) .<= tol .* terms)
    # The solve by conjugate gradients and the check by preconditioned
    # Lanczos (the default by the structure), against the dense system.
    A, b = -reference[2:end, 2:end], reference[2:end, 1]
    x, Ŷ = moments(L, 1)
    Ŵ = big.(Array(wallSources(L)[1]))
    @test relativeError(Array(x), A \ b) <= 1e-8 &&
          relativeError(Array(Ŷ), A \ Ŵ) <= 1e-8
    @test L.eigenMethod isa PreconditionedLanczos
    check = definiteCheck!(L, 1)
    λmin = minimum(eigvals(Hermitian(ComplexF64.(A))))
    @test definiteness(L, 1) === :verified && λmin > 0 &&
          check.bracket[1] <= λmin * (1 + 1e-8) &&
          λmin <= check.bracket[2] * (1 + 1e-8)
    @test certificates(L, 1).certified
end

DEBUGGING &&
@testset "a lift of a rule family in a Lagrangian: every family's point \
          errors, pairings, cross pairings, derivatives and gradient norms \
          against the copies formed densely ($(B.name), $T)" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(1705)
    RealT = real(T)
    tol = 1e2 * eps(RealT)
    K = 2
    for shape in RULE_FAMILY_SHAPES
        (; L, constraints, λ, weights) = ruleLagrangian(rng, B, T, shape; K)
        solved!(L, 1)
        @test only(quadratic(L, 1).rules).blocks ==
              length(shape.sizes) .+ (0:shape.fields)
        reference, terms = denseSlot(L, constraints, λ, weights, T)
        dense, _ = exactly(() -> denseHomogeneous(quadratic(L, 1)), T)
        @test all(abs.(dense .- reference) .<= tol .* terms)
        # Every family's operations at the slot's point and fields.
        xh, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
        Z = rnd(rng, T, size(Y, 1), 1 + K)
        for f in eachindex(L.families)
            count = L.families[f].count
            ref = exactly(() -> denseOperations(constraints[f], xh, Y, Z), T)
            agrees(found, value, scale) =
                all(abs.(big.(Array(found)) .- value) .<= tol .* scale)
            E = errors!(B.to(zeros(RealT, count, 1 + K)), L, 1, f)
            @test B.name == "CPU" || E isa B.array
            @test agrees(E, [ref.P[i, k, k] for i in 1:count, k in 1:1+K],
                         [ref.Pterms[i, k, k] for i in 1:count, k in 1:1+K])
            P = pairings!(B.to(zeros(RealT, count, 1 + K, 1 + K)), L, 1, f)
            @test agrees(P, ref.P, ref.Pterms)
            host = Array(P)
            @test host == permutedims(host, (1, 3, 2)) &&
                  [host[i, k, k] for i in 1:count, k in 1:1+K] == Array(E)
            cross = crossPairings!(zeros(RealT, K, K), L, 1, f)
            largest(A) = [maximum(abs.(A[:, 1 + k, 1 + l]))
                          for k in 1:K, l in 1:K]
            @test all(abs.(big.(cross) .- largest(ref.P)) .<=
                      tol .* largest(ref.Pterms))
            dE = errorsAlong!(B.to(zeros(RealT, count, 1 + K)), L, 1, f,
                              B.to(Z))
            @test agrees(dE, ref.dE, ref.dEterms)
            norms = gradientNorms!(B.to(zeros(RealT, count, 1 + K)), L, 1, f)
            @test agrees(norms, ref.N, ref.Nterms) && all(>=(0), Array(norms))
        end
    end
    # A rule family of complex data in a complex Lagrangian.
    T <: Complex && complexRuleFamilyChecks(rng, B, T; K, tol)
end

DEBUGGING &&
@testset "at a lifted point a rule family's copy is the scalars' product \
          times the constraint" begin
    rng = Xoshiro(1703)
    for shape in RULE_FAMILY_SHAPES
        (; cases, data, ws) = ruleFamilies(rng, Float64, shape)
        (; n, sizes) = shape
        nx = sum(sizes)
        x = randn(rng, nx)
        xR = big.(x[nx-n+1:nx])
        L = vcat([Matrix{BigFloat}(I, n, n)], [big.(Lⱼ) for Lⱼ in data.ports])
        q = [data.c[i] + 2 * data.b[i] * xR[i] -
             sum(dot(L[j][i, :], xR) * data.Θ[i, j, l] * dot(L[l][i, :], xR)
                 for j in eachindex(L), l in eachindex(L)) for i in 1:n]
        t = [dot(big.(w), big.(x)) for w in ws]
        for ((a, b), (_, family, dense, _)) in zip(shape.copies, cases[2:end])
            # The lifted variable: x, then the field of each column, y = x_R t.
            V = [big.(x); (a == 0 ? BigFloat[] : xR .* t[a]);
                 (a == b ? BigFloat[] : xR .* t[b])]
            factor = (a == 0 ? 1 : t[a]) * t[b]
            V̂ = [big(1); V]
            @test all(abs(V̂' * dense[i][1] * V̂ - factor * q[i]) <=
                      1e-60 * (abs.(V̂)' * dense[i][2] * abs.(V̂))
                      for i in 1:n)
            E = zeros(n, 1)
            family.errors!(E, Float64.(V), zeros(length(V), 0))
            @test all(abs(E[i, 1] - factor * q[i]) <=
                      1e2 * eps() * (abs.(V̂)' * dense[i][2] * abs.(V̂))
                      for i in 1:n)
        end
        # The base at x's rule block: qᵢ itself.
        E = zeros(n, 1)
        first(cases)[2].errors!(E, Float64.(xR), zeros(n, 0))
        @test E[:, 1] ≈ q rtol = 1e-12
    end
end

DEBUGGING &&
@testset "a rule family and its lifted copies: the kinds, the labels and \
          what is refused" begin
    rng = Xoshiro(1704)
    n = 4
    rule = DensePortRule(randn(rng, n, n))
    Θ = randomPortBlocks(rng, Float64, n, 2)
    equality = RuleFamily(rule, Θ; c = 1.0, b = randn(rng, n),
                          label = :equality)
    inequality = RuleFamily(rule, Θ; c = randn(rng, n), b = 0.5,
                            label = :inequality)
    @test equality isa RuleFamily && !(equality isa LiftedFamily) &&
          equality.count == n && only(equality.representative.rules).rule ===
                                 rule
    @test sprint(show, equality) ==
          "RuleFamily{Float64}($n equality constraints on blocks of sizes " *
          "[$n])"
    @test RuleFamily{Float32}(rule, Θ; label = :equality) isa
          RuleFamily{Float32}
    w, w′ = randn(rng, n), randn(rng, n)
    blocksOf(family) = family.representative.layout.sizes
    termOf(family) = only(family.representative.rules).blocks
    # The kinds, by their columns and rule terms: x, then the fields.
    point, square = LiftedFamily(equality, nothing, w),
                    LiftedFamily(equality, w, copy(w))
    cross = LiftedFamily(equality, w, w′)
    @test blocksOf(point) == [n, n] && termOf(point) == 1:2 &&
          blocksOf(square) == [n, n] && termOf(square) == 2:2 &&
          blocksOf(cross) == [n, n, n] && termOf(cross) == 2:3
    @test size(only(square.representative.rules).ϑ.blocks) == (n, 2, 2) &&
          size(only(cross.representative.rules).ϑ.blocks) == (n, 4, 4)
    @test square.representative.D === nothing &&
          point.representative.couplings === nothing
    @test sprint(show, cross) ==
          "LiftedFamily{Float64}($n equality constraints on blocks of " *
          "sizes [$n, $n, $n])"
    # x with a package block before the rule's: the point's copy over x's
    # last block and the field's.
    wide = LiftedFamily(equality, nothing, [randn(rng, 2); w];
                        blockSizes = [2, n], at = [2])
    @test blocksOf(wide) == [2, n, n] && termOf(wide) == 2:3
    # The labels: the base's for an equality and a column with itself; an
    # inequality between two columns needs its sign stated.
    @test cross.label === :equality &&
          LiftedFamily(inequality, w, w).label === :inequality
    @test_throws ArgumentError LiftedFamily(inequality, nothing, w)
    @test_throws ArgumentError LiftedFamily(inequality, w, w′)
    @test LiftedFamily(inequality, w, w′; label = :inequality).label ===
          :inequality
    # The directions are fixed columns, the written ones not; parts the data
    # leave zero are no part of the structure.
    @test cross.fixedColumns == [[1, 2], [2], [2]] &&
          point.fixedColumns == [[2]]
    bare = RuleFamily(rule, Θ; label = :equality)
    @test LiftedFamily(bare, w, w′).representative.lowRank === nothing &&
          bare.representative.c == 0
    # Refused: data that is not a rule family's, complex data's copies, and
    # a point's copy whose base block is not x's last.
    skew = copy(Θ)
    skew[1, 1, 2] += 1
    @test_throws ArgumentError RuleFamily(rule, skew; label = :equality)
    @test_throws DimensionMismatch RuleFamily(
        rule, randomPortBlocks(rng, Float64, n, 3); label = :equality)
    @test_throws DimensionMismatch RuleFamily(rule, Θ; c = ones(n + 1),
                                              label = :equality)
    @test_throws ArgumentError RuleFamily(rule, Θ; c = fill(1.0im, n),
                                          label = :equality)
    @test_throws ArgumentError RuleFamily{Float64}(
        rule, Θ; b = fill(1.0im, n), label = :equality)
    @test_throws ArgumentError RuleFamily{Float64}(
        DensePortRule(randn(rng, ComplexF64, n, n)), Θ; label = :equality)
    complexData = RuleFamily(rule, Θ; b = fill(1.0im, n), label = :equality)
    @test complexData isa RuleFamily{ComplexF64}
    @test_throws ArgumentError LiftedFamily(complexData, w, w)
    @test_throws ArgumentError LiftedFamily(equality, nothing,
                                            [w; randn(rng, 2)];
                                            blockSizes = [n, 2], at = [1])
    @test LiftedFamily(equality, [w; w′[1:2]], [w; w′[1:2]];
                       blockSizes = [n, 2], at = [1]) isa LiftedFamily
end
