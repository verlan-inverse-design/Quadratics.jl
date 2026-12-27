# The families of a lift along directions (src/qcqp/families.jl; developer
# notes §10, "Lifted copies"): the lifted copies of a pointwise structure's
# constraints between two columns of the lift's moment (LiftedFamily) and
# the definitions of a variable field (DefinitionFamily), against the copies
# formed densely from first principles, in BigFloat; and a lift in a
# Lagrangian held to the identities between its fields (developer notes
# §10, "Equalities"), against the program reduced to S. Complex data, the
# complex lift, against the copies' real and imaginary parts formed densely
# on the realified variable.

using Quadratics: LiftedFamily, DefinitionFamily, Equalities, errorsAlong!,
    gradientNorms!, crossPairings!, pairings!, updateRepresentative!,
    realified, equalityCount, equalityErrors

# The homogeneous matrix Q̂ᵢ = [cᵢ bᵢᵀ; bᵢ −Aᵢ] of constraint i of a pointwise
# structure on m blocks of n coordinates, qᵢ = cᵢ + 2Σₖ Bᵢₖzₖᵢ − Σₖ Dᵢₖzₖᵢ²
# − 2Σ₍ₖ,ₗ₎ Ξᵢ,ₖₗzₖᵢzₗᵢ, entry by entry.
function denseStructure(data, i)
    (; c, B, D, pairs, Ξ) = data
    n, m = size(B)
    Q = zeros(BigFloat, 1 + m * n, 1 + m * n)
    at(k) = 1 + (k - 1) * n + i
    Q[1, 1] = c[i]
    for k in 1:m
        Q[1, at(k)] = Q[at(k), 1] = B[i, k]
        Q[at(k), at(k)] = -big(D[i, k])
    end
    for (p, (k, l)) in enumerate(pairs)
        Q[at(k), at(l)] = Q[at(l), at(k)] = -big(Ξ[i, p])
    end
    return Q
end

# The lifted copies of a structure's constraints between two columns, each
# as its homogeneous matrix on the family's variable,
# P̂ᵢ = ½(HₐᵀQ̂ᵢH_b + H_bᵀQ̂ᵢHₐ), with the magnitudes of its entries' terms:
# x has blocks of `sizes`, the structure is on its blocks `blocks`, and the
# columns are the point's (w = nothing) or a field's.
function denseLifted(data, sizes, blocks, w, w′)
    n, m = size(data.B)
    nx = sum(sizes)
    starts = cumsum([0; sizes[1:end-1]])
    at = [starts[k] .+ (1:n) for k in blocks]
    kind = w === nothing ? :point : w == w′ ? :square : :cross
    N = nx + (kind === :cross ? 2 : 1) * m * n
    Hₐ = kind === :point ? columnMap(n, m, nx, N, at) :
                           columnMap(n, m, nx, N, at; w, field = 1)
    H_b = columnMap(n, m, nx, N, at; w = w′,
                    field = kind === :cross ? 2 : 1)
    return map(1:n) do i
        Q = denseStructure(data, i)
        ((Hₐ' * Q * H_b + H_b' * Q * Hₐ) / 2,
         (abs.(Hₐ)' * abs.(Q) * abs.(H_b) + abs.(H_b)' * abs.(Q) * abs.(Hₐ)) /
         2)
    end
end

# The definitions yᵢ = xᵢ(wᵀx) of a variable field, each as its homogeneous
# matrix on (1, x, y).
function denseDefinitions(w)
    nx = length(w)
    return map(1:nx) do i
        P = zeros(BigFloat, 1 + 2nx, 1 + 2nx)
        P[1, 1 + nx + i] += big(1) / 2
        P[1 + nx + i, 1] += big(1) / 2
        for j in 1:nx
            P[1 + i, 1 + j] -= big(w[j]) / 2
            P[1 + j, 1 + i] -= big(w[j]) / 2
        end
        (P, abs.(P))
    end
end

# A lift's families with their dense constraints: a pointwise structure on
# two of x's three blocks, with a coupling, and a diagonal one on a third
# of them, lifted along two dense directions, random or the given pair
# (on x's 2 + 2n rows). Each entry is (name, family, its dense
# constraints, its blocks in the lifted variable [x; y¹; y²], three
# blocks each).
function liftedFamilies(rng, ::Type{RealT}; n = 3,
                        directions = nothing) where {RealT}
    sizes, at = [2, n, n], [3, 2]
    nx = sum(sizes)
    w₁, w₂ = directions === nothing ?
             (rnd(rng, RealT, nx), rnd(rng, RealT, nx)) : directions
    data = (c = rnd(rng, RealT, n), B = rnd(rng, RealT, n, 2),
            D = rnd(rng, RealT, n, 2), pairs = [(1, 2)],
            Ξ = rnd(rng, RealT, n, 1))
    pointwise = PointwiseFamily(
        n; fields = [:real, :real], c = data.c,
        b = [data.B[:, 1], data.B[:, 2]], d = [data.D[:, 1], data.D[:, 2]],
        couplings = [(1, 2) => data.Ξ[:, 1]], label = :equality)
    c₀, b₀, d₀ = rnd(rng, RealT, n), rnd(rng, RealT, n), rnd(rng, RealT, n)
    diagonal = DiagonalFamily(c₀, b₀, d₀; label = :equality)
    own = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
           pairs = Tuple{Int, Int}[], Ξ = zeros(RealT, n, 0))
    x, y¹, y² = 1:3, 4:6, 7:9
    lifted(base, a, b; at) = LiftedFamily(base, a, b; blockSizes = sizes, at)
    return [
        ("point", lifted(pointwise, nothing, w₂; at),
         denseLifted(data, sizes, at, nothing, w₂), [x; y²[at]]),
        ("square", lifted(pointwise, w₁, w₁; at),
         denseLifted(data, sizes, at, w₁, w₁), [x; y¹[at]]),
        ("cross", lifted(pointwise, w₁, w₂; at),
         denseLifted(data, sizes, at, w₁, w₂), [x; y¹[at]; y²[at]]),
        ("diagonal point", lifted(diagonal, nothing, w₁; at = [2]),
         denseLifted(own, sizes, [2], nothing, w₁), [x; y¹[2]]),
        ("diagonal square", lifted(diagonal, w₂, w₂; at = [2]),
         denseLifted(own, sizes, [2], w₂, w₂), [x; y²[2]]),
        ("diagonal cross", lifted(diagonal, w₂, w₁; at = [2]),
         denseLifted(own, sizes, [2], w₂, w₁), [x; y²[2]; y¹[2]]),
        ("definitions", DefinitionFamily(w₁; blockSizes = sizes),
         denseDefinitions(w₁), [x; y¹])]
end

DEBUGGING &&
@testset "lifted copies and definitions: the representative, the combine \
          rule and the fixed columns against the copies formed densely \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(1601)
    tol = 1e2 * eps(T)
    for (name, built, dense, _) in liftedFamilies(rng, T)
        family = B.to(built)
        n = family.count
        @test n == length(dense) &&
              (name == "definitions" ? family isa DefinitionFamily :
                                       family isa LiftedFamily)
        # The first representative is the sum of the constraints.
        reference, terms = weighted(dense, ones(n))
        found, _ = exactly(() -> denseHomogeneous(family.representative), T)
        @test all(abs.(found .- reference) .<= tol .* terms)
        # At a vector r, part by part where the update writes.
        r, r′ = rnd(rng, T, n), rnd(rng, T, n)
        R, Q = copy(family.representative), copy(family.representative)
        fixed(q) = [Array(group.U)[:, columns]
                    for (group, columns) in zip(something(q.lowRank, ()),
                                                something(family.fixedColumns,
                                                          ()))]
        before = fixed(R)
        @test family.update!(R, B.to(r)) === R
        family.update!(Q, B.to(r′))
        reference, terms = weighted(dense, r)
        found, _ = exactly(() -> denseHomogeneous(R), T)
        @test all(abs.(found .- reference) .<= tol .* terms)
        @test fixed(R) == before && fixed(Q) == before
        @test B.name == "CPU" ||
              Quadratics._deviceArray(R) isa B.array
        # λR + νQ within the structure, into a third copy and into Q itself.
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

DEBUGGING &&
@testset "lifted copies and definitions built from data on a device, or \
          on two ($(B.name), $T)" for B in BACKENDS[2:end],
                                     T in mixedTypes(B)
    # Families built where their data live, as a program on a device builds
    # them, against the same dense copies: the base family and the
    # directions on the device, and a direction on the host beside one
    # there, as a caller's policy may give it. Until 2026-12-16 the
    # constructor compared two such directions across the bus, which CUDA
    # refuses (JLArrays' memory is the host's, where it passed).
    rng = Xoshiro(1604)
    tol = 1e2 * eps(T)
    n, sizes = 3, [3]
    w₁, w₂ = rnd(rng, T, n), rnd(rng, T, n)
    c₀, b₀, d₀ = rnd(rng, T, n), rnd(rng, T, n), rnd(rng, T, n)
    base = DiagonalFamily(B.to(c₀), B.to(b₀), B.to(d₀); label = :equality)
    own = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
           pairs = Tuple{Int, Int}[], Ξ = zeros(T, n, 0))
    cases = (
        ("point", LiftedFamily(base, nothing, B.to(w₂)),
         denseLifted(own, sizes, [1], nothing, w₂)),
        ("square, two arrays", LiftedFamily(base, B.to(w₁), B.to(copy(w₁))),
         denseLifted(own, sizes, [1], w₁, w₁)),
        ("square, the host and the device", LiftedFamily(base, w₁, B.to(w₁)),
         denseLifted(own, sizes, [1], w₁, w₁)),
        ("cross, the device and the host", LiftedFamily(base, B.to(w₁), w₂),
         denseLifted(own, sizes, [1], w₁, w₂)),
        ("definitions", DefinitionFamily(B.to(w₁)), denseDefinitions(w₁)))
    for (name, family, dense) in cases
        @test Quadratics._deviceArray(family.representative) isa B.array
        reference, terms = weighted(dense, ones(n))
        found, _ = exactly(() -> denseHomogeneous(family.representative), T)
        @test size(found) == size(reference) &&
              all(abs.(found .- reference) .<= tol .* terms)
    end
end

DEBUGGING &&
@testset "a lift in a Lagrangian: the slot's quadratic, the point errors, \
          the pairings, their derivative and the gradients' norms against \
          the copies formed densely ($(B.name), $T)" for B in BACKENDS,
                                                         T in B.eltypes
    # In a complex Lagrangian the real families are the Hermitian forms of
    # their quadratics, and the dense copies pair complex columns.
    rng = Xoshiro(1602)
    RealT = real(T)
    tol = 1e2 * eps(RealT)
    K = 2
    cases = liftedFamilies(rng, RealT)
    sizes = repeat([2, 3, 3], 3)
    N, F = sum(sizes), length(cases)
    objective = Quadratic{T}(N; blockSizes = sizes, b = rnd(rng, T, N),
                             D = 30 .+ rand(rng, RealT, N),
                             lowRank = LowRank(rnd(rng, T, N), rnd(rng, T),
                                               RealT(0.5)))
    families = [Quadratics._familyWith(family; into)
                for (_, family, _, into) in cases]
    λ = RealT.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(B.to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = K)
    r = [rnd(rng, RealT, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    @test definiteness(L, 1) !== :violated
    layout = L.objective.layout
    constraints = [placedConstraints(cases[f][3], layout, L.into[f])
                   for f in 1:F]

    # The slot's quadratic: the objective and every family's term, with the
    # directions' columns merged where the copies share them.
    reference, terms = exactly(T) do
        Q̂, M̂ = denseHomogeneous(L.objective)
        Q̂, M̂ = Matrix{Complex{BigFloat}}(Q̂), Matrix{BigFloat}(M̂)
        for f in 1:F, i in eachindex(r[f])
            weight = big(λ[f]) * big(r[f][i])
            Q̂ .+= weight .* constraints[f][i][1]
            M̂ .+= abs(weight) .* constraints[f][i][2]
        end
        Q̂, M̂
    end
    dense, _ = exactly(() -> denseHomogeneous(quadratic(L, 1)), T)
    @test all(abs.(dense .- reference) .<= tol .* terms)
    # The same families beside the objective in twice the precision assemble
    # the program's own combination (the manual's §6.4).
    if RealT === Float64 && B.name == "CPU"
        W = T <: Complex ? Complex{Double64} : Double64
        own = Lagrangian(Quadratic{W}(objective), families; multipliers = λ)
        foreach(f -> updateRepresentative!(own, f, r[f]), 1:F)
        assemble!(own, 1)
        dense, _ = denseHomogeneous(quadratic(own, 1))
        @test all(abs.(dense .- reference) .<= 100 * eps(Double64) .* terms)
    end

    x, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, N, 1 + K)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(() -> denseOperations(constraints[f], x, Y, Z), T)
        agrees(found, value, scale) =
            all(abs.(big.(Array(found)) .- value) .<= tol .* scale)
        E = errors!(B.to(zeros(RealT, count, 1 + K)), L, 1, f)
        @test B.name == "CPU" || E isa B.array
        @test agrees(E, [ref.P[i, k, k] for i in 1:count, k in 1:1+K],
                     [ref.Pterms[i, k, k] for i in 1:count, k in 1:1+K])
        P = pairings!(B.to(zeros(RealT, count, 1 + K, 1 + K)), L, 1, f)
        @test B.name == "CPU" || P isa B.array
        @test agrees(P, ref.P, ref.Pterms)
        # Symmetric to the bit, the errors on the diagonal to the bit.
        host = Array(P)
        @test host == permutedims(host, (1, 3, 2)) &&
              [host[i, k, k] for i in 1:count, k in 1:1+K] == Array(E)
        cross = crossPairings!(zeros(RealT, K, K), L, 1, f)
        largest(A) = [maximum(abs.(A[:, 1 + k, 1 + l])) for k in 1:K, l in 1:K]
        @test all(abs.(big.(cross) .- largest(ref.P)) .<=
                  tol .* largest(ref.Pterms))
        dE = errorsAlong!(B.to(zeros(RealT, count, 1 + K)), L, 1, f, B.to(Z))
        @test B.name == "CPU" || dE isa B.array
        @test agrees(dE, ref.dE, ref.dEterms)
        norms = gradientNorms!(B.to(zeros(RealT, count, 1 + K)), L, 1, f)
        @test B.name == "CPU" || norms isa B.array
        @test agrees(norms, ref.N, ref.Nterms) && all(>=(0), Array(norms))
    end

    # Given fields and a given point: the same at the factor [x′ Y′].
    fields, point = rnd(rng, T, N, 3), x .+ rnd(rng, T, N)
    motion = rnd(rng, T, N, 4)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(
            () -> denseOperations(constraints[f], point, fields, motion), T)
        P = pairings!(B.to(zeros(RealT, count, 4, 4)), L, 1, f;
                      fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(P)) .- ref.P) .<= tol .* ref.Pterms)
        dE = errorsAlong!(B.to(zeros(RealT, count, 4)), L, 1, f, B.to(motion);
                          fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(dE)) .- ref.dE) .<= tol .* ref.dEterms)
        norms = gradientNorms!(B.to(zeros(RealT, count, 4)), L, 1, f;
                               fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(norms)) .- ref.N) .<= tol .* ref.Nterms)
    end
end

@testset "a lift held to the identity between its fields: the program on \
          S against its reduction, and below the identity's square \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # The families above on [x; y¹; y²], the objective held to the identity
    # w₁ᵀy² = w₂ᵀy¹ (one column, −w₂ on y¹'s blocks and w₁ on y²'s), and two
    # wall sources, which the Lagrangian keeps on S's directions. The
    # reference is the copies formed densely, weighted and placed, reduced
    # to S (`programOnS`).
    rng = Xoshiro(1605)
    RealT = real(T)
    K = 2
    w₁, w₂ = rnd(rng, RealT, 8), rnd(rng, RealT, 8)
    cases = liftedFamilies(rng, RealT; directions = (w₁, w₂))
    sizes = repeat([2, 3, 3], 3)
    N, F = sum(sizes), length(cases)
    b₀, D₀ = rnd(rng, T, N), 30 .+ rand(rng, RealT, N)
    group₀ = LowRank(rnd(rng, T, N), rnd(rng, T), RealT(0.5))
    identity = Equalities(T.([-w₂; w₁]); support = collect(4:9))
    objective = Quadratic{T}(N; blockSizes = sizes, b = b₀, D = D₀,
                             lowRank = [group₀, identity])
    families = [Quadratics._familyWith(family; into)
                for (_, family, _, into) in cases]
    λ = RealT.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(B.to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = K)
    r = [rnd(rng, RealT, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    check = definiteCheck!(L, 1)
    c = certificates(L, 1; errorBounds = true)

    # The program from first principles: the objective's matrix and, at its
    # multiplier, each family's representative Σᵢ rᵢP̂ᵢ, placed.
    layout, m = L.objective.layout, big.(multipliers(L, 1))
    program, magnitudes, terms = exactly(T) do
        W = T <: Complex ? Complex{BigFloat} : BigFloat
        Q̂, M̂ = denseHomogeneous(L.objective)
        Q̂, M̂ = Matrix{W}(Q̂), Matrix{BigFloat}(M̂)
        terms = Tuple{Int, Matrix{W}}[]
        for f in 1:F
            j = L.offsets[f] + 1
            placed = placedConstraints(cases[f][3], layout, L.into[f])
            term = sum(big(r[f][i]) .* placed[i][1] for i in eachindex(r[f]))
            Q̂ .+= m[j] .* term
            M̂ .+= sum(abs(m[j] * big(r[f][i])) .* placed[i][2]
                      for i in eachindex(r[f]))
            push!(terms, (j, Matrix{W}(term)))
        end
        Q̂, M̂, terms
    end
    F̂ = denseEqualities(L.objective)
    ref = exactly(() -> programOnS(program, terms, F̂, storedSources(L)...),
                  T)
    κ = ref.condition
    # The slot's quadratic is that program, held to the identity.
    dense, _ = exactly(() -> denseHomogeneous(quadratic(L, 1)), T)
    @test all(abs.(dense .- program) .<= 1e2 * ε(T) .* magnitudes)
    @test sameEqualities(denseEqualities(quadratic(L, 1)), F̂, T; tol = 0)

    # On S: the check, the point and fields, the certificates and the
    # derivatives are the reduced program's.
    x, Ŷ = moments(L, 1)
    @test definiteness(L, 1) === :verified &&
          within(check.λ, RealT(ref.values[1]); rtol = 1e3 * κ * ε(T))
    @test relativeError(x, ref.x) <= 1e3 * κ * ε(T) &&
          relativeError(Ŷ, ref.Ŷ) <= 1e3 * κ * ε(T)
    @test c.certified && ref.D <= c.dual &&
          c.rawDual - ref.D <= c.dualRounding + c.dualCorrection
    @test within(c.rawDual, RealT(ref.D); atol = 1e3 * κ * ε(T) * ref.scale)
    @test abs(c.energy - ref.R) <= c.energyError + 1e3 * κ * ε(T) * ref.R
    g = gradient!(zeros(RealT, length(m)), L, 1)
    @test all(abs(g[i] - ref.g[i]) <=
              c.gradientError + 1e3 * ε(T) * (abs(ref.g[i]) + 1)
              for i in ref.active)
    H = columnsHessian(L, 1)
    HScale = maximum(abs(ref.H[i, j]) for i in ref.active, j in ref.active)
    @test maximum(abs(H[i, j] - ref.H[i, j])
                  for i in ref.active, j in ref.active) <=
          1e3 * κ * ε(T) * HScale
    # The identity holds at the point, to the rounding of its terms.
    y¹, y² = big.(Array(x))[9:16], big.(Array(x))[17:24]
    @test abs(dot(w₁, y²) - dot(w₂, y¹)) <=
          100 * ε(T) * (dot(abs.(w₁), abs.(y²)) + dot(abs.(w₂), abs.(y¹)))

    # Held exactly, the identity bounds the dual below what its square does
    # at any multiplier ν ≥ 0: the same program with the constraint
    # −(w₁ᵀy² − w₂ᵀy¹)² ≥ 0 in the identity's stead, the bound closing as
    # ν grows.
    square = ScalarConstraint{T}(
        Quadratic{T}(N; blockSizes = sizes,
                     lowRank = LowRank(T.([zeros(RealT, 8); -w₂; w₁])));
        label = :inequality)
    plain = Quadratic{T}(N; blockSizes = sizes, b = b₀, D = D₀,
                         lowRank = [group₀])
    gaps = map((0.0, 100.0)) do ν
        S = Lagrangian(B.to(plain), [families; square];
                       multipliers = [λ; ν], evalSlots = 1)
        foreach(f -> updateRepresentative!(S, f, r[f]), 1:F)
        solved!(S, 1)
        definiteCheck!(S, 1)
        cS = certificates(S, 1)
        @test definiteness(S, 1) === :verified
        @test c.rawDual <= cS.rawDual + cS.dualCorrection + cS.dualRounding +
                           c.dualCorrection + c.dualRounding
        cS.rawDual - c.rawDual
    end
    @test gaps[2] < gaps[1]
end

DEBUGGING &&
@testset "at a lifted point a copy is the scalars' product times the \
          constraint, and the definitions hold" begin
    rng = Xoshiro(1603)
    n = 4
    c₀, b₀, d₀ = randn(rng, n), randn(rng, n), randn(rng, n)
    base = DiagonalFamily(c₀, b₀, d₀; label = :equality)
    data = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
            pairs = Tuple{Int, Int}[], Ξ = zeros(n, 0))
    w, w′ = randn(rng, n), randn(rng, n)
    x = randn(rng, n)
    t, t′ = dot(big.(w), big.(x)), dot(big.(w′), big.(x))
    q = big.(c₀) .+ 2 .* big.(b₀) .* x .- big.(d₀) .* big.(x) .^ 2
    y, y′ = big.(x) .* t, big.(x) .* t′
    for (a, b, V, factor) in ((nothing, w′, [x; y′], t′), (w, w, [x; y], t^2),
                              (w, w′, [x; y; y′], t * t′))
        # The dense copies in BigFloat, then the family's errors in Float64.
        dense = denseLifted(data, [n], [1], a, b)
        V̂ = [big(1); V]
        @test all(abs(V̂' * dense[i][1] * V̂ - factor * q[i]) <=
                  1e-60 * (abs.(V̂)' * dense[i][2] * abs.(V̂))
                  for i in 1:n)
        family = LiftedFamily(base, a, b)
        E = zeros(n, 1)
        family.errors!(E, Float64.(V), zeros(length(V), 0))
        @test all(abs(E[i, 1] - factor * q[i]) <=
                  1e2 * eps() * (abs.(V̂)' * dense[i][2] * abs.(V̂))
                  for i in 1:n)
    end
    definitions = DefinitionFamily(w)
    E = zeros(n, 1)
    definitions.errors!(E, Float64.([x; y]), zeros(2n, 0))
    @test maximum(abs, E) <=
          1e2 * eps() * (maximum(abs, y) +
                         maximum(abs, x) * dot(abs.(w), abs.(x)))
    # Off the lift the definitions are the differences yᵢ − xᵢ(wᵀx).
    z = randn(rng, n)
    definitions.errors!(E, [x; z], zeros(2n, 0))
    @test E[:, 1] ≈ z .- x .* dot(w, x) rtol = 1e-13
end

DEBUGGING &&
@testset "lifted copies and definitions: the kinds, the labels and what \
          is refused" begin
    n = 3
    equality = DiagonalFamily(zeros(n), fill(0.5, n), ones(n);
                              label = :equality)
    inequality = DiagonalFamily(ones(n), zeros(n), ones(n);
                                label = :inequality)
    w, w′ = [1.0, 2.0, 3.0], [0.5, -1.0, 2.0]
    blocksOf(family) = family.representative.layout.sizes
    # The kinds, by their columns: x, then the base's blocks of each field.
    @test blocksOf(LiftedFamily(equality, nothing, w)) == [n, n] &&
          blocksOf(LiftedFamily(equality, w, copy(w))) == [n, n] &&
          blocksOf(LiftedFamily(equality, w, w′)) == [n, n, n]
    @test LiftedFamily(equality, w, w′).errors!.data.kind === :cross &&
          LiftedFamily(equality, w, copy(w)).errors!.data.kind === :square &&
          LiftedFamily(equality, nothing, w).errors!.data.kind === :point
    wide = LiftedFamily(equality, nothing, [w; w′]; blockSizes = [n, n],
                        at = [2])
    @test blocksOf(wide) == [n, n, n] && wide.count == n
    # The label is the base's for an equality and for a column with itself;
    # an inequality between two columns needs its sign stated.
    @test LiftedFamily(equality, w, w′).label === :equality &&
          LiftedFamily(inequality, w, w).label === :inequality
    @test_throws ArgumentError LiftedFamily(inequality, nothing, w)
    @test_throws ArgumentError LiftedFamily(inequality, w, w′)
    @test LiftedFamily(inequality, nothing, w; label = :inequality).label ===
          :inequality
    # The directions are fixed columns; the written ones are not.
    @test LiftedFamily(inequality, w, w′;
                       label = :inequality).fixedColumns == [[1, 2]] &&
          LiftedFamily(equality, w, w′).fixedColumns == [[2], [2]] &&
          LiftedFamily(equality, nothing, w).fixedColumns == [[2]]
    # Parts that the data leave zero are no part of the structure.
    squares = DiagonalFamily(zeros(n), zeros(n), ones(n); label = :equality)
    @test LiftedFamily(squares, w, w′).representative.lowRank === nothing &&
          length(LiftedFamily(squares, w, w′).representative.couplings) == 1
    @test LiftedFamily(inequality, nothing, w;
                       label = :equality).representative.lowRank === nothing
    @test sprint(show, LiftedFamily(equality, w, w′)) ==
          "LiftedFamily{Float64}(3 equality constraints on blocks of " *
          "sizes [3, 3, 3])"
    @test sprint(show, DefinitionFamily(w)) ==
          "DefinitionFamily{Float64}(3 equality constraints on blocks of " *
          "sizes [3, 3])"
    @test LiftedFamily{Float32}(equality, w, w′) isa LiftedFamily{Float32} &&
          DefinitionFamily{Float32}(w) isa DefinitionFamily{Float32}
    # Refused: a complex element type, a complex direction on real data,
    # mixed blocks, other structures, and sizes that do not fit (complex
    # data are the complex lift's, below).
    @test_throws ArgumentError LiftedFamily{ComplexF64}(equality, w, w′)
    @test_throws ArgumentError LiftedFamily(equality, w, [1.0im, 2.0, 3.0])
    mixedBase = PointwiseFamily(n; fields = [:real, :complex], b = [2.0, 0],
                                d = [0, 1], label = :inequality)
    @test_throws ArgumentError LiftedFamily(mixedBase, nothing,
                                            ones(3n); label = :inequality)
    product = ProductFamily(ones(n), zeros(n), ones(n), -1.0;
                            label = :inequality)
    @test_throws ArgumentError LiftedFamily(product, w, w)
    @test_throws DimensionMismatch LiftedFamily(equality, w, ones(n + 1))
    @test_throws DimensionMismatch LiftedFamily(equality, nothing, ones(2n);
                                                blockSizes = [n - 1, n + 1],
                                                at = [1])
    @test_throws ArgumentError LiftedFamily(equality, nothing, ones(2n);
                                            blockSizes = [n, n], at = [3])
    @test_throws DimensionMismatch DefinitionFamily(w; blockSizes = [2, 2])
end

# =============================================================================
# Complex data: the complex lift
# =============================================================================

# The interleaved realification of a complex matrix, in BigFloat: each entry
# h becomes [Re h −Im h; Im h Re h], so that Re(uᴴMv) = ũᵀR(M)ṽ for ũ and ṽ
# realified, (Re, Im) entry by entry.
function realification(M)
    R = zeros(BigFloat, 2 .* size(M)...)
    for i in axes(M, 1), j in axes(M, 2)
        h = Complex{BigFloat}(M[i, j])
        R[2i-1:2i, 2j-1:2j] .= [real(h) -imag(h); imag(h) real(h)]
    end
    return R
end

# Q̂ᵢ = [cᵢ bᵢᴴ; bᵢ −Aᵢ] of constraint i of a pointwise structure of complex
# data, qᵢ = cᵢ + 2Σₖ Re(conj(Bᵢₖ)zₖᵢ) − Σₖ Dᵢₖ|zₖᵢ|²
# − 2Σ₍ₖ,ₗ₎ Re(conj(zₖᵢ)Ξᵢ,ₖₗzₗᵢ), entry by entry: Hermitian.
function denseComplexStructure(data, i)
    (; c, B, D, pairs, Ξ) = data
    n, m = size(B)
    Q = zeros(Complex{BigFloat}, 1 + m * n, 1 + m * n)
    at(k) = 1 + (k - 1) * n + i
    Q[1, 1] = c[i]
    for k in 1:m
        Q[at(k), 1] = B[i, k]
        Q[1, at(k)] = conj(Complex{BigFloat}(B[i, k]))
        Q[at(k), at(k)] = -big(D[i, k])
    end
    for (p, (k, l)) in enumerate(pairs)
        Q[at(k), at(l)] = -Complex{BigFloat}(Ξ[i, p])
        Q[at(l), at(k)] = -conj(Complex{BigFloat}(Ξ[i, p]))
    end
    return Q
end

# The map H̃ from a complex lift's realified homogeneous variable (1, Ṽ), the
# coordinates of V = (x, y, (y′)) on N complex coordinates with their rows
# (Re, Im) side by side, to a realified homogeneous column of the structure:
# the point's, (1, x_F), or the column of field `field` along w,
# (xᴴw, its blocks), with Re(xᴴw) = Σⱼ Re wⱼRe xⱼ + Im wⱼIm xⱼ and
# Im(xᴴw) = Σⱼ Im wⱼRe xⱼ − Re wⱼIm xⱼ, real-linear in Ṽ.
function complexColumnMap(n, m, nx, N, at; w = nothing, field = 0)
    H = zeros(BigFloat, 2(1 + m * n), 1 + 2N)
    re(j) = 2j                  # (1, Ṽ)'s index of coordinate j's Re row
    entry(k, i) = 1 + (k - 1) * n + i                    # the column's
    if w === nothing
        H[1, 1] = 1
        for k in 1:m, i in 1:n
            H[2entry(k, i) - 1, re(at[k][i])] = 1
            H[2entry(k, i), re(at[k][i]) + 1] = 1
        end
        return H
    end
    for j in 1:nx
        H[1, re(j)], H[1, re(j) + 1] = real(w[j]), imag(w[j])
        H[2, re(j)], H[2, re(j) + 1] = imag(w[j]), -real(w[j])
    end
    for k in 1:m, i in 1:n
        j = nx + ((field - 1) * m + k - 1) * n + i
        H[2entry(k, i) - 1, re(j)] = 1
        H[2entry(k, i), re(j) + 1] = 1
    end
    return H
end

# The complex lift's copies between two columns as real quadratic forms on
# the family's realified homogeneous variable, from first principles, with
# the magnitudes of their entries' terms: the real parts' and then the
# imaginary parts' (one only for a field's column with itself, whose copy is
# real), P̂ = ½(H̃ₐᵀR(M)H̃_b + H̃_bᵀR(M)ᵀH̃ₐ) with M = Q̂ᵢ and M = −iQ̂ᵢ
# (Im z = Re(−iz)): Re(ĥₐᴴMĥ_b) = (H̃ₐ(1, Ṽ))ᵀR(M)(H̃_b(1, Ṽ)).
function denseComplexLifted(data, sizes, blocks, w, w′)
    n, m = size(data.B)
    nx = sum(sizes)
    starts = cumsum([0; sizes[1:end-1]])
    at = [starts[k] .+ (1:n) for k in blocks]
    kind = w === nothing ? :point : w == w′ ? :square : :cross
    N = nx + (kind === :cross ? 2 : 1) * m * n
    Hₐ = kind === :point ? complexColumnMap(n, m, nx, N, at) :
                           complexColumnMap(n, m, nx, N, at; w, field = 1)
    H_b = complexColumnMap(n, m, nx, N, at; w = w′,
                           field = kind === :cross ? 2 : 1)
    function copyOf(M)
        R, A = realification(M), abs.(realification(M))
        return ((Hₐ' * R * H_b + H_b' * transpose(R) * Hₐ) / 2,
                (abs.(Hₐ)' * A * abs.(H_b) +
                 abs.(H_b)' * transpose(A) * abs.(Hₐ)) / 2)
    end
    realParts = [copyOf(denseComplexStructure(data, i)) for i in 1:n]
    kind === :square && return realParts
    return [realParts; [copyOf(-im .* denseComplexStructure(data, i))
                        for i in 1:n]]
end

# A Hermitian homogeneous matrix on complex coordinates and its magnitudes,
# realified onto the realified homogeneous variable (the homogeneous
# coordinate real, its imaginary row dropped), each real entry with the
# magnitude of its complex one.
function realifiedForm((P, M))
    keep = [1; 3:2size(P, 1)]
    A = zeros(BigFloat, 2 .* size(M)...)
    for i in axes(M, 1), j in axes(M, 2)
        A[2i-1:2i, 2j-1:2j] .= abs(M[i, j])
    end
    return realification(P)[keep, keep], A[keep, keep]
end

# The complex lift's definitions, qᵢ = yᵢ − xᵢ(xᴴw) = x̂ᴴMᵢx̂ on
# x̂ = (1, x, y), their real parts and then their imaginary parts as
# Hermitian matrices, (Mᵢ + Mᵢᴴ)/2 and (−iMᵢ + iMᵢᴴ)/2, realified.
function denseComplexDefinitions(w)
    nx = length(w)
    M = map(1:nx) do i
        Mᵢ = zeros(Complex{BigFloat}, 1 + 2nx, 1 + 2nx)
        Mᵢ[1, 1 + nx + i] = 1
        Mᵢ[2:1+nx, 1 + i] .= -Complex{BigFloat}.(w)
        Mᵢ
    end
    hermitian(Mᵢ) = realifiedForm(((Mᵢ + Mᵢ') / 2,
                                   (abs.(Mᵢ) + abs.(Mᵢ)') / 2))
    return [[hermitian(Mᵢ) for Mᵢ in M]; [hermitian(-im .* Mᵢ) for Mᵢ in M]]
end

# A complex lift's families with their dense constraints, as
# `liftedFamilies` gives a real lift's: a complex pointwise structure on two
# of x's three complex blocks, with a coupling, and a complex diagonal one on
# a third of them, lifted along two dense complex directions (random, or the
# given pair), the first field's definitions, and the pointwise base
# itself. Each entry is (name, family, its dense constraints on its own
# realified homogeneous variable, its blocks in [x; y¹; y²], three blocks
# each).
function complexLiftedFamilies(rng, ::Type{RealT}; n = 3,
                               directions = nothing) where {RealT}
    C = Complex{RealT}
    sizes, at = [2, n, n], [3, 2]
    nx = sum(sizes)
    w₁, w₂ = directions === nothing ? (rnd(rng, C, nx), rnd(rng, C, nx)) :
                                      directions
    data = (c = rnd(rng, RealT, n), B = rnd(rng, C, n, 2),
            D = rnd(rng, RealT, n, 2), pairs = [(1, 2)], Ξ = rnd(rng, C, n, 1))
    pointwise = PointwiseFamily(
        n; fields = [:complex, :complex], c = data.c,
        b = [data.B[:, 1], data.B[:, 2]], d = [data.D[:, 1], data.D[:, 2]],
        couplings = [(1, 2) => data.Ξ[:, 1]], label = :equality)
    c₀, b₀, d₀ = rnd(rng, RealT, n), rnd(rng, C, n), rnd(rng, RealT, n)
    diagonal = DiagonalFamily(c₀, b₀, d₀; label = :equality)
    own = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
           pairs = Tuple{Int, Int}[], Ξ = zeros(C, n, 0))
    x, y¹, y² = 1:3, 4:6, 7:9
    lifted(base, a, b; at) = LiftedFamily(base, a, b; blockSizes = sizes, at)
    dense(data, at, a, b) = denseComplexLifted(data, sizes, at, a, b)
    structure = [realifiedForm((Q, abs.(Q)))
                 for Q in (denseComplexStructure(data, i) for i in 1:n)]
    return [
        ("point", lifted(pointwise, nothing, w₂; at),
         dense(data, at, nothing, w₂), [x; y²[at]]),
        ("square", lifted(pointwise, w₁, w₁; at), dense(data, at, w₁, w₁),
         [x; y¹[at]]),
        ("cross", lifted(pointwise, w₁, w₂; at), dense(data, at, w₁, w₂),
         [x; y¹[at]; y²[at]]),
        ("diagonal point", lifted(diagonal, nothing, w₁; at = [2]),
         dense(own, [2], nothing, w₁), [x; y¹[2]]),
        ("diagonal square", lifted(diagonal, w₂, w₂; at = [2]),
         dense(own, [2], w₂, w₂), [x; y²[2]]),
        ("diagonal cross", lifted(diagonal, w₂, w₁; at = [2]),
         dense(own, [2], w₂, w₁), [x; y²[2]; y¹[2]]),
        ("definitions", DefinitionFamily(w₁; blockSizes = sizes),
         denseComplexDefinitions(w₁), [x; y¹]),
        ("base", pointwise, structure, x[at])]
end

# The realified dense matrix of a family's representative from its stored
# parts: a mixed one's (`mixedDataOf`), and a complex one's realified.
storedForm(q) = Quadratics.isMixed(q) ? denseMixed(mixedDataOf(q)) :
                                        realifiedForm(denseHomogeneous(q))

DEBUGGING &&
@testset "the complex lift: the representative, the combine rule and the \
          fixed columns against the copies formed densely \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(1606)
    tol = 1e2 * eps(T)
    for (name, built, dense, _) in complexLiftedFamilies(rng, T)
        name == "base" && continue
        family = B.to(built)
        n = family.count
        R = family.representative
        @test n == length(dense) &&
              (name == "definitions" ?
               family isa DefinitionFamily{Complex{T}} :
               family isa LiftedFamily{T} && Quadratics.isMixed(R) &&
               all(==(:complex), R.layout.fields))
        # The first representative is the sum of the constraints.
        reference, terms = weighted(dense, ones(n))
        found, _ = exactly(() -> storedForm(R), T)
        @test all(abs.(found .- reference) .<= tol .* terms)
        # At a vector r, part by part where the update writes.
        r, r′ = rnd(rng, T, n), rnd(rng, T, n)
        R, Q = copy(family.representative), copy(family.representative)
        fixed(q) = [Array(group.U)[:, columns]
                    for (group, columns) in zip(something(q.lowRank, ()),
                                                something(family.fixedColumns,
                                                          ()))]
        before = fixed(R)
        @test family.update!(R, B.to(r)) === R
        family.update!(Q, B.to(r′))
        reference, terms = weighted(dense, r)
        found, _ = exactly(() -> storedForm(R), T)
        @test all(abs.(found .- reference) .<= tol .* terms)
        @test fixed(R) == before && fixed(Q) == before
        @test B.name == "CPU" ||
              Quadratics._deviceArray(R) isa B.array
        # λR + νQ within the structure, into a third copy and into Q itself.
        λ, ν = T(0.7), T(-0.3)
        other, otherTerms = weighted(dense, r′)
        combined = λ .* reference .+ ν .* other
        scale = abs(λ) .* terms .+ abs(ν) .* otherTerms
        target = copy(family.representative)
        @test family.combine!(target, λ, R, ν, Q) === target
        found, _ = exactly(() -> storedForm(target), T)
        @test all(abs.(found .- combined) .<= tol .* scale)
        family.combine!(Q, λ, R, ν, Q)
        found, _ = exactly(() -> storedForm(Q), T)
        @test all(abs.(found .- combined) .<= tol .* scale)
        @test fixed(target) == before && fixed(Q) == before
    end
end

DEBUGGING &&
@testset "the complex lift in a mixed Lagrangian: the slot's quadratic, the \
          point errors, the pairings, their derivative and the gradients' \
          norms against the copies formed densely ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    # A complex program lifted: its objective realified onto the complex
    # blocks of [x; y¹; y²], the base pointwise family on x as it is (a
    # complex family, on the coordinates of its blocks), and the complex
    # lift's families, mixed. Every vector is realified rows.
    rng = Xoshiro(1607)
    tol = 1e2 * eps(T)
    K = 2
    cases = complexLiftedFamilies(rng, T)
    sizes = repeat([2, 3, 3], 3)
    N, F = sum(sizes), length(cases)
    objective = realified(Quadratic{Complex{T}}(
        N; blockSizes = sizes, b = rnd(rng, Complex{T}, N),
        D = 30 .+ rand(rng, T, N),
        lowRank = LowRank(rnd(rng, Complex{T}, N), rnd(rng, Complex{T}),
                          T(1 // 2))))
    families = [Quadratics._familyWith(family; into)
                for (_, family, _, into) in cases]
    λ = T.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(B.to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = K)
    @test Quadratics.isMixed(quadratic(L, 1))
    r = [rnd(rng, T, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, 2N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    @test definiteness(L, 1) !== :violated
    layout = L.objective.layout
    constraints = [placedConstraints(cases[f][3], layout, L.into[f])
                   for f in 1:F]

    # The slot's quadratic: the objective and every family's term, with the
    # directions' columns merged where the copies share them.
    reference, terms = exactly(T) do
        Q̂, M̂ = denseMixed(mixedDataOf(L.objective))
        for f in 1:F, i in eachindex(r[f])
            weight = big(λ[f]) * big(r[f][i])
            Q̂ .+= weight .* constraints[f][i][1]
            M̂ .+= abs(weight) .* constraints[f][i][2]
        end
        Q̂, M̂
    end
    dense, _ = exactly(() -> denseMixed(mixedDataOf(quadratic(L, 1))), T)
    @test all(abs.(dense .- reference) .<= tol .* terms)

    agrees(found, value, scale) =
        all(abs.(big.(Array(found)) .- value) .<= tol .* scale)
    largest(A) = [maximum(abs.(A[:, 1 + k, 1 + l])) for k in 1:K, l in 1:K]
    x, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, 2N, 1 + K)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(() -> denseOperations(constraints[f], x, Y, Z), T)
        E = errors!(B.to(zeros(T, count, 1 + K)), L, 1, f)
        @test B.name == "CPU" || E isa B.array
        @test agrees(E, [ref.P[i, k, k] for i in 1:count, k in 1:1+K],
                     [ref.Pterms[i, k, k] for i in 1:count, k in 1:1+K])
        P = pairings!(B.to(zeros(T, count, 1 + K, 1 + K)), L, 1, f)
        @test agrees(P, ref.P, ref.Pterms)
        host = Array(P)
        @test host == permutedims(host, (1, 3, 2)) &&
              [host[i, k, k] for i in 1:count, k in 1:1+K] == Array(E)
        cross = crossPairings!(zeros(T, K, K), L, 1, f)
        @test all(abs.(big.(cross) .- largest(ref.P)) .<=
                  tol .* largest(ref.Pterms))
        dE = errorsAlong!(B.to(zeros(T, count, 1 + K)), L, 1, f, B.to(Z))
        @test agrees(dE, ref.dE, ref.dEterms)
        norms = gradientNorms!(B.to(zeros(T, count, 1 + K)), L, 1, f)
        @test agrees(norms, ref.N, ref.Nterms) && all(>=(0), Array(norms))
    end

    # Given fields and a given point: the same at the factor [x′ Y′].
    fields, point = rnd(rng, T, 2N, 3), x .+ rnd(rng, T, 2N)
    motion = rnd(rng, T, 2N, 4)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(
            () -> denseOperations(constraints[f], point, fields, motion), T)
        P = pairings!(B.to(zeros(T, count, 4, 4)), L, 1, f;
                      fields = B.to(fields), point = B.to(point))
        @test agrees(P, ref.P, ref.Pterms)
        dE = errorsAlong!(B.to(zeros(T, count, 4)), L, 1, f, B.to(motion);
                          fields = B.to(fields), point = B.to(point))
        @test agrees(dE, ref.dE, ref.dEterms)
        norms = gradientNorms!(B.to(zeros(T, count, 4)), L, 1, f;
                               fields = B.to(fields), point = B.to(point))
        @test agrees(norms, ref.N, ref.Nterms)
    end
end

# The realified rows of a complex vector: each coordinate's real and
# imaginary parts side by side.
rowsOf(v) = vec(transpose([real.(v) imag.(v)]))

DEBUGGING &&
@testset "at a lifted point of the complex lift a copy is conj(t)t′ times \
          the constraint, and the definitions hold" begin
    rng = Xoshiro(1608)
    n = 4
    c₀, b₀, d₀ = randn(rng, n), randn(rng, ComplexF64, n), randn(rng, n)
    base = DiagonalFamily(c₀, b₀, d₀; label = :equality)
    data = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
            pairs = Tuple{Int, Int}[], Ξ = zeros(ComplexF64, n, 0))
    w, w′ = randn(rng, ComplexF64, n), randn(rng, ComplexF64, n)
    x = randn(rng, ComplexF64, n)
    t, t′ = dot(big.(x), big.(w)), dot(big.(x), big.(w′))     # xᴴw, xᴴw′
    q = big.(c₀) .+ 2 .* real.(conj.(big.(b₀)) .* big.(x)) .-
        big.(d₀) .* abs2.(big.(x))
    y, y′ = big.(x) .* t, big.(x) .* t′
    for (a, b, V, factor) in ((nothing, w′, [x; y′], t′), (w, w, [x; y], t),
                              (w, w′, [x; y; y′], conj(t) * t′))
        # The copies in BigFloat from their dense forms, then the family's
        # errors in Float64 at the rounded point; a field's column with
        # itself gives the real |t|²qᵢ.
        expected = a === b ? abs2(factor) .* q :
                   [real.(factor .* q); imag.(factor .* q)]
        dense = denseComplexLifted(data, [n], [1], a, b)
        V̂ = [big(1); rowsOf(V)]
        magnitudes = [abs.(V̂)' * M * abs.(V̂) for (_, M) in dense]
        @test all(abs.([V̂' * P * V̂ for (P, _) in dense] .- expected) .<=
                  1e-60 .* magnitudes)
        family = LiftedFamily(base, a, b)
        E = zeros(family.count, 1)
        family.errors!(E, Float64.(rowsOf(V)), zeros(2length(V), 0))
        @test all(abs.(E[:, 1] .- expected) .<= 1e2 * eps() .* magnitudes)
    end
    definitions = DefinitionFamily(w)
    E = zeros(2n, 1)
    definitions.errors!(E, ComplexF64.([x; y]), zeros(ComplexF64, 2n, 0))
    @test maximum(abs, E) <=
          1e2 * eps() * (maximum(abs, y) +
                         maximum(abs, x) * dot(abs.(w), abs.(x)))
    # Off the lift the definitions are the parts of yᵢ − xᵢ(xᴴw).
    z = randn(rng, ComplexF64, n)
    definitions.errors!(E, [x; z], zeros(ComplexF64, 2n, 0))
    difference = z .- x .* dot(x, w)
    @test E[:, 1] ≈ [real.(difference); imag.(difference)] rtol = 1e-13
end

DEBUGGING &&
@testset "the complex lift: the kinds, the labels and what is refused" begin
    n = 3
    # Real data on complex blocks lift by the complex lift too.
    equality = DiagonalFamily{ComplexF64}(ones(n), fill(0.5, n), ones(n);
                                          label = :equality)
    inequality = DiagonalFamily{ComplexF64}(ones(n), fill(0.5im, n),
                                            ones(n); label = :inequality)
    w, w′ = [1.0, 2.0im, 3.0], [0.5, -1.0, 2.0 + 1.0im]
    point, square, cross = LiftedFamily(equality, nothing, w),
                           LiftedFamily(equality, w, copy(w)),
                           LiftedFamily(equality, w, w′)
    # Mixed families on complex blocks, x then the fields' blocks; a copy
    # between two different columns is two constraints for each qᵢ, a
    # field's column with itself one.
    for (family, kind, count, blocks) in ((point, :point, 2n, 2),
                                          (square, :square, n, 2),
                                          (cross, :cross, 2n, 3))
        R = family.representative
        @test family isa LiftedFamily{Float64} && Quadratics.isMixed(R) &&
              R.layout.fields == fill(:complex, blocks) &&
              R.n == 2n * blocks && family.errors!.data.kind === kind &&
              family.count == count && family.label === :equality
    end
    # The directions are fixed columns: the core's (none for the point's
    # column, whose scalars' product is a linear part), and the last two of
    # each product of a scalar with bᵢᴴη, whose first two are written.
    @test point.fixedColumns == [[3, 4]] &&
          square.fixedColumns == [[1], [3, 4]] &&
          cross.fixedColumns == [[1, 2], [3, 4], [3, 4]]
    @test [eltype(group) for group in cross.representative.lowRank] ==
          [ComplexF64, Float64, Float64]
    @test sprint(show, cross) ==
          "LiftedFamily{Float64}(6 equality constraints on blocks of sizes " *
          "[3, 3, 3] of fields [:complex, :complex, :complex])"
    # A copy of an inequality keeps its sign between a column and itself;
    # between two different columns it is complex, without a sign.
    @test LiftedFamily(inequality, w, w).label === :inequality
    @test_throws ArgumentError LiftedFamily(inequality, nothing, w)
    @test_throws ArgumentError LiftedFamily(inequality, nothing, w;
                                            label = :inequality)
    @test_throws ArgumentError LiftedFamily(inequality, w, w′;
                                            label = :equality)
    @test_throws ArgumentError LiftedFamily(equality, w, w′;
                                            label = :inequality)
    # The definitions of a complex element type are the complex lift's: a
    # complex family, the real and imaginary parts two constraints each.
    definitions = DefinitionFamily(w)
    @test definitions isa DefinitionFamily{ComplexF64} &&
          definitions.count == 2n &&
          !Quadratics.isMixed(definitions.representative) &&
          DefinitionFamily{ComplexF64}([1.0, 2.0, 3.0]).count == 2n
    # Parts that the data leave zero are no part of the structure.
    squares = DiagonalFamily{ComplexF64}(zeros(n), zeros(n), ones(n);
                                         label = :equality)
    @test LiftedFamily(squares, w, w′).representative.lowRank === nothing &&
          length(LiftedFamily(squares, w, w′).representative.couplings) == 1
    # Refused: a complex element type for the copies, whose representative
    # is mixed, and so a Lagrangian without fields. (The lift's identities
    # are held as equalities in a mixed Lagrangian, below.)
    @test_throws ArgumentError LiftedFamily{ComplexF64}(equality, w, w′)
    @test_throws ArgumentError Lagrangian(
        Quadratic{ComplexF64}(2n; D = ones(2n), blockSizes = [n, n]), point;
        multipliers = [1.0])
end

# The identities of a complex lift along w₁ and w₂ (x of nx coordinates, the
# fields y¹ and y² copies of x), as real columns on the realified rows of
# [y¹; y²]: w₁ᴴy² = conj(w₂ᴴy¹) as Re(w₁ᴴy²) − Re(w₂ᴴy¹) = 0 and
# Im(w₁ᴴy²) + Im(w₂ᴴy¹) = 0, and Im(wᴴy) = 0 for each field, with
# Re(wᴴy) = w̃₁ᵀỹ and Im(wᴴy) = w̃₂ᵀỹ for w̃₁ = (Re w, Im w) and
# w̃₂ = (−Im w, Re w) on each coordinate's rows.
function complexIdentities(w₁, w₂)
    ofReal(w) = rowsOf(w)                                # w̃₁
    ofImaginary(w) = rowsOf(im .* w)                     # w̃₂
    none = zero(ofReal(w₁))
    return hcat([-ofReal(w₂); ofReal(w₁)], [ofImaginary(w₂); ofImaginary(w₁)],
                [ofImaginary(w₁); none], [none; ofImaginary(w₂)])
end

DEBUGGING &&
@testset "the complex lift's identities: zero at lifted points, and held \
          by a lifted program's quadratic and by its Lagrangian on S" begin
    rng = Xoshiro(1609)
    C = ComplexF64
    sizes = repeat([2, 3, 3], 3)
    w₁, w₂ = randn(rng, C, 8), randn(rng, C, 8)
    F = complexIdentities(w₁, w₂)
    # At a lifted point, yᶜ = x(xᴴw_c): w₁ᴴy² = (w₁ᴴx)(xᴴw₂) = conj(w₂ᴴy¹)
    # and wᴴy = |wᴴx|².
    x = randn(rng, C, 8)
    y¹, y² = x .* dot(x, w₁), x .* dot(x, w₂)
    @test maximum(abs, F' * [rowsOf(y¹); rowsOf(y²)]) <=
          1e2 * eps() * norm(x)^2 * (norm(w₁) + norm(w₂))^2
    # The lifted program of the Lagrangian test above at its first
    # multipliers, its slot's quadratic held to them as real equalities on
    # the rows of y¹ and y² (blocks 4 to 9, complex): solved and checked on
    # S, against the program reduced to S in BigFloat.
    cases = complexLiftedFamilies(rng, Float64; directions = (w₁, w₂))
    families = [Quadratics._familyWith(family; into)
                for (_, family, _, into) in cases]
    N = sum(sizes)
    objective = realified(Quadratic{C}(
        N; blockSizes = sizes, b = randn(rng, C, N), D = 30 .+ rand(rng, N),
        lowRank = LowRank(randn(rng, C, N), randn(rng, C), 0.5)))
    λ = 0.05 .* randn(rng, length(families))
    L = Lagrangian(objective, families; evalSlots = 1, multipliers = λ)
    assemble!(L, 1)
    q = quadratic(L, 1)
    identities = Equalities(F; support = collect(4:9))
    held = Quadratic{Float64}(q.n; c = q.c, b = q.b, D = q.D,
                              couplings = q.couplings,
                              lowRank = [q.lowRank; identities],
                              blockSizes = sizes, fields = q.layout.fields,
                              completeSquares = false)
    @test Quadratics.isMixed(held) &&
          equalityCount(held) == (real = 4, complex = 0)
    Q̂, _ = denseMixed(mixedDataOf(q))
    F̂ = zeros(BigFloat, 1 + 2N, 4)
    F̂[1 .+ (2sum(sizes[1:3])+1 : 2N), :] .= F
    ref = programOnS(Q̂, Tuple{Int, Matrix{BigFloat}}[], F̂,
                     zeros(BigFloat, 2N, 0), BigFloat[])
    result = solve(held)
    @test result.status === :converged &&
          relativeError(result.x, ref.x) <= 1e3 * ref.condition * eps()
    @test maximum(abs, equalityErrors(held, result.x)) <= 1e3 * eps()
    check = definiteCheck(held; method = DirectEigen(Float64))
    @test abs(check.λ - ref.values[1]) <= 1e3 * eps() * normBound(held)
    # The same program as a Lagrangian whose mixed objective is held to
    # the identities (developer notes §10, "Equalities", on mixed layouts):
    # its slot's quadratic is that quadratic, and its point, its check and
    # its dual are the program's on S.
    heldObjective = Quadratic{Float64}(
        objective.n; c = objective.c, b = objective.b, D = objective.D,
        lowRank = [objective.lowRank; identities], blockSizes = sizes,
        fields = objective.layout.fields, completeSquares = false)
    LS = Lagrangian(heldObjective, families; evalSlots = 1, multipliers = λ)
    c = solved!(LS, 1)
    slot = quadratic(LS, 1)
    @test Quadratics.isMixed(slot) &&
          equalityCount(slot) == (real = 4, complex = 0)
    xS, _ = moments(LS, 1)
    @test c.status === :converged &&
          relativeError(xS, ref.x) <= 1e3 * ref.condition * eps()
    @test maximum(abs, equalityErrors(slot, xS)) <= 1e3 * eps()
    checked = definiteCheck!(LS, 1; method = DirectEigen(Float64))
    @test abs(checked.λ - ref.values[1]) <= 1e3 * eps() * normBound(held)
    @test definiteness(LS, 1) ===
          (ref.values[1] > 0 ? :verified : :violated)
    c = certificates(LS, 1)
    @test ref.D <= c.dual &&
          abs(c.rawDual - ref.D) <= 1e3 * ref.condition * eps() * ref.scale
end

# =============================================================================
# A randomized campaign
# =============================================================================

# A random lift in a Lagrangian, and how far its operations are from the
# copies formed densely, in units of the tolerance (at most 1 passes): x on
# two or three blocks, a pointwise structure on two of them in either
# order, parts of its data zero at random, two directions, each dense or a
# coordinate's, the three kinds of copy and a field's definitions, and up
# to two wall sources. A finding is reproduced by `liftedProbe(seed, T)`.
function liftedProbe(seed, ::Type{T}; to = identity) where {T}
    rng = Xoshiro(seed)
    RealT = real(T)
    tol = 1e2 * eps(RealT)
    n, extra = rand(rng, 2:4), rand(rng, 0:2)
    sizes = extra > 0 ? [extra, n, n] : [n, n]
    Kx, nx = length(sizes), sum(sizes)
    at = shuffle(rng, [Kx - 1, Kx])
    sometimes(v) = rand(rng) < 0.25 ? zero(v) : v
    D = rnd(rng, RealT, n, 2)
    rand(rng) < 0.25 && (D[:, rand(rng, 1:2)] .= 0)
    coupled = rand(rng, Bool)
    data = (c = sometimes(rnd(rng, RealT, n)),
            B = sometimes(rnd(rng, RealT, n, 2)), D,
            pairs = coupled ? [(1, 2)] : Tuple{Int, Int}[],
            Ξ = rnd(rng, RealT, n, coupled ? 1 : 0))
    base = PointwiseFamily(
        n; fields = [:real, :real], c = data.c,
        b = [data.B[:, 1], data.B[:, 2]], d = [data.D[:, 1], data.D[:, 2]],
        couplings = coupled ? [(1, 2) => data.Ξ[:, 1]] : (),
        label = :equality)
    direction() = rand(rng) < 0.3 ? RealT.(1:nx .== rand(rng, 1:nx)) :
                                    rnd(rng, RealT, nx)
    w₁, w₂ = direction(), direction()
    w₁ == w₂ && (w₂ = rnd(rng, RealT, nx))
    x, y¹, y² = 1:Kx, Kx+1:2Kx, 2Kx+1:3Kx
    lifted(a, b) = LiftedFamily(base, a, b; blockSizes = sizes, at)
    cases = [(lifted(nothing, w₂), denseLifted(data, sizes, at, nothing, w₂),
              [x; y²[at]]),
             (lifted(w₁, w₁), denseLifted(data, sizes, at, w₁, w₁),
              [x; y¹[at]]),
             (lifted(w₁, w₂), denseLifted(data, sizes, at, w₁, w₂),
              [x; y¹[at]; y²[at]]),
             (DefinitionFamily(w₂; blockSizes = sizes), denseDefinitions(w₂),
              [x; y²])]
    N, F, K = 3nx, length(cases), rand(rng, 0:2)
    objective = Quadratic{T}(N; blockSizes = repeat(sizes, 3),
                             b = rnd(rng, T, N),
                             D = 30 .+ rand(rng, RealT, N))
    families = [Quadratics._familyWith(family; into)
                for (family, _, into) in cases]
    λ = RealT.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = max(K, 1))
    r = [rnd(rng, RealT, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    constraints = [placedConstraints(cases[f][2], L.objective.layout,
                                     L.into[f]) for f in 1:F]
    # The largest excess of |found − value| over the tolerance times the
    # terms; an entry with no term must be zero.
    excess(found, value, terms) = maximum(
        (t > 0 ? Float64(abs(a - b) / (tol * t)) : a == b ? 0.0 : Inf)
        for (a, b, t) in zip(big.(Array(found)), value, terms); init = 0.0)
    worst = exactly(T) do
        Q̂, M̂ = denseHomogeneous(L.objective)
        Q̂, M̂ = Matrix{Complex{BigFloat}}(Q̂), Matrix{BigFloat}(M̂)
        for f in 1:F, i in eachindex(r[f])
            weight = big(λ[f]) * big(r[f][i])
            Q̂ .+= weight .* constraints[f][i][1]
            M̂ .+= abs(weight) .* constraints[f][i][2]
        end
        excess(denseHomogeneous(quadratic(L, 1))[1], Q̂, M̂)
    end
    point, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, N, 1 + K)
    for f in 1:F
        count = L.families[f].count
        ref = exactly(() -> denseOperations(constraints[f], point, Y, Z), T)
        P = pairings!(to(zeros(RealT, count, 1 + K, 1 + K)), L, 1, f)
        dE = errorsAlong!(to(zeros(RealT, count, 1 + K)), L, 1, f, to(Z))
        norms = gradientNorms!(to(zeros(RealT, count, 1 + K)), L, 1, f)
        worst = max(worst, excess(P, ref.P, ref.Pterms),
                    excess(dE, ref.dE, ref.dEterms),
                    excess(norms, ref.N, ref.Nterms))
        if K > 0
            cross = crossPairings!(zeros(RealT, K, K), L, 1, f)
            largest(A) = [maximum(abs.(A[:, 1 + k, 1 + l]))
                          for k in 1:K, l in 1:K]
            worst = max(worst, excess(cross, largest(ref.P),
                                      largest(ref.Pterms)))
        end
    end
    return worst
end

@testset "lifted programs at random: the slot's quadratic and every \
          operation of the families against the copies formed densely" begin
    for seed in 1:(EXTENDED ? 200 : 12)
        worst = liftedProbe(seed, Float64)
        worst <= 1 || @info "liftedProbe($seed, Float64) is $worst times " *
                            "its tolerance"
        @test worst <= 1
    end
end

# A random complex lift in a Lagrangian, as `liftedProbe` draws a real one,
# and how far its operations are from the copies formed densely, in units
# of the tolerance (at most 1 passes): x on two or three complex blocks, a
# complex pointwise structure on two of them in either order, parts of its
# data zero at random, two complex directions, each dense or a coordinate's
# times a phase, the three kinds of copy, a field's definitions and the base
# itself, and up to two wall sources. A finding is reproduced by
# `complexLiftedProbe(seed)`.
function complexLiftedProbe(seed; to = identity)
    rng = Xoshiro(seed)
    T, C = Float64, ComplexF64
    tol = 1e2 * eps(T)
    n, extra = rand(rng, 2:4), rand(rng, 0:2)
    sizes = extra > 0 ? [extra, n, n] : [n, n]
    Kx, nx = length(sizes), sum(sizes)
    at = shuffle(rng, [Kx - 1, Kx])
    sometimes(v) = rand(rng) < 0.25 ? zero(v) : v
    D = rnd(rng, T, n, 2)
    rand(rng) < 0.25 && (D[:, rand(rng, 1:2)] .= 0)
    coupled = rand(rng, Bool)
    data = (c = sometimes(rnd(rng, T, n)), B = sometimes(rnd(rng, C, n, 2)),
            D, pairs = coupled ? [(1, 2)] : Tuple{Int, Int}[],
            Ξ = rnd(rng, C, n, coupled ? 1 : 0))
    base = PointwiseFamily(
        n; fields = [:complex, :complex], c = data.c,
        b = [data.B[:, 1], data.B[:, 2]], d = [data.D[:, 1], data.D[:, 2]],
        couplings = coupled ? [(1, 2) => data.Ξ[:, 1]] : (),
        label = :equality)
    direction() = rand(rng) < 0.3 ?
                  cis(2π * rand(rng)) .* C.(1:nx .== rand(rng, 1:nx)) :
                  rnd(rng, C, nx)
    w₁, w₂ = direction(), direction()
    w₁ == w₂ && (w₂ = rnd(rng, C, nx))
    x, y¹, y² = 1:Kx, Kx+1:2Kx, 2Kx+1:3Kx
    lifted(a, b) = LiftedFamily(base, a, b; blockSizes = sizes, at)
    dense(a, b) = denseComplexLifted(data, sizes, at, a, b)
    structure = [realifiedForm((Q, abs.(Q)))
                 for Q in (denseComplexStructure(data, i) for i in 1:n)]
    cases = [(lifted(nothing, w₂), dense(nothing, w₂), [x; y²[at]]),
             (lifted(w₁, w₁), dense(w₁, w₁), [x; y¹[at]]),
             (lifted(w₁, w₂), dense(w₁, w₂), [x; y¹[at]; y²[at]]),
             (DefinitionFamily(w₂; blockSizes = sizes),
              denseComplexDefinitions(w₂), [x; y²]),
             (base, structure, x[at])]
    N, F, K = 3nx, length(cases), rand(rng, 0:2)
    objective = realified(Quadratic{C}(N; blockSizes = repeat(sizes, 3),
                                       b = rnd(rng, C, N),
                                       D = 30 .+ rand(rng, T, N)))
    families = [Quadratics._familyWith(family; into)
                for (family, _, into) in cases]
    λ = T.(0.02 .+ 0.03 .* rand(rng, F)) .* rand(rng, (-1, 1), F)
    L = Lagrangian(to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = max(K, 1))
    r = [rnd(rng, T, family.count) for family in families]
    foreach(f -> updateRepresentative!(L, f, r[f]), 1:F)
    foreach(_ -> addWallSource!(L, to(rnd(rng, T, 2N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    constraints = [placedConstraints(cases[f][2], L.objective.layout,
                                     L.into[f]) for f in 1:F]
    # The largest excess of |found − value| over the tolerance times the
    # terms; an entry with no term must be zero.
    excess(found, value, terms) = maximum(
        (t > 0 ? Float64(abs(a - b) / (tol * t)) : a == b ? 0.0 : Inf)
        for (a, b, t) in zip(big.(Array(found)), value, terms); init = 0.0)
    Q̂, M̂ = denseMixed(mixedDataOf(L.objective))
    for f in 1:F, i in eachindex(r[f])
        weight = big(λ[f]) * big(r[f][i])
        Q̂ .+= weight .* constraints[f][i][1]
        M̂ .+= abs(weight) .* constraints[f][i][2]
    end
    worst = excess(denseMixed(mixedDataOf(quadratic(L, 1)))[1], Q̂, M̂)
    point, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, 2N, 1 + K)
    for f in 1:F
        count = L.families[f].count
        ref = denseOperations(constraints[f], point, Y, Z)
        P = pairings!(to(zeros(T, count, 1 + K, 1 + K)), L, 1, f)
        dE = errorsAlong!(to(zeros(T, count, 1 + K)), L, 1, f, to(Z))
        norms = gradientNorms!(to(zeros(T, count, 1 + K)), L, 1, f)
        worst = max(worst, excess(P, ref.P, ref.Pterms),
                    excess(dE, ref.dE, ref.dEterms),
                    excess(norms, ref.N, ref.Nterms))
        if K > 0
            cross = crossPairings!(zeros(T, K, K), L, 1, f)
            largest(A) = [maximum(abs.(A[:, 1 + k, 1 + l]))
                          for k in 1:K, l in 1:K]
            worst = max(worst, excess(cross, largest(ref.P),
                                      largest(ref.Pterms)))
        end
    end
    return worst
end

@testset "complex lifted programs at random: the slot's quadratic and \
          every operation of the families against the copies formed \
          densely" begin
    for seed in 1:(EXTENDED ? 200 : 12)
        worst = complexLiftedProbe(seed)
        worst <= 1 || @info "complexLiftedProbe($seed) is $worst times its " *
                            "tolerance"
        @test worst <= 1
    end
end
