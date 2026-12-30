# The full dual's operations, in the underlying multipliers
# (src/qcqp/underlying.jl): the quadratic of a direction, the derivative of
# a family's point errors along a motion of the moment's factor, and the
# norms of their gradients there, against the underlying constraints formed
# densely in BigFloat.

using Quadratics: underlyingQuadratic!, errorsAlong!, gradientNorms!,
    retract

# A program on three blocks of m coordinates with a diagonal family, two
# product families, a pointwise family and a scalar constraint, placed out
# of order, and its Lagrangian inside the wall with K sources, solved; with
# `opaque`, the families but the scalar constraint behind OpaqueErrors,
# which no closed form knows.
function underlyingInstance(rng, T, B; m = 3, K = 2, opaque = false)
    RealT = real(T)
    sizes, N = [m, m, m], 3m
    field = T <: Complex ? :complex : :real
    objective = Quadratic{T}(N; blockSizes = sizes, b = rnd(rng, T, N),
                             D = 8 .+ rand(rng, RealT, N),
                             lowRank = LowRank(rnd(rng, T, N), rnd(rng, T),
                                               RealT(0.5)))
    families = ConstraintFamily[
        DiagonalFamily(rnd(rng, RealT, m), rnd(rng, T, m), rnd(rng, RealT, m);
                       label = :equality, into = [2]),
        ProductFamily(rnd(rng, T, m), rnd(rng, T, m), rnd(rng, T, m),
                      rnd(rng, T); label = :inequality, into = [1]),
        # Written on its second block, placed on blocks 3 and 1.
        ProductFamily(rnd(rng, T, m), rnd(rng, T, m), rnd(rng, T, 2m),
                      rnd(rng, T); label = :equality, blockSizes = [m, m],
                      written = [2], into = [3, 1]),
        PointwiseFamily(m; fields = [field, field], c = rnd(rng, RealT, m),
                        b = [rnd(rng, T, m), rnd(rng, T, m)],
                        d = [rnd(rng, RealT, m), rnd(rng, RealT, m)],
                        couplings = [(1, 2) => rnd(rng, T, m)],
                        label = :inequality, into = [1, 3]),
        ScalarConstraint(Quadratic{T}(
            N; blockSizes = sizes, c = rnd(rng, RealT), b = rnd(rng, T, N),
            D = rnd(rng, RealT, N),
            lowRank = LowRank(rnd(rng, T, N), rnd(rng, T), RealT(0.3)));
            label = :inequality)]
    if opaque
        families = ConstraintFamily[
            [ConstraintFamily(family.representative, family.update!,
                              family.combine!, OpaqueErrors(family.errors!);
                              count = family.count, label = family.label,
                              fixedColumns = family.fixedColumns,
                              into = family.into)
             for family in families[1:4]]; families[5]]
    end
    L = Lagrangian(B.to(objective), families;
                   multipliers = [0.1, 0.05, 0.05, 0.05, 0.02],
                   evalSlots = 1, wallCapacity = K)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, N));
                                μ = 0.1 + 0.3 * rand(rng)), 1:K)
    solved!(L, 1)
    return L
end

# The underlying constraints of family f of a Lagrangian as dense
# homogeneous matrices on the Lagrangian's variable, each with the
# magnitudes of its entries' terms: `reference`'s family (one with closed
# forms, in the same place) gives the constraints on its own blocks, whose
# rows the placement maps.
function denseUnderlying(L, f, reference = L)
    layout, N = L.objective.layout, L.objective.n
    rows = reduce(vcat, [collect(blockRange(layout, b)) for b in L.into[f]])
    index = [1; 1 .+ rows]
    return map(underlyingConstraints(reference.families[f])) do q
        Q̂, M̂ = denseHomogeneous(q)
        Q, M = zeros(eltype(Q̂), N + 1, N + 1), zeros(BigFloat, N + 1, N + 1)
        Q[index, index] .= Q̂
        M[index, index] .= M̂
        (Q, M)
    end
end

# The columns ĝᵢ,ₖ of dense constraints at the factor [x Y], their
# derivative 2 Re(ĝᵢ,ₖᴴzₖ) along Z and their squared norms, with the
# magnitudes of the terms each sums: (dE, its terms, N, its terms, G), G[i]
# the n × (1 + K) columns of constraint i.
function denseAlong(constraints, x, Y, Z)
    K = size(Y, 2)
    W = eltype(x) <: Complex || eltype(Y) <: Complex ? Complex{BigFloat} :
                                                         BigFloat
    Ẑ = [one(W) zeros(W, 1, K); W.(x) W.(Y)]
    Zb = W.(Z)
    count = length(constraints)
    dE, dEterms, N, Nterms = (zeros(BigFloat, count, 1 + K) for _ in 1:4)
    G = Matrix{W}[]
    for (i, (Q, M)) in enumerate(constraints)
        g, gTerms = (Q * Ẑ)[2:end, :], (M * abs.(Ẑ))[2:end, :]
        push!(G, g)
        for k in 1:1+K
            dE[i, k] = 2 * real(dot(g[:, k], Zb[:, k]))
            dEterms[i, k] = 2 * dot(gTerms[:, k], abs.(Zb[:, k]))
            N[i, k] = sum(abs2, g[:, k])
            Nterms[i, k] = sum(abs2, gTerms[:, k])
        end
    end
    return dE, dEterms, N, Nterms, G
end

@testset "the full dual's operations: the closed forms against the \
          underlying constraints formed densely ($(B.name), $T)" for B in
                                                                    BACKENDS,
                                                                T in B.eltypes
    rng = Xoshiro(1216)
    RealT = real(T)
    K = 2
    L = underlyingInstance(rng, T, B; K)
    N, F = L.objective.n, length(L.families)
    @test definiteness(L, 1) !== :violated
    x, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    Z = rnd(rng, T, N, 1 + K)
    tol = 1e2 * eps(RealT)
    constraints = [denseUnderlying(L, f) for f in 1:F]

    # The derivative of the point errors and the gradients' norms, each
    # entry to rounding relative to the terms it sums.
    for f in 1:F
        count = L.families[f].count
        reference = exactly(() -> denseAlong(constraints[f], x, Y, Z), T)
        dE = errorsAlong!(B.to(zeros(RealT, count, 1 + K)), L, 1, f, B.to(Z))
        @test B.name == "CPU" || dE isa B.array
        @test all(abs.(big.(Array(dE)) .- reference[1]) .<=
                  tol .* reference[2])
        norms = gradientNorms!(B.to(zeros(RealT, count, 1 + K)), L, 1, f)
        @test B.name == "CPU" || norms isa B.array
        @test all(abs.(big.(Array(norms)) .- reference[3]) .<=
                  tol .* reference[4])
        @test all(>=(0), Array(norms))
        # Along the factor itself the derivative is twice the errors'
        # terms beyond the constant: 2E for the fields' columns.
        E = Array(errors!(B.to(zeros(RealT, count, 1 + K)), L, 1, f))
        own = Array(errorsAlong!(B.to(zeros(RealT, count, 1 + K)), L, 1, f,
                                 B.to([x Y])))
        terms = exactly(() -> denseAlong(constraints[f], x, Y, [x Y])[2], T)
        @test all(abs.(big.(own[:, 2:end]) .- 2 .* big.(E[:, 2:end])) .<=
                  tol .* terms[:, 2:end])
    end

    # The quadratic of a direction in the underlying multipliers, entry by
    # entry, and its columns at the factor.
    v = [rnd(rng, RealT, family.count) for family in L.families]
    Q = underlyingQuadratic!(L, B.to.(v))
    @test B.name == "CPU" || Quadratics._deviceArray(Q) isa B.array
    reference, terms = exactly(T) do
        sum(big(v[f][i]) .* constraints[f][i][1]
            for f in 1:F for i in eachindex(v[f])),
        sum(abs(big(v[f][i])) .* constraints[f][i][2]
            for f in 1:F for i in eachindex(v[f]))
    end
    dense, _ = exactly(() -> denseHomogeneous(Q), T)
    @test all(abs.(dense .- reference) .<= tol .* terms)

    # The full dual's Hessian times v, by one solve: the columns C of Q(v)
    # at the factor, Z = A_λ⁻¹C, and the derivative of the errors along Z,
    # against 2 Re Σₖ GₖᴴA_λ⁻¹Gₖ v with every part dense in BigFloat.
    C = hMul(Q, lift(B.to(x), B.to(Y))).body
    solved = solve!(B.to(zeros(T, N, 1 + K)), L, 1, C)
    along(f) = errorsAlong!(B.to(zeros(RealT, L.families[f].count, 1 + K)),
                            L, 1, f, solved.x)
    Hv = reduce(vcat, [vec(sum(Array(along(f)); dims = 2)) for f in 1:F])
    HvReference, scale = exactly(T) do
        A = -denseHomogeneous(quadratic(L, 1))[1][2:end, 2:end]
        G = [denseAlong(constraints[f], x, Y, Z)[5] for f in 1:F]
        columns = sum(big(v[f][i]) .* G[f][i]
                      for f in 1:F for i in eachindex(v[f]))
        motion = A \ columns
        product = reduce(vcat, [
            [2 * real(dot(G[f][i], motion)) for i in eachindex(v[f])]
            for f in 1:F])
        product, maximum(abs, product)
    end
    @test all(abs.(big.(Hv) .- HvReference) .<= 1e4 * eps(RealT) * scale)
    @test B.name == "CPU" || C isa B.array
    # Host vectors are copied to the device: the same quadratic to the bit.
    first = denseHomogeneous(Q)[1]
    @test denseHomogeneous(underlyingQuadratic!(L, v))[1] == first

    # Given fields and a given point: the same at the factor [x′ Y′].
    fields, point = rnd(rng, T, N, 3), x .+ rnd(rng, T, N)
    motion = rnd(rng, T, N, 4)
    for f in 1:F
        count = L.families[f].count
        reference = exactly(
            () -> denseAlong(constraints[f], point, fields, motion), T)
        dE = errorsAlong!(B.to(zeros(RealT, count, 4)), L, 1, f, B.to(motion);
                          fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(dE)) .- reference[1]) .<=
                  tol .* reference[2])
        norms = gradientNorms!(B.to(zeros(RealT, count, 4)), L, 1, f;
                               fields = B.to(fields), point = B.to(point))
        @test all(abs.(big.(Array(norms)) .- reference[3]) .<=
                  tol .* reference[4])
    end

    # Every family at once: each operation's rows family after family, the
    # families' own calls to the bit, at the slot's factor and at a given
    # one; on the Lagrangian's device; and the rows counted.
    total = sum(family.count for family in L.families)
    every(tail...) = B.to(zeros(RealT, total, tail...))
    alone(f, tail...) = B.to(zeros(RealT, L.families[f].count, tail...))
    each(call) = reduce(vcat, [Array(call(f)) for f in 1:F])
    for (k, motion′, given) in (
            (K, B.to(Z), (;)),
            (3, B.to(motion), (; fields = B.to(fields), point = B.to(point))))
        @test isequal(Array(errors!(every(1 + k), L, 1; given...)),
                      each(f -> errors!(alone(f, 1 + k), L, 1, f; given...)))
        @test isequal(
            Array(pairings!(every(1 + k, 1 + k), L, 1; given...)),
            each(f -> pairings!(alone(f, 1 + k, 1 + k), L, 1, f; given...)))
        @test isequal(
            Array(errorsAlong!(every(1 + k), L, 1, motion′; given...)),
            each(f -> errorsAlong!(alone(f, 1 + k), L, 1, f, motion′;
                                   given...)))
        @test isequal(Array(gradientNorms!(every(1 + k), L, 1; given...)),
                      each(f -> gradientNorms!(alone(f, 1 + k), L, 1, f;
                                               given...)))
    end
    @test B.name == "CPU" || errors!(every(1 + K), L, 1) isa B.array
    @test_throws DimensionMismatch errors!(
        B.to(zeros(RealT, total + 1, 1 + K)), L, 1)
    @test_throws DimensionMismatch errorsAlong!(
        every(1 + K), L, 1, B.to(Z[:, 1:K]))

    # Sizes, the slot's stage, and the direction's shape.
    count = L.families[1].count
    @test_throws DimensionMismatch errorsAlong!(
        B.to(zeros(RealT, count, K)), L, 1, 1, B.to(Z))
    @test_throws DimensionMismatch errorsAlong!(
        B.to(zeros(RealT, count, 1 + K)), L, 1, 1, B.to(Z[:, 1:K]))
    @test_throws DimensionMismatch errorsAlong!(
        B.to(zeros(RealT, count, 1 + K)), L, 1, 1, B.to(Z[1:end-1, :]))
    @test_throws DimensionMismatch gradientNorms!(
        B.to(zeros(RealT, count + 1, 1 + K)), L, 1, 1)
    @test_throws DimensionMismatch underlyingQuadratic!(L, v[1:end-1])
    @test_throws DimensionMismatch underlyingQuadratic!(
        L, [[v[1][1:end-1]]; v[2:end]])
    @test_throws ArgumentError underlyingQuadratic!(
        L, [[RealT(NaN); v[1][2:end]], v[2:end]...])
    setMultipliers!(L, 1, multipliers(L, 1))
    @test_throws StaleEvalSlotError errorsAlong!(
        B.to(zeros(RealT, count, 1 + K)), L, 1, 1, B.to(Z))
    @test_throws StaleEvalSlotError gradientNorms!(
        B.to(zeros(RealT, count, 1 + K)), L, 1, 1)
    # The quadratic reads no slot.
    @test denseHomogeneous(underlyingQuadratic!(L, v))[1] == first
end

@testset "the full dual's operations without closed forms: the \
          polarization and the probes ($(B.name), $T)" for B in BACKENDS,
                                                           T in B.eltypes
    RealT = real(T)
    K = 2
    L = underlyingInstance(Xoshiro(1216), T, B; K)
    opaque = underlyingInstance(Xoshiro(1216), T, B; K, opaque = true)
    N = L.objective.n
    x, Y = Array(moments(opaque, 1)[1]), scaledFields(opaque, 1)
    @test x == Array(moments(L, 1)[1])
    rng = Xoshiro(77)
    Z = rnd(rng, T, N, 1 + K)
    pooled = Float64[]
    for f in 1:4
        count = L.families[f].count
        @test !(opaque.families[f] isa Union{DiagonalFamily, ProductFamily,
                                             PointwiseFamily})
        constraints = denseUnderlying(opaque, f, L)
        reference = exactly(() -> denseAlong(constraints, x, Y, Z), T)
        # The polarization rounds at the constraints' terms at the factors
        # it evaluates, [x Y] ± Z diag(t).
        dE = Array(errorsAlong!(B.to(zeros(RealT, count, 1 + K)), opaque, 1,
                                f, B.to(Z)))
        @test all(abs.(big.(dE) .- reference[1]) .<=
                  1e3 * eps(RealT) .* maximum(reference[2]; dims = 1))
        # A motion a millionth of the factor's size: the scaled
        # polarization still rounds near the derivative's own terms.
        small = RealT(1e-6) .* Z
        tiny = Array(errorsAlong!(B.to(zeros(RealT, count, 1 + K)), opaque,
                                  1, f, B.to(small)))
        scaled = exactly(() -> denseAlong(constraints, x, Y, small), T)
        @test all(abs.(big.(tiny) .- scaled[1]) .<=
                  1e3 * eps(RealT) .* maximum(scaled[2]; dims = 1))
        # The probes: each entry within what eight probes scatter, the
        # mean of eight squared normal variables at worst (below 0.02 of
        # its mean or above 6 times it less than once in 10⁵), and never
        # zero for a gradient that is not.
        estimate = Array(gradientNorms!(B.to(zeros(RealT, count, 1 + K)),
                                        opaque, 1, f))
        ratios = Float64.(estimate) ./ Float64.(reference[3])
        @test all(r -> 0.02 <= r <= 6, ratios)
        append!(pooled, vec(ratios))
        # Deterministic: the probes are drawn from a fixed seed.
        @test estimate == Array(gradientNorms!(
            B.to(zeros(RealT, count, 1 + K)), opaque, 1, f))
    end
    # Unbiased: over the families' entries the estimates average to the
    # norms. Each ratio deviates by a half at most, and a family's ratios
    # of one column share their probe, so the average is that of 15
    # independent groups at least: within 3.5 of their deviation.
    @test abs(sum(pooled) / length(pooled) - 1) <= 3.5 * 0.5 / sqrt(15)
    # A zero motion, and a motion of some columns only.
    @test all(iszero, Array(errorsAlong!(
        B.to(zeros(RealT, L.families[2].count, 1 + K)), opaque, 1, 2,
        B.to(zeros(T, N, 1 + K)))))
    partial = [Z[:, 1] zeros(T, N, K)]
    dE = Array(errorsAlong!(B.to(zeros(RealT, L.families[2].count, 1 + K)),
                            opaque, 1, 2, B.to(partial)))
    @test all(iszero, dE[:, 2:end]) && !all(iszero, dE[:, 1])
end

@testset "a family's own errorsAlong! and gradientNorms! are the ones \
          called, and are carried" begin
    rng = Xoshiro(533)
    n = 5
    objective = Quadratic(n; b = randn(rng, n), D = 3 .+ rand(rng, n))
    calls = Ref(0)
    along(dE, x, Y, Z) = (calls[] += 1; fill!(dE, 7.0))
    norms(N, x, Y) = (calls[] += 10; fill!(N, 3.0))
    built = DiagonalFamily(zeros(n), fill(0.5, n), ones(n); label = :equality)
    family = ConstraintFamily(built.representative, built.update!,
                              built.combine!, built.errors!; count = n,
                              label = :equality, errorsAlong = along,
                              gradientNorms = norms)
    @test family.errorsAlong! === along && family.gradientNorms! === norms
    @test built.errorsAlong! === nothing && built.gradientNorms! === nothing
    L = Lagrangian(objective, family; multipliers = [0.5], wallCapacity = 1)
    addWallSource!(L, randn(rng, n); μ = 0.2)
    solved!(L, 1)
    @test errorsAlong!(zeros(n, 2), L, 1, 1, randn(rng, n, 2)) ==
          fill(7.0, n, 2) && calls[] == 1
    @test gradientNorms!(zeros(n, 2), L, 1, 1) == fill(3.0, n, 2) &&
          calls[] == 11
    # Carried where a family is rebuilt: on another device, in another
    # element type, embedded and retracted.
    moved = Quadratics.adapt(Array, family)
    @test moved.errorsAlong! === along && moved.gradientNorms! === norms
    @test L.families[1].errorsAlong! === along
    single = Quadratics._familyInEltype(Float32, family)
    @test single.errorsAlong! === along && single.gradientNorms! === norms
    embedded = embed(L, [n, 2], [1])
    @test embedded.families[1].errorsAlong! === along &&
          embedded.families[1].gradientNorms! === norms
    back = retract(embedded, [1])
    @test back.families[1].errorsAlong! === along &&
          back.families[1].gradientNorms! === norms
end
