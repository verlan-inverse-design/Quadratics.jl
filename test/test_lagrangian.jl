# Tests for the Lagrangian (src/qcqp/): constraint families, the Lagrangian
# and its evaluation slots, and embedding it into a larger layout. References:
# the underlying constraints built one by one, plain weighted sums without
# combining or merging, and central differences in Double64 and BigFloat. The
# instances are the level-zero and level-one Lagrangians of subset sum
# (subsetSum.tex), which have every kind of family; the subset-sum checks
# themselves (closed forms, exact answers, weak duality) are the tests of
# SubsetSumPlayground, in the repository's test/. Helpers (rnd, BACKENDS,
# exactSystem, exactEigen, …) come from helpers.jl; internal names are
# reached as Quadratics._name.

# -----------------------------------------------------------------------------
# Instances
# -----------------------------------------------------------------------------

# Level two of subset sum (subSetSum-playground's design notes §6): the
# variable V = [x; y¹; …; yⁿ], n + 1 blocks of n, and the families of its
# developer notes' §6: the binary family on x, the lifted binaries
# (yⁱⱼ)² = yⁱⱼ on each yⁱ, the duplicates (yⁱⱼ − yʲᵢ)² = 0 and
# (yⁱᵢ − xᵢ)² = 0, absorption (xᵢ − 1)yⁱⱼ = 0 and the pivots
# yⁱⱼ(yⁱₖ − xₖ) = 0, the products written on yⁱ with their fixed sides on x
# and yⁱ. Returns the objective on x, the families, and each family's
# underlying constraints built one by one on the whole layout (the
# reference).
function levelTwo(rng, T, s, v)
    n = length(s)
    RealT = real(T)
    sizes = fill(n, n + 1)
    N = sum(sizes)
    offset(k) = (k - 1) * n
    unit(k, i) = (u = zeros(T, N); u[offset(k)+i] = 1; u)
    weights(m) = RealT.(0.5 .+ rand(rng, m))
    objective = Quadratic{T}(N; blockSizes = sizes, lowRank = LowRank(
        T.(s), T(-v); support = [1]))
    families, references = ConstraintFamily[], Vector{Vector{Any}}()
    diagonal(k, i) = Quadratic{T}(N; b = unit(k, i) ./ 2,
                                  D = real.(unit(k, i)))
    # The binary family and the lifted binaries.
    for k in 1:n+1
        push!(families, DiagonalFamily(zeros(RealT, n), fill(T(1 // 2), n),
                                       ones(RealT, n); label = :equality,
                                       weights = weights(n), into = [k]))
        push!(references, [diagonal(k, i) for i in 1:n])
    end
    # The duplicates.
    pairs = vcat([((1 + i, j), (1 + j, i)) for i in 1:n for j in i+1:n],
                 [((1, i), (1 + i, i)) for i in 1:n])
    push!(families, DifferenceFamily{T}(sizes, pairs;
                                        weights = weights(length(pairs))))
    push!(references,
          [Quadratic{T}(N; lowRank = LowRank(unit(a...) .- unit(b...)))
           for (a, b) in pairs])
    # Absorption, then the pivots: products written on yⁱ.
    product(i, aₓ, aᵧ, α) = ProductFamily(
        ones(T, n), zeros(T, n), [aₓ; aᵧ], α; label = :equality,
        blockSizes = [n, n], written = [2], weights = weights(n),
        into = [1, 1 + i])
    side(i, aₓ, aᵧ, α, j) = Quadratic{T}(N; lowRank = LowRank(
        [((unit(1 + i, j), zero(T)),
          ([aₓ; zeros(T, (i - 1) * n); aᵧ; zeros(T, (n - i) * n)], α))];
        weights = [-1]))
    basis(j) = T.(1:n .== j)
    for i in 1:n, (aₓ, aᵧ, α) in
        vcat([(basis(i), zeros(T, n), T(-1))],
             [(-basis(k), basis(k), zero(T)) for k in 1:n])
        push!(families, product(i, aₓ, aᵧ, α))
        push!(references, [side(i, aₓ, aᵧ, α, j) for j in 1:n])
    end
    return objective, families, references
end

# =============================================================================
# Constraint families
# =============================================================================

DEBUGGING &&
@testset "families: construction, representatives and checks" begin
    rng = Xoshiro(302)
    n = 5
    c₀, b₀, d₀, r = randn(rng, n), randn(rng, n), randn(rng, n), randn(rng, n)
    family = DiagonalFamily(c₀, b₀, d₀; label = :inequality, weights = r)
    R = family.representative
    @test R.c ≈ sum(r .* c₀) && R.b == r .* b₀ && R.D.diag == r .* d₀
    @test family.count == n &&
          family.label === :inequality &&
          !Quadratics._isScalar(family) &&
          family.fixedColumns === nothing
    @test family isa DiagonalFamily{Float64} &&
          !(family isa ProductFamily) &&
          !(family isa ScalarConstraint)
    @test occursin("DiagonalFamily{Float64}(5 inequality constraints",
                   sprint(show, family))
    # The representative is Σᵢ rᵢqᵢ: at a point, against the constraints one
    # by one.
    x = randn(rng, n)
    @test evaluate(R, x) ≈
          sum(r[i] * (c₀[i] + 2b₀[i] * x[i] - d₀[i] * x[i]^2) for i in 1:n)

    s, t, a, α = randn(rng, n), randn(rng, n), randn(rng, n), 0.7
    product = ProductFamily(s, t, a, α; label = :inequality, weights = r)
    P = product.representative
    @test size(only(P.lowRank).U, 2) == 2 && product.fixedColumns == [2]
    @test Array(only(P.lowRank).U[:, 2]) == a  # the fixed side, stored as given
    @test evaluate(P, x) ≈
          sum(r[i] * (s[i] * x[i] + t[i]) * (dot(a, x) + α) for i in 1:n)

    q = Quadratic(n; b = randn(rng, n), D = rand(rng, n))
    scalar = ScalarConstraint(q; label = :equality)
    @test scalar isa ScalarConstraint{Float64} &&
          Quadratics._isScalar(scalar) &&
          scalar.count == 1 &&
          scalar.fixedColumns === :all
    @test scalar.representative !== q &&
          evaluate(scalar.representative, x) == evaluate(q, x)    # a copy
    @test occursin("ScalarConstraint{Float64}(1 equality constraint",
                   sprint(show, scalar))

    # Checks.
    @test_throws ArgumentError DiagonalFamily(c₀, b₀, d₀; label = :lessThan)
    @test_throws DimensionMismatch DiagonalFamily(c₀, b₀[1:4], d₀;
                                                  label = :equality)
    @test_throws ArgumentError DiagonalFamily(c₀, b₀, d₀ .+ 1im;
                                              label = :equality)
    @test_throws ArgumentError DiagonalFamily(c₀, b₀, d₀; label = :equality,
                                              weights = r .+ 1im)
    @test_throws DimensionMismatch ProductFamily(s, t, a[1:4], α;
                                                 label = :equality)
    @test_throws ArgumentError ConstraintFamily(R, identity, nothing, identity;
                                                count = n, label = :equality)
    @test_throws ArgumentError ConstraintFamily(R, identity, identity, identity;
                                                count = 0, label = :equality)
    @test_throws DimensionMismatch DiagonalFamily(c₀, b₀, d₀; label = :equality,
                                                  into = [1, 2])
    two = Quadratic(4; D = ones(4), blockSizes = [2, 2])
    @test_throws ArgumentError ConstraintFamily(
        two, identity, identity, identity;
        count = 4, label = :equality, into = [3, 3])
end

DEBUGGING &&
@testset "families: element types, and a Lagrangian adopts its families in \
          its own" begin
    rng = Xoshiro(320)
    n = 6
    c₀, b₀, d₀, r = randn(rng, n), randn(rng, n), rand(rng, n), rand(rng, n)
    # {T}: the representative in T, the data in T's precision (real data in
    # real(T)).
    f32 = DiagonalFamily{Float32}(c₀, b₀, d₀; label = :inequality, weights = r)
    @test f32 isa DiagonalFamily{Float32} &&
          eltype(f32.representative) === Float32
    @test f32.update!.c₀ isa Vector{Float32} &&
          f32.update!.b₀ isa Vector{Float32} &&
          f32.errors!.d₀ isa Vector{Float32}
    @test f32.representative.b == Float32.(r) .* Float32.(b₀)
    fc = DiagonalFamily{ComplexF64}(c₀, b₀, d₀; label = :inequality)
    @test eltype(fc.representative) === ComplexF64 &&
          fc.update!.b₀ isa Vector{Float64}       # real data stay real
    # The promotion.
    @test eltype(DiagonalFamily(
        1:n, 1:n, 1:n; label = :equality).representative) === Float64
    s, t, a = randn(rng, n), randn(rng, n), randn(rng, n)
    p32 = ProductFamily{Float32}(s, t, a, 0.3; label = :inequality)
    @test p32 isa ProductFamily{Float32} &&
          p32.errors!.α isa Float32 &&
          p32.update!.s isa Vector{Float32}
    q = Quadratic(n; b = randn(rng, n), D = rand(rng, n))
    @test eltype(ScalarConstraint{Float32}(
        q; label = :equality).representative) === Float32
    @test_throws InexactError DiagonalFamily{Float64}(c₀, b₀ .+ 1im, d₀;
                                                      label = :equality)

    # A Lagrangian converts a family of another element type completely: the
    # representative and the data its update and point errors use.
    set = rand(rng, 1:2n, n)
    objective = Quadratic{Float32}(
        n; lowRank = LowRank(Float32.(set), -Float32(sum(set) ÷ 2)))
    host = DiagonalFamily(zeros(n), fill(0.5, n), ones(n);
                          label = :equality)        # Float64
    native = DiagonalFamily{Float32}(zeros(n), fill(0.5, n), ones(n);
                                     label = :equality)
    for B in REAL_BACKENDS
        L64, L32 = (Lagrangian(B.to(objective), family; multipliers = [1.0],
                               wallCapacity = 1) for family in (host, native))
        family = L64.families[1]
        @test family isa DiagonalFamily{Float32} &&
              eltype(family.update!.b₀) === Float32
        @test eltype(family.errors!.c₀) === Float32 &&
              Quadratics._isOnDevice(family.update!.b₀) == (B.name != "CPU")
        foreach(L -> addWallSource!(L, B.to(Float32.(randn(Xoshiro(1), n)))),
                (L64, L32))
        c64, c32 = solved!(L64, 1), solved!(L32, 1)
        # Exact data: bit for bit.
        @test all(name -> isequal(getfield(c64, name), getfield(c32, name)),
                  (:dual, :rawDual, :dualScale, :energy, :penalizedDual,
                   :shor, :gap, :pointErrors, :defect))
        # One family alone, or a tuple, is the vector of one.
        for families in (native, (native,))
            @test isequal(solved!(Lagrangian(B.to(objective), families;
                                             multipliers = [1.0]), 1).rawDual,
                          solved!(Lagrangian(B.to(objective), [native];
                                             multipliers = [1.0]), 1).rawDual)
        end
    end

    # The review's script: a Float32 objective built from integers, the family
    # in Float32 from a Float64 vector (0.5 .* ones(Float32, n) is Float64),
    # Float64 multipliers, two evaluation slots, one workspace.
    m = 32
    set = rand(Xoshiro(321), 1:2m, m)
    value = sum(set .* rand(Xoshiro(322), [0, 1], m))
    objective = Quadratic{Float32}(m; c = value^2, b = set,
                                   lowRank = LowRank([(set, set)]))
    selector = DiagonalFamily{Float32}(zeros(Float32, m),
                                       0.5 .* ones(Float32, m),
                                       ones(Float32, m); label = :equality)
    @test selector.update!.b₀ isa Vector{Float32}
    for B in REAL_BACKENDS
        L = Lagrangian(B.to(objective), [selector], multipliers = [1.0],
                       evalSlots = 2, workspaces = 1, wallCapacity = 5)
        @test occursin("Lagrangian{Float32}(n = 32, 1 family, " *
                       "2 evaluation slots, 1 workspace",
                       sprint(show, L))
        assemble!(L, 2)
        solve!(L, 2)
        definiteCheck!(L, 2)
        c = certificates(L, 2)
        @test c.status === :converged &&
              c.definiteness === :verified &&
              c.certified
        @test c.defect <= 1e3 * eps(Float32) * (abs(c.rawDual) + abs(c.shor))
    end
end

DEBUGGING &&
@testset "families: update, combine rules against weightedSum, \
          point errors ($(B.name), $T)" for B in BACKENDS,
                                            T in B.eltypes
    rng = Xoshiro(303)
    n = 6
    RealT = real(T)
    c₀, b₀, d₀ = B.to(rnd(rng, RealT, n)), B.to(rnd(rng, T, n)),
                 B.to(rnd(rng, RealT, n))
    s, t, a, α = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n)),
                 B.to(rnd(rng, T, n)), rnd(rng, T)
    families = [DiagonalFamily(c₀, b₀, d₀; label = :inequality),
                ProductFamily(s, t, a, α; label = :inequality)]
    for family in families
        R = family.representative
        r₁, r₂ = B.to(rnd(rng, RealT, n)), B.to(rnd(rng, RealT, n))
        # update! writes the vector: the representative of r₁ built afresh.
        fresh(r) = (family isa ConstraintFamily &&
                    family.combine! isa Quadratics._DiagonalCombine) ?
                   DiagonalFamily(c₀, b₀, d₀; label = :inequality,
                                  weights = r).representative :
                   ProductFamily(s, t, a, α; label = :inequality,
                                 weights = r).representative
        Rq = copy(R)
        family.update!(R, r₁)
        family.update!(Rq, r₂)
        dense(q) = denseHomogeneous(q)[1]
        @test dense(R) ≈ dense(fresh(r₁)) rtol = 10 * eps(RealT)
        # combine! is λR + νQ within the structure: the weighted sum's quadratic
        # (which appends the columns), at the structure's rank.
        λ, ν = rnd(rng, RealT), rnd(rng, RealT)
        target = copy(R)
        family.combine!(target, λ, R, ν, Rq)
        summed = λ .* dense(R) .+ ν .* dense(Rq)
        @test norm(dense(target) - summed) <= 100 * eps(RealT) * norm(summed)
        target.lowRank === nothing || @test size(only(target.lowRank).U, 2) ==
              2 <
              size(only(weightedSum([λ, ν], [R, Rq]).lowRank).U, 2)
        @test dense(target) ≈
              dense(fresh(λ .* r₁ .+ ν .* r₂)) rtol = 100 * eps(RealT)
        # Into Q itself (a fold): Q is read before it is written.
        family.combine!(Rq, λ, R, ν, Rq)
        @test isequal(dense(Rq), dense(target))
        # The point errors against the underlying constraints built one by one
        # (LowRank pairs for the products) and paired, and g = rᵀ(E·1).
        x, Y = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
        E = B.to(zeros(RealT, n, 3))
        family.errors!(E, x, Y)
        Ehost = Array(E)
        for i in 1:n
            eᵢ = zeros(T, n)
            eᵢ[i] = 1
            qᵢ =
                family.combine! isa Quadratics._DiagonalCombine ?
                Quadratic{T}(
                    n;
                    c = Array(c₀)[i],
                    b = Array(b₀)[i] .* eᵢ,
                    D = Array(d₀)[i] .* real.(eᵢ)) :
                Quadratic{T}(
                    n;
                    lowRank = LowRank(
                        [(
                            (conj(Array(s)[i]) .* eᵢ, Array(t)[i]),
                            (Array(a), α))];
                        weights = [-1]))
            xh, Yh = Array(x), Array(Y)
            tol = 1e3 * eps(RealT)
            @test within(Ehost[i, 1], evaluate(qᵢ, xh)) rtol = tol atol = tol
            @test within(Ehost[i, 1] + Ehost[i, 2] + Ehost[i, 3],
                         pair(qᵢ, xh, Yh)) rtol = tol atol = tol
        end
        @test within(pair(R, x, Y),
                     dot(Array(r₁), vec(sum(Ehost; dims = 2)))) rtol =
            1e3 * eps(RealT)
    end
    # The scalar constraint pairs q with each column.
    q = B.to(randomQuadratic(rng, T, n))
    scalar = ScalarConstraint(q; label = :inequality)
    x, Y = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
    E = B.to(zeros(RealT, 1, 3))
    scalar.errors!(E, x, Y)
    @test within(sum(Array(E)), pair(q, x, Y)) rtol = 1e3 * eps(RealT)
    @test within(Array(E)[1], evaluate(q, x)) rtol = 1e3 * eps(RealT)
    @test scalar.update!(q, nothing) === q
end

# =============================================================================
# Assembly and folding
# =============================================================================


DEBUGGING &&
@testset "assembly: the evaluation slot's quadratic is the plain \
          weighted sum, with 7 columns ($(B.name), $T)" for B in BACKENDS,
                                                            T in B.eltypes
    rng = Xoshiro(305)
    n, l, u = 8, 3.0, 5.0
    s = Float64.(rand(rng, 1:50, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l, u)
    L = Lagrangian(B.to(objective), families;
                   multipliers = [1.0, 0.3, 0.2, 0.4, 0.1, 0.6], evalSlots = 2)
    F = length(families)
    # A fold, so that the compressed constraints are active and differ.
    compress!(L; families = [2, 4])
    m = multipliers(L, 1)
    m[1:F] .= [1.2, 0.5, 0.25, 0.3, 0.15, 0.7]
    setMultipliers!(L, 1, m)
    assemble!(L, 1)
    q = quadratic(L, 1)
    # The plain weighted sum, neither combined nor merged: 1 + 2·4·2 + 2 = 19
    # columns against the evaluation slot's 7 (the objective, four written
    # columns, the two fixed sides).
    terms = Any[L.objective]
    α = [1.0]
    for f in 1:F
        push!(terms, place(L.representatives[f], L.into[f])); push!(α, m[f])
        L.compressed[f] === nothing && continue
        push!(terms, place(L.compressed[f], L.into[f])); push!(α, m[F + f])
    end
    plain = weightedSum(α, terms; blockSizes = [n])
    @test size(only(plain.lowRank).U, 2) == 19 &&
          size(only(q.lowRank).U, 2) == 7
    x, Y = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
    # The same sum, dense, from the terms' parts (one block: placed as they
    # are).
    Q̂ = sum(αₖ .* denseHomogeneous(term isa Quadratic ? term : term.q)[1]
            for (αₖ, term) in zip(α, terms))
    scale = norm(Q̂) * (1 + norm(Array(x)))^2
    x̂, F̂ = vcat(1, Array(x)), [1 zeros(1, 2); Array(x) Array(Y)]
    @test abs(evaluate(q, x) - real(x̂' * Q̂ * x̂)) <=
          100 * eps(real(T)) * scale
    @test abs(pair(q, x, Y) - real(tr(F̂' * Q̂ * F̂))) <=
          100 * eps(real(T)) * scale * (1 + norm(Array(Y)))^2
    @test norm(Array(homogeneousMatrix(q)) - Q̂) <=
          100 * eps(real(T)) * norm(Q̂)
    # The objective's column and offset are copied, never rounded.
    @test Array(only(q.lowRank).U[:, 1]) == T.(s) &&
          Array(only(q.lowRank).β)[1] == T(-(floor(sum(s) / 2) + 1))
end

DEBUGGING &&
@testset "assembly: fixed columns untouched, \
          nothing rebuilt or reallocated" begin
    rng = Xoshiro(306)
    n = 6
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, Float64, s, floor(sum(s) / 2) + 1;
                                   l = 2.0, u = 4.0)
    L = Lagrangian(objective, families;
                   multipliers = [1.0, 0.3, 0.2, 0.4, 0.1, 0.6], evalSlots = 2)
    evalSlot = L.evalSlots[1]
    plan, q, U = evalSlot.plan, evalSlot.quadratic,
                 only(evalSlot.quadratic.lowRank).U
    fixedSides() = ([Array(only(L.representatives[f].lowRank).U[:, 2])
                     for f in 2:5],
                    [Array(only(L.representatives[f].lowRank).β)[2]
                     for f in 2:5],
                    [Array(only(evalSlot.copies[f].lowRank).U[:, 2])
                     for f in 2:5])
    before = fixedSides()
    for step in 1:3
        updateRepresentative!(L, 2, rand(rng, n))
        updateRepresentative!(L, 1, 0.5 .+ rand(rng, n))
        compress!(L; families = [step + 1])
        setMultipliers!(L, 1,
                        vcat([1.0, 0.3, 0.2, 0.4, 0.1, 0.6] .* (1 + 0.1step),
                             multipliers(L, 1)[7:12]))
        assemble!(L, 1)
        solve!(L, 1)
    end
    @test fixedSides() == before                         # exactly
    @test evalSlot.plan === plan &&
          evalSlot.quadratic === q &&
          only(q.lowRank).U === U
    # Merged fixed columns in the evaluation slot: (1, −l) and (−1, u), copied
    # exactly.
    Uq = Array(U)
    @test Uq[:, 3] == ones(n) && Uq[:, 5] == -ones(n)
end

DEBUGGING &&
@testset "folding: the dual unchanged, the multipliers moved \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(307)
    n = 7
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    L = Lagrangian(B.to(objective), families;
                   multipliers = [1.0, 0.3, 0.0, 0.4, 0.1, 0.6], evalSlots = 2,
                   wallCapacity = 1)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.25)
    F = length(families)
    reference = solved!(L, 1)
    tolerance(c) = 1e3 * eps(real(T)) * (abs(c.rawDual) + abs(c.energy) + 1)
    # A sub-selection: family 3 has λ = 0 and an inactive Q (skipped), the
    # scalar constraint 6 is skipped, 2 and 4 fold.
    compress!(L; families = [2, 3, 4, 6])
    m = multipliers(L, 1)
    @test m[[2, 4]] == [0, 0] &&
          m[F .+ [2, 4]] == [1, 1] &&
          m[3] == 0 &&
          m[F + 3] == 0 &&
          m[6] == 0.6 &&
          m[F + 6] == 0
    @test activeMultipliers(L) ==
          vcat(trues(F), [false, true, false, true, false, false])
    @test all(evalSlot -> evalSlot.stage === :multipliers &&
                          evalSlot.definiteness === :unverified, L.evalSlots)
    # copied into the other evaluation slots
    @test multipliers(L, 2) == m
    folded = solved!(L, 1)
    @test abs(folded.rawDual - reference.rawDual) <= tolerance(reference)
    @test abs(folded.penalizedDual - reference.penalizedDual) <=
          tolerance(reference)
    # Every family, then again: the second fold scales Q by ν (= 1) and adds λR
    # (= 0 after the first).
    compress!(L)
    @test activeMultipliers(L) ==
          vcat(trues(F), [true, true, false, true, true, false])
    again = solved!(L, 1)
    @test abs(again.penalizedDual - reference.penalizedDual) <=
          tolerance(reference)
    # A compressed constraint is the fold's rule: ν_f Q_f + λ_f R_f.
    # ν₃ and ν₆ inactive
    @test_throws ArgumentError setMultipliers!(L, 1,
                                               vcat(ones(F),
                                                    [1.0, 1, 1, 1, 1, 1]))
end

DEBUGGING &&
@testset "the identity of developer notes §1, and g = rᵀe \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(308)
    n = 7
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    r = [0.5 .+ rand(rng, n), rand(rng, n), rand(rng, n), rand(rng, n),
         rand(rng, n)]
    L = Lagrangian(B.to(objective), families;
                   multipliers = [1.5, 0.3, 0.2, 0.4, 0.1, 0.05], evalSlots = 1,
                   wallCapacity = 2)
    for f in 1:5
        updateRepresentative!(L, f, B.to(r[f]))
    end
    # Q₁ = 1.5 R₁(r₁), Q₃ = 0.2 R₃(r₃)
    compress!(L; families = [1, 3])
    m = multipliers(L, 1)
    m[1:6] .= [0.8, 0.3, 0.25, 0.4, 0.1, 0.05]
    setMultipliers!(L, 1, m)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.3)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.1)
    c = solved!(L, 1)
    scale = abs(c.rawDual) + abs(c.shor) + abs(c.gap) + abs(c.energy)
    @test c.defect <= 1e3 * eps(real(T)) * scale
    @test within(c.penalizedDual - c.shor - c.gap - 2c.energy,
                 0) atol = 1e3 * eps(real(T)) * scale
    @test c.energy > 0 && c.penalizedDual == c.rawDual + c.energy
    # g_f = rᵀe_f and g_{F+f} = r_Qᵀe_f for the built-in structures.
    g = gradient!(zeros(real(T), 12), L, 1)
    # exactly: 0.2 rᵢ rounds in Float64, by 10⁻¹⁷, far above BigFloat's ε
    rQ = Dict(1 => big(1.5) .* big.(r[1]), 3 => big(0.2) .* big.(r[3]))
    for f in 1:5
        E = B.to(zeros(real(T), n, 3))
        errors!(E, L, 1, f)
        e = vec(sum(Array(E); dims = 2))
        @test within(g[f], dot(r[f], e)) rtol = 1e3 * eps(real(T))
        haskey(rQ, f) &&
            @test within(g[6 + f], dot(rQ[f], e)) rtol = 1e3 * eps(real(T))
        haskey(rQ, f) || @test g[6 + f] == 0
    end
    E = B.to(zeros(real(T), 1, 3))
    errors!(E, L, 1, 6)
    @test within(g[6], sum(Array(E))) rtol = 1e3 * eps(real(T))
    # The gap term is λᵀg, and the point errors the largest |eᵢ|.
    @test within(c.gap, dot(m, g)) rtol = 1e3 * eps(real(T))
    @test c.pointErrors ≈ maximum(
        f -> maximum(
            abs,
            sum(
                Array(
                    errors!(
                        B.to(zeros(real(T), L.families[f].count, 3)),
                        L,
                        1,
                        f));
                dims = 2)),
        1:6)
end

@testset "certificates: [rawDual, dual] brackets D(λ), and the residual \
          bounds hold ($(B.name), $T)" for B in BACKENDS,
                                           T in precisionTypes(B)
    # D(λ) = q(x̃) + rᴴA⁻¹r for any x̃ (developer notes §1, "Rounding and
    # residuals"): the raw dual lies below D(λ) and the certified one above,
    # and the displacements of x̃ and of the fields and the bounds on the
    # gradient and on R hold, against BigFloat from the stored parts. Near
    # the wall (λ = 10⁻⁴) conjugate gradients end with a small normwise
    # residual and a raw dual below D(λ) by much more than rounding. The
    # bounds hold after the direct check and after the split certificate,
    # whose correction is the split's (from products alone).
    rng = Xoshiro(311)
    n = 24
    s = Float64.(rand(rng, 1:200, n))
    v = sum(s) / 2 + 1 // 2
    RealT = real(T)
    for λ in (1.0, 1e-4), method in (DirectSolve(T), ConjugateGradient(T)),
        check in (DirectEigen(T), SplitLanczos(T))
        objective, family = subsetSumObjective(T, s, v), binaryFamily(T, n)
        L = Lagrangian(B.to(objective), family; multipliers = [λ],
                       wallCapacity = 1)
        setMultipliers!(L, 1, [λ, 0.0])
        ŵ = rnd(rng, T, n)
        addWallSource!(L, B.to(ŵ); μ = 0.1)
        assemble!(L, 1)
        solve!(L, 1; method)
        # Without a check nothing bounds λ_min below: no finite bound.
        unchecked = certificates(L, 1)
        @test !unchecked.certified && isinf(unchecked.dual) &&
              isinf(unchecked.displacement) && isfinite(unchecked.rawDual)
        definiteCheck!(L, 1; method = check)
        c = certificates(L, 1)
        @test c.certified
        @test c.dual == c.rawDual + c.dualCorrection + c.dualRounding
        @test certificates(L, 1; roundingUnits = 0).dual ==
              c.rawDual + c.dualCorrection
        # The exact D(λ), x⊛, the field and R from the stored parts, far
        # below T's rounding (exactly: near the wall κ ≈ 10¹⁰).
        q = quadratic(L, 1)
        # μ as stored, squared exactly (0.1² is not 0.01 in Float64).
        μ = big(only(wallSources(L)[2]))
        D, xExact, yExact, RExact = exactly(T) do
            Q, _ = denseHomogeneous(q)
            A, rhs, constant = -Q[2:end, 2:end], Q[2:end, 1], real(Q[1, 1])
            xExact = A \ rhs
            ŵunit = big.(ŵ) / norm(big.(ŵ))
            (constant + real(dot(rhs, xExact)), xExact, μ * (A \ ŵunit),
             μ^2 * real(dot(ŵunit, A \ ŵunit)))
        end
        x, Ŷ = moments(L, 1)
        @test c.rawDual - D <= c.dualRounding && D <= c.dual
        @test norm(big.(Array(x)) - xExact) <= c.displacement
        @test norm(μ * big.(Array(Ŷ)[:, 1]) - yExact) <= c.fieldDisplacement
        @test abs(c.energy - RExact) <=
              c.energyError + 1e3 * eps(RealT) * RExact
        # The gradient's one entry (the family is not folded), exactly.
        g = gradient!(zeros(RealT, 2), L, 1)
        gExact = exactly(T) do
            R̂, _ = denseHomogeneous(L.representatives[1])
            F̂ = hcat(vcat(1, xExact), vcat(0, yExact))       # [x̂ ŷ]
            real(tr(F̂' * R̂ * F̂))
        end
        @test abs(g[1] - gExact) <=
              c.gradientError + 1e3 * eps(RealT) * (abs(gExact) + 1)
        # The rounding allowance covers the raw dual's own rounding, from
        # the parts: q₀(x̃) + λ R(x̃) in BigFloat at the computed x̃.
        xBig = big.(Array(x))
        exactAtX = exactly(T) do
            x̂ = vcat(1, xBig)
            real(x̂' * denseHomogeneous(objective)[1] * x̂) +
            λ * real(x̂' * denseHomogeneous(L.representatives[1])[1] * x̂)
        end
        @test abs(c.rawDual - exactAtX) <= c.dualRounding
        # The correction is tight where it matters: when the raw dual is off
        # by much more than rounding, within a factor of 4.
        gap = D - exactAtX
        gap > 1e-6 * abs(D) && @test c.dualCorrection <= 4 * gap
        # Refined (the residual in twice the working precision and one more
        # solve): never looser, and still a bound.
        r = certificates(L, 1; refine = true)
        @test r.refined && !c.refined
        @test r.refinement isa SolveResult && c.refinement === nothing
        @test r.dualCorrection <= c.dualCorrection &&
              r.displacement <= c.displacement
        @test D <= r.dual && norm(big.(Array(x)) - xExact) <= r.displacement
        @test r.rawDual == c.rawDual
        # The energy refined: each source in the form with the smaller bound,
        # within it.
        @test abs(r.energy - RExact) <=
              r.energyError + 1e3 * eps(RealT) * RExact
    end
end

DEBUGGING &&
@testset "certificates: the refinement's rounds in the extended type \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # A stiff column beside a near-null direction, as at a wall's corner
    # (developer notes §1, "Before reporting a dual value"): A = I −
    # (1 − δ)vvᴴ + uuᴴ/δ with u ⊥ v. The solution of Az = r is long along
    # v, the stiff column's product rounds at that length, and under a
    # lower end of 100εδ, the counts' window, the working precision's solve
    # certifies nothing. The rounds in the extended type certify rᴴA⁻¹r
    # itself and the displacement, against the stored parts in BigFloat.
    RealT = real(T)
    ε = eps(RealT)
    rng = Xoshiro(5)
    n = 8
    v = normalize(rnd(rng, T, n))
    u = rnd(rng, T, n)
    u .-= v .* dot(v, u)
    normalize!(u)
    δ = ε^(5 // 8)
    U, C = hcat(v, u), Matrix(Diagonal(RealT[-(1 - δ), 1 / δ]))
    b = rnd(rng, T, n)
    q = Quadratic{T}(n; b, D = ones(RealT, n), lowRank = LowRank(U, C))
    x = Array(solve(q).x)
    lower = 100ε * δ
    method = ConjugateGradient(T; tolerance = 100ε)
    exact, zNorm = exactly(T) do
        A = I + big.(U) * big.(C) * big.(U)'
        r = big.(b) - A * big.(x)
        z = A \ r
        real(dot(r, z)), norm(z)
    end
    correction, displacement, result =
        Quadratics._refinedBounds(B.to(q), B.to(x), lower, method, 3)
    single, _, first =
        Quadratics._refinedBounds(B.to(q), B.to(x), lower, method, 0)
    # Bounds either way, to the rounding of their own sums.
    slack = 1 + sqrt(ε)
    @test exact <= correction * slack && exact <= single * slack
    @test zNorm <= displacement * slack
    @test correction <= single
    # Where the package has a wider type, the rounds reach the correction
    # itself; the working precision's solve alone is orders above it.
    if Quadratics._extendedType(T) !== T
        @test correction <= 2 * exact
        @test single > 1000 * exact
        @test result.iterations > first.iterations &&
              result.products > first.products
    end
end

DEBUGGING &&
@testset "certificates: a heavy core block's terms of the refinement's \
          residuals in a wider type ($(B.name), $T)" for B in BACKENDS,
                                                         T in precisionTypes(B)
    # A = I − (1 − δ)vvᴴ + U₂C₂U₂ᴴ/δ + wwᴴ: a near-null direction v beside a
    # stiff pair of columns with a dense core, orthogonal to v, and a light
    # column (developer notes §1, "The extended residual's own rounding").
    # The stiff pair's term rounds at ε_E‖A‖‖x̃‖ whatever cancels in it, far
    # above the rest's; taken apart in a wider type, the residual is that of
    # the rest's rounding, and the refined bounds hold with an allowance
    # that the stiff pair does not enter. Against the parts in BigFloat.
    RealT = real(T)
    ε = eps(RealT)
    rng = Xoshiro(6)
    n = 12
    v = normalize(rnd(rng, T, n))
    U₂ = rnd(rng, T, n, 2)
    U₂ .-= v .* (v' * U₂)
    δ = sqrt(ε)
    C = zeros(RealT, 4, 4)
    C[1, 1] = -(1 - δ)
    C[2:3, 2:3] .= RealT[2 1; 1 2] ./ δ
    C[4, 4] = 1
    U = hcat(v, U₂, rnd(rng, T, n) ./ 4)
    b = rnd(rng, T, n)
    q = Quadratic{T}(n; b, D = ones(RealT, n), lowRank = LowRank(U, C))
    x = Array(solve(q).x)
    # The heavy block is the stiff pair, the rest of the order of one; none
    # without an allowance, and none where no block outweighs the rest.
    heavy = Quadratics._heavyBlocks(q, 32)
    @test length(heavy.blocks) == 1 && heavy.normA <= 4 &&
          size(only(heavy.blocks).group.U, 2) == 2
    @test only(heavy.blocks).group.U == U[:, 2:3] &&
          only(heavy.blocks).group.C == C[2:3, 2:3]
    @test Quadratics._heavyBlocks(q, 0) === nothing
    light = Quadratic{T}(n; b, D = ones(RealT, n),
                         lowRank = LowRank(U, Matrix(Diagonal(RealT[
                             -(1 - δ), 2, 2, 1]))))
    @test Quadratics._heavyBlocks(light, 32) === nothing
    @test Quadratics._coreComponents(C) == [[1], [2, 3], [4]]
    # The residual b − Ax̃ in the extended type: with the block apart its
    # error is the rounding of the rest's terms, where Float64's extended
    # type leaves the whole residual's 10⁸ times above it. (BigFloat's sums
    # of Double64's products are exact, and nothing shows there.)
    TE = Quadratics._extendedType(T)
    xE = reshape(TE.(x), :, 1)
    plain, apart, εE = Quadratics._extended(T) do
        first(Quadratics._refinedErrors(q, nothing, xE, nothing)),
        first(Quadratics._refinedErrors(q, heavy, xE, nothing)), eps(real(TE))
    end
    plainError, apartError, restScale, exact, zNorm =
        setprecision(BigFloat, 2048) do
            A = I + big.(U) * big.(C) * big.(U)'
            r = big.(b) - A * big.(x)
            z = A \ r
            norm(big.(vec(plain)) - r), norm(big.(vec(apart)) - r),
            εE * heavy.normA * norm(big.(x)), real(dot(r, z)), norm(z)
        end
    @test apartError <= 32 * restScale
    real(TE) === Double64 && @test plainError > 1e6 * apartError
    # The refined bounds, by a direct solve and by conjugate gradients with
    # its rounds: bounds, to the rounding of their own sums, and the
    # correction tight, which an allowance with the stiff pair's norm,
    # 64ε_E‖A‖‖x̃‖/λ_lower on the distance, would not leave it.
    lower = δ / 2
    slack = 1 + sqrt(ε)
    for (method, rounds) in ((DirectSolve(T), 0),
                             (ConjugateGradient(T; tolerance = 100ε), 3))
        correction, displacement, _ =
            Quadratics._refinedBounds(B.to(q), B.to(x), lower, method, rounds)
        @test exact <= correction * slack && zNorm <= displacement * slack
        @test correction <= (1 + 1 // 100) * exact
    end
end

DEBUGGING &&
@testset "certificates: a direct refinement's residual along a stiff \
          column, polished ($(B.name), $T)" for B in BACKENDS,
                                               T in precisionTypes(B)
    # A = D + uuᴴ with D of the order of δ, below ε: a stiff column over a
    # diagonal that is all wall, a dual solve's corner (developer notes §1,
    # "A stiff residual, polished"). A point of the working precision is
    # off by ε‖x̃‖ along u, so that its residual r holds ε‖A‖‖x̃‖ there:
    # nothing in rᴴA⁻¹r, which has it over the column's weight, and all of
    # the bound ‖r‖²/λ_lower. The refinement's direct solve leaves as much
    # of its own solution along u, ε‖A‖/δ of r and more than all of it, and
    # the polish takes it out: the refined bounds are rᴴA⁻¹r and ‖A⁻¹r‖
    # themselves, for the point of the plain solve and of the solve with
    # the wall's span; at δ = ε^(7/4) by a second closing polish, which
    # the displacement needs there, and without the allowance for the
    # extended residuals' rounding, which at that stiffness can be the
    # size of the bound. Against the parts in BigFloat, at a precision
    # that holds 1/δ of the extended type's.
    RealT = real(T)
    ε = eps(RealT)
    n = 12
    slack = 1 + sqrt(ε)
    for (exponent, rounds, units) in ((5 // 4, 0, 32), (7 // 4, 1, 0))
        rng = Xoshiro(7)
        δ = ε^exponent
        u = normalize(rnd(rng, T, n))
        d = δ .* (1 .+ rand(rng, RealT, n))
        b = rnd(rng, T, n)
        q = Quadratic{T}(n; b, D = d,
                         lowRank = LowRank(u, zero(T), one(RealT)))
        lower = δ / 2
        # The least eigenvectors, for a span: A's but the stiff one.
        span = setprecision(BigFloat, 2048) do
            A = Diagonal(big.(d)) + big.(u) * big.(u)'
            T.(hermitianEigen(JuliaBackend(), (A + A') / 2)[2][:, 1:3])
        end
        for wall in (nothing, span)
            x = Array(solve(q; wall).x)
            exact, zNorm, normwise, stiff = setprecision(BigFloat, 2048) do
                A = Diagonal(big.(d)) + big.(u) * big.(u)'
                r = big.(b) - A * big.(x)
                z = A \ r
                real(dot(r, z)), norm(z), real(dot(r, r)) / lower,
                abs(dot(big.(u), r)) / norm(r)
            end
            # The instance: the residual lies along u, and the norm-wise
            # bound is orders above what it bounds.
            @test stiff > 0.99 && normwise > 1e6 * exact
            correction, displacement, result =
                Quadratics._refinedBounds(B.to(q), B.to(x), lower,
                                          DirectSolve(T), rounds,
                                          wall === nothing ? nothing :
                                          B.to(wall); roundingUnits = units)
            # Bounds, to the rounding of their own sums, and tight.
            @test exact <= correction * slack &&
                  zNorm <= displacement * slack
            @test correction <= (1 + 1 // 100) * exact
            @test displacement <= (1 + 1 // 100) * zNorm
            @test result isa SolveResult
        end
    end
end

DEBUGGING &&
@testset "certificates: refined bounds rounded up into the working type" begin
    # Rounded to nearest, a bound a fraction of an ulp above a value of the
    # working type comes back as that value, below the bound (developer
    # notes §1, "Into the working type").
    up = Quadratics._upperBound
    above, below = Double64(1) + Double64(2)^-70, Double64(1) - Double64(2)^-70
    @test Float64(above) == 1 && up(Float64, above) == nextfloat(1.0)
    @test up(Float64, below) == 1 && up(Float64, Double64(0.1)) == 0.1
    @test up(Float32, 1 + 2.0^-30) == nextfloat(1.0f0)
    # A BigFloat that no Double64 holds: its nearest lies below it, and the
    # next one up (in the low word's ulp) above it, compared in BigFloat.
    b = big(1) + big(2)^-60 + big(2)^-200
    r = Double64(1) + Double64(2)^-60
    @test Double64(b) == r && big(r) < b
    @test up(Double64, b) == nextfloat(r) && big(up(Double64, b)) >= b
    @test up(BigFloat, b) == b
    @test up(Float64, Double64(Inf)) == Inf && isnan(up(Float64, Double64(NaN)))
end

# =============================================================================
# Derivatives and weak duality
# =============================================================================

@testset "derivatives: the gradient and the Hessian against \
          central differences ($T)" for T in (EXTENDED ? (Double64, BigFloat) :
                                                         (Double64,))
    rng = Xoshiro(309)
    n = T === BigFloat ? 5 : 7
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 4.0)
    L = Lagrangian(objective, families;
                   multipliers = T[1.5, 0.3, 0.2, 0.4, 0.1, 0.05],
                   evalSlots = 3, wallCapacity = 2)
    # two compressed multipliers active
    compress!(L; families = [1, 2])
    m = multipliers(L, 1)
    m[1:6] .= T[0.9, 0.2, 0.3, 0.35, 0.12, 0.04]
    setMultipliers!(L, 1, m)
    addWallSource!(L, rnd(rng, T, n); μ = T(0.2))
    addWallSource!(L, rnd(rng, T, n); μ = T(0.1))
    c = solved!(L, 1)
    @test c.status === :converged &&
          definiteCheck!(L, 1).status === :converged &&
          definiteness(L, 1) === :verified
    g = gradient!(zeros(T, 12), L, 1)
    H = hessian!(zeros(T, 12, 12), L, 1)
    D̆(mm) = (setMultipliers!(L, 2, mm); solved!(L, 2).penalizedDual)
    gradientAt(mm) = (setMultipliers!(L, 3, mm); solved!(L, 3);
                      gradient!(zeros(T, 12), L, 3))
    h, tolerance = T === BigFloat ? (T(1e-30), T(1e-40)) : (T(1e-12), T(1e-16))
    active = findall(activeMultipliers(L))
    @test active == [1, 2, 3, 4, 5, 6, 7, 8]
    for i in active
        e = zeros(T, 12)
        e[i] = h
        @test abs(g[i] - (D̆(m + e) - D̆(m - e)) / 2h) <=
              tolerance * max(1, abs(g[i]))
        Hcolumn = (gradientAt(m + e) - gradientAt(m - e)) / 2h
        @test maximum(abs, H[:, i] - Hcolumn) <=
              tolerance * max(1, maximum(abs, H[:, i]))
    end
    # Inactive multipliers: zero rows and columns, zero gradient entries.
    @test all(iszero, g[9:12]) &&
          all(iszero, H[9:12, :]) &&
          all(iszero, H[:, 9:12])
    # Symmetric, and positive semidefinite where A_λ ≻ 0 (D̆ is convex).
    @test H == H'
    @test eigmin(Symmetric(Float64.(H[active, active]))) >=
          -1e-12 * norm(Float64.(H))
    # Matrix-free, against the matrix (inactive entries of v are ignored).
    for trial in 1:3
        v = rnd(rng, T, 12)
        Hv = hessianTimes!(zeros(T, 12), L, 1, v)
        expected = H * ifelse.(activeMultipliers(L), v, zero(T))
        @test maximum(abs, Hv - expected) <= 1e3 * eps(T) * norm(H) * norm(v)
    end
end

DEBUGGING &&
@testset "level one: point errors one by one" begin
    rng = Xoshiro(311)
    for n in (6, 9)
        s = Float64.(rand(rng, 1:60, n))
        v = floor(sum(s) / 2) + 1
        l, u = 2.0, n - 2.0
        objective, families = levelOne(rng, Float64, s, v; l, u)
        L = Lagrangian(objective, families;
                       multipliers = [2.0, 0.3, 0.2, 0.4, 0.1, 0.05],
                       evalSlots = 1, wallCapacity = 1)
        addWallSource!(L, randn(rng, n); μ = 0.3)
        solved!(L, 1)
        x, Ŷ = moments(L, 1)
        Y = Ŷ .* 0.3
        allOnes = ones(n)
        # The interval product families' underlying constraints, built one by
        # one with LowRank pairs and paired: e.g. xᵢ(1ᵀx − l) ≥ 0.
        sides = [(1.0, 0.0, allOnes, -l), (1.0, 0.0, -allOnes, u),
                 (-1.0, 1.0, allOnes, -l), (-1.0, 1.0, -allOnes, u)]
        for (f, (σ, t, a, α)) in zip(2:5, sides)
            E = errors!(zeros(n, 2), L, 1, f)
            for i in 1:n
                eᵢ = zeros(n)
                eᵢ[i] = σ
                qᵢ = Quadratic(n;
                               lowRank = LowRank([((eᵢ, t), (a, α))];
                                                 weights = [-1]))
                @test E[i, 1] ≈
                      evaluate(qᵢ, x) atol = 1e-12 * (1 + abs(E[i, 1]))
                @test E[i, 1] + E[i, 2] ≈
                      pair(qᵢ, x, Y) atol = 1e-12 * (1 + abs(E[i, 1]))
            end
        end
        # The binary constraints and the scalar interval constraint.
        E = errors!(zeros(n, 2), L, 1, 1)
        @test E[:, 1] ≈ x .- x .^ 2 && E[:, 2] ≈ -Y[:, 1] .^ 2
        scalar = Quadratic(n;
                           lowRank = LowRank([((allOnes, -l), (-allOnes, u))];
                                             weights = [-1]))
        @test sum(errors!(zeros(1, 2), L, 1, 6)) ≈ pair(scalar, x, Y)
    end
end

DEBUGGING &&
@testset "families: written blocks and squared differences, \
          construction and checks" begin
    rng = Xoshiro(320)
    n = 4
    s, t, a = randn(rng, n), randn(rng, n), randn(rng, 2n)
    r = rand(rng, n)
    written = ProductFamily(s, t, a, 0.3; label = :equality,
                            blockSizes = [n, n], written = [2], weights = r)
    P = written.representative
    group = only(P.lowRank)
    @test written isa ProductFamily{Float64} &&
          written.count == n &&
          P.layout.sizes == [n, n] &&
          group.support == [1, 2] &&
          written.fixedColumns == [2]
    @test group.U[1:n, 1] == zeros(n) && group.U[n+1:2n, 1] == r .* s
    x = randn(rng, 2n)
    @test evaluate(P, x) ≈
          sum(r[i] * (s[i] * x[n+i] + t[i]) * (dot(a, x) + 0.3) for i in 1:n)
    # Without blockSizes, the family on one block as before.
    @test only(ProductFamily(s, t, a[1:n], 0.3; label = :equality
                             ).representative.lowRank).support == [1]
    @test_throws DimensionMismatch ProductFamily(s, t, a[1:n], 0.3;
                                                 label = :equality,
                                                 blockSizes = [n, n],
                                                 written = [2])
    @test_throws DimensionMismatch ProductFamily(s, t, a, 0.3;
                                                 label = :equality,
                                                 blockSizes = [n, n])
    @test_throws ArgumentError ProductFamily(
        [s; s; s], [t; t; t], [a; a], 0.3; label = :equality,
        blockSizes = [n, n, n, n], written = [1, 3, 4])
    @test_throws ArgumentError ProductFamily(s, t, a, 0.3; label = :equality,
                                             blockSizes = [n, n],
                                             written = [3])

    # A coordinate in several pairs (x₁ with both copies), in two rounds.
    pairs = [((1, 1), (2, 1)), ((1, 1), (3, 1)), ((3, 2), (2, 2))]
    w = [1.0, 2.0, 4.0]
    differences = DifferenceFamily([2, 2, 2], pairs; weights = w)
    R = differences.representative
    @test differences isa DifferenceFamily{Float64} &&
          !(differences isa ProductFamily) &&
          differences.count == 3 &&
          differences.label === :equality &&
          differences.fixedColumns === nothing
    @test R.D.diag == [3.0, 0, 1, 4, 2, 4] &&
          [(x.k, x.l, x.rows, x.cols, x.ξ) for x in R.couplings] ==
          [(1, 2, [1], [1], [-1.0]), (1, 3, [1], [1], [-2.0]),
           (2, 3, [2], [2], [-4.0])]
    @test length(differences.update!.rounds) == 2
    @test occursin("DifferenceFamily{Float64}(3 equality constraints",
                   sprint(show, differences))
    y = randn(rng, 6)
    @test evaluate(R, y) ≈
          -(1.0 * (y[1] - y[3])^2 + 2.0 * (y[1] - y[5])^2 +
            4.0 * (y[6] - y[4])^2)
    @test DifferenceFamily{Float32}([2, 2], [((1, 1), (2, 2))]) isa
          DifferenceFamily{Float32}
    @test_throws ArgumentError DifferenceFamily([2, 2], [((1, 1), (1, 2))])
    @test_throws ArgumentError DifferenceFamily([2, 2], [((1, 3), (2, 2))])
    @test_throws ArgumentError DifferenceFamily([2, 2], [((1, 1), (3, 2))])
    # Two pairs between the same blocks share a coordinate: not one-to-one.
    @test_throws ArgumentError DifferenceFamily([2, 2], [((1, 1), (2, 1)),
                                                         ((1, 1), (2, 2))])
    @test_throws ArgumentError DifferenceFamily([2, 2], Tuple[])
end

DEBUGGING &&
@testset "families: written blocks and squared differences, update, \
          combine and point errors ($(B.name), $T)" for B in BACKENDS,
                                                       T in B.eltypes
    rng = Xoshiro(321)
    n = 3
    RealT = real(T)
    s = Float64.(rand(rng, 1:9, n))
    _, families, references = levelTwo(rng, T, s, sum(s) / 2)
    # The duplicates, absorption of x₂ and a pivot: the new structures.
    for f in (n + 2, n + 4, 2n + 5)
        family, reference = families[f], references[f]
        M = family.count
        # The representative for r: Σ rᵢqᵢ over the underlying constraints.
        rebuilt(r) = sum(rᵢ .* denseHomogeneous(qᵢ)[1]
                         for (rᵢ, qᵢ) in zip(Array(r), reference))
        N = n * (n + 1)
        dense(q) = denseHomogeneous(
            q.n == N ? q : embed(q, fill(n, n + 1), family.into))[1]
        family = B.to(family)
        R = family.representative
        r₁, r₂ = B.to(RealT.(rand(rng, M))), B.to(RealT.(rand(rng, M)))
        Rq = copy(R)
        family.update!(R, r₁)
        family.update!(Rq, r₂)
        @test dense(R) ≈ rebuilt(r₁) rtol = 10 * eps(RealT)
        λ, ν = rnd(rng, RealT), rnd(rng, RealT)
        target = copy(R)
        family.combine!(target, λ, R, ν, Rq)
        @test dense(target) ≈
              λ .* dense(R) .+ ν .* dense(Rq) rtol = 100 * eps(RealT)
        family.combine!(Rq, λ, R, ν, Rq)
        @test isequal(dense(Rq), dense(target))
        # The point errors against the underlying constraints one by one, on
        # the family's rows of a point of the whole layout.
        x, Y = rnd(rng, T, N), rnd(rng, T, N, 2)
        rows = family.into === nothing ? (1:N) :
               reduce(vcat, [(k - 1) * n .+ (1:n) for k in family.into])
        E = B.to(zeros(RealT, M, 3))
        family.errors!(E, B.to(x[rows]), B.to(Y[rows, :]))
        Ehost = Array(E)
        tol = 1e3 * eps(RealT)
        for i in 1:M
            @test within(Ehost[i, 1],
                         evaluate(reference[i], x)) rtol = tol atol = tol
            @test within(sum(Ehost[i, :]),
                         pair(reference[i], x, Y)) rtol = tol atol = tol
        end
        # The closed-form cross pairings against the polarization of the point
        # errors.
        closed, polarized = zeros(RealT, 2, 2), zeros(RealT, 2, 2)
        Quadratics._crossPairings!(closed, family.errors!, family,
                                   B.to(x[rows]), B.to(Y[rows, :]),
                                   Workspace())
        Quadratics._crossPairings!(polarized, (E, x, Y) ->
                                   family.errors!(E, x, Y), family,
                                   B.to(x[rows]), B.to(Y[rows, :]),
                                   Workspace())
        @test closed ≈ polarized rtol = 1e3 * eps(RealT) atol =
            1e3 * eps(RealT) * maximum(closed)
        # The pairings of the columns of [x Y] with each underlying
        # constraint: the closed form against the constraints formed densely
        # on the whole layout, symmetric with the point errors on its
        # diagonal, and the polarization of the point errors.
        P = Array(Quadratics._familyPairings!(B.to(zeros(RealT, M, 3, 3)),
                                              family, B.to(x[rows]),
                                              B.to(Y[rows, :]), Workspace()))
        exact, terms = exactly(() -> densePairings(reference, x, Y), T)
        @test all(abs.(big.(P) .- exact) .<= 1e2 * eps(RealT) .* terms)
        @test P == permutedims(P, (1, 3, 2)) &&
              all(k -> P[:, k, k] == Ehost[:, k], 1:3)
        polar = Quadratics._pairings!(B.to(zeros(RealT, M, 3, 3)),
                                      (E, x, Y) -> family.errors!(E, x, Y),
                                      family, B.to(x[rows]), B.to(Y[rows, :]),
                                      Workspace())
        @test all(abs.(big.(Array(polar)) .- exact) .<=
                  1e3 * eps(RealT) .* maximum(terms; dims = (2, 3)))
    end
end

# A level-two Lagrangian whole, on its own structure: compiled for it alone,
# it would cost the other tiers minutes, so it runs in the extended tier
# (nightly).
if EXTENDED
    @testset "level two: a Lagrangian on n + 1 blocks, point errors one by \
              one, and the host and the device agree" begin
        rng = Xoshiro(322)
        n = 3
        s = Float64.(rand(rng, 1:9, n))
        objective, families, references = levelTwo(rng, Float64, s, sum(s) / 2)
        F = length(families)
        # n_c = n³ + 5n²/2 + 3n/2 underlying constraints.
        @test F == 1 + n + 1 + n + n^2 &&
              sum(f -> f.count, families) == n^3 + (5n^2 + 3n) ÷ 2
        start = [fill(4.0, n + 1); 0.01; fill(0.001, n + n^2)]
        source = randn(rng, n * (n + 1))
        function life(to)
            L = Lagrangian(to(objective), families; multipliers = start,
                           evalSlots = 1, wallCapacity = 1)
            addWallSource!(L, to(source); μ = 0.2)
            c = solved!(L, 1)
            definiteCheck!(L, 1; method = InertiaCount(Float64))
            x, Ŷ = moments(L, 1)
            E = [Array(errors!(to(zeros(f.count, 2)), L, 1, k))
                 for (k, f) in enumerate(families)]
            return (; c, x = Array(x), Y = 0.2 .* Array(Ŷ), E,
                    label = definiteness(L, 1))
        end
        host = life(identity)
        @test host.c.status === :converged && host.label === :verified
        for (E, reference) in zip(host.E, references), i in eachindex(reference)
            @test E[i, 1] ≈ evaluate(reference[i], host.x) atol = 1e-12
            @test E[i, 1] + E[i, 2] ≈
                  pair(reference[i], host.x, host.Y) atol = 1e-12
        end
        device = life(q -> adapt(JLArray, q))
        scale = abs(host.c.rawDual) + abs(host.c.shor) + abs(host.c.gap) +
                host.c.energy
        for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                     :pointErrors)
            @test getfield(device.c, name) ≈
                  getfield(host.c, name) rtol = 1e-12 atol = 1e-12 * scale
        end
        @test all(device.E .≈ host.E)
        @test device.x ≈ host.x rtol = 1e-12
    end
end

# =============================================================================
# The Hessian: the solve's kept setup and the energy split
# =============================================================================

# Lagrangians whose A_λ has every structure the direct methods distinguish, for
# T: level one (several groups, an indefinite core from the product families);
# level zero with an auxiliary block coupled entrywise (pairs, so the
# factorization of the pointwise part holds at every shift); and level zero
# with the objective on chains of four blocks (larger components, factored at
# each shift). Each with two wall sources and two evaluation slots at
# different multipliers, assembled.
function hessianInstances(rng, T, to)
    n = 6
    s = Float64.(rand(rng, 1:2^12, n))
    v = floor(sum(s) / 2) + 1
    objective, families = levelOne(rng, T, s, v; l = 2.0, u = 4.0)
    one = Lagrangian(to(objective), families;
                     multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                     evalSlots = 2, wallCapacity = 3)
    compress!(one; families = [1, 3])
    m = multipliers(one, 1)
    m[1:6] .= [2.0, 0.03, 0.01, 0.02, 0.01, 0.001]
    setMultipliers!(one, 1, m)
    setMultipliers!(one, 2, m .* [1.1; ones(11)])
    # Pairs: x and an auxiliary y coupled by ξ, |ξ|² < rᵢμᵢ.
    r, μ = 1 .+ rand(rng, n), 1 .+ rand(rng, n)
    ξ = 0.9 .* sqrt.(r .* μ) .* sign.(randn(rng, n))
    paired = weightedSum([1, 1], [place(subsetSumObjective(T, s, v), [1]),
                                  auxiliaryBlock(T, μ, ξ)])
    pairs = Lagrangian(to(paired), [binaryFamily(T, n; weights = r,
                                                 into = [1])];
                       multipliers = [1.0], evalSlots = 2, wallCapacity = 3)
    setMultipliers!(pairs, 2, [1.2, 0.0])
    # Chains: blocks 1–4 coupled in a row, the objective on block 1.
    m₁ = 3
    couplings = [PointwiseCoupling(k, k + 1, T.(0.3 .* randn(rng, m₁)))
                 for k in 1:3]
    chained = Quadratic{T}(4m₁; D = Diagonal(1 .+ rand(rng, 4m₁)),
                           lowRank = [LowRank(T.(s[1:m₁]), T(-v / 2);
                                              support = [1]),
                                      LowRank(rnd(rng, T, 4m₁, 2),
                                              rnd(rng, T, 2),
                                              [2.0 0.5; 0.5 1.0])],
                           couplings, blockSizes = fill(m₁, 4))
    chains = Lagrangian(to(chained), [binaryFamily(T, m₁; into = [1])];
                        multipliers = [1.0], evalSlots = 2, wallCapacity = 3)
    setMultipliers!(chains, 2, [1.3, 0.0])
    instances = (("level one", one), ("pairs", pairs), ("chains", chains))
    for (_, L) in instances
        for _ in 1:2
            addWallSource!(L, to(rnd(rng, T, L.objective.n)); μ = 0.2)
        end
        assemble!(L, 1)
        assemble!(L, 2)
    end
    return instances
end

# The Hessian's columns as hessian! forms them (column k·m + j holds ĝ_{j,k}),
# on the host, with m and K.
function hessianColumns(L, evalSlot)
    s, ws = L.evalSlots[evalSlot], L.workspaces[1]
    K, n = length(L.μ), L.objective.n
    terms = Quadratics._activeTerms(L)
    m = length(terms)
    G = similar(s.x, eltype(s.x), n, m * (1 + K))
    Quadratics._hessianColumns!(G, L, s, terms, ws)
    return Array(G), m, K
end

# The same columns formed independently, term by term: each term's product
# with lift(x, Y) on its family's rows, by the public hMul, placed into the
# rows of the family's blocks.
function hessianColumnsByTerm(L, evalSlot, to)
    layout, K = L.objective.layout, length(L.μ)
    x, Ŷ = Array.(moments(L, evalSlot))
    Y = Ŷ .* transpose(wallSources(L)[2])
    terms = Quadratics._activeTerms(L)
    m = length(terms)
    G = zeros(eltype(x), L.objective.n, m * (1 + K))
    for (j, (f, term, _)) in enumerate(terms)
        rows = reduce(vcat, [collect(blockRange(layout, b)) for b in L.into[f]])
        product = hMul(term, lift(to(x[rows]), to(Y[rows, :])))
        G[rows, j:m:j+K*m] .= Array(product.body)
    end
    return G
end

# The exact Hessian of those columns, 2 Re Σₖ GₖᴴA⁻¹Gₖ with the slot's A,
# in BigFloat of 512 bits: the reference for the compression alone, apart
# from the rounding that the columns inherit from x and the fields. `A` is
# that matrix's factorization, where the caller has made it.
function exactHessian(L, evalSlot; A = nothing)
    G, m, K = hessianColumns(L, evalSlot)
    F = length(L.families)
    H = zeros(BigFloat, 2F, 2F)
    setprecision(BigFloat, 512) do
        system = A === nothing ? exactSystem(quadratic(L, evalSlot))[1] : A
        Gb = big.(G)
        Z = system \ Gb
        blocks = sum(Gb[:, k*m+1:(k+1)*m]' * Z[:, k*m+1:(k+1)*m]
                     for k in 0:K)
        active = findall(activeMultipliers(L))
        H[active, active] .= 2 .* real.(blocks)
    end
    return H
end

# The largest error of H on the scale of the reference's diagonal,
# |Hᵢⱼ − Rᵢⱼ| / √(|Rᵢᵢ||Rⱼⱼ|), over the active rows and columns.
function scaledHessianError(H, R, active)
    scale = sqrt.(abs.(diag(R)[active]))
    return Float64(maximum(abs.(big.(H[active, active]) .- R[active, active]) ./
                           (scale .* scale')))
end

# Whether the quadrature's bounds hold against the exact Hessian R:
# |Rᵢⱼ − Hᵢⱼ| ≤ factor·√(βᵢβⱼ), with the rounding of the inner products,
# 10√n·ε times the report's cancellation factor on the scale of the diagonal.
function quadratureBoundsHold(H, R, report, active, n, ε; factor = 1)
    β = big.(report.bounds)
    rounding = 10 * sqrt(n) * ε * max(report.cancellation, 1)
    return all(abs(R[i, j] - H[i, j]) <=
               factor * sqrt(β[i] * β[j]) +
               rounding * sqrt(abs(R[i, i] * R[j, j]))
               for i in active, j in active)
end

DEBUGGING &&
@testset "the Hessian's columns: [x Y] lifted once per placement, each \
          term's product into G directly ($(B.name), $T)" for B in BACKENDS,
                                                              T in B.eltypes
    # Against the columns formed term by term with the public hMul: families
    # on one block, on blocks 1 and 2 and on every block (written into G
    # directly), and a scalar constraint on blocks 3 and 1 (its rows
    # gathered, its products scattered).
    rng = Xoshiro(334)
    instances = [L for (_, L) in hessianInstances(rng, T, B.to)]
    m₁ = 3
    objective = Quadratic{T}(3m₁; D = Diagonal(1 .+ rand(rng, 3m₁)),
                             lowRank = LowRank(rnd(rng, T, 3m₁, 2),
                                               rnd(rng, T, 2),
                                               [2.0 0.5; 0.5 1.0]),
                             blockSizes = fill(m₁, 3))
    constraint = Quadratic{T}(2m₁; b = rnd(rng, T, 2m₁),
                              D = Diagonal(rand(rng, 2m₁)),
                              lowRank = LowRank(rnd(rng, T, 2m₁), T(0.5)),
                              blockSizes = [m₁, m₁])
    placed = Lagrangian(B.to(objective),
                        [binaryFamily(T, m₁; into = [2]),
                         ScalarConstraint(B.to(constraint); label = :inequality,
                                          into = [3, 1]),
                         ScalarConstraint(B.to(constraint); label = :inequality,
                                          into = [1, 2])];
                        multipliers = [1.0, 0.1, 0.2], evalSlots = 1,
                        wallCapacity = 2)
    for _ in 1:2
        addWallSource!(placed, B.to(rnd(rng, T, 3m₁)); μ = 0.3)
    end
    push!(instances, placed)
    for L in instances
        assemble!(L, 1)
        solve!(L, 1)
        G, m, K = hessianColumns(L, 1)
        @test G == hessianColumnsByTerm(L, 1, B.to)
    end
end

DEBUGGING &&
@testset "the Hessian's columns, public: every active multiplier, or those \
          chosen, in their order ($(B.name), $T)" for B in BACKENDS,
                                                       T in B.eltypes
    # Against the columns formed term by term with the public hMul, the
    # reference of the testset above; a choice of multipliers takes exactly
    # their columns, in its order.
    rng = Xoshiro(338)
    for (_, L) in hessianInstances(rng, T, B.to)
        assemble!(L, 1)
        solve!(L, 1)
        n, K = L.objective.n, length(wallSources(L)[2])
        active = findall(activeMultipliers(L))
        m = length(active)
        reference = hessianColumnsByTerm(L, 1, B.to)
        G = hessianColumns!(B.to(zeros(T, n, m * (1 + K))), L, 1)
        @test Array(G) == reference
        chosen = reverse(active)[1:min(2, m)]
        p = length(chosen)
        Gp = Array(hessianColumns!(B.to(zeros(T, n, p * (1 + K))), L, 1;
                                   multipliers = chosen))
        for k in 0:K, (j, i) in enumerate(chosen)
            @test Gp[:, k*p+j] == reference[:, k*m+findfirst(==(i), active)]
        end
        inactive = setdiff(1:length(activeMultipliers(L)), active)
        isempty(inactive) || @test_throws ArgumentError hessianColumns!(
            B.to(zeros(T, n, 1 + K)), L, 1; multipliers = inactive[1:1])
        @test_throws DimensionMismatch hessianColumns!(
            B.to(zeros(T, n, m * (1 + K) + 1)), L, 1)
        # A real G cannot hold complex columns (it failed with an
        # InexactError from the first product).
        T <: Complex && @test_throws ArgumentError hessianColumns!(
            B.to(zeros(real(T), n, m * (1 + K))), L, 1)
        setMultipliers!(L, 1, multipliers(L, 1))
        @test_throws StaleEvalSlotError hessianColumns!(
            B.to(zeros(T, n, m * (1 + K))), L, 1)
    end
end

DEBUGGING &&
@testset "a slot's solve for the caller's right-hand sides: the kept \
          setup, against the solve of the slot's quadratic ($(B.name), $T)" for
        B in BACKENDS, T in B.eltypes
    # Z = A_λ⁻¹G for the Hessian's columns: with the slot's kept setup, the
    # solutions of solve!(Z, q, G), which builds a setup of its own (on a
    # level-one instance of 10⁵ variables, 247 ms against 47), and the
    # Hessian is 2 Re Σₖ GₖᴴZₖ.
    rng = Xoshiro(341)
    RealT = real(T)
    for (_, L) in hessianInstances(rng, T, B.to)
        assemble!(L, 1)
        solve!(L, 1)
        n, K = L.objective.n, length(wallSources(L)[2])
        active = findall(activeMultipliers(L))
        m = length(active)
        G = hessianColumns!(B.to(zeros(T, n, m * (1 + K))), L, 1)
        given = Array(G)
        Z = B.to(zeros(T, n, m * (1 + K)))
        result = solve!(Z, L, 1, G)
        @test result isa SolveResult && result.x === Z
        @test result.status === :converged
        @test result.residual <= 1e3 * eps(RealT)
        @test result.products == m * (1 + K)
        @test Array(G) == given
        @test B.name == "CPU" || Z isa B.array
        reference = B.to(zeros(T, n, m * (1 + K)))
        byQuadratic = solve!(reference, quadratic(L, 1), G)
        @test isapprox(Array(Z), Array(reference);
                       rtol = max(1e4 * eps(RealT),
                                  100 * byQuadratic.residual))
        H = hessian!(zeros(RealT, length(activeMultipliers(L)),
                           length(activeMultipliers(L))), L, 1)
        byColumns = 2 .* real.(sum(
            Array(G)[:, k*m+1:(k+1)*m]' * Array(Z)[:, k*m+1:(k+1)*m]
            for k in 0:K))
        @test isapprox((byColumns .+ byColumns') ./ 2, H[active, active];
                       rtol = sqrt(eps(RealT)))
        # A slot that is assembled and not solved has no setup to offer: the
        # same solutions, from one built for the call.
        setMultipliers!(L, 2, multipliers(L, 1))
        assemble!(L, 2)
        fresh = B.to(zeros(T, n, m * (1 + K)))
        @test solve!(fresh, L, 2, G).status === :converged
        @test isapprox(Array(fresh), Array(Z); rtol = 1e4 * eps(RealT))
        # One right-hand side, as vectors: the column's solution.
        z = B.to(zeros(T, n))
        single = solve!(z, L, 1, G[:, 1])
        @test single.x === z && single.status === :converged
        @test single.products == 1
        @test isapprox(Array(z), Array(Z)[:, 1]; rtol = 1e4 * eps(RealT))
        @test_throws DimensionMismatch solve!(z, L, 1, G[1:end-1, 1])
        @test_throws DimensionMismatch solve!(Z, L, 1, G[:, 1:end-1])
        @test_throws DimensionMismatch solve!(Z, L, 1, G[1:end-1, :])
        @test_throws ArgumentError solve!(G, L, 1, G)
        setMultipliers!(L, 1, multipliers(L, 1))
        @test_throws StaleEvalSlotError solve!(Z, L, 1, G)
    end
end

# The dense Q̂ of Σⱼ dⱼqⱼ over the active terms, each placed into the rows of
# its family's blocks: the reference for directionQuadratic!.
function directionByTerm(L, d)
    layout, n = L.objective.layout, L.objective.n
    Q̂ = zeros(eltype(L.objective) <: Complex ? Complex{BigFloat} : BigFloat,
              n + 1, n + 1)
    for (f, term, index) in Quadratics._activeTerms(L)
        rows = [1; 1 .+ reduce(vcat, [collect(blockRange(layout, b))
                                      for b in L.into[f]])]
        Q̂[rows, rows] .+= d[index] .* denseHomogeneous(term)[1]
    end
    return Q̂
end

DEBUGGING &&
@testset "the direction quadratic: Σⱼ dⱼqⱼ without the objective, the \
          derivative of the slot's quadratic ($(B.name), $T)" for B in BACKENDS,
                                                                  T in B.eltypes
    # Against the dense sum of the active terms (the entries of inactive
    # multipliers are ignored), and against two assembled slots: the slot's
    # quadratic moves by exactly t·Q(d) along d.
    rng = Xoshiro(339)
    RealT = real(T)
    for (_, L) in hessianInstances(rng, T, B.to)
        n = L.objective.n
        F = length(L.families)
        d = RealT.(randn(rng, length(activeMultipliers(L))))
        Q = directionQuadratic!(L, d; workspace = 1)
        Q̂ = homogeneousMatrix(adapt(Array, Q))
        reference = directionByTerm(L, d)
        @test isapprox(Q̂, reference; rtol = 1e3 * eps(RealT))
        V = rnd(rng, T, n, 3)
        Ad = -reference[2:end, 2:end]
        @test isapprox(Array(applyA(Q, B.to(V))), Ad * V;
                       rtol = 1e3 * eps(RealT))
        # Along d from the slot's multipliers, inactive entries zeroed.
        m₀ = multipliers(L, 1)
        step = ifelse.(activeMultipliers(L), d, zero(RealT))
        setMultipliers!(L, 2, m₀ .+ step)
        assemble!(L, 1)
        assemble!(L, 2)
        x = B.to(rnd(rng, T, n))
        q₁, q₂ = evaluate(quadratic(L, 1), x), evaluate(quadratic(L, 2), x)
        scale = abs(q₁) + abs(q₂) + abs(evaluate(Q, x))
        @test abs(q₂ - q₁ - evaluate(Q, x)) <= 1e3 * eps(RealT) * scale
        # The objective's parts are not in Q: its operator with d = 0 is
        # zero, and the workspace's quadratic is reused.
        @test directionQuadratic!(L, zero(d)) === Q
        @test iszero(Array(applyA(Q, B.to(V))))
        # The weights are taken in the Lagrangian's precision, whatever
        # their type: the same quadratic, bit for bit.
        whole = round.(4 .* d)
        byPrecision = homogeneousMatrix(adapt(Array,
                                              directionQuadratic!(L, whole)))
        for other in (Int.(whole), big.(whole), Float32.(whole))
            @test homogeneousMatrix(adapt(Array, directionQuadratic!(
                L, other))) == byPrecision
        end
        # hessianTimes! sums its Q(v) by the same code into storage of its
        # own, of the same structure: the quadratic returned outlives it.
        solve!(L, 1)
        layout = length(d)
        hessianTimes!(zeros(RealT, layout), L, 1, d)
        @test homogeneousMatrix(adapt(Array, Q)) == byPrecision
        own = L.scratch[1].quadratic
        @test own !== Q
        @test homogeneousMatrix(adapt(Array, own)) ≈
              directionByTerm(L, d) rtol = 1e3 * eps(RealT)
        @test Quadratics._rank(own.lowRank) == Quadratics._rank(Q.lowRank)
        @test_throws DimensionMismatch directionQuadratic!(L, d[1:end-1])
        @test_throws ArgumentError directionQuadratic!(L, fill(RealT(NaN),
                                                               length(d)))
    end
end

DEBUGGING &&
@testset "the Hessian's product leaves the objective out of its sum" begin
    # An objective stored by its eigendecomposition, an n × n factor, with
    # one diagonal family. Q(v) holds the family's parts alone: no factor
    # group (the slots' structure with the objective at weight zero kept
    # the n × n factor, its products and an n × n array per sum), and the
    # product is the Hessian's.
    rng = Xoshiro(340)
    n = 12
    W = randn(rng, n, n)
    λ, V = eigen(Symmetric(W + W'))
    objective = Quadratic(n; lowRank = LowRank(V, Matrix(Diagonal(-λ))))
    family = DiagonalFamily(ones(n), zeros(n), ones(n); label = :equality,
                            weights = 1 .+ rand(rng, n))
    L = Lagrangian(objective, [family]; multipliers = [maximum(λ) + 1.0],
                   instances = 2, wallCapacity = 2)
    updateRepresentative!(L, 1, 1 .+ rand(rng, n); instance = 2)
    setMultipliers!(L, 1, [maximum(λ) + 1.0, 0.4, 0.0])
    foreach(_ -> addWallSource!(L, randn(rng, n); μ = 0.1), 1:2)
    assemble!(L, 1)
    solve!(L, 1)
    v = [0.7, -1.2, 0.0]
    Hv = hessianTimes!(zeros(3), L, 1, v)
    @test L.scratch[1].quadratic.lowRank === nothing
    @test Quadratics._rank(quadratic(L, 1).lowRank) == n
    H = hessian!(zeros(3, 3), L, 1)
    @test Hv ≈ H * v rtol = 1e-10
    @test directionQuadratic!(L, v).lowRank === nothing
end

DEBUGGING &&
@testset "the kept setup: the Hessian and the direct checks start from the \
          solve's setup, bit for bit ($(B.name), $T)" for B in BACKENDS,
                                                          T in B.eltypes
    rng = Xoshiro(330)
    RealT = real(T)
    for (name, L) in hessianInstances(rng, T, B.to)
        F, K = length(L.families), length(L.μ)
        q₁, q₂ = quadratic(L, 1), quadratic(L, 2)
        W = wallSources(L)[1]
        # The slot's solve is solve!(x, Y, q, W) bit for bit, and keeps its
        # setup until the slot's quadratic changes. (On LAPACK the residual,
        # from products with the slot's views of its storage or with new
        # arrays, agrees to rounding: one ulp apart on pairs.)
        stationary, fields = solve!(L, 1)
        x, Y = similar(L.evalSlots[1].x), similar(W)
        plain = solve!(x, Y, copy(q₁), W;
                       method = DirectSolve(T; statusCounts = false))
        @test isequal(Array(moments(L, 1)[1]), Array(x)) &&
              isequal(Array(moments(L, 1)[2]), Array(Y))
        same(name, u, v) = isequal(u, v) ||
                           !onFaer() && name === :residual &&
                           abs(u - v) <= eps(RealT)
        for (a, b) in zip((stationary, fields), plain)
            @test all(name === :x || same(name, getfield(a, name),
                                          getfield(b, name))
                      for name in fieldnames(SolveResult))
        end
        @test L.evalSlots[1].setup !== nothing
        # Below _KEPT_GRAM_COLUMNS columns (or with couplings) the slot keeps
        # no Gram matrix of its factor.
        @test L.evalSlots[1].keptGram === nothing
        # The solve factored the setup's bordered matrix, and the Hessian
        # and its products solve with that factorization.
        kept = L.evalSlots[1].setup.system.factorization
        factored = kept[]
        @test factored isa LUFactorization
        H₁ = hessian!(zeros(RealT, 2F, 2F), L, 1)
        v = rnd(rng, RealT, 2F)
        Hv₁ = hessianTimes!(zeros(RealT, 2F), L, 1, v)
        @test kept[] === factored
        # Another slot solved in the same workspace leaves slot 1's setup
        # alone: it lives in the slot's own storage.
        solve!(L, 2)
        @test isequal(hessian!(zeros(RealT, 2F, 2F), L, 1), H₁) &&
              isequal(hessianTimes!(zeros(RealT, 2F), L, 1, v), Hv₁)
        # A fresh setup (options that partition alike but are not the
        # solve's) gives the same numbers.
        fresh = DirectSolve(T; smallDiagonal = 1.000001 * sqrt(eps(RealT)))
        @test isequal(hessian!(zeros(RealT, 2F, 2F), L, 1; method = fresh), H₁)
        @test isequal(hessianTimes!(zeros(RealT, 2F), L, 1, v;
                                    method = fresh), Hv₁)
        # The direct checks on the solved slot: those of a fresh call, bit for
        # bit (the eigenvector compared through the slot's wall direction).
        for method in (InertiaCount(T), DirectEigen(T))
            kept = definiteCheck!(L, 1; method)
            alone = definiteCheck(copy(q₁); method)
            @test all(isequal(getfield(kept, name), getfield(alone, name))
                      for name in fieldnames(EigenResult) if name !== :w)
            alone.w === nothing ||
                @test isequal(Array(wallDirection(L, 1)), Array(alone.w))
        end
        # The checks only read what they share with the kept setup: the
        # Hessian after them is the one before.
        @test isequal(hessian!(zeros(RealT, 2F, 2F), L, 1), H₁) &&
              isequal(hessianTimes!(zeros(RealT, 2F), L, 1, v), Hv₁)
        # Any change to the slot's quadratic drops the setup (assembling it
        # again too); a new wall source too, until the next solve.
        addWallSource!(L, B.to(rnd(rng, T, L.objective.n)); μ = 0.1)
        @test L.evalSlots[1].setup === nothing
        removeWallSource!(L, 3)
        solve!(L, 1)
        @test L.evalSlots[1].setup !== nothing
        assemble!(L, 1)
        @test L.evalSlots[1].setup === nothing
        solve!(L, 1)
        setMultipliers!(L, 1, multipliers(L, 1))
        @test L.evalSlots[1].setup === nothing &&
              L.evalSlots[1].stage === :multipliers
        # Conjugate gradients keep none.
        assemble!(L, 1)
        solve!(L, 1; method = ConjugateGradient(T))
        @test L.evalSlots[1].setup === nothing
    end
end

DEBUGGING &&
@testset "the kept Gram matrix: a slot's wide factor keeps it while its \
          columns stay and its norm while its cores do, bit for bit \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(334)
    RealT = real(T)
    # Max-Cut's form, n orthonormal columns under a diagonal core, with level
    # one's families: the product families' written columns move with their
    # multipliers and updates, the scalar interval's core with its own.
    n = Quadratics._KEPT_GRAM_COLUMNS + 6
    s = Float64.(rand(rng, 1:2^12, n))
    _, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                           u = 4.0)
    V = Matrix(qr(randn(rng, n, n)).Q)
    objective = Quadratic{T}(n; b = rnd(rng, T, n), lowRank = LowRank(
        T.(V), zeros(T, n), Matrix{T}(Diagonal(-rand(rng, n)))))
    L = Lagrangian(B.to(objective), families;
                   multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                   wallCapacity = 1)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.1)
    slot = L.evalSlots[1]
    method = DirectSolve(T; statusCounts = false)
    # Each solve is the plain solve of the slot's quadratic, and its ‖A‖
    # normBound's; returns the Gram matrix kept. As in the kept setup's
    # testset, the residual may lie an ulp away: LAPACK's, and on Julia 1.10
    # any, whose column sums round by where in memory the errors lie (the
    # slot's in its workspace).
    same(name, u, v) = isequal(u, v) ||
                       name === :residual && abs(u - v) <= eps(RealT)
    function solvedAsPlain(λ)
        m = multipliers(L, 1)
        m[1:6] .= λ
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        results = solve!(L, 1)
        q, W = copy(quadratic(L, 1)), wallSources(L)[1]
        x, Y = similar(slot.x), similar(W)
        plain = solve!(x, Y, q, W; method)
        @test isequal(Array(moments(L, 1)[1]), Array(x)) &&
              isequal(Array(moments(L, 1)[2]), Array(Y))
        for (a, b) in zip(results, plain)
            @test all(name === :x || same(name, getfield(a, name),
                                          getfield(b, name))
                      for name in fieldnames(SolveResult))
        end
        # The recombinations' normBound reads the kept Gram matrix too.
        @test isequal(slot.setup.systems.normA, normBound(q)) &&
              isequal(Quadratics._slotNormBound(L, slot), normBound(q))
        return slot.keptGram
    end
    λ = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001]
    first = solvedAsPlain(λ)
    @test first !== nothing
    # The binary family's multiplier moves the diagonal alone: all is kept.
    λ[1] = 2.5
    @test solvedAsPlain(λ) === first
    # The interval's moves its core: the Gram matrix is kept, its norm
    # formed again.
    λ[6] = 0.003
    cores = solvedAsPlain(λ)
    @test cores.gram === first.gram &&
          all(isequal(Array(group.C), Array(C))
              for (group, C) in zip(quadratic(L, 1).lowRank, cores.C))
    # A product family's moves its written column, and so does an update:
    # both formed again.
    λ[2] = 0.04
    moved = solvedAsPlain(λ)
    @test moved.gram !== cores.gram
    updateRepresentative!(L, 3, B.to(rand(rng, RealT, n)))
    @test solvedAsPlain(λ).gram !== moved.gram
    # A direct check of the assembled slot, without a kept setup, from the
    # kept Gram matrix: that of a fresh call, bit for bit.
    λ[1] = 2.75
    m = multipliers(L, 1)
    m[1:6] .= λ
    setMultipliers!(L, 1, m)
    assemble!(L, 1)
    for check in (InertiaCount(T), DirectEigen(T))
        kept = definiteCheck!(L, 1; method = check)
        alone = definiteCheck(copy(quadratic(L, 1)); method = check)
        @test all(isequal(getfield(kept, name), getfield(alone, name))
                  for name in fieldnames(EigenResult) if name !== :w)
    end
    # Beyond the range, columns U·2ᵏ over a core C·2⁻²ᵏ whose Gram matrix
    # overflows, none is kept: the slot's solve refuses as it did, and its
    # check rescales, as a fresh one does.
    k = (exponent(floatmax(RealT)) - 3) ÷ 2
    far = Lagrangian(B.to(Quadratic{T}(n; lowRank = LowRank(
                         rnd(rng, T, n, n) .* exp2(RealT(k)), zeros(T, n),
                         Matrix{T}(Diagonal(-exp2(RealT(-2k)) .*
                                            rand(rng, n)))))),
                     [binaryFamily(T, n)]; multipliers = [3.0])
    assemble!(far, 1)
    @test_throws "rescale the objective" solve!(far, 1)
    @test far.evalSlots[1].keptGram === nothing
    kept = definiteCheck!(far, 1)
    alone = definiteCheck(copy(quadratic(far, 1)))
    @test all(isequal(getfield(kept, name), getfield(alone, name))
              for name in fieldnames(EigenResult) if name !== :w)
end

@testset "the Hessian by the energy split, against the exact compression of \
          its columns ($(B.name), $T)" for B in BACKENDS,
                                           T in precisionTypes(B)
    rng = Xoshiro(331)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    for (name, L) in hessianInstances(rng, T, B.to)
        F = length(L.families)
        active = findall(activeMultipliers(L))
        @test hessianReport(L, 1) === nothing
        solve!(L, 1)
        H = hessian!(zeros(RealT, 2F, 2F), L, 1)
        report = hessianReport(L, 1)
        @test report.form === :energy && report.status === :converged &&
              report.cancellation >= 1 && isnan(report.residual)
        R = exactHessian(L, 1)
        @test scaledHessianError(H, R, active) <= tol * report.cancellation
        @test H == H'
        # The solve-based form, the direct solve's x = A⁻¹g and gᴴx, agrees
        # to the precision it keeps on these moderately stiff instances: the
        # comparison of the two forms (developer notes §10).
        G, m, K = hessianColumns(L, 1)
        solved, _ = Quadratics._solvedHessian(quadratic(L, 1), B.to(G), m, K,
                                              DirectSolve(T),
                                              L.workspaces[1])
        @test maximum(abs, H[active, active] .- (solved .+ solved') ./ 2) <=
              sqrt(eps(RealT)) * maximum(abs, H)
        # Conjugate gradients bracket the Hessian by quadrature, and say so
        # (the bounds are tested below).
        Hcg = hessian!(zeros(RealT, 2F, 2F), L, 1;
                       method = ConjugateGradient(T))
        cg = hessianReport(L, 1)
        @test cg.form === :quadrature && cg.cancellation >= 1 &&
              length(cg.bounds) == 2F && cg.iterations > 0
        @test occursin("HessianReport(form = :quadrature", sprint(show, cg))
        if cg.status === :converged
            @test cg.eigenvalueBound > 0
            @test cg.errorBound <= ConjugateGradient(T).tolerance
            @test quadratureBoundsHold(Hcg, R, cg, active, L.objective.n,
                                       eps(RealT))
        end
    end
end

DEBUGGING &&
@testset "the energy split where the solve's form cancels: the subset-sum \
          Hessian at level zero, and a small diagonal entry under a stiff \
          column ($T)" for T in (Float64, Double64)
    # At a stationary point the binary family's half-gradient is exactly
    # r ∘ (1/2 − x) = s(sᵀx − v)/λ: along s, the direction the factored part
    # dominates by about sᵀD⁻¹s, 10¹⁹ for these weights of 30 bits. The
    # solve's form gᴴx loses ε times that; the energy split does not.
    rng = Xoshiro(332)
    RealT = real(T)
    n = 12
    s = Float64.(rand(rng, 1:2^30, n))
    v = floor(sum(s) / 2) + 1
    for scale in (1.0, 1e-6), K in (0, 2)
        L = Lagrangian(subsetSumObjective(T, s, v),
                       [binaryFamily(T, n;
                                     weights = scale .* (0.5 .+ rand(rng, n)))];
                       multipliers = [1.0], evalSlots = 1, wallCapacity = K)
        foreach(_ -> addWallSource!(L, rnd(rng, T, n); μ = 1e-4), 1:K)
        assemble!(L, 1)
        solve!(L, 1)
        H = hessian!(zeros(RealT, 2, 2), L, 1)
        R = exactHessian(L, 1)
        @test hessianReport(L, 1).cancellation ≈ 1
        @test scaledHessianError(H, R, [1]) <= 1e3 * eps(RealT)
        # The matrix-free product, against its own columns: hessianTimes!
        # forms Σⱼ vⱼĝⱼ from the assembled Q(v), not from the Hessian's G.
        Hv = hessianTimes!(zeros(RealT, 2), L, 1, [1.0, 0.0])
        @test abs(Hv[1] - H[1, 1]) <=
              max(1e3 * eps(RealT), 1e-6) * abs(H[1, 1]) || K == 0
        if K == 0 && T === Float64 && scale == 1e-6
            # The instance is sensitive: the solve's form fails on it.
            G, m, _ = hessianColumns(L, 1)
            old, _ = Quadratics._solvedHessian(quadratic(L, 1), G, m, 0,
                                               DirectSolve(T),
                                               L.workspaces[1])
            @test abs(old[1, 1] - R[1, 1]) > 1e6 * eps(RealT) * abs(R[1, 1])
        end
    end
    # A binary multiplier within smallDiagonal of zero (the set S of the
    # bordered system, in Float64), or zero, on a coordinate where the stiff
    # column s is large and a linear constraint's column is 10⁶.
    for tiny in (1e-12, 0.0)
        r = 0.5 .+ rand(rng, n)
        r[4] = tiny
        large = T.(1e6 .* (1:n .== 4)) .+ rnd(rng, T, n)
        L = Lagrangian(subsetSumObjective(T, s, v),
                       [binaryFamily(T, n; weights = r),
                        ScalarConstraint(Quadratic{T}(n; b = large);
                                         label = :equality)];
                       multipliers = [1.0, 1.0], evalSlots = 1)
        assemble!(L, 1)
        @test first(solve!(L, 1)).status === :converged
        tiny == 0 || T !== Float64 ||
            @test Array(L.evalSlots[1].setup.system.S) == [4]
        H = hessian!(zeros(RealT, 4, 4), L, 1)
        R = exactHessian(L, 1)
        @test scaledHessianError(H, R, [1, 2]) <=
              1e3 * eps(RealT) * hessianReport(L, 1).cancellation
    end
    # The stiff column twice, the objective's and a scalar constraint's with
    # another offset, −(sᵀx + 1)², and three times, beside an interval on
    # sᵀx, (sᵀx − l)(u − sᵀx) ≥ 0, whose sides are s and −s. The compression
    # collapses them into one column (developer notes §6); kept apart, they
    # made the bordered system singular to within sᵀD⁻¹s (the solve singular
    # in Float64, or x off by 22%).
    l, u = v - 0.1 * sum(s), v + 0.1 * sum(s)
    interval = ScalarConstraint(
        Quadratic{T}(n; lowRank = LowRank([((T.(s), T(-l)), (T.(-s), T(u)))];
                                          weights = [-1]));
        label = :inequality)
    shifted = ScalarConstraint(Quadratic{T}(n; lowRank = LowRank(T.(s), T(1)));
                               label = :inequality)
    for constraint in (shifted, interval)
        L = Lagrangian(subsetSumObjective(T, s, v),
                       [binaryFamily(T, n; weights = 0.5 .+ rand(rng, n)),
                        constraint]; multipliers = [1.0, 0.01], evalSlots = 1)
        assemble!(L, 1)
        @test first(solve!(L, 1)).status === :converged
        @test length(L.evalSlots[1].setup.compressed.Λhost) == 1
        A, b = exactSystem(quadratic(L, 1))
        @test relativeError(moments(L, 1)[1], A \ b) <= 1e3 * eps(RealT)
        # The Hessian is as accurate as these columns allow: a column along s
        # moves its diagonal entry by ε²λsᵀD⁻¹s under perturbations of size ε
        # (1450ε in Float64 here), and the interval's column, whose gradient
        # vanishes to rounding, lies across s in Double64, where the entry
        # mixing the two moves by ε(λsᵀD⁻¹s)^½; kept apart, the columns made
        # the system singular.
        H = hessian!(zeros(RealT, 4, 4), L, 1)
        @test scaledHessianError(H, exactHessian(L, 1), [1, 2]) <=
              sqrt(eps(RealT))
    end
end

DEBUGGING &&
@testset "level one at n = 400: the product cores rotate in a balanced \
          basis ($(B.name))" for B in REAL_BACKENDS
    # The interval families' cores [0 −½; −½ 0] join a written side of norm
    # about 10⁻³ to the fixed side 1 of norm √n. Rotated by the cores' own
    # eigenvectors they gave nearly parallel columns: the bordered system's
    # condition number grew like n² (10¹⁶ here), the solves lost digits
    # (10⁻¹² here), and the energy split's cancellation factor grew with n
    # (130 here). Rotated in the basis of unit columns, none of that.
    rng = Xoshiro(335)
    n = 400
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    objective, families = levelOne(rng, Float64, s, v; l = n / 3, u = 2n / 3)
    λ = [1.0, 0.2 / n, 0.1 / n, 0.3 / n, 0.1 / n, 0.1 / n]
    L = Lagrangian(B.to(objective), families; multipliers = λ, evalSlots = 1,
                   wallCapacity = 2)
    compress!(L)                   # the scalar constraint is not folded
    setMultipliers!(L, 1, [0.5 .* λ; 0.5 .* ones(5); 0.0])
    foreach(_ -> addWallSource!(L, B.to(randn(rng, n)); μ = 0.1), 1:2)
    assemble!(L, 1)
    solve!(L, 1)
    q = quadratic(L, 1)
    # The exact A factored once, at the Hessian's 512 bits, for every
    # right-hand side below: `\` on the matrix factored it for each.
    A, rhs = setprecision(() -> exactSystem(q), BigFloat, 512)
    factors = setprecision(() -> lu(A), BigFloat, 512)
    exact(Y) = setprecision(() -> factors \ Y, BigFloat, 512)
    @test relativeError(solve(q).x, exact(rhs)) <= 1e3 * eps()
    W = B.to(randn(rng, n, 2))
    @test relativeError(solve(q, W).x, exact(big.(Array(W)))) <= 1e3 * eps()
    F = length(L.families)
    active = findall(activeMultipliers(L))
    H = hessian!(zeros(2F, 2F), L, 1)
    report = hessianReport(L, 1)
    @test report.cancellation <= 2
    @test scaledHessianError(H, exactHessian(L, 1; A = factors), active) <=
          1e3 * eps() * report.cancellation
end

DEBUGGING &&
@testset "the energy split's report: a singular A_λ, and the cancellation \
          near the wall" begin
    # A = ssᵀ (the binary multipliers zero): singular, so the bordered system
    # is, and the Hessian is NaN with the status :singular.
    n = 4
    s = [3.0, 1.0, 4.0, 1.0]
    L = Lagrangian(subsetSumObjective(Float64, s, 5.0),
                   [binaryFamily(Float64, n; weights = zeros(n))];
                   multipliers = [1.0], evalSlots = 1)
    assemble!(L, 1)
    solve!(L, 1)
    H = hessian!(zeros(2, 2), L, 1)
    @test isnan(H[1, 1]) && hessianReport(L, 1).status === :singular
    @test all(isnan, hessianTimes!(zeros(2), L, 1, [1.0, 0.0])[1:1])
    # Inside the wall of subset sum's negative branch D_λ has a negative
    # entry, the terms have both signs, and the cancellation factor grows as
    # A_λ approaches singularity.
    rng = Xoshiro(333)
    n = 10
    s = Float64.(rand(rng, 1:2^10, n))
    λ = 0.5 .+ rand(rng, n)
    wall = -s[1]^2 / (1 + sum(s[2:end] .^ 2 ./ λ[2:end]))
    factors = map((-0.5, -1e-3, -1e-6)) do δ
        r = copy(λ)
        r[1] = wall * (1 + δ)
        L = Lagrangian(subsetSumObjective(Float64, s, floor(sum(s) / 2) + 1),
                       [binaryFamily(Float64, n; weights = r)];
                       multipliers = [1.0], evalSlots = 1, wallCapacity = 1)
        addWallSource!(L, randn(rng, n); μ = 0.1)
        assemble!(L, 1)
        solve!(L, 1)
        H = hessian!(zeros(2, 2), L, 1)
        R = exactHessian(L, 1)
        cancellation = hessianReport(L, 1).cancellation
        # Its error stays within ε times the cancellation factor.
        @test scaledHessianError(H, R, [1]) <= 1e3 * eps() * cancellation
        cancellation
    end
    @test factors[1] < factors[2] < factors[3]
end

# A Lagrangian whose slot is at the wall: a diagonal and a factor group on
# each of six blocks of four, with binary families on blocks 2 and 5, the
# first one's multiplier −t lowering block 2's diagonal until
# λ_min(A_λ) = sign·target·‖A_λ‖ (Newton's iteration on the concave
# λ_min(t), in BigFloat, from the t that makes the block's own matrix
# singular). Without `everyBlock` A_λ is block diagonal: the wall's
# direction v lies on block 2 alone, which the second family does not
# touch, and the span's columns, equalities on every block, are the only
# group there; with it a factor group on every block spreads v over the
# blocks, and the span's columns stand beside it. Two wall sources, the
# first with a share of v. Returns the Lagrangian with slot 1 assembled,
# and v on the host.
function wallLagrangian(rng, T, to; sign = 1, blockPath = :whole,
                        everyBlock = false, target = 1e3 * ε(T))
    RealT = real(T)
    n, sizes = 24, fill(4, 6)
    groups = [LowRank(rnd(rng, T, 4, 1), [zero(T)],
                      fill(T(1 + 9rand(rng)), 1, 1); support = [k])
              for k in 1:6]
    everyBlock && push!(groups, LowRank(rnd(rng, T, n, 1) ./ 4, [zero(T)],
                                        ones(T, 1, 1)))
    objective = Quadratic(n; b = rnd(rng, T, n),
                          D = Diagonal(RealT.(1 .+ 9 .* rand(rng, n))),
                          lowRank = groups, blockSizes = sizes)
    t, v = exactly(T) do
        on(k) = Diagonal([i in 4k-3:4k for i in 1:n])
        A₀ = exactSystem(objective)[1] + on(5) / 2
        t = hermitianEigenvalues(JuliaBackend(),
                                 Hermitian(A₀[5:8, 5:8]))[1]
        vectors = nothing
        for _ in 1:200
            values, vectors = hermitianEigen(JuliaBackend(), A₀ - t * on(2))
            gap = values[1] - sign * target * values[end]
            abs(gap) <= target * values[end] / 1e8 && break
            t += gap / sum(abs2, vectors[5:8, 1])
        end
        t, vectors[:, 1]
    end
    # In T's precision: a BigFloat computed at a higher one is rounded by a
    # sum, not by T's constructor.
    v = T.(v) .+ zero(T)
    families = (binaryFamily(T, 4; into = [2]), binaryFamily(T, 4; into = [5]))
    L = Lagrangian(to(objective), families;
                   multipliers = [RealT(-t) + zero(RealT), RealT(1 // 2)],
                   wallCapacity = 2, blockPath)
    addWallSource!(L, to(v .+ T(3 // 10) .* rnd(rng, T, n)); μ = 0.7)
    addWallSource!(L, to(rnd(rng, T, n)); μ = 0.4)
    assemble!(L, 1)
    return L, v
end

# What slot 1 of a Lagrangian at the wall gives with the wall's span named
# (`wall`, or nothing), on the scale of the exact values in BigFloat from the
# stored parts: whether the check's bracket holds λ_min, the errors of the
# point, of the fields and of their energies ŵₖᴴŷₖ, the Hessian's against
# the exact compression of its columns and its product's, and those of the
# energies gⱼᴴzⱼ of the slot's solve of the Hessian's columns.
function wallSlotErrors(L, T, to, wall; method = DirectSolve(T),
                        check = DirectEigen(T))
    RealT = real(T)
    F, n = length(L.families), L.objective.n
    active = findall(activeMultipliers(L))
    assemble!(L, 1)
    checked = definiteCheck!(L, 1; method = check, wall)
    stationary, fields = solve!(L, 1; method, wall)
    x, Ŷ = moments(L, 1)
    H = hessian!(zeros(RealT, 2F, 2F), L, 1; method, wall)
    report = hessianReport(L, 1)
    u = RealT.(1:2F) ./ F
    Hu = hessianTimes!(zeros(RealT, 2F), L, 1, u; method, wall)
    K = length(wallSources(L)[2])
    G = hessianColumns!(to(zeros(T, n, length(active) * (1 + K))), L, 1)
    solved = solve!(similar(G), L, 1, G; method, wall)
    exact = exactly(T) do
        A, b = exactSystem(quadratic(L, 1))
        values = hermitianEigenvalues(JuliaBackend(), A)
        Ŵ, _ = storedSources(L)
        factored = lu(A)
        Y, Gb = factored \ Ŵ, big.(Array(G))
        energy(X, Z) = real.(vec(sum(conj.(X) .* Z; dims = 1)))
        (; λmin = values[1], normA = values[end], x = factored \ b, Y,
         R = exactHessian(L, 1; A = factored), energies = energy(Ŵ, Y),
         found = energy(Ŵ, big.(Array(Ŷ))), gz = energy(Gb, factored \ Gb),
         gzFound = energy(Gb, big.(Array(solved.x))))
    end
    relative(found, reference) =
        Float64(maximum(abs.(found .- reference) ./ abs.(reference)))
    Ru = exact.R[active, active] * big.(u[active])
    return (; checked, stationary, fields, solved, report, H, x, Ŷ,
            exact.λmin, exact.normA,
            holds = checked.bracket[1] <= exact.λmin <= checked.bracket[2],
            xError = relativeError(x, exact.x),
            fieldError = relativeError(Ŷ, exact.Y),
            energyError = relative(exact.found, exact.energies),
            hessianError = scaledHessianError(H, exact.R, active),
            productError = Float64(norm(big.(Hu[active]) .- Ru) / norm(Ru)),
            solveError = relative(exact.gzFound, exact.gz))
end

@testset "the wall's span on a slot: solves, checks, the Hessian and the \
          refined certificates with the span eliminated, against BigFloat \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # A slot at the wall, λ_min(A_λ) = 10³ε‖A_λ‖, and its span named as a
    # check's eigenvector would (the wall's direction turned by 10⁻⁶): with
    # `wall` every operation of the slot runs on the elimination (developer
    # notes §6, "The wall's span eliminated", and §10, "With the wall's
    # span") and keeps the precision of its type, where the plain structure
    # loses that of the wall's 1/λ_min: the point, the fields and their
    # energies, the Hessian and its product, the slot's solve of the
    # caller's columns, λ_min's bracket and the refined certificates. On
    # the whole path (with a family that the wall does not reach, whose
    # cross terms with the wall's stay at rounding), and by blocks with a
    # factor group on every block, the span's columns in the border
    # beside it.
    rng = Xoshiro(342)
    RealT = real(T)
    tol = tolerance(T)
    for (blockPath, everyBlock) in ((:whole, false), (:blocks, true))
        L, v = wallLagrangian(rng, T, B.to; blockPath, everyBlock)
        wall = B.to(turned(rng, v, 1e-6))
        r = wallSlotErrors(L, T, B.to, wall)
        @test r.holds && definiteness(L, 1) === :verified
        @test r.checked.bracket[2] - r.checked.bracket[1] <=
              10 * ε(T) * r.normA
        @test r.stationary.status === r.fields.status === :converged &&
              r.stationary.negativeCount == 0
        @test L.evalSlots[1].setup isa Quadratics._WallSetup
        @test B.name == "CPU" || (r.x isa B.array && r.Ŷ isa B.array)
        @test r.xError <= tol && r.fieldError <= tol && r.energyError <= tol
        @test r.report.form === :energy && r.report.status === :converged
        @test r.hessianError <= tol * r.report.cancellation
        @test r.H == r.H' && r.productError <= tol * r.report.cancellation
        @test r.solved.status === :converged && r.solved.residual <= tol &&
              r.solveError <= tol
        # The certificates' refinement solves with the span too. Its
        # correction is then the residual's energy rᴴA⁻¹r, r = b − Ax̃, to
        # a factor of two, and its displacement the distance to the exact
        # point to a part in a hundred before the allowance for the
        # extended residual's own rounding, which makes it a bound
        # (developer notes §1, "The extended residual's own rounding").
        c = certificates(L, 1; refine = true, wall)
        tight = certificates(L, 1; refine = true, wall, roundingUnits = 0)
        D, correction, distance, energy = exactly(T) do
            Q, _ = denseHomogeneous(quadratic(L, 1))
            A, b = -Q[2:end, 2:end], Q[2:end, 1]
            xe, xb = A \ b, big.(Array(r.x))
            e = b - A * xb
            Ŵ, μ = storedSources(L)
            real(Q[1, 1]) + real(dot(b, xe)), real(dot(e, A \ e)),
            norm(xb - xe),
            sum(μ[k]^2 * real(dot(Ŵ[:, k], A \ Ŵ[:, k])) for k in 1:2)
        end
        @test c.certified && c.refined
        @test c.rawDual - D <= c.dualRounding && D <= c.dual
        @test correction <= c.dualCorrection <= 2 * correction + tol * abs(D)
        @test distance <= c.displacement
        @test abs(tight.displacement - distance) <= distance / 100 &&
              tight.displacement <= c.displacement
        @test abs(c.energy - energy) <= c.energyError + tol * energy
    end
end

DEBUGGING &&
@testset "the wall's span on a slot: both sides of the wall, and spans \
          turned from it ($(B.name), $T)" for B in BACKENDS,
                                              T in precisionTypes(B)
    # Inside the wall and beyond it (λ_min = ±10³ε‖A_λ‖), on both paths,
    # without a factor group on every block and with one: the span exact,
    # turned by a check's accuracy and by a tenth of a radian, as the
    # fields of an earlier point may be; with a second column that the
    # wall does not need; and the two mixed among themselves, another
    # basis of the same span. The elimination holds for any span, and S
    # and the span's part of A⁻¹ are second order in what the span misses.
    rng = Xoshiro(343)
    tol = tolerance(T)
    for blockPath in (:whole, :blocks), everyBlock in (false, true),
        sign in (1, -1)

        L, v = wallLagrangian(rng, T, B.to; sign, blockPath, everyBlock)
        coarse = turned(rng, v, 0.1)
        beside = normalize(rnd(rng, T, length(v)))
        for span in (v, turned(rng, v, 1e-8), coarse, [coarse beside],
                     [coarse .+ beside coarse .- 2 .* beside])
            r = wallSlotErrors(L, T, B.to, B.to(span))
            @test r.holds &&
                  definiteness(L, 1) === (sign > 0 ? :verified : :violated)
            @test r.stationary.negativeCount == (sign > 0 ? 0 : 1)
            @test r.xError <= tol && r.fieldError <= tol &&
                  r.energyError <= tol
            @test r.hessianError <= tol * r.report.cancellation &&
                  r.productError <= tol * r.report.cancellation
            @test r.solved.status === :converged && r.solveError <= tol
        end
    end
end

DEBUGGING &&
@testset "the wall's span on a slot: the kept setup, by its method and its \
          span ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(344)
    RealT = real(T)
    tol = tolerance(T)
    for blockPath in (:whole, :blocks)
        L, v = wallLagrangian(rng, T, B.to; blockPath)
        F = length(L.families)
        active = findall(activeMultipliers(L))
        wall = B.to(reshape(turned(rng, v, 1e-6), :, 1))
        s, ws, method = L.evalSlots[1], L.workspaces[1], L.solveMethod
        hessian(; options...) = hessian!(zeros(RealT, 2F, 2F), L, 1;
                                         options...)
        plain = Union{Quadratics._DirectSetup, Quadratics._ChunkedSetup}
        # A solve with the span keeps its setup, which the Hessian, its
        # product and the slot's solve of right-hand sides read where they
        # name the same columns, in whatever array.
        solve!(L, 1; wall)
        kept = s.setup
        @test kept isa Quadratics._WallSetup
        H = hessian(; wall)
        @test s.setup === kept &&
              Quadratics._slotSetup(L, s, method, ws, copy(wall)) === kept
        @test isequal(hessian(; wall = copy(wall)), H)
        # Other columns, the same span or not, another method, or no span:
        # a setup of its own, the slot's left as it is. Another method's
        # gives the same numbers, another basis's the same to rounding.
        @test Quadratics._slotSetup(L, s, method, ws, 2 .* wall) !== kept
        @test Quadratics._slotSetup(L, s, method, ws, nothing) isa plain
        fresh = DirectSolve(T; smallDiagonal = 1.000001 * sqrt(eps(RealT)))
        @test isequal(hessian(; wall, method = fresh), H)
        R = exactly(() -> exactHessian(L, 1), T)
        cancellation = hessianReport(L, 1).cancellation
        @test scaledHessianError(hessian(; wall = 2 .* wall), R, active) <=
              tol * cancellation
        @test s.setup === kept
        # The direct checks with the span start from the kept setup, those
        # without it from none of it: each the fresh call's, bit for bit.
        q, plan = copy(quadratic(L, 1)), blockPlan(L)
        for check in (InertiaCount(T), DirectEigen(T)),
            span in (wall, nothing)

            found = definiteCheck!(L, 1; method = check, wall = span)
            alone = definiteCheck(q; method = check, wall = span, plan)
            @test all(isequal(getfield(found, name), getfield(alone, name))
                      for name in fieldnames(EigenResult) if name !== :w)
        end
        @test s.setup === kept && isequal(hessian(; wall), H)
        # A solve without the span replaces the setup by the plain one;
        # the Hessian with the span then builds its own, and holds the
        # exact compression of the columns it is given.
        solve!(L, 1)
        @test s.setup isa plain
        spanned = hessian(; wall)
        @test s.setup isa plain
        @test scaledHessianError(spanned,
                                 exactly(() -> exactHessian(L, 1), T),
                                 active) <=
              tol * hessianReport(L, 1).cancellation
        # Conjugate gradients eliminate the span too, and keep a setup of
        # their own kind, which a direct method's call does not read (the
        # testset by products, below); without a span they keep none.
        cg = ConjugateGradient(T)
        solve!(L, 1; method = cg, wall)
        @test s.setup isa
              Quadratics._WallSetup{<:Quadratics._ComplementProducts}
        @test Quadratics._slotSetup(L, s, method, ws, wall) !== s.setup
        solve!(L, 1; method = cg)
        @test s.setup === nothing
        # What is refused: dependent columns, the wrong rows, and a complex
        # span on a real slot; the slot stays usable.
        @test_throws ArgumentError solve!(L, 1; wall = B.to([v v]))
        @test_throws DimensionMismatch definiteCheck!(
            L, 1; wall = B.to(v[1:end-1]))
        T <: Real && @test_throws ArgumentError hessian(;
            wall = B.to(complex.(v)))
        @test solve!(L, 1; wall)[1].status === :converged
    end
end

DEBUGGING &&
@testset "the wall's span on a slot: recombined fields refined through \
          the kept setup ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A recombination of the sources that cancels the fields' parts along
    # the wall to δ of them leaves the new field with the rounding of the
    # two it was formed from, about ε/δ of it, and a residual that calls
    # for its refinement (`recombineWallSources!`). The correction goes
    # through the setup that the slot's solve kept, the complement's part
    # alone: the residual's part along the span is its own rounding, and
    # the span's term would put εκ(A) of the field back along the wall,
    # 10⁻⁷ to 10⁻⁵ of it here (developer notes §6, "Refinement leaves the
    # span alone"). Against BigFloat: the field and its energy within
    # their conditioning, ε/δ.
    rng = Xoshiro(345)
    δ = real(T)(1 // 10^6)
    for (blockPath, everyBlock) in ((:whole, false), (:blocks, true))
        L, v = wallLagrangian(rng, T, B.to; blockPath, everyBlock)
        solve!(L, 1; wall = B.to(turned(rng, v, 1e-6)))
        s = L.evalSlots[1]
        kept = s.setup
        Ŵ, μ = wallSources(L)
        a = [dot(v, Array(Ŵ)[:, k]) for k in 1:2]
        Quadratics.recombineWallSources!(
            L, T[1 a[2]/μ[1]; 0 -a[1]*(1 - δ)/μ[2]])
        @test kept isa Quadratics._WallSetup && s.setup === kept
        @test s.fields.status === :recombined && s.fields.products > 2
        _, Ŷ = moments(L, 1)
        @test B.name == "CPU" || Ŷ isa B.array
        fieldError, energyError = exactly(T) do
            A, _ = exactSystem(quadratic(L, 1))
            w = big.(Array(wallSources(L)[1])[:, 2])
            y = lu(A) \ w
            e = big.(Array(Ŷ)[:, 2]) .- y
            Float64(norm(e) / norm(y)),
            Float64(abs(real(dot(w, e))) / abs(real(dot(w, y))))
        end
        @test fieldError <= 10 * ε(T) / δ
        @test energyError <= 10 * ε(T) / δ
    end
end

DEBUGGING &&
@testset "the wall's span on a slot: a singular A_λ stays singular" begin
    # A = diag(1, 0, 2, 3). With the span on another direction the
    # complement holds the null direction, and its system is singular; with
    # the span on the null direction itself the span's part is zero. Either
    # way the solve is :singular, as without the span, and nothing is
    # divided by the zero.
    L = Lagrangian(Quadratic(4; b = ones(4), D = Diagonal([1.0, 0.0, 2.0,
                                                          3.0])),
                   [binaryFamily(Float64, 4; weights = zeros(4))];
                   multipliers = [1.0], wallCapacity = 1)
    addWallSource!(L, [0.5, 0.5, 0.5, 0.5]; μ = 0.1)
    assemble!(L, 1)
    @test solve!(L, 1)[1].status === :singular
    for wall in ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        assemble!(L, 1)
        stationary, fields = solve!(L, 1; wall)
        @test stationary.status === :singular &&
              fields.status === :singular
        @test all(isnan, moments(L, 1)[1])
        H = hessian!(zeros(2, 2), L, 1; wall)
        @test isnan(H[1, 1]) && hessianReport(L, 1).status === :singular
        @test definiteness(L, 1) !== :verified
        check = definiteCheck!(L, 1; wall)
        @test check.bracket[1] <= 0 <= check.bracket[2] &&
              definiteness(L, 1) !== :verified
    end
end

DEBUGGING &&
@testset "the wall's span on a slot: the check on the wall's complement \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # `WallComplement` on a slot (developer notes §7, "The check on the
    # wall's complement"): the slot passes it its span as it passes the
    # direct methods theirs, here a direction turned from the wall's by
    # 10⁻³, on a slot 10⁻⁶‖A_λ‖ inside the wall and beyond it; and a slot
    # held to equalities of its own takes the inner check on A_λ, by its
    # restricted quadratic.
    rng = Xoshiro(346)
    method = WallComplement(T)
    lanczos = PreconditionedLanczos(T; signCounts = false)
    for sign in (1, -1)
        L, v = wallLagrangian(rng, T, B.to; sign, target = 1e-6)
        values = exactEigen(quadratic(L, 1))[1]
        λmin, normA = Float64(values[1]), Float64(values[end])
        resolution = 100 * ε(T) * normA
        wall = B.to(turned(rng, v, 1e-3))
        check = definiteCheck!(L, 1; method, wall)
        details = check.details.wallComplement
        @test details.fallback === :none && details.rank == 1
        @test check.bracket[1] <= λmin <= check.bracket[2] + resolution
        @test within(check.λ, λmin; rtol = 1e-6)
        @test definiteness(L, 1) === (sign > 0 ? :verified : :violated)
        @test B.name == "CPU" || wallDirection(L, 1) isa B.array
        sign > 0 && @test check.bracket[1] >= (1 - 1e-3) * λmin
        # Without the span, the inner check, as the slot gives it (from
        # the same start: the automatic one is the last check's vector).
        alone = definiteCheck!(L, 1; method, warmStart = nothing,
                               rng = Xoshiro(5))
        inner = definiteCheck!(L, 1; method = lanczos, warmStart = nothing,
                               rng = Xoshiro(5))
        @test alone.bracket == inner.bracket && alone.λ == inner.λ
    end
    # A slot held to equalities of its own takes the span on S: the bound
    # is one on λ_min of A_λ on S's directions, here from a span that is
    # no wall's.
    n = 24
    F = rnd(rng, T, n, 1)
    objective = Quadratic(n; b = rnd(rng, T, n),
                          D = Diagonal(real(T).(1 .+ rand(rng, n))),
                          lowRank = [Quadratics.Equalities(F)],
                          blockSizes = fill(4, 6))
    held = Lagrangian(B.to(objective), [binaryFamily(T, 4; into = [2])];
                      multipliers = [real(T)(1 // 2)])
    assemble!(held, 1)
    λS, normA = exactly(T) do
        A = exactSystem(quadratic(held, 1))[1]
        Z = (qr(big.(F)).Q * Matrix{eltype(A)}(I, n, n))[:, 2:n]
        restricted = Z' * A * Z
        hermitianEigenvalues(JuliaBackend(),
                             (restricted .+ restricted') ./ 2)[1],
        Float64(opnorm(ComplexF64.(A)))
    end
    wall = B.to(rnd(rng, T, n, 1))
    check = definiteCheck!(held, 1; method, wall, warmStart = nothing,
                           rng = Xoshiro(6))
    @test check.details.wallComplement.fallback === :none
    @test 0 < check.bracket[1] <= λS <=
          check.bracket[2] + 100 * ε(T) * normA
    @test definiteness(held, 1) === :verified
end

@testset "the wall's span on a slot by products: conjugate gradients, the \
          Hessian's quadrature and the check that shares the solve's \
          setup ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # With `wall`, conjugate gradients solve a slot as the direct methods
    # do, the span eliminated and its complement by products (developer
    # notes §7, "The wall's span by products", and §10, "With the wall's
    # span"): the point, the fields, the Hessian by quadrature (the
    # complement's energies bracketed, the span's from its eigenvalues),
    # its product and the slot's solve of a caller's columns, on a slot
    # 10⁻⁸‖A_λ‖ inside the wall, to the tolerance times the condition
    # number of A_λ on the complement, where the wall's 1/λ_min is 10⁸.
    rng = Xoshiro(348)
    RealT = real(T)
    method, check = ConjugateGradient(T), WallComplement(T)
    L, v = wallLagrangian(rng, T, B.to; target = 1e-8)
    wall = B.to(turned(rng, v, 1e-4))
    condition = exactly(T) do
        values = exactEigen(quadratic(L, 1))[1]
        Float64(values[end] / values[2])
    end
    allowed = 1e3 * condition * method.tolerance
    r = wallSlotErrors(L, T, B.to, wall; method, check)
    slot = L.evalSlots[1]
    @test r.stationary.status === r.fields.status === :converged
    @test slot.setup isa Quadratics._WallSetup{<:Quadratics._ComplementProducts}
    @test B.name == "CPU" || (r.x isa B.array && r.Ŷ isa B.array)
    @test r.xError <= allowed && r.fieldError <= allowed &&
          r.energyError <= allowed
    @test r.report.form === :quadrature && r.report.status === :converged &&
          r.report.errorBound <= method.tolerance
    @test r.hessianError <= allowed * r.report.cancellation
    @test r.H == r.H' && r.productError <= allowed * r.report.cancellation
    @test r.solved.status === :converged &&
          r.solved.residual <= 10 * method.tolerance &&
          r.solveError <= allowed
    # The check made before the solve made its own solve of the span; made
    # after it, it takes the kept setup's, to the same bound. (Its upper
    # end is a Ritz value of the working precision's products: above
    # λ_min to their rounding.)
    before = r.checked.details.wallComplement
    @test r.checked.bracket[1] <= r.λmin <=
          r.checked.bracket[2] + 100 * ε(T) * r.normA
    @test !before.shared && before.solve.products > 0
    after = definiteCheck!(L, 1; method = check, wall)
    shared = after.details.wallComplement
    @test shared.shared && shared.solve.products == 0 &&
          shared.fallback === :none
    @test after.bracket[1] <= r.λmin <= after.bracket[2] +
                                         100 * ε(T) * r.normA
    @test after.bracket[1] >= (1 - 1e-3) * r.λmin &&
          definiteness(L, 1) === :verified
    @test after.products < r.checked.products
    # The slot's later solves go through the kept setup while they name
    # its span, and through one of their own for another.
    n = L.objective.n
    G = B.to(rnd(rng, T, n, 2))
    exactZ = exactly(T) do
        exactSystem(quadratic(L, 1))[1] \ big.(Array(G))
    end
    kept = slot.setup
    Z = solve!(similar(G), L, 1, G; method, wall)
    other = solve!(similar(G), L, 1, G; method,
                   wall = B.to(turned(rng, v, 1e-3)))
    @test slot.setup === kept && Z.status === other.status === :converged
    @test relativeError(Z.x, exactZ) <= allowed &&
          relativeError(other.x, exactZ) <= allowed
    @test Z.products < other.products
    # The certificates' refinement by conjugate gradients solves with the
    # span too, and on the host through the kept setup where the slot is
    # there and names its span (the span's own solve spared): its
    # correction is the residual's energy rᴴA⁻¹r, r = b − Ax̃, to a factor
    # of two, and its displacement bounds the distance to the exact point.
    c = certificates(L, 1; refine = true, refineMethod = method, wall)
    elsewhere = certificates(L, 1; refine = true, refineMethod = method,
                             wall = B.to(turned(rng, v, 1e-3)))
    D, correction, distance = exactly(T) do
        Q, _ = denseHomogeneous(quadratic(L, 1))
        A, b = -Q[2:end, 2:end], Q[2:end, 1]
        xe, xb = A \ b, big.(Array(r.x))
        e = b - A * xb
        real(Q[1, 1]) + real(dot(b, xe)), real(dot(e, A \ e)),
        norm(xb - xe)
    end
    for found in (c, elsewhere)
        @test found.certified && found.refined &&
              found.refinement.status === :converged &&
              found.refinement.details.wall.rank == 1
        @test found.rawDual - D <= found.dualRounding && D <= found.dual
        @test correction <= found.dualCorrection <=
              2 * correction + tolerance(T) * abs(D)
        @test distance <= found.displacement
    end
    @test slot.setup === kept
    @test B.name != "CPU" ||
          c.refinement.products < elsewhere.refinement.products

    # Beyond the wall the solve says so, and the slot keeps its direction.
    L, v = wallLagrangian(rng, T, B.to; sign = -1, target = 1e-8)
    stationary, fields = solve!(L, 1; method,
                                wall = B.to(turned(rng, v, 1e-4)))
    @test stationary.status === :negativeCurvature &&
          definiteness(L, 1) === :violated
    A = exactSystem(quadratic(L, 1))[1]
    d = big.(Array(wallDirection(L, 1)))
    @test real(d' * A * d) < 0
end

DEBUGGING &&
@testset "the preconditioned bound: a lower bound on λ_min(M⁻¹A), \
          certified by inertia ($T)" for T in (Float64, ComplexF64, Double64)
    # Against λ_min(M⁻¹A) from the preconditioner applied to the identity:
    # D ≻ 0 under a positive core (λ_min = 1, the bound capped at 3/4); an
    # indefinite core that brings λ_min to about 0.1; a negative and a zero
    # diagonal entry lifted by the factored part, with |D| where it is asked
    # for (:diagonal) and with none, the default's choice there (:auto,
    # M = I: the bound is then one on λ_min(A)); pairs coupled pointwise
    # (the preconditioner from the factorization); and a core that makes A
    # indefinite (no bound).
    rng = Xoshiro(340)
    RealT = real(T)
    n = 12
    function check(q, expected; preconditioner = :auto)
        method = ConjugateGradient(T; preconditioner)
        workspace = Workspace()
        setup = Quadratics._cgSetup(method, q, workspace)
        μ = Quadratics._preconditionedBound(q, setup, DirectEigen(T),
                                            workspace)
        Minv = zeros(T, n, n)
        Quadratics._precondition!(Minv, Matrix{T}(I, n, n), setup, q,
                                  workspace)
        A = exactSystem(q)[1]
        λmin = minimum(real, eigvals(ComplexF64.(Minv) *
                                     ComplexF64.(Float64.(real.(A)) .+
                                                 im .* Float64.(imag.(A)))))
        if expected === :none
            @test μ == 0 && λmin < 0
        else
            @test 0 < μ <= λmin * (1 + 1e-6)
            @test μ >= min(λmin, 1) / 8
        end
        return μ
    end
    d = 0.5 .+ rand(rng, n)
    # Orthonormal columns in the scaled basis, so that N = I + ŨCŨᴴ has the
    # eigenvalues 1 + Cₖₖ on them and 1 elsewhere.
    Q = Matrix(qr(rnd(rng, T, n, 3)).Q)[:, 1:3]
    U = sqrt.(d) .* Q
    core(values) = Matrix(Diagonal(RealT.(values)))
    positive = Quadratic{T}(n; D = Diagonal(RealT.(d)),
                            lowRank = LowRank(U, zeros(T, 3), core([1, 2, 3])))
    @test check(positive, :bound) == 3 / 4
    indefinite = Quadratic{T}(n; D = Diagonal(RealT.(d)),
                              lowRank = LowRank(U, zeros(T, 3),
                                                core([-0.9, 1, 2])))
    @test check(indefinite, :bound) <= 0.1
    s = Float64.(rand(rng, 1:2^10, n))
    r = 0.5 .+ rand(rng, n)
    r[1] = -s[1]^2 / (1 + sum(s[2:end] .^ 2 ./ r[2:end])) * (1 - 1e-2)
    negative = Quadratic{T}(n; D = Diagonal(RealT.(r)),
                            lowRank = LowRank(T.(s), zero(T)))
    r = 0.5 .+ rand(rng, n)
    r[2] = 0
    zeroEntry = Quadratic{T}(n; D = Diagonal(RealT.(r)),
                             lowRank = LowRank(hcat(T.(s ./ 2^10),
                                                    rnd(rng, T, n)),
                                               zeros(T, 2), core([1, 1])))
    for q in (negative, zeroEntry), preconditioner in (:auto, :diagonal)
        @test (Quadratics._cgSetup(ConjugateGradient(T; preconditioner), q,
                                   Workspace()).Minv === nothing) ==
              (preconditioner === :auto)
        check(q, :bound; preconditioner)
    end
    ξ = 0.9 .* sqrt.(d[1:6] .* d[7:12]) .* sign.(randn(rng, 6))
    pairs = Quadratic{T}(n; D = Diagonal(RealT.(d)),
                         couplings = PointwiseCoupling(1, 2, T.(ξ)),
                         lowRank = LowRank(rnd(rng, T, n, 2), zeros(T, 2),
                                           core([1, 0.5])),
                         blockSizes = [6, 6])
    check(pairs, :bound)
    notDefinite = Quadratic{T}(n; D = Diagonal(RealT.(d)),
                               lowRank = LowRank(U, zeros(T, 3),
                                                 core([-2, 1, 2])))
    check(notDefinite, :none)
    # Without a preconditioner the bound is one on λ_min(A), within a
    # factor two of it by the counts' steps; none where A is indefinite.
    @test check(positive, :bound; preconditioner = :none) >=
          minimum(RealT.(d)) / 2
    check(indefinite, :bound; preconditioner = :none)
    check(notDefinite, :none; preconditioner = :none)
    # Without a direct eigen method, no bound.
    workspace = Workspace()
    setup = Quadratics._cgSetup(ConjugateGradient(T), positive, workspace)
    @test Quadratics._preconditionedBound(positive, setup,
                                          PreconditionedLanczos(T),
                                          workspace) == 0
end

DEBUGGING &&
@testset "conjugate gradients with quadrature bounds: each column's energy \
          bracketed ($T)" for T in (Float64, ComplexF64, Double64)
    # The Gauss rule ℓ and the Gauss–Radau bound b of each column against
    # gᴴA⁻¹g in BigFloat: ℓ ≤ gᴴA⁻¹g ≤ ℓ + b up to rounding, and each column
    # stopped once b ≤ τℓ (every column a group of its own).
    rng = Xoshiro(341)
    RealT = real(T)
    n, c = 40, 4
    d = 0.5 .+ rand(rng, n)
    q = Quadratic{T}(n; D = Diagonal(RealT.(d)),
                     lowRank = LowRank(rnd(rng, T, n, 8) .*
                                       transpose(10.0 .^ range(-1, 2;
                                                               length = 8)),
                                       zeros(T, 8), Matrix{RealT}(I, 8, 8)))
    G = rnd(rng, T, n, c)
    A = exactSystem(q)[1]
    exact = real.(diag(big.(G)' * (A \ big.(G))))
    method = ConjugateGradient(T)
    for τ in (1e-4, 1e-10)
        workspace = Workspace()
        setup = Quadratics._cgSetup(method, q, workspace)
        μ = Quadratics._preconditionedBound(q, setup, DirectEigen(T),
                                            workspace)
        @test μ > 0
        Z = zeros(T, n, c)
        result = Quadratics._quadratureSolve!(Z, setup, method, q, G, μ,
                                              collect(1:c), τ, workspace)
        @test result.status === :converged
        slack = 1e3 * eps(RealT) .* exact
        @test all(result.lower .<= exact .+ slack)
        @test all(exact .<= result.lower .+ result.upper .+ slack)
        @test all(result.upper .<= τ .* result.lower)
        # The true residuals, G − AZ.
        @test Array(result.errors) ≈ G .- Array(applyA(q, Z)) atol = 1e-8
    end
end

DEBUGGING &&
@testset "conjugate gradients with quadrature bounds: the curvature split \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Without a certified node (μ = 0) a stop on the curvature tells a
    # negative one, which proves A indefinite, from one within rounding of
    # zero, which proves nothing (`_curvatureStop`), as the solves do. With
    # v = (1, 1)/√2 and w = (1, −1)/√2: A = I − vvᵀ is singular along v,
    # where the second direction from G = (1, 0) points, and
    # A = I + 2wwᵀ − 2vvᵀ is indefinite along v, G's direction. Both have a
    # unit diagonal, so the Jacobi preconditioner changes nothing.
    RealT = real(T)
    v = RealT[1, 1] ./ sqrt(RealT(2))
    w = RealT[1, -1] ./ sqrt(RealT(2))
    singular = Quadratic{T}(2; D = Diagonal(ones(RealT, 2)),
                            lowRank = LowRank(T.(reshape(v, 2, 1)),
                                              zeros(T, 1), -ones(RealT, 1, 1)))
    indefinite = Quadratic{T}(2; D = Diagonal(ones(RealT, 2)),
                              lowRank = LowRank(T.([w v]), zeros(T, 2),
                                                RealT[2 0; 0 -2]))
    method = ConjugateGradient(T)
    for (q, g, status) in ((singular, T[1, 0], :unresolvedCurvature),
                           (indefinite, T[1, 1], :negativeCurvature))
        q, G = B.to(q), B.to(reshape(g, 2, 1))
        workspace = Workspace()
        setup = Quadratics._cgSetup(method, q, workspace; deflate = false)
        result = Quadratics._quadratureSolve!(B.to(zeros(T, 2, 1)), setup,
                                              method, q, G, 0, [1], 1e-10,
                                              workspace)
        @test result.status === status
    end
end

DEBUGGING &&
@testset "conjugate gradients with quadrature bounds: the block of active \
          columns ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Only the active columns are multiplied: a column that stops leaves the
    # block, and the block's last column takes its place. Solved together,
    # each group's columns give the results of the group solved alone, to
    # rounding, each iterate in its own column, and the block holds, at each
    # iteration, the groups that have not stopped yet. The quadratic has
    # pairs (blocks 1 and 2), chains of three (blocks 3 to 5) and a free block
    # 6 that U misses, where the preconditioner is A: group 1, on block 6,
    # stops after one step, while the others iterate.
    rng = Xoshiro(344)
    RealT = real(T)
    k = 8
    n = 6k
    d = 1 .+ rand(rng, n)
    rows(b) = (b - 1)*k+1:b*k
    ξ(a, b) = T.(0.4 .* sqrt.(d[rows(a)] .* d[rows(b)]) .*
                 sign.(randn(rng, k)))
    U = rnd(rng, T, n, 3) .* transpose([0.1, 1.0, 10.0])
    U[rows(6), :] .= 0
    q = B.to(Quadratic{T}(n; D = Diagonal(RealT.(d)),
                          couplings = [PointwiseCoupling(1, 2, ξ(1, 2)),
                                       PointwiseCoupling(3, 4, ξ(3, 4)),
                                       PointwiseCoupling(4, 5, ξ(4, 5))],
                          lowRank = LowRank(U, zeros(T, 3),
                                            Matrix{RealT}(I, 3, 3)),
                          blockSizes = fill(k, 6)))
    groups = [2, 1, 3, 2, 1, 3, 2]
    c = length(groups)
    G = rnd(rng, T, n, c)
    G[setdiff(1:n, rows(6)), groups .== 1] .= 0
    method = ConjugateGradient(T)
    τ = 1e-8
    # The setup in one workspace and the solve in another, whose arrays are
    # then the solve's alone.
    function solved(columns, columnGroups)
        setupWorkspace, solveWorkspace = Workspace(), Workspace()
        setup = Quadratics._cgSetup(method, q, setupWorkspace)
        bound = Quadratics._preconditionedBound(q, setup, DirectEigen(T),
                                                setupWorkspace)
        iterates = similar(q.D.diag, T, size(columns)...)
        solution = Quadratics._quadratureSolve!(iterates, setup, method, q,
                                                B.to(columns), bound,
                                                columnGroups, τ,
                                                solveWorkspace)
        return solution, Array(iterates), bound, solveWorkspace
    end
    result, Z, μ, workspace = solved(G, groups)
    @test μ > 0 && result.status === :converged
    stopped = zeros(Int, 3)
    for g in 1:3
        columns = findall(==(g), groups)
        alone, Zalone, _ = solved(G[:, columns], ones(Int, length(columns)))
        @test alone.status === :converged
        stopped[g] = alone.iterations
        # On LAPACK the block's products round by its width, and the iterates
        # drift apart by that rounding over the iterations (Z by 8e-12, and
        # the bounds, at the energies' rounding floor, by factors up to 190):
        # there the iterates and bounds agree to the tolerance τ.
        drift = onFaer() ? zero(RealT) : τ * sum(alone.lower)
        @test result.lower[columns] ≈ alone.lower rtol = 1e3 * eps(RealT)
        @test result.upper[columns] ≈ alone.upper rtol = 1e-6 atol = drift
        @test Z[:, columns] ≈ Zalone rtol = onFaer() ? 1e3 * eps(RealT) : τ
    end
    @test stopped[1] == 1 && minimum(stopped[2:3]) > 2
    @test result.iterations == maximum(stopped)
    @test result.activeColumns ==
          [sum(count(==(g), groups) for g in 1:3 if i <= stopped[g])
           for i in 1:result.iterations]
    # (a last column multiplied beside a stale one)
    @test result.products == sum(max.(result.activeColumns, 2)) + c
    @test Array(result.errors) ≈ G .- Array(applyA(q, B.to(Z))) atol = 1e-8
    # The block's arrays in the workspace keep every column, one of each
    # role, whatever the block's size.
    blockArrays = [key for key in keys(workspace.arrays)
                   if first(key) in (:preconditionerInner, :sparseRows)]
    @test length(blockArrays) == 2 &&
          all(key -> key[3][2] == c, blockArrays)
end

DEBUGGING &&
@testset "the Hessian by conjugate gradients: bounds that hold, iterations \
          that follow the tolerance ($(B.name), $T)" for B in BACKENDS,
                                                         T in B.eltypes
    # On Lagrangians whose A_λ is positive definite: level zero with 20-bit
    # weights (a stiff column along s), chains with couplings, and subset
    # sum's negative branch near its wall, with wall sources. Against the
    # exact compression of the same columns.
    rng = Xoshiro(342)
    RealT = real(T)
    n = 24
    s = Float64.(rand(rng, 1:2^20, n))
    v = floor(sum(s) / 2) + 1
    levelZero = Lagrangian(B.to(subsetSumObjective(T, s, v)),
                           [binaryFamily(T, n; weights = 0.5 .+ rand(rng, n))];
                           multipliers = [1.0], evalSlots = 1,
                           wallCapacity = 2)
    small = Float64.(rand(rng, 1:2^10, n))
    r = 0.5 .+ rand(rng, n)
    r[1] = -small[1]^2 / (1 + sum(small[2:end] .^ 2 ./ r[2:end])) *
           (1 - 1e-3)
    negative = Lagrangian(B.to(subsetSumObjective(T, small,
                                                  floor(sum(small) / 2))),
                          [binaryFamily(T, n; weights = r)];
                          multipliers = [1.0], evalSlots = 1,
                          wallCapacity = 2)
    chains = last(only(filter(((name, _),) -> name == "chains",
                              hessianInstances(rng, T, B.to))))
    for (name, L) in (("level zero", levelZero), ("negative", negative),
                      ("chains", chains))
        length(L.μ) < 2 &&
            foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, L.objective.n));
                                        μ = 0.1), 1:2 - length(L.μ))
        assemble!(L, 1)
        solve!(L, 1)
        F = length(L.families)
        active = findall(activeMultipliers(L))
        R = exactHessian(L, 1)
        iterations = Int[]
        for τ in (1e-4, nothing)
            H = hessian!(zeros(RealT, 2F, 2F), L, 1;
                         method = ConjugateGradient(T), tolerance = τ)
            report = hessianReport(L, 1)
            @test report.status === :converged
            @test report.errorBound <= something(τ,
                                                 ConjugateGradient(T).tolerance)
            @test quadratureBoundsHold(H, R, report, active, L.objective.n,
                                       eps(RealT))
            @test H == H' && all(iszero, report.bounds[setdiff(1:2F, active)])
            push!(iterations, report.iterations)
        end
        @test iterations[1] <= iterations[2]
    end
end

DEBUGGING &&
@testset "the Hessian by conjugate gradients where it cannot bound: \
          stagnation, no eigenvalue bound, negative curvature" begin
    # 40-bit weights make the column along s stiffer than conjugate
    # gradients resolve: the iterates stall while the recurrence goes on,
    # the report says :stagnated, and its bounds estimate the errors.
    rng = Xoshiro(343)
    n = 24
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    L = Lagrangian(subsetSumObjective(Float64, s, v),
                   [binaryFamily(Float64, n; weights = 0.5 .+ rand(rng, n))];
                   multipliers = [1.0], evalSlots = 1)
    assemble!(L, 1)
    solve!(L, 1)
    R = exactHessian(L, 1)
    H = hessian!(zeros(2, 2), L, 1; method = ConjugateGradient())
    report = hessianReport(L, 1)
    @test report.status === :stagnated && report.errorBound > 3.7e-11
    @test quadratureBoundsHold(H, R, report, [1], n, eps(); factor = 3)
    # With an iterative eigen method there is no certified bound: the
    # columns stop on their residuals, and the bounds are infinite.
    s = Float64.(rand(rng, 1:2^10, n))
    L = Lagrangian(subsetSumObjective(Float64, s, floor(sum(s) / 2)),
                   [binaryFamily(Float64, n; weights = 0.5 .+ rand(rng, n))];
                   multipliers = [1.0], evalSlots = 1)
    assemble!(L, 1)
    solve!(L, 1)
    H = hessian!(zeros(2, 2), L, 1; method = ConjugateGradient(),
                 eigenMethod = PreconditionedLanczos())
    report = hessianReport(L, 1)
    @test report.status === :converged && report.eigenvalueBound == 0 &&
          isinf(report.errorBound) && isinf(report.bounds[1])
    @test abs(H[1, 1] - exactHessian(L, 1)[1, 1]) <= 1e-8 * abs(H[1, 1])
    @test_throws ArgumentError hessian!(zeros(2, 2), L, 1;
                                        method = ConjugateGradient(),
                                        tolerance = -1)
    # Beyond the wall of the negative branch A_λ is indefinite: no bound, and
    # conjugate gradients meet negative curvature.
    r = 0.5 .+ rand(rng, n)
    r[1] = -2 * s[1]^2 / (1 + sum(s[2:end] .^ 2 ./ r[2:end]))
    L = Lagrangian(subsetSumObjective(Float64, s, floor(sum(s) / 2)),
                   [binaryFamily(Float64, n; weights = r)];
                   multipliers = [1.0], evalSlots = 1)
    assemble!(L, 1)
    solve!(L, 1)
    H = hessian!(zeros(2, 2), L, 1; method = ConjugateGradient())
    report = hessianReport(L, 1)
    @test report.status === :negativeCurvature && isnan(H[1, 1]) &&
          report.eigenvalueBound == 0
end

# =============================================================================
# Definite checks, evaluation slots, stages and labels
# =============================================================================

@testset "definite checks on evaluation slots: labels from each \
          method, and the wall ($(B.name))" for B in REAL_BACKENDS
    # Level zero on the negative branch: λ₁ = λ⋆(1 + δ) with λ⋆ = −s₁²/(1 +
    # v⁽¹⁾) the wall, inside for δ < 0 (|λ₁| smaller) and beyond for δ > 0. Far
    # from it every method decides; at δ = ±10⁻⁶ (λ_min ≈ ±10⁻⁷, far above the
    # counts' window of 100ε·d_max but below Lanczos's resolution tolerance·‖A‖
    # ≈ 10⁻⁴) the direct methods do; on it, InertiaCount calls it singular, and
    # DirectEigen, whose count at zero sees the sign of the stored matrix to
    # rounding, never verifies.
    rng = Xoshiro(312)
    n = 10
    s = Float64.(rand(rng, 1:2^10, n))
    λ = 0.5 .+ rand(rng, n)
    wall = -s[1]^2 / (1 + sum(s[2:end] .^ 2 ./ λ[2:end]))
    direct, lanczos, counts = DirectEigen(), PreconditionedLanczos(),
                              InertiaCount()
    for (δ, methods, expected) in
        ((-0.5, (direct, lanczos, counts), :verified),
         (0.5, (direct, lanczos, counts), :violated),
         (-1e-6, (direct, counts), :verified),
         (1e-6, (direct, counts), :violated), (0.0, (counts,), :singular))
        r = copy(λ)
        r[1] = wall * (1 + δ)
        L = Lagrangian(B.to(subsetSumObjective(Float64, s,
                                               floor(sum(s) / 2) + 1)),
                       [binaryFamily(Float64, n; weights = B.to(r))];
                       multipliers = [1.0], evalSlots = 1)
        assemble!(L, 1)
        for method in methods
            definiteCheck!(L, 1; method)
            @test definiteness(L, 1) === expected
            @test (wallDirection(L, 1) === nothing) == (method isa InertiaCount)
            wallDirection(L, 1) === nothing ||
                @test norm(Array(wallDirection(L, 1))) ≈ 1
        end
        δ == 0 && (definiteCheck!(L, 1; method = direct);
         @test definiteness(L, 1) !== :verified)
        # The evaluation slot's direct solve sees the negative direction beyond
        # the wall.
        solve!(L, 1)
        δ > 0 && @test definiteness(L, 1) === :violated
    end
    # Verdicts of InertiaCount and DirectEigen agree on a level-one evaluation
    # slot.
    objective, families = levelOne(rng, Float64, s, floor(sum(s) / 2) + 1;
                                   l = 3.0, u = 7.0)
    L = Lagrangian(B.to(objective), families;
                   multipliers = [3.0, 0.01, 0.02, 0.01, 0.03, 0.001],
                   evalSlots = 1)
    assemble!(L, 1)
    definiteCheck!(L, 1; method = InertiaCount())
    counted = definiteness(L, 1)
    definiteCheck!(L, 1)
    @test definiteness(L, 1) === counted === :verified
end

@testset "definite checks on evaluation slots: a split certificate \
          carried from slot to slot ($(B.name))" for B in REAL_BACKENDS
    # Level one on a ray to its wall, m(t) = m₀ − t·e₁ (the binary family's
    # multiplier lowered), with the wall t⋆ by bisection on the direct
    # check's λ_min. One slot is certified by the split at 2·10⁻³ of t⋆
    # inside; its certificate then certifies the other slot's point, a
    # third of the margin further, and the first one's again from there,
    # by one product per cluster vector, with the move bounded by the
    # lower end of the spectrum of the direction quadratic between the two
    # points (spectrumBounds: its normBound is 7000 times its norm here)
    # and the rounding of the two assemblies.
    rng = Xoshiro(314)
    n = 12
    s = Float64.(rand(rng, 1:16, n))
    objective, families = levelOne(rng, Float64, s, floor(sum(s) / 2) + 1;
                                   l = 3.0, u = 7.0)
    m₀ = [3.0, 0.01, 0.02, 0.01, 0.03, 0.001]
    L = Lagrangian(B.to(objective), families; multipliers = m₀,
                   evalSlots = 2, workspaces = 2)
    layout = length(multipliers(L, 1))
    ray(t) = (m = zeros(layout); m[1:6] .= m₀; m[1] -= t; m)
    at!(slot, t) = (setMultipliers!(L, slot, ray(t)); assemble!(L, slot))
    bottom(t) = (at!(1, t); definiteCheck!(L, 1; method = DirectEigen()).λ)
    inside, beyond = 0.0, 6.0
    @test bottom(inside) > 0 > bottom(beyond)
    for _ in 1:50
        t = (inside + beyond) / 2
        bottom(t) > 0 ? (inside = t) : (beyond = t)
    end
    wall = inside
    exactBottom(slot) = Float64(exactEigen(quadratic(L, slot))[1][1])
    function moved(from, to)
        d = multipliers(L, to) .- multipliers(L, from)
        rounding = 4 * layout * eps() * (normBound(quadratic(L, from)) +
                                         normBound(quadratic(L, to)))
        change = directionQuadratic!(L, d; workspace = 2)
        return max(0, -spectrumBounds(change)[1]) + rounding
    end
    function stands(check, slot, from)
        exact = exactBottom(slot)
        @test check.details.split.start === :carried
        @test check.products == size(from.details.split.Q, 2)
        @test definiteness(L, slot) === :verified
        @test 0 < check.bracket[1] <= exact <= check.bracket[2]
        @test check.bracket[1] >= exact / 2
        @test norm(Array(wallDirection(L, slot))) ≈ 1
    end
    method = SplitLanczos(Float64)
    at!(1, wall * (1 - 2e-3))
    fresh = definiteCheck!(L, 1; method)
    @test definiteness(L, 1) === :verified
    @test fresh.bracket[1] > 0
    at!(2, wall * (1 - 1.4e-3))
    first = definiteCheck!(L, 2;
                           method = CarriedSplit(method, fresh, moved(1, 2)))
    stands(first, 2, fresh)
    @test first.products < fresh.products ÷ 4
    # The dual's certificates divide by the carried bracket's lower end, as
    # by a fresh check's: a certified bound of the same point.
    solve!(L, 2)
    carriedDual = certificates(L, 2)
    second = definiteCheck!(L, 1;
                            method = CarriedSplit(method, first, moved(2, 1)))
    stands(second, 1, first)
    definiteCheck!(L, 2; method)
    freshDual = certificates(L, 2)
    @test carriedDual.certified && freshDual.certified
    @test carriedDual.rawDual == freshDual.rawDual
    @test carriedDual.dual >= carriedDual.rawDual
    @test carriedDual.dual ≈ freshDual.dual rtol = 1e-9
    # Beyond the wall the carried cluster certifies the negative eigenvalue,
    # by its products again: the bracket holds on either side of zero. With
    # a claimed move of zero, which the operator's exceeds, the lower end is
    # no certificate; the sign still is, by the upper end, a Rayleigh
    # quotient of the slot's own operator.
    at!(2, wall * (1 + 2e-3))
    exact = exactBottom(2)
    @test exact < 0
    for claimed in (moved(1, 2), 0.0)
        check = definiteCheck!(L, 2; method = CarriedSplit(method, second,
                                                           claimed))
        @test definiteness(L, 2) === :violated
        @test exact <= check.bracket[2] < 0
        claimed > 0 || continue
        @test check.details.split.start === :carried
        @test check.products == size(second.details.split.Q, 2)
        @test 2 * exact <= check.bracket[1] <= exact
    end
end

# A Lagrangian of three chunks: block 1 with a factor group of its own,
# blocks 2 and 3 coupled entrywise with a group on block 2, and block 4 with
# nothing but a binary family (a chunk without a factored part), a binary
# family on every block; definite at the default multipliers. `path` is the
# path of its block plan. With `border`, the objective has a third group, of
# rank one over every block (an objective over every item), drawn last:
# its block plan's border, which leaves block 4 loose.
function chunkedLagrangian(rng, T, to; path, multipliers = fill(20.0, 4),
                           border = false)
    RealT = real(T)
    groups = [LowRank(rnd(rng, T, 4, 2), rnd(rng, T, 2),
                      -RealT[1.0 0.2; 0.2 0.5]; support = [1]),
              LowRank(rnd(rng, T, 4, 1), rnd(rng, T, 1),
                      -ones(RealT, 1, 1); support = [2])]
    D = Diagonal(RealT.(-0.1 .* rand(rng, 15)))
    b = rnd(rng, T, 15)
    couplings = [PointwiseCoupling(2, 3, rnd(rng, T, 4) ./ 4)]
    border && push!(groups, LowRank(rnd(rng, T, 15, 1) ./ 4, rnd(rng, T, 1),
                                    -ones(RealT, 1, 1)))
    objective = Quadratic{T}(15; lowRank = groups, D, b, couplings,
                             blockSizes = [4, 4, 4, 3])
    families = Tuple(binaryFamily(T, size; into = [k])
                     for (k, size) in enumerate((4, 4, 4, 3)))
    return Lagrangian(to(objective), families; multipliers, wallCapacity = 3,
                      blockPath = path)
end

@testset "the block path: a Lagrangian of several chunks against the whole, \
          its checks from the kept chunks bit for bit ($(B.name), $T)" for
          B in BACKENDS, T in B.eltypes
    # The slots share the plan made at construction, and their solves, the
    # Hessian, its products, the solves of a caller's columns and the checks
    # go chunk by chunk; the whole path is the reference, to rounding (on
    # this instance the two agree bit for bit on the host). A check from a
    # fresh start, before the solve, gives what the check from the chunks
    # the solve kept gives, bit for bit, as on the whole path.
    RealT = real(T)
    rng = Xoshiro(2214)
    byChunks = chunkedLagrangian(Xoshiro(2213), T, B.to; path = :blocks)
    whole = chunkedLagrangian(Xoshiro(2213), T, B.to; path = :whole)
    @test length(blockPlan(byChunks).chunks) == 3
    @test length(blockPlan(whole).chunks) == 1
    @test all(s -> s.blockPlan === blockPlan(byChunks), byChunks.evalSlots)
    @test_throws ArgumentError chunkedLagrangian(Xoshiro(1), T, B.to;
                                                 path = :nowhere)
    W = rnd(rng, T, 15, 2)
    for L in (byChunks, whole)
        foreach(k -> addWallSource!(L, B.to(W[:, k]); μ = 0.2), 1:2)
        assemble!(L, 1)
    end
    # (InertiaCount leaves no wall direction: read DirectEigen's first.)
    freshEigen = definiteCheck!(byChunks, 1; method = DirectEigen(T))
    freshWall = Array(wallDirection(byChunks, 1))
    freshCount = definiteCheck!(byChunks, 1; method = InertiaCount(T))
    results = solve!(byChunks, 1), solve!(whole, 1)
    @test byChunks.evalSlots[1].setup isa Quadratics._ChunkedSetup
    (x, Y), (xWhole, YWhole) = moments(byChunks, 1), moments(whole, 1)
    @test B.name == "CPU" || x isa B.array
    @test relativeError(Array(x), Array(xWhole)) <= 100 * ε(T)
    @test relativeError(Array(Y), Array(YWhole)) <= 100 * ε(T)
    for (chunked, reference) in zip(results...)
        @test chunked.status === reference.status === :converged
        @test chunked.negativeCount == reference.negativeCount == 0
        @test chunked.coreRank == reference.coreRank
        @test chunked.residual <= 100 * ε(T)
    end

    # The Hessian, its products, and the solves of a caller's columns.
    H, HWhole = (hessian!(zeros(RealT, 8, 8), L, 1) for L in (byChunks, whole))
    @test norm(H - HWhole) <= 100 * ε(T) * norm(HWhole)
    @test hessianReport(byChunks, 1).status === :converged
    @test within(hessianReport(byChunks, 1).cancellation,
                 hessianReport(whole, 1).cancellation; rtol = 1e-6)
    v = rnd(rng, RealT, 8)
    Hv, HvWhole = (hessianTimes!(zeros(RealT, 8), L, 1, v)
                   for L in (byChunks, whole))
    @test norm(Hv - HvWhole) <= 100 * ε(T) * norm(HWhole) * norm(v)
    G = B.to(rnd(rng, T, 15, 3))
    G₀ = Array(G)
    Z, ZWhole = similar(G), similar(G)
    solved = solve!(Z, byChunks, 1, G)
    solve!(ZWhole, whole, 1, G)
    @test solved.status === :converged && solved.residual <= 100 * ε(T)
    @test solved.factorizationError <= 100 * ε(T)
    @test relativeError(Array(Z), Array(ZWhole)) <= 100 * ε(T)
    @test Array(G) == G₀

    # The checks: from the kept chunks, bit for bit those from a fresh
    # start, and against the whole.
    normA = normBound(quadratic(whole, 1))
    for (method, before) in ((DirectEigen(T), freshEigen),
                             (InertiaCount(T), freshCount))
        kept = definiteCheck!(byChunks, 1; method)
        @test all(isequal(getfield(kept, name), getfield(before, name))
                  for name in fieldnames(EigenResult) if name !== :w)
        before.w === nothing ||
            @test isequal(Array(wallDirection(byChunks, 1)), freshWall)
        reference = definiteCheck!(whole, 1; method)
        @test kept.status === reference.status
        @test definiteness(byChunks, 1) === definiteness(whole, 1) ===
              :verified
        kept.λ === nothing ||
            @test within(kept.λ, reference.λ; atol = 1e3 * ε(T) * normA)
    end
    @test within(certificates(byChunks, 1).dual, certificates(whole, 1).dual;
                 rtol = 100 * ε(T))

    # Small multipliers: not concave, by the same counts.
    for L in (byChunks, whole)
        setMultipliers!(L, 1, [fill(0.01, 4); zeros(4)])
        assemble!(L, 1)
    end
    counts = [first(solve!(L, 1)).negativeCount for L in (byChunks, whole)]
    @test counts[1] == counts[2] > 0
    @test definiteness(byChunks, 1) === definiteness(whole, 1) === :violated

    # Embedding keeps the path asked for, with a plan of the new structure:
    # the new block joins none, and so falls in with block 4.
    @test length(blockPlan(embed(byChunks, [4, 4, 4, 3, 2],
                                 1:4)).chunks) == 3
    @test length(blockPlan(embed(whole, [4, 4, 4, 3, 2], 1:4)).chunks) == 1
end

DEBUGGING &&
@testset "the block path: a Lagrangian with a border against the whole, \
          its checks from the kept setup bit for bit ($(B.name), $T)" for
          B in BACKENDS, T in B.eltypes
    # The objective's group over every block is the plan's border (developer
    # notes §6, "The border"): the slots' solves, the Hessian (the chunks'
    # energy splits and the border's), its products, the solves of a
    # caller's columns and the checks go through the chunks and the border's
    # system, against the whole path to rounding; a check from a fresh start
    # gives what the check from the kept setup gives, bit for bit.
    RealT = real(T)
    rng = Xoshiro(2216)
    bordered = chunkedLagrangian(Xoshiro(2215), T, B.to; path = :blocks,
                                 border = true)
    whole = chunkedLagrangian(Xoshiro(2215), T, B.to; path = :whole,
                              border = true)
    plan = blockPlan(bordered)
    @test plan.border == [3] && plan.loose == [4]
    @test length(plan.chunks) == 2
    W = rnd(rng, T, 15, 2)
    for L in (bordered, whole)
        foreach(k -> addWallSource!(L, B.to(W[:, k]); μ = 0.2), 1:2)
        assemble!(L, 1)
    end
    freshEigen = definiteCheck!(bordered, 1; method = DirectEigen(T))
    freshWall = Array(wallDirection(bordered, 1))
    freshCount = definiteCheck!(bordered, 1; method = InertiaCount(T))
    results = solve!(bordered, 1), solve!(whole, 1)
    @test bordered.evalSlots[1].setup isa Quadratics._ChunkedSetup
    (x, Y), (xWhole, YWhole) = moments(bordered, 1), moments(whole, 1)
    @test B.name == "CPU" || x isa B.array
    @test relativeError(Array(x), Array(xWhole)) <= 100 * ε(T)
    @test relativeError(Array(Y), Array(YWhole)) <= 100 * ε(T)
    for (composed, reference) in zip(results...)
        @test composed.status === reference.status === :converged
        @test composed.negativeCount == reference.negativeCount == 0
        @test composed.coreRank == reference.coreRank
        @test composed.residual <= 100 * ε(T)
    end
    H, HWhole = (hessian!(zeros(RealT, 8, 8), L, 1) for L in (bordered, whole))
    @test norm(H - HWhole) <= 100 * ε(T) * norm(HWhole)
    @test hessianReport(bordered, 1).status === :converged
    @test within(hessianReport(bordered, 1).cancellation,
                 hessianReport(whole, 1).cancellation; rtol = 1e-6)
    v = rnd(rng, RealT, 8)
    Hv, HvWhole = (hessianTimes!(zeros(RealT, 8), L, 1, v)
                   for L in (bordered, whole))
    @test norm(Hv - HvWhole) <= 100 * ε(T) * norm(HWhole) * norm(v)
    G = B.to(rnd(rng, T, 15, 3))
    G₀ = Array(G)
    Z, ZWhole = similar(G), similar(G)
    solved = solve!(Z, bordered, 1, G)
    solve!(ZWhole, whole, 1, G)
    @test solved.status === :converged && solved.residual <= 100 * ε(T)
    @test relativeError(Array(Z), Array(ZWhole)) <= 100 * ε(T)
    @test Array(G) == G₀
    normA = normBound(quadratic(whole, 1))
    for (method, before) in ((DirectEigen(T), freshEigen),
                             (InertiaCount(T), freshCount))
        kept = definiteCheck!(bordered, 1; method)
        @test all(isequal(getfield(kept, name), getfield(before, name))
                  for name in fieldnames(EigenResult) if name !== :w)
        before.w === nothing ||
            @test isequal(Array(wallDirection(bordered, 1)), freshWall)
        reference = definiteCheck!(whole, 1; method)
        @test kept.status === reference.status
        @test definiteness(bordered, 1) === definiteness(whole, 1) ===
              :verified
        kept.λ === nothing ||
            @test within(kept.λ, reference.λ; atol = 1e3 * ε(T) * normA)
    end
    @test within(certificates(bordered, 1).dual,
                 certificates(whole, 1).dual; rtol = 100 * ε(T))
    # Small multipliers: not concave, by the same counts.
    for L in (bordered, whole)
        setMultipliers!(L, 1, [fill(0.01, 4); zeros(4)])
        assemble!(L, 1)
    end
    counts = [first(solve!(L, 1)).negativeCount for L in (bordered, whole)]
    @test counts[1] == counts[2] > 0
    @test definiteness(bordered, 1) === definiteness(whole, 1) === :violated
end

@testset "evaluation slots and stages: stale use throws, \
          labels reset, accept! moves an index" begin
    rng = Xoshiro(313)
    n = 6
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, Float64, s, floor(sum(s) / 2) + 1;
                                   l = 2.0, u = 4.0)
    L = Lagrangian(objective, families;
                   multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                   evalSlots = 3, wallCapacity = 2)
    @test occursin("Lagrangian{Float64}(n = 6, 6 families, 3 evaluation " *
                   "slots, 1 workspace, 0 of 2 wall sources",
                   sprint(show, L))
    @test labels(L) ==
          repeat([:equality, :inequality, :inequality, :inequality, :inequality,
                  :inequality], 2)
    # Every operation that needs a later stage throws.
    stale(f) = try f(); false catch err; err isa StaleEvalSlotError end
    @test stale(() -> solve!(L, 1)) && stale(() -> definiteCheck!(L, 1))
    assemble!(L, 1)
    @test stale(() -> certificates(L, 1)) &&
          stale(() -> gradient!(zeros(12), L, 1))
    # Argument errors come before the stage's (developer notes §10).
    @test_throws ArgumentError certificates(L, 1; refineRounds = -1)
    @test stale(() -> errors!(zeros(n, 1), L, 1, 1)) &&
          stale(() -> hessian!(zeros(12, 12), L, 1))
    @test stale(() -> hessianTimes!(zeros(12), L, 1, zeros(12)))
    @test occursin("needs evaluation slot 1 to be solved",
                   sprint(showerror,
                          StaleEvalSlotError(1, :assembled, :solved,
                                             "certificates")))
    solve!(L, 1)
    definiteCheck!(L, 1)
    @test definiteness(L, 1) === :verified && certificates(L, 1).certified
    # The wall sources: a new one sends the solved evaluation slot back to
    # :assembled, no label moves.
    addWallSource!(L, randn(rng, n); μ = 0.5)
    @test L.evalSlots[1].stage === :assembled &&
          definiteness(L, 1) === :verified &&
          stale(() -> certificates(L, 1))
    solve!(L, 1)
    setWallMagnitudes!(L, [0.25])
    removeWallSource!(L, 1)
    @test L.evalSlots[1].stage === :solved && definiteness(L, 1) === :verified
    # Every change to the multipliers, a representative or a compressed
    # constraint resets the label (and drops the wall direction) and the stage.
    for change! in
        (() -> setMultipliers!(L, 1, multipliers(L, 1) .* [1.01; ones(11)]),
         () -> updateRepresentative!(L, 2, rand(rng, n)),
         () -> compress!(L; families = [3]))
        assemble!(L, 1); solve!(L, 1); definiteCheck!(L, 1)
        @test definiteness(L, 1) !== :unverified &&
              wallDirection(L, 1) !== nothing
        change!()
        @test definiteness(L, 1) === :unverified &&
              wallDirection(L, 1) === nothing &&
              L.evalSlots[1].stage === :multipliers
    end
    # accept! changes only the index: nothing is copied.
    setMultipliers!(L, 2, multipliers(L, 1) .* [1.1; ones(11)])
    assemble!(L, 2)
    solve!(L, 2)
    x₂, before = moments(L, 2)[1], copy(moments(L, 2)[1])
    accept!(L, 2)
    @test currentEvalSlot(L) == 2 &&
          moments(L, 2)[1] === x₂ &&
          moments(L, 2)[1] == before
    @test_throws BoundsError accept!(L, 4)
    # Shared-state operations copy the current evaluation slot's multipliers
    # into the others.
    compress!(L; families = [4])
    @test multipliers(L, 1) == multipliers(L, 2) == multipliers(L, 3)
    # Checks.
    @test_throws DimensionMismatch setMultipliers!(L, 1, ones(5))
    @test_throws ArgumentError setMultipliers!(L, 1, fill(NaN, 12))
    @test_throws ArgumentError solve!(L, 1; workspace = 2)
    @test_throws DimensionMismatch Lagrangian(objective, families;
                                              multipliers = [1.0])
    @test_throws ArgumentError Lagrangian(objective, families;
                                          multipliers = ones(6), evalSlots = 0)
    @test_throws ArgumentError Lagrangian(objective, [objective];
                                          multipliers = [1.0])
    @test_throws ArgumentError Lagrangian(objective,
                                          [ProductFamily(ones(ComplexF64, n),
                                                         zeros(n), ones(n),
                                                         -1.0;
                                                         label = :inequality)];
                                          multipliers = [1.0])
    @test_throws DimensionMismatch Lagrangian(objective,
                                              [binaryFamily(Float64, n + 1)];
                                              multipliers = [1.0])
end

DEBUGGING &&
@testset "a solve sees negative directions, and never verifies" begin
    # Beyond the wall: the direct solve's count at zero, and conjugate
    # gradients' negative curvature, mark the evaluation slot violated; inside,
    # a solve leaves it unverified.
    n = 2
    for (r, expected) in
        (([-80.0, 8.0], :unverified), ([-200.0, 8.0], :violated))
        for method in (DirectSolve(statusCounts = false), DirectSolve(),
                       ConjugateGradient(; preconditioner = :none))
            L = Lagrangian(subsetSumObjective(Float64, [10.0, 1.0], 5.0),
                           [binaryFamily(Float64, n; weights = r)];
                           multipliers = [1.0], evalSlots = 1,
                           solveMethod = method)
            assemble!(L, 1)
            stationary, fields = solve!(L, 1)
            @test fields === nothing
            if method isa ConjugateGradient && expected === :violated
                @test stationary.status === :negativeCurvature &&
                      wallDirection(L, 1) !== nothing
            end
            @test definiteness(L, 1) === (
                method isa ConjugateGradient &&
                stationary.status !== :negativeCurvature ? :unverified :
                expected)
        end
    end
end

@testset "evaluation slots in tasks, each with its \
          workspace: the sequential results bit for bit" begin
    rng = Xoshiro(314)
    # large enough to be worth threads, small to test
    n = 1200
    s = Float64.(rand(rng, 1:2^20, n))
    objective, families = levelOne(rng, Float64, s, floor(sum(s) / 2) + 1;
                                   l = n / 3, u = 2n / 3)
    function run!(L, evalSlot, workspace)
        assemble!(L, evalSlot)
        solve!(L, evalSlot; workspace)
        check = definiteCheck!(L, evalSlot; workspace)
        return (certificates(L, evalSlot; workspace),
                gradient!(zeros(12), L, evalSlot; workspace),
                hessian!(zeros(12, 12), L, evalSlot; workspace),
                hessianTimes!(zeros(12), L, evalSlot, collect(1.0:12);
                              workspace), Array(moments(L, evalSlot)[1]),
                Array(moments(L, evalSlot)[2]), check.λ)
    end
    for (evalSlots, workspaces) in ((3, 1), (2, 4), (4, 4))
        L = Lagrangian(objective, families;
                       multipliers = [3.0, 0.002, 0.001, 0.003, 0.001, 1e-5],
                       evalSlots, workspaces, wallCapacity = 2)
        compress!(L; families = [2, 5])
        addWallSource!(L, randn(rng, n); μ = 0.1)
        addWallSource!(L, randn(rng, n); μ = 0.05)
        points = [multipliers(L, 1) .*
                  (1 .+ 0.01 .* (k - 1) .* [ones(6); zeros(6)])
                  for k in 1:evalSlots]
        foreach(k -> setMultipliers!(L, k, points[k]), 1:evalSlots)
        sequential = [run!(L, k, 1) for k in 1:evalSlots]
        foreach(k -> setMultipliers!(L, k, points[k]), 1:evalSlots)
        # Concurrent tasks, evaluation slot k in workspace W + 1 − k: any
        # workspace serves any evaluation slot, and the numbers do not depend on
        # which.
        concurrent = workspaces >= evalSlots ?
                     fetch.([Threads.@spawn run!(L, k, workspaces + 1 - k)
                             for k in 1:evalSlots]) :
                     # one workspace: in turn
                     [run!(L, k, 1) for k in 1:evalSlots]
        for (a, b) in zip(sequential, concurrent)
            @test all(fieldnames(DualCertificates)) do name
                x, y = getfield(a[1], name), getfield(b[1], name)
                name in (:stationary, :fields, :refinement, :definiteCheck) ||
                    isequal(x, y)
            end
            @test all(isequal(a[i], b[i]) for i in 2:7)
        end
    end
end

# =============================================================================
# Walls
# =============================================================================

DEBUGGING &&
@testset "walls: magnitudes without a solve, removal keeps the \
          rest ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(315)
    n = 7
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    build(μ, sources) = (L = Lagrangian(B.to(objective), families;
                                        multipliers = [3.0, 0.02, 0.01, 0.03,
                                                       0.01, 0.001],
                                        evalSlots = 1, wallCapacity = 3);
                         foreach(((w, m),) -> addWallSource!(L, B.to(w); μ = m),
                                 zip(sources, μ)); L)
    sources = [rnd(rng, T, n) for _ in 1:3]
    L = build([0.3, 0.2, 0.1], sources)
    c = solved!(L, 1)
    # (a copy: removal shifts the storage)
    Ŵ, μ = Array(wallSources(L)[1]), wallSources(L)[2]
    @test μ == [0.3, 0.2, 0.1] && all(k -> norm(Ŵ[:, k]) ≈ 1, 1:3)
    # New magnitudes: R and the pairings follow without a solve.
    setWallMagnitudes!(L, [0.05, 0.4, 0.2])
    fresh = solved!(build([0.05, 0.4, 0.2], sources), 1)
    after = certificates(L, 1)
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        @test within(getfield(after, name), getfield(fresh, name)) rtol =
            1e3 * eps(real(T)) atol = 1e3 * eps(real(T))
    end
    @test after.defect <=
          1e3 *
          eps(real(T)) *
          (abs(after.rawDual) + abs(after.shor) + after.energy)
    # Removing a source keeps the other columns exactly.
    Ŷ = Array(moments(L, 1)[2])
    removeWallSource!(L, 2)
    @test Array(moments(L, 1)[2]) == Ŷ[:, [1, 3]] &&
          wallSources(L)[2] == [0.05, 0.2]
    @test Array(wallSources(L)[1]) == Ŵ[:, [1, 3]]
    remaining = solved!(build([0.05, 0.2], sources[[1, 3]]), 1)
    @test within(certificates(L, 1).penalizedDual,
                 remaining.penalizedDual) rtol = 1e3 * eps(real(T))
    # Checks: the capacity, a zero direction, magnitudes.
    addWallSource!(L, B.to(rnd(rng, T, n)))                # the third of three
    @test_throws ArgumentError addWallSource!(L, B.to(rnd(rng, T, n)))
    L = build(Float64[], [])
    @test_throws ArgumentError addWallSource!(L, B.to(zeros(T, n)))
    @test_throws ArgumentError addWallSource!(L, B.to(rnd(rng, T, n)); μ = -1)
    @test_throws DimensionMismatch setWallMagnitudes!(L, [1.0])
    @test_throws BoundsError removeWallSource!(L, 1)
end

DEBUGGING &&
@testset "embedding: a Lagrangian in a larger layout, as when \
          new moments enter ($(B.name), $T)" for B in BACKENDS,
                                                 T in B.eltypes
    # Level one with folds, an updated representative, distinct multipliers in
    # three evaluation slots and three wall sources, embedded with an auxiliary
    # block placed first and a decoupled family on it, −|x_aux|² at λ = 1.
    rng = Xoshiro(360)
    n, RealT = 7, real(T)
    s = Float64.(rand(rng, 1:30, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    F = length(families)
    L = Lagrangian(B.to(objective), families;
                   multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                   evalSlots = 3, wallCapacity = 3)
    foreach(μ -> addWallSource!(L, B.to(rnd(rng, T, n)); μ), (0.3, 0.2, 0.1))
    compress!(L; families = [2, 5])
    updateRepresentative!(L, 1, rand(rng, n) .+ 0.5)
    for k in 1:3
        setMultipliers!(L, k,
                        multipliers(L, k) .*
                        (1 .+ 0.1 .* k .* [ones(F); zeros(F)]))
    end
    accept!(L, 2)
    aux = DiagonalFamily(zeros(RealT, 3), zeros(T, 3), ones(RealT, 3);
                         label = :equality, into = [1])
    E = embed(L, [3, n], [2]; families = [aux], multipliers = [1.0],
              evalSlots = [3, 2, 2], wallSources = [3, 1],
              solveMethod = DirectSolve(T; statusCounts = true),
              eigenMethod = InertiaCount(T), workspaces = 2)

    # What was carried, and what was asked for.
    @test length(E.evalSlots) == 3 &&
          currentEvalSlot(E) == 2 &&
          length(E.workspaces) == 2
    @test E.solveMethod isa DirectSolve &&
          E.eigenMethod isa InertiaCount &&
          size(E.Ŵ, 2) == 3
    for (j, k) in enumerate([3, 2, 2])
        m = multipliers(L, k)
        @test multipliers(E, j) == [m[1:F]; 1; m[F+1:2F]; 0] &&
              definiteness(E, j) === :unverified
    end
    @test E.folded == [L.folded; false] &&
          [f.into for f in E.families[1:F]] == [[2] for _ in 1:F]
    for f in 1:F
        R, RL = E.representatives[f], L.representatives[f]
        @test R.c == RL.c && (R.b === nothing || Array(R.b) == Array(RL.b))
        L.folded[f] && @test E.compressed[f].c == L.compressed[f].c
    end
    (Ŵ, μ), (ŴL, μL) = wallSources(E), wallSources(L)
    @test μ == μL[[3, 1]] &&
          Array(Ŵ)[4:end, :] == Array(ŴL)[:, [3, 1]] &&
          all(iszero, Array(Ŵ)[1:3, :])

    # The auxiliary block is decoupled (its stationary point and fields are
    # zero there), so every certificate is that of the original with the same
    # wall sources (it keeps sources 1 and 3; their order does not matter).
    removeWallSource!(L, 2)
    for (j, k) in enumerate([3, 2, 2])
        embedded, original = solved!(E, j), solved!(L, k)
        for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                     :pointErrors)
            @test within(getfield(embedded, name), getfield(original, name);
                         rtol = tolerance(T),
                         atol = tolerance(T) *
                                (abs(original.rawDual) + abs(original.shor)))
        end
    end

    # The checks.
    # block 1 has 3 coordinates, not n
    @test_throws DimensionMismatch embed(L, [3, n], [1])
    # no λ for the new family
    @test_throws DimensionMismatch embed(L, [3, n], [2]; families = [aux])
    @test_throws DimensionMismatch embed(L, [3, n], [2];
                                         objective = Quadratic{T}(n + 3; c = 1))
    @test_throws BoundsError embed(L, [3, n], [2]; evalSlots = [4])
    @test_throws BoundsError embed(L, [3, n], [2]; wallSources = [4])
    @test_throws ArgumentError embed(L, [3, n], [2]; wallCapacity = 1)
end

DEBUGGING &&
@testset "embedding into the objective's element type and device \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # A Lagrangian on the host, embedded with an objective in single
    # precision on B's device: everything carried (the further instances'
    # representatives, the stores, the wall directions) is converted and
    # moved, as the constructor converts and moves the families. Until
    # 2026-12-12 the stores and instances kept L's type and device.
    rng = Xoshiro(361)
    n, S = 7, T <: Complex ? ComplexF32 : Float32
    s = Float64.(rand(rng, 1:30, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    F = length(families)
    L = Lagrangian(objective, families;
                   multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                   instances = 2, wallCapacity = 2)
    foreach(μ -> addWallSource!(L, rnd(rng, T, n); μ), (0.3, 0.2))
    compress!(L; families = [2, 5])
    updateRepresentative!(L, 1, rand(rng, n) .+ 0.5; instance = 2)
    lifted = B.to(Quadratics._asEltype(S, embed(L.objective, [3, n], [2])))
    # −|x_aux|² on the new block, which the objective leaves empty.
    aux = DiagonalFamily(zeros(real(T), 3), zeros(T, 3), ones(real(T), 3);
                         label = :equality, into = [1])
    E = embed(L, [3, n], [2]; objective = lifted, families = [aux],
              multipliers = [1.0])
    onDevice(a) = B.name == "CPU" || a isa B.array
    @test eltype(E.objective) == S
    for R in E.representatives
        @test eltype(R) == S && onDevice(Quadratics._deviceArray(R))
    end
    stores = [Q for Q in E.compressed if Q !== nothing]
    @test length(stores) == 6 && count(E.folded) == 2   # aux's store too
    for Q in stores
        @test eltype(Q) == S && onDevice(Quadratics._deviceArray(Q))
    end
    (Ŵ, μ), (ŴL, μL) = wallSources(E), wallSources(L)
    @test eltype(Ŵ) == S && onDevice(Ŵ) && μ == Float32.(μL)
    @test Array(Ŵ)[4:end, :] == S.(Array(ŴL)) && all(iszero, Array(Ŵ)[1:3, :])
    # The embedded Lagrangian evaluates its slot as the original does, to
    # single precision on the scale of the dual's terms.
    embedded, original = solved!(E, 1), solved!(L, 1)
    @test abs(embedded.rawDual - original.rawDual) <=
          1e3 * eps(Float32) * original.dualScale
end

# =============================================================================
# Instances: several representatives of a family, one compressed constraint
# =============================================================================

# The dense Q̂ of a quadratic, from its parts (denseHomogeneous).
denseForm(q) = denseHomogeneous(q)[1]

DEBUGGING &&
@testset "instances: the layout, and one term per family in a slot \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(380)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    m, n = 3, 7
    L, S, r = instancePair(rng, T, B.to, m; evalSlots = 2, wallCapacity = 2)
    F, M = 6, 5m + 1
    # The layout: λ family by family and instance by instance, then ν.
    @test L.instances == [3, 3, 3, 3, 3, 1] && length(L.representatives) == M
    @test length(multipliers(L, 1)) == M + F
    @test multiplierIndices(L, 2) == (λ = 4:6, ν = M+2:M+2) &&
          multiplierIndices(L, 6) == (λ = 16:16, ν = M+6:M+6)
    @test_throws BoundsError multiplierIndices(L, 7)
    @test multipliers(L, 1)[1:M] == multipliers(S, 1)[1:M]
    @test activeMultipliers(L) == vcat(trues(M), falses(F))
    @test labels(L) == vcat(fill(:equality, 3), fill(:inequality, 13),
                            [:equality], fill(:inequality, 5))
    @test occursin("6 families with 16 representatives", sprint(show, L))
    # Every instance's λ at once, against the families apart: the same
    # quadratic, with one term per family where the families apart have one
    # per instance (7 columns against 1 + 4m + 2).
    λ = 0.05 .+ rand(rng, M)
    setMultipliers!(L, 1, vcat(λ, zeros(F)))
    setMultipliers!(S, 1, vcat(λ, zeros(M)))
    foreach(k -> addWallSource!(L, B.to(rnd(Xoshiro(k), T, n)); μ = 0.2), 1:2)
    foreach(k -> addWallSource!(S, B.to(rnd(Xoshiro(k), T, n)); μ = 0.2), 1:2)
    c, reference = solved!(L, 1), solved!(S, 1)
    q, apart = quadratic(L, 1), quadratic(S, 1)
    @test size(only(q.lowRank).U, 2) == 7 &&
          size(only(apart.lowRank).U, 2) == 1 + 4m + 2
    @test norm(denseForm(q) - denseForm(apart)) <=
          tol * norm(denseForm(apart))
    scale = abs(reference.rawDual) + abs(reference.shor) + reference.energy
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors, :dualScale)
        @test within(getfield(c, name), getfield(reference, name)) rtol =
            1e2 * tol atol = 1e2 * tol * scale
    end
    @test c.inCone && reference.inCone
    # The gradient and the Hessian on the λ, and the Hessian's product.
    g = gradient!(zeros(RealT, M + F), L, 1)
    gs = gradient!(zeros(RealT, 2M), S, 1)
    @test g[1:M] ≈ gs[1:M] rtol = 1e2 * tol atol = 1e2 * tol * norm(gs)
    @test all(iszero, g[M+1:end])
    H = hessian!(zeros(RealT, M + F, M + F), L, 1)
    Hs = hessian!(zeros(RealT, 2M, 2M), S, 1)
    @test H[1:M, 1:M] ≈ Hs[1:M, 1:M] rtol = 1e4 * tol atol =
        1e4 * tol * norm(Hs)
    @test all(iszero, H[M+1:end, :]) && H == H'
    v = rnd(rng, RealT, M + F)
    Hv = hessianTimes!(zeros(RealT, M + F), L, 1, v)
    @test Hv ≈ H * vcat(v[1:M], zeros(F)) rtol = 1e4 * tol atol =
        1e4 * tol * norm(H) * norm(v)
    # An inequality instance's negative multiplier leaves the cone.
    outside = vcat(λ, zeros(F))
    outside[5] = -0.01
    setMultipliers!(L, 2, outside)
    @test !solved!(L, 2).inCone
end

DEBUGGING &&
@testset "instances: folds into the family's one compressed constraint \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(381)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    m, n = 3, 7
    L, S, r = instancePair(rng, T, B.to, m; evalSlots = 2, wallCapacity = 1)
    F, M = 6, 5m + 1
    w = B.to(rnd(rng, T, n))
    addWallSource!(L, w; μ = 0.25)
    addWallSource!(S, w; μ = 0.25)
    λ = 0.05 .+ rand(rng, M)
    setMultipliers!(L, 1, vcat(λ, zeros(F)))
    setMultipliers!(S, 1, vcat(λ, zeros(M)))
    before = solved!(L, 1)
    x = Array(moments(L, 1)[1])
    value(Lx) = (assemble!(Lx, 1);
                 evaluate(adapt(Array, quadratic(Lx, 1)), x))
    reference = value(L)
    scale = before.dualScale
    parts = [denseForm(R) for R in L.representatives]
    others = [denseForm(L.compressed[f]) for f in (1, 3, 4, 5)]

    # Two instances of family 2 and one of family 4 fold; the rest keep
    # their multipliers, and no other family's compressed constraint moves.
    compress!(L; instances = [2 => 1, 2 => 3, 4 => 2])
    j = [4, 6, 11]
    after = multipliers(L, 1)
    @test after[j] == zeros(3) && after[M .+ [2, 4]] == [1, 1]
    @test after[setdiff(1:M, j)] == RealT.(λ[setdiff(1:M, j)])
    @test after[M .+ [1, 3, 5, 6]] == zeros(4)
    @test activeMultipliers(L) ==
          vcat(trues(M), [false, true, false, true, false, false])
    @test multipliers(L, 2) == after
    @test all(slot -> slot.stage === :multipliers &&
                      slot.definiteness === :unverified, L.evalSlots)
    @test denseForm(L.compressed[2]) ≈
          λ[4] .* parts[4] .+ λ[6] .* parts[6] rtol = tol
    @test denseForm(L.compressed[4]) ≈ λ[11] .* parts[11] rtol = tol
    @test [denseForm(L.compressed[f]) for f in (1, 3, 4, 5)][[1, 2, 4]] ==
          others[[1, 2, 4]]
    @test abs(value(L) - reference) <= tol * scale
    folded = solved!(L, 1)
    @test abs(folded.penalizedDual - before.penalizedDual) <= 1e2 * tol * scale

    # The families apart fold each into a compressed constraint of its own;
    # the one compressed constraint is their sum, so the two duals agree
    # wherever the reference's ν of a family's instances are equal: with J
    # copying ν_f to them, D̆(m) = D̆ₛ(Jm), so g = Jᵀgₛ and H = JᵀHₛJ.
    compress!(S; families = j)
    J = zeros(RealT, 2M, M + F)
    foreach(i -> J[i, i] = 1, 1:M)
    J[M + 4, M + 2] = J[M + 6, M + 2] = J[M + 11, M + 4] = 1
    point = multipliers(L, 1)
    point[1:M] .= 0.05 .+ rand(rng, M)
    point[M .+ [2, 4]] .= [0.7, 1.3]
    setMultipliers!(L, 1, point)
    setMultipliers!(S, 1, J * point)
    c, cs = solved!(L, 1), solved!(S, 1)
    @test norm(denseForm(quadratic(L, 1)) - denseForm(quadratic(S, 1))) <=
          tol * norm(denseForm(quadratic(S, 1)))
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        @test within(getfield(c, name),
                     getfield(cs, name)) rtol = 1e2 * tol atol =
            1e2 * tol * cs.dualScale
    end
    g = gradient!(zeros(RealT, M + F), L, 1)
    gs = gradient!(zeros(RealT, 2M), S, 1)
    @test g ≈ J' * gs rtol = 1e2 * tol atol = 1e2 * tol * norm(gs)
    H = hessian!(zeros(RealT, M + F, M + F), L, 1)
    Hs = hessian!(zeros(RealT, 2M, 2M), S, 1)
    @test H ≈ J' * Hs * J rtol = 1e4 * tol atol = 1e4 * tol * norm(Hs)
    v = rnd(rng, RealT, M + F)
    active = activeMultipliers(L)
    @test hessianTimes!(zeros(RealT, M + F), L, 1, v) ≈
          H * ifelse.(active, v, zero(RealT)) rtol = 1e4 * tol atol =
        1e4 * tol * norm(H) * norm(v)

    # A second round, the way a dual program rolls: the folded instance is
    # written again and folded again later, at ν ≠ 1, into what the family
    # has stored: Q ← νQ + λR, densely.
    updateRepresentative!(L, 2, 0.25 .+ rand(rng, n); instance = 1)
    stored = denseForm(L.compressed[2])
    again = denseForm(L.representatives[4])
    point = multipliers(L, 1)
    point[4], point[M + 2] = 0.35, 0.6
    setMultipliers!(L, 1, point)
    reference = value(L)
    compress!(L; instances = [2 => 1])
    @test denseForm(L.compressed[2]) ≈ 0.6 .* stored .+ 0.35 .* again rtol =
        tol
    @test multipliers(L, 1)[[4, M + 2]] == [0, 1]
    @test abs(value(L) - reference) <= tol * scale
    # A zero λ folds nothing in, and still takes ν into Q.
    stored = denseForm(L.compressed[2])
    point = multipliers(L, 1)
    point[M + 2] = 0.5
    setMultipliers!(L, 1, point)
    compress!(L; instances = [2 => 1])
    @test denseForm(L.compressed[2]) ≈ 0.5 .* stored rtol = tol
    @test multipliers(L, 1)[M + 2] == 1
    # Every instance of every family, the default; an inactive family with
    # zero multipliers is skipped, and a scalar constraint always.
    point = multipliers(L, 1)
    point[13:15] .= 0
    setMultipliers!(L, 1, point)
    reference = value(L)
    compress!(L)
    final = multipliers(L, 1)
    @test all(iszero, final[1:15]) && final[16] == RealT(point[16])
    @test final[M+1:end] == [1, 1, 1, 1, 0, 0]
    @test abs(value(L) - reference) <= tol * scale
end

DEBUGGING &&
@testset "instances: derivatives against central differences \
          (Double64)" begin
    rng = Xoshiro(382)
    T = Double64
    m, n = 2, 6
    L, _, _ = instancePair(rng, T, identity, m; n, evalSlots = 3,
                           wallCapacity = 2)
    F, M = 6, 5m + 1
    point = vcat(T.(0.05 .+ rand(rng, M)), zeros(T, F))
    setMultipliers!(L, 1, point)
    compress!(L; instances = [1 => 2, 3 => 1])
    point = multipliers(L, 1)
    point[[2, 5]] .= T[0.3, 0.15]
    point[M .+ [1, 3]] .= T[0.8, 1.1]
    setMultipliers!(L, 1, point)
    addWallSource!(L, rnd(rng, T, n); μ = T(0.2))
    addWallSource!(L, rnd(rng, T, n); μ = T(0.1))
    c = solved!(L, 1)
    @test definiteCheck!(L, 1).status === :converged &&
          definiteness(L, 1) === :verified
    g = gradient!(zeros(T, M + F), L, 1)
    H = hessian!(zeros(T, M + F, M + F), L, 1)
    D̆(mm) = (setMultipliers!(L, 2, mm); solved!(L, 2).penalizedDual)
    gradientAt(mm) = (setMultipliers!(L, 3, mm); solved!(L, 3);
                      gradient!(zeros(T, M + F), L, 3))
    h, tolerance = T(1e-12), T(1e-16)
    active = findall(activeMultipliers(L))
    @test active == vcat(1:M, M .+ [1, 3])
    for i in active
        e = zeros(T, M + F)
        e[i] = h
        @test abs(g[i] - (D̆(point + e) - D̆(point - e)) / 2h) <=
              tolerance * max(1, abs(g[i]))
        Hcolumn = (gradientAt(point + e) - gradientAt(point - e)) / 2h
        @test maximum(abs, H[:, i] - Hcolumn) <=
              tolerance * max(1, maximum(abs, H[:, i]))
    end
    inactive = setdiff(1:M+F, active)
    @test all(iszero, g[inactive]) && all(iszero, H[inactive, :])
    @test within(c.gap, sum(point .* g)) rtol = 1e-25
end

DEBUGGING &&
@testset "instances: inactive until written, embedding, and checks" begin
    rng = Xoshiro(383)
    n = 7
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, Float64, s, floor(sum(s) / 2) + 1;
                                   l = 2.0, u = 5.0)
    λ = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001]
    # One instance is the layout λ₁, …, λ_F, ν₁, …, ν_F, to the last bit.
    one = Lagrangian(objective, families; multipliers = λ, evalSlots = 1)
    L = Lagrangian(objective, families; multipliers = λ,
                   instances = [2, 3, 1, 1, 2, 1], evalSlots = 2,
                   wallCapacity = 1)
    M, F = 10, 6
    @test one.instances == ones(Int, 6) &&
          multipliers(one, 1) == vcat(λ, zeros(6))
    @test L.offsets == [0, 2, 5, 6, 7, 9]
    @test multipliers(L, 1) ==
          [3.0, 0, 0.02, 0, 0, 0.01, 0.03, 0.01, 0, 0.001, 0, 0, 0, 0, 0, 0]
    # The instances beyond the first are copies, inactive until written: the
    # dual, to the last bit, is the one-instance Lagrangian's.
    @test activeMultipliers(L)[1:M] ==
          Bool[1, 0, 1, 0, 0, 1, 1, 1, 0, 1]
    @test solved!(L, 1).rawDual == solved!(one, 1).rawDual
    g = gradient!(zeros(M + F), L, 1)
    @test all(iszero, g[[2, 4, 5, 9]]) && all(!iszero, g[[1, 3, 6, 7, 8, 10]])
    H = hessian!(zeros(M + F, M + F), L, 1)
    @test all(iszero, H[[2, 4, 5, 9], :])
    nonzero = multipliers(L, 1)
    nonzero[4] = 0.1
    @test_throws ArgumentError setMultipliers!(L, 1, nonzero)
    @test_throws DimensionMismatch setMultipliers!(L, 1, zeros(2F))
    updateRepresentative!(L, 2, rand(rng, n); instance = 2)
    @test activeMultipliers(L)[4] && !activeMultipliers(L)[5]
    setMultipliers!(L, 1, nonzero)
    @test multipliers(L, 1)[4] == 0.1
    @test_throws ArgumentError updateRepresentative!(L, 2, rand(rng, n);
                                                     instance = 4)
    @test_throws ArgumentError updateRepresentative!(L, 6, rand(rng, n);
                                                     instance = 2)
    @test_throws BoundsError updateRepresentative!(L, 7, rand(rng, n))
    # The options, checked.
    @test_throws ArgumentError Lagrangian(objective, families;
                                          multipliers = λ, instances = 0)
    @test_throws ArgumentError Lagrangian(objective, families;
                                          multipliers = λ,
                                          instances = [1, 1, 1, 1, 1, 2])
    @test_throws ArgumentError Lagrangian(objective, families;
                                          multipliers = λ,
                                          instances = [1, 0, 1, 1, 1, 1])
    @test_throws DimensionMismatch Lagrangian(objective, families;
                                              multipliers = λ,
                                              instances = [1, 1])
    @test_throws ArgumentError compress!(L; families = [1],
                                         instances = [1 => 1])
    @test_throws ArgumentError compress!(L; instances = [2 => 1, 2 => 1])
    @test_throws ArgumentError compress!(L; instances = [2 => 4])
    @test_throws BoundsError compress!(L; instances = [7 => 1])
    @test_throws BoundsError compress!(L; families = [7])

    # Embedding carries the instances: their representatives, which are
    # written, the fold, and the multipliers, the new families' λ at their
    # places.
    compress!(L; instances = [2 => [1, 2]])
    addWallSource!(L, randn(rng, n); μ = 0.2)
    aux = DiagonalFamily(zeros(3), zeros(3), ones(3); label = :equality,
                         into = [1])
    E = embed(L, [3, n], [2]; families = [aux, aux],
              multipliers = [1.0, 2.0], instances = [2, 1])
    @test E.instances == [2, 3, 1, 1, 2, 1, 2, 1] &&
          E.offsets == [0, 2, 5, 6, 7, 9, 10, 12]
    m = multipliers(L, 1)
    @test multipliers(E, 1) ==
          vcat(m[1:M], [1.0, 0, 2.0], m[M+1:end], [0, 0])
    @test E.written == vcat(L.written, [true, false, true]) &&
          E.folded == vcat(L.folded, [false, false])
    @test all(j -> denseForm(E.representatives[j]) ==
                   denseForm(L.representatives[j]), 1:M)
    @test denseForm(E.compressed[2]) == denseForm(L.compressed[2])
    embedded, original = solved!(E, 1), solved!(L, 1)
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        @test getfield(embedded, name) ≈ getfield(original, name) rtol =
            1e-12 atol = 1e-12 * (abs(original.rawDual) + abs(original.shor))
    end
    @test_throws ArgumentError embed(L, [3, n], [2]; families = [aux],
                                     multipliers = [1.0], instances = 0)
end

DEBUGGING &&
@testset "stores: one per instance is the families apart, through the \
          identity ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # m instances and m stores, instance i folding into store i, are the
    # families apart of instancePair, each with its own compressed
    # constraint, in the same layout: λ and ν alike, the identity between
    # them. One term per family in a slot all the same.
    rng = Xoshiro(384)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    m, n = 3, 7
    L, S, _ = instancePair(rng, T, B.to, m; stores = m, evalSlots = 2,
                           wallCapacity = 2)
    F, M = 6, 5m + 1
    @test L.stores == [3, 3, 3, 3, 3, 1] && length(L.compressed) == M
    @test multiplierIndices(L, 2) == (λ = 4:6, ν = M+4:M+6) &&
          multiplierIndices(L, 6) == (λ = 16:16, ν = M+16:M+16)
    @test labels(L) == labels(S) && length(multipliers(L, 1)) == 2M
    @test occursin("with 16 representatives and 16 compressed constraints",
                   sprint(show, L))
    λ = 0.05 .+ rand(rng, M)
    setMultipliers!(L, 1, vcat(λ, zeros(M)))
    setMultipliers!(S, 1, vcat(λ, zeros(M)))
    compress!(L)
    compress!(S)
    @test activeMultipliers(L) == activeMultipliers(S) ==
          vcat(trues(M), trues(M - 1), [false])
    @test multipliers(L, 1) == multipliers(S, 1)
    point = vcat(0.05 .+ rand(rng, M), 0.5 .+ rand(rng, M - 1), [0])
    setMultipliers!(L, 1, point)
    setMultipliers!(S, 1, point)
    foreach(k -> addWallSource!(L, B.to(rnd(Xoshiro(k), T, n)); μ = 0.2), 1:2)
    foreach(k -> addWallSource!(S, B.to(rnd(Xoshiro(k), T, n)); μ = 0.2), 1:2)
    c, reference = solved!(L, 1), solved!(S, 1)
    q, apart = quadratic(L, 1), quadratic(S, 1)
    @test size(only(q.lowRank).U, 2) == 7
    @test norm(denseForm(q) - denseForm(apart)) <=
          tol * norm(denseForm(apart))
    scale = abs(reference.rawDual) + abs(reference.shor) + reference.energy
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors, :dualScale)
        @test within(getfield(c, name), getfield(reference, name)) rtol =
            1e2 * tol atol = 1e2 * tol * scale
    end
    g = gradient!(zeros(RealT, 2M), L, 1)
    gs = gradient!(zeros(RealT, 2M), S, 1)
    @test g ≈ gs rtol = 1e2 * tol atol = 1e2 * tol * norm(gs)
    H = hessian!(zeros(RealT, 2M, 2M), L, 1)
    Hs = hessian!(zeros(RealT, 2M, 2M), S, 1)
    @test H ≈ Hs rtol = 1e4 * tol atol = 1e4 * tol * norm(Hs)
    v = rnd(rng, RealT, 2M)
    @test hessianTimes!(zeros(RealT, 2M), L, 1, v) ≈
          hessianTimes!(zeros(RealT, 2M), S, 1, v) rtol = 1e4 * tol atol =
        1e4 * tol * norm(H) * norm(v)
    # The products for a dual program: the same columns and the same Q(d).
    active = count(activeMultipliers(L))
    G = Array(hessianColumns!(B.to(zeros(T, n, 3active)), L, 1))
    Gs = Array(hessianColumns!(B.to(zeros(T, n, 3active)), S, 1))
    @test G ≈ Gs rtol = tol atol = tol * norm(Gs)
    @test denseForm(directionQuadratic!(L, v)) ≈
          denseForm(directionQuadratic!(S, v)) rtol = 1e2 * tol atol =
        1e2 * tol * norm(denseForm(directionQuadratic!(S, v)))
end

DEBUGGING &&
@testset "stores: folds into the stores chosen, round-robin by default \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(385)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    m, s, n = 3, 2, 7
    L, _, _ = instancePair(rng, T, B.to, m; stores = s, evalSlots = 2,
                           wallCapacity = 1)
    F, M, N = 6, 5m + 1, 5s + 1
    # λ at o_f + i with o = 0, 3, 6, 9, 12, 15; Q_{f,j} and ν_{f,j} at
    # p_f + j and M + p_f + j with p = 0, 2, 4, 6, 8, 10.
    @test L.storeOffsets == [0, 2, 4, 6, 8, 10]
    @test multiplierIndices(L, 2) == (λ = 4:6, ν = M+3:M+4)
    @test length(multipliers(L, 1)) == M + N && length(labels(L)) == M + N
    @test activeMultipliers(L) == vcat(trues(M), falses(N))
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.25)
    λ = 0.05 .+ rand(rng, M)
    setMultipliers!(L, 1, vcat(λ, zeros(N)))
    before = solved!(L, 1)
    x = Array(moments(L, 1)[1])
    value(Lx) = (assemble!(Lx, 1);
                 evaluate(adapt(Array, quadratic(Lx, 1)), x))
    reference = value(L)
    scale = before.dualScale
    parts = [denseForm(R) for R in L.representatives]
    # Family 2's instance 1 into its store 2 and instance 3 into its default
    # store, 1; family 4's instance 2 into store 1 and instance 3 into 2.
    compress!(L; instances = [2 => (1 => 2), 2 => 3, 4 => [2 => 1, 3 => 2]])
    folded = [4, 6, 11, 12]
    after = multipliers(L, 1)
    @test after[folded] == zeros(4) && after[M .+ [3, 4, 7, 8]] == ones(4)
    @test after[setdiff(1:M, folded)] == RealT.(λ[setdiff(1:M, folded)])
    @test findall(activeMultipliers(L)[M+1:end]) == [3, 4, 7, 8]
    @test denseForm(L.compressed[4]) ≈ λ[4] .* parts[4] rtol = tol
    @test denseForm(L.compressed[3]) ≈ λ[6] .* parts[6] rtol = tol
    @test denseForm(L.compressed[7]) ≈ λ[11] .* parts[11] rtol = tol
    @test denseForm(L.compressed[8]) ≈ λ[12] .* parts[12] rtol = tol
    @test abs(value(L) - reference) <= tol * scale
    @test abs(solved!(L, 1).penalizedDual - before.penalizedDual) <=
          1e2 * tol * scale
    # A second round into a store at ν ≠ 1, Q ← νQ + λR, and the family's
    # other store kept.
    updateRepresentative!(L, 2, 0.25 .+ rand(rng, n); instance = 1)
    point = multipliers(L, 1)
    point[4], point[M + 3], point[M + 4] = 0.35, 0.9, 0.6
    setMultipliers!(L, 1, point)
    stored, other = denseForm(L.compressed[4]), denseForm(L.compressed[3])
    again = denseForm(L.representatives[4])
    reference = value(L)
    compress!(L; instances = [2 => (1 => 2)])
    @test denseForm(L.compressed[4]) ≈ 0.6 .* stored .+ 0.35 .* again rtol =
        tol
    @test denseForm(L.compressed[3]) == other
    @test multipliers(L, 1)[[4, M + 3, M + 4]] == [0, RealT(0.9), 1]
    @test abs(value(L) - reference) <= tol * scale
    # The default: instance i into store ((i − 1) mod s) + 1.
    point = multipliers(L, 1)
    point[13:15] .= RealT[0.2, 0.3, 0.4]
    setMultipliers!(L, 1, point)
    five = [denseForm(L.representatives[j]) for j in 13:15]
    reference = value(L)
    compress!(L; families = [5])
    @test denseForm(L.compressed[9]) ≈ 0.2 .* five[1] .+ 0.4 .* five[3] rtol =
        tol
    @test denseForm(L.compressed[10]) ≈ 0.3 .* five[2] rtol = tol
    @test multipliers(L, 1)[M .+ [9, 10]] == [1, 1]
    @test abs(value(L) - reference) <= tol * scale
    # Several stores active at once: the gradient's and the Hessian's
    # entries for every ν, and the Hessian's product.
    point = multipliers(L, 1)
    point[M .+ [3, 4, 7, 8, 9, 10]] .= RealT[0.9, 0.6, 1.2, 0.8, 1.1, 0.7]
    setMultipliers!(L, 1, point)
    c = solved!(L, 1)
    g = gradient!(zeros(RealT, M + N), L, 1)
    H = hessian!(zeros(RealT, M + N, M + N), L, 1)
    active = activeMultipliers(L)
    @test all(iszero, g[.!active]) && all(iszero, H[.!active, :]) && H == H'
    @test within(c.gap, sum(point .* g)) rtol = 1e2 * tol atol =
        1e2 * tol * scale
    v = rnd(rng, RealT, M + N)
    @test hessianTimes!(zeros(RealT, M + N), L, 1, v) ≈
          H * ifelse.(active, v, zero(RealT)) rtol = 1e4 * tol atol =
        1e4 * tol * norm(H) * norm(v)
    # Store 2 of family 1 is never folded into: its ν must stay zero.
    nonzero = multipliers(L, 1)
    nonzero[M + 2] = 0.1
    @test_throws ArgumentError setMultipliers!(L, 1, nonzero)
    @test_throws DimensionMismatch setMultipliers!(L, 1, zeros(M + F))
    @test_throws ArgumentError compress!(L; instances = [2 => (1 => 3)])
    @test_throws ArgumentError compress!(L;
                                         instances = [2 => [1 => 1, 1 => 2]])
    @test_throws ArgumentError compress!(L;
                                         instances = [2 => 1, 2 => (1 => 2)])
end

DEBUGGING &&
@testset "stores: derivatives against central differences \
          (Double64)" begin
    rng = Xoshiro(386)
    T = Double64
    m, s, n = 2, 2, 6
    L, _, _ = instancePair(rng, T, identity, m; n, stores = s, evalSlots = 3,
                           wallCapacity = 2)
    F, M, N = 6, 5m + 1, 5s + 1
    point = vcat(T.(0.05 .+ rand(rng, M)), zeros(T, N))
    setMultipliers!(L, 1, point)
    # Family 1's instance 2 into store 1; family 3's instance 1 into store 2
    # and instance 2 into store 1.
    compress!(L; instances = [1 => (2 => 1), 3 => [1 => 2, 2 => 1]])
    point = multipliers(L, 1)
    point[[2, 5, 6]] .= T[0.3, 0.15, 0.2]
    point[M .+ [1, 5, 6]] .= T[0.8, 1.1, 0.7]
    setMultipliers!(L, 1, point)
    addWallSource!(L, rnd(rng, T, n); μ = T(0.2))
    addWallSource!(L, rnd(rng, T, n); μ = T(0.1))
    c = solved!(L, 1)
    @test definiteCheck!(L, 1).status === :converged &&
          definiteness(L, 1) === :verified
    g = gradient!(zeros(T, M + N), L, 1)
    H = hessian!(zeros(T, M + N, M + N), L, 1)
    D̆(mm) = (setMultipliers!(L, 2, mm); solved!(L, 2).penalizedDual)
    gradientAt(mm) = (setMultipliers!(L, 3, mm); solved!(L, 3);
                      gradient!(zeros(T, M + N), L, 3))
    h, tolerance = T(1e-12), T(1e-16)
    active = findall(activeMultipliers(L))
    @test active == vcat(1:M, M .+ [1, 5, 6])
    for i in active
        e = zeros(T, M + N)
        e[i] = h
        @test abs(g[i] - (D̆(point + e) - D̆(point - e)) / 2h) <=
              tolerance * max(1, abs(g[i]))
        Hcolumn = (gradientAt(point + e) - gradientAt(point - e)) / 2h
        @test maximum(abs, H[:, i] - Hcolumn) <=
              tolerance * max(1, maximum(abs, H[:, i]))
    end
    inactive = setdiff(1:M+N, active)
    @test all(iszero, g[inactive]) && all(iszero, H[inactive, :])
    @test within(c.gap, sum(point .* g)) rtol = 1e-25
end

DEBUGGING &&
@testset "stores: inactive until folded into, embedding, and checks" begin
    rng = Xoshiro(387)
    n = 7
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, Float64, s, floor(sum(s) / 2) + 1;
                                   l = 2.0, u = 5.0)
    λ = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001]
    one = Lagrangian(objective, families; multipliers = λ, evalSlots = 1)
    L = Lagrangian(objective, families; multipliers = λ,
                   instances = [2, 3, 1, 1, 2, 1],
                   stores = [2, 1, 3, 1, 2, 1], evalSlots = 2,
                   wallCapacity = 1)
    M, N, F = 10, 10, 6
    @test L.stores == [2, 1, 3, 1, 2, 1] &&
          L.storeOffsets == [0, 2, 3, 6, 7, 9]
    @test multiplierIndices(L, 3) == (λ = 6:6, ν = M+4:M+6)
    @test multipliers(L, 1) ==
          vcat([3.0, 0, 0.02, 0, 0, 0.01, 0.03, 0.01, 0, 0.001], zeros(N))
    @test labels(L)[M+1:end] ==
          [:equality, :equality, :inequality, :inequality, :inequality,
           :inequality, :inequality, :inequality, :inequality, :inequality]
    # Stores that nothing has folded into take no part: the dual, to the
    # last bit, is the one-store Lagrangian's.
    @test solved!(L, 1).rawDual == solved!(one, 1).rawDual
    g = gradient!(zeros(M + N), L, 1)
    @test all(iszero, g[M+1:end])
    H = hessian!(zeros(M + N, M + N), L, 1)
    @test all(iszero, H[M+1:end, :])
    nonzero = multipliers(L, 1)
    nonzero[M + 2] = 0.1
    @test_throws ArgumentError setMultipliers!(L, 1, nonzero)
    # The options, checked.
    @test_throws ArgumentError Lagrangian(objective, families;
                                          multipliers = λ, stores = 0)
    @test_throws ArgumentError Lagrangian(objective, families;
                                          multipliers = λ,
                                          stores = [1, 1, 1, 1, 1, 2])
    @test_throws DimensionMismatch Lagrangian(objective, families;
                                              multipliers = λ,
                                              stores = [1, 1])
    # Family 1's instance 1 into its store 2; family 2's two instances into
    # its one store; family 3's one instance into its default store 1.
    updateRepresentative!(L, 2, rand(rng, n); instance = 2)
    compress!(L; instances = [1 => (1 => 2), 2 => [1, 2], 3 => 1])
    @test findall(activeMultipliers(L)[M+1:end]) == [2, 3, 4]
    @test multipliers(L, 1)[[1, 3, 4, 6]] == zeros(4)
    point = multipliers(L, 1)
    point[M .+ [2, 3, 4]] .= [0.5, 1.5, 0.8]
    setMultipliers!(L, 1, point)
    # Embedding carries the stores, their folds and their ν, the new
    # families' stores inactive.
    addWallSource!(L, randn(rng, n); μ = 0.2)
    aux = DiagonalFamily(zeros(3), zeros(3), ones(3); label = :equality,
                         into = [1])
    E = embed(L, [3, n], [2]; families = [aux, aux],
              multipliers = [1.0, 2.0], instances = [2, 1], stores = [1, 2])
    @test E.stores == [2, 1, 3, 1, 2, 1, 1, 2] &&
          E.storeOffsets == [0, 2, 3, 6, 7, 9, 10, 11]
    mL = multipliers(L, 1)
    @test multipliers(E, 1) ==
          vcat(mL[1:M], [1.0, 0, 2.0], mL[M+1:end], [0, 0, 0])
    @test E.folded == vcat(L.folded, [false, false, false])
    @test all(k -> L.compressed[k] === nothing ||
                   denseForm(E.compressed[k]) == denseForm(L.compressed[k]),
              1:N)
    embedded, original = solved!(E, 1), solved!(L, 1)
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        @test getfield(embedded, name) ≈ getfield(original, name) rtol =
            1e-12 atol = 1e-12 * (abs(original.rawDual) + abs(original.shor))
    end
    @test_throws ArgumentError embed(L, [3, n], [2]; families = [aux],
                                     multipliers = [1.0], stores = 0)
end

# =============================================================================
# Devices and tiers
# =============================================================================

@testset "every operation on the device and in every tier \
          ($T)" for T in (Float64, ComplexF64, Double64, BigFloat)
    # A level-one Lagrangian with walls through its whole life, on the CPU and
    # (for machine floats) on JLArrays with scalar indexing disabled: the
    # results agree, §2's identity holds, and in ComplexF64 one family is
    # complex.
    rng = Xoshiro(316)
    n = T === BigFloat ? 5 : 7
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    if T <: Complex
        families[2] = ProductFamily(rnd(rng, T, n), rnd(rng, T, n), ones(T, n),
                                    T(-2); label = :inequality,
                                    weights = rand(rng, n))
    end
    sources = [rnd(rng, T, n) for _ in 1:2]
    function life(to)
        L = Lagrangian(to(objective), families;
                       multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                       evalSlots = 2, workspaces = 2, wallCapacity = 2)
        updateRepresentative!(L, 3, rand(Xoshiro(1), n))
        compress!(L; families = [1, 3])
        setMultipliers!(L, 2,
                        multipliers(L, 1) .+
                        [0.5, 0.01, 0.005, 0.01, 0.0, 0.0, 0.1, 0, 0.2, 0, 0,
                         0])
        foreach(w -> addWallSource!(L, to(w); μ = 0.2), sources)
        c = solved!(L, 2)
        checks = [definiteCheck!(L, 2; method)
                  for method in (DirectEigen(T), InertiaCount(T))]
        g = gradient!(zeros(real(T), 12), L, 2)
        H = hessian!(zeros(real(T), 12, 12), L, 2; workspace = 2)
        Hv = hessianTimes!(zeros(real(T), 12), L, 2, collect(real(T), 1:12))
        E = errors!(to(zeros(real(T), n, 3)), L, 2, 2)
        # The pairings of a family of each built-in structure.
        P = [Array(pairings!(to(zeros(real(T), L.families[f].count, 3, 3)),
                             L, 2, f)) for f in (1, 2, 6)]
        return (; c, checks, g, H, Hv, E = Array(E), P,
                x = Array(moments(L, 2)[1]), label = definiteness(L, 2))
    end
    host = life(identity)
    RealT = real(T)
    @test host.c.status === :converged &&
          host.label === :verified &&
          host.checks[2].status === :definite
    @test host.c.defect <=
          1e3 *
          eps(RealT) *
          (abs(host.c.rawDual) +
           abs(host.c.shor) +
           abs(host.c.gap) +
           host.c.energy)
    @test host.H == host.H'
    @test host.Hv ≈
          host.H *
          ifelse.(vcat(trues(6), [true, false, true, false, false, false]),
                  collect(RealT, 1:12), zero(RealT)) rtol = 1e3 * eps(RealT)
    @test all(P -> P == permutedims(P, (1, 3, 2)), host.P) &&
          all(k -> host.P[2][:, k, k] == host.E[:, k], 1:3)
    if T in (Float64, ComplexF64)
        device = life(q -> adapt(JLArray, q))
        # On the scale of the terms: the gap and the point errors can cancel far
        # below it.
        scale = abs(host.c.rawDual) +
                abs(host.c.shor) +
                abs(host.c.gap) +
                host.c.energy
        for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                     :pointErrors)
            @test getfield(device.c, name) ≈
                  getfield(host.c, name) rtol = 1e-12 atol = 1e-12 * scale
        end
        @test device.g ≈ host.g rtol = 1e-12
        @test device.H ≈ host.H rtol = 1e-10
        @test device.Hv ≈ host.Hv rtol = 1e-10
        @test device.E ≈ host.E rtol = 1e-12
        for (Pd, Ph) in zip(device.P, host.P)
            @test Pd ≈ Ph rtol = 1e-12 atol = 1e-12 * maximum(abs, Ph)
        end
        @test device.x ≈ host.x rtol = 1e-12
        @test device.label === host.label
    end
end

@testset "evaluation slots: argument errors first, nothing stale kept" begin
    rng = Xoshiro(318)
    n = 5
    s = Float64.(rand(rng, 1:30, n))
    objective = subsetSumObjective(Float64, s, floor(sum(s) / 2) + 1)
    L = Lagrangian(objective, binaryFamily(Float64, n); multipliers = [8.0],
                   wallCapacity = 1)
    # A wrong call is reported as one whatever the slot's stage (notes §10).
    @test_throws DimensionMismatch gradient!(zeros(5), L, 1)
    @test_throws BoundsError errors!(zeros(n, 1), L, 1, 9)
    @test_throws DimensionMismatch errors!(zeros(n, 3), L, 1, 1)
    @test_throws DimensionMismatch hessian!(zeros(3, 3), L, 1)
    @test_throws ArgumentError hessian!(zeros(2, 2), L, 1; tolerance = -1)
    @test_throws DimensionMismatch hessianTimes!(zeros(2), L, 1, zeros(3))
    # New multipliers drop the slot's last check and Hessian report, which
    # belong to the old quadratic.
    solved!(L, 1)
    definiteCheck!(L, 1)
    hessian!(zeros(2, 2), L, 1)
    @test certificates(L, 1).definiteCheck !== nothing &&
          hessianReport(L, 1) !== nothing
    setMultipliers!(L, 1, [9.0, 0.0])
    @test hessianReport(L, 1) === nothing
    @test solved!(L, 1).definiteCheck === nothing
    # Without wall sources a slot reports no fields' solve.
    addWallSource!(L, randn(rng, n); μ = 0.1)
    @test solved!(L, 1).fields !== nothing
    removeWallSource!(L, 1)
    @test certificates(L, 1).fields === nothing
    # TwoPathDavidson certifies from above only: a positive λ leaves a slot
    # unverified, converged or not, while a certified lower end verifies.
    w = ones(n) / sqrt(n)
    davidson(status, bracket) = Quadratics._definitenessLabel(
        EigenResult(1.0, w, NaN, status, 1, 1, nothing, 0.0, nothing,
                    bracket), Quadratics.TwoPathDavidson())
    @test davidson(:converged, (-Inf, 1.0)) === :unverified
    @test davidson(:maxIterations, (-Inf, 1.0)) === :unverified
    @test davidson(:stagnated, (-Inf, 1.0)) === :unverified
    @test davidson(:converged, (0.5, 1.0)) === :verified
    @test davidson(:converged, (-Inf, -1.0)) === :violated
end

DEBUGGING &&
@testset "evaluation slots: without rule parts the Davidson methods start \
          from the wall direction alone ($(B.name), $T)" for B in BACKENDS,
          T in B.eltypes
    # No check of a quadratic without rule parts verifies a rule side, so
    # the slot keeps no verification's vector (developer notes §11, "The
    # verification's vector, carried to the next point"): the default start
    # of a Davidson method stays the last wall direction, bit for bit the
    # start by hand.
    rng = Xoshiro(318)
    n = 12
    objective = Quadratic{T}(n; b = rnd(rng, T, n),
                             D = real(T).(1 .+ rand(rng, n)),
                             lowRank = LowRank(rnd(rng, T, n, 2),
                                               rnd(rng, T, 2),
                                               T[1 0; 0 -1] ./ 2))
    family = DiagonalFamily(zeros(real(T), n), zeros(T, n),
                            real(T).(rand(rng, n)); label = :equality)
    L = Lagrangian(B.to(objective), [family]; multipliers = [0.5],
                   evalSlots = 1)
    tolerance = real(T) <: Union{Float32, Float64} ? 1e-10 : 1e-14
    method = Quadratics.ShiftInvertDavidson(T; tolerance)
    assemble!(L, 1)
    last = definiteCheck!(L, 1; method)
    s = L.evalSlots[1]
    @test !s.hasRuleVector && s.ruleVector === nothing
    w = copy(last.w)
    setMultipliers!(L, 1, real(T)[0.55, 0])
    assemble!(L, 1)
    @test Array(Quadratics._automaticStart(L, s, method, Workspace(),
                                           Xoshiro(0), 0.05)) ==
          reshape(Array(w), :, 1)
    auto = definiteCheck!(L, 1; method)
    λ, products, eigenvector = auto.λ, auto.products, Array(auto.w)
    byHand = definiteCheck!(L, 1; method, warmStart = w)
    @test byHand.λ == λ && byHand.products == products &&
          Array(byHand.w) == eigenvector
end
