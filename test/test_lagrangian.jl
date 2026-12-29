# Tests for the Lagrangian (src/qcqp/): constraint families, the Lagrangian
# and its evaluation slots, and embedding it into a larger layout. References:
# the underlying constraints built one by one, plain weighted sums without
# combining or merging, and central differences in Twice64 and BigFloat. The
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
# variable V = [x; y¹; …; yⁿ], n + 1 blocks of n, and the program of its
# developer notes' §6: the binary family on x, the lifted binaries
# (yⁱⱼ)² = yⁱⱼ on each yⁱ, absorption (xᵢ − 1)yⁱⱼ = 0 and the pivots
# yⁱⱼ(yⁱₖ − xₖ) = 0, the products written on yⁱ with their fixed sides on x
# and yⁱ; and the duplicates yⁱⱼ = yʲᵢ and yⁱᵢ = xᵢ, the lift's linear
# identities, as equalities that the objective is held to, one group per
# identity on its two blocks (until 2026-12-21 a family of their squares,
# `DifferenceFamily`, a structure retired then). Returns the objective on
# x, held to the identities, the families, and each family's underlying
# constraints built one by one on the whole layout (the reference).
function levelTwo(rng, T, s, v)
    n = length(s)
    RealT = real(T)
    sizes = fill(n, n + 1)
    N = sum(sizes)
    offset(k) = (k - 1) * n
    unit(k, i) = (u = zeros(T, N); u[offset(k)+i] = 1; u)
    weights(m) = RealT.(0.5 .+ rand(rng, m))
    # The duplicates: an identity on its two blocks, +1 at one end and −1
    # at the other.
    pairs = vcat([((1 + i, j), (1 + j, i)) for i in 1:n for j in i+1:n],
                 [((1, i), (1 + i, i)) for i in 1:n])
    function held(pair)
        (k₁, i₁), (k₂, i₂) = sort(collect(pair))
        column = zeros(T, 2n)
        column[i₁], column[n + i₂] = 1, -1
        return Quadratics.Equalities(column; support = [k₁, k₂])
    end
    objective = Quadratic{T}(N; blockSizes = sizes, lowRank = [
        LowRank(T.(s), T(-v); support = [1]); held.(pairs)])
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
    # (The draw of the weights of the duplicates' squares, a family here
    # until 2026-12-21: the families below keep their weights.)
    weights(length(pairs))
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
    @test c.gradient == g       # the one that the gap term was formed from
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
        c = certificates(L, 1; errorBounds = true)
        @test c.certified
        @test c.dual == c.rawDual + c.dualCorrection + c.dualRounding
        # The bounds on the fields, the gradient and R are made on request:
        # without it they are absent, and every other certificate is the
        # same.
        plain = certificates(L, 1)
        @test plain.fieldDisplacement === plain.gradientError ===
              plain.energyError === nothing
        @test all(fieldnames(DualCertificates)) do name
            name in (:fieldDisplacement, :gradientError, :energyError) ||
                isequal(getfield(plain, name), getfield(c, name))
        end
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
        r = certificates(L, 1; refine = true, errorBounds = true)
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
    # error is the rounding of the rest's terms, where the whole residual's
    # is 10⁸ times above it in Twice64's own arithmetic, which a complex
    # factor's products take. A real one's sums keep what cancels
    # (`_addTwiceTimes!`), and the whole residual is as right as the parts.
    # (So do BigFloat's sums of Twice64's products, which are exact.)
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
    T === ComplexF64 && @test plainError > 1e6 * apartError
    T === Float64 && @test plainError <= 32 * restScale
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
    above, below = Twice64(1) + Twice64(2)^-70, Twice64(1) - Twice64(2)^-70
    @test Float64(above) == 1 && up(Float64, above) == nextfloat(1.0)
    @test up(Float64, below) == 1 && up(Float64, Twice64(0.1)) == 0.1
    @test up(Float32, 1 + 2.0^-30) == nextfloat(1.0f0)
    # A BigFloat that no Twice64 holds: its nearest lies below it, and the
    # next one up (in the second word's ulp) above it, compared in BigFloat.
    b = big(1) + big(2)^-60 + big(2)^-200
    r = Twice64(1) + Twice64(2)^-60
    @test Twice64(b) == r && big(r) < b
    @test up(Twice64, b) == nextfloat(r) && big(up(Twice64, b)) >= b
    @test big(up(Twice64, b)) - b <= big(2)^-112
    @test up(BigFloat, b) == b
    @test up(Float64, Twice64(Inf)) == Inf && isnan(up(Float64, Twice64(NaN)))
end

# =============================================================================
# Derivatives and weak duality
# =============================================================================

@testset "derivatives: the gradient and the Hessian against \
          central differences ($T)" for T in (EXTENDED ? (Twice64, BigFloat) :
                                                         (Twice64,))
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
    # The Hessian as a program forms it, from its columns and their solves
    # at the slot (helpers.jl).
    H = columnsHessian(L, 1)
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
@testset "families: written blocks, construction and checks" begin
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
end

DEBUGGING &&
@testset "families: written blocks, update, combine and point errors \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(321)
    n = 3
    RealT = real(T)
    s = Float64.(rand(rng, 1:9, n))
    _, families, references = levelTwo(rng, T, s, sum(s) / 2)
    # A pivot on y¹ and one on y²: products written on a block, their fixed
    # sides on x and that block.
    for f in (n + 3, 2n + 4)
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
        # n_c = n³ + 2n² + n underlying constraints, and n(n + 1)/2
        # identities held.
        @test F == 1 + n + n + n^2 &&
              sum(f -> f.count, families) == n^3 + 2n^2 + n &&
              Quadratics.equalityCount(objective) ==
              equalitiesOf(Float64, n * (n + 1) ÷ 2)
        start = [fill(4.0, n + 1); fill(0.001, n + n^2)]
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
            # The source as the Lagrangian keeps it, its part on the
            # identities' subspace, with that part's magnitude.
            return (; c, x = Array(x), Y = wallSources(L)[2][1] .* Array(Ŷ),
                    E, label = definiteness(L, 1))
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
# The Hessian: its columns, their solves at a slot, and the kept setup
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

# The Hessian's columns of every active term (column k·m + j holds ĝ_{j,k}),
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

# The same columns from dense matrices, in BigFloat, with the magnitudes of
# each entry's terms: each active term's homogeneous matrix Q̂ⱼ from its
# stored parts (`denseHomogeneous`), placed on the Lagrangian's variable
# (`placedConstraints`), times the lifted moment [1 0; x Y], its body. No
# product of the package forms an entry: the reference of
# `hessianColumns!`.
function denseHessianColumns(L, evalSlot)
    layout, n, K = L.objective.layout, L.objective.n, length(L.μ)
    x, Ŷ = Array.(moments(L, evalSlot))
    Y = Ŷ .* transpose(wallSources(L)[2])
    W = eltype(x) <: Complex ? Complex{BigFloat} : BigFloat
    moment = [one(W) zeros(W, 1, K); W.(x) W.(Y)]
    terms = Quadratics._activeTerms(L)
    m = length(terms)
    G, scales = zeros(W, n, m * (1 + K)), zeros(BigFloat, n, m * (1 + K))
    for (j, (f, term, _)) in enumerate(terms)
        Q̂, magnitudes = only(placedConstraints([denseHomogeneous(term)],
                                               layout, L.into[f]))
        G[:, j:m:j+K*m] .= (Q̂ * moment)[2:end, :]
        scales[:, j:m:j+K*m] .= (magnitudes * abs.(moment))[2:end, :]
    end
    return G, scales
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
    # reference of the testset above, and against the dense terms' products
    # with the lifted moment in BigFloat, entry by entry on the scale of
    # each entry's terms; a choice of multipliers takes exactly their
    # columns, in its order.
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
        dense, scales = denseHessianColumns(L, 1)
        @test all(abs.(Array(G) .- dense) .<= 1e3 * eps(real(T)) .* scales)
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
    # Z = A_λ⁻¹G for the Hessian's columns: through the setup that the
    # slot's solve left with its caller, the
    # solutions of solve!(Z, q, G), which builds a setup of its own (on a
    # level-one instance of 10⁵ variables, 247 ms against 47), and those of
    # the dense system in BigFloat; the Hessian is 2 Re Σₖ GₖᴴZₖ, here
    # against the exact compression of the same columns.
    rng = Xoshiro(341)
    RealT = real(T)
    for (_, L) in hessianInstances(rng, T, B.to)
        assemble!(L, 1)
        setup = SolveSetup()
        solve!(L, 1; setup)
        n, K = L.objective.n, length(wallSources(L)[2])
        active = findall(activeMultipliers(L))
        m = length(active)
        G = hessianColumns!(B.to(zeros(T, n, m * (1 + K))), L, 1)
        given = Array(G)
        Z = B.to(zeros(T, n, m * (1 + K)))
        result = solve!(Z, L, 1, G; setup)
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
        A = exactSystem(quadratic(L, 1))[1]
        # (Beyond the working precision where that is BigFloat's: a
        # reference solved in it is off by the condition times ε.)
        exact = exactly(T) do
            exactSystem(quadratic(L, 1))[1] \ big.(given)
        end
        @test relativeError(Z, exact) <= 1e3 * eps(RealT)
        @test scaledHessianError(columnsHessian(L, 1), exactHessian(L, 1),
                                 active) <= 1e3 * eps(RealT)
        # By conjugate gradients the columns are solved to the method's
        # tolerance, and their error is within A_λ's condition number (10⁷
        # to 3·10⁸ here) times the residual that the solve certifies.
        cg = ConjugateGradient(T)
        byProducts = solve!(B.to(zeros(T, n, m * (1 + K))), L, 1, G;
                            method = cg)
        @test byProducts.status === :converged &&
              byProducts.residual <= 10 * cg.tolerance
        values = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(values[end] / values[1])
        @test relativeError(byProducts.x, exact) <=
              1e3 * condition * max(byProducts.residual, eps(RealT))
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
        @test_throws DimensionMismatch directionQuadratic!(L, d[1:end-1])
        @test_throws ArgumentError directionQuadratic!(L, fill(RealT(NaN),
                                                               length(d)))
    end
end

DEBUGGING &&
@testset "the direction quadratic leaves the objective out of its sum" begin
    # An objective stored by its eigendecomposition, an n × n factor, with
    # one diagonal family. Q(v) holds the family's parts alone: no factor
    # group (the slots' structure with the objective at weight zero kept
    # the n × n factor, its products and an n × n array per sum).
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
    v = [0.7, -1.2, 0.0]
    @test Quadratics._rank(quadratic(L, 1).lowRank) == n
    @test directionQuadratic!(L, v).lowRank === nothing
end

DEBUGGING &&
@testset "the solve's setup: the solves of the Hessian's columns and the \
          direct checks start from the setup the caller holds, bit for bit \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(330)
    RealT = real(T)
    for (name, L) in hessianInstances(rng, T, B.to)
        F, K = length(L.families), length(L.μ)
        q₁, q₂ = quadratic(L, 1), quadratic(L, 2)
        W = wallSources(L)[1]
        # The slot's solve is solve!(x, Y, q, W) bit for bit, and fills the
        # caller's setup, which serves until the slot is assembled again.
        # (On LAPACK the residual, from products with the slot's views of
        # its storage or with new arrays, agrees to rounding: one ulp apart
        # on pairs.)
        setup = SolveSetup()
        slot = L.evalSlots[1]
        served() = Quadratics._keptSetup(slot, setup)
        stationary, fields = solve!(L, 1; setup)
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
        @test setup.setup !== nothing && served() === setup.setup
        # Below _KEPT_GRAM_COLUMNS columns (or with couplings) the setup
        # keeps no Gram matrix of the slot's factor.
        @test setup.keptGram === nothing
        # The solve factored the setup's bordered matrix, and the slot's
        # solve of the Hessian's columns, from which a program forms the
        # Hessian (`columnsHessian`, helpers.jl), solves with that
        # factorization.
        kept = setup.setup.system.factorization
        factored = kept[]
        @test factored isa LUFactorization
        H₁ = columnsHessian(L, 1; setup)
        # (The draw that the Hessian's product took here until 2026-12-21:
        # the sources below stay those of before.)
        rnd(rng, RealT, 2F)
        @test kept[] === factored
        # Another slot solved in the same workspace leaves the setup alone:
        # it lives in storage of its own.
        solve!(L, 2)
        @test isequal(columnsHessian(L, 1; setup), H₁)
        # A fresh setup gives the same numbers: without the caller's, and
        # with options that partition alike but are not the solve's.
        @test isequal(columnsHessian(L, 1), H₁)
        fresh = DirectSolve(T; smallDiagonal = 1.000001 * sqrt(eps(RealT)))
        @test isequal(columnsHessian(L, 1; method = fresh, setup), H₁)
        # The direct checks on the solved slot: those of a fresh call, bit for
        # bit (the eigenvector compared through the slot's wall direction).
        for method in (InertiaCount(T), DirectEigen(T))
            kept = definiteCheck!(L, 1; method, setup)
            alone = definiteCheck(copy(q₁); method)
            @test all(isequal(getfield(kept, name), getfield(alone, name))
                      for name in fieldnames(EigenResult) if name !== :w)
            alone.w === nothing ||
                @test isequal(Array(wallDirection(L, 1)), Array(alone.w))
        end
        # The checks only read what they share with the setup: the Hessian
        # after them is the one before.
        @test isequal(columnsHessian(L, 1; setup), H₁)
        # A new wall source leaves the slot's quadratic as it is, and the
        # setup of it serves on; an assembly leaves the setup behind, and
        # every change to the slot's quadratic asks for one.
        addWallSource!(L, B.to(rnd(rng, T, L.objective.n)); μ = 0.1)
        @test slot.stage === :assembled && served() === setup.setup
        removeWallSource!(L, 3)
        solve!(L, 1; setup)
        @test served() !== nothing
        assemble!(L, 1)
        @test setup.setup !== nothing && served() === nothing
        solve!(L, 1; setup)
        @test served() !== nothing
        setMultipliers!(L, 1, multipliers(L, 1))
        @test slot.stage === :multipliers
        assemble!(L, 1)
        @test served() === nothing
        # A setup of another slot's solve serves no other slot.
        other = SolveSetup()
        solve!(L, 2; setup = other)
        solve!(L, 1; setup)
        @test Quadratics._keptSetup(slot, other) === nothing &&
              Quadratics._setupOf(slot, (nothing, other, setup)) === setup
        # Conjugate gradients keep what their solves share, which is no
        # direct solve's ("conjugate gradients' set-up kept", below).
        solve!(L, 1; method = ConjugateGradient(T), setup)
        @test served() isa Quadratics._CGKept &&
              Quadratics._slotSetup(L, slot, L.solveMethod, Workspace(),
                                    nothing, setup) !== setup.setup
    end
end

DEBUGGING &&
@testset "the kept Gram matrix: the setup of a slot's wide factor keeps it \
          while its columns stay and its norm while its cores do, bit for \
          bit ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(334)
    RealT = real(T)
    # Orthonormal columns under a diagonal core in twice their dimension, a
    # product family, whose written column moves with its multiplier and its
    # updates, and a scalar constraint, whose core moves with its own. Every
    # column is apart from the others, so that the slot's quadratic is solved
    # as it is (where they are not: test_columnBasis.jl).
    r = Quadratics._KEPT_GRAM_COLUMNS + 6
    n = 2r
    V = Matrix(qr(randn(rng, n, r)).Q)
    families = [binaryFamily(T, n),
                ProductFamily(ones(T, n), zeros(T, n), rnd(rng, T, n), T(-2);
                              label = :inequality, weights = rand(rng, n)),
                ScalarConstraint(
                    Quadratic{T}(n; lowRank = LowRank(rnd(rng, T, n), T(1)));
                    label = :inequality)]
    objective = Quadratic{T}(n; b = rnd(rng, T, n), lowRank = LowRank(
        T.(V), zeros(T, r), Matrix{T}(Diagonal(-rand(rng, r)))))
    λ = [3.0, 0.02, 0.001]
    L = Lagrangian(B.to(objective), families; multipliers = λ,
                   wallCapacity = 1)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.1)
    slot = L.evalSlots[1]
    setup = SolveSetup()
    method = DirectSolve(T; statusCounts = false)
    # Each solve is the plain solve of the slot's quadratic, and its ‖A‖
    # normBound's; returns the Gram matrix that the caller's setup keeps.
    # As in the solve's setup's testset, the residual may lie an ulp away:
    # LAPACK's, and on Julia 1.10 any, whose column sums round by where in
    # memory the errors lie (the slot's in its workspace).
    same(name, u, v) = isequal(u, v) ||
                       name === :residual && abs(u - v) <= eps(RealT)
    function solvedAsPlain(λ)
        m = multipliers(L, 1)
        m[1:3] .= λ
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        results = solve!(L, 1; setup)
        @test slot.solved === quadratic(L, 1)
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
        # The recombinations' normBound reads the kept Gram matrix too,
        # and without the setup forms the same value.
        @test isequal(setup.setup.systems.normA, normBound(q)) &&
              isequal(Quadratics._slotNormBound(L, slot, setup),
                      normBound(q)) &&
              isequal(Quadratics._slotNormBound(L, slot), normBound(q))
        return setup.keptGram
    end
    first = solvedAsPlain(λ)
    @test first !== nothing
    # The binary family's multiplier moves the diagonal alone: all is kept.
    λ[1] = 2.5
    @test solvedAsPlain(λ) === first
    # The scalar constraint's moves its core: the Gram matrix is kept, its
    # norm formed again.
    λ[3] = 0.003
    cores = solvedAsPlain(λ)
    @test cores.gram === first.gram &&
          all(isequal(Array(group.C), Array(C))
              for (group, C) in zip(quadratic(L, 1).lowRank, cores.C))
    # The product family's moves its written column, and so does an update:
    # both formed again.
    λ[2] = 0.04
    moved = solvedAsPlain(λ)
    @test moved.gram !== cores.gram
    updateRepresentative!(L, 2, B.to(rand(rng, RealT, n)))
    @test solvedAsPlain(λ).gram !== moved.gram
    # A direct check of the slot assembled anew, which the setup's solve no
    # longer serves, from the Gram matrix it keeps: that of a fresh call,
    # bit for bit.
    λ[1] = 2.75
    m = multipliers(L, 1)
    m[1:3] .= λ
    setMultipliers!(L, 1, m)
    assemble!(L, 1)
    for check in (InertiaCount(T), DirectEigen(T))
        kept = definiteCheck!(L, 1; method = check, setup)
        alone = definiteCheck(copy(quadratic(L, 1)); method = check)
        @test all(isequal(getfield(kept, name), getfield(alone, name))
                  for name in fieldnames(EigenResult) if name !== :w)
    end
    # Conjugate gradients take it too, for ‖A‖ and in their search for stiff
    # columns (the objective's last here): each solve through a setup that
    # goes from one assembly to the next is that of a call without one, bit
    # for bit, on equalities as well, whose own columns the search leaves
    # out. (Draws of their own, as below.)
    own = Xoshiro(3341)
    cg = ConjugateGradient(T)
    heavy = 10 / sqrt(sqrt(ε(T)))       # stiff in every element type
    for m in (0, 2)
        groups = LowRank[LowRank(T.(V), zeros(T, r),
                                 Matrix{T}(Diagonal(-rand(own, r)))),
                         LowRank(heavy .* rnd(own, T, n), T(heavy))]
        m > 0 && push!(groups, Quadratics.Equalities(rnd(own, T, n, m),
                                                     rnd(own, T, m)))
        λ = [3.0, 0.02, 0.001]
        P = Lagrangian(B.to(Quadratic{T}(n; b = rnd(own, T, n),
                                         lowRank = groups)), families;
                       multipliers = λ, wallCapacity = 1)
        addWallSource!(P, B.to(rnd(own, T, n)); μ = 0.1)
        kept = SolveSetup()
        function solvedAsAlone()
            μ = multipliers(P, 1)
            μ[1:3] .= λ
            setMultipliers!(P, 1, μ)
            assemble!(P, 1)
            results = solve!(P, 1; method = cg, setup = kept)
            fields = copy.(Array.(moments(P, 1)))
            alone = solve!(P, 1; method = cg)
            @test all(isequal.(fields, Array.(moments(P, 1)))) &&
                  all(a.iterations == b.iterations &&
                      a.products == b.products
                      for (a, b) in zip(results, alone))
            @test all(r.status === :converged &&
                      r.details.stiffColumns == 1 for r in results)
            @test kept.setup.gram.gram === kept.keptGram.gram
            return kept.keptGram
        end
        formed = solvedAsAlone()
        λ[1] = 2.5
        @test formed !== nothing && solvedAsAlone() === formed
        λ[3] = 0.003
        @test solvedAsAlone().gram === formed.gram
        λ[2] = 0.04
        @test solvedAsAlone().gram !== formed.gram
    end
    # The same setup given to another Lagrangian's slot, whose groups have
    # other shapes: its Gram matrix is formed anew, into new copies. (Draws
    # of its own: the instance below stays the one of before.)
    own = Xoshiro(3340)
    small = Lagrangian(B.to(Quadratic{T}(n + 3; lowRank = LowRank(
                           rnd(own, T, n + 3, r), zeros(T, r),
                           Matrix{T}(Diagonal(-rand(own, r)))))),
                       [binaryFamily(T, n + 3)]; multipliers = [3.0])
    assemble!(small, 1)
    before = setup.keptGram
    solve!(small, 1; setup)
    @test setup.keptGram !== before && setup.keptGram.U !== before.U &&
          isequal(setup.setup.systems.normA,
                  normBound(copy(quadratic(small, 1))))
    # Columns U·2ᵏ over a core C·2⁻²ᵏ, whose Gram matrix overflows, are those
    # of a quadratic within the range: they are brought to one, their Gram
    # matrix kept, and solved as any. Over a core C·2⁻ᵏ they are beyond it:
    # the slot's solve refuses and leaves no setup, and its check rescales,
    # as a fresh one does.
    k = (exponent(floatmax(RealT)) - 3) ÷ 2
    U, C = rnd(rng, T, n, r), rand(rng, r)
    atScale(l) = Lagrangian(B.to(Quadratic{T}(n; b = ones(T, n), lowRank =
                                LowRank(U .* exp2(RealT(k)), zeros(T, r),
                                        Matrix{T}(Diagonal(
                                            -exp2(RealT(-l)) .* C))))),
                            [binaryFamily(T, n)]; multipliers = [3.0])
    even, far = atScale(2k), atScale(k)
    assemble!(even, 1)
    solved, _ = solve!(even, 1; setup)
    @test solved.status !== :singular && setup.keptGram !== nothing &&
          isequal(Array(moments(even, 1)[1]),
                  Array(solve(copy(quadratic(even, 1))).x))
    assemble!(far, 1)
    @test_throws "rescale the objective" solve!(far, 1; setup)
    @test setup.setup === nothing
    kept = definiteCheck!(far, 1; setup)
    alone = definiteCheck(copy(quadratic(far, 1)))
    @test all(isequal(getfield(kept, name), getfield(alone, name))
              for name in fieldnames(EigenResult) if name !== :w)
end

@testset "the Hessian by its columns' solves at a slot, against the exact \
          compression of its columns ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # The Hessian as a program forms it (`columnsHessian`, helpers.jl): the
    # columns of `hessianColumns!`, their solves by `solve!(Z, L, k, G)`,
    # whose split keeps the products gᴴz accurate along the factored
    # directions (developer notes §10), and 2 Re Σₖ GₖᴴZₖ. Against the exact
    # compression of the same columns in BigFloat, on the scale of its
    # diagonal.
    rng = Xoshiro(331)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    for (name, L) in hessianInstances(rng, T, B.to)
        active = findall(activeMultipliers(L))
        solve!(L, 1)
        H = columnsHessian(L, 1)
        @test scaledHessianError(H, exactHessian(L, 1), active) <= tol
        @test H == H'
    end
end

DEBUGGING &&
@testset "the direct solve under a stiff column: a small diagonal entry, \
          and the column twice ($T)" for T in (Float64, Twice64)
    # The slot's solve, and the Hessian that a program forms from its
    # columns' solves (`columnsHessian`, helpers.jl), where A_λ's factored
    # part is stiff: weights of 30 bits, sᵀD⁻¹s about 10¹⁹.
    rng = Xoshiro(332)
    RealT = real(T)
    n = 12
    s = Float64.(rand(rng, 1:2^30, n))
    v = floor(sum(s) / 2) + 1
    # (The draws of the four instances on which the energy split's Hessian,
    # retired on 2026-12-21, was tested here: the instances below stay those
    # of before.)
    for K in (0, 2, 0, 2)
        rand(rng, n)
        foreach(_ -> rnd(rng, T, n), 1:K)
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
        setup = SolveSetup()
        @test first(solve!(L, 1; setup)).status === :converged
        tiny == 0 || T !== Float64 ||
            @test Array(setup.setup.system.S) == [4]
        @test scaledHessianError(columnsHessian(L, 1), exactHessian(L, 1),
                                 [1, 2]) <= 1e3 * eps(RealT)
    end
    # The stiff column twice, the objective's and a scalar constraint's with
    # another offset, −(sᵀx + 1)², and three times, beside an interval on
    # sᵀx, (sᵀx − l)(u − sᵀx) ≥ 0, whose sides are s and −s. On the basis
    # of their group they are one column (developer notes §6); kept apart, they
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
        setup = SolveSetup()
        @test first(solve!(L, 1; setup)).status === :converged
        @test length(setup.setup.compressed.Λhost) == 1
        A, b = exactSystem(quadratic(L, 1))
        @test relativeError(moments(L, 1)[1], A \ b) <= 1e3 * eps(RealT)
        # The Hessian is as accurate as these columns allow: a column along s
        # moves its diagonal entry by ε²λsᵀD⁻¹s under perturbations of size ε
        # (1450ε in Float64 here), and the interval's column, whose gradient
        # vanishes to rounding, lies across s in Twice64, where the entry
        # mixing the two moves by ε(λsᵀD⁻¹s)^½; kept apart, the columns made
        # the system singular.
        @test scaledHessianError(columnsHessian(L, 1), exactHessian(L, 1),
                                 [1, 2]) <= sqrt(eps(RealT))
    end
end

DEBUGGING &&
@testset "level one at n = 400: the product cores rotate in a balanced \
          basis ($(B.name))" for B in REAL_BACKENDS
    # The interval families' cores [0 −½; −½ 0] join a written side of norm
    # about 10⁻³ to the fixed side 1 of norm √n. Rotated by the cores' own
    # eigenvectors they gave nearly parallel columns: the bordered system's
    # condition number grew like n² (10¹⁶ here), and the solves lost digits
    # (10⁻¹² here). Rotated in the basis of unit columns, none of that.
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
    active = findall(activeMultipliers(L))
    @test scaledHessianError(columnsHessian(L, 1),
                             exactHessian(L, 1; A = factors), active) <=
          1e3 * eps()
end

# What slot 1 of a Lagrangian at the wall gives with the wall's span named
# (`wall`, or nothing), on the scale of the exact values in BigFloat from the
# stored parts: whether the check's bracket holds λ_min, the errors of the
# point, of the fields and of their energies ŵₖᴴŷₖ, those of the energies
# gⱼᴴzⱼ of the slot's solve of the Hessian's columns, and the error of the
# Hessian formed from them (`columnsHessian`, helpers.jl) against the exact
# compression of its columns.
function wallSlotErrors(L, T, to, wall; method = DirectSolve(T),
                        check = DirectEigen(T))
    (; checked, stationary, fields, x, Ŷ, H, active, G, solved, setup) =
        wallSlotOperations(L, T, to, wall; method, check)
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
    return (; checked, stationary, fields, solved, H, x, Ŷ, setup,
            exact.λmin, exact.normA,
            holds = checked.bracket[1] <= exact.λmin <= checked.bracket[2],
            xError = relativeError(x, exact.x),
            fieldError = relativeError(Ŷ, exact.Y),
            energyError = relative(exact.found, exact.energies),
            hessianError = scaledHessianError(H, exact.R, active),
            solveError = relative(exact.gzFound, exact.gz))
end

@testset "the wall's span on a slot: solves, checks, the Hessian's columns \
          and the refined certificates with the span eliminated, against \
          BigFloat ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # A slot at the wall, λ_min(A_λ) = 10³ε‖A_λ‖, and its span named as a
    # check's eigenvector would (the wall's direction turned by 10⁻⁶): with
    # `wall` every operation of the slot runs on the elimination (developer
    # notes §6, "The wall's span eliminated", and §10, "With the wall's
    # span") and keeps the precision of its type, where the plain structure
    # loses that of the wall's 1/λ_min: the point, the fields and their
    # energies, the slot's solve of the Hessian's columns and the Hessian
    # formed from them, λ_min's bracket and the refined certificates. On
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
        @test r.setup.setup isa Quadratics._WallSetup
        @test B.name == "CPU" || (r.x isa B.array && r.Ŷ isa B.array)
        @test r.xError <= tol && r.fieldError <= tol && r.energyError <= tol
        @test r.hessianError <= tol && r.H == r.H'
        @test r.solved.status === :converged && r.solved.residual <= tol &&
              r.solveError <= tol
        # The certificates' refinement solves with the span too. Its
        # correction is then the residual's energy rᴴA⁻¹r, r = b − Ax̃, to
        # a factor of two, and its displacement the distance to the exact
        # point to a part in a hundred before the allowance for the
        # extended residual's own rounding, which makes it a bound
        # (developer notes §1, "The extended residual's own rounding").
        c = certificates(L, 1; refine = true, setup = r.setup,
                         errorBounds = true)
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
            @test r.hessianError <= tol
            @test r.solved.status === :converged && r.solveError <= tol
        end
    end
end

DEBUGGING &&
@testset "the wall's span on a slot: the solve's setup, by its method and \
          its span ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(344)
    RealT = real(T)
    tol = tolerance(T)
    for blockPath in (:whole, :blocks)
        L, v = wallLagrangian(rng, T, B.to; blockPath)
        active = findall(activeMultipliers(L))
        wall = B.to(reshape(turned(rng, v, 1e-6), :, 1))
        s, ws, method = L.evalSlots[1], L.workspaces[1], L.solveMethod
        # The Hessian from the slot's solve of its columns
        # (`columnsHessian`, helpers.jl).
        hessian(; options...) = columnsHessian(L, 1; options...)
        plain = Union{Quadratics._DirectSetup, Quadratics._ChunkedSetup}
        # A solve with the span fills the caller's setup, which the slot's
        # solve of right-hand sides reads where it names the same columns,
        # in whatever array, or none: the setup's span is the default.
        setup = SolveSetup()
        serving(span) = Quadratics._slotSetup(L, s, method, ws, span, setup)
        solve!(L, 1; wall, setup)
        kept = setup.setup
        @test kept isa Quadratics._WallSetup
        H = hessian(; setup)
        @test setup.setup === kept && serving(copy(wall)) === kept
        @test isequal(hessian(; wall = copy(wall), setup), H)
        # Without the setup the same call makes its own, to the same
        # numbers.
        @test isequal(hessian(; wall), H)
        # Other columns, the same span or not, another method, or no span:
        # a setup of its own, the caller's left as it is. Another method's
        # gives the same numbers, another basis's the same to rounding.
        @test serving(2 .* wall) !== kept
        @test serving(nothing) isa plain
        fresh = DirectSolve(T; smallDiagonal = 1.000001 * sqrt(eps(RealT)))
        @test isequal(hessian(; method = fresh, setup), H)
        R = exactly(() -> exactHessian(L, 1), T)
        @test scaledHessianError(hessian(; wall = 2 .* wall, setup), R,
                                 active) <= tol
        @test setup.setup === kept
        # The direct checks with the span start from the setup, those
        # without it from none of it: each the fresh call's, bit for bit;
        # and a check given the setup alone takes its span.
        q, plan = copy(quadratic(L, 1)), blockPlan(L)
        for check in (InertiaCount(T), DirectEigen(T)),
            span in (wall, nothing)

            alone = definiteCheck(q; method = check, wall = span, plan)
            found = [definiteCheck!(L, 1; method = check, wall = span,
                                    setup)]
            span === nothing ||
                push!(found, definiteCheck!(L, 1; method = check, setup))
            @test all(isequal(getfield(result, name), getfield(alone, name))
                      for result in found, name in fieldnames(EigenResult)
                      if name !== :w)
        end
        @test setup.setup === kept && isequal(hessian(; setup), H)
        # A solve without the span replaces the setup by the plain one;
        # the columns' solve with the span then builds its own, and the
        # Hessian holds the exact compression of the columns it is given.
        solve!(L, 1; setup)
        @test setup.setup isa plain
        spanned = hessian(; wall, setup)
        @test setup.setup isa plain
        @test scaledHessianError(spanned,
                                 exactly(() -> exactHessian(L, 1), T),
                                 active) <= tol
        # Conjugate gradients eliminate the span too, and fill the setup
        # with one of their own kind, which a direct method's call does not
        # read (the testset by products, below); without a span they keep
        # what their solves share, no setup of a direct method either.
        cg = ConjugateGradient(T)
        solve!(L, 1; method = cg, wall, setup)
        @test setup.setup isa
              Quadratics._WallSetup{<:Quadratics._ComplementProducts}
        @test serving(wall) !== setup.setup
        solve!(L, 1; method = cg, setup)
        @test setup.setup isa Quadratics._CGKept &&
              serving(nothing) !== setup.setup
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
          the solve's setup ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A recombination of the sources that cancels the fields' parts along
    # the wall to δ of them leaves the new field with the rounding of the
    # two it was formed from, about ε/δ of it, and a residual that calls
    # for its refinement (`recombineWallSources!`). The correction goes
    # through the setup that the slot's solve filled, which the caller
    # hands on (`setups`), the complement's part
    # alone: the residual's part along the span is its own rounding, and
    # the span's term would put εκ(A) of the field back along the wall,
    # 10⁻⁷ to 10⁻⁵ of it here (developer notes §6, "Refinement leaves the
    # span alone"). Against BigFloat: the field and its energy within
    # their conditioning, ε/δ.
    rng = Xoshiro(345)
    δ = real(T)(1 // 10^6)
    for (blockPath, everyBlock) in ((:whole, false), (:blocks, true))
        L, v = wallLagrangian(rng, T, B.to; blockPath, everyBlock)
        setup = SolveSetup()
        solve!(L, 1; wall = B.to(turned(rng, v, 1e-6)), setup)
        s = L.evalSlots[1]
        kept = setup.setup
        Ŵ, μ = wallSources(L)
        a = [dot(v, Array(Ŵ)[:, k]) for k in 1:2]
        Quadratics.recombineWallSources!(
            L, T[1 a[2]/μ[1]; 0 -a[1]*(1 - δ)/μ[2]]; setups = (setup,))
        @test kept isa Quadratics._WallSetup && setup.setup === kept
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
        solved = solve!(zeros(4, 1), L, 1, ones(4, 1); wall)
        @test solved.status === :singular && all(isnan, solved.x)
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
          Hessian's columns and the check that shares the solve's setup \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # With `wall`, conjugate gradients solve a slot as the direct methods
    # do, the span eliminated and its complement by products (developer
    # notes §7, "The wall's span by products", and §10, "With the wall's
    # span"): the point, the fields, the slot's solve of the Hessian's
    # columns and the Hessian formed from them, on a slot 10⁻⁸‖A_λ‖ inside
    # the wall, to the tolerance times the condition number of A_λ on the
    # complement, where the wall's 1/λ_min is 10⁸.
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
    setup = r.setup
    @test r.stationary.status === r.fields.status === :converged
    @test setup.setup isa
          Quadratics._WallSetup{<:Quadratics._ComplementProducts}
    @test B.name == "CPU" || (r.x isa B.array && r.Ŷ isa B.array)
    @test r.xError <= allowed && r.fieldError <= allowed &&
          r.energyError <= allowed
    @test r.hessianError <= allowed && r.H == r.H'
    @test r.solved.status === :converged &&
          r.solved.residual <= 10 * method.tolerance &&
          r.solveError <= allowed
    # The check made before the solve made its own solve of the span; made
    # after it and given the solve's setup, it takes that one's, to the
    # same bound. (Its upper end is a Ritz value of the working
    # precision's products: above λ_min to their rounding.)
    before = r.checked.details.wallComplement
    @test r.checked.bracket[1] <= r.λmin <=
          r.checked.bracket[2] + 100 * ε(T) * r.normA
    @test !before.shared && before.solve.products > 0
    after = definiteCheck!(L, 1; method = check, setup)
    shared = after.details.wallComplement
    @test shared.shared && shared.solve.products == 0 &&
          shared.fallback === :none
    @test after.bracket[1] <= r.λmin <= after.bracket[2] +
                                         100 * ε(T) * r.normA
    @test after.bracket[1] >= (1 - 1e-3) * r.λmin &&
          definiteness(L, 1) === :verified
    @test after.products < r.checked.products
    # The slot's later solves go through the solve's setup while they name
    # its span, or none, and through one of their own for another.
    n = L.objective.n
    G = B.to(rnd(rng, T, n, 2))
    exactZ = exactly(T) do
        exactSystem(quadratic(L, 1))[1] \ big.(Array(G))
    end
    kept = setup.setup
    Z = solve!(similar(G), L, 1, G; method, setup)
    other = solve!(similar(G), L, 1, G; method, setup,
                   wall = B.to(turned(rng, v, 1e-3)))
    @test setup.setup === kept && Z.status === other.status === :converged
    @test relativeError(Z.x, exactZ) <= allowed &&
          relativeError(other.x, exactZ) <= allowed
    @test Z.products < other.products
    # The certificates' refinement by conjugate gradients solves with the
    # span too, and on the host through the solve's setup where the slot is
    # there and names its span (the span's own solve spared): its
    # correction is the residual's energy rᴴA⁻¹r, r = b − Ax̃, to a factor
    # of two, and its displacement bounds the distance to the exact point.
    c = certificates(L, 1; refine = true, refineMethod = method, setup)
    elsewhere = certificates(L, 1; refine = true, refineMethod = method,
                             setup, wall = B.to(turned(rng, v, 1e-3)))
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
    @test setup.setup === kept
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

@testset "conjugate gradients' set-up kept with the solve's setup: a slot's \
          later solves through it, bit for bit ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    # What conjugate gradients' solves of a slot share goes into the
    # caller's setup with the slot's solve, and its solves of a caller's
    # columns go through it (developer notes §7, "The set-up kept"): the
    # stiff columns' structure, the preconditioner's set-up, and with a span
    # the complement's. On a slot whose factor is regular, on subset sum's,
    # whose column s is stiff and held as an equality, and on one at a wall
    # with its span eliminated: the solutions are those of a call that
    # makes its own set-up, bit for bit, in no more products. And on subset
    # sum's with a span named: the stiff column is then held first and the
    # span eliminated on the quadratic that holds it ("The wall's span by
    # products": stiff columns first), whose point is the direct solve's.
    rng = Xoshiro(349)
    RealT = real(T)
    n = 24
    s = Float64.(rand(rng, 1:2^30, n))
    v = floor(sum(s) / 2) + 1
    stiff = Lagrangian(B.to(subsetSumObjective(T, s, v)),
                       [binaryFamily(T, n; weights = 0.5 .+ rand(rng, n))];
                       multipliers = [1.0], wallCapacity = 2)
    foreach(μ -> addWallSource!(stiff, B.to(rnd(rng, T, n)); μ), (0.3, 0.1))
    assemble!(stiff, 1)
    regular, _ = wallLagrangian(rng, T, B.to; target = 1e-3)
    walled, w = wallLagrangian(rng, T, B.to; target = 1e-8)
    cg = ConjugateGradient(T)
    columns = ConjugateGradient(T; preconditionerColumns = :positive)
    span = B.to(turned(rng, w, 1e-4))
    # A span for subset sum's slot: its fields, as a dual program names
    # them.
    solve!(stiff, 1; method = cg)
    beside = B.to(Matrix(qr(Array(moments(stiff, 1)[2])).Q)[:, 1:2])
    assemble!(stiff, 1)
    @testset "$name" for (name, L, method, wall, held) in (
            ("a regular factor", regular, cg, nothing, 0),
            ("a regular factor, columns kept", regular, columns, nothing, 0),
            ("a stiff column", stiff, cg, nothing, 1),
            ("a stiff column, columns kept", stiff, columns, nothing, 1),
            ("a wall's span", walled, cg, span, 0),
            ("a stiff column and a wall's span", stiff, cg, beside, 1))
        slot, setup = L.evalSlots[1], SolveSetup()
        stationary, fields = solve!(L, 1; method, wall, setup)
        @test stationary.status === fields.status === :converged
        @test get(stationary.details, :stiffColumns, 0) == held
        # What the solves share, and the stiff columns' structure: the
        # set-up's own, or with a span the setup's, whose solves look for
        # none.
        made = setup.setup
        kept = wall === nothing ? made : made.inner.kept
        structure = wall === nothing ? kept.stiff : made.inner.stiff
        @test kept isa Quadratics._CGKept && kept.asked &&
              (structure !== nothing) == (held > 0)
        wall === nothing ||
            @test Quadratics._setupNormA(made) == normBound(quadratic(L, 1))
        # The slot's own solve is that of a call without a setup.
        x, Ŷ = copy.(Array.(moments(L, 1)))
        if held > 0 && wall !== nothing
            direct = solve!(similar(moments(L, 1)[1]),
                            similar(moments(L, 1)[2]), quadratic(L, 1),
                            wallSources(L)[1])
            @test relativeError(x, big.(Array(direct[1].x))) <=
                  1e3 * method.tolerance &&
                  relativeError(Ŷ, big.(Array(direct[2].x))) <=
                  1e3 * method.tolerance
        end
        again = solve!(L, 1; method, wall)
        @test isequal(Array(moments(L, 1)[1]), x) &&
              isequal(Array(moments(L, 1)[2]), Ŷ) &&
              all(a.iterations == b.iterations && a.products == b.products
                  for (a, b) in zip(again, (stationary, fields)))
        # A caller's columns, at the solve's tolerance and at a looser one.
        G = B.to(rnd(rng, T, n, 3))
        loose = Quadratics._withFields(method;
                                       tolerance = 1e3 * method.tolerance)
        for solver in (method, loose)
            r = keptAgainstFresh(L, G, setup; method = solver)
            # (With the span a looser call of its own solves the span to
            # its own tolerance: another solution, as good as it asks.)
            @test r.kept.status === :converged &&
                  (r.same || (wall !== nothing && solver === loose &&
                              relativeError(Array(r.kept.x),
                                            Array(r.fresh.x)) <=
                              1e6 * loose.tolerance))
            @test r.kept.products <= r.fresh.products
            (held > 0 || wall !== nothing) &&
                @test r.kept.products < r.fresh.products
        end
        # Other directions to deflate take the same set-up with their own
        # space, whose products are the call's that makes it: the call
        # after it counts none of them. The solve's own directions after
        # them take the set-up back; other options of the set-up take a
        # set-up of the call's own. Each to the same solution again.
        deflation = B.to(rnd(rng, T, n, 1))
        r = keptAgainstFresh(L, G, setup; method, deflation)
        @test r.same && (held > 0 || wall !== nothing ?
                         r.kept.products < r.fresh.products :
                         r.kept.products == r.fresh.products)
        served = keptAgainstFresh(L, G, setup; method, deflation)
        @test served.same && served.kept.products < r.kept.products
        @test keptAgainstFresh(L, G, setup; method).same
        other = Quadratics._withFields(method; preconditioner = :none)
        r = keptAgainstFresh(L, G, setup; method = other)
        @test r.same && r.kept.products == r.fresh.products
        # An assembly leaves the set-up behind.
        @test Quadratics._servingKept(slot, setup, method) ===
              (wall === nothing ? kept : nothing)
        assemble!(L, 1)
        @test Quadratics._servingKept(slot, setup, method) === nothing
        solve!(L, 1; method, wall)
        r = keptAgainstFresh(L, G, setup; method)
        @test r.same && r.kept.products == r.fresh.products
    end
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
    # solves of a caller's columns (the Hessian's among them) and the checks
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
    setup = SolveSetup()
    results = solve!(byChunks, 1; setup), solve!(whole, 1)
    @test setup.setup isa Quadratics._ChunkedSetup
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

    # The Hessian by the solves of its columns (`columnsHessian`,
    # helpers.jl), and the solves of a caller's columns.
    H, HWhole = columnsHessian(byChunks, 1; setup), columnsHessian(whole, 1)
    @test norm(H - HWhole) <= 100 * ε(T) * norm(HWhole)
    # (The draw that the Hessian's product took here until 2026-12-21: the
    # columns below stay those of before.)
    rnd(rng, RealT, 8)
    G = B.to(rnd(rng, T, 15, 3))
    G₀ = Array(G)
    Z, ZWhole = similar(G), similar(G)
    solved = solve!(Z, byChunks, 1, G; setup)
    solve!(ZWhole, whole, 1, G)
    @test solved.status === :converged && solved.residual <= 100 * ε(T)
    @test solved.factorizationError <= 100 * ε(T)
    @test relativeError(Array(Z), Array(ZWhole)) <= 100 * ε(T)
    @test Array(G) == G₀

    # The checks: from the chunks of the solve's setup, bit for bit those
    # from a fresh start, and against the whole.
    normA = normBound(quadratic(whole, 1))
    for (method, before) in ((DirectEigen(T), freshEigen),
                             (InertiaCount(T), freshCount))
        kept = definiteCheck!(byChunks, 1; method, setup)
        @test all(isequal(getfield(kept, name), getfield(before, name))
                  for name in fieldnames(EigenResult) if name !== :w)
        kept.λ === nothing || @test countsAbove(kept.λ, T) do method
            definiteCheck!(byChunks, 1; method, setup)
        end
        definiteCheck!(byChunks, 1; method, setup)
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
    # notes §6, "The border"): the slots' solves, the solves of a caller's
    # columns (the Hessian's among them: the chunks' splits and the
    # border's) and the checks go through the chunks and the border's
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
    setup = SolveSetup()
    results = solve!(bordered, 1; setup), solve!(whole, 1)
    @test setup.setup isa Quadratics._ChunkedSetup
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
    H, HWhole = columnsHessian(bordered, 1; setup), columnsHessian(whole, 1)
    @test norm(H - HWhole) <= 100 * ε(T) * norm(HWhole)
    # (The draw that the Hessian's product took here until 2026-12-21: the
    # columns below stay those of before.)
    rnd(rng, RealT, 8)
    G = B.to(rnd(rng, T, 15, 3))
    G₀ = Array(G)
    Z, ZWhole = similar(G), similar(G)
    solved = solve!(Z, bordered, 1, G; setup)
    solve!(ZWhole, whole, 1, G)
    @test solved.status === :converged && solved.residual <= 100 * ε(T)
    @test relativeError(Array(Z), Array(ZWhole)) <= 100 * ε(T)
    @test Array(G) == G₀
    normA = normBound(quadratic(whole, 1))
    for (method, before) in ((DirectEigen(T), freshEigen),
                             (InertiaCount(T), freshCount))
        kept = definiteCheck!(bordered, 1; method, setup)
        @test all(isequal(getfield(kept, name), getfield(before, name))
                  for name in fieldnames(EigenResult) if name !== :w)
        kept.λ === nothing || @test countsAbove(kept.λ, T) do method
            definiteCheck!(bordered, 1; method, setup)
        end
        definiteCheck!(bordered, 1; method, setup)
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
          stale(() -> hessianColumns!(zeros(n, 6), L, 1))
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
                columnsHessian(L, evalSlot; workspace),
                Array(moments(L, evalSlot)[1]),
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
            @test all(isequal(a[i], b[i]) for i in 2:6)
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
    lifted = B.to(Quadratic{S}(embed(L.objective, [3, n], [2])))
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

# The matrix of a program's own data at the multipliers λ and the weights r,
# exactly: its objective and each family's constraints one by one
# (`underlyingConstraints`), summed in BigFloat; with the magnitudes of its
# entries' terms. The families are on every block of the objective.
function ownMatrix(objective, families, λ, r)
    Q, terms = denseHomogeneous(objective)
    for (f, family) in enumerate(families)
        for (weight, q) in zip(r[f], underlyingConstraints(family))
            constraint, magnitudes = denseHomogeneous(q)
            scale = big(λ[f]) * big(weight)
            Q = Q .+ scale .* constraint
            terms = terms .+ abs(scale) .* magnitudes
        end
    end
    return -Q[2:end, 2:end], terms[2:end, 2:end]
end

@testset "the program's own matrix, assembled in twice the precision ($T)" for
        T in (Float64, ComplexF64)
    # The manual's §6.4: the families of a program beside its objective in
    # Twice64, with the weights given again, assemble the combination of
    # the program's own data, where the slot in Float64 has it to a few ε of
    # its terms; and a count there finds its least eigenvalue, two units of
    # that rounding from zero on either side, that the slot cannot tell.
    rng = Xoshiro(45)
    n, W = 4, T <: Complex ? Complex{Twice64} : Twice64
    sizes = [n, n]
    data() = rnd(rng, T, n)
    whole = Any[
        PointwiseFamily(n; fields = fill(T <: Complex ? :complex : :real, 2),
                        c = randn(rng, n), b = [data(), data()],
                        d = [rand(rng, n), rand(rng, n)],
                        couplings = [(1, 2) => data() ./ 4],
                        label = :inequality),
        ProductFamily(data(), data(), rnd(rng, T, 2n), rnd(rng, T);
                      label = :equality, blockSizes = sizes, written = [2]),
        ScalarConstraint(Quadratic{T}(
            2n; b = rnd(rng, T, 2n), blockSizes = sizes,
            lowRank = LowRank(rnd(rng, T, 2n), rnd(rng, T)));
            label = :inequality)]
    one = Any[DiagonalFamily(randn(rng, n), data(), rand(rng, n);
                             label = :inequality),
              ProductFamily(data(), data(), data(), rnd(rng, T);
                            label = :equality)]
    for (families, blockSizes) in ((whole, sizes), (one, [n])), seed in 1:4
        rng = Xoshiro(100 + seed)
        N, F = sum(blockSizes), length(families)
        λ = 0.1 .* (0.5 .+ rand(rng, F))
        r = [f.count == 1 ? ones(1) : 0.5 .+ rand(rng, f.count)
             for f in families]
        program(D) = Quadratic{T}(N; blockSizes, D = Diagonal(D), lowRank =
                                  LowRank(rnd(Xoshiro(seed), T, N), T(1)))
        # The objective's diagonal, moved until the program's own matrix is
        # two units inside its wall or outside it.
        D = 1.0 .+ rand(rng, N)
        least(D) = hermitianEigen(JuliaBackend(), first(
            ownMatrix(program(D), families, λ, r)))[1][1]
        for side in (1, -1)
            D = D .- Float64(least(D)) .+ 2 * side * eps() * N
            objective, θ = program(D), least(D)
            @test abs(θ) < 1e3 * eps()
            build(q) = begin
                L = Lagrangian(q, families; multipliers = λ)
                for f in 1:F
                    length(r[f]) == 1 || updateRepresentative!(L, f, r[f])
                end
                assemble!(L, 1)
                L
            end
            stored(L) = -denseHomogeneous(quadratic(L, 1))[1][2:end, 2:end]
            A, terms = ownMatrix(objective, families, λ, r)
            wide = build(Quadratic{W}(objective))
            @test all(abs.(stored(wide) .- A) .<= 100 * eps(Twice64) .* terms)
            working = stored(build(objective))
            @test all(abs.(working .- A) .<= 100 * eps() .* terms) &&
                  working != A
            θ > 0 ?
                (@test countsAbove(method -> definiteCheck!(wide, 1; method),
                                   θ, Twice64)) :
                (@test definiteCheck!(wide, 1; method = InertiaCount(Twice64)
                                      ).status === :notConcave)
        end
    end
    # The manual's example: λ·r·d₀ − o rounds to above zero where it is below.
    T <: Real || return
    o, d₀, weight, λ = 1.581, 0.3, 1.7, 3.1
    objective = Quadratic(1; D = [-o])
    family = DiagonalFamily([1.0], [0.0], [d₀]; weights = [weight],
                            label = :inequality)
    L = Lagrangian(objective, [family]; multipliers = [λ])
    assemble!(L, 1)
    check = definiteCheck!(L, 1)
    @test definiteness(L, 1) === :verified && check.bracket[1] > 0
    @test big(λ) * big(weight) * big(d₀) < big(o)
    own = Lagrangian(Quadratic{Twice64}(objective), [family];
                     multipliers = [λ])
    updateRepresentative!(own, 1, [weight])
    assemble!(own, 1)
    count = definiteCheck!(own, 1; method = InertiaCount(
        Twice64; above = check.bracket[1] / 2))
    @test count.status === :notConcave &&
          definiteness(own, 1) === :violated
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
    # The gradient and the Hessian on the λ (the Hessian from its columns'
    # solves, `columnsHessian` of helpers.jl).
    g = gradient!(zeros(RealT, M + F), L, 1)
    gs = gradient!(zeros(RealT, 2M), S, 1)
    @test g[1:M] ≈ gs[1:M] rtol = 1e2 * tol atol = 1e2 * tol * norm(gs)
    @test all(iszero, g[M+1:end])
    H, Hs = columnsHessian(L, 1), columnsHessian(S, 1)
    @test H[1:M, 1:M] ≈ Hs[1:M, 1:M] rtol = 1e4 * tol atol =
        1e4 * tol * norm(Hs)
    @test all(iszero, H[M+1:end, :]) && H == H'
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
    H, Hs = columnsHessian(L, 1), columnsHessian(S, 1)
    @test H ≈ J' * Hs * J rtol = 1e4 * tol atol = 1e4 * tol * norm(Hs)
    # (The draw that the Hessian's product took here until 2026-12-21: the
    # vectors below stay those of before.)
    rnd(rng, RealT, M + F)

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
          (Twice64)" begin
    rng = Xoshiro(382)
    T = Twice64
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
    H = columnsHessian(L, 1)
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
    H = columnsHessian(L, 1)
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
    H, Hs = columnsHessian(L, 1), columnsHessian(S, 1)
    @test H ≈ Hs rtol = 1e4 * tol atol = 1e4 * tol * norm(Hs)
    v = rnd(rng, RealT, 2M)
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
    # entries for every ν.
    point = multipliers(L, 1)
    point[M .+ [3, 4, 7, 8, 9, 10]] .= RealT[0.9, 0.6, 1.2, 0.8, 1.1, 0.7]
    setMultipliers!(L, 1, point)
    c = solved!(L, 1)
    g = gradient!(zeros(RealT, M + N), L, 1)
    H = columnsHessian(L, 1)
    active = activeMultipliers(L)
    @test all(iszero, g[.!active]) && all(iszero, H[.!active, :]) && H == H'
    @test within(c.gap, sum(point .* g)) rtol = 1e2 * tol atol =
        1e2 * tol * scale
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
          (Twice64)" begin
    rng = Xoshiro(386)
    T = Twice64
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
    H = columnsHessian(L, 1)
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
    H = columnsHessian(L, 1)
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
          ($T)" for T in (Float64, ComplexF64, Twice64, BigFloat)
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
        H = columnsHessian(L, 2; workspace = 2)
        E = errors!(to(zeros(real(T), n, 3)), L, 2, 2)
        # The pairings of a family of each built-in structure.
        P = [Array(pairings!(to(zeros(real(T), L.families[f].count, 3, 3)),
                             L, 2, f)) for f in (1, 2, 6)]
        return (; c, checks, g, H, E = Array(E), P,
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
    @test all(iszero, host.H[[8, 10, 11, 12], :])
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
    @test_throws DimensionMismatch hessianColumns!(zeros(n, 3), L, 1)
    @test_throws DimensionMismatch solve!(zeros(n, 2), L, 1, zeros(n, 3))
    @test_throws DimensionMismatch directionQuadratic!(L, zeros(3))
    # New multipliers drop the slot's last check, which belongs to the old
    # quadratic.
    solved!(L, 1)
    definiteCheck!(L, 1)
    @test certificates(L, 1).definiteCheck !== nothing
    setMultipliers!(L, 1, [9.0, 0.0])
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
    # its result holds no verification's vector (developer notes §11, "The
    # verification's vector, carried to the next point"): what a program
    # remembers of it is the wall direction alone, and the automatic start
    # of a Davidson method from that (`lastWall`) is, bit for bit, the
    # start by hand. The slot itself remembers nothing across a change of
    # its multipliers.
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
    @test !haskey(last.details, :ruleVector)
    w = copy(last.w)
    setMultipliers!(L, 1, real(T)[0.55, 0])
    assemble!(L, 1)
    start(memory...) = Quadratics._automaticStart(
        L, s, method, Workspace(), Xoshiro(0), 0.05, memory...)
    @test wallDirection(L, 1) === nothing && start() === nothing
    @test Array(start(w)) == reshape(Array(w), :, 1)
    auto = definiteCheck!(L, 1; method, lastWall = w)
    λ, products, eigenvector = auto.λ, auto.products, Array(auto.w)
    byHand = definiteCheck!(L, 1; method, warmStart = w)
    @test byHand.λ == λ && byHand.products == products &&
          Array(byHand.w) == eigenvector
end
