# Retraction (`retract`, src/placement.jl and src/qcqp/lagrangian.jl): a
# quadratic and a Lagrangian on some of their blocks, the others fixed at
# zero or at given values, the inverse of embedding (developer notes §4,
# "Retraction", and §10). The references: the dense homogeneous matrix with
# the other blocks fixed, PᴴQ̂P (`fixedReference`, from denseHomogeneous's
# Q̂, of the realification for a mixed quadratic); for a Lagrangian, the
# dense Lagrangian of the original's stored parts restricted to the rows
# kept, and the moments, certificates, gradient, point errors and pairings
# solved from it in BigFloat (`checkRetraction`); and, for retraction after
# embedding, the quadratic or the Lagrangian itself, bit for bit.

using Quadratics: retract, isMixed, blockField, blockSize, BarrierOptions,
    setBarrier!, barrierBudget, wallCapacity, barrierModel, shrinkWalls!,
    barrierReport, PointwiseFamily

# Q̂ of q with the blocks not in `blocks` fixed at v (zero for nothing; v is
# over q's rows and zero on `blocks`), on the rows of `blocks` in their
# order: PᴴQ̂P, with P's first column (1, v) and its others the rows of
# `blocks`; and its magnitudes |P|ᴴM|P|.
function fixedReference(q, blocks, v)
    Q, M = denseHomogeneous(isMixed(q) ? Quadratics._realification(q) : q)
    rows = reduce(vcat, (collect(blockRange(q, k)) for k in blocks))
    P = zeros(eltype(Q), size(Q, 1), 1 + length(rows))
    P[1, 1] = 1
    foreach(((j, r),) -> (P[1 + r, 1 + j] = 1), enumerate(rows))
    v === nothing || (P[2:end, 1] .= big.(Array(v)))
    return P' * Q * P, abs.(P)' * M * abs.(P)
end

# Whether q′'s Q̂ is the reference's, entry by entry, within tolerance(T) of
# both magnitudes.
function matchesReference(q′, (R, MR), T)::Bool
    Q, M = denseHomogeneous(isMixed(q′) ? Quadratics._realification(q′) : q′)
    size(Q) == size(R) || return false
    return all(abs.(Q .- R) .<= tolerance(T) .* (M .+ MR))
end

# A quadratic with every kind of part on four blocks: ruleQuadratic's (a port
# rule on block 1 with a plain coupling and one on its second port, couplings
# between the other blocks, groups on every block, on blocks 1 and 3 and on
# 2 and 3), and a diagonal part with offsets on blocks 2 to 4, a group on
# block 4 alone and one on blocks 3 and 4.
function everyPart(rng, T)
    RealT = real(T)
    q = ruleQuadratic(rng, T; kind = :ports, m = 5, n₂ = 3, n₃ = 4, n₄ = 2)
    sizes, n = q.layout.sizes, q.n
    extra = Quadratic{T}(
        n; blockSizes = sizes, completeSquares = false,
        D = [OffsetDiagonal(rand(rng, RealT, n) .+ 1, rnd(rng, T, n);
                            support = [2, 4]),
             OffsetDiagonal(rand(rng, RealT, n) .+ 1, rnd(rng, T, n);
                            support = [3])],
        lowRank = [LowRank(rnd(rng, T, sizes[4], 1), rnd(rng, T, 1),
                           ones(T, 1, 1); support = [4]),
                   LowRank(rnd(rng, T, sizes[3] + sizes[4], 2),
                           rnd(rng, T, 2), T[2 0; 0 -1]; support = [3, 4])])
    return weightedSum([1, 1], [q, extra])
end

# Values over q's rows, zero on `blocks`, and the same with entries there
# too, which retract must not read.
function fixedValues(rng, q, blocks, T)
    v = rnd(rng, T, q.n)
    foreach(k -> (v[blockRange(q, k)] .= 0), blocks)
    w = copy(v)
    foreach(k -> (w[blockRange(q, k)] .= rnd(rng, T, length(blockRange(q, k)))),
            blocks)
    return v, w
end

# Block sizes and fields of q for embed (coordinates, and the fields of a
# mixed q), with two blocks of its own at the ends: a layout of K + 2 blocks
# and where q's go, shuffled.
function largerLayout(rng, q)
    K = blockCount(q)
    into = shuffle(rng, 2:K+1)
    sizes = fill(2, K + 2)
    sizes[into] = [blockSize(q, k) for k in 1:K]
    fields = isMixed(q) ? fill(:complex, K + 2) : nothing
    isMixed(q) && (fields[into] = [blockField(q, k) for k in 1:K];
                   fields[1] = :real)
    return sizes, fields, into
end

DEBUGGING &&
@testset "retracting a quadratic ($(B.name), $T)" for B in BACKENDS,
                                                     T in B.eltypes
    rng = Xoshiro(7101)
    q = B.to(everyPart(rng, T))
    K = blockCount(q)
    @test K == 4 && q.offsets !== nothing && length(q.lowRank) == 5

    # Retraction undoes embedding, and keeps every block's own, bit for bit.
    sizes, _, into = largerLayout(rng, q)
    @test sameStructure(retract(embed(q, sizes, into), into), q)
    @test sameStructure(retract(q, 1:K), q)
    # c is a copy where nothing is added to it, the sign of a zero included.
    z = copy(q)
    z.c = -zero(z.c)
    @test sameStructure(retract(z, 1:K), z)

    # Against PᴴQ̂P: the blocks kept in another order, the rule block kept
    # alone or dropped (its energy at v in c, its couplings' products in b),
    # every block reordered; at zero and at values.
    for blocks in ([3, 1], [2, 4], [1], [4, 2, 3, 1])
        q′ = retract(q, blocks)
        @test blockCount(q′) == length(blocks) &&
              q′.layout.sizes == q.layout.sizes[blocks]
        @test matchesReference(q′, fixedReference(q, blocks, nothing), T)
        v, w = fixedValues(rng, q, blocks, T)
        q′ = retract(q, blocks; at = B.to(w))
        @test matchesReference(q′, fixedReference(q, blocks, v), T)
        @test B.name == "CPU" || q′.b isa B.array
        # `at` on the host, for q on a device: copied to q's.
        if B.name != "CPU"
            q′ = retract(q, blocks; at = w)
            @test q′.b isa B.array &&
                  matchesReference(q′, fixedReference(q, blocks, v), T)
        end
        # The rule goes with its block, and its parameter is a copy.
        if 1 in blocks
            term = only(q′.rules)
            at = findfirst(==(1), blocks)
            @test term.blocks == at:at &&
                  term.rule === only(q.rules).rule &&
                  term.ϑ !== only(q.rules).ϑ
        else
            @test q′.rules === nothing
        end
    end
    # Groups whose supports became one merged: of q's five, on blocks 3 and
    # 1 the groups on every block and on (1, 3) share a support, as do those
    # on (2, 3) and (3, 4); the one on block 4 alone left with its block.
    @test sort([size(g.U, 2) for g in retract(q, [3, 1]).lowRank]) == [3, 4]
    # Without offsets left, the diagonal is plain.
    @test retract(q, [1]).offsets === nothing

    # A copy: changing it leaves q as it was.
    x = B.to(rnd(rng, T, q.n))
    value = evaluate(q, x)
    scale!(2, retract(q, 1:K))
    @test evaluate(q, x) == value

    # Parts of the diagonal whose offsets differed only on a block that
    # leaves come to agree there, and merge as the constructor merges them.
    RealT = real(T)
    o = rnd(rng, T, 5)
    d, d′ = rand(rng, RealT, 5) .+ 1, rand(rng, RealT, 5) .+ 1
    p = B.to(Quadratic{T}(5; blockSizes = [3, 2],
                          D = [OffsetDiagonal(d, o),
                               OffsetDiagonal(d′, [o[1:3]; rnd(rng, T, 2)])]))
    p′ = retract(p, [1])
    @test length(p.offsets) == 2 && length(p′.offsets) == 1 &&
          Array(only(p′.offsets).d) == d[1:3] .+ d′[1:3]
    @test matchesReference(p′, fixedReference(p, [1], nothing), T)
    # A result with no part left keeps q's device, in a zero b.
    g = B.to(Quadratic{T}(5; blockSizes = [3, 2], completeSquares = false,
                          lowRank = LowRank(rnd(rng, T, 3, 1), rnd(rng, T, 1),
                                            ones(T, 1, 1); support = [1])))
    g′ = retract(g, [2])
    @test iszero(Array(g′.b)) && (B.name == "CPU" || g′.b isa B.array) &&
          matchesReference(g′, fixedReference(g, [2], nothing), T)
    # Without a linear part, and with no coupling across, values fixed leave
    # b zero, not −0.
    r = B.to(Quadratic{T}(5; blockSizes = [2, 2, 1],
                          D = Diagonal(ones(RealT, 5)),
                          couplings = PointwiseCoupling(1, 2, T[0.5, 0.25])))
    b = Array(retract(r, [1, 2]; at = B.to(ones(T, 5))).b)
    @test iszero(b) && !any(z -> signbit(real(z)) || signbit(imag(z)), b)

    # The checks.
    @test_throws ArgumentError retract(q, Int[])
    @test_throws ArgumentError retract(q, [1, 1])
    @test_throws ArgumentError retract(q, [K + 1])
    @test_throws DimensionMismatch retract(q, [1]; at = B.to(zeros(T, 3)))
    undefinedRule = Quadratic{T}(4; blockSizes = [2, 2],
                                 labels = [:rule :matrix; :matrix :matrix])
    @test_throws RuleUndefinedError retract(undefinedRule, [1])
end

DEBUGGING &&
@testset "retracting a quadratic in the high-precision tiers \
          ($T)" for T in (EXTENDED ? () : (Double64, BigFloat))
    rng = Xoshiro(7104)
    q = everyPart(rng, T)
    sizes, _, into = largerLayout(rng, q)
    @test sameStructure(retract(embed(q, sizes, into), into), q)
    for blocks in ([3, 1], [4, 2, 3, 1])
        @test matchesReference(retract(q, blocks),
                               fixedReference(q, blocks, nothing), T)
        v, w = fixedValues(rng, q, blocks, T)
        @test matchesReference(retract(q, blocks; at = w),
                               fixedReference(q, blocks, v), T)
    end
end

DEBUGGING &&
@testset "retracting a mixed quadratic ($(B.name), $T)" for B in BACKENDS,
                                                           T in mixedTypes(B)
    rng = Xoshiro(7102)
    for seed in 1:4
        data = randomMixedData(Xoshiro(seed); rules = true)
        q = B.to(mixedQuadratic(data, T))
        K = blockCount(q)
        sizes, fields, into = largerLayout(rng, q)
        # q as a sum stores it: a sum types its vectors of groups and of
        # couplings by their common supertype, where the constructor of a
        # mixed quadratic gives a union; the parts are q's.
        own = embed(q, [blockSize(q, k) for k in 1:K], 1:K;
                    fields = [blockField(q, k) for k in 1:K])
        @test sameStructure(retract(embed(q, sizes, into; fields), into),
                            own)
        @test sameStructure(retract(q, 1:K), q)
        for _ in 1:3
            blocks = shuffle(rng, 1:K)[1:rand(rng, 1:K-1)]
            q′ = retract(q, blocks)
            @test isMixed(q′) &&
                  [blockField(q′, k) for k in eachindex(blocks)] ==
                  [blockField(q, k) for k in blocks]
            @test matchesReference(q′, fixedReference(q, blocks, nothing),
                                   T)
            v, w = fixedValues(rng, q, blocks, T)
            @test matchesReference(retract(q, blocks; at = B.to(w)),
                                   fixedReference(q, blocks, v), T)
        end
    end
end

DEBUGGING &&
@testset "retracting a Lagrangian ($(B.name), $T)" for B in BACKENDS,
                                                      T in B.eltypes
    rng = Xoshiro(7103)
    RealT = real(T)
    n = 6
    s = Float64.(rand(rng, 1:30, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    F = length(families)
    # Two instances and two stores of each family but the scalar one, the
    # second instance of family 1 written and folded into its second store.
    L = Lagrangian(B.to(objective), families;
                   multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                   instances = 2, stores = 2, evalSlots = 3, wallCapacity = 5)
    foreach(μ -> addWallSource!(L, B.to(rnd(rng, T, n)); μ), (0.3, 0.2, 0.1))
    compress!(L; families = [2, 5])
    updateRepresentative!(L, 1, rand(rng, n) .+ 0.5)
    updateRepresentative!(L, 1, rand(rng, n) .+ 0.5; instance = 2)
    compress!(L; instances = [1 => (2 => 2)])
    M, Mν = length(L.representatives), length(L.compressed)
    for k in 1:3
        setMultipliers!(L, k,
                        multipliers(L, k) .*
                        (1 .+ 0.1 .* k .* [ones(M); zeros(Mν)]))
    end
    accept!(L, 2)
    aux = DiagonalFamily(zeros(RealT, 3), zeros(T, 3), ones(RealT, 3);
                         label = :equality, into = [1])
    E = embed(L, [3, n], [2]; families = [aux], multipliers = [1.0])

    # Retraction undoes embedding: the new family leaves with its block, and
    # what remains is L's, bit for bit, certificates included.
    X = retract(E, [2])
    @test sameStructure(X.objective, L.objective) &&
          length(X.families) == F && X.into == L.into
    @test all(sameStructure(R, RL)
              for (R, RL) in zip(X.representatives, L.representatives)) &&
          X.written == L.written && X.folded == L.folded &&
          all(sameStructure(Q, QL)
              for (Q, QL) in zip(X.compressed, L.compressed))
    @test all(multipliers(X, k) == multipliers(L, k) for k in 1:3) &&
          currentEvalSlot(X) == 2
    (Ŵ, μ), (ŴL, μL) = wallSources(X), wallSources(L)
    @test μ == μL && Array(Ŵ) == Array(ŴL)
    for k in 1:3
        retracted, original = solved!(X, k), solved!(L, k)
        @test all(name -> isequal(getfield(retracted, name),
                                  getfield(original, name)),
                  (:dual, :rawDual, :energy, :penalizedDual, :shor, :gap,
                   :pointErrors))
    end

    # Evaluation slots chosen, in another order: their multipliers, and the
    # current one where it is among them.
    X = retract(E, [2]; evalSlots = [3, 2])
    @test multipliers(X, 1) == multipliers(L, 3) &&
          multipliers(X, 2) == multipliers(L, 2) && currentEvalSlot(X) == 2
    @test currentEvalSlot(retract(E, [2]; evalSlots = [3])) == 1

    # Every block kept, in the other order: the same Lagrangian with its
    # blocks swapped, and so the same certificates, to rounding.
    P = retract(E, [2, 1])
    @test P.into == [map(b -> 3 - b, into) for into in E.into]
    for k in 1:3
        swapped, original = solved!(P, k), solved!(E, k)
        @test within(swapped.dual, original.dual; rtol = tolerance(T)) &&
              within(swapped.penalizedDual, original.penalizedDual;
                     rtol = tolerance(T))
    end

    # Onto the auxiliary block alone, where the objective, a factor group on
    # L's block, holds no part: the Lagrangian stays on L's device, its
    # objective's b zero.
    A = retract(E, [1]; wallSources = Int[])
    @test length(A.families) == 1 && iszero(Array(A.objective.b)) &&
          (B.name == "CPU" || A.objective.b isa B.array)

    # A wall source with weight on the block that leaves is renormalized,
    # μŵ kept on the block that stays; one with none there is refused.
    w = B.to(rnd(rng, T, n + 3))
    addWallSource!(E, w; μ = 0.7)
    X = retract(E, [2])
    Ŵ, μ = wallSources(X)
    ŵ = Array(wallSources(E)[1])[:, end]
    @test isapprox(μ[end] .* Array(Ŵ)[:, end], 0.7 .* ŵ[4:end];
                   rtol = tolerance(T)) &&
          within(norm(Array(Ŵ)[:, end]), 1; rtol = tolerance(T))
    addWallSource!(E, B.to([rnd(rng, T, 3); zeros(T, n)]); μ = 0.5)
    @test_throws ArgumentError retract(E, [2])
    @test length(wallSources(retract(E, [2]; wallSources = 1:4))[2]) == 4

    # Families chosen, in either order, and the multipliers that go with
    # them: each family's λ, then each family's ν, in the order chosen.
    m, ME = multipliers(E, 1), length(E.representatives)
    λs(f) = E.offsets[f] .+ (1:E.instances[f])
    νs(f) = ME .+ E.storeOffsets[f] .+ (1:E.stores[f])
    for chosen in ([1, F + 1], [F + 1, 1])
        Y = retract(E, [1, 2]; families = chosen)
        @test length(Y.families) == 2 && Y.into == E.into[chosen] &&
              multipliers(Y, 1) ==
              m[[reduce(vcat, λs.(chosen)); reduce(vcat, νs.(chosen))]]
    end

    # A direction whose weight on the block kept is far below one keeps its
    # bits; the barrier model's options are carried, the memory's capacity
    # at most the rows kept.
    E2 = embed(L, [3, n], [2]; families = [aux], multipliers = [1.0])
    addWallSource!(E2, B.to([rnd(rng, T, 3); 1e-160 .* rnd(rng, T, n)]);
                   μ = 0.4)
    Ŵ, μ = wallSources(retract(E2, [2]))
    ŵ = Array(wallSources(E2)[1])[:, end]
    @test within(norm(Array(Ŵ)[:, end]), 1; rtol = tolerance(T)) &&
          isapprox(μ[end] .* Array(Ŵ)[:, end], 0.4 .* ŵ[4:end];
                   rtol = tolerance(T))
    setBarrier!(E2, BarrierOptions(; budget = 1.0, memoryCapacity = n + 3))
    X2 = retract(E2, [2]; wallCapacity = 4)
    @test X2.barrier.configuration.memoryCapacity == n &&
          barrierBudget(X2) == barrierBudget(E2)

    # The objective fixed at a point.
    v = B.to([rnd(rng, T, 3); zeros(T, n)])
    Z = retract(E, [2]; objective = retract(E.objective, [2]; at = v),
                wallSources = 1:4)
    @test matchesReference(Z.objective, fixedReference(E.objective, [2], v),
                           T)

    # The checks.
    @test_throws ArgumentError retract(E, [3])
    @test_throws ArgumentError retract(E, [2, 2])
    @test_throws ArgumentError retract(E, [2]; families = [F + 1])
    @test_throws DimensionMismatch retract(E, [2]; wallSources = 1:4,
                                           objective = Quadratic{T}(n + 3))
    @test_throws BoundsError retract(E, [2]; wallSources = [6])
end

# =============================================================================
# A Lagrangian retracted, against the dense reference built from the
# original's stored parts: each piece's dense homogeneous matrix in BigFloat
# (denseHomogeneous) placed on the rows of its family's blocks, summed at the
# multipliers of the families carried and restricted to the rows kept, and
# the moments, certificates, gradient, point errors and pairings solved from
# it; the underlying constraints of each family are its representatives for
# unit weights, built by the family's constructor.
# =============================================================================

# Q̂ of a complex quadratic on the interleaved rows of its realification
# (each coordinate's real and imaginary parts side by side), from its
# Hermitian Q̂ and the magnitudes M by hand: realifiedMatrix's form on
# (1, 0, Re z₁, Im z₁, …), the imaginary part of the homogeneous coordinate
# left out; each real entry's magnitude is its complex entry's.
function realifiedHomogeneous(Q, M)
    keep = [1; 3:2size(Q, 1)]
    return realifiedMatrix(Q)[keep, keep],
           kron(M, ones(BigFloat, 2, 2))[keep, keep]
end

# The dense Q̂ in BigFloat (with its magnitudes) of a piece of a Lagrangian
# whose layout is `layout` (n rows): a quadratic on its own blocks placed on
# the Lagrangian's blocks `into`, zero elsewhere. In a mixed layout every
# piece is on rows: a mixed piece realified (as `fixedReference` takes it),
# a complex piece on complex blocks, whose vectors are their coordinates,
# realified by hand, and a real piece as it is.
function placedPiece(q, layout, into)
    mixed = layout.fields !== nothing
    P, MP = mixed && isMixed(q) ?
                denseHomogeneous(Quadratics._realification(q)) :
            mixed && eltype(q) <: Complex ?
                realifiedHomogeneous(denseHomogeneous(q)...) :
                denseHomogeneous(q)
    rows = reduce(vcat, (collect(blockRange(layout, b)) for b in into))
    n = sum(layout.sizes)
    W = mixed ? BigFloat : complex(BigFloat)
    Q, M = zeros(W, n + 1, n + 1), zeros(BigFloat, n + 1, n + 1)
    index = vcat(1, 1 .+ rows)
    size(P, 1) == length(index) || error("placedPiece: rows of $into")
    Q[index, index] .= P
    M[index, index] .= MP
    return Q, M
end

# The pieces of L from its stored parts: the objective, then each
# representative and each compressed constraint (zero for a scalar
# constraint's store) on its family's blocks, in the layout of the
# multipliers.
function lagrangianPieces(L)
    layout = L.objective.layout
    F = length(L.families)
    ofRepresentative = [f for f in 1:F for _ in 1:L.instances[f]]
    ofStore = [f for f in 1:F for _ in 1:L.stores[f]]
    objective = placedPiece(L.objective, layout, 1:blockCount(layout))
    zero = (0 .* objective[1], 0 .* objective[2])
    pieces = vcat(
        [placedPiece(R, layout, L.into[ofRepresentative[j]])
         for (j, R) in enumerate(L.representatives)],
        [Q === nothing ? zero : placedPiece(Q, layout, L.into[ofStore[j]])
         for (j, Q) in enumerate(L.compressed)])
    return objective, pieces
end

# The layout positions (λ, then ν) of L's families `families`, in that
# order: those of a retraction that carries them.
function carriedIndices(L, families)
    M = length(L.representatives)
    λ = [L.offsets[f] + i for f in families for i in 1:L.instances[f]]
    ν = [M + L.storeOffsets[f] + j for f in families for j in 1:L.stores[f]]
    return vcat(λ, ν)
end

# The rows of L's blocks `blocks`, in their order.
blockRows(L, blocks) = reduce(vcat, (collect(blockRange(L.objective.layout,
                                                         b))
                                     for b in blocks); init = Int[])

# The reference of the retraction of L onto `blocks` carrying `families` and
# the wall sources `sources`, at the multipliers m of one of L's slots: Q̂
# of the objective and of the carried terms active at m (L's pieces,
# `lagrangianPieces`) on the rows kept, with its magnitudes, and from it the
# dual's moments x = A⁻¹b and Y = A⁻¹W for the sources μŵ restricted to the
# rows kept, the dual value c + bᴴx, the energy Σₖ wₖᴴyₖ, and A's condition
# number. All in BigFloat, far above T's precision (`exactly`).
function retractionReference(L, (objective, pieces), blocks, families,
                             sources, m)
    keep = vcat(1, 1 .+ blockRows(L, blocks))
    active = activeMultipliers(L)
    Q, M = copy(objective[1]), copy(objective[2])
    for j in carriedIndices(L, families)
        active[j] || continue
        Q .+= big(m[j]) .* pieces[j][1]
        M .+= abs(big(m[j])) .* pieces[j][2]
    end
    Q, M = Q[keep, keep], M[keep, keep]
    A, b = -Q[2:end, 2:end], Q[2:end, 1]
    x = A \ b
    Ŵ, μ = wallSources(L)
    rows = blockRows(L, blocks)
    W = big.(Array(Ŵ)[rows, sources]) .* big.(μ[sources])'
    Y = A \ W
    dual = real(Q[1, 1] + dot(b, x))
    energy = sum(k -> real(dot(W[:, k], Y[:, k])), axes(W, 2);
                 init = zero(BigFloat))
    κ = cond(ComplexF64.(A))
    return (; Q, M, keep, x, Y, W, dual, energy, κ)
end

# Re(ẑₖᴴQ̂ẑₗ) for the moment's columns ẑ₀ = (1, x), ẑₖ = (0, yₖ), and the
# magnitudes |ẑₖ|ᵀM̂|ẑₗ|.
function momentPairings((Q, M), x, Y)
    Ẑ = [one(eltype(x)) zeros(eltype(Y), 1, size(Y, 2)); x Y]
    return real.(Ẑ' * Q * Ẑ), abs.(Ẑ)' * M * abs.(Ẑ)
end

# Whether X, the retraction of L onto `blocks` with the families `families`
# (indices of L's) and the wall sources `sources`, carries what the
# docstring says and evaluates as the dense reference does. `underlying[f]`
# holds the underlying constraints of L's family f as quadratics on the
# family's own blocks. Run as tests.
function checkRetraction(L, X, blocks, families, sources, underlying, B, T;
                         objective = retract(L.objective, blocks))
    RealT = real(T)
    tol = tolerance(T)
    onDevice(a) = B.name == "CPU" || a isa B.array
    K, F = length(sources), length(families)
    carried = carriedIndices(L, families)

    # The objective: the retraction's, copied as the constructor copies it
    # (which types a vector of parts by its members, where a retraction
    # keeps q's types). The families, their placements mapped to the blocks
    # kept, their representatives, stores and folds copies of L's.
    @test X.objective.layout.sizes == L.objective.layout.sizes[blocks] &&
          sameStructure(X.objective, copy(objective))
    @test length(X.families) == F &&
          X.into == [[findfirst(==(b), blocks) for b in L.into[f]]
                     for f in families]
    @test X.instances == L.instances[families] &&
          X.stores == L.stores[families] &&
          [x.label for x in X.families] == [L.families[f].label
                                            for f in families] &&
          all(typeof(X.families[g].update!) ==
              typeof(L.families[f].update!) for (g, f) in enumerate(families))
    M = length(L.representatives)
    MX = length(X.representatives)
    λL, νL = carried[1:MX], carried[MX+1:end] .- M
    @test all(sameStructure(X.representatives[j], L.representatives[i])
              for (j, i) in enumerate(λL))
    @test all(sameStructure(X.compressed[j], L.compressed[i])
              for (j, i) in enumerate(νL))
    @test X.written == L.written[λL] && X.folded == L.folded[νL] &&
          activeMultipliers(X) == activeMultipliers(L)[carried]
    @test all(onDevice(Quadratics._deviceArray(R))
              for R in X.representatives)
    @test all(Q === nothing || onDevice(Quadratics._deviceArray(Q))
              for Q in X.compressed)

    # The slots: every slot's multipliers, the current one, new stages.
    @test length(X.evalSlots) == length(L.evalSlots) &&
          all(multipliers(X, k) == multipliers(L, k)[carried]
              for k in eachindex(L.evalSlots)) &&
          currentEvalSlot(X) == currentEvalSlot(L)
    @test all(s.stage === :multipliers && s.definiteness === :unverified
              for s in X.evalSlots) && X.wallChanges == 1
    @test length(X.workspaces) == length(L.workspaces) &&
          X.solveMethod == L.solveMethod && X.eigenMethod == L.eigenMethod &&
          X.blockPath == L.blockPath

    # The wall sources: rows of L's on the blocks kept, to the last bit
    # where L's direction has no weight elsewhere; otherwise renormalized,
    # with μŵ kept to rounding.
    (ŴX, μX), (ŴL, μL) = wallSources(X), wallSources(L)
    @test onDevice(ŴX) && size(ŴX, 2) == K
    rows, others = blockRows(L, blocks),
                   blockRows(L, setdiff(1:blockCount(L.objective), blocks))
    ŴX, ŴL = Array(ŴX), Array(ŴL)
    for (j, k) in enumerate(sources)
        if all(iszero, ŴL[others, k])
            @test isequal(ŴX[:, j], ŴL[rows, k]) && isequal(μX[j], μL[k])
        else
            w, wL = big(μX[j]) .* big.(ŴX[:, j]),
                    big(μL[k]) .* big.(ŴL[rows, k])
            @test norm(w - wL) <= tol * norm(wL) &&
                  within(norm(big.(ŴX[:, j])), 1; rtol = tol)
        end
    end

    # The barrier model's options, L's but for the budget, the one it has
    # reached, and the memory's capacity, at most the rows kept; and a new
    # model on the sources carried.
    if L.barrier !== nothing
        bX, bL = X.barrier, L.barrier
        @test all(name -> name in (:budget, :memoryCapacity) ||
                          sameStructure(getfield(bX.configuration, name),
                                        getfield(bL.configuration, name)),
                  fieldnames(BarrierOptions))
        @test bX.configuration.memoryCapacity ==
              min(bL.configuration.memoryCapacity, X.objective.n) &&
              bX.configuration.reserve == bL.configuration.reserve &&
              barrierBudget(X) == barrierBudget(L) &&
              size(bX.memory) == (X.objective.n,
                                  bX.configuration.memoryCapacity) &&
              bX.columns == K && length(bX.states) == K
    end

    # Values against the dense reference, slot by slot: the assembled
    # quadratic entry by entry to its assembly's rounding, then the dual's
    # moments and certificates, the gradient, the point errors and the
    # pairings to the solve's (κ times ε, 10³ for the sizes and the sums).
    pieces = exactly(() -> lagrangianPieces(L), T)
    for k in eachindex(L.evalSlots)
        m = multipliers(L, k)
        ref = exactly(() -> retractionReference(L, pieces, blocks, families,
                                                sources, m), T)
        assemble!(X, k)
        q = quadratic(X, k)
        Q, MQ = denseHomogeneous(isMixed(q) ? Quadratics._realification(q) :
                                              q)
        @test all(abs.(Q .- ref.Q) .<= tol .* (MQ .+ ref.M))
        solve!(X, k)
        c = certificates(X, k)
        x, Ŷ = moments(X, k)
        @test onDevice(x) && onDevice(Ŷ)
        bound = tol * ref.κ
        @test norm(big.(Array(x)) - ref.x) <= bound * norm(ref.x)
        Y = big.(Array(Ŷ)) .* big.(μX)'
        @test norm(Y - ref.Y) <= bound * norm(ref.Y)
        P₀, M₀ = momentPairings((ref.Q, ref.M), ref.x, ref.Y)
        @test within(c.rawDual, ref.dual; atol = bound * M₀[1, 1])
        @test within(c.energy, ref.energy;
                     atol = bound * sum(abs.(ref.W) .* abs.(ref.Y)))
        # The gradient: pair(R_j, x, Y) for each active multiplier.
        gX = gradient!(zeros(RealT, length(carried)), X, k)
        keep = ref.keep
        for (j, i) in enumerate(carried)
            if activeMultipliers(L)[i]
                P, MP = momentPairings((pieces[2][i][1][keep, keep],
                                        pieces[2][i][2][keep, keep]),
                                       ref.x, ref.Y)
                @test within(gX[j], sum(P[l, l] for l in axes(P, 1));
                             atol = bound * sum(MP))
            else
                @test iszero(gX[j])
            end
        end
        # The point errors and pairings of each family, against its
        # underlying constraints'.
        for (g, f) in enumerate(families)
            nf = L.families[f].count
            E = Array(errors!(B.to(zeros(RealT, nf, 1 + K)), X, k, g))
            Pf = Array(pairings!(B.to(zeros(RealT, nf, 1 + K, 1 + K)), X, k,
                                 g))
            for (i, qᵢ) in enumerate(underlying[f])
                piece = exactly(() -> placedPiece(qᵢ, L.objective.layout,
                                                  L.into[f]), T)
                P, MP = momentPairings((piece[1][keep, keep],
                                        piece[2][keep, keep]), ref.x, ref.Y)
                @test all(abs.(big.(Pf[i, :, :]) .- P) .<= bound .* MP)
                @test all(abs.(big.(E[i, :]) .- [P[l, l] for l in 1:1+K]) .<=
                          bound .* [MP[l, l] for l in 1:1+K])
            end
        end
    end
    return nothing
end

# Four blocks of 3, 2, 4 and 2 coordinates, an objective with every part
# a Lagrangian's carries (a diagonal in parts with offsets, groups on every
# block, on blocks 1 and 3, on block 4 alone and on 2 and 4, couplings
# between neighbours and from block 4 to block 1), A ≻ 0 by a margin; and a
# family of each built-in structure, over one block or several placed out
# of order: a diagonal family on block 2 given in another element type, a
# product family written on block 3 with its fixed side on blocks 1 and 3,
# squared differences on blocks 4 and 2 (a pointwise family of ones), a
# pointwise family with every datum on 2 and 4 and a scalar constraint on 3
# and 1. Returns the objective, the families' makers (weights ↦ family) and
# their underlying constraints, the makers with unit weights.
function fourBlockProgram(rng, T)
    RealT = real(T)
    sizes, n = [3, 2, 4, 2], 11
    objective = Quadratic{T}(
        n; c = randn(rng), b = rnd(rng, T, n), blockSizes = sizes,
        D = [OffsetDiagonal(RealT.(6 .+ rand(rng, n)), rnd(rng, T, n)),
             OffsetDiagonal(RealT.(1 .+ rand(rng, n)), rnd(rng, T, n);
                            support = [3, 4])],
        lowRank = [LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                           RealT[1 1//5; 1//5 1//2]),
                   LowRank(rnd(rng, T, 7, 2) ./ 2, rnd(rng, T, 2),
                           RealT[1 0; 0 -1] ./ 4; support = [1, 3]),
                   LowRank(rnd(rng, T, 2, 1), rnd(rng, T, 1),
                           ones(RealT, 1, 1); support = [4]),
                   LowRank(rnd(rng, T, 4, 1), rnd(rng, T, 1),
                           ones(RealT, 1, 1); support = [2, 4])],
        couplings = [PointwiseCoupling(1, 2, [1, 3], [2, 1],
                                       rnd(rng, T, 2) ./ 2),
                     PointwiseCoupling(2, 3, [1, 2], [4, 1],
                                       rnd(rng, T, 2) ./ 2),
                     PointwiseCoupling(3, 4, [2, 3], [1, 2],
                                       rnd(rng, T, 2) ./ 2),
                     PointwiseCoupling(4, 1, [1], [3], rnd(rng, T, 1) ./ 2)])
    # The diagonal family's data in another type, adopted in T's.
    S = T <: Complex ? RealT : Float32
    b₁ = rnd(rng, S, 2)
    diagonal(r) = DiagonalFamily{S}(-ones(S, 2), b₁, ones(S, 2);
                                    label = :inequality, into = [2],
                                    weights = r)
    s₂, t₂, a₂ = rnd(rng, T, 4), rnd(rng, T, 4), rnd(rng, T, 7)
    product(r) = ProductFamily{T}(s₂, t₂, a₂, T(3 // 10);
                                  label = :inequality, blockSizes = [3, 4],
                                  written = [2], into = [1, 3], weights = r)
    fields = T <: Complex ? [:complex, :complex] : [:real, :real]
    # −|uᵢ − vᵢ|² for the coordinates of two blocks: a pointwise family of
    # ones (a `DifferenceFamily` until that structure was retired on
    # 2026-12-21).
    difference(r) = PointwiseFamily{T}(2; fields,
                                       d = [RealT(1), RealT(1)],
                                       couplings = [(1, 2) => -ones(T, 2)],
                                       label = :equality, into = [4, 2],
                                       weights = r)
    c₄, b₄, ξ₄ = rnd(rng, RealT, 2), [rnd(rng, T, 2), rnd(rng, T, 2)],
                 rnd(rng, T, 2) ./ 4
    pointwise(r) = PointwiseFamily{T}(2; fields, c = c₄, b = b₄,
                                      d = [RealT(1 // 4), RealT(1 // 2)],
                                      couplings = [(1, 2) => ξ₄],
                                      label = :equality, into = [2, 4],
                                      weights = r)
    q₅ = Quadratic{T}(7; c = 1, D = RealT.(rand(rng, 7)),
                      lowRank = LowRank(rnd(rng, T, 7, 1), rnd(rng, T, 1),
                                        ones(RealT, 1, 1)),
                      blockSizes = [4, 3])
    scalar(_) = ScalarConstraint(q₅; label = :inequality, into = [3, 1])
    makers = [diagonal, product, difference, pointwise, scalar]
    unit(i, k) = [j == i ? 1.0 : 0.0 for j in 1:k]
    underlying = [[maker(unit(i, count)).representative for i in 1:count]
                  for (maker, count) in zip(makers, [2, 4, 2, 2, 1])]
    return objective, makers, underlying
end

# The Lagrangian of fourBlockProgram on B's device: two instances of the
# first two families and two stores of the first and the fourth, second
# instances written, one folded into its second store and the fourth family
# folded, distinct multipliers in three slots (the second current), three
# wall sources (one on every block, one on blocks 2 and 4, one on 1 and 3)
# in room for four, and a barrier model at a budget it has reached.
function fourBlockLagrangian(rng, T, B; barrier = true)
    RealT = real(T)
    objective, makers, underlying = fourBlockProgram(rng, T)
    weights(k) = 0.5 .+ rand(rng, k)
    L = Lagrangian(B.to(objective),
                   [maker(weights(k))
                    for (maker, k) in zip(makers, [2, 4, 2, 2, 1])];
                   multipliers = [0.4, 0.05, 0.2, 0.1, 0.05],
                   instances = [2, 2, 1, 1, 1], stores = [2, 1, 1, 2, 1],
                   evalSlots = 3, wallCapacity = 4)
    updateRepresentative!(L, 1, weights(2); instance = 2)
    updateRepresentative!(L, 2, weights(4); instance = 2)
    compress!(L; instances = [1 => (2 => 2)])
    compress!(L; families = [4])
    updateRepresentative!(L, 3, weights(2))
    m = multipliers(L, 1)
    m[L.offsets[1] .+ (1:2)] .= [0.4, 0.1]
    m[L.offsets[2] + 2] = 0.03
    m[L.offsets[4] + 1] = 0.08
    for k in 1:3
        setMultipliers!(L, k, m .* (1 + k // 10))
    end
    accept!(L, 2)
    n = objective.n
    rows(blocks) = blockRows(L, blocks)
    directions = [rnd(rng, T, n), zeros(T, n), zeros(T, n)]
    directions[2][rows([2, 4])] .= rnd(rng, T, 4)
    directions[3][rows([1, 3])] .= rnd(rng, T, 7)
    for (w, μ) in zip(directions, (0.3, 0.2, 0.1))
        addWallSource!(L, B.to(w); μ)
    end
    if barrier
        setBarrier!(L, BarrierOptions(; budget = 0.5, memoryCapacity = 8,
                                      reserve = 1))
        shrinkWalls!(L, 0.5)                 # the budget reached: 0.25
    end
    return L, makers, underlying
end

@testset "retracting a Lagrangian against the dense reference \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(7105)
    L, makers, underlying = fourBlockLagrangian(rng, T, B)
    @test eltype(L.representatives[1]) == T
    # Blocks removed before the families' blocks, between them, and kept in
    # another order; every block, in order and reversed. Each retraction is a
    # structure of its own to compile, so outside the extended tier two of them
    # run: blocks kept in another order with one removed between, and two blocks
    # of which the first comes last.
    for blocks in (EXTENDED ? ([2, 3, 4], [4, 2], [3, 1, 4], [1, 3],
                               [1, 2, 3, 4], [4, 3, 2, 1]) :
                              ([3, 1, 4], [4, 2]))
        families = [f for f in eachindex(L.families)
                    if all(in(blocks), L.into[f])]
        Ŵ = Array(wallSources(L)[1])
        sources = [k for k in axes(Ŵ, 2)
                   if any(!iszero, Ŵ[blockRows(L, blocks), k])]
        rows = length(blockRows(L, blocks))
        X = retract(L, blocks; wallSources = sources,
                    wallCapacity = min(4, rows - 1))
        checkRetraction(L, X, blocks, families, sources, underlying, B, T)
    end
end

# A mixed layout of four blocks of two coordinates, real, complex, complex
# and real (12 rows), an objective across the fields (a diagonal per
# coordinate, a complex group on every block, one on the complex blocks and
# a real one on block 4, couplings between neighbours and between the real
# blocks), A ≻ 0 by a margin; and families of each kind: a real diagonal
# family on block 1 (on rows), a complex one on block 3, complex squared
# differences on blocks 3 and 2 (a pointwise family of ones), a complex
# product family on blocks 2 and 3 (these three on coordinates), a mixed
# pointwise family on blocks 3 and 4 and a mixed scalar constraint on
# blocks 4 and 2 (on rows). Returns what fourBlockProgram returns, and the
# families' counts n_f.
function mixedProgram(rng, T)
    C = complex(T)
    sizes, fields = [2, 2, 2, 2], [:real, :complex, :complex, :real]
    objective = Quadratic{T}(
        12; c = randn(rng), b = rnd(rng, T, 12),
        D = T.(5 .+ rand(rng, 8)),
        lowRank = [LowRank(rnd(rng, C, 8, 1) ./ 2, rnd(rng, C, 1),
                           fill(T(1 // 2), 1, 1)),
                   LowRank(rnd(rng, C, 4, 1) ./ 2, rnd(rng, C, 1),
                           fill(-T(1 // 5), 1, 1); support = [2, 3]),
                   LowRank(rnd(rng, T, 2, 1), rnd(rng, T, 1),
                           ones(T, 1, 1); support = [4])],
        couplings = [PointwiseCoupling(1, 2, [1, 2], [2, 1],
                                       rnd(rng, C, 2) ./ 2),
                     PointwiseCoupling(2, 3, rnd(rng, C, 2) ./ 2),
                     PointwiseCoupling(3, 4, [1], [2], rnd(rng, C, 1) ./ 2),
                     PointwiseCoupling(1, 4, [2], [1], rnd(rng, T, 1) ./ 2)],
        blockSizes = sizes, fields)
    b₁, b₂ = rnd(rng, T, 2), rnd(rng, C, 2) ./ 4
    realDiagonal(r) = DiagonalFamily{T}(zeros(T, 2), b₁, ones(T, 2);
                                        label = :equality, into = [1],
                                        weights = r)
    complexDiagonal(r) = DiagonalFamily{C}(-ones(T, 2), b₂, ones(T, 2);
                                           label = :inequality, into = [3],
                                           weights = r)
    # −|uᵢ − vᵢ|² for the coordinates of the two complex blocks: a pointwise
    # family of ones (a `DifferenceFamily` until 2026-12-21).
    difference(r) = PointwiseFamily{C}(2; fields = [:complex, :complex],
                                       d = [T(1), T(1)],
                                       couplings = [(1, 2) => -ones(C, 2)],
                                       label = :equality, into = [3, 2],
                                       weights = r)
    s, t, a = rnd(rng, C, 2), rnd(rng, C, 2), rnd(rng, C, 4)
    product(r) = ProductFamily{C}(s, t, a, C(1 // 2); label = :equality,
                                  blockSizes = [2, 2], written = [1],
                                  into = [2, 3], weights = r)
    c₅, ξ₅ = rnd(rng, T, 2), rnd(rng, C, 2) ./ 4
    b₅ = [rnd(rng, C, 2), rnd(rng, T, 2)]
    pointwise(r) = PointwiseFamily{T}(2; fields = [:complex, :real], c = c₅,
                                      b = b₅, d = [T(1 // 2), T(1 // 4)],
                                      couplings = [(1, 2) => ξ₅],
                                      label = :equality, into = [3, 4],
                                      weights = r)
    q₆ = Quadratic{T}(6; c = 1, b = rnd(rng, T, 6), D = T.(rand(rng, 4)),
                      blockSizes = [2, 2], fields = [:real, :complex])
    scalar(_) = ScalarConstraint(q₆; label = :inequality, into = [4, 2])
    makers = [realDiagonal, complexDiagonal, difference, product, pointwise,
              scalar]
    counts = [2, 2, 2, 2, 2, 1]
    unit(i, k) = [j == i ? 1.0 : 0.0 for j in 1:k]
    underlying = [[maker(unit(i, count)).representative for i in 1:count]
                  for (maker, count) in zip(makers, counts)]
    return objective, makers, underlying, counts
end

DEBUGGING &&
@testset "retracting a mixed Lagrangian against the dense reference \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(7106)
    objective, makers, underlying, counts = mixedProgram(rng, T)
    weights(k) = 0.5 .+ rand(rng, k)
    L = Lagrangian(B.to(objective),
                   [maker(weights(k)) for (maker, k) in zip(makers, counts)];
                   multipliers = [0.2, 0.1, 0.05, 0.05, 0.1, 0.05],
                   instances = [1, 2, 1, 2, 1, 1], stores = [1, 2, 1, 1, 1, 1],
                   evalSlots = 2, wallCapacity = 3)
    @test isMixed(L.objective) &&
          [Quadratics._familyOnCoordinates(L, f) for f in 1:6] ==
          [false, true, true, true, false, false]
    updateRepresentative!(L, 2, weights(2); instance = 2)
    updateRepresentative!(L, 4, weights(2); instance = 2)
    compress!(L; instances = [2 => (2 => 2)])
    m = multipliers(L, 1)
    m[L.offsets[2] + 2] = 0.07
    setMultipliers!(L, 1, m)
    setMultipliers!(L, 2, m .* 1.1)
    n, rows = 12, blocks -> blockRows(L, blocks)
    directions = [rnd(rng, T, n), zeros(T, n), zeros(T, n)]
    directions[2][rows([2, 3])] .= rnd(rng, T, 8)
    directions[3][rows([1, 4])] .= rnd(rng, T, 4)
    for (w, μ) in zip(directions, (0.3, 0.2, 0.1))
        addWallSource!(L, B.to(w); μ)
    end
    # The real block removed before the others, the complex blocks alone and
    # reordered, a complex block removed between, the real blocks alone (the
    # first and the last outside the extended tier: both fields kept, and the
    # real blocks alone, reordered).
    for blocks in (EXTENDED ? ([2, 3, 4], [3, 2], [1, 4, 3], [4, 1]) :
                              ([2, 3, 4], [4, 1]))
        families = [f for f in eachindex(L.families)
                    if all(in(blocks), L.into[f])]
        Ŵ = Array(wallSources(L)[1])
        sources = [k for k in axes(Ŵ, 2) if any(!iszero, Ŵ[rows(blocks), k])]
        X = retract(L, blocks; wallSources = sources)
        @test isMixed(X.objective) &&
              X.objective.layout.fields == L.objective.layout.fields[blocks]
        @test [Quadratics._familyOnCoordinates(X, g)
               for g in eachindex(families)] ==
              [Quadratics._familyOnCoordinates(L, f) for f in families]
        checkRetraction(L, X, blocks, families, sources, underlying, B, T)
    end
end

# The program of `ruleQuadratic` with a port rule on block 1 (4
# coordinates), coupled on its two ports to blocks 2 and 3, a chain to
# block 4, and groups on every block, on 1 and 3 and on 2 and 3, its
# diagonals shifted for A ≻ 0; a binary family on block 2 and a product
# family on blocks 1 and 3.
function ruleProgram(rng, T)
    objective = ruleQuadratic(rng, T; kind = :ports, m = 4, n₂ = 3, n₃ = 3,
                              n₄ = 2, shift = 12.0)
    binary(r) = binaryFamily(T, 3; weights = r, into = [2])
    s, t, a = rnd(rng, T, 3), rnd(rng, T, 3), rnd(rng, T, 7)
    product(r) = ProductFamily{T}(s, t, a, T(1 // 4); label = :inequality,
                                  blockSizes = [4, 3], written = [2],
                                  into = [1, 3], weights = r)
    unit(i, k) = [j == i ? 1.0 : 0.0 for j in 1:k]
    makers = [binary, product]
    underlying = [[maker(unit(i, 3)).representative for i in 1:3]
                  for maker in makers]
    return objective, makers, underlying
end

DEBUGGING &&
@testset "retracting a Lagrangian with a rule part ($(B.name), $T)" for
        B in BACKENDS, T in B.eltypes
    rng = Xoshiro(7107)
    objective, makers, underlying = ruleProgram(rng, T)
    L = Lagrangian(B.to(objective),
                   [maker(0.5 .+ rand(rng, 3)) for maker in makers];
                   multipliers = [0.3, 0.05], evalSlots = 2,
                   wallCapacity = 2, solveMethod = DirectSolve(T))
    addWallSource!(L, B.to(rnd(rng, T, objective.n)); μ = 0.2)
    setMultipliers!(L, 2, multipliers(L, 1) .* 1.2)
    # The rule's block kept with the product family's, in another order;
    # the rule's block alone (in the extended tier); the rule left with its
    # block.
    for blocks in (EXTENDED ? ([3, 1], [1], [2, 4]) : ([3, 1], [2, 4]))
        families = [f for f in eachindex(L.families)
                    if all(in(blocks), L.into[f])]
        X = retract(L, blocks)
        ruled = 1 in blocks
        at = findfirst(==(1), blocks)
        @test ruled ? only(X.objective.rules).blocks == (at:at) &&
                      only(X.objective.rules).rule ===
                      only(L.objective.rules).rule :
                      X.objective.rules === nothing
        checkRetraction(L, X, blocks, families, [1], underlying, B, T)
    end
end

# The element types of the arrays a value holds, field by field (the
# families' functions hold their data in such fields), and whether every
# such array satisfies `onDevice`.
function floatArrays(x, found = Any[])
    # A Diagonal is looked into, its vector of entries the array.
    if x isa AbstractArray{<:Union{AbstractFloat, Complex}} &&
       !(x isa Diagonal)
        push!(found, x)
    elseif x isa AbstractArray && !(x isa AbstractArray{<:Number})
        foreach(y -> floatArrays(y, found), x)
    elseif x isa Tuple
        foreach(y -> floatArrays(y, found), x)
    elseif isstructtype(typeof(x)) && !(x isa Number || x isa Type ||
                                         x isa Function && nfields(x) == 0)
        foreach(i -> isdefined(x, i) && floatArrays(getfield(x, i), found),
                1:nfields(x))
    end
    return found
end

DEBUGGING &&
@testset "retracting into the objective's element type and device \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # A Lagrangian on the host (its diagonal family given in another type
    # than its objective's, and adopted), retracted with an objective in
    # single precision on B's device: everything carried is in that type
    # and on that device, as embed carries it.
    rng = Xoshiro(7108)
    host = BACKENDS[1]
    L, _, underlying = fourBlockLagrangian(rng, T, host)
    S = T <: Complex ? ComplexF32 : Float32
    onDevice(a) = B.name == "CPU" || a isa B.array
    for blocks in (EXTENDED ? ([2, 3, 4], [3, 1, 4]) : ([3, 1, 4],))
        families = [f for f in eachindex(L.families)
                    if all(in(blocks), L.into[f])]
        Ŵ = Array(wallSources(L)[1])
        sources = [k for k in axes(Ŵ, 2)
                   if any(!iszero, Ŵ[blockRows(L, blocks), k])]
        objective = B.to(Quadratics._asEltype(S, retract(L.objective,
                                                          blocks)))
        X = retract(L, blocks; objective, wallSources = sources)
        @test eltype(X.objective) == S && X isa Lagrangian{S, real(S)}
        for R in X.representatives
            @test eltype(R) == S && onDevice(Quadratics._deviceArray(R))
        end
        for Q in X.compressed
            @test Q === nothing ||
                  (eltype(Q) == S && onDevice(Quadratics._deviceArray(Q)))
        end
        # The families' functions hold their data in S's precision, on the
        # device.
        for family in X.families
            arrays = floatArrays((family.update!, family.errors!))
            @test all(a -> real(eltype(a)) == real(S) && onDevice(a), arrays)
        end
        (ŴX, μX), (ŴL, μL) = wallSources(X), wallSources(L)
        @test eltype(ŴX) == S && onDevice(ŴX) && eltype(μX) == real(S)
        @test all(s -> eltype(s.x) == S && onDevice(s.x) && onDevice(s.Ŷ),
                  X.evalSlots)
        @test eltype(X.barrier.memory) == S
        # Values: each slot's assembled quadratic is the reference rounded
        # to S, and the sources μŵ are L's to S's rounding.
        pieces = lagrangianPieces(L)
        for k in eachindex(L.evalSlots)
            ref = retractionReference(L, pieces, blocks, families, sources,
                                      multipliers(L, k))
            assemble!(X, k)
            Q, MQ = denseHomogeneous(quadratic(X, k))
            @test all(abs.(Q .- ref.Q) .<= tolerance(S) .* (MQ .+ ref.M))
            solve!(X, k)
            @test within(certificates(X, k).rawDual, ref.dual;
                         atol = tolerance(S) * ref.κ *
                                momentPairings((ref.Q, ref.M), ref.x,
                                               ref.Y)[2][1, 1])
            W = big.(Array(ŴX)) .* big.(μX)'
            @test norm(W - ref.W) <= tolerance(S) * norm(ref.W)
        end
    end
end

# Whether X is L, field by field: the objective `objective` (L's as the
# retraction stores it), the families and their functions, the
# representatives, stores, folds, multipliers of every slot, the wall
# sources and their room, the methods and the barrier model's options, all
# bit for bit.
function sameLagrangian(X, L; objective = L.objective)::Bool
    same(a, b) = sameStructure(a, b)
    return same(X.objective, objective) &&
           all(typeof(a) == typeof(b) && same(a.representative,
                                               b.representative)
               for (a, b) in zip(X.families, L.families)) &&
           length(X.families) == length(L.families) &&
           X.into == L.into && X.instances == L.instances &&
           X.stores == L.stores &&
           all(same(a, b) for (a, b) in zip(X.representatives,
                                            L.representatives)) &&
           all(same(a, b) for (a, b) in zip(X.compressed, L.compressed)) &&
           X.written == L.written && X.folded == L.folded &&
           length(X.evalSlots) == length(L.evalSlots) &&
           all(isequal(multipliers(X, k), multipliers(L, k))
               for k in eachindex(L.evalSlots)) &&
           X.current == L.current &&
           wallCapacity(X) == wallCapacity(L) &&
           isequal(Array(wallSources(X)[1]), Array(wallSources(L)[1])) &&
           isequal(wallSources(X)[2], wallSources(L)[2]) &&
           length(X.workspaces) == length(L.workspaces) &&
           X.solveMethod == L.solveMethod && X.eigenMethod == L.eigenMethod &&
           X.blockPath == L.blockPath &&
           (L.barrier === nothing ? X.barrier === nothing :
            sameOptions(X.barrier.configuration, L.barrier.configuration) &&
            barrierBudget(X) == barrierBudget(L))
end

# Whether two BarrierOptions are the same but for the budget, which a
# carried model takes at the value it has reached (barrierBudget).
sameOptions(a, b)::Bool =
    all(name -> name === :budget || sameStructure(getfield(a, name),
                                                  getfield(b, name)),
        fieldnames(typeof(a)))

# Whether the certificates of slot k of X and L, once solved, agree: bit
# for bit where the dense routines round alike for any storage (faer, and
# the device), to rounding on LAPACK (onFaer).
function sameCertificates(X, L, k, B, T)::Bool
    a, b = solved!(X, k), solved!(L, k)
    names = (:dual, :rawDual, :energy, :penalizedDual, :shor, :gap,
             :pointErrors)
    (B.name != "CPU" || onFaer()) &&
        return all(name -> isequal(getfield(a, name), getfield(b, name)),
                   names)
    return all(name -> within(getfield(a, name), getfield(b, name);
                              rtol = tolerance(T),
                              atol = tolerance(T) * b.dualScale), names)
end

DEBUGGING &&
@testset "retraction and embedding undo each other ($(B.name), $T)" for
        B in BACKENDS, T in B.eltypes
    # Embedding then retracting gives L back, and retracting then
    # embedding and retracting again gives the retraction back: in
    # structure and in every value bit for bit (the objective as a sum
    # stores it, which for a quadratic without fields is itself), and so
    # the certificates once solved.
    rng = Xoshiro(7109)
    L, _, _ = fourBlockLagrangian(rng, T, B)
    sizes, _, into = largerLayout(rng, L.objective)
    aux = DiagonalFamily(zeros(real(T), 2), zeros(T, 2), ones(real(T), 2);
                         label = :equality, into = [1])
    E = embed(L, sizes, into; families = [aux], multipliers = [1.0])
    X = retract(E, into)
    @test sameLagrangian(X, L)
    @test all(sameCertificates(X, L, k, B, T) for k in 1:3)
    # Retract, embed back onto L's layout, retract again.
    blocks = [4, 2]
    Ŵ = Array(wallSources(L)[1])
    sources = [k for k in axes(Ŵ, 2)
               if any(!iszero, Ŵ[blockRows(L, blocks), k])]
    R = retract(L, blocks; wallSources = sources, wallCapacity = 3)
    back = embed(R, L.objective.layout.sizes, blocks)
    @test sameLagrangian(retract(back, blocks), R)
    # The embedding holds R's sources padded with zeros, and its
    # quadratic is R's on the blocks kept and zero on the others but for
    # what R's constant holds.
    (Ŵb, μb), (ŴR, μR) = wallSources(back), wallSources(R)
    rows = blockRows(L, blocks)
    others = blockRows(L, [1, 3])
    @test isequal(μb, μR) && isequal(Array(Ŵb)[rows, :], Array(ŴR)) &&
          all(iszero, Array(Ŵb)[others, :])
    assemble!(back, 1)
    assemble!(R, 1)
    Qb, _ = denseHomogeneous(quadratic(back, 1))
    QR, _ = denseHomogeneous(quadratic(R, 1))
    keep = vcat(1, 1 .+ rows)
    @test Qb[keep, keep] == QR && all(iszero, Qb[1 .+ others, :])
end

DEBUGGING &&
@testset "retracting a mixed Lagrangian and embedding it back \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(7110)
    objective, makers, _, counts = mixedProgram(rng, T)
    L = Lagrangian(B.to(objective),
                   [maker(0.5 .+ rand(rng, k))
                    for (maker, k) in zip(makers, counts)];
                   multipliers = [0.2, 0.1, 0.05, 0.05, 0.1, 0.05],
                   instances = [1, 2, 1, 2, 1, 1], wallCapacity = 2)
    updateRepresentative!(L, 4, 0.5 .+ rand(rng, 2); instance = 2)
    compress!(L; families = [2])
    addWallSource!(L, B.to(rnd(rng, T, 12)); μ = 0.3)
    sizes, fields, into = largerLayout(rng, L.objective)
    E = embed(L, sizes, into; fields)
    K = blockCount(L.objective)
    own = embed(L.objective, [blockSize(L.objective, k) for k in 1:K], 1:K;
                fields = L.objective.layout.fields)
    X = retract(E, into)
    @test sameLagrangian(X, L; objective = own)
    @test all(sameCertificates(X, L, k, B, T) for k in 1:2)

    # A complex Lagrangian embedded among real blocks becomes mixed, and its
    # retraction onto its own blocks stays mixed: its families read their
    # blocks' coordinates, its directions are realified exactly (each
    # coordinate's real and imaginary parts on its two rows), its
    # multipliers are L's, and its certificates are L's to rounding.
    C = complex(T)
    Lc, _, _ = fourBlockLagrangian(rng, C, B; barrier = false)
    Kc = blockCount(Lc.objective)
    sizes = [2; [blockSize(Lc.objective, k) for k in 1:Kc]]
    fields = [:real; fill(:complex, Kc)]
    Ec = embed(Lc, sizes, 2:Kc+1; fields)
    Xc = retract(Ec, 2:Kc+1)
    @test isMixed(Xc.objective) && eltype(Xc.objective) == T &&
          all(f -> Quadratics._familyOnCoordinates(Xc, f),
              eachindex(Xc.families)) &&
          Xc.into == Lc.into
    @test all(isequal(multipliers(Xc, k), multipliers(Lc, k)) for k in 1:3)
    (ŴX, μX), (ŴL, μL) = wallSources(Xc), wallSources(Lc)
    ŴX, ŴL = Array(ŴX), Array(ŴL)
    @test isequal(μX, μL) && isequal(ŴX[1:2:end, :], real.(ŴL)) &&
          isequal(ŴX[2:2:end, :], imag.(ŴL))
    for k in 1:3
        a, b = solved!(Xc, k), solved!(Lc, k)
        for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                     :pointErrors)
            @test within(getfield(a, name), getfield(b, name);
                         rtol = tolerance(T),
                         atol = tolerance(T) * b.dualScale)
        end
    end
end

DEBUGGING &&
@testset "retracting a Lagrangian: what is chosen, copied and refused \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(7111)
    L, _, _ = fourBlockLagrangian(rng, T, B)
    F, K = length(L.families), blockCount(L.objective)
    # Every block, in order: L itself, a copy.
    X = retract(L, 1:K)
    @test sameLagrangian(X, L)
    @test X.objective !== L.objective &&
          all(a !== b for (a, b) in zip(X.representatives, L.representatives))
    # Changing the retraction leaves L as it was.
    before = (copy.(L.representatives),
              [Q === nothing ? nothing : copy(Q) for Q in L.compressed],
              [multipliers(L, k) for k in 1:3], Array(wallSources(L)[1]),
              wallSources(L)[2])
    updateRepresentative!(X, 1, rand(rng, 2); instance = 2)
    compress!(X; families = [2])
    setWallMagnitudes!(X, [1.0, 2.0, 3.0])
    removeWallSource!(X, 1)
    @test all(sameStructure(a, b)
              for (a, b) in zip(before[1], L.representatives)) &&
          all(sameStructure(a, b) for (a, b) in zip(before[2], L.compressed))
    @test [multipliers(L, k) for k in 1:3] == before[3] &&
          isequal(Array(wallSources(L)[1]), before[4]) &&
          wallSources(L)[2] == before[5]

    # Families chosen: none, and a subset in another order.
    Ŵ = Array(wallSources(L)[1])
    X = retract(L, [2, 4]; families = Int[], wallSources = [1, 2],
                wallCapacity = 2)
    @test isempty(X.families) && isempty(multipliers(X, 1))
    X = retract(L, [2, 4]; families = [4, 1], wallSources = [1, 2],
                wallCapacity = 2)
    @test X.into == [[1, 2], [1]] &&
          multipliers(X, 2) == multipliers(L, 2)[carriedIndices(L, [4, 1])]
    # Evaluation slots chosen, repeated: each its multipliers, the current
    # slot the first of L's current one.
    X = retract(L, [2, 4]; evalSlots = [2, 3, 2], wallSources = [1, 2],
                wallCapacity = 2)
    @test [multipliers(X, k) for k in 1:3] ==
          [multipliers(L, k)[carriedIndices(L, [1, 3, 4])] for k in (2, 3, 2)]
    @test currentEvalSlot(X) == 1
    # Without a barrier given, none; with other options given, those.
    X = retract(L, [2, 4]; wallSources = [1, 2], wallCapacity = 2,
                barrier = nothing, workspaces = 2, blockPath = :whole,
                solveMethod = DirectSolve(T; statusCounts = true))
    @test barrierModel(X) === nothing && length(X.workspaces) == 2 &&
          X.blockPath === :whole && X.solveMethod.statusCounts

    # With every default, the barrier model is carried at its budget: its
    # memory's capacity cut to the 4 rows kept, and the room for sources to
    # what that memory holds beside its reserve of 1, 3 of L's 4
    # (setBarrier! asks for memoryCapacity ≥ wallCapacity + reserve).
    X = retract(L, [2, 4]; wallSources = [1, 2])
    report = barrierReport(X)
    @test wallCapacity(X) == 3 && report.wallCapacity == 3 &&
          report.memoryCapacity == 4 && report.sources == 2 &&
          barrierBudget(X) == barrierBudget(L)
    # A capacity given is kept, and refused by setBarrier! where the memory
    # has no room for it.
    @test wallCapacity(retract(L, [2, 4]; wallSources = [1, 2],
                               wallCapacity = 2)) == 2
    @test_throws ArgumentError retract(L, [2, 4]; wallSources = [1, 2],
                                       wallCapacity = 4)
    # On block 2's two rows the memory holds one source beside its reserve:
    # one is carried in room for one, two are refused, and carried without
    # the model, in L's room.
    X = retract(L, [2]; wallSources = [2])
    @test wallCapacity(X) == 1 && barrierReport(X).memoryCapacity == 2 &&
          barrierReport(X).sources == 1
    @test_throws ArgumentError retract(L, [2]; wallSources = [1, 2])
    X = retract(L, [2]; wallSources = [1, 2], barrier = nothing)
    @test wallCapacity(X) == 4 && barrierModel(X) === nothing &&
          length(wallSources(X)[2]) == 2
    # A model given in place of the carried one sets the default room too.
    X = retract(L, [2, 4]; wallSources = [1, 2],
                barrier = BarrierOptions(; budget = 0.5, memoryCapacity = 4,
                                         reserve = 2))
    @test wallCapacity(X) == 2 && barrierReport(X).memoryCapacity == 4

    # The checks.
    @test_throws ArgumentError retract(L, Int[])
    @test_throws ArgumentError retract(L, [0])
    @test_throws ArgumentError retract(L, [K + 1])
    @test_throws ArgumentError retract(L, [2, 2])
    # The product family is on blocks 1 and 3; the families named once,
    # among L's.
    @test_throws ArgumentError retract(L, [1, 2]; families = [2],
                                       wallSources = [1, 3])
    @test_throws ArgumentError retract(L, 1:K; families = [1, 1])
    @test_throws ArgumentError retract(L, 1:K; families = [F + 1])
    @test_throws ArgumentError retract(L, 1:K; evalSlots = Int[])
    @test_throws BoundsError retract(L, 1:K; evalSlots = [4])
    @test_throws BoundsError retract(L, 1:K; wallSources = [0])
    @test_throws ArgumentError retract(L, 1:K; wallSources = [1, 2],
                                       wallCapacity = 1)
    # Source 3 is on blocks 1 and 3 alone.
    @test_throws ArgumentError retract(L, [2, 4]; wallCapacity = 2)
    @test_throws DimensionMismatch retract(
        L, [2, 4]; objective = retract(L.objective, [3, 1]),
        wallSources = [1, 2], wallCapacity = 2)
end
