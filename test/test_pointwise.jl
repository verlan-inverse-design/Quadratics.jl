# Tests for src/pointwise.jl: the structure of the pointwise part P = D + Ξ and
# its factorization P − σ = T D_T Tᴴ. The references are the dense P (from
# denseHomogeneous, in BigFloat) and its eigenvalues; every case checks the
# reconstruction T D_T Tᴴ = P − σ, the inertia, and the transforms by T.


# The dense pointwise part D + Ξ (BigFloat).
densePointwise(q) =
    -denseHomogeneous(
        Quadratic{eltype(q)}(
            q.n;
            D = adapt(Array, q).D,
            couplings = adapt(Array, q).couplings,
            blockSizes = q.layout.sizes))[1][
        2:end, 2:end]

# The dense T of a factorization, from applying it to the identity.
function denseT(q, factor)
    device = Quadratics._adaptorOf(first(q.couplings).ξ)
    return Array(Quadratics._transform(factor, q.pointwise,
                                       device(Matrix{eltype(q)}(I, q.n, q.n)),
                                       :multiply))
end

# Structures: pairs; chains across four blocks (components of 4, through the
# sparse factorization); a star (one block coupled to three others); random
# partial maps on three blocks, several on one pair (larger components, and
# some pairs); and all of them at once on a mixed layout.
function pointwiseCase(rng, T, kind)
    if kind === :pairs
        n = 12
        return Quadratic{T}(2n; D = Diagonal(randn(rng, 2n)),
                            couplings = PointwiseCoupling(1, 2, rnd(rng, T, n)),
                            blockSizes = [n, n])
    elseif kind === :chains
        w = 6
        return Quadratic{T}(4w; D = Diagonal(randn(rng, 4w)),
                            blockSizes = fill(w, 4),
                            couplings = [PointwiseCoupling(k, k + 1,
                                                           rnd(rng, T, w))
                                         for k in 1:3])
    elseif kind === :star
        w = 5
        return Quadratic{T}(4w; D = Diagonal(randn(rng, 4w)),
                            blockSizes = fill(w, 4),
                            couplings = [PointwiseCoupling(1, k,
                                                           rnd(rng, T, w))
                                         for k in 2:4])
    else
        m = 14
        couplings = [PointwiseCoupling(k, l, randperm(rng, m)[1:9],
                                       randperm(rng, m)[1:9], rnd(rng, T, 9))
                     for (k, l) in ((1, 2), (2, 3), (1, 3), (1, 2))]
        return Quadratic{T}(3m; D = Diagonal(randn(rng, 3m)),
                            blockSizes = fill(m, 3), couplings)
    end
end

# The shifts to test: 0, outside the spectrum, between eigenvalues, and within
# 1e-9 of eigenvalues (resolvable, but with tiny pivots); a sample of them
# outside the extended tier.
function testShifts(P)
    λ = eigvals(Hermitian(ComplexF64.(P)))
    gaps = (λ[1:end-1] .+ λ[2:end]) ./ 2
    EXTENDED && return vcat(0.0, λ[1] - 1, λ[end] + 1, gaps[1:3:end],
                λ[2:5:end] .+ 1e-9)
    return vcat(0.0, λ[1] - 1, λ[end] + 1, gaps[[1, end]],
                λ[[2, end ÷ 2]] .+ 1e-9)
end

# Check a factorization at σ against the dense P: reconstruction, inertia (at
# shifts resolvable at tolerance·‖P‖), and the four transforms.
function checkFactorization(q, σ; method = PointwiseFactorization(),
                            tolerance = 100 * eps(real(eltype(q))))
    P = densePointwise(q) - big(σ) * I
    factor = Quadratics._factorPointwise(q, σ, method)
    Tm = denseT(q, factor)
    d = Array(factor.d)
    scale = Float64(opnorm(Float64.(real.(P)) + im * Float64.(imag.(P))))
    @test Float64(norm(big.(Tm) * Diagonal(big.(d)) * big.(Tm)' - P)) <=
          tolerance * max(scale, 1)
    @test factor.backwardError <= tolerance
    exact = eigvals(Hermitian(ComplexF64.(P)))
    if minimum(abs, exact) > 1e3 * tolerance * scale
        # The inertia of D_T is that of P − σ.
        @test (count(>(0), d), count(<(0), d), count(iszero, d)) ==
              (count(>(0), exact), count(<(0), exact), 0)
    end
    rng = Xoshiro(1)
    device = Quadratics._adaptorOf(first(q.couplings).ξ)
    X = rnd(rng, eltype(q), q.n, 2)
    Xd = device(X)
    for (which, expected) in
        ((:inverse, Tm \ X), (:inverseAdjoint, Tm' \ X), (:multiply, Tm * X),
         (:adjoint, Tm' * X))
        Y = Quadratics._transform(factor, q.pointwise, Xd, which)
        @test device === Array || Y isa device
        @test Array(Y) ≈ expected rtol = 1e4 * tolerance
    end
    # Vectors go through the same paths as matrices.
    @test Array(Quadratics._transform(factor,
                                      q.pointwise,
                                      device(X[:, 1]),
                                      :inverse)) ≈
          Tm \ X[:, 1] rtol = 1e4 * tolerance
    return factor
end

@testset "pointwise: structure" begin
    rng = Xoshiro(30)
    # Components {1, 4, 6} (a chain across three blocks, closed by a second
    # coupling on one pair) and the pair {2, 5}; coordinate 3 is uncoupled.
    sizes = [3, 2, 1]
    # 1–4, 2–5
    couplings = [PointwiseCoupling(1, 2, [1, 2], [1, 2], [0.5, 0.25]),
                 PointwiseCoupling(2, 3, [1], [1], [0.125])]               # 4–6
    q = Quadratic(6; D = Diagonal(collect(1.0:6)), couplings,
                  blockSizes = sizes,
                  lowRank = [LowRank(randn(rng, 3), 1.0, 1.0; support = [1]),
                             LowRank(randn(rng, 1), 1.0, 1.0; support = [3])])
    structure = q.pointwise
    @test structure isa PointwiseStructure && structure.largest == 3
    @test Array(structure.pairs.first) == [2] &&
          Array(structure.pairs.second) == [5]
    @test sort(structure.sparse.coordinates) == [1, 4, 6] &&
          structure.sparse.components == 1
    @test sprint(show, structure) ==
          "PointwiseStructure(1 pairs, 1 larger components; largest 3)"
    @test occursin("2 pointwise couplings (largest component 3)",
                   sprint(show, q))
    # Every variable is eliminated in exactly one front, children before
    # parents.
    fronts = structure.sparse.fronts
    @test sort(reduce(vcat, [f.columns for f in fronts])) == 1:3
    @test all(f.parent == 0 || f.parent > i for (i, f) in enumerate(fronts))
    # Closures: block 1 shares components with blocks 2 and 3; block 3 with 1
    # and 2.
    @test [c.support for c in structure.closures] == [[1, 2, 3], [1, 2, 3]]
    @test !structure.closures[1].trivial
    # Without couplings there is no structure; a group away from them is
    # trivial.
    @test Quadratic(4; D = ones(4), blockSizes = [2, 2]).pointwise === nothing
    apart = Quadratic(7; D = ones(7),
                      couplings = PointwiseCoupling(1, 2, [0.5, 0.5]),
                      lowRank = LowRank(randn(rng, 3), 1.0, 1.0; support = [3]),
                      blockSizes = [2, 2, 3])
    @test only(apart.pointwise.closures).trivial &&
          only(apart.pointwise.closures).support == [3]
    # The method's threshold.
    @test PointwiseFactorization().pivotThreshold ≈ (1 + sqrt(17)) / 8
    @test_throws ArgumentError PointwiseFactorization(; pivotThreshold = 0)
    @test_throws ArgumentError PointwiseFactorization(; pivotThreshold = 1.5)
end

@testset "pointwise: factorization against dense \
          references ($(B.name), $T)" for B in BACKENDS,
                                          T in machineTypes(B)
    rng = Xoshiro(31)
    for kind in (:pairs, :chains, :star, :random)
        q = B.to(pointwiseCase(rng, T, kind))
        for σ in testShifts(densePointwise(q))
            checkFactorization(q, σ)
        end
    end
end

@testset "pointwise: groups in the factor basis" begin
    # T⁻¹E_gU_g on the closure of supp(g), against the dense T.
    rng = Xoshiro(32)
    for T in (Float64, ComplexF64), kind in (:pairs, :random)
        base = pointwiseCase(rng, T, kind)
        K = blockCount(base)
        groups = [LowRank(rnd(rng, T, base.layout.sizes[1], 2), rnd(rng, T, 2),
                          Matrix{T}(I, 2, 2); support = [1]),
                  LowRank(rnd(rng, T, base.n, 1), rnd(rng, T, 1),
                          ones(T, 1, 1))]
        q = Quadratic{T}(base.n; D = base.D, couplings = base.couplings,
                         lowRank = groups, blockSizes = base.layout.sizes)
        factor = Quadratics._factorPointwise(q, 0.3, PointwiseFactorization())
        Tm = denseT(q, factor)
        for (group, closure) in zip(q.lowRank, q.pointwise.closures)
            E = zeros(T, q.n, size(group.U, 2))
            E[Quadratics._globalRows(q.layout, group.support), :] .= group.U
            expected = (Tm \ E)[Quadratics._globalRows(q.layout,
                                                       closure.support), :]
            onPairs = Quadratics._groupOnPairs(factor.pairs, closure, group,
                                               q.layout)
            @test Quadratics._groupInFactorBasis(factor, closure, onPairs) ≈
                  expected rtol = 1e-12
        end
        @test q.pointwise.closures[2].support == collect(1:K)
    end
end

@testset "pointwise: 2 × 2 pivots, delays, roots and zero pivots" begin
    rng = Xoshiro(33)
    # A zero diagonal: every 1 × 1 pivot fails, so the sparse part pivots 2 × 2.
    w = 5
    hollow = Quadratic(3w; D = Diagonal(zeros(3w)), blockSizes = fill(w, 3),
                       couplings = [PointwiseCoupling(1, 2, 1 .+ rand(rng, w)),
                                    PointwiseCoupling(2, 3, 1 .+ rand(rng, w))])
    factor = checkFactorization(hollow, 0.0)
    @test any(chunk -> !isempty(chunk.rotations), factor.sparse.chunks)
    # The strictest threshold (u = 1) delays pivots, up to the roots, where the
    # blocks left over are diagonalized: still exact. In triangles with a small
    # diagonal (P = [0.1 1 1; 1 0.1 1; 1 1 0.1]) no 1 × 1 pivot passes and every
    # 2 × 2 one fails Duff and Reid's test (|P⁻¹|γ = 1.11 > 1), so each
    # component reaches its root whole; random components delay some pivots.
    strict = PointwiseFactorization(; pivotThreshold = 1.0)
    w = 4
    triangles = Quadratic(3w; D = Diagonal(fill(0.1, 3w)),
                          blockSizes = fill(w, 3),
                          couplings = [PointwiseCoupling(k, l, ones(w))
                                       for (k, l) in ((1, 2), (2, 3), (1, 3))])
    @test sum(
        chunk -> length(chunk.blocks),
        checkFactorization(triangles, 0.0; method = strict).sparse.chunks) == w
    random = pointwiseCase(rng, Float64, :random)
    for σ in testShifts(densePointwise(random))
        checkFactorization(random, σ; method = strict)
    end
    # An exactly singular P − σ: a coordinate with dᵢ = σ whose couplings are
    # zero gives an exact zero pivot (and i₀ = 1).
    zeroColumn = Quadratic(6; D = Diagonal([1.0, 2.0, 0.5, 3.0, 4.0, 5.0]),
                           blockSizes = [2, 2, 2],
                           couplings = [PointwiseCoupling(1, 2, [1, 2], [1, 2],
                                                          [0.0, 0.3]),
                                        PointwiseCoupling(2, 3, [1, 2], [1, 2],
                                                          [0.0, 0.2])])
    singular = Quadratics._factorPointwise(zeroColumn, 0.5,
                                           PointwiseFactorization())
    @test count(iszero, Array(singular.d)) == 1
end

@testset "pointwise: chunks change nothing" begin
    # The factorization and its maps run chunk by chunk (runs of whole
    # components), on threads when Julia has them: every component its own
    # chunk, or all of them in one, gives the same factor and maps, bit for bit.
    rng = Xoshiro(35)
    for T in (Float64, ComplexF64), kind in (:chains, :random)
        q = pointwiseCase(rng, T, kind)
        entryRows = [q.layout.offsets[x.k] .+ x.rows for x in q.couplings]
        entryCols = [q.layout.offsets[x.l] .+ x.cols for x in q.couplings]
        root = Quadratics._componentRoots(q.n, entryRows, entryCols)
        sizes = [count(==(r), root) for r in 1:q.n]
        larger = [i for i in 1:q.n if root[i] > 0 && sizes[root[i]] >= 3]
        many, one = (Quadratics._sparseStructure(q.layout, q.couplings,
                                                 larger, root, Int[];
                                                 chunkVariables)
                     for chunkVariables in (1, typemax(Int)))
        @test length(many.chunks) == many.components && length(one.chunks) == 1
        # The chains always split into several chunks (six components of four
        # coordinates); the random maps' components follow the random stream,
        # which Julia does not keep across versions (on Julia 1.10 one of
        # these instances is a single component).
        kind === :chains && @test many.components == 6
        @test many.coordinates == one.coordinates
        d, ξ = q.D.diag[many.coordinates], [x.ξ for x in q.couplings]
        for σ in (0.0, 0.7)
            fMany, fOne = (
                Quadratics._sparseFactor(
                    s, d, ξ, σ, PointwiseFactorization().pivotThreshold, T)
                for s in (many, one))
            @test isequal(fMany.d, fOne.d)
            Y = rnd(rng, T, length(d), 3)
            for map! in
                (Quadratics._sparseForward!, Quadratics._sparseBackward!,
                 Quadratics._sparseMultiply!,
                 Quadratics._sparseMultiplyAdjoint!)
                @test isequal(map!(fMany, copy(Y)), map!(fOne, copy(Y)))
            end
        end
    end
end

@testset "pointwise: pairs in closed form agree \
          with the sparse factorization" begin
    # The same pairs through the multifrontal path. The two may pivot
    # differently, but the product of a pair's two entries of D_T is its
    # determinant either way, and the inertia is the same.
    rng = Xoshiro(34)
    for T in (Float64, ComplexF64)
        q = pointwiseCase(rng, T, :pairs)
        pairs = permutedims(hcat(Array(q.pointwise.pairs.first),
                                 Array(q.pointwise.pairs.second)))
        # each pair named by its first coordinate
        root = zeros(Int, q.n)
        for (i, j) in eachcol(pairs)
            root[i] = root[j] = i
        end
        sparse = Quadratics._sparseStructure(q.layout, q.couplings,
                                             sort(vec(pairs)), root, Int[])
        localOf = Dict(c => v for (v, c) in enumerate(sparse.coordinates))
        P = Float64.(real.(densePointwise(q))) +
            im * Float64.(imag.(densePointwise(q)))
        for σ in testShifts(P)
            closed = Array(
                Quadratics._factorPointwise(q, σ, PointwiseFactorization()).d)
            general = Quadratics._sparseFactor(
                sparse,
                q.D.diag[sparse.coordinates],
                [Array(x.ξ) for x in q.couplings],
                σ,
                PointwiseFactorization().pivotThreshold,
                T)
            @test count(<(0), general.d) ==
                  count(<(0), closed[sparse.coordinates])
            for (i, j) in eachcol(pairs)
                a, c, ξ = real(P[i, i]) - σ, real(P[j, j]) - σ, P[i, j]
                scale = max(abs(a), abs(c), abs(ξ))^2
                @test abs(closed[i] * closed[j] -
                          general.d[localOf[i]] * general.d[localOf[j]]) <=
                      1e-13 * scale
                @test abs(closed[i] * closed[j] - (a * c - abs2(ξ))) <=
                      1e-13 * scale
            end
        end
    end
end

@testset "pointwise: pairs with a subnormal coupling" begin
    # |ξ| of a subnormal ξ rounds to few bits, so ξ/|ξ| is not a unit phase
    # (here |φ| = 1.054) and T⁻¹ = Qᴴ of the pair would be wrong.
    for T in (ComplexF32, ComplexF64)
        RealT = real(T)
        ξ = T(1, 3) * nextfloat(zero(RealT))
        φ = Quadratics._eigen2(one(RealT), one(RealT), ξ)[5]
        @test abs(abs(φ) - 1) <= 4 * eps(RealT)
        q = ComplexQuadratic(2; b = T[1, 1], D = RealT[1, 1],
                             blockSizes = [1, 1],
                             couplings = PointwiseCoupling(1, 2, [ξ]))
        @test solve(q).x ≈ T[1, 1] rtol = 10 * eps(RealT)
    end
end

@testset "pointwise: high-precision tiers" begin
    # One structure with pairs and larger components, in the pure-Julia tiers:
    # reconstruction at their own precision, and root blocks diagonalized by the
    # Julia eigensolver (u = 1 forces them).
    rng = Xoshiro(35)
    for T in (Double64, BigFloat, Complex{Double64})
        q = pointwiseCase(rng, T, :random)
        for σ in testShifts(densePointwise(q))[EXTENDED ? (1:4) : (1:2)]
            checkFactorization(q, σ; tolerance = 100 * eps(real(T)))
            checkFactorization(
                q,
                σ;
                method = PointwiseFactorization(; pivotThreshold = 1.0),
                tolerance = 100 * eps(real(T)))
        end
    end
end

# The arrays of a quadratic's values (its parameters' too).
function valueArrays(q)::Vector{AbstractArray}
    arrays = AbstractArray[]
    q.b === nothing || push!(arrays, q.b)
    q.D === nothing || push!(arrays, q.D.diag)
    foreach(part -> push!(arrays, part.d, part.o), something(q.offsets, ()))
    foreach(g -> push!(arrays, g.U, g.β, g.C), something(q.lowRank, ()))
    foreach(x -> push!(arrays, x.ξ), something(q.couplings, ()))
    foreach(term -> push!(arrays, term.ϑ.d), something(q.rules, ()))
    return arrays
end

# An adaptor that also converts precision, as CUDA's `cu` does: double
# precision to single, where the arrays are.
struct SinglePrecision end
Adapt.adapt_storage(::SinglePrecision, X::AbstractArray{Float64}) =
    Float32.(X)
Adapt.adapt_storage(::SinglePrecision, X::AbstractArray{ComplexF64}) =
    ComplexF32.(X)

@testset "pointwise: adapt moves the structures as they would be built \
           there, and owns its arrays: $(B.name), $T" for B in BACKENDS,
                                                          T in B.eltypes
    # Until 2026-12-12 adapt gave the moved parts to the constructor, which
    # built the structures again (developer notes §9, "The review's loose
    # ends in the core"); `built` is that quadratic.
    built(to, q, S) = Quadratic{S}(
        q.n; c = q.c, b = adapt(to, q.b),
        D = q.offsets === nothing ? adapt(to, q.D) :
            [adapt(to, part) for part in q.offsets],
        lowRank = q.lowRank === nothing ? nothing :
                  [adapt(to, group) for group in q.lowRank],
        blockSizes = q.layout.sizes,
        couplings = q.couplings === nothing ? nothing :
                    [adapt(to, x) for x in q.couplings],
        labels = q.labels,
        rules = q.rules === nothing ? nothing :
                [adapt(to, term) for term in q.rules],
        completeSquares = false)
    rng = Xoshiro(36)
    RealT = real(T)
    m = 6
    # Pairs (ranges) and larger components (device index sets), factor
    # groups on some blocks and on all, and the diagonal in two parts with
    # offsets.
    M = rnd(rng, T, 2, 2)
    coupled = Quadratic{T}(
        3m; c = randn(rng), b = rnd(rng, T, 3m),
        D = [OffsetDiagonal(RealT.(1 .+ rand(rng, 3m)), rnd(rng, T, 3m)),
             OffsetDiagonal(RealT.(rand(rng, 3m)), rnd(rng, T, 3m);
                            support = [2])],
        lowRank = [LowRank(rnd(rng, T, 2m, 2), rnd(rng, T, 2), M + M';
                           support = [1, 3]),
                   LowRank(rnd(rng, T, 3m, 1), rnd(rng, T, 1),
                           ones(T, 1, 1))],
        blockSizes = [m, m, m],
        couplings = [PointwiseCoupling(1, 2, rnd(rng, T, m)),
                     PointwiseCoupling(2, 3, [1, 4, 5], [2, 3, 6],
                                       rnd(rng, T, 3)),
                     PointwiseCoupling(1, 3, [2, 6], [1, 5],
                                       rnd(rng, T, 2))])
    # A rule on block 1, coupled to the package at scattered pixels.
    H = rnd(rng, T, m, m)
    ruled = Quadratic{T}(
        m + 8; D = RealT.(randn(rng, m + 8)), blockSizes = [m, 4, 4],
        lowRank = LowRank(rnd(rng, T, m + 8, 1), rnd(rng, T, 1),
                          ones(T, 1, 1)),
        couplings = [PointwiseCoupling(2, 3, rnd(rng, T, 4)),
                     PointwiseCoupling(1, 2, [1, 3, 5, 6], [1, 2, 3, 4],
                                       rnd(rng, T, 4))],
        rules = Quadratics.RuleTerm(
            1, Quadratics.DenseRule((H + H') / 2),
            Quadratics.DiagonalParameter(RealT(1.5), RealT.(randn(rng, m)))))
    # Index sets of both kinds: ranges, and vectors on the device.
    @test coupled.pointwise.sparse !== nothing &&
          !isempty(coupled.pointwise.pairs.first)
    @test ruled.ruleStructure.indices[1][1] isa UnitRange &&
          !(ruled.ruleStructure.indices[1][2] isa UnitRange)
    for q in (coupled, ruled,
              (pointwiseCase(rng, T, kind)
               for kind in (:pairs, :chains, :star, :random))...)
        moves = B.name == "CPU" ?
                [(Array, q), (SinglePrecision(), q)] :
                [(B.array, q), (Array, B.to(q))]
        for (to, source) in moves
            moved = adapt(to, source)
            S = (to isa SinglePrecision && T in (Float64, ComplexF64)) ?
                (T <: Complex ? ComplexF32 : Float32) : T
            @test eltype(moved) == S
            @test sameStructure(moved, built(to, source, S))
            # Its own arrays: on the host too, where adapt moves nothing.
            @test !any(Base.mightalias(x, y) for x in valueArrays(moved),
                       y in valueArrays(source))
        end
    end
end

@testset "pointwise: a derived quadratic keeps its couplings' plan: \
           $(B.name), $T" for B in BACKENDS, T in B.eltypes
    # The quadratics that a solve derives from one it holds keep that one's
    # couplings (the stiff columns' held quadratic, the restricted one, the
    # preconditioner's): their couplings' structure is the held one's with
    # closures for the new groups (`_withCouplingsOf`, `_regrouped`), the
    # structure that planning the couplings again gives, without its search
    # for the components (developer notes §9, "A derived quadratic keeps
    # its couplings' plan").
    rng = Xoshiro(37)
    RealT = real(T)
    for kind in (:pairs, :chains, :star, :random), trial in 1:3
        base = pointwiseCase(rng, T, kind)
        sizes = base.layout.sizes
        K, n = length(sizes), base.n
        # Groups on some blocks, on every block and on the same blocks
        # twice, the first quadratic's and the derived one's.
        support() = sort(unique(rand(rng, 1:K, rand(rng, 1:K))))
        group(blocks) = LowRank(rnd(rng, T, sum(sizes[blocks]), 2),
                                rnd(rng, T, 2), RealT[2 0.5; 0.5 1];
                                support = blocks)
        q = B.to(Quadratic{T}(
            n; D = RealT.(1 .+ rand(rng, n)), blockSizes = sizes,
            couplings = base.couplings,
            lowRank = trial == 1 ? nothing :
                      [group(support()) for _ in 1:trial]))
        d = B.to(RealT.(2 .+ rand(rng, n)))
        groups = Any[group(support()) for _ in 1:rand(rng, 0:3)]
        trial > 1 && push!(groups, group(collect(1:K)),
                           Equalities(rnd(rng, T, n, 1)))
        lowRank = isempty(groups) ? nothing : B.to.(groups)
        planned = Quadratic{T}(n; D = d, lowRank, blockSizes = sizes,
                               couplings = q.couplings)
        derived = Quadratics._withCouplingsOf(q; D = d, lowRank)
        @test sameStructure(derived, planned)
        # The pairs and the sparse part are the held quadratic's own.
        @test derived.pointwise.pairs === q.pointwise.pairs &&
              derived.pointwise.sparse === q.pointwise.sparse
        x = B.to(rnd(rng, T, n))
        @test isequal(Array(applyA(derived, x)), Array(applyA(planned, x)))
    end
    # Other couplings, or another layout, are planned.
    a, b = pointwiseCase(rng, T, :pairs), pointwiseCase(rng, T, :pairs)
    other = Quadratic{T}(Quadratics._GivenParts(), a.n, 0, nothing,
                         Array(a.D.diag), nothing, a.layout.sizes, nothing,
                         b.couplings, nothing, nothing, true, a)
    @test other.pointwise !== a.pointwise &&
          other.pointwise.pairs !== a.pointwise.pairs &&
          sameStructure(other.pointwise, b.pointwise)
end

@testset "pointwise: what a call computes once serves every shift: \
           $(B.name), $T" for B in BACKENDS, T in machineTypes(B)
    # `_pairEigen` runs once per call: the pairs' eigendecompositions, and
    # the sparse part's inputs on the host, D's rows and the values of the
    # couplings that reach it. A coupling of pairs alone (blocks 4 and 5) is
    # never read there, and a device leaves it empty. Every shift factored
    # from them is the factorization computed alone, bit for bit, and the
    # inputs are not changed by it.
    rng = Xoshiro(37)
    w = 6
    q = B.to(Quadratic{T}(5w; D = Diagonal(randn(rng, 5w)),
                          blockSizes = fill(w, 5),
                          couplings = [PointwiseCoupling(k, k + 1,
                                                         rnd(rng, T, w))
                                       for k in (1, 2, 4)]))
    @test q.pointwise.sparse !== nothing &&
          !isempty(q.pointwise.pairs.first)
    once = Quadratics._pairEigen(q)
    @test once.pairs isa Quadratics._PairEigen
    @test !Quadratics._isOnDevice(once.sparseD) &&
          once.sparseD == Array(q.D.diag)[q.pointwise.sparse.coordinates]
    @test [Array(once.sparseξ[x]) for x in 1:2] ==
          [Array(q.couplings[x].ξ) for x in 1:2]
    @test length(once.sparseξ[3]) == (B.name == "CPU" ? w : 0)
    inputs = (copy(once.sparseD), Array.(once.sparseξ))
    method = PointwiseFactorization()
    for σ in (0.0, 0.7, -1.3)
        alone = Quadratics._factorPointwise(q, σ, method)
        given = Quadratics._factorPointwise(q, σ, method; pairs = once)
        @test isequal(Array(given.d), Array(alone.d))
        @test isequal(given.sparse.d, alone.sparse.d)
        @test given.backwardError == alone.backwardError
        X = B.to(rnd(rng, T, q.n, 2))
        @test isequal(Array(Quadratics._transform(given, q.pointwise, X,
                                                  :inverse)),
                      Array(Quadratics._transform(alone, q.pointwise, X,
                                                  :inverse)))
    end
    @test isequal((once.sparseD, Array.(once.sparseξ)), inputs)
    # Without a sparse part there is nothing of it to compute.
    pairsOnly = Quadratics._pairEigen(B.to(pointwiseCase(rng, T, :pairs)))
    @test pairsOnly.sparseD === nothing && pairsOnly.sparseξ === nothing
end
