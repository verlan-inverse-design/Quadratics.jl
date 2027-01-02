# Equalities (`Equalities`, src/quadratic/): the linear equalities a
# quadratic is held to, Fᴴx + φ = 0, as equality groups among its factor
# groups (developer notes §2, "Equalities"). The references: the quadratic
# without them, whose function theirs is; the equalities' dense homogeneous
# columns f̂ = (conj(φ), f), built from the stored parts by loops in BigFloat
# (`denseEqualities`, test/helpers.jl), against which every operation that
# makes a quadratic from another is checked, column by column; and, for the
# solves and checks on S, a basis of S's directions in BigFloat.

using Quadratics: Equalities, isEquality, equalityCount, equalityErrors,
    equalityProjector, ontoEqualities!, EqualityProjector,
    retract, realified, isMixed, DiagonalFamily, ScalarConstraint, Lagrangian

# A quadratic on three blocks with a diagonal, a coupling, a factor group on
# every block and one on block 2, and the same held to four equalities: a
# group of two on blocks 1 and 2, one on every block (beside the factor
# group there: the two kinds on one support stay apart) and one on block 3.
# Without `wide` the factor group on every block is left out, so that what
# reaches a block from another comes from the coupling or an equality alone.
# Returns (held, plain, the equality groups as given).
function heldQuadratic(rng, T; sizes = [3, 2, 4], wide = true)
    RealT = real(T)
    n = sum(sizes)
    parts = (; c = randn(rng), b = rnd(rng, T, n),
             D = RealT.(2 .+ rand(rng, n)), blockSizes = sizes,
             couplings = [PointwiseCoupling(1, 3, [1, 2], [2, 4],
                                            rnd(rng, T, 2) ./ 4)])
    soft = [LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                    RealT[1 1//5; 1//5 -1//2]),
            LowRank(rnd(rng, T, sizes[2]), T(3 // 10); support = [2])]
    equalities = [Equalities(rnd(rng, T, sizes[1] + sizes[2], 2),
                             rnd(rng, T, 2); support = [1, 2]),
                  Equalities(rnd(rng, T, n), T(1 // 4)),
                  Equalities(rnd(rng, T, sizes[3]); support = [3])]
    wide || popfirst!(soft)
    plain = Quadratic{T}(n; parts..., lowRank = soft)
    held = Quadratic{T}(n; parts...,
                        lowRank = [soft[1:end-1]; equalities[1]; soft[end];
                                   equalities[2]; equalities[3]])
    return held, plain, equalities
end

@testset "equalities: the constructor ($(B.name), $T)" for B in BACKENDS,
                                                         T in B.eltypes
    rng = Xoshiro(8100)
    RealT = real(T)
    F, φ = rnd(rng, T, 5, 2), rnd(rng, T, 2)
    group = Equalities(B.to(F), B.to(φ); support = [1, 3])
    @test group isa LowRank{T} && isEquality(group) &&
          group.support == [1, 3]
    @test B.name == "CPU" || (group.U isa B.array && group.β isa B.array &&
                              group.C isa B.array)
    @test Array(group.U) == F && Array(group.β) == φ &&
          all(iszero, Array(group.C)) && size(group.C) == (2, 2)
    # The arguments are copied.
    host = Equalities(F, φ)
    @test host.U !== F && host.β !== φ && host.support === nothing
    # No offsets: zeros. One equality from a vector, its offset a number.
    @test all(iszero, Equalities(F).β) && length(Equalities(F).β) == 2
    one = Equalities(F[:, 1], φ[1])
    @test isEquality(one) && size(one.U) == (5, 1) && one.β == [φ[1]] &&
          one.U[:, 1] == F[:, 1]
    @test Equalities(F[:, 1]).β == [zero(T)]
    # Integers become floats; the element type is promoted.
    whole = Equalities([1 0; 0 1; -1 0], [0, 2])
    @test eltype(whole) == Float64 && isEquality(whole)
    @test eltype(Equalities(real.(F), φ)) == T
    # A factor group is no equality group.
    @test !isEquality(LowRank(F, φ, zeros(RealT, 2, 2)))
    @test_throws DimensionMismatch Equalities(F, rnd(rng, T, 3))
    @test_throws ArgumentError Equalities(F, φ; support = [3, 1])
    # In a quadratic: checked against the layout as a factor group is.
    @test equalityCount(Quadratic{T}(
        7; blockSizes = [3, 2, 2], lowRank = Equalities(F, φ; support = [1, 3]),
        D = ones(RealT, 7))) == equalitiesOf(T, 2)
    @test_throws DimensionMismatch Quadratic{T}(
        7; blockSizes = [3, 2, 2], lowRank = Equalities(F, φ; support = [2, 3]),
        D = ones(RealT, 7))
    @test_throws ArgumentError Quadratic{T}(
        7; blockSizes = [3, 2, 2], lowRank = Equalities(F, φ; support = [1, 4]),
        D = ones(RealT, 7))
end

@testset "equalities: the quadratic's function is unchanged \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8101)
    held, plain, equalities = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n = held.n
    # The groups in the order given, the two kinds on every block apart.
    @test [isEquality(group) for group in held.lowRank] ==
          [false, true, false, true, true]
    @test [group.support for group in held.lowRank] ==
          [[1, 2, 3], [1, 2], [2], [1, 2, 3], [3]]
    @test equalityCount(held) == equalitiesOf(T, 4) &&
          equalityCount(plain) == equalitiesOf(T, 0)
    @test Quadratics._directionCount(held) == n - 4 &&
          occursin("held to 4 equalities", sprint(show, held))
    @test all(group -> all(iszero, Array(group.C)),
              filter(isEquality, held.lowRank))
    @test occursin("held to 4 equalities", sprint(show, held)) &&
          occursin("rank-3 factored in 2 groups", sprint(show, held)) &&
          !occursin("held", sprint(show, plain))
    # Every operation of the function is the plain quadratic's, to the bit.
    x, Y = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
    F̂ = lift(x, Y)
    @test evaluate(held, x) == evaluate(plain, x)
    @test pair(held, x, Y) == pair(plain, x, Y)
    @test hPair(held, F̂) == hPair(plain, F̂)
    @test Array(applyA(held, Y)) == Array(applyA(plain, Y))
    Ĝ, Ĝplain = hMul(held, F̂), hMul(plain, F̂)
    @test Array(Ĝ.top) == Array(Ĝplain.top) &&
          Array(Ĝ.body) == Array(Ĝplain.body)
    @test Array(homogeneousMatrix(held)) == Array(homogeneousMatrix(plain))
    @test constantTerm(held) == constantTerm(plain) &&
          Array(linearTerm(held)) == Array(linearTerm(plain))
    @test within(normBound(held), normBound(plain); rtol = tolerance(T))
    @test traceInner(held, held) == traceInner(plain, plain)
    @test denseHomogeneous(held)[1] == denseHomogeneous(plain)[1]

    # The equalities' errors, against the dense columns: Fᴴx + φ at a
    # point, and the homogeneous forms of a lifted array's columns.
    F̂ref = denseEqualities(held)
    @test size(F̂ref) == (n + 1, 4) &&
          size(denseEqualities(plain)) == (n + 1, 0)
    e = equalityErrors(held, x)
    @test B.name == "CPU" || e isa B.array
    @test eltype(e) == T && length(e) == 4
    x̂ = [1; big.(Array(x))]
    @test all(abs.(big.(Array(e)) .- F̂ref' * x̂) .<=
              tolerance(T) .* (abs.(F̂ref)' * abs.(x̂)))
    E = equalityErrors(held, F̂)
    @test B.name == "CPU" || E isa B.array
    lifted = big.(dense(F̂))
    @test size(E) == (4, 3) &&
          all(abs.(big.(Array(E)) .- F̂ref' * lifted) .<=
              tolerance(T) .* (abs.(F̂ref)' * abs.(lifted)))
    # A point on the host is copied to the quadratic's device, as for
    # evaluate; without equalities, no error.
    @test isempty(equalityErrors(plain, x)) &&
          size(equalityErrors(plain, F̂)) == (0, 3)
    @test_throws DimensionMismatch equalityErrors(held,
                                                  B.to(rnd(rng, T, n + 1)))
end

# What the operations of the function give at a point x and fields Y, and
# what those give that take no point.
function functionAt(q, x, Y)
    Ĝ = hMul(q, lift(x, Y))
    return (; value = evaluate(q, x), pairing = pair(q, x, Y),
            liftedPairing = hPair(q, lift(x, Y)),
            product = Array(applyA(q, x)), products = Array(applyA(q, Y)),
            top = Array(Ĝ.top), body = Array(Ĝ.body),
            scale = Quadratics._evaluationScale(q, x))
end
functionItself(q) =
    (; constant = constantTerm(q), linear = Array(linearTerm(q)),
     linearBound = Quadratics._linearTermBound(q),
     matrix = Array(homogeneousMatrix(q)), square = traceInner(q, q))

@testset "equalities: skipped by the function's operations \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8106)
    # Each held quadratic beside itself without its equality groups, with the
    # row of block 1's third coordinate, which no coupling reads: with the
    # factor group on every block, without it, and mixed (a complex quadratic
    # realified, whose coordinates are two rows each).
    cases = [(heldQuadratic(rng, T)[1:2]..., 3),
             (heldQuadratic(rng, T; wide = false)[1:2]..., 3),
             (realified.(heldQuadratic(rng, complex(T);
                                       wide = false)[1:2])..., 5)]
    for (held, plain, i) in cases
        held, plain = B.to(held), B.to(plain)
        S, n = eltype(held), held.n
        same(f, args...) = all(map(isequal, f(held, args...),
                                   f(plain, args...)))
        # The equality groups are there, for what reads them as equalities.
        @test any(isEquality, held.lowRank) && !any(isEquality, plain.lowRank)
        @test sum(equalityCount(held)) == 4
        x, Y = rnd(rng, S, n), rnd(rng, S, n, 2)
        @test all(!iszero, Array(equalityErrors(held, B.to(x))))
        # To the bit, with the signs of zeros: at random arguments, and at
        # negative zeros, whose products with the diagonal keep their sign.
        @test same(functionItself)
        @test same(functionAt, B.to(x), B.to(Y))
        @test same(functionAt, B.to(fill(-zero(S), n)),
                   B.to(fill(-zero(S), n, 2)))
        # An entry that is not finite, in the point and then in a field: an
        # equality's columns do not spread it. The infinity has the sign for
        # which the value is −∞ and not ∞ − ∞.
        infinity = real(Array(linearTerm(plain))[i]) > 0 ? -Inf : Inf
        for entry in (infinity, NaN)
            x₁, Y₁ = copy(x), copy(Y)
            x₁[i] = Y₁[i, 2] = entry
            @test same(functionAt, B.to(x₁), B.to(Y))
            @test same(functionAt, B.to(x), B.to(Y₁))
            length(plain.lowRank) == 1 || continue
            @test findall(!isfinite, Array(applyA(held, B.to(x₁)))) == [i]
            # A complex inner product with an infinity may itself be NaN.
            S <: Complex ||
                @test isequal(evaluate(held, B.to(x₁)),
                              S(isnan(entry) ? NaN : -Inf))
        end
        # The bounds read the Gram matrix of every group's columns, the
        # equalities' among them: the same within rounding.
        @test all(within.(spectrumBounds(held), spectrumBounds(plain);
                          atol = tolerance(T) * normBound(plain)))
    end
end

@testset "equalities: carried by what makes a quadratic from another \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8102)
    RealT = real(T)
    held, plain, _ = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n, layout = held.n, held.layout
    F̂ = denseEqualities(held)
    marks = [isEquality(group) for group in held.lowRank]
    sameFunction(a, b) = denseHomogeneous(a)[1] == denseHomogeneous(b)[1]

    # A copy: its own arrays, the same equalities.
    C = copy(held)
    @test denseEqualities(C) == F̂ && sameFunction(C, held) &&
          [isEquality(group) for group in C.lowRank] == marks
    @test all(a.U !== b.U && a.β !== b.β
              for (a, b) in zip(C.lowRank, held.lowRank))
    # Another device and back; a group alone.
    A = adapt(Array, held)
    @test denseEqualities(A) == F̂ && A.lowRank[2].U isa Array
    back = B.to(A)
    @test denseEqualities(back) == F̂ &&
          (B.name == "CPU" || back.lowRank[2].U isa B.array)
    @test isEquality(adapt(Array, held.lowRank[2])) &&
          !isEquality(adapt(Array, held.lowRank[1]))

    # Scaling scales the function, not the equalities.
    S = scale!(-3, copy(held))
    @test denseEqualities(S) == F̂ &&
          sameFunction(S, scale!(-3, copy(plain)))

    # A weighted sum, whatever the weights' signs: the terms' equalities,
    # all of them, each on its support beside the factor groups there. Two
    # terms' equality groups on one support merge among themselves.
    other, otherPlain, _ = heldQuadratic(Xoshiro(8103), T)
    other, otherPlain = B.to(other), B.to(otherPlain)
    for α in ([2, -3], [0, 1], [-1, -1])
        Σ = weightedSum(α, [held, other])
        @test sameEqualities(denseEqualities(Σ),
                             hcat(F̂, denseEqualities(other)), T; tol = 0)
        @test sameFunction(Σ, weightedSum(α, [plain, otherPlain]))
        @test [(group.support, isEquality(group)) for group in Σ.lowRank] ==
              [([1, 2, 3], false), ([1, 2], true), ([2], false),
               ([1, 2, 3], true), ([3], true)]
    end
    Σ = weightedSum([2, -3], [held, plain])
    @test denseEqualities(Σ) == F̂ &&
          sameFunction(Σ, weightedSum([2, -3], [plain, plain]))
    # In place, into a quadratic of the sum's structure; one with other
    # equality groups is refused.
    dest = weightedSum([1, 1], [held, plain])
    weightedSum!(dest, [2, -3], [held, plain])
    @test denseEqualities(dest) == F̂ && sameFunction(dest, Σ)
    @test_throws ArgumentError weightedSum!(
        weightedSum([1, 1], [plain, plain]), [2, -3], [held, plain])

    # Embedded among other blocks: the columns' rows on their new blocks.
    sizes, into = [2, 4, 3, 1, 2], [3, 5, 2]
    E = embed(held, sizes, into)
    expected = zeros(eltype(F̂), sum(sizes) + 1, size(F̂, 2))
    expected[homogeneousRows(E.layout, into), :] .=
        F̂[homogeneousRows(layout, 1:3), :]
    @test sameEqualities(denseEqualities(E), expected, T; tol = 0) &&
          sameFunction(E, embed(plain, sizes, into))
    # And back: the quadratic's own, bit for bit.
    R = retract(E, into)
    @test denseEqualities(R) == F̂ && sameFunction(R, retract(embed(plain,
                                                     sizes, into), into))

    # Retracted onto blocks 3 and 1, block 2 fixed at values: an equality
    # that reaches block 2 holds there at those values (:held), its offset
    # φ + F₂ᴴv rounded at the size of its terms; or leaves with the block
    # (:within). The function's parts are the plain quadratic's either way.
    v = B.to(rnd(rng, T, n))
    v̂ = [0; big.(Array(v))]
    v̂[homogeneousRows(layout, [3, 1])[2:end]] .= 0
    kept = homogeneousRows(layout, [3, 1])
    expected = F̂[kept, :]
    expected[1, :] .+= vec(v̂' * F̂)                # conj(φ + F₂ᴴv)
    sizesOf = vec(abs.(F̂[1:1, :]) .+ abs.(v̂)' * abs.(F̂))
    X = retract(held, [3, 1]; at = v)
    G = denseEqualities(X)
    @test equalityCount(X) == equalitiesOf(T, 4) &&
          G[2:end, :] == expected[2:end, :] &&
          all(abs.(G[1, :] .- expected[1, :]) .<= tolerance(T) .* sizesOf)
    @test sameFunction(X, retract(plain, [3, 1]; at = v))
    @test [isEquality(group) for group in X.lowRank] ==
          [false, true, true, true]
    # At zero the offsets are copies.
    X = retract(held, [3, 1])
    @test denseEqualities(X) == F̂[kept, :] &&
          sameFunction(X, retract(plain, [3, 1]))
    # Within: the equality on block 3 alone stays.
    for at in (nothing, v)
        X = retract(held, [3, 1]; at, equalities = :within)
        @test equalityCount(X) == equalitiesOf(T, 1) &&
              denseEqualities(X) == F̂[kept, 4:4] &&
              sameFunction(X, retract(plain, [3, 1]; at))
    end
    # An equality on the blocks left out alone is dropped; one kept block
    # of every equality's support keeps them all.
    X = retract(held, [1, 2])
    @test equalityCount(X) == equalitiesOf(T, 3) &&
          denseEqualities(X) == F̂[homogeneousRows(layout, [1, 2]), 1:3]
    @test equalityCount(retract(held, [2]; equalities = :within)) ==
          equalitiesOf(T, 0)
    @test_throws ArgumentError retract(held, [1]; equalities = :dropped)
end

@testset "equalities: a method holds them or refuses \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8104)
    RealT = real(T)
    held, plain, _ = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n = held.n
    W = B.to(rnd(rng, T, n, 2))
    x, Y = B.to(zeros(T, n)), B.to(zeros(T, n, 2))
    refused(f) = try
        f()
        false
    catch err
        err isa ArgumentError && occursin("Equalities", err.msg)
    end
    # The solves and the checks of the quadratic's own parts hold them,
    # the direct ones in their bordered systems and the iterative ones
    # through the restricted quadratic (below), and so does the
    # shift-and-invert Davidson, in the shifted systems that it shares with
    # the direct check; the two-path Davidson, made for rule parts, does
    # not, and refuses.
    for method in (DirectSolve(T), ConjugateGradient(T))
        @test Quadratics._holdsEqualities(method)
    end
    for method in (DirectEigen(T), InertiaCount(T), PreconditionedLanczos(T),
                   SplitLanczos(T), CarriedSplit(SplitLanczos(T), nothing, 0))
        @test Quadratics._holdsEqualities(method)
    end
    @test Quadratics._holdsEqualities(ShiftInvertDavidson(T))
    @test definiteCheck(held; method = ShiftInvertDavidson(T)).status ===
          :converged
    for method in (TwoPathDavidson(T),)
        @test !Quadratics._holdsEqualities(method)
        @test refused(() -> definiteCheck(held; method))
        @test refused(() -> definiteCheck!(x, held; method))
    end
    # A family's representative holds none; a Lagrangian holds its
    # objective's by methods that do (test_heldLagrangian.jl).
    @test refused(() -> ScalarConstraint(held; label = :inequality))
    family = DiagonalFamily(zeros(RealT, 3), fill(T(1 // 2), 3),
                            ones(RealT, 3); label = :equality, into = [1])
    @test refused(() -> Lagrangian(held, B.to(family); multipliers = [0.3],
                                   eigenMethod = TwoPathDavidson(T)))
    @test Lagrangian(held, B.to(family); multipliers = [0.3]) isa Lagrangian
    @test Lagrangian(held, B.to(family); multipliers = [0.3],
                     solveMethod = ConjugateGradient(T),
                     eigenMethod = SplitLanczos(T)) isa Lagrangian
    @test Lagrangian(plain, B.to(family); multipliers = [0.3]) isa Lagrangian
end

@testset "equalities: the projector onto S and onto its directions \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8105)
    RealT = real(T)
    held, plain, _ = heldQuadratic(rng, T)
    held, plain = B.to(held), B.to(plain)
    n = held.n
    F̂ = denseEqualities(held)
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    condition = cond(ComplexF64.(F' * F))
    projector = equalityProjector(held)
    @test projector isa EqualityProjector &&
          equalityProjector(plain) === nothing
    # Onto the directions, Pv = v − F(FᴴF)⁻¹Fᴴv, against the dense
    # projector in BigFloat; again, the same to rounding.
    V = rnd(rng, T, n, 3)
    expected = big.(V) .- F * ((F' * F) \ (F' * big.(V)))
    X = ontoEqualities!(B.to(copy(V)), projector)
    @test B.name == "CPU" || X isa B.array
    @test relativeError(X, expected) <= 1e3 * condition * ε(T)
    @test maximum(abs, F' * big.(Array(X))) <=
          1e3 * condition * ε(T) * norm(V)
    @test relativeError(ontoEqualities!(copy(X), projector),
                        big.(Array(X))) <= 1e3 * condition * ε(T)
    # Onto S, the nearest point: v − F(FᴴF)⁻¹(Fᴴv + φ).
    point = big.(V[:, 1]) .- F * ((F' * F) \ (F' * big.(V[:, 1]) .+ φ))
    x = ontoEqualities!(B.to(V[:, 1]), projector; offsets = true)
    @test x isa AbstractVector && relativeError(x, point) <=
                                  1e3 * condition * ε(T)
    @test maximum(abs, Array(equalityErrors(held, x))) <=
          1e3 * condition * ε(T) * (norm(V[:, 1]) + norm(φ))
    # With the quadratic in the projector's place, the same bits; without
    # equalities, the identity.
    @test Array(ontoEqualities!(B.to(copy(V)), held)) == Array(X)
    Y = B.to(copy(V))
    @test ontoEqualities!(Y, nothing) === Y &&
          ontoEqualities!(Y, plain) === Y && Array(Y) == V
    # What is refused: other rows, a real array for complex equalities,
    # dependent columns.
    @test_throws DimensionMismatch ontoEqualities!(B.to(rnd(rng, T, n + 1)),
                                                   projector)
    T <: Complex && @test_throws ArgumentError ontoEqualities!(
        B.to(real.(V)), projector)
    dependent = Quadratic{T}(n; D = ones(RealT, n), lowRank = Equalities(
        hcat(V[:, 1], 2 .* V[:, 1])))
    @test_throws ArgumentError equalityProjector(B.to(dependent))
end

@testset "equalities on a mixed quadratic \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(8105)
    C = complex(T)
    # A real block of two coordinates and a complex one of three (two rows
    # each): a complex equality on the complex block's coordinates, which
    # is two real ones, and a real one on the rows of both blocks, which is
    # real-linear on the complex block (improper).
    Fc, φc = rnd(rng, C, 3, 1), rnd(rng, C, 1)
    Fr, φr = rnd(rng, T, 8, 1), rnd(rng, T, 1)
    parts = (; blockSizes = [2, 3], fields = [:real, :complex],
             D = T.(1 .+ rand(rng, 5)), b = rnd(rng, T, 8))
    held = B.to(Quadratic{T}(
        8; parts..., lowRank = [Equalities(Fc, φc; support = [2]),
                                Equalities(Fr, φr)]))
    plain = B.to(Quadratic{T}(8; parts...))
    @test isMixed(held) && equalityCount(held) == (real = 1, complex = 1) &&
          [eltype(group) for group in held.lowRank] == [C, T]
    x = B.to(rnd(rng, T, 8))
    @test evaluate(held, x) == evaluate(plain, x)
    # By hand, in BigFloat: the complex coordinates z of block 2 from its
    # rows, the real and the imaginary part of each side by side.
    xb = big.(Array(x))
    z = complex.(xb[3:2:7], xb[4:2:8])
    complexError = only(big.(Fc)' * z) + big(only(φc))
    realError = only(big.(Fr)' * xb) + big(only(φr))
    e = Array(equalityErrors(held, x))
    @test eltype(e) == C && within(e[1], Complex{T}(complexError);
                                   atol = tolerance(T)) &&
          within(real(e[2]), T(realError); atol = tolerance(T)) &&
          iszero(imag(e[2]))
    # Its realification holds three real equalities: the complex one's real
    # and imaginary parts, and the real one.
    R = Quadratics._realification(held)
    @test !isMixed(R) && equalityCount(R) == (real = 3, complex = 0) &&
          all(isEquality, R.lowRank)
    # The complex one takes two of the eight real dimensions, the real one
    # a third: the directions that a wall's span or a memory can hold.
    @test Quadratics._directionCount(held) == 5 ==
          Quadratics._directionCount(R) &&
          occursin("held to 1 real and 1 complex equalities",
                   sprint(show, held))
    r = sort(big.(Array(equalityErrors(R, x))))
    @test all(abs.(r .- sort([real(complexError), imag(complexError),
                              realError])) .<= tolerance(T))
    @test evaluate(R, x) == evaluate(Quadratics._realification(plain), x)
    # Its projector is the realification's, on the rows: a vector taken
    # onto S satisfies the complex equality in both its parts and the real
    # one, and its directions are those of the three real equalities.
    projector = equalityProjector(held)
    @test projector isa EqualityProjector
    moved = ontoEqualities!(copy(x), projector; offsets = true)
    @test B.name == "CPU" || moved isa B.array
    @test maximum(abs, Array(equalityErrors(held, moved))) <= tolerance(T)
    @test Array(ontoEqualities!(copy(x), held; offsets = true)) ==
          Array(moved)
    direction = ontoEqualities!(copy(x), projector)
    @test maximum(abs, Array(equalityErrors(R, direction)) .-
                       Array(equalityErrors(R, zero(x)))) <= tolerance(T)
    # A complex quadratic realified: every complex equality two real ones.
    held, plain, _ = heldQuadratic(rng, C)
    M = realified(B.to(held))
    @test isMixed(M) && equalityCount(M) == (real = 0, complex = 4) &&
          equalityCount(Quadratics._realification(M)) ==
          (real = 8, complex = 0)
end

# =============================================================================
# The direct methods on S
# =============================================================================

# A quadratic on blocks of sizes [3, 2, 4] whose diagonal has one negative
# entry, at coordinate 2, a positive factor group, and by `structure` no
# couplings, couplings in pairs (the factorization of the pointwise part
# holds at every shift) or a component of three coordinates (it is factored
# at each shift); held to two equalities on blocks 1 and 2 and one on every
# block, with offsets or without, and, with `pinned`, to x₂ = −φ, which
# takes the negative coordinate out of S's directions: A is then indefinite
# and its restriction to them positive definite. Without the pin the
# equalities do not read coordinate 2, so that it is a direction of S, and
# one of negative curvature. Without `wide` the equality on every block is
# one on blocks 2 and 3 instead, so that no equality group is on every
# block. Returns (held, plain).
function definiteOnS(rng, T; structure = :none, offsets = true,
                     pinned = true, wide = true)
    RealT = real(T)
    sizes, n = [3, 2, 4], 9
    d = RealT.(2 .+ rand(rng, n))
    d[2] = -30
    couplings = structure === :none ? nothing :
        [PointwiseCoupling(1, 3, [1, 3], [2, 4], rnd(rng, T, 2) ./ 4);
         structure === :chain ?
         [PointwiseCoupling(2, 3, [1], [2], rnd(rng, T, 1) ./ 4)] : []]
    parts = (; c = randn(rng), b = rnd(rng, T, n), D = d, blockSizes = sizes,
             couplings)
    soft = LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2), RealT[1 1//5; 1//5 1//2])
    offset(k) = offsets ? rnd(rng, T, k) : zeros(T, k)
    columns(rows, k) = (F = rnd(rng, T, rows, k);
                        pinned || (F[2, :] .= 0); F)
    equalities = [Equalities(columns(5, 2), offset(2); support = [1, 2]),
                  wide ? Equalities(columns(n, 1), offset(1)) :
                         Equalities(columns(6, 1), offset(1); support = [2, 3])]
    pinned && push!(equalities, Equalities(T[0, 1, 0], only(offset(1));
                                           support = [1]))
    return Quadratic{T}(n; parts..., lowRank = [soft; equalities]),
           Quadratic{T}(n; parts..., lowRank = soft)
end

@testset "equalities: the direct solve on S against the saddle-point \
          reference ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(8110)
    for structure in (:none, :pairs, :chain), offsets in (true, false)
        held, plain = definiteOnS(rng, T; structure, offsets)
        held, plain = B.to(held), B.to(plain)
        ref = exactly(() -> heldReference(held), T)
        (; F, φ, n, m, condition) = ref
        x = onS(ref)
        # A is indefinite, and positive definite on S's directions.
        @test solve(plain).status === :notConcave && ref.values[1] > 0
        result = solve(held)
        @test result.status === :converged && result.negativeCount == 0
        @test B.name == "CPU" || result.x isa B.array
        @test relativeError(result.x, x) <= 1e3 * condition * ε(T)
        @test result.residual <= 100 * ε(T)
        # The equalities' own error, at the size of their terms, and the
        # same from the accessor.
        terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
        @test result.equalityError <= 100 * ε(T) * terms
        @test maximum(abs, F' * big.(Array(result.x)) .+ φ) <=
              100 * ε(T) * terms
        @test within(Float64(maximum(abs, Array(equalityErrors(held,
                                                               result.x)))),
                     result.equalityError; atol = 100 * ε(T) * terms)
        # The equalities' columns are among the core's values kept.
        @test result.coreRank == 2 + m
        # The value there is the function's, at the size of its terms.
        value = ref.c + 2 * real(ref.b' * x) - real(x' * ref.A * x)
        terms = Float64(abs(ref.c) + 2 * abs.(ref.b)' * abs.(x) +
                        abs.(x)' * abs.(ref.A) * abs.(x))
        @test within(evaluate(held, result.x), real(T)(value);
                     atol = 1e3 * condition * ε(T) * terms)

        # The fields: K⁻¹[W; 0], on S's directions.
        W = rnd(rng, T, n, 2)
        fields = solve(held, B.to(W))
        Y = fieldsOnS(ref, W)
        @test fields.status === :converged &&
              relativeError(fields.x, Y) <= 1e3 * condition * ε(T)
        @test fields.residual <= 100 * ε(T)
        fieldTerms = Float64(maximum(abs.(F)' * abs.(Y)))
        @test fields.equalityError <= 100 * ε(T) * fieldTerms &&
              maximum(abs, F' * big.(Array(fields.x))) <=
              100 * ε(T) * fieldTerms
        @test norm(ref.Z' * (big.(W) .- ref.A * Y)) <=
              1e-40 * norm(big.(W))             # the reference's own check

        # Into the caller's arrays, alone and from one setup: the same bits.
        x!, Y! = similar(result.x), similar(fields.x)
        alone = solve!(x!, held)
        @test isequal(Array(x!), Array(result.x)) &&
              alone.equalityError == result.equalityError
        fill!(x!, 0)
        both = solve!(x!, Y!, held, B.to(W))
        @test isequal(Array(x!), Array(result.x)) &&
              isequal(Array(Y!), Array(fields.x)) &&
              both[1].equalityError == result.equalityError &&
              both[2].equalityError == fields.equalityError
    end
end

@testset "equalities: the direct definite checks on S \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(8111)
    RealT = real(T)
    for structure in (:none, :pairs, :chain), pinned in (true, false)
        held, plain = definiteOnS(rng, T; structure, pinned)
        held, plain = B.to(held), B.to(plain)
        ref = exactly(() -> heldReference(held), T)
        (; A, F, Z, values) = ref
        negative = count(<(0), values)
        # Pinned, A on S is definite; without the pin the negative
        # coordinate is a direction of S.
        @test (negative == 0) == pinned && (pinned || negative == 1)
        scale = normBound(held)
        check = definiteCheck(held; method = DirectEigen(T))
        @test check.status === :converged && check.λ isa RealT
        @test abs(check.λ - values[1]) <= 1e3 * ε(T) * scale
        @test check.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
              check.bracket[2] + 1e3 * ε(T) * scale
        @test check.negativeCount == negative
        @test B.name == "CPU" || check.w isa B.array
        # The eigenvector: a unit direction of S, and an eigenvector of
        # the restriction (the residual projected onto S's directions).
        w = big.(Array(check.w))
        @test within(Float64(norm(w)), 1.0; rtol = 10 * ε(T))
        @test maximum(abs, F' * w) <= 100 * ε(T) * maximum(abs.(F)' * abs.(w))
        @test check.details.equalityError <=
              100 * ε(T) * Float64(maximum(abs.(F)' * abs.(w)))
        @test norm(Z' * (A * w .- check.λ .* w)) <= 1e3 * ε(T) * scale
        @test check.residual <= 1e3 * ε(T)
        if values[2] - values[1] > 1e-3 * scale
            @test abs(dot(w, ref.vectors[:, 1])) ≈ 1 rtol =
                1e3 * ε(T) * scale / Float64(values[2] - values[1])
        end
        # By counts alone, and the solve's own count and status.
        counted = definiteCheck(held; method = InertiaCount(T))
        @test counted.status === (pinned ? :definite : :notConcave) &&
              counted.negativeCount == negative
        pinned && @test countsAbove(method -> definiteCheck(held; method),
                                    values[1], T)
        result = solve(held)
        @test result.negativeCount == negative &&
              result.status === (pinned ? :converged : :notConcave)
        # Without the equalities A has its negative eigenvalue either way.
        @test definiteCheck(plain; method = InertiaCount(T)).status ===
              :notConcave
        # The eigenvector into the caller's vector: the same bits.
        w! = similar(check.w)
        again = definiteCheck!(w!, held; method = DirectEigen(T))
        @test isequal(Array(w!), Array(check.w)) && again.λ == check.λ
    end
end

@testset "equalities: the direct methods' edge cases \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8112)
    RealT = real(T)
    n = 6
    # Equalities and a diagonal alone, no linear part: the point of S
    # nearest the origin in the diagonal's norm.
    q = B.to(Quadratic{T}(n; D = RealT.(1 .+ rand(rng, n)),
                          lowRank = Equalities(rnd(rng, T, n, 2),
                                               rnd(rng, T, 2))))
    ref = heldReference(q)
    result = solve(q)
    @test result.status === :converged &&
          relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    check = definiteCheck(q)
    @test abs(check.λ - ref.values[1]) <= 1e3 * ε(T) * normBound(q)

    # No diagonal: a factor group of full rank beside the equalities (the
    # eigenvalues are those of the restriction, not of the factored form).
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          lowRank = [LowRank(rnd(rng, T, n, n),
                                             Matrix{RealT}(I, n, n)),
                                     Equalities(rnd(rng, T, n, 2),
                                                rnd(rng, T, 2))]))
    ref = heldReference(q)
    result = solve(q)
    @test result.status === :converged &&
          relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    check = definiteCheck(q)
    @test check.status === :converged &&
          abs(check.λ - ref.values[1]) <= 1e3 * ε(T) * normBound(q)
    @test check.negativeCount == 0

    # As many independent equalities as coordinates: S is one point, which
    # the solve gives, and A has no eigenvalue on it.
    q = B.to(Quadratic{T}(n; D = ones(RealT, n), b = rnd(rng, T, n),
                          lowRank = Equalities(rnd(rng, T, n, n),
                                               rnd(rng, T, n))))
    ref = heldReference(q)
    result = solve(q)
    @test relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T) &&
          result.negativeCount == 0
    @test_throws ArgumentError definiteCheck(q; method = DirectEigen(T))

    # Equalities that are not independent, or with a zero column, are
    # refused where a method takes them.
    F = rnd(rng, T, n, 2)
    for columns in ([F F[:, 1:1]], [F F * T[1, -2]], [F zeros(T, n)])
        q = B.to(Quadratic{T}(n; D = ones(RealT, n),
                              lowRank = Equalities(columns)))
        @test_throws ArgumentError solve(q)
        @test_throws ArgumentError definiteCheck(q; method = InertiaCount(T))
        # By products too, which hold the equalities through their
        # projector: with a stiff column beside them, with the wall's span,
        # and where a Lagrangian is built on them.
        wall = B.to(rnd(rng, T, n, 1))
        cg = ConjugateGradient(T)
        heavy = weightedSum([1, 1], [q, B.to(Quadratic{T}(
            n; lowRank = LowRank(T(1e3) / ε(T)^(1 // 4) .* rnd(rng, T, n),
                                 zero(T))))])
        W = B.to(rnd(rng, T, n, 2))
        for refused in (() -> equalityProjector(q),
                        () -> solve(q; method = cg),
                        () -> solve(q, W; method = cg, wall),
                        () -> solve(heavy, W; method = cg),
                        () -> definiteCheck(
                            q; method = PreconditionedLanczos(T)),
                        () -> definiteCheck(q; method = SplitLanczos(T)),
                        () -> definiteCheck(q; method = WallComplement(T),
                                            wall),
                        () -> Lagrangian(q, [binaryFamily(T, n)];
                                         multipliers = [zero(RealT)]))
            message = try
                refused()
                ""
            catch err
                err isa ArgumentError ? err.msg : sprint(showerror, err)
            end
            @test occursin("not independent", message) ||
                  occursin("zero column", message)
        end
    end

    # The block path holds them in its border ("the block path, the
    # equalities in its border", below): by default a plan is the whole
    # path's, where the same blocks without equalities split, and a block
    # path asked for sets the equality group aside, even one on one block.
    blocks = (; blockSizes = [3, 3], D = RealT.(1 .+ rand(rng, n)),
              b = rnd(rng, T, n))
    groups = [LowRank(rnd(rng, T, 3), zero(T); support = [k]) for k in 1:2]
    split = B.to(Quadratic{T}(n; blocks..., lowRank = groups))
    held = B.to(Quadratic{T}(n; blocks...,
                             lowRank = [groups;
                                        Equalities(rnd(rng, T, 3, 1);
                                                   support = [2])]))
    @test Quadratics._isChunked(blockPlan(split; path = :blocks)) &&
          !Quadratics._isChunked(blockPlan(held))
    plan = blockPlan(held; path = :blocks)
    @test Quadratics._isChunked(plan) && plan.border == [3] &&
          length(plan.chunks) == 2 &&
          blockPlan(held; path = :grouped).border == [3]
    ref = heldReference(held)
    @test relativeError(solve(held).x, onS(ref)) <=
          1e3 * ref.condition * ε(T)
    @test relativeError(solve(held; plan).x, onS(ref)) <=
          1e3 * ref.condition * ε(T)

    # With rule parts the direct methods hold no equalities; the methods
    # by products do, and are the defaults there ("equalities beside rule
    # parts, by products").
    ruled = ruleQuadratic(rng, T)
    only = Quadratic{T}(ruled.n; blockSizes = ruled.layout.sizes,
                        lowRank = Equalities(rnd(rng, T, ruled.n)))
    q = B.to(weightedSum([1, 1], [ruled, only]))
    @test equalityCount(q) == equalitiesOf(T, 1) && q.rules !== nothing
    @test_throws ArgumentError solve(q; method = DirectSolve(T))
    @test_throws ArgumentError definiteCheck(q; method = InertiaCount(T))
    @test Quadratics._defaultSolveMethod(q) isa ConjugateGradient &&
          Quadratics._defaultEigenMethod(q) isa PreconditionedLanczos &&
          Quadratics._defaultSolveMethod(B.to(ruled)) isa DirectSolve
end

# What the stress campaigns held to equalities found (`test_stress.jl`,
# "held to equalities"; developer notes §9), each on a small instance of
# its own.
@testset "equalities: the edges the stress campaigns found \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8131)
    RealT = real(T)
    # A = 0 held to equalities: every eigenvalue on S is zero, with a
    # direction of S for its vector (no shift has a scale to stand on).
    n = 5
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          lowRank = Equalities(rnd(rng, T, n, 2),
                                               rnd(rng, T, 2))))
    check = definiteCheck(q; method = DirectEigen(T))
    @test check.status === :converged && iszero(check.λ) &&
          check.bracket == (zero(RealT), zero(RealT)) &&
          check.negativeCount == 0 && check.residual == 0
    @test B.name == "CPU" || check.w isa B.array
    F = denseEqualities(q)[2:end, :]
    w = big.(Array(check.w))
    @test abs(norm(w) - 1) <= 10ε(T) && norm(F' * w) <= 1e3 * ε(T) * norm(F)
    @test definiteCheck(q; method = InertiaCount(T)).status === :singular &&
          solve(q).status === :singular

    # A graded diagonal with an equality on its large coordinate: the
    # restricted quadratic's correction there is zero, its compression
    # empty, and Lanczos's sign counts take the structure's bound of it.
    q = B.to(Quadratic{T}(2; D = RealT[1, 1e-12], b = rnd(rng, T, 2),
                          blockSizes = [1, 1],
                          lowRank = Equalities(rnd(rng, T, 1), rnd(rng, T);
                                               support = [1])))
    check = definiteCheck(q; method = PreconditionedLanczos(T))
    @test check.status === :converged &&
          abs(check.λ - 1e-12) <= 1e3 * ε(T) &&
          0 < check.bracket[1] <= 1e-12 <= check.bracket[2] + 1e3 * ε(T)

    # A preconditioner's columns (stage B): an M that is singular beside a
    # negative eigenvalue, or zero, has no inverse to apply, and the solve
    # runs without the columns.
    pins = zeros(T, 4, 2)
    pins[2, 1] = pins[4, 2] = 1
    q = B.to(Quadratic{T}(4; D = RealT[3//2, -1, 3//4, 0], b = rnd(rng, T, 4),
                          blockSizes = [2, 2],
                          lowRank = [LowRank(rnd(rng, T, 2, 1) ./ 4,
                                             zeros(T, 1), ones(T, 1, 1);
                                             support = [1]),
                                     Equalities(pins, rnd(rng, T, 2))]))
    ref = heldReference(q)
    result = solve(q; method = ConjugateGradient(
        T; preconditionerColumns = :positive))
    @test result.status === :converged &&
          result.details.preconditionerColumns === :refused &&
          relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    q = B.to(Quadratic{T}(4; D = zeros(RealT, 4), b = rnd(rng, T, 4),
                          lowRank = LowRank(rnd(rng, T, 4, 4), zeros(T, 4),
                                            Matrix{T}(I, 4, 4))))
    result = solve(q; method = ConjugateGradient(T;
                                                 preconditionerColumns = 0))
    @test result.status === :converged &&
          result.details.preconditionerColumns === :refused

    # No diagonal, n − 1 columns and one equality, so that every
    # coordinate is in the small set at 0 and the equality's row of the
    # bordered matrix is zero within its core: the count at 0 is certified
    # whatever A's scale beside the equality's column (the equilibration
    # scales that row to the rows it touches).
    n = 8
    U, f = rnd(rng, T, n, n - 1), rnd(rng, T, n)
    signs = RealT[-1, 1, 1, 1, -1, 1, -1]
    for scale in (1, 1e60, 1e-60, 1e150)
        q = B.to(Quadratic{T}(n; lowRank = [
            LowRank(U, zeros(T, n - 1),
                    Matrix{T}(Diagonal(RealT(scale) .* signs))),
            Equalities(f)]))
        ref = heldReference(q)
        check = definiteCheck(q; method = DirectEigen(T))
        @test check.status === :converged &&
              check.negativeCount == count(<(0), ref.values) &&
              abs(check.λ - ref.values[1]) <=
              1e3 * ε(T) * abs(ref.values[1])
    end

    # Couplings alone on a chain of three coordinates, held to an equality
    # that leaves the middle one out: the equality's entry of the core is
    # the difference of two equal terms, zero, and its row takes their
    # magnitude for its scale, so that its formation's rounding stays at
    # the rounding of an entry whatever A's scale beside the column's.
    f, ξ = rnd(rng, T, 2, 1), rnd(rng, T, 2)
    for scale in (1, 1e-60)
        chain = [PointwiseCoupling(k, k + 1, [1], [1],
                                   [RealT(scale) * ξ[k]]) for k in 1:2]
        q = B.to(Quadratic{T}(3; blockSizes = [1, 1, 1], b = rnd(rng, T, 3),
                              couplings = chain,
                              lowRank = Equalities(f; support = [1, 3])))
        ref = heldReference(q)
        check = definiteCheck(q; method = DirectEigen(T))
        @test check.status === :converged &&
              check.negativeCount == count(<(0), ref.values) &&
              solve(q).negativeCount == check.negativeCount
    end
end

# A quadratic on four blocks that the block path splits, held to equalities
# that join them: a factor group on each block and one on every block (the
# border's, group 5), with `coupled` a coupling of blocks 3 and 4 (one
# chunk for both), and three equalities with offsets, one on block 2
# (group 6) and two across blocks 1 to 3 (group 7). With `negative` the
# diagonal is −3 at coordinate 6, in block 2; with `pinned` the equality on
# block 2 fixes that coordinate, so that A is indefinite and positive
# definite on S's directions, and without it no equality reads the
# coordinate, a direction of S then, of negative curvature.
function heldBlocks(rng, T; negative = false, pinned = false,
                    coupled = false)
    RealT = real(T)
    sizes = [4, 3, 5, 4]
    n = sum(sizes)
    d = RealT.(1 .+ rand(rng, n))
    negative && (d[6] = -3)
    groups = LowRank[LowRank(rnd(rng, T, sizes[k], 1) .* RealT(3 // 10),
                             rnd(rng, T, 1), ones(T, 1, 1); support = [k])
                     for k in eachindex(sizes)]
    push!(groups, LowRank(rnd(rng, T, n, 1) ./ 4, rnd(rng, T, 1),
                          ones(T, 1, 1)))
    pin = zeros(T, sizes[2], 1)
    pin[2] = 1
    columns(rows, k, row) = (F = rnd(rng, T, rows, k);
                             negative && !pinned && (F[row, :] .= 0); F)
    equalities = [Equalities(pinned ? pin : columns(sizes[2], 1, 2),
                             rnd(rng, T, 1); support = [2]),
                  Equalities(columns(sum(sizes[1:3]), 2, 6), rnd(rng, T, 2);
                             support = [1, 2, 3])]
    couplings = coupled ? [PointwiseCoupling(3, 4, [1, 2], [2, 3],
                                             rnd(rng, T, 2) ./ 5)] : nothing
    return Quadratic{T}(n; c = randn(rng), b = rnd(rng, T, n), D = d,
                        blockSizes = sizes, couplings,
                        lowRank = [groups; equalities])
end

@testset "equalities: the block path, the equalities in its border \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # The block path of a quadratic held to equalities of its own
    # (developer notes §6, "Equalities on the block path"): its equality
    # groups go to the border, whose system holds their columns, and the
    # direct methods give there what they give on the whole path: the
    # point and the fields of S against the saddle-point reference, the
    # counts on S's directions, the checks, and the wall's span on top.
    rng = Xoshiro(8114)
    counted = DirectSolve(T; statusCounts = true)
    for (negative, pinned) in ((false, false), (true, false), (true, true)),
        coupled in (false, true)

        host = heldBlocks(rng, T; negative, pinned, coupled)
        q = B.to(host)
        ref = exactly(() -> heldReference(host), T)
        (; F, φ, n, condition, values) = ref
        negatives = count(<(0), values)
        @test negatives == (negative && !pinned)
        # By default the whole path; asked for, the block path sets the
        # equality groups aside beside the group on every block, or beside
        # the groups a caller names (none: the equality groups alone, and
        # the group on every block joins the blocks into one chunk).
        plan, whole = blockPlan(q; path = :blocks),
                      blockPlan(q; path = :whole)
        @test !Quadratics._isChunked(blockPlan(q)) &&
              !Quadratics._isChunked(whole) && Quadratics._isChunked(plan)
        @test plan.border == [5, 6, 7] &&
              length(plan.chunks) == (coupled ? 3 : 4)
        @test blockPlan(q; path = :blocks, border = [5]).border == [5, 6, 7]
        alone = blockPlan(q; path = :blocks, border = Int[])
        @test alone.border == [6, 7] && length(alone.chunks) == 1
        x, W = onS(ref), rnd(rng, T, n, 2)
        Y = fieldsOnS(ref, W)
        scale = normBound(q)
        terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
        for chosen in (plan, alone)
            a, b = solve(q; plan = chosen, method = counted),
                   solve(q; plan = whole, method = counted)
            @test a.status === b.status ===
                  (negatives == 0 ? :converged : :notConcave)
            @test a.negativeCount == b.negativeCount == negatives
            @test B.name == "CPU" || a.x isa B.array
            @test relativeError(a.x, x) <= 1e3 * condition * ε(T) &&
                  a.residual <= 100 * ε(T) &&
                  a.equalityError <= 100 * ε(T) * terms
        end
        fields = solve(q, B.to(W); plan)
        @test relativeError(fields.x, Y) <= 1e3 * condition * ε(T)
        # Both from one setup.
        x!, Y! = B.to(zeros(T, n)), B.to(zeros(T, n, 2))
        solve!(x!, Y!, q, B.to(W); plan)
        @test relativeError(x!, x) <= 1e3 * condition * ε(T) &&
              relativeError(Y!, Y) <= 1e3 * condition * ε(T)
        # The checks: the counts and the least eigenvalue on S's
        # directions, its vector one of them.
        for method in (DirectEigen(T), InertiaCount(T))
            a, b = definiteCheck(q; plan, method),
                   definiteCheck(q; plan = whole, method)
            @test a.status === b.status &&
                  a.negativeCount == b.negativeCount
            @test a.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
                  a.bracket[2] + 1e3 * ε(T) * scale
            a.w === nothing && continue
            # The eigenvector: a unit direction of S, its residual taken
            # on S's directions.
            @test abs(a.λ - values[1]) <= 1e3 * ε(T) * scale
            w = big.(Array(a.w))
            @test within(Float64(norm(w)), 1.0; rtol = 10 * ε(T))
            @test maximum(abs, F' * w) <=
                  100 * ε(T) * maximum(abs.(F)' * abs.(w))
            @test a.details.equalityError <=
                  100 * ε(T) * Float64(maximum(abs.(F)' * abs.(w)))
            @test norm(ref.Z' * (ref.A * w .- a.λ .* w)) <=
                  1e3 * ε(T) * scale
            @test a.residual <= 1e3 * ε(T)
        end
        # The wall's span on top, the two lowest directions of S a little
        # off: its equalities join the quadratic's own in the border.
        negatives == 0 || continue
        span = B.to(T.(ref.vectors[:, 1:2]) .+ rnd(rng, T, n, 2) ./ 1000)
        walled = solve(q; plan, wall = span)
        @test walled.status === :converged &&
              relativeError(walled.x, x) <= 1e3 * condition * ε(T)
        check = definiteCheck(q; plan, wall = span, method = DirectEigen(T))
        @test check.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
              check.bracket[2] + 1e3 * ε(T) * scale
    end
end

@testset "equalities: a mixed quadratic's direct solve on S \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(8113)
    C = complex(T)
    # A real block of two coordinates and a complex one of three, a real
    # factor group on the rows, a complex equality on the complex block and
    # a real one on every row: solved on the realification, whose
    # reference is the dense one of its stored parts.
    q = B.to(Quadratic{T}(
        8; blockSizes = [2, 3], fields = [:real, :complex],
        D = T.(1 .+ rand(rng, 5)), b = rnd(rng, T, 8),
        lowRank = [LowRank(rnd(rng, T, 8), T(1 // 5)),
                   Equalities(rnd(rng, C, 3, 1), rnd(rng, C, 1);
                              support = [2]),
                   Equalities(rnd(rng, T, 8, 1), rnd(rng, T, 1))]))
    ref = heldReference(Quadratics._realification(q))
    @test ref.m == 3
    result = solve(q)
    @test result.status === :converged && result.negativeCount == 0 &&
          relativeError(result.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    @test maximum(abs, Array(equalityErrors(q, result.x))) <= 1e3 * ε(T)
    check = definiteCheck(q; method = DirectEigen(T))
    @test abs(check.λ - ref.values[1]) <= 1e3 * ε(T) * normBound(q)
    # With a span named, the same on S (the elimination is exact for any
    # span): its columns are the realification's vectors, as the
    # quadratic's are.
    wall = B.to(rnd(rng, T, 8))
    walled = solve(q; wall)
    @test walled.status === :converged && walled.negativeCount == 0 &&
          relativeError(walled.x, onS(ref)) <= 1e3 * ref.condition * ε(T)
    check = definiteCheck(q; method = DirectEigen(T), wall)
    @test check.bracket[1] <= ref.values[1] <= check.bracket[2] &&
          check.bracket[2] - check.bracket[1] <= 1e3 * ε(T) * normBound(q)
end

# -----------------------------------------------------------------------------
# With the wall's span: the direct methods at the wall of A on S
# -----------------------------------------------------------------------------

# `definiteOnS`'s quadratic, pinned, with its diagonal shifted so that the
# least eigenvalue of A on S's directions is `target`: a shift of the
# diagonal moves the restriction's spectrum by itself, and its rounding
# moves the least eigenvalue by ε of the diagonal's size. A on S at the
# wall, inside it or beyond, on the host.
function wallOnS(rng, T; target, options...)
    RealT = real(T)
    held, _ = definiteOnS(rng, T; options...)
    λ = exactly(() -> heldReference(held).values[1], T)
    shift = RealT(target - λ) + zero(RealT)
    return Quadratic{T}(held.n; c = held.c, b = held.b,
                        D = held.D.diag .+ shift, lowRank = held.lowRank,
                        couplings = held.couplings,
                        blockSizes = held.layout.sizes)
end

@testset "equalities: the wall's span on S against the saddle-point \
          reference ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # A on S's directions at the wall, λ_min = ±10⁴ε below a second
    # eigenvalue of 0.03 to 0.6, and the wall's span named (developer
    # notes §6, "The span on S"): the point, the fields and λ_min's bracket
    # keep the precision of their type, where the plain solve on S loses
    # the wall's 1/λ_min. The spans: the restriction's eigenvector; that
    # turned by 10⁻⁶ toward a direction that is none of S's, as a check's
    # vector or the fields of a nearby point name it; with a third of an
    # equality's column added, which S's directions do not hold and the
    # span drops; and coarse, a tenth of a radian off, beside a column that
    # the wall does not need. With an equality group on every block, which
    # the span's columns join, and without one (`wide`), where they are a
    # group of their own, with its closure beside couplings.
    rng = Xoshiro(8114)
    RealT = real(T)
    tol = tolerance(T)
    for structure in (:none, :pairs, :chain), offsets in (true, false),
        wide in (true, false), sign in (1, -1)

        held = B.to(wallOnS(rng, T; target = sign * 1e4 * ε(T), structure,
                            offsets, wide))
        ref = exactly(() -> heldReference(held), T)
        (; A, F, φ, Z, n, m) = ref
        λ, scale = ref.values[1], normBound(held)
        @test sign * λ > 0 && abs(λ) < 2e4 * ε(T) && ref.values[2] > 0.01
        v = T.(ref.vectors[:, 1]) .+ zero(T)
        along = T.(F[:, 1]) .+ zero(T)
        # The reference's own solves beyond the working precision too: K
        # is as near to singular as the wall, and its solutions at
        # BigFloat's own precision are off by the wall's 1/λ_min.
        W = rnd(rng, T, n, 2)
        x, Y = exactly(() -> (onS(ref), fieldsOnS(ref, W)), T)
        terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
        fieldTerms = Float64(maximum(abs.(F)' * abs.(Y)))
        negative = sign > 0 ? 0 : 1
        coarse = turned(rng, v, 0.1)
        for span in (v, turned(rng, v, 1e-6), v .+ along ./ 3,
                     [coarse normalize(rnd(rng, T, n))])
            wall = B.to(span)
            result = solve(held; wall)
            fields = solve(held, B.to(W); wall)
            @test result.status === fields.status ===
                  (sign > 0 ? :converged : :notConcave) &&
                  result.negativeCount == negative
            @test B.name == "CPU" ||
                  (result.x isa B.array && fields.x isa B.array)
            @test relativeError(result.x, x) <= tol &&
                  relativeError(fields.x, Y) <= tol
            @test result.residual <= 100 * ε(T) &&
                  fields.residual <= 100 * ε(T)
            # The equalities hold at the point, and the fields lie on S's
            # directions, at the size of their terms (the point's are the
            # wall's 1/λ_min).
            @test result.equalityError <= 100 * ε(T) * terms &&
                  maximum(abs, F' * big.(Array(result.x)) .+ φ) <=
                  100 * ε(T) * terms
            @test fields.equalityError <= 100 * ε(T) * fieldTerms &&
                  maximum(abs, F' * big.(Array(fields.x))) <=
                  100 * ε(T) * fieldTerms
            # Into the caller's arrays from one setup.
            x!, Y! = similar(result.x), similar(fields.x)
            both = solve!(x!, Y!, held, B.to(W); wall)
            @test both[1].status === result.status &&
                  relativeError(x!, x) <= tol && relativeError(Y!, Y) <= tol

            # The check: λ_min of the restriction in a bracket of its
            # type's resolution, the count below zero, and the eigenvector,
            # a unit direction of S.
            check = definiteCheck(held; method = DirectEigen(T), wall)
            @test check.status === :converged && check.λ isa RealT &&
                  check.bracket[1] <= λ <= check.bracket[2]
            @test check.bracket[2] - check.bracket[1] <= 10 * ε(T) * scale
            @test check.negativeCount == negative
            @test B.name == "CPU" || check.w isa B.array
            w = big.(Array(check.w))
            onColumns = Float64(maximum(abs.(F)' * abs.(w)))
            @test within(Float64(norm(w)), 1.0; rtol = 10 * ε(T))
            @test maximum(abs, F' * w) <= 100 * ε(T) * onColumns &&
                  check.details.equalityError <= 100 * ε(T) * onColumns
            @test norm(Z' * (A * w .- check.λ .* w)) <= 1e3 * ε(T) * scale &&
                  check.residual <= 1e3 * ε(T)
            @test abs(1 - abs(dot(w, ref.vectors[:, 1]))) <= tol
            counted = definiteCheck(held; method = InertiaCount(T), wall)
            @test counted.status === (sign > 0 ? :definite : :notConcave) &&
                  counted.negativeCount == negative
            sign > 0 && @test countsAbove(λ, T) do method
                definiteCheck(held; method, wall)
            end
        end
        # A column that the equalities' columns span names no direction of
        # S; columns that agree on S's directions are one direction there;
        # and S has n − m directions: refused.
        @test_throws "names no direction of S" solve(held; wall = B.to(along))
        @test_throws "not independent" definiteCheck(
            held; method = InertiaCount(T), wall = B.to([v v .+ along]))
        @test_throws DimensionMismatch solve(
            held; wall = B.to(rnd(rng, T, n, n - m + 1)))
    end
end

# -----------------------------------------------------------------------------
# With the wall's span, by products
# -----------------------------------------------------------------------------

@testset "equalities: the wall's span on S by products \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Conjugate gradients and the check on the wall's complement with the
    # span named, on A at the wall of S, λ_min = ±10⁻⁷ there (developer
    # notes §7, "The wall's span by products" and "The check on the wall's
    # complement"): the span's columns are taken on S's directions, and
    # the complement is the directions of S that they are orthogonal to.
    # The point and the fields against the saddle-point reference, to the
    # tolerance times the condition number of A on that complement, where
    # the wall's 1/λ_min is 10⁷; the check's bracket around λ_min of A on
    # S; and beyond the wall the solve's verdict, with a direction of S.
    rng = Xoshiro(8115)
    RealT = real(T)
    method, check = ConjugateGradient(T), WallComplement(T)
    for structure in (:none, :pairs), wide in (true, false), sign in (1, -1)
        held = B.to(wallOnS(rng, T; target = sign * 1e-7, structure, wide))
        ref = exactly(() -> heldReference(held), T)
        (; A, F, φ, n) = ref
        λ, scale = ref.values[1], normBound(held)
        @test sign * λ > 0 && ref.values[2] > 0.01
        allowed = 1e3 * Float64(ref.values[end] / ref.values[2]) *
                  method.tolerance
        v = T.(ref.vectors[:, 1]) .+ zero(T)
        wall = B.to(turned(rng, v, 1e-4))
        W = rnd(rng, T, n, 2)
        result = solve(held; method, wall)
        fields = solve(held, B.to(W); method, wall)
        @test B.name == "CPU" ||
              (result.x isa B.array && fields.x isa B.array)
        @test result.details.wall.rank == 1 &&
              sign * only(fields.details.wall.θ) > 0
        if sign > 0
            x, Y = onS(ref), fieldsOnS(ref, W)
            @test result.status === fields.status === :converged
            @test relativeError(result.x, x) <= allowed &&
                  relativeError(fields.x, Y) <= allowed
            @test result.residual <= 10 * method.tolerance &&
                  fields.residual <= 10 * method.tolerance
            # On S, at the size of the equalities' terms.
            terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
            fieldTerms = Float64(maximum(abs.(F)' * abs.(Y)))
            @test result.equalityError <= 100 * ε(T) * terms &&
                  fields.equalityError <= 100 * ε(T) * fieldTerms
        else
            @test result.status === fields.status === :negativeCurvature
            d = big.(Array(fields.direction))
            @test within(Float64(norm(d)), 1.0; rtol = 100 * ε(T)) &&
                  real(d' * A * d) < 0 &&
                  maximum(abs, F' * d) <=
                  100 * ε(T) * Float64(maximum(abs.(F)' * abs.(d)))
        end

        # The check: λ_min of A on S in its bracket, the vector a unit
        # direction of S.
        checked = definiteCheck(held; method = check, wall, rng = Xoshiro(1))
        found = checked.details.wallComplement
        @test found.fallback === :none && found.rank == 1
        @test checked.bracket[1] <= λ <=
              checked.bracket[2] + 100 * ε(T) * scale
        @test sign > 0 ? checked.bracket[1] >= (1 - 1e-3) * λ :
                         checked.bracket[2] < 0
        @test B.name == "CPU" || checked.w isa B.array
        w = big.(Array(checked.w))
        onColumns = Float64(maximum(abs.(F)' * abs.(w)))
        @test within(Float64(norm(w)), 1.0; rtol = 100 * ε(T)) &&
              maximum(abs, F' * w) <= 100 * ε(T) * onColumns &&
              checked.details.equalityError <= 100 * ε(T) * onColumns
    end
end

# -----------------------------------------------------------------------------
# By products: the restricted quadratic, and the iterative methods on it
# -----------------------------------------------------------------------------

@testset "equalities: the restricted quadratic, A on S's directions and σ \
          on the equalities' span ($(B.name), $T)" for B in BACKENDS,
                                                      T in B.eltypes
    rng = Xoshiro(8120)
    RealT = real(T)
    for structure in (:none, :pairs, :chain), offsets in (true, false)
        held, _ = definiteOnS(rng, T; structure, offsets)
        held = B.to(held)
        restricted = Quadratics._restricted(held)
        r = restricted.quadratic
        @test sum(equalityCount(r)) == 0 && r.n == held.n &&
              r.layout == held.layout && eltype(r) === T
        @test restricted.σ == RealT(normBound(held)) &&
              restricted.products == sum(equalityCount(held))
        @test B.name == "CPU" || first(r.lowRank).U isa B.array
        ref, dense = exactly(T) do
            heldReference(held), denseHomogeneous(r)[1]
        end
        (; A, b, F, φ) = ref
        G = F' * F
        Π = F * (G \ F')
        P = I - Π
        x₀ = -F * (G \ φ)
        σ = big(restricted.σ)
        gram = Float64(cond(ComplexF64.(G)))
        # The operator: PAP + σΠ, to the rounding of the stored parts.
        AS = -dense[2:end, 2:end]
        @test norm(AS .- (P * A * P .+ σ .* Π)) <=
              1e3 * gram * ε(T) * (norm(A) + σ)
        # The linear part: half the gradient at z = 0 of z ↦ q(x₀ + Pz),
        # which lies on the directions.
        bS = dense[2:end, 1]
        @test norm(bS .- P * (b .- A * x₀)) <=
              1e3 * gram * ε(T) * (norm(b) + norm(A) * norm(x₀) + norm(A))
        # So its maximizer is the maximizer over S, less x₀, and its
        # spectrum the restriction's with σ once for each equality.
        @test relativeError(x₀ .+ AS \ bS, onS(ref)) <=
              1e3 * ref.condition * ε(T)
        values = exactly(T) do
            hermitianEigen(JuliaBackend(), (AS .+ AS') ./ 2)[1]
        end
        @test abs(values[1] - ref.values[1]) <=
              1e3 * gram * ε(T) * (norm(A) + σ)
        @test count(λ -> abs(λ - σ) <= 1e3 * gram * ε(T) * (norm(A) + σ),
                    values) >= ref.m
    end
    # A factor group that the equalities do not meet is kept as it is; the
    # others, their columns on the directions, are one group on every
    # block with the pointwise part's.
    apart = LowRank(rnd(rng, T, 4), T(3 // 10); support = [3])
    q = B.to(Quadratic{T}(9; blockSizes = [3, 2, 4],
                          D = RealT.(1 .+ rand(rng, 9)),
                          lowRank = [apart, LowRank(rnd(rng, T, 9), zero(T)),
                                     Equalities(rnd(rng, T, 5, 1);
                                                support = [1, 2])]))
    r = Quadratics._restricted(q).quadratic
    kept = only(group for group in r.lowRank if group.support == [3])
    given = only(group for group in q.lowRank if group.support == [3])
    @test isequal(Array(kept.U), Array(given.U)) &&
          isequal(Array(kept.β), Array(given.β)) &&
          isequal(Array(kept.C), Array(given.C))
    @test sort([(length(group.support), size(group.U, 2))
                for group in r.lowRank]) == [(1, 1), (3, 3)]
    # A zero operator takes σ = 1.
    flat = B.to(Quadratic{T}(4; b = rnd(rng, T, 4),
                             lowRank = Equalities(rnd(rng, T, 4))))
    @test Quadratics._restricted(flat).σ == 1
end

@testset "equalities: conjugate gradients on S against the saddle-point \
          reference ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(8121)
    method = ConjugateGradient(T)
    tolerance = method.tolerance
    for structure in (:none, :pairs, :chain), offsets in (true, false)
        held, plain = definiteOnS(rng, T; structure, offsets)
        held, plain = B.to(held), B.to(plain)
        ref = exactly(() -> heldReference(held), T)
        (; F, φ, n, condition) = ref
        x = onS(ref)
        # A is indefinite, and positive definite on S's directions.
        @test solve(plain).status === :notConcave && ref.values[1] > 0
        result = solve(held; method)
        @test result.status === :converged && result.iterations > 0 &&
              result.products > sum(equalityCount(held))
        @test B.name == "CPU" || result.x isa B.array
        @test relativeError(result.x, x) <= 1e3 * condition * tolerance
        @test result.residual <= 10 * tolerance
        # On S, as the direct solve leaves it: the equalities' own error at
        # the size of their terms.
        terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
        @test result.equalityError <= 100 * ε(T) * terms &&
              maximum(abs, F' * big.(Array(result.x)) .+ φ) <=
              100 * ε(T) * terms
        # The certificate is the error's on the directions, in BigFloat.
        e = ref.Z' * (ref.b .- ref.A * big.(Array(result.x)))
        @test Float64(norm(e)) <=
              2 * result.residual * Float64(normBound(held) * norm(x) +
                                            norm(ref.b)) +
              1e3 * ε(T) * Float64(norm(ref.A) * norm(x) + norm(ref.b))

        # The fields: K⁻¹[W; 0], on S's directions.
        W = rnd(rng, T, n, 2)
        fields = solve(held, B.to(W); method)
        Y = fieldsOnS(ref, W)
        @test fields.status === :converged &&
              relativeError(fields.x, Y) <= 1e3 * condition * tolerance
        @test fields.residual <= 10 * tolerance
        fieldTerms = Float64(maximum(abs.(F)' * abs.(Y)))
        @test fields.equalityError <= 100 * ε(T) * fieldTerms &&
              maximum(abs, F' * big.(Array(fields.x))) <=
              100 * ε(T) * fieldTerms

        # Both from one setup, into the caller's arrays.
        x!, Y! = B.to(zeros(T, n)), B.to(zeros(T, n, 2))
        both = solve!(x!, Y!, held, B.to(W); method)
        @test both[1].status === both[2].status === :converged &&
              relativeError(x!, x) <= 1e3 * condition * tolerance &&
              relativeError(Y!, Y) <= 1e3 * condition * tolerance
        @test both[1].equalityError <= 100 * ε(T) * terms &&
              both[2].equalityError <= 100 * ε(T) * fieldTerms
        # A caller's directions, a little off S's: deflated on their parts
        # there, to the same solutions.
        directions = B.to(T.(ref.vectors[:, 1:2]) .+ rnd(rng, T, n, 2) ./ 50)
        deflated = solve(held; method, deflation = directions)
        @test deflated.status === :converged &&
              relativeError(deflated.x, x) <= 1e3 * condition * tolerance &&
              deflated.equalityError <= 100 * ε(T) * terms
        deflated = solve(held, B.to(W); method, deflation = directions)
        @test deflated.status === :converged &&
              relativeError(deflated.x, Y) <= 1e3 * condition * tolerance
    end
    # Without the pin the negative coordinate is a direction of S: the
    # solve ends on a negative curvature, with a unit direction of S on
    # which A is negative.
    for structure in (:none, :pairs)
        held, _ = definiteOnS(rng, T; structure, pinned = false)
        held = B.to(held)
        ref = exactly(() -> heldReference(held), T)
        result = solve(held; method)
        @test result.status === :negativeCurvature
        d = big.(Array(result.direction))
        @test B.name == "CPU" || result.direction isa B.array
        @test within(Float64(norm(d)), 1.0; rtol = 10 * ε(T)) &&
              maximum(abs, ref.F' * d) <=
              100 * ε(T) * maximum(abs.(ref.F)' * abs.(d)) &&
              real(d' * ref.A * d) < 0
    end
end

# -----------------------------------------------------------------------------
# By products: the preconditioner held to S's directions
# -----------------------------------------------------------------------------

# A positive definite quadratic on blocks of sizes [3, 2, 4]: a positive
# diagonal, by `structure` no couplings, couplings in pairs or a component
# of three coordinates, each small beside it, and a positive factor group;
# held to `m` equalities on every block: general columns with offsets, or
# with `orthonormal` the complement of the span of orthonormal columns
# (`_heldToSpan`), as a wall's is held. With `graded`, two diagonal entries
# are √ε of the others, so that the Gram matrix FᴴM⁻¹F of a preconditioner
# from the diagonal has a condition number of 1/√ε. Returns (held, plain,
# thinned), the last the pointwise part alone held to the same equalities.
function positiveOnS(rng, T; structure = :none, m = 3, orthonormal = false,
                     graded = false)
    RealT = real(T)
    sizes, n = [3, 2, 4], 9
    d = RealT.(2 .+ rand(rng, n))
    graded && (d[[4, 8]] .*= sqrt(eps(RealT)))
    couplings = structure === :none ? nothing :
        [PointwiseCoupling(1, 3, [1, 3], [2, 4], rnd(rng, T, 2) ./ 4);
         structure === :chain ?
         [PointwiseCoupling(2, 3, [1], [2], rnd(rng, T, 1) ./ 4)] : []]
    pointwise = (; D = d, blockSizes = sizes, couplings)
    soft = LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2), RealT[1 1//5; 1//5 1//2])
    plain = Quadratic{T}(n; c = randn(rng), b = rnd(rng, T, n), pointwise...,
                         lowRank = soft)
    if orthonormal
        span = Matrix(qr(rnd(rng, T, n, m)).Q)[:, 1:m]
        return Quadratics._heldToSpan(plain, span), plain,
               Quadratics._heldToSpan(Quadratic{T}(n; pointwise...), span)
    end
    equalities = Equalities(rnd(rng, T, n, m), rnd(rng, T, m))
    return Quadratic{T}(n; c = plain.c, b = Array(plain.b), pointwise...,
                        lowRank = [soft, equalities]),
           plain, Quadratic{T}(n; pointwise..., lowRank = equalities)
end

# The preconditioner that conjugate gradients with `method` apply on the
# restricted quadratic of a quadratic held to equalities, as a dense matrix
# on the host (its columns at the identity), with its setup: held to the
# equalities' directions, or M⁻¹ as it is given for `held = nothing`.
function densePreconditioner(method, restricted, B, T; held = restricted)
    r = restricted.quadratic
    workspace = Workspace()
    setup = Quadratics._cgSetup(method, r, workspace; held)
    E = B.to(Matrix{T}(I, r.n, r.n))
    Z = similar(E, Quadratics._preconditionedEltype(setup, E), size(E)...)
    Quadratics._precondition!(Z, E, setup, r, workspace)
    @test B.name == "CPU" || Z isa B.array
    return Array(Z), setup
end

@testset "equalities: a preconditioner held to S's directions against its \
          dense form ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8123)
    # A positive pointwise part under :auto, with general equalities and
    # with a span's complement, and one graded so that FᴴM⁻¹F is far from
    # the identity; then |D| of a diagonal with a negative entry, alone and
    # beside couplings (`definiteOnS`, held to four equalities).
    cases = vec([(; structure, m, orthonormal, graded = false, kind = :auto)
                 for structure in (:none, :pairs, :chain),
                     (m, orthonormal) in ((1, false), (3, true), (6, false))])
    append!(cases, [(; structure, m = 3, orthonormal = false, graded = true,
                     kind = :auto) for structure in (:none, :pairs)])
    append!(cases, [(; structure, m = 4, orthonormal = false, graded = false,
                     kind = :diagonal)
                    for structure in (:none, :pairs, :chain)])
    for case in cases
        (; structure, m, orthonormal, graded, kind) = case
        held, _, thinned = kind === :auto ?
            positiveOnS(rng, T; structure, m, orthonormal, graded) :
            (definiteOnS(rng, T; structure)..., nothing)
        n = held.n
        restricted = Quadratics._restricted(B.to(held))
        method = ConjugateGradient(T; preconditioner = kind)
        # M⁻¹ as it is applied without the equalities: the reference's data.
        bare, _ = densePreconditioner(method, restricted, B, T;
                                      held = nothing)
        ref = exactly(() -> heldReference(held), T)
        (; F, Z) = ref
        heldForm, Π, gram = exactly(T) do
            Minv = (big.(bare) .+ big.(bare)') ./ 2
            Π = F * ((F' * F) \ F')
            σ = big(restricted.σ)
            # (The Gram matrix's condition from its eigenvalues here:
            # computed in Float64 it stops near 1/ε of that type, below
            # the 1/√ε that BigFloat's graded case has.)
            G = F' * Minv * F
            scales = hermitianEigen(JuliaBackend(), (G .+ G') ./ 2)[1]
            Z * ((Z' * inv(Minv) * Z) \ Z') .+ Π ./ σ, Π,
            Float64(scales[end] / scales[1])
        end
        graded && @test gram > 1e-2 / sqrt(ε(T))
        # Held: the inverse of M on the directions, and 1/σ on the span, to
        # the rounding of its thin products whatever the Gram matrix's
        # condition.
        H, setup = densePreconditioner(method, restricted, B, T)
        @test setup.held isa Quadratics._HeldPreconditioner
        @test norm(H .- heldForm) <= 100 * ε(T) * norm(heldForm)
        # Hermitian positive definite, and its range apart from the span:
        # the directions' part of a column stays on them.
        @test norm(H .- H') <= 100 * ε(T) * norm(H)
        values = exactly(T) do
            hermitianEigen(JuliaBackend(), (big.(H) .+ big.(H)') ./ 2)[1]
        end
        @test values[1] > 0
        @test norm(Π * H * (I - Π)) <= 100 * ε(T) * norm(heldForm)
        thinned === nothing && continue
        # One mechanism: on the directions it is the direct solve of the
        # thinned quadratic, the pointwise part alone held to the
        # equalities, for which M is that part itself.
        W = rnd(rng, T, n, 2)
        fields = solve(B.to(thinned), B.to(W))
        condition = exactly(() -> heldReference(thinned).condition, T)
        @test fields.status === :converged &&
              relativeError(big.(H) * big.(W) .-
                            Π * big.(W) ./ big(restricted.σ),
                            big.(Array(fields.x))) <=
              1e3 * condition * ε(T)
    end
    # The guard: there is nothing to hold where the Gram matrix FᴴM⁻¹F is
    # not positive definite (an M that is not) or not finite.
    held, _, _ = positiveOnS(rng, T)
    restricted = Quadratics._restricted(B.to(held))
    for bare! in ((Z, E) -> (Z .= .-E), (Z, E) -> fill!(Z, NaN))
        @test Quadratics._heldPreconditioner(restricted, bare!, T) === nothing
    end
    @test Quadratics._heldPreconditioner(restricted, (Z, E) -> (Z .= E),
                                         T) isa
          Quadratics._HeldPreconditioner
    # A solve then runs without a preconditioner, and says so: two
    # equalities on a coordinate whose diagonal entry is ε² of the others,
    # which M⁻¹ scales into one column to rounding, and which leave A well
    # conditioned on the directions.
    n = 7
    d = real(T).(1 .+ rand(rng, n))
    d[3] = ε(T)^2
    tied = Quadratic{T}(n; b = rnd(rng, T, n), D = d,
                        lowRank = Equalities(rnd(rng, T, n, 2),
                                             rnd(rng, T, 2)))
    ref = exactly(() -> heldReference(tied), T)
    method = ConjugateGradient(T)
    result = solve(B.to(tied); method)
    @test result.status === :converged &&
          result.details == (; preconditioner = :refused) &&
          relativeError(result.x, exactly(() -> onS(ref), T)) <=
          1e3 * ref.condition * method.tolerance
end

@testset "equalities: conjugate gradients on S with the preconditioner \
          held to its directions ($(B.name), $T)" for B in BACKENDS,
                                                      T in precisionTypes(B)
    rng = Xoshiro(8124)
    RealT = real(T)
    tolerance = ConjugateGradient(T).tolerance
    for (structure, kind) in ((:none, :auto), (:pairs, :auto),
                              (:chain, :auto), (:none, :diagonal),
                              (:pairs, :diagonal))

        held = kind === :auto ? first(positiveOnS(rng, T; structure)) :
                                first(definiteOnS(rng, T; structure))
        held = B.to(held)
        ref = exactly(() -> heldReference(held), T)
        (; F, φ, n, condition) = ref
        x = onS(ref)
        method = ConjugateGradient(T; preconditioner = kind)
        # The maximizer over S, with its certificates.
        result = solve(held; method)
        @test result.status === :converged && isempty(result.details)
        @test B.name == "CPU" || result.x isa B.array
        @test relativeError(result.x, x) <= 1e3 * condition * tolerance
        @test result.residual <= 10 * tolerance
        terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
        @test result.equalityError <= 100 * ε(T) * terms
        # The fields, and both from one setup.
        W = rnd(rng, T, n, 2)
        Y = fieldsOnS(ref, W)
        fields = solve(held, B.to(W); method)
        @test fields.status === :converged && isempty(fields.details) &&
              relativeError(fields.x, Y) <= 1e3 * condition * tolerance
        @test fields.residual <= 10 * tolerance
        fieldTerms = Float64(maximum(abs.(F)' * abs.(Y)))
        @test fields.equalityError <= 100 * ε(T) * fieldTerms
        x!, Y! = B.to(zeros(T, n)), B.to(zeros(T, n, 2))
        both = solve!(x!, Y!, held, B.to(W); method)
        @test both[1].status === both[2].status === :converged &&
              relativeError(x!, x) <= 1e3 * condition * tolerance &&
              relativeError(Y!, Y) <= 1e3 * condition * tolerance
        # A caller's directions are deflated beside it.
        directions = B.to(T.(ref.vectors[:, 1:2]) .+ rnd(rng, T, n, 2) ./ 50)
        deflated = solve(held, B.to(W); method, deflation = directions)
        @test deflated.status === :converged &&
              relativeError(deflated.x, Y) <= 1e3 * condition * tolerance
    end

    # Neither σ nor the span is in the iteration: with σ a million times
    # the bound on ‖A‖ the held solves take the iterations they took, to
    # the same fields.
    held = B.to(first(positiveOnS(rng, T; structure = :pairs)))
    ref = exactly(() -> heldReference(held), T)
    (; n, condition) = ref
    W = rnd(rng, T, n, 2)
    Y = fieldsOnS(ref, W)
    counts = map((1, 10^6)) do factor
        restricted = Quadratics._restricted(held;
                                            σ = factor * normBound(held))
        X = B.to(zeros(T, n, 2))
        result = Quadratics._heldSolve!(ConjugateGradient(T), held, X,
                                        B.to(W), Workspace(); restricted)
        @test result.status === :converged &&
              relativeError(X, Y) <= 1e3 * condition * tolerance
        result.iterations
    end
    @test abs(counts[1] - counts[2]) <= 1

    # D ≻ 0 plus a part of rank k, held to m equalities: on the directions
    # the held pencil is the identity plus a part of rank k at most, about
    # k + 1 steps.
    n, k, m = 40, 2, 3
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          D = RealT.(1 .+ rand(rng, n)),
                          lowRank = [LowRank(rnd(rng, T, n, k), zeros(T, k),
                                             RealT[3 0; 0 5]),
                                     Equalities(rnd(rng, T, n, m),
                                                rnd(rng, T, m))]))
    result = solve(q; method = ConjugateGradient(T))
    @test result.status === :converged && result.iterations <= k + 2
end

@testset "equalities: columns of the factored part in a preconditioner \
          held to S's directions ($(B.name), $T)" for B in BACKENDS,
                                                      T in B.eltypes
    # The preconditioner M = P + U₁Λ₁U₁ᴴ made for the quadratic without its
    # equalities (developer notes §7, "Columns in the preconditioner") and
    # held to their directions as any other is: against its dense form
    # Z(ZᴴMZ)⁻¹Zᴴ + Π/σ, and taken under its count on the directions, which
    # the equalities' Gram matrix in M⁻¹ gives from M's own.
    rng = Xoshiro(8125)
    RealT = real(T)
    tolerance = ConjugateGradient(T).tolerance
    # The preconditioner applied on the restricted quadratic, on the host,
    # with its setup.
    function applied(method, restricted)
        r = restricted.quadratic
        workspace = Workspace()
        setup = Quadratics._cgSetup(method, r, workspace; held = restricted)
        E = B.to(Matrix{T}(I, r.n, r.n))
        Z = similar(E, Quadratics._preconditionedEltype(setup, E), size(E)...)
        Quadratics._precondition!(Z, E, setup, r, workspace)
        @test B.name == "CPU" || Z isa B.array
        return Array(Z), setup
    end
    # The dense forms: A and its pointwise part P from the stored parts
    # (the factor group's term taken off A), and M held to the directions.
    function references(held, plain, restricted)
        ref = exactly(() -> heldReference(held), T)
        return ref, exactly(T) do
            soft = only(plain.lowRank)
            U, C = big.(Array(soft.U)), big.(Array(soft.C))
            A = exactSystem(plain)[1]
            Π = ref.F * ((ref.F' * ref.F) \ ref.F')
            heldForm(M) = ref.Z * ((ref.Z' * M * ref.Z) \ ref.Z') .+
                          Π ./ big(restricted.σ)
            valuesOnS(M) = hermitianEigenvalues(
                JuliaBackend(), Hermitian(ref.Z' * M * ref.Z))
            (; A, P = A - U * C * U', heldForm, valuesOnS)
        end
    end
    agrees(H, exact, values) =
        norm(H .- exact) <=
        1e3 * ε(T) * Float64(values[end] / values[1]) * norm(exact)

    for structure in (:none, :pairs, :chain)
        # A positive pointwise part: the factor group's two columns kept,
        # M is the quadratic's own operator, and the held iteration ends
        # at once.
        held, plain, _ = positiveOnS(rng, T; structure)
        restricted = Quadratics._restricted(B.to(held))
        ref, (; A, heldForm, valuesOnS) =
            references(held, plain, restricted)
        method = ConjugateGradient(T; preconditionerColumns = :positive)
        H, setup = applied(method, restricted)
        @test setup.columns.kept == 2 && setup.columns.negativeCount == 0 &&
              setup.held isa Quadratics._HeldPreconditioner
        @test agrees(H, heldForm(A), valuesOnS(A))
        result = solve(B.to(held); method)
        @test result.status === :converged && result.iterations <= 2 &&
              relativeError(result.x, onS(ref)) <=
              1e3 * ref.condition * tolerance
        @test result.details == (; preconditionerColumns =
                                   (; kept = 2, negativeCount = 0))

        # A pointwise part with a negative entry on a coordinate that an
        # equality fixes: it has one negative eigenvalue and none on the
        # directions, which the Gram matrix's one negative eigenvalue
        # says: it serves, alone (no column) and with the group's columns.
        held, plain = definiteOnS(rng, T; structure)
        restricted = Quadratics._restricted(B.to(held))
        ref, (; A, P, heldForm, valuesOnS) =
            references(held, plain, restricted)
        for (rule, M) in ((0, P), (:positive, A))
            method = ConjugateGradient(T; preconditionerColumns = rule)
            values = valuesOnS(M)
            @test values[1] > 0
            H, setup = applied(method, restricted)
            @test setup.columns.negativeCount == 1 &&
                  setup.columns.kept == (rule == 0 ? 0 : 2) &&
                  setup.held isa Quadratics._HeldPreconditioner
            @test agrees(H, heldForm(M), values)
            positive = exactly(T) do
                hermitianEigen(JuliaBackend(), (big.(H) .+ big.(H)') ./ 2)[1]
            end
            @test positive[1] > 0
            result = solve(B.to(held); method)
            @test result.status === :converged &&
                  relativeError(result.x, onS(ref)) <=
                  1e3 * ref.condition * tolerance
            @test result.details.preconditionerColumns ==
                  (; kept = setup.columns.kept, negativeCount = 1)
            rule === :positive && @test result.iterations <= 2
        end
        # Without the pin the negative coordinate is a direction of S: the
        # count on the directions fails, and M is refused.
        held, _ = definiteOnS(rng, T; structure, pinned = false)
        restricted = Quadratics._restricted(B.to(held))
        _, setup = applied(ConjugateGradient(T; preconditionerColumns = 0),
                           restricted)
        @test setup.columns === :refused
    end
end

@testset "equalities: columns in the preconditioner of a held quadratic \
          that a block plan splits ($(B.name), $T)" for B in BACKENDS,
                                                        T in machineTypes(B)
    # M is made for the quadratic without its equalities (developer notes
    # §7, "Columns in the preconditioner") and split as that quadratic's
    # structure is ("The set-up by the block plan"). Three large negative
    # diagonal entries, each on a coordinate that an equality fixes: M has
    # three negative eigenvalues, counted through its plan's border, and
    # none on the directions, where it is taken.
    rng = Xoshiro(6127)
    tolerance = ConjugateGradient(T).tolerance
    host = splitQuadratic(rng, T; wide = true, flips = 3)
    n = host.q.n
    F = zeros(T, n, 3)
    for (j, i) in enumerate(host.flipped)
        F[i, j] = 1
    end
    held = Quadratic{T}(n; host.parts...,
                        lowRank = [host.groups; Equalities(F)])
    # The maximizer on S by the saddle-point matrix of the stored parts.
    x, κ = exactly(T) do
        A, b = exactSystem(host.q)
        K = [A big.(F); big.(F)' zeros(eltype(A), 3, 3)]
        (K \ [b; zeros(eltype(A), 3)])[1:n], cond(ComplexF64.(K))
    end
    @test 0 < κ < Inf
    method = ConjugateGradient(T; preconditionerColumns = :positive)
    result = solve(B.to(held); method)
    @test result.status === :converged && result.iterations <= 4 &&
          relativeError(result.x, x) <= 1e3 * κ * tolerance
    @test result.details == (; preconditionerColumns =
                               (; kept = host.positive, negativeCount = 3))
end

@testset "equalities: the Lanczos checks on S \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(8122)
    RealT = real(T)
    for structure in (:none, :pairs, :chain), pinned in (true, false)
        held, _ = definiteOnS(rng, T; structure, pinned)
        held = B.to(held)
        ref = exactly(() -> heldReference(held), T)
        (; A, F, Z, values) = ref
        negative = count(<(0), values)
        scale = normBound(held)
        direct = definiteCheck(held; method = DirectEigen(T))
        split = nothing
        for method in (PreconditionedLanczos(T), SplitLanczos(T))
            check = definiteCheck(held; method)
            resolution = max(method isa SplitLanczos ?
                             method.lanczos.tolerance : method.tolerance,
                             ε(T))
            @test check.status === :converged && check.λ isa RealT
            # The eigenvalue of A on S's directions, in the bracket.
            @test abs(check.λ - values[1]) <= 10 * resolution * scale
            @test check.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
                  check.bracket[2] + 1e3 * ε(T) * scale
            @test check.negativeCount === nothing ||
                  check.negativeCount == negative
            @test sign(check.λ) == sign(values[1]) ==
                  sign(direct.λ)
            # The vector: a unit direction of S, an eigenvector of the
            # restriction to the check's tolerance, as its residual says.
            @test B.name == "CPU" || check.w isa B.array
            w = big.(Array(check.w))
            @test within(Float64(norm(w)), 1.0; rtol = 10 * ε(T))
            @test maximum(abs, F' * w) <=
                  100 * ε(T) * maximum(abs.(F)' * abs.(w))
            @test check.details.equalityError <=
                  100 * ε(T) * Float64(maximum(abs.(F)' * abs.(w)))
            projected = Float64(norm(Z' * (A * w .- check.λ .* w)))
            @test projected <= 10 * resolution * scale &&
                  within(check.residual, projected / Float64(scale);
                         rtol = 1e-3, atol = 1e3 * ε(T))
            method isa SplitLanczos && (split = check)
        end
        # The split's lower end is the tighter one, where it certifies.
        @test haskey(split.details, :split)
        # A carried check is made afresh on a held quadratic: the split's
        # own result.
        carried = definiteCheck(held;
                                method = CarriedSplit(SplitLanczos(T), split,
                                                      zero(RealT)))
        @test carried.λ == split.λ && carried.bracket == split.bracket &&
              isequal(Array(carried.w), Array(split.w))
        # From a warm start off S's directions, and into the caller's
        # vector.
        start = B.to(T.(ref.vectors[:, 1:1]) .+ rnd(rng, T, held.n, 1) ./ 20)
        w! = similar(direct.w)
        warm = definiteCheck!(w!, held; method = PreconditionedLanczos(T),
                              warmStart = start)
        @test warm.status === :converged &&
              abs(warm.λ - values[1]) <=
              10 * PreconditionedLanczos(T).tolerance * scale &&
              isequal(Array(w!), Array(warm.w))
    end
end

@testset "equalities: the shift-and-invert Davidson on S \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Without rule parts the method holds the equalities in the shifted
    # systems that it shares with the direct check (developer notes §11,
    # "Equalities and the wall's span"): its counts and solves are those of
    # A on S's directions, and the iteration is kept on them. Its bracket
    # is the enclosure's from its vector, read from the stored parts on the
    # directions, so that it holds the eigenvalue of the stored parts and
    # not only to the rounding of a count.
    rng = Xoshiro(8131)
    RealT = real(T)
    cold = ShiftInvertDavidson(T; startMethod = nothing)
    for structure in (:none, :pairs, :chain), pinned in (true, false)
        held, _ = definiteOnS(rng, T; structure, pinned)
        held = B.to(held)
        ref = exactly(() -> heldReference(held), T)
        (; A, F, Z, values) = ref
        scale = normBound(held)
        direct = definiteCheck(held; method = DirectEigen(T))
        for method in (ShiftInvertDavidson(T), cold)
            check = definiteCheck(held; method)
            @test check.status === :converged && check.λ isa RealT
            @test abs(check.λ - values[1]) <= 1e3 * ε(T) * scale
            @test sign(check.λ) == sign(values[1]) == sign(direct.λ)
            # The bracket, from the vector: it holds the eigenvalue of the
            # stored parts as it is, and is no wider than its allowance.
            enclosure = enclosureChecks(check, values, T)
            @test enclosure.lower === :enclosed
            @test check.negativeCount === (pinned ? 0 : nothing)
            # The vector: a unit direction of S, an eigenvector of the
            # restriction to the method's tolerance, as its residual says.
            @test B.name == "CPU" || check.w isa B.array
            w = big.(Array(check.w))
            @test within(Float64(norm(w)), 1.0; rtol = 10 * ε(T))
            @test maximum(abs, F' * w) <=
                  100 * ε(T) * maximum(abs.(F)' * abs.(w))
            @test check.details.equalityError <=
                  100 * ε(T) * Float64(maximum(abs.(F)' * abs.(w)))
            projected = Float64(norm(Z' * (A * w .- check.λ .* w)))
            @test projected <= 10 * method.tolerance * scale
            @test check.residual <= 10 * method.tolerance
        end
        # From a warm start off S's directions, from the span of a wall
        # whose columns are off them too, and into the caller's vector.
        start = B.to(T.(ref.vectors[:, 1:1]) .+ rnd(rng, T, held.n, 1) ./ 20)
        warm = definiteCheck(held; method = cold, warmStart = start)
        @test warm.status === :converged
        enclosureChecks(warm, values, T)
        wall = B.to(hcat(T.(ref.vectors[:, 1:1]) .+
                         rnd(rng, T, held.n, 1) ./ 20,
                         rnd(rng, T, held.n, 1)))
        w! = similar(direct.w)
        spanned = definiteCheck!(w!, held; method = cold, wall)
        @test spanned.status === :converged &&
              isequal(Array(w!), Array(spanned.w))
        enclosureChecks(spanned, values, T)
        # A span that holds the eigenvector starts the iteration converged:
        # one shift, whose solve the closing takes.
        exact = B.to(hcat(T.(ref.vectors[:, 1:1]), rnd(rng, T, held.n, 1)))
        @test definiteCheck(held; method = cold,
                            wall = exact).details.shifts == 1
    end
end

# Two isolated coordinates of equal diagonal μ below the rest, and an
# equality along their difference: on S's directions the bottom eigenvalue
# is μ exactly, at their sum, so a Lanczos check's shift meets the two
# diagonal entries, its congruence floors them, and the equalities' span has
# half of one column's weight there.
function flooredOnS(rng, T; n = 30, μ = 0.25, m = 2)
    RealT = real(T)
    d = RealT.(1 .+ rand(rng, n))
    d[1:2] .= μ
    U = rnd(rng, T, n, 3) ./ RealT(sqrt(n))
    U[1:2, :] .= 0
    F = rnd(rng, T, n, m)
    F[1:2, :] .= 0
    F[:, 1] .= 0
    F[1, 1], F[2, 1] = 1, -1
    return Quadratic{T}(n; D = Diagonal(d),
                        lowRank = [LowRank(U, Matrix{RealT}(I, 3, 3)),
                                   Equalities(F)])
end

@testset "equalities: Lanczos's congruence held to S's directions \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # The run's operator is Ñ = P̃ Fᴴ(A − σ)F P̃ + F̂F̂ᴴ, the congruence of
    # the restricted operator on the scaled directions and 1 on the scaled
    # span (developer notes §7, "Lanczos's congruence held").
    rng = Xoshiro(8126)
    RealT = real(T)
    method = PreconditionedLanczos(T)
    resolution = max(method.tolerance, ε(T))

    # Applied as the wrap of today's product, against its dense form, with
    # the diagonal's congruence at a shift; and a congruence still: on the
    # directions, x̃ᴴÑx̃ = xᴴ(A − σ)x for x̃ = F⁻¹x.
    held, _, _ = positiveOnS(rng, T)
    restricted = Quadratics._restricted(B.to(held))
    r = restricted.quadratic
    n = r.n
    σ = RealT(1 // 3)
    scaling = inv.(sqrt.(abs.(r.D.diag .- σ)))
    base = Quadratics._Congruence(r, nothing, scaling, σ, nothing)
    congruence = Quadratics._heldCongruence(base, restricted, Workspace())
    @test congruence.held !== nothing &&
          (B.name == "CPU" || congruence.held isa B.array)
    applied = Array(Quadratics._applyN(congruence,
                                       B.to(Matrix{T}(I, n, n)),
                                       Workspace()))
    ref = exactly(() -> heldReference(held), T)
    dense, onDirections, exact = exactly(T) do
        Γ = Diagonal(big.(Array(scaling)))
        AS = exactSystem(r)[1]
        N = Γ * (AS - big(σ) * I) * Γ
        F̂ = Matrix(qr(Γ * ref.F).Q)[:, 1:ref.m]
        P̃ = I - F̂ * F̂'
        X̃ = Γ \ ref.Z
        P̃ * N * P̃ .+ F̂ * F̂', X̃' * big.(applied) * X̃,
        ref.Z' * (ref.A - big(σ) * I) * ref.Z
    end
    @test norm(applied .- dense) <= 100 * ε(T) * norm(dense)
    @test norm(onDirections .- exact) <= 1e3 * ε(T) * norm(exact)

    # Scaled columns that are dependent to rounding have no basis to hold
    # to: the run goes without a congruence.
    steep = fill!(similar(scaling), 1)
    steep .= ifelse.(B.to(collect(1:n)) .== 1, inv(ε(T)), steep)
    refused = Quadratics._heldCongruence(
        Quadratics._Congruence(r, nothing, steep, σ, nothing), restricted,
        Workspace())
    @test refused.held === nothing && refused.scaling === nothing

    # The span on diagonal entries at the shift, where its term in the
    # congruence of the restricted operator as it is would be σ over the
    # floor, ‖N‖ with it, and the confirming test's rounding would leave
    # the lower end far below λ_min: the lower end is the method's
    # resolution.
    floored = flooredOnS(rng, T)
    values = exactly(() -> heldReference(floored).values, T)
    scale = normBound(floored)
    floored = B.to(floored)
    check = definiteCheck(floored; method)
    @test check.status === :converged &&
          !haskey(check.details, :preconditioner)
    @test check.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
          check.bracket[2] + 1e3 * ε(T) * scale
    @test abs(check.λ - values[1]) <= 10 * resolution * scale
    @test values[1] - check.bracket[1] <= 10 * resolution * scale

    # With couplings (the congruence from the factorization at each shift)
    # and without; and without a congruence, where there is nothing to
    # hold.
    for structure in (:none, :pairs, :chain), pinned in (true, false)
        held, _ = definiteOnS(rng, T; structure, pinned)
        ref = exactly(() -> heldReference(held), T)
        held = B.to(held)
        scale = normBound(held)
        check = definiteCheck(held; method)
        @test check.status === :converged &&
              !haskey(check.details, :preconditioner)
        @test abs(check.λ - ref.values[1]) <= 10 * resolution * scale
        @test check.bracket[1] - 1e3 * ε(T) * scale <= ref.values[1] <=
              check.bracket[2] + 1e3 * ε(T) * scale
        @test sign(check.λ) == sign(ref.values[1])
        @test B.name == "CPU" || check.w isa B.array
        w = big.(Array(check.w))
        @test maximum(abs, ref.F' * w) <=
              100 * ε(T) * maximum(abs.(ref.F)' * abs.(w))
        # The split's first run is Lanczos's, and holds its congruence too.
        split = definiteCheck(held; method = SplitLanczos(T))
        @test split.status === :converged &&
              split.bracket[1] - 1e3 * ε(T) * scale <= ref.values[1] <=
              split.bracket[2] + 1e3 * ε(T) * scale
    end
    none = definiteCheck(floored; method = PreconditionedLanczos(
        T; preconditioner = :none))
    @test none.status === :converged &&
          !haskey(none.details, :preconditioner)
end

@testset "equalities: a mixed quadratic by products on S \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    rng = Xoshiro(8123)
    C = complex(T)
    # The mixed quadratic of the direct methods' test, by conjugate
    # gradients and Lanczos on its realification's restricted quadratic.
    q = B.to(Quadratic{T}(
        8; blockSizes = [2, 3], fields = [:real, :complex],
        D = T.(1 .+ rand(rng, 5)), b = rnd(rng, T, 8),
        lowRank = [LowRank(rnd(rng, T, 8), T(1 // 5)),
                   Equalities(rnd(rng, C, 3, 1), rnd(rng, C, 1);
                              support = [2]),
                   Equalities(rnd(rng, T, 8, 1), rnd(rng, T, 1))]))
    ref = heldReference(Quadratics._realification(q))
    method = ConjugateGradient(T)
    result = solve(q; method)
    @test result.status === :converged &&
          relativeError(result.x, onS(ref)) <=
          1e3 * ref.condition * method.tolerance
    @test maximum(abs, Array(equalityErrors(q, result.x))) <= 1e3 * ε(T)
    check = definiteCheck(q; method = PreconditionedLanczos(T))
    @test check.status === :converged &&
          abs(check.λ - ref.values[1]) <=
          10 * PreconditionedLanczos(T).tolerance * normBound(q)
end

@testset "equalities beside rule parts, by products \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A quadratic with a rule part held to equalities (developer notes §7,
    # "Equalities by products"): its restricted quadratic keeps the rule
    # term as it is, and the correction group takes the rule's products
    # with the equalities' columns beside the pointwise part's. On an
    # operator rule and a port rule with the package's pairs and chains,
    # with couplings on the rule's ports and without, held to two
    # equalities on every block, with offsets and without, against the
    # saddle-point system from the stored parts in BigFloat.
    rng = Xoshiro(8127)
    RealT = real(T)
    tolerance = ConjugateGradient(T).tolerance
    lanczos = PreconditionedLanczos(T)
    shapes = ((kind = :operator, n₄ = 0, pairs = true, groups = true),
              (kind = :ports, n₄ = 2, pairs = true, groups = true),
              (kind = :operator, n₄ = 0, pairs = true, groups = true,
               ruleCouplings = false))
    for shape in shapes, offsets in (false, true)
        extra(sizes) = [Equalities(rnd(rng, T, sum(sizes), 2),
                                   offsets ? rnd(rng, T, 2) : zeros(T, 2))]
        host = ruleQuadratic(rng, T; shape..., shift = 8.0, extra)
        ref = exactly(() -> heldReference(host), T)
        (; F, φ, n, condition, values) = ref
        @test values[1] > 0
        q = B.to(host)
        x = onS(ref)
        W = rnd(rng, T, n, 2)
        Y = fieldsOnS(ref, W)
        terms = Float64(maximum(abs.(F)' * abs.(x) .+ abs.(φ)))
        method = ConjugateGradient(T)
        result = solve(q; method)
        @test result.status === :converged && isempty(result.details) &&
              relativeError(result.x, x) <= 1e3 * condition * tolerance
        @test B.name == "CPU" || result.x isa B.array
        @test result.residual <= 10 * tolerance &&
              result.equalityError <= 100 * ε(T) * terms
        fields = solve(q, B.to(W); method)
        @test fields.status === :converged &&
              relativeError(fields.x, Y) <= 1e3 * condition * tolerance
        # Both from one setup.
        x!, Y! = B.to(zeros(T, n)), B.to(zeros(T, n, 2))
        both = solve!(x!, Y!, q, B.to(W); method)
        @test both[1].status === both[2].status === :converged &&
              relativeError(x!, x) <= 1e3 * condition * tolerance &&
              relativeError(Y!, Y) <= 1e3 * condition * tolerance
        # By default, those methods: the same solve and the same check.
        @test solve(q).iterations ==
              solve(q; method = ConjugateGradient(T)).iterations &&
              definiteCheck(q).products ==
              definiteCheck(q; method = lanczos).products
        # The check: λ_min of A on S, its vector a direction of S.
        scale = normBound(q)
        check = definiteCheck(q; method = lanczos)
        @test check.status === :converged &&
              abs(check.λ - values[1]) <= 10 * lanczos.tolerance * scale
        @test check.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
              check.bracket[2] + 1e3 * ε(T) * scale
        w = big.(Array(check.w))
        @test maximum(abs, F' * w) <=
              100 * ε(T) * maximum(abs.(F)' * abs.(w))
        # The split, a split carried from it, and the check on the wall's
        # complement without a span, its inner check: the same quadratic.
        split = definiteCheck(q; method = SplitLanczos(T))
        carried = definiteCheck(q; method = CarriedSplit(SplitLanczos(T),
                                                         split, zero(RealT)))
        complement = definiteCheck(q; method = WallComplement(T))
        for result in (split, carried, complement)
            @test result.status === :converged &&
                  result.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
                  result.bracket[2] + 1e3 * ε(T) * scale
        end
        # The split's bound is tight here, to its allowance for the
        # products' rounding: its search ends at the rounding of its
        # matrices (`_schurBound`).
        @test values[1] - split.bracket[1] <= 1e3 * ε(T) * scale
        # The shift-and-invert Davidson, on the restricted quadratic as
        # they are: λ_min of A on S in its bracket, its vector a direction
        # of S.
        davidson = definiteCheck(q; method = ShiftInvertDavidson(T))
        @test davidson.status === :converged &&
              abs(davidson.λ - values[1]) <=
              10 * ShiftInvertDavidson(T).tolerance * scale
        @test davidson.bracket[1] - 1e3 * ε(T) * scale <= values[1] <=
              davidson.bracket[2] + 1e3 * ε(T) * scale
        w = big.(Array(davidson.w))
        @test maximum(abs, F' * w) <=
              100 * ε(T) * maximum(abs.(F)' * abs.(w))
        # The direct methods, whose systems of rule parts do not hold the
        # columns, refuse by name.
        @test_throws "the Lanczos checks hold them" solve(
            q; method = DirectSolve(T))
        for method in (DirectEigen(T), InertiaCount(T))
            @test_throws "the Lanczos checks hold them" definiteCheck(
                q; method)
        end
    end
end
