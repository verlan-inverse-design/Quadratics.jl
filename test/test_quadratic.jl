# Tests for src/quadratic/. The reference for every operation is the dense
# homogeneous matrix Q̂, built on the CPU from the quadratic's stored parts
# by loops, in BigFloat (denseHomogeneous).
# Every test runs on plain arrays and on JLArrays (a GPU array without a GPU,
# with scalar indexing disabled in runtests.jl), and on CuArrays when
# runtests.jl opts into a real GPU (QUADRATICS_CUDA=true).

@testset "construction and validation" begin
    # Diagonal parts: a support beyond the blocks is refused, and no parts
    # are no diagonal, as for factor groups and couplings.
    @test_throws ArgumentError Quadratic(4; blockSizes = [2, 2],
        D = OffsetDiagonal(ones(4), ones(4); support = [1, 3]))
    @test Quadratic(3; D = OffsetDiagonal[]).D === nothing
    # A tuple of terms that hold no arrays sums as a vector of them does.
    constants = (Quadratic(2; c = 1.0), Quadratic(2; c = 2.0))
    @test weightedSum([1.0, 2.0], constants).c == 5.0
    @test weightedSum([1.0, 2.0], sumPlan(constants)).c == 5.0
    q = Quadratic(3; c = 1, b = [1, 2, 3], D = Diagonal([1, 1, 1]),
                  lowRank = LowRank([1, 0, 0], -2))
    @test q isa Quadratic{Float64, Float64}
    @test q.D isa Diagonal{Float64}
    # a vector of the entries
    @test Quadratic(3; D = [1, 2, 3]).D == Diagonal([1.0, 2.0, 3.0])
    # any vector: a range
    @test Quadratic(3; D = 1:3).D == Diagonal([1.0, 2.0, 3.0])
    @test ComplexQuadratic(3; D = [1, 2, 3]).D isa Diagonal{Float64}
    # on the device, wrapped there
    qd = Quadratic(3; D = adapt(JLArray, [1.0, 2.0, 3.0]))
    @test qd.D isa Diagonal &&
          qd.D.diag isa JLArray &&
          Array(qd.D.diag) == [1.0, 2.0, 3.0]
    @test_throws("D must be the vector of the diagonal entries, a " *
                 "Diagonal, or OffsetDiagonals; got a Tuple",
                 Quadratic(3; D = (1.0, 2.0, 3.0)))
    # a row is not a vector
    @test_throws ArgumentError Quadratic(3; D = [1.0 2.0 3.0])
    @test eltype(Quadratic(2; b = big.([1, 2]))) == BigFloat
    @test eltype(Quadratic(2; b = [1im, 2])) == ComplexF64
    @test eltype(Quadratic(2)) == Float64
    @test sprint(show, q) ==
          "Quadratic{Float64}(n = 3: c + linear + diagonal + rank-1 factored)"

    # The constructor copies its inputs.
    b = [1.0, 2.0]
    q2 = Quadratic(2; b)
    b[1] = 99
    @test q2.b == [1.0, 2.0]

    @test_throws DimensionMismatch Quadratic(3; b = [1, 2])
    @test_throws DimensionMismatch Quadratic(3; D = Diagonal([1, 2]))
    @test_throws DimensionMismatch Quadratic(3; lowRank = LowRank([1, 2]))
    @test_throws ArgumentError Quadratic{ComplexF64}(2; D = [1im, 1])
    @test_throws ArgumentError LowRank([1 0; 0 1], [0, 0], [1 2; 3 4])
    @test_throws DimensionMismatch LowRank([1 0; 0 1], [0], [1 0; 0 1])
    @test_throws DimensionMismatch LowRank([1 0; 0 1], [0, 0], [1;;])
    @test LowRank([1 0; 0 1], Hermitian([1 2; 3 4])).C == [1 2; 2 4]
    @test LowRank([1 0; 0 1], [1 0; 0 1]).β == [0, 0]
    @test_throws DimensionMismatch Lifted([1.0], zeros(3, 2))
end

DEBUGGING &&
@testset "construction: the parts' kinds are checked before their element \
          types promote" begin
    for (name, wrong) in (("lowRank", [1.0, 2.0]), ("couplings", 3),
                          ("rules", ["a rule"]))
        message = "$name must be a " *
                  Dict("lowRank" => "LowRank",
                       "couplings" => "PointwiseCoupling",
                       "rules" => "RuleTerm")[name] *
                  ", a vector of them, or nothing"
        @test_throws message Quadratic(4; (Symbol(name) => wrong,)...)
        @test_throws message ComplexQuadratic(4; (Symbol(name) => wrong,)...)
    end
    # A vector of any element type is read part by part.
    groups = Any[LowRank(ones(Float32, 4), 1.0f0), LowRank(ones(4), 1.0)]
    @test eltype(Quadratic(4; lowRank = groups)) == Float64
    @test eltype(Quadratic(4; lowRank = groups[1:1])) == Float32
    @test eltype(Quadratic(4; blockSizes = [2, 2],
                           couplings = PointwiseCoupling(1, 2,
                                                         ComplexF32[1, 2]),
                           D = OffsetDiagonal(ones(Float32, 4),
                                              zeros(Float32, 4)))) ==
          ComplexF32
end

DEBUGGING &&
@testset "complex quadratics" begin
    # complex even from real data
    q = ComplexQuadratic(3; b = [1.0, 2.0, 3.0])
    @test q isa ComplexQuadratic{Float64}
    @test eltype(q) == ComplexF64
    @test ComplexQuadratic{BigFloat}(2; c = 1) isa ComplexQuadratic{BigFloat}
    @test !(Quadratic(2; c = 1) isa ComplexQuadratic)
    @test_throws ArgumentError Quadratic{ComplexF64, Float32}(2)

    # The docstring example: Im(sᴴx) − xᴴ diag(ρ) x.
    rng = Xoshiro(10)
    n = 5
    s, ρ, x = randn(rng, ComplexF64, n), rand(rng, n), randn(rng, ComplexF64, n)
    q = ComplexQuadratic(n; b = im .* s ./ 2, D = ρ)
    @test evaluate(q, x) ≈ imag(dot(s, x)) - sum(ρ .* abs2.(x))
end

@testset "conversion to another element type: $(B.name), $T" for
        B in BACKENDS, T in B.eltypes
    # Every part as it is stored: an expanded square, which the constructor
    # would complete, a diagonal of parts with their offsets, an equality
    # group beside a factor group, couplings; rule parts with their
    # parameters; and a mixed quadratic's in their blocks' fields.
    rng = Xoshiro(41)
    RealT = real(T)
    n = 7
    s = rnd(rng, T, n)
    parts = Quadratic{T}(
        n; c = -9, b = 3 .* s, blockSizes = [4, 3], completeSquares = false,
        D = [OffsetDiagonal(rand(rng, RealT, n), rnd(rng, T, n)),
             OffsetDiagonal(rand(rng, RealT, n), rnd(rng, T, n);
                            support = [2])],
        lowRank = [LowRank(s, zero(T)),
                   Equalities(rnd(rng, T, 4, 2), rnd(rng, T, 2);
                              support = [1])],
        couplings = PointwiseCoupling(1, 2, 1:3, 1:3, rnd(rng, T, 3)))
    cases = Any[parts, ruleQuadratic(rng, T; kind = :ports)]
    T <: Real && push!(cases, mixedQuadratic(mixedData(rng, T), T))
    # The numbers that a quadratic was given, part by part and whatever their
    # types (a diagonal of parts with offsets is their sum, which each type
    # rounds itself).
    given(q) = (q.c, q.b, q.offsets === nothing ? q.D : q.offsets,
                q.lowRank, q.couplings,
                q.rules === nothing ? nothing : [t.ϑ for t in q.rules])
    function sameNumbers(a, b)
        a isa AbstractArray{<:Number} && return Array(a) == Array(b)
        a isa AbstractArray && return length(a) == length(b) &&
                                      all(map(sameNumbers, a, b))
        (a isa Number || nfields(a) == 0) && return a == b
        return nfields(a) == nfields(b) &&
               all(i -> sameNumbers(getfield(a, i), getfield(b, i)),
                   1:nfields(a))
    end
    for q in map(B.to, cases)
        # A wider type holds the numbers exactly, and gives them back.
        for wide in (RealT == BigFloat ? () : RealT == Twice64 ?
                     (BigFloat,) : (Twice64,))
            W = T <: Complex ? Complex{wide} : wide
            wide == BigFloat && B.name != "CPU" && continue
            widened = Quadratic{W}(q)
            @test widened isa Quadratic{W, wide}
            @test Quadratics._deviceArray(widened) isa B.array
            @test sameNumbers(given(widened), given(q))
            back = Quadratic{T}(widened)
            @test eltype(back) === T && sameNumbers(given(back), given(q))
            # (Every field; on a device a vector of parts that are not of one
            # type may state theirs otherwise than the constructor's.)
            B.name == "CPU" && @test sameStructure(back, q)
        end
        # The same type: a copy, which shares no array of numbers.
        same = Quadratic{T}(q)
        @test sameStructure(same, copy(q)) && same !== q &&
              (q.b === nothing || same.b !== q.b)
        # A narrower one rounds each number once.
        N = T <: Complex ? ComplexF32 : Float32
        narrow = Quadratic{N}(q)
        @test narrow isa Quadratic{N, Float32}
        @test Array(narrow.b) == N.(Array(q.b))
        @test all(isequal(Array(a.U), eltype(a.U).(Array(b.U)))
                  for (a, b) in zip(narrow.lowRank, q.lowRank))
        # A real one can become complex, not the reverse; a mixed one, whose
        # rows are real, neither.
        if T <: Complex
            @test_throws "cannot be converted" Quadratic{RealT}(q)
            @test Quadratics.ComplexQuadratic{RealT}(q) isa Quadratic{T}
        elseif !Quadratics.isMixed(q)
            asComplex = Quadratic{Complex{T}}(q)
            @test asComplex isa Quadratic{Complex{T}, T}
            @test sameNumbers(given(asComplex), given(q))
        end
    end
end

DEBUGGING &&
@testset "outer products: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(11)
    n = 6
    r1, r2, r3, allOnes = (B.to(rnd(rng, T, n)) for _ in 1:4)
    l = rnd(rng, real(T))
    pairs = [(r1, allOnes), (r2, allOnes), (r3, (allOnes, l)), (r1, r1)]
    α = [0.5, -2.0, 1.5, 3.0]
    lowRank = LowRank(pairs; weights = α)
    # Shared sides share columns: r1, r2, r3, allOnes and (allOnes, l).
    @test size(lowRank.U, 2) == 5
    @test B.name == "CPU" || lowRank.U isa B.array

    # (Uᴴx + β)ᴴ C (Uᴴx + β) = Σₖ αₖ Re[conj(aₖ) bₖ] for the affine forms aₖ,
    # bₖ.
    xc = rnd(rng, T, n)
    affine(side) = side isa Tuple ? dot(Array(side[1]), xc) + side[2] :
                   dot(Array(side), xc)
    expected = sum(α[k] * real(conj(affine(pairs[k][1])) * affine(pairs[k][2]))
                   for k in eachindex(pairs))
    q = Quadratic{T}(n; lowRank)
    @test within(evaluate(q, B.to(xc)), -expected) rtol = tolerance(T)

    # The element type can be given, and the weights may live on the device.
    @test LowRank{T}(pairs; weights = α) isa LowRank{T}
    @test denseHomogeneous(Quadratic{T}(
              n; lowRank = LowRank(pairs; weights = B.to(α))))[1] ≈
          denseHomogeneous(q)[1] rtol = tolerance(T)

    @test_throws ArgumentError LowRank([])
    @test_throws DimensionMismatch LowRank(pairs; weights = [1.0])
    @test_throws ArgumentError LowRank([(r1, "not a vector")])
    # a pair is a tuple (u, v)
    @test_throws ArgumentError LowRank([[r1, r1]])
    # the weights are real
    @test_throws ArgumentError LowRank([(r1, r1)]; weights = [1im])
end

DEBUGGING &&
@testset "outer products: a vector of numbers is one \
          direction, a vector of pairs is outer products" begin
    u = [1.0, 2.0, 3.0]
    @test size(LowRank(u).U) == (3, 1) && only(LowRank(u, -2).β) == -2
    # one side, shared
    @test size(LowRank([(u, u)]).U) == (3, 1)
    # two arrays, two columns
    @test size(LowRank([(u, copy(u))]).U) == (3, 2)
end

DEBUGGING &&
@testset "outer products: sides on different devices meet on the GPU" begin
    # The case that broke: a host side first and a device side after it
    # (scalar indexing on CUDA, a kernel error on JLArrays), or the reverse
    # (which only JLArrays, being host memory, let through).
    rng = Xoshiro(16)
    n = 6
    r, l, x = randn(rng, n), randn(rng), randn(rng, n)
    # the level-one interval constraint, negated
    expected = -dot(r, x) * (sum(x) - l)
    for pairs in ([(adapt(JLArray, r), (ones(n), -l))],
                  [(r, (adapt(JLArray, ones(n)), -l))])
        lowRank = @test_logs(
            (:warn, r"^LowRank: its arguments are on different devices"),
            LowRank(pairs))
        @test lowRank.U isa JLArray &&
              lowRank.β isa JLArray &&
              lowRank.C isa JLArray
        @test evaluate(Quadratic(n; lowRank),
                       adapt(JLArray, x)) ≈ expected rtol = tolerance(Float64)
    end
    # Sides all on the device stay there, silently.
    rd, onesd = adapt(JLArray, r), adapt(JLArray, ones(n))
    lowRank = @test_logs min_level = Base.CoreLogging.Warn LowRank([(rd,
                                                                     (onesd,
                                                                      -l))])
    @test lowRank.U isa JLArray
    @test evaluate(Quadratic(n; lowRank),
                   adapt(JLArray, x)) ≈ expected rtol = tolerance(Float64)
end

DEBUGGING &&
@testset "outer products: the level-one interval constraint" begin
    # (rᵀx)(1ᵀx − l) ≥ 0 from subsetSum.tex, written as q(x) ≥ 0.
    rng = Xoshiro(12)
    n, l = 7, 3
    r, x, allOnes = randn(rng, n), randn(rng, n), ones(n)
    q = Quadratic(n; lowRank = LowRank([(r, (allOnes, -l))]; weights = [-1]))
    @test evaluate(q, x) ≈ dot(r, x) * (sum(x) - l)
end

DEBUGGING &&
@testset "liftedFactor: Û = [βᴴ; U], whose −ÛCÛᴴ is the factored part of Q̂ \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(13)
    n = 6
    U, β, M = rnd(rng, T, n, 2), rnd(rng, T, 2), rnd(rng, T, 2, 2)
    C = M + M'
    group = B.to(LowRank(U, β, C))
    Û = liftedFactor(group)
    @test Û isa Lifted && size(Û) == (n + 1, 2)
    @test B.name == "CPU" || (Û.top isa B.array && Û.body isa B.array)
    # copies, exactly
    @test Array(Û.top) == conj.(β) && Array(Û.body) == U
    Q, _ = denseHomogeneous(Quadratic{T}(n; lowRank = group))
    @test -dense(Û) * C * dense(Û)' ≈ Q rtol = tolerance(T)
end

@testset "nothing is exported; the interface is public" begin
    # The module exports nothing (a module always lists its own name), so
    # callers qualify names or import them; the interface is declared public
    # instead, which Base.ispublic sees from Julia 1.11 (Compat's @compat
    # public is a no-op on 1.10). Adapt's adapt is reachable through the
    # module, and so are Twice64 and each type's extended type.
    @test isempty(filter(name -> name !== :Quadratics &&
                                 Base.isexported(Quadratics, name),
                         names(Quadratics; all = true)))
    @test Quadratics.adapt === Adapt.adapt
    @test Quadratics.Twice64 === Twice64 === extendedType(Float64) &&
          extendedType(ComplexF64) === Complex{Twice64} &&
          extendedType(Float32) === Float64 &&
          extendedType(Twice64) === BigFloat
    if VERSION >= v"1.11"
        for name in (:Quadratic, :LowRank, :evaluate, :pair, :weightedSum!,
                     :solve, :definiteCheck, :DirectSolve, :Workspace, :adapt,
                     :Twice64, :extendedType, :setCPUBackend!, :hMul!,
                     :applyA!, :multiply!, :hermitianInertia, :Lagrangian,
                     :certificates)
            @test Base.ispublic(Quadratics, name)
        end
        @test !Base.ispublic(Quadratics, :_compress)
    end
end

DEBUGGING &&
@testset "GPU storage: $(B.name)" for B in BACKENDS
    rng = Xoshiro(0)
    for T in B.eltypes
        qc = randomQuadratic(rng, T, 4)
        q = B.to(qc)
        @test eltype(q) == T
        @test homogeneousMatrix(q) isa B.array{T,2}
        @test Array(homogeneousMatrix(q)) ≈
              denseHomogeneous(qc)[1] rtol = tolerance(T)
        if B.name != "CPU"
            @test q.b isa B.array && q.D.diag isa B.array
            group = only(q.lowRank)
            @test group.U isa B.array &&
                  group.β isa B.array &&
                  group.C isa B.array
            # Results of the operations stay on the device.
            Ĝ = hMul(q, B.to(lift(rnd(rng, T, 4))))
            @test Ĝ.top isa B.array && Ĝ.body isa B.array
            @test only((q + q).lowRank).U isa B.array
        end
    end
end

DEBUGGING &&
@testset "evaluation and pairing: $(B.name), $T" for B in BACKENDS,
                                                     T in B.eltypes
    rng = Xoshiro(1)
    n, K = 6, 3
    for s in STRUCTURES
        qc = randomQuadratic(rng, T, n; s...)
        Q, _ = denseHomogeneous(qc)
        @test homogeneousMatrix(qc) ≈ Q rtol = tolerance(T)
        # point and fields yₖ
        xc, Yc = rnd(rng, T, n), rnd(rng, T, n, K)
        F = dense(lift(xc, Yc))
        q, x, Y = B.to(qc), B.to(xc), B.to(Yc)

        x̂ = dense(lift(xc))
        value = evaluate(q, x)
        @test value isa real(T)
        @test agree(value, real(dot(x̂, Q * x̂)), norm(Q) * norm(x̂)^2, T)
        @test pair(q, x, nothing) == value
        @test agree(hPair(q, lift(x)), value, norm(Q) * norm(x̂)^2, T)
        @test agree(pair(q, x, Y), real(tr(Q * F * F')), norm(Q) * norm(F)^2, T)
        @test agree(hPair(q, lift(x, Y)), pair(q, x, Y), norm(Q) * norm(F)^2, T)

        # General lifted arrays: any top row.
        F̂ = Lifted(B.to(rnd(rng, T, 2)), B.to(rnd(rng, T, n, 2)))
        @test agree(hPair(q, F̂), real(tr(Q * dense(F̂) * dense(F̂)')),
                    norm(Q) * norm(dense(F̂))^2, T)
    end
    q = B.to(randomQuadratic(rng, T, 4))
    @test_throws DimensionMismatch evaluate(q, B.to(zeros(T, 5)))
    @test_throws DimensionMismatch pair(q, B.to(zeros(T, 4)),
                                        B.to(zeros(T, 5, 1)))
    @test_throws DimensionMismatch hPair(q, lift(B.to(zeros(T, 5))))
end

# The units of ε Σ|terms| within which the tests hold a pairwise sum of n
# terms against BigFloat (developer notes §9). Base halves a sum until its
# leaves hold at most 1024 terms and adds each leaf in sequence; under
# --check-bounds=yes, as Pkg.test runs, LLVM does not vectorize the leaves,
# and on terms of one sign their errors walk to about m/(8√n) units rms for
# leaves of m terms (2 at n = 1025, measured). The bound is eight times that,
# and never below 4.
leafLength(n::Integer)::Integer = n <= 1024 ? n : leafLength(cld(n, 2))
sumUnits(n::Integer)::Real = max(4, leafLength(n) / sqrt(n))

DEBUGGING &&
@testset "lazy sums: pairwise on the host, one reduction on the device \
          ($(B.name))" for B in BACKENDS
    # `_sumOf` reduces a broadcast without forming it (developer notes §9): on
    # the host a vector pairwise, as Base reduces an array, and a matrix
    # column by column, each column pairwise; on a device in one reduction.
    # Against the sum in BigFloat its error stays within `sumUnits(n)` units
    # of ε Σ|terms|, as a pairwise sum's does (a sequential sum of the n × K
    # entries would be off by about √(nK)/6 units, 100 at the largest size
    # here, against 4 allowed). An empty broadcast sums to zero.
    rng = Xoshiro(23)
    energy(d, y) = d * abs2(y)
    centred(d, b, o, τ) = d * abs2(b - o * τ)
    exactly(argument) = argument isa AbstractArray ? big.(argument) : argument
    for T in (Float64, Float32, ComplexF64),
        (n, K) in ((1, 1), (17, 0), (1025, 3), (10^5, 4))
        RealT = real(T)
        d, Y = rand(rng, RealT, n), rnd(rng, T, n, K)
        o, t = rnd(rng, T, n), rnd(rng, T, K)
        for (f, arguments) in ((energy, (d, Y)), (energy, (d, o)),
                               (centred, (d, Y, o, transpose(t))))
            terms = f.(map(exactly, arguments)...)
            exact = sum(terms; init = big(0.0))
            scale = sum(abs, terms; init = big(0.0))
            value = Quadratics._sumOf(f, map(B.to, arguments)...)
            @test value isa RealT
            @test abs(value - exact) <= sumUnits(n) * eps(RealT) * scale
        end
    end
end

DEBUGGING &&
@testset "lazy sums on a device: inner products and column sums of a \
          broadcast ($(B.name))" for B in BACKENDS
    # The device's inner product and the iterative methods' column sums
    # reduce their broadcast (on a device without forming it on Julia 1.12
    # and later, developer notes §9): against BigFloat, within `sumUnits(n)`
    # units of ε Σ|terms| per column; the host's column sums are those of the
    # formed array, bit for bit.
    rng = Xoshiro(24)
    for T in (Float64, Float32, ComplexF64), (n, c) in ((1, 1), (1025, 3),
                                                       (10^5, 5))
        RealT = real(T)
        X, Y = rnd(rng, T, n, c), rnd(rng, T, n, c)
        Xd, Yd = B.to(X), B.to(Y)
        f = Quadratics._innerTerm
        values = Quadratics._columnDots(Xd, Yd)
        @test length(values) == c
        for j in 1:c
            terms = f.(big.(X[:, j]), big.(Y[:, j]))
            @test abs(values[j] - sum(terms)) <=
                  sumUnits(n) * eps(RealT) * sum(abs, terms)
        end
        B.name == "CPU" && @test values == vec(sum(f.(X, Y); dims = 1))
        value = innerProduct(Xd, Yd)
        exact = sum(conj.(big.(X)) .* big.(Y))
        @test abs(value - exact) <=
              sumUnits(n * c) * eps(RealT) * sum(abs, conj.(big.(X)) .* big.(Y))
    end
    if B.name != "CPU" && VERSION >= v"1.12"
        n = 10^5
        X, Y = B.to(randn(rng, n, 4)), B.to(randn(rng, n, 4))
        Quadratics._columnDots(X, Y), innerProduct(X, Y)
        @test (@allocated Quadratics._columnDots(X, Y)) < n
        @test (@allocated innerProduct(X, Y)) < n
    end
    # On the host from 17 rows on, a column at a time and not the formed
    # array, to the bit (sign of zero included): a vector against rows of
    # a matrix, a column of zeros against −1 (+0, as Base starts a column's
    # sum at +0), and n entries allocated where the array took n × c
    # (developer notes §9, "Host column sums").
    if B.name == "CPU"
        for T in (Float64, ComplexF64), n in (16, 17, 1025)
            a, W = rnd(rng, T, n), rnd(rng, T, n + 3, 4)
            rows = view(W, 2:n+1, :)
            sums = Quadratics._columnSums(Quadratics._innerTerm, a, rows)
            @test isequal(sums, sum(Quadratics._innerTerm.(a, rows); dims = 1))
            zero_ = Quadratics._columnSums(Quadratics._innerTerm, zeros(T, n),
                                           -ones(T, n, 2))
            @test isequal(zero_, sum(Quadratics._innerTerm.(zeros(T, n),
                                                            -ones(T, n, 2));
                                     dims = 1))
        end
        n, c = 10^5, 5
        X, Y = randn(rng, n, c), randn(rng, n, c)
        Quadratics._columnDots(X, Y)
        @test (@allocated Quadratics._columnDots(X, Y)) < 2 * 8n
    end
end

DEBUGGING &&
@testset "lazy sums: evaluate, pair and hPair form no array of size n" begin
    # On the host, with every part whose sums formed arrays before: a
    # diagonal with offsets, a coupling through gathered rows and columns,
    # and a factored part; n = 10⁵ and K = 8 fields. What remains is the
    # factored part's measurements and a few small objects, far below one
    # vector of length n.
    rng = Xoshiro(29)
    n, K = 10^5, 8
    m = n ÷ 2
    q = Quadratic(n; b = randn(rng, n),
                  D = OffsetDiagonal(1 .+ rand(rng, n), randn(rng, n)),
                  couplings = PointwiseCoupling(1, 2, randperm(rng, m),
                                                randperm(rng, m),
                                                0.1 .* randn(rng, m)),
                  lowRank = LowRank(randn(rng, n, 2), randn(rng, 2),
                                    [2.0 0.5; 0.5 1.0]),
                  blockSizes = [m, m])
    x, Y = randn(rng, n), randn(rng, n, K)
    F̂ = Lifted(randn(rng, 1 + K), randn(rng, n, 1 + K))
    evaluate(q, x), pair(q, x, Y), hPair(q, F̂)
    @test (@allocated evaluate(q, x)) < n
    @test (@allocated pair(q, x, Y)) < n
    @test (@allocated hPair(q, F̂)) < n
    # The sum itself allocates nothing but, on Julia 1.10, its boxed result
    # (16 bytes), so it costs no more than a loop on small arrays: a method
    # not specialized on its arguments, or an `isa` against a parametric
    # type, would allocate hundreds of bytes on every call.
    energy(d, y) = d * abs2(y)
    d, Z = rand(rng, 100), randn(rng, 100, 2)
    Quadratics._sumOf(energy, d, Z)
    @test (@allocated Quadratics._sumOf(energy, d, Z)) <= 32
end

DEBUGGING &&
@testset "homogeneous matrix-vector product: $(B.name), $T" for B in BACKENDS,
                                                                T in B.eltypes
    rng = Xoshiro(2)
    n = 5
    for s in STRUCTURES
        qc = randomQuadratic(rng, T, n; s...)
        Q, _ = denseHomogeneous(qc)
        q = B.to(qc)
        F̂ = Lifted(B.to(rnd(rng, T, 3)), B.to(rnd(rng, T, n, 3)))
        @test dense(hMul(q, F̂)) ≈ Q * dense(F̂) rtol = tolerance(T)

        # The body at f̂ = (1, x) is half the gradient of q.
        xc = rnd(rng, T, n)
        @test vec(Array(hMul(q, lift(B.to(xc))).body)) ≈
              Q[2:end, 1] + Q[2:end, 2:end] * xc rtol = tolerance(T)
    end
    q = B.to(randomQuadratic(rng, T, n))
    F̂ = lift(B.to(rnd(rng, T, n)))
    @test_throws ArgumentError hMul!(F̂, q, F̂)
end

DEBUGGING &&
@testset "trace inner product: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(3)
    n = 5
    # Each structure with itself and with the full one, both ways (the check
    # of symmetry): every part of either side meets every part of the other,
    # and its absence, in 22 of the 64 ordered pairs, each compiled anew.
    full = STRUCTURES[end]
    for s1 in STRUCTURES, s2 in unique((s1, full))
        q1c = randomQuadratic(rng, T, n; s1...)
        q2c = randomQuadratic(rng, T, n; s2...)
        (Q1, _), (Q2, _) = denseHomogeneous(q1c), denseHomogeneous(q2c)
        scale = norm(Q1) * norm(Q2)
        q1, q2 = B.to(q1c), B.to(q2c)
        @test agree(traceInner(q1, q2), real(tr(Q1 * Q2)), scale, T)
        @test agree(traceInner(q1, q2), traceInner(q2, q1), scale, T)
    end

    # Evaluation is the trace pairing with a rank-one quadratic: the factored
    # term with U = x, β = 1, C = 1 has Q̂ = −x̂x̂ᴴ.
    qc, xc = randomQuadratic(rng, T, n), rnd(rng, T, n)
    q, x = B.to(qc), B.to(xc)
    scale = norm(denseHomogeneous(qc)[1]) * (1 + norm(xc)^2)
    @test agree(traceInner(q, Quadratic{T}(n; lowRank = LowRank(x, 1))),
                -evaluate(q, x), scale, T)
    @test_throws DimensionMismatch traceInner(q,
                                              B.to(randomQuadratic(rng, T,
                                                                   n + 1)))
end

DEBUGGING &&
@testset "weighted sums: $(B.name), $T" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(4)
    n = 5
    H(q) = denseHomogeneous(q)[1]
    # Three terms at a time, over a spread of structures.
    for (s1, s2, s3) in
        zip(STRUCTURES, circshift(STRUCTURES, 3), circshift(STRUCTURES, 5))
        qs = [B.to(randomQuadratic(rng, T, n; s...)) for s in (s1, s2, s3)]
        α = [0.7, -1.3, 2.1]
        expected = sum(α[k] * H(qs[k]) for k in 1:3)

        q = weightedSum(α, qs)
        @test H(q) ≈ expected rtol = tolerance(T)
        @test Quadratics._rank(q.lowRank) == s1.rank + s2.rank + s3.rank

        # The pairing is linear in the quadratic.
        x, Y = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
        scale = sum(norm(H(qk)) for qk in qs) *
                (1 + norm(Array(x))^2 + norm(Array(Y))^2)
        @test agree(pair(q, x, Y), sum(α[k] * pair(qs[k], x, Y) for k in 1:3),
                    scale, T)

        # In place, into storage with the structure that `weightedSum` produces.
        dest = weightedSum(ones(3), qs)
        @test weightedSum!(dest, α, qs) === dest
        @test H(dest) ≈ expected rtol = tolerance(T)
    end

    # Overwriting one of the terms, when the ranks allow it.
    xTerm = B.to(randomQuadratic(rng, T, n; rank = 0))
    yTerm = B.to(randomQuadratic(rng, T, n))
    expected = 0.7 * H(xTerm) - 1.3 * H(yTerm)
    weightedSum!(yTerm, [0.7, -1.3], [xTerm, yTerm])
    @test H(yTerm) ≈ expected rtol = tolerance(T)

    # Structure mismatches are refused before anything is written.
    withLowRank = B.to(randomQuadratic(rng, T, n))
    before = H(yTerm)
    @test_throws ArgumentError weightedSum!(yTerm, [1, 1], [withLowRank, yTerm])
    @test H(yTerm) == before
    @test_throws ArgumentError weightedSum!(B.to(randomQuadratic(rng, T, n;
                                                                 linear = false,
                                                                 rank = 0)),
                                            [1, 1],
                                            [B.to(randomQuadratic(rng, T, n;
                                                                  rank = 0))
                                             for _ in 1:2])
    @test_throws DimensionMismatch weightedSum([1, 2], [yTerm])
    @test_throws ArgumentError weightedSum(Float64[], Quadratic[])

    # Scaling and operators.
    q1, q2 = B.to(randomQuadratic(rng, T, n)), B.to(randomQuadratic(rng, T, n))
    Q1, Q2 = H(q1), H(q2)
    @test H(scale(2.5, q1)) ≈ 2.5 * Q1 rtol = tolerance(T)
    @test H(q1) == Q1                                     # `scale` copies
    @test H(q1 + q2) ≈ Q1 + Q2 rtol = tolerance(T)
    @test H(q1 - q2) ≈ Q1 - Q2 rtol = tolerance(T)
    @test H(-q1) ≈ -Q1 rtol = tolerance(T)
    @test H(3 * q1) ≈ H(q1 * 3) rtol = tolerance(T)
    @test H(scale!(2, q1)) ≈ 2 * Q1 rtol = tolerance(T)
end

DEBUGGING &&
@testset "weighted sums in place: a core is written where it goes" begin
    # The core of a factor group is r × r: n × n for an objective stored by
    # its eigendecomposition. A sum into a quadratic that shares nothing
    # with its terms writes it there (every core was built in a fresh array
    # first); one that is among its terms still goes through fresh arrays.
    rng = Xoshiro(41)
    n = 120
    H(q) = Array(homogeneousMatrix(q))
    q = Quadratic(n; b = randn(rng, n), D = rand(rng, n),
                  lowRank = LowRank(randn(rng, n, n),
                                    Matrix(Diagonal(randn(rng, n)))),
                  completeSquares = false)
    r = Quadratic(n; b = randn(rng, n), D = rand(rng, n))
    plan = sumPlan([q, r])
    dest = weightedSum([1.0, 1.0], plan)
    α = [0.5, 2.0]
    expected = 0.5 * H(q) + 2 * H(r)
    weightedSum!(dest, α, plan)
    @test (@allocated weightedSum!(dest, α, plan)) <
          sizeof(only(q.lowRank).C) ÷ 2
    @test H(dest) ≈ expected rtol = tolerance(Float64)
    # dest among the terms: q ← 0.5 q + 2 r.
    weightedSum!(q, α, [q, r])
    @test H(q) ≈ expected rtol = tolerance(Float64)
end

DEBUGGING &&
@testset "precision: squared residuals stay exact ($(B.name))" for B in BACKENDS
    # Subset sum at κ = 1: weights up to 2^40, target off by one from a subset
    # sum, so q(x) = −(sᵀx − v)² = −1 exactly. v² ≈ 2^87 cannot be stored in
    # Float64, so an expanded (c, b, A) representation gets this badly wrong
    # (developer notes §2); the factored one is exact.
    rng = Xoshiro(5)
    n = 40
    for trial in 1:20
        s = rand(rng, 1:2^40, n)
        x = Float64.(rand(rng, Bool, n))
        v = Int(s' * x) + 1
        objective = B.to(Quadratic(n; lowRank = LowRank(s, -v)))
        @test evaluate(objective, B.to(x)) == -1.0
    end

    # The Lagrangian adds the constraint terms Σₖ λₖ(xₖ − xₖ²), which vanish on
    # 0/1 points, and keeps the factored part intact.
    s = rand(rng, 1:2^40, n)
    x = Float64.(rand(rng, Bool, n))
    v = Int(s' * x) + 1
    # dyadic, so the λ sums are exact
    λ = rand(rng, 1:1000, n) ./ 8
    objective = Quadratic(n; lowRank = LowRank(s, -v))
    constraints = Quadratic(n; b = λ ./ 2, D = Diagonal(λ))
    lagrangian = B.to(weightedSum([1, 1], [objective, constraints]))
    @test evaluate(lagrangian, B.to(x)) == -1.0
end

DEBUGGING &&
@testset "precision: an expanded square is stored with its \
          offsets ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # The constructor moves a constant and linear part that complete a factor
    # group's square into its offsets (Completed squares, in Quadratic): the
    # expanded subset-sum objective −v² + 2v sᵀx − (sᵀx)² is stored as
    # LowRank(s, −v), exactly when the expanded data are exact.
    rng = Xoshiro(340)
    n = 32
    s = rand(rng, 1:64, n)
    v = sum(s .* rand(rng, Bool, n))
    expanded = Quadratic{T}(n; c = -v^2, b = B.to(T.(v .* s)),
                            lowRank = B.to(LowRank{T}([(s, s)])))
    factored = Quadratic{T}(n; lowRank = B.to(LowRank(T.(s), T(-v))))
    @test expanded.c == 0 &&
          all(iszero, Array(expanded.b)) &&
          Array(only(expanded.lowRank).β) == [-v]
    for q in (expanded, factored)
        # the quadratic's own terms
        @test constantTerm(q) == -v^2 && Array(linearTerm(q)) == v .* s
    end
    x = B.to(T.(rand(rng, Bool, n)))
    @test evaluate(expanded, x) == evaluate(factored, x)

    # Weights up to 2^40: v² ≈ 2^87 is rounded before the constructor sees it
    # (in Float64), and only the factored input is exact; the rewritten form
    # then evaluates the rounded input to the accuracy of its small terms, where
    # the expanded one cancels terms of size v².
    s = rand(rng, 1:2^40, n)
    x = rand(rng, Bool, n)
    v = Int(s' * x) + 1
    cIn, bIn = real(T)(-big(v)^2), T.(big(v) .* s)
    q = Quadratic{T}(n; c = cIn, b = B.to(bIn),
                     lowRank = B.to(LowRank{T}([(s, s)])))
    # the rounded input, exactly
    exact = big(cIn) + 2 * sum(big.(real.(bIn)) .* x) - big(s' * x)^2
    ζ = s' * x + real(only(Array(only(q.lowRank).β)))
    # the terms evaluate sums
    stored = abs(q.c) + 2 * sum(abs.(Array(q.b)) .* x) + ζ^2
    # the cancellation has left the terms
    @test stored < 1e-6 * Float64(v)^2
    @test abs(evaluate(q, B.to(T.(x))) - exact) <= tolerance(T) * stored

    # On every structure: the same quadratic as its parts given unchanged, in
    # value, pairing and terms, with the shift taken when it shrinks the
    # constant. Expanded squares of definite cores with large offsets, on one
    # block and on two blocks with a group each.
    for (sizes, supports, ranks) in
        (([8], [nothing], [2]), ([3, 5], [[1], [2]], [1, 2]))
        n = sum(sizes)
        groups, target = [], real(T)(1 // 2)
        bIn = 0.1 .* rnd(rng, T, n)
        for (support, r) in zip(supports, ranks)
            rows = support === nothing ? n : sizes[only(support)]
            U, M = rnd(rng, T, rows, r), rnd(rng, T, r, r)
            C, β₀ = M * M' + I, 10 .* rnd(rng, T, r)
            push!(groups, LowRank{T}(U, zeros(T, r), C; support))
            offset = support === nothing ? (1:n) :
                     blockRange(BlockLayout(sizes), only(support))
            # the square's linear part …
            bIn[offset] .-= U * (C * β₀)
            # … and its constant
            target -= real(β₀' * C * β₀)
        end
        D = rand(rng, real(T), n)
        parts = (c = target, b = B.to(bIn), D = B.to(D),
                 lowRank = [B.to(g) for g in groups], blockSizes = sizes)
        rewritten, given = Quadratic{T}(n; parts...),
                           Quadratic{T}(n; parts..., completeSquares = false)
        @test abs(rewritten.c) < abs(target) &&
              all(g -> any(!iszero, Array(g.β)), rewritten.lowRank)
        @test given.c == target && Array(given.b) == bIn
        x, Y = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
        scale = abs(target) +
                2 * norm(bIn) * norm(Array(x)) +
                sum(g -> opnorm(Array(g.C)), groups) * norm(Array(x))^2 * 1e2
        @test within(evaluate(rewritten, x), evaluate(given, x);
                     atol = tolerance(T) * scale)
        @test within(pair(rewritten, x, Y), pair(given, x, Y);
                     atol = tolerance(T) * scale)
        @test within(constantTerm(rewritten), constantTerm(given);
                     atol = tolerance(T) * abs(target))
        @test isapprox(Array(linearTerm(rewritten)), Array(linearTerm(given));
                       atol = tolerance(T) * norm(bIn))
    end

    # A weak core keeps its terms: the shift would enlarge the constant.
    s = rnd(rng, T, n)
    weak = Quadratic{T}(n; c = 1, b = B.to(s),
                        lowRank = B.to(LowRank{T}(reshape(s, :, 1), zeros(T, 1),
                                                  fill(T(1e-6), 1, 1))))
    @test weak.c == 1 &&
          Array(weak.b) == s &&
          all(iszero, Array(only(weak.lowRank).β))

    # Operations that build quadratics from others keep the parts as they are.
    ramp = collect(1.0:32)
    given = Quadratic{T}(32; c = -2.0^20, b = B.to(T.(2^10 .* ramp)),
                         lowRank = B.to(LowRank{T}([(ramp, ramp)])),
                         completeSquares = false)
    for built in (weightedSum([1.0], [given]), copy(given),
                  (jlArraysHold(T) ? (adapt(JLArray, given),) : ())...)
        @test built.c == given.c &&
              Array(built.b) == Array(given.b) &&
              Array(only(built.lowRank).β) == zeros(T, 1)
    end
end

DEBUGGING &&
@testset "precision: the energy split's g′ is rounded at the size of what is \
          left ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # g′ = G − uηᵀ for a factor group of one column u, with G along u to 10⁻⁹
    # (developer notes §10): one rounding per entry, so for machine floats
    # the correctly rounded difference, whatever the backend's products would
    # do (OpenBLAS's round the product first, an error of ε|uη|). u is real,
    # as subset sum's s is: a complex u would round each part once more, at
    # the size of its first step. A group of several columns keeps the
    # product, bit for bit.
    rng = Xoshiro(342)
    n, N = 40, 3
    RealT = real(T)
    q = Quadratic{T}(n; lowRank = B.to(LowRank(T.(randn(rng, n)))))
    u = vec(Array(only(q.lowRank).U))
    η = rnd(rng, T, 1, N)
    G = u .* η .+ T(1e-9) .* rnd(rng, T, n, N)
    P = Quadratics._subtractGroupProduct!(B.to(copy(G)), q.layout,
                                          only(q.lowRank), η)
    # exact for every type here, BigFloat's included (its products need twice
    # its precision)
    exact = setprecision(BigFloat, 4 * precision(BigFloat)) do
        big.(G) .- big.(u) .* big.(η)
    end
    if RealT <: Base.IEEEFloat
        @test Array(P) == T.(exact)
    else
        @test maximum(abs.(Array(P) .- exact) ./ abs.(exact)) <=
              4 * eps(RealT)
    end
    several = B.to(randomQuadratic(rng, T, n; linear = false,
                                   diagonal = false, rank = 3))
    group = only(several.lowRank)
    W = rnd(rng, T, 3, N)
    product = Quadratics._addFactorProduct!(B.to(copy(G)), several.layout,
                                            group, B.to(W), -1)
    @test Array(Quadratics._subtractGroupProduct!(B.to(copy(G)),
                                                  several.layout, group,
                                                  W)) == Array(product)
end

DEBUGGING &&
@testset "diagonal offsets: the expanded quadratic's values, merged \
          like fixed columns ($(B.name), $T)" for B in BACKENDS,
                                                  T in B.eltypes
    # −(x − o)ᴴD(x − o) in parts with distinct offsets (OffsetDiagonal): every
    # operation agrees with the same quadratic expanded into c, b and D, the
    # A-only ones bit for bit, and sums merge equal offsets exactly.
    rng = Xoshiro(350)
    n, RealT = 8, real(T)
    d1, d2 = rand(rng, RealT, n) .+ 1, rand(rng, RealT, n) .+ 1
    o1, o2 = rnd(rng, T, n), rnd(rng, T, n)
    b, U, β, M = rnd(rng, T, n), rnd(rng, T, n, 2), rnd(rng, T, 2),
                 rnd(rng, T, 2, 2)
    # A ≻ 0, for conjugate gradients too
    group = LowRank{T}(U, β, M * M' + I)
    c = RealT(3 // 10)
    parts = [B.to(OffsetDiagonal(d1, o1)), B.to(OffsetDiagonal(d2, o2))]
    q = Quadratic{T}(n; c, b = B.to(b), D = parts, lowRank = B.to(group),
                     completeSquares = false)
    expanded = Quadratic{T}(n;
                            c = c - real(dot(o1, d1 .* o1) + dot(o2, d2 .* o2)),
                            b = B.to(b .+ d1 .* o1 .+ d2 .* o2),
                            D = B.to(d1 .+ d2), lowRank = B.to(group),
                            completeSquares = false)
    @test length(q.offsets) == 2 &&
          Array(q.D.diag) == d1 .+ d2 &&
          occursin("diagonal with offsets in 2 parts", sprint(show, q))
    x, Y, V = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2)),
              B.to(rnd(rng, T, n, 3))
    F̂ = B.to(Lifted(rnd(rng, T, 3), rnd(rng, T, n, 3)))
    magnitude = 1e2 * (1 + norm(b) + norm(d1 .* o1) + norm(d2 .* o2))^2
    host(v) = v isa Number ? v : Array(v)
    agree(a, e) = within(host(a), host(e); atol = tolerance(T) * magnitude)
    @test agree(evaluate(q, x), evaluate(expanded, x)) &&
          agree(pair(q, x, Y), pair(expanded, x, Y))
    @test agree(hPair(q, F̂), hPair(expanded, F̂))
    Ĝ, Ê = hMul(q, F̂), hMul(expanded, F̂)
    @test agree(Ĝ.top, Ê.top) &&
          agree(Ĝ.body, Ê.body) &&
          agree(homogeneousMatrix(q), denseHomogeneous(expanded)[1])
    # The reference's loop over the parts with offsets against the expansion
    # by hand.
    @test agree(denseHomogeneous(q)[1], denseHomogeneous(expanded)[1])
    @test agree(constantTerm(q), constantTerm(expanded)) &&
          agree(linearTerm(q), linearTerm(expanded))
    @test agree(traceInner(q, q), traceInner(expanded, expanded)) &&
          agree(traceInner(q, expanded), traceInner(expanded, expanded))
    # On blocks, a factor group with offsets on some of them meets the
    # diagonal's offsets on the others, whose constant the product restricted
    # to the group's support must keep (it summed the support's alone).
    onBlocks(D, c, b) = Quadratic{T}(
        n; c, b, D, blockSizes = [3, 2, 3], completeSquares = false,
        lowRank = B.to(LowRank{T}(U[1:5, :], β, M * M' + I; support = [1, 2])))
    blocked = onBlocks(parts, c, B.to(b))
    flat = onBlocks(B.to(d1 .+ d2),
                    c - real(dot(o1, d1 .* o1) + dot(o2, d2 .* o2)),
                    B.to(b .+ d1 .* o1 .+ d2 .* o2))
    @test agree(traceInner(blocked, blocked), traceInner(flat, flat)) &&
          agree(traceInner(blocked, flat), traceInner(flat, flat)) &&
          agree(traceInner(flat, blocked), traceInner(flat, flat))
    # A alone: bit for bit
    @test Array(applyA(q, V)) == Array(applyA(expanded, V))
    for method in (DirectSolve(T), ConjugateGradient(T))
        result, reference = solve(q; method), solve(expanded; method)
        @test result.status === :converged && agree(result.x, reference.x)
    end
    # The diagonal's offsets as entered: equal ones merge, zero ones are a plain
    # diagonal, and parts on disjoint blocks merge into one.
    @test length(Quadratic{T}(n;
                              D = B.to.([OffsetDiagonal(d1, o1),
                                         OffsetDiagonal(d2, o1)])).offsets) == 1
    @test Quadratic{T}(n; D = B.to(OffsetDiagonal(d1, zeros(T, n)))).offsets ===
          nothing
    halves = [OffsetDiagonal([d1[1:3]; zeros(5)], [o1[1:3]; zeros(T, 5)];
                             support = [1]),
              OffsetDiagonal([zeros(3); d2[4:8]], [zeros(T, 3); o2[4:8]];
                             support = [2])]
    joined = Quadratic{T}(n; D = B.to.(halves), blockSizes = [3, 5])
    @test length(joined.offsets) == 1 &&
          only(joined.offsets).support === nothing
    @test Array(only(joined.offsets).o) == [o1[1:3]; o2[4:8]]
    @test_throws DimensionMismatch Quadratic{T}(n;
                                                D = OffsetDiagonal(d1[1:3],
                                                                   o1[1:3]))
    T <: Real && @test_throws ArgumentError Quadratic{T}(
        n; D = OffsetDiagonal(d1, o1 .+ 1im))

    # Centred far from the origin: −Σᵢ dᵢ(xᵢ − aᵢ)² at x = a + 1 is −Σᵢ dᵢ
    # exactly, where the expanded form cancels terms of size aᵢ²; the solve
    # returns the centre to the last bit.
    a = RealT.(2.0^40 .+ rand(rng, 1:1000, n))
    # dyadic, so −Σ dᵢ is exact
    dd = RealT.(rand(rng, 1:8, n) .// 4)
    centred = Quadratic{T}(n; D = B.to(OffsetDiagonal(dd, T.(a))))
    @test evaluate(centred, B.to(T.(a .+ 1))) == -sum(dd)
    @test maximum(abs, Array(solve(centred).x) .- a) <= eps(RealT) * maximum(a)

    # Sums: equal offsets merge exactly (the offsets copied, the entries
    # weighted and added); unequal ones and a plain diagonal stay apart; parts
    # placed on disjoint blocks merge. In place, the same numbers bit for bit.
    # The merged entries are the host's 2d₁ + 3d₂ bit for bit, except on a
    # backend that fuses: fma(3, d₂, 2d₁) rounds once where the host rounds
    # 3d₂ first, which moves an entry by under 1.5 ε of the terms' size (the
    # terms are positive, so their size is the sum's; developer notes §9).
    weighted = 2 .* d1 .+ 3 .* d2
    function entriesAgree(d)::Bool
        B.fuses || return d == weighted
        return all(abs.(d .- weighted) .<= 2 * eps(RealT) .* weighted)
    end
    qa, qb = Quadratic{T}(n; D = B.to(OffsetDiagonal(d1, o1))),
             Quadratic{T}(n; D = B.to(OffsetDiagonal(d2, o1)))
    qc = Quadratic{T}(n; b = B.to(b), D = B.to(d2))
    s1 = weightedSum([2.0, 3.0], [qa, qb])
    @test length(s1.offsets) == 1 &&
          Array(only(s1.offsets).o) == o1 &&
          entriesAgree(Array(only(s1.offsets).d))
    plan = sumPlan([qa, qc, q])
    @test length(plan.offsets) == 3 &&
          occursin("3 diagonal parts with offsets", sprint(show, plan))
    s2 = weightedSum([1.0, -0.5, 2.0], plan)
    @test agree(evaluate(s2, x),
                evaluate(qa, x) - 0.5 * evaluate(qc, x) + 2 * evaluate(q, x))
    dest = weightedSum([0.1, 0.2, 0.3], plan)
    @test weightedSum!(dest, [1.0, -0.5, 2.0], plan) === dest
    @test Array(dest.D.diag) == Array(s2.D.diag) &&
          all(Array(p.d) == Array(r.d) && Array(p.o) == Array(r.o)
              for (p, r) in zip(dest.offsets, s2.offsets))
    into = copy(qa)                                      # dest one of the terms
    weightedSum!(into, [2.0, 3.0], [into, qb])
    @test entriesAgree(Array(only(into.offsets).d)) &&
          Array(only(into.offsets).o) == o1
    three, five = Quadratic{T}(3; D = B.to(OffsetDiagonal(d1[1:3], o1[1:3]))),
                  Quadratic{T}(5; D = B.to(OffsetDiagonal(d2[4:8], o2[4:8])))
    placed = weightedSum([1.0, 1.0], [place(three, [1]), place(five, [2])];
                         blockSizes = [3, 5])
    @test length(placed.offsets) == 1 &&
          Array(only(placed.offsets).o) == [o1[1:3]; o2[4:8]]
    @test agree(evaluate(placed, x),
                evaluate(three, x[1:3]) + evaluate(five, x[4:8]))

    # Scaling scales the entries and keeps the offsets; copies and device moves
    # keep every number.
    scaled = scale(2.5, q)
    @test agree(evaluate(scaled, x), 2.5 * evaluate(q, x)) &&
          all(Array(p.o) == Array(r.o)
              for (p, r) in zip(scaled.offsets, q.offsets))
    for (moved, there) in
        ((copy(q), x),
         (jlArraysHold(T) ? ((adapt(JLArray, q), adapt(JLArray, Array(x))),) :
                            ())...)
        @test all(Array(p.d) == Array(r.d) && Array(p.o) == Array(r.o)
                  for (p, r) in zip(moved.offsets, q.offsets))
        @test Array(moved.D.diag) == Array(q.D.diag) &&
              agree(evaluate(moved, there), evaluate(q, x))
    end
end

# =============================================================================
# Devices: arguments and parts on another device than the quadratic
# =============================================================================
#
# JLArray stands in for the GPU. Every copy between host and device is
# reported, the first time in a session for each operation; @test_logs uses a
# fresh logger, so each test sees its warning again.

deviceWarning(operation) =
    (:warn, Regex("^" * replace(operation, "!" => "\\!") * ": "))
# for @test_logs min_level = noWarning: nothing at Warn or above
noWarning = Base.CoreLogging.Warn

@testset "devices: an argument on another device \
          is copied to the quadratic's" begin
    rng = Xoshiro(14)
    n = 6
    qc = randomQuadratic(rng, Float64, n)
    qd = adapt(JLArray, qc)
    x, Y, W = rnd(rng, Float64, n), rnd(rng, Float64, n, 2),
              rnd(rng, Float64, n, 2)
    tol = tolerance(Float64)
    # The quadratic on the device with host arguments, then the other way round;
    # results live where the quadratic does.
    for (q, move, here) in
        ((qd, identity, JLArray), (qc, a -> adapt(JLArray, a), Array))
        xo, Yo, Wo = move(x), move(Y), move(W)
        @test (@test_logs deviceWarning("evaluate") evaluate(q, xo)) ≈
              evaluate(qc, x) rtol = tol
        @test (@test_logs deviceWarning("pair") pair(q, xo, Yo)) ≈
              pair(qc, x, Y) rtol = tol
        F̂c = Lifted(rnd(rng, Float64, 2), rnd(rng, Float64, n, 2))
        F̂ = move(F̂c)
        @test (@test_logs deviceWarning("hPair") hPair(q, F̂)) ≈
              hPair(qc, F̂c) rtol = tol
        Ĝ = @test_logs deviceWarning("hMul") hMul(q, F̂)
        @test Ĝ.top isa here && Ĝ.body isa here
        @test dense(Ĝ) ≈ dense(hMul(qc, F̂c)) rtol = tol
        AW = @test_logs deviceWarning("applyA") applyA(q, Wo)
        @test AW isa here
        @test Array(AW) ≈ applyA(qc, W) rtol = tol
        # Outputs on the other device receive the result.
        out = move(zeros(n, 2))
        @test (@test_logs deviceWarning("applyA!") applyA!(out, q, Wo)) === out
        @test Array(out) ≈ applyA(qc, W) rtol = tol
        Ĝout = move(Lifted(zeros(2), zeros(n, 2)))
        @test (@test_logs deviceWarning("hMul!") hMul!(Ĝout, q, F̂)) === Ĝout
        @test dense(Ĝout) ≈ dense(hMul(qc, F̂c)) rtol = tol
        # The solvers.
        result = @test_logs deviceWarning("solve") solve(q, Wo)
        reference = solve(qc, W)
        @test result.x isa here && result.status === reference.status
        @test Array(result.x) ≈ reference.x rtol = 1e-10
        eigen = @test_logs deviceWarning("definiteCheck") definiteCheck(
            q; method = PreconditionedLanczos(), warmStart = xo)
        @test eigen.w isa here
        @test eigen.λ ≈ definiteCheck(qc).λ rtol = 1e-6
        # A second quadratic on the other device.
        @test (@test_logs deviceWarning("traceInner") traceInner(q, move(qc))) ≈
              traceInner(qc, qc) rtol = tol
    end
    # Nothing is copied, and nothing said, when the devices agree, or when the
    # quadratic holds no arrays (it works with any device).
    @test_logs min_level = noWarning evaluate(qd, adapt(JLArray, x))
    @test_logs min_level = noWarning applyA(qd, adapt(JLArray, W))
    @test_logs min_level = noWarning evaluate(qc, x)
    constant = Quadratic(n; c = 2.0)
    @test (@test_logs min_level = noWarning evaluate(constant,
                                                     adapt(JLArray, x))) == 2.0
end

DEBUGGING &&
@testset "devices: parts on different devices meet on the GPU" begin
    rng = Xoshiro(15)
    n = 5
    b, d, U = rnd(rng, Float64, n), 1 .+ rand(rng, n), rnd(rng, Float64, n, 2)
    β, C = [0.5, -1.0], [2.0 0; 0 1]
    q = @test_logs deviceWarning("Quadratic") Quadratic(n;
                                                        b = adapt(JLArray, b),
                                                        D = d,
                                                        lowRank = LowRank(U, β,
                                                                          C))
    @test q.b isa JLArray && q.D.diag isa JLArray
    group = only(q.lowRank)
    @test group.U isa JLArray && group.β isa JLArray && group.C isa JLArray
    @test homogeneousMatrix(adapt(Array, q)) ≈
          denseHomogeneous(Quadratic(n; b, D = d,
                                     lowRank = LowRank(U, β, C)))[1]
    group = @test_logs deviceWarning("LowRank") LowRank(adapt(JLArray, U), β, C)
    @test group.U isa JLArray && group.β isa JLArray && group.C isa JLArray
    F̂ = @test_logs deviceWarning("lift") lift(rnd(rng, Float64, n),
                                              adapt(JLArray,
                                                    rnd(rng, Float64, n, 2)))
    @test F̂.top isa JLArray && F̂.body isa JLArray
    F̂ = @test_logs deviceWarning("Lifted") Lifted(
        [1.0, 0.0], adapt(JLArray, rnd(rng, Float64, n, 2)))
    @test F̂.top isa JLArray
    # A coupling's values follow the quadratic's other parts.
    coupled = @test_logs deviceWarning("Quadratic") Quadratic(
        4;
        D = adapt(JLArray, ones(4)),
        blockSizes = [2, 2],
        couplings = PointwiseCoupling(1, 2, [0.5, 0.25]))
    @test only(coupled.couplings).ξ isa JLArray
    # Weighted sums: on the GPU when any term is there; on dest's device for
    # weightedSum!.
    qc = randomQuadratic(rng, Float64, n)
    qd = adapt(JLArray, qc)
    s = @test_logs deviceWarning("weightedSum") weightedSum([0.5, 2.0],
                                                            [qc, qd])
    @test s.b isa JLArray
    @test Array(homogeneousMatrix(s)) ≈
          2.5 * denseHomogeneous(qc)[1] rtol = tolerance(Float64)
    @test (@test_logs deviceWarning("weightedSum") qc + qd).b isa JLArray
    placed = @test_logs deviceWarning("weightedSum") weightedSum(
        [1.0, 1.0], [place(qc, [1]), place(qd, [2])]; blockSizes = [n, n])
    @test placed.b isa JLArray && blockCount(placed) == 2
    dest = weightedSum([1.0, 1.0], [qd, qd])
    @test (@test_logs deviceWarning("weightedSum!") weightedSum!(dest,
                                                                 [1.0, -1.0],
                                                                 [qc, qd])) ===
          dest
    @test maximum(abs, Array(homogeneousMatrix(dest))) <=
          tolerance(Float64) * norm(denseHomogeneous(qc)[1])
end
