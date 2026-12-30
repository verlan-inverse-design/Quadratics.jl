# The merged solve (src/solve/merged/; developer notes §6, "The merged
# solve"): the direct solve by the factor of the columns made with their
# basis, `DirectSolve(T; merged = true)`, against references in BigFloat
# from the quadratic's stored parts (`heldReference`), and beside the
# bordered systems, which take what it declines.

# A program of the merged solve's subject: n rows whose diagonal is spread
# over `decades` decades, `families` groups of `width` columns each with
# cores between 1 and `stiffness` (the first `negative` groups' of the
# other sign and of order one, so that A has negative eigenvalues),
# `equalities` equality columns, and the entries `nonpositive` of the
# diagonal at zero or below.
function mergedProgram(rng, T, n; families = 3, width = 2, decades = 6,
                       stiffness = 1e8, negative = 0, equalities = 0,
                       nonpositive = Int[])
    RealT = real(T)
    d = RealT.(10.0 .^ (-decades .* rand(rng, n)))
    d[nonpositive] .= RealT.(.-rand(rng, length(nonpositive)) ./ 4)
    groups = LowRank[]
    for g in 1:families
        weights = g <= negative ? .-(2 .+ rand(rng, width)) :
                                  stiffness .^ rand(rng, width)
        push!(groups, LowRank(rnd(rng, T, n, width), rnd(rng, T, width),
                              Matrix{T}(Diagonal(RealT.(weights)))))
    end
    equalities > 0 &&
        push!(groups, Quadratics.Equalities(rnd(rng, T, n, equalities),
                                            rnd(rng, T, equalities)))
    return Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                        lowRank = groups, completeSquares = false)
end

# The error of a solution against its reference, in units of T's ε
# relative to the reference's length.
mergedError(x, reference, T)::Float64 =
    Float64(norm(big.(Array(x)) .- reference) / norm(reference)) / ε(T)

# The count of A's negative eigenvalues on S's directions, from the
# reference.
exactCount(ref)::Int = count(<(0), ref.values)

@testset "the merged solve: the solve, its fields and its count \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(20261230)
    merged = DirectSolve(T; merged = true)
    n = 48
    for (negative, equalities) in ((0, 0), (0, 2), (1, 2))
        host = mergedProgram(rng, T, n; negative, equalities)
        q = B.to(host)
        ref = heldReference(host)
        result = solve(q; method = merged)
        @test result.x isa B.array
        @test haskey(result.details, :merged)
        @test mergedError(result.x, onS(ref), T) <= 16
        @test result.negativeCount == exactCount(ref)
        @test result.status ===
              (exactCount(ref) == 0 ? :converged : :notConcave)
        @test result.residual <= tolerance(T)
        # (The equalities hold to the rounding of a solution of this
        # length.)
        equalities > 0 &&
            @test result.equalityError <=
                  tolerance(T) * Float64(norm(ref.F) * norm(onS(ref)))
        # The fields of wall sources, and both in place, bit for bit.
        W = rnd(rng, T, n, 3)
        fields = solve(q, B.to(W); method = merged)
        @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 16
        x, Y = similar(result.x), similar(fields.x)
        both = solve!(x, Y, q, B.to(W); method = merged)
        @test Array(x) == Array(result.x) && Array(Y) == Array(fields.x)
        @test both[1].status === result.status
        # Without rounds the solve is within a few more roundings; without
        # the status counts it says nothing of definiteness and reports no
        # count that it has not certified.
        plain = solve(q; method = DirectSolve(T; merged = true,
                                              refinementSteps = 0))
        @test mergedError(plain.x, onS(ref), T) <= 256
        quiet = solve(q; method = DirectSolve(T; merged = true,
                                              statusCounts = false))
        @test Array(quiet.x) == Array(result.x)
        @test quiet.status === :converged
        @test quiet.negativeCount in (nothing, exactCount(ref))
    end
end

@testset "the merged solve: what it declines goes to the bordered \
          systems" begin
    rng = Xoshiro(7)
    # An element type beyond the machine's floats.
    q = Quadratic{Twice64}(mergedProgram(rng, Float64, 24; decades = 2,
                                         stiffness = 1e4))
    bordered = solve(q; method = DirectSolve(Twice64))
    declined = solve(q; method = DirectSolve(Twice64; merged = true))
    @test !haskey(declined.details, :merged)
    @test declined.x == bordered.x
    @test declined.status === bordered.status
    # A block plan's chunks.
    T = Float64
    blocks = Quadratic{T}(40; b = rnd(rng, T, 40),
                          D = Diagonal(1 .+ rand(rng, 40)),
                          lowRank = [LowRank(rnd(rng, T, 20, 2),
                                             Matrix{T}(I, 2, 2);
                                             support = [k]) for k in 1:2],
                          blockSizes = [20, 20])
    plan = blockPlan(blocks; path = :blocks)
    chunked = solve(blocks; method = DirectSolve(T; merged = true), plan)
    @test !haskey(chunked.details, :merged)
    @test chunked.x == solve(blocks; plan).x
    # The options are checked, and kept by what copies a method.
    @test_throws ArgumentError DirectSolve(T; amplification = 1)
    method = DirectSolve(T; merged = true, amplification = 32)
    quiet = Quadratics._withoutStatusCounts(method)
    @test quiet.merged && quiet.amplification == 32 && !quiet.statusCounts
end

DEBUGGING &&
@testset "the merged solve: entries of the diagonal that are raised \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(41)
    merged = DirectSolve(T; merged = true)
    n = 40
    for nonpositive in ([3], [5, 17, 29]), decades in (0, 8)
        host = mergedProgram(rng, T, n; decades, nonpositive)
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test result.details.merged.raised >= length(nonpositive)
        @test mergedError(result.x, onS(ref), T) <= 64
        @test result.negativeCount in (nothing, exactCount(ref))
    end
    # A row far below what its columns hold it by is raised, and the solve
    # is as right as beside it.
    host = mergedProgram(rng, T, n; decades = 0, stiffness = 1e10)
    Array(host.D.diag)[7] = real(T)(1e-13)
    ref = heldReference(host)
    result = solve(B.to(host); method = merged)
    @test mergedError(result.x, onS(ref), T) <= 64
end

DEBUGGING &&
@testset "the merged solve: couplings, a diagonal in parts, blocks \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(43)
    merged = DirectSolve(T; merged = true)
    RealT = real(T)
    sizes = [14, 14, 10]
    n = sum(sizes)
    group(rows, width, blocks) =
        LowRank(rnd(rng, T, rows, width), rnd(rng, T, width),
                Matrix{T}(Diagonal(RealT.(1e6 .^ rand(rng, width))));
                support = blocks)
    pairs = PointwiseCoupling(1, 2, 1:14, 1:14, 0.3 .* rnd(rng, T, 14))
    programs = (
        # couplings in pairs beside a group across the blocks
        Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(1 .+ rand(rng, n)),
                     lowRank = [group(n, 3, [1, 2, 3])], couplings = pairs,
                     blockSizes = sizes),
        # groups on blocks that nothing joins: quadratics of their own
        Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(1 .+ rand(rng, n)),
                     lowRank = [group(14, 2, [1]), group(14, 2, [2]),
                                group(10, 2, [3])], blockSizes = sizes),
        # a diagonal in parts with centres
        Quadratic{T}(n; b = rnd(rng, T, n),
                     D = [OffsetDiagonal(RealT.(1 .+ rand(rng, n)),
                                         rnd(rng, T, n)),
                          OffsetDiagonal(RealT.(rand(rng, n)),
                                         rnd(rng, T, n))],
                     lowRank = [group(n, 3, [1, 2, 3])], blockSizes = sizes),
        # no factor group at all
        Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(1 .+ rand(rng, n)),
                     couplings = pairs, blockSizes = sizes))
    for host in programs
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test haskey(result.details, :merged)
        @test mergedError(result.x, onS(ref), T) <= 32
        @test result.status === :converged
        W = rnd(rng, T, n, 2)
        fields = solve(B.to(host), B.to(W); method = merged)
        @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 32
    end
end

DEBUGGING &&
@testset "the merged solve: the wall's span ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(47)
    merged = DirectSolve(T; merged = true)
    RealT = real(T)
    n = 36
    for gap in (1e-6, 1e-10), equalities in (0, 1)
        # A quadratic whose least eigenvalue on S's directions is `gap`:
        # its diagonal shifted in BigFloat by the reference's.
        start = mergedProgram(rng, T, n; decades = 0, stiffness = 1e4,
                              negative = 1, equalities)
        least = first(heldReference(start).values)
        host = Quadratic{T}(n; b = start.b,
                            D = Diagonal(RealT.(big.(start.D.diag) .+
                                                (big(gap) - least))),
                            lowRank = start.lowRank,
                            completeSquares = false)
        ref = heldReference(host)
        wall = T.(ref.vectors[:, 1:1])
        result = solve(B.to(host); method = merged, wall = B.to(wall))
        @test haskey(result.details, :merged)
        @test result.details.merged.span == 1
        @test mergedError(result.x, onS(ref), T) <= 64
        W = rnd(rng, T, n, 2)
        fields = solve(B.to(host), B.to(W); method = merged,
                       wall = B.to(wall))
        @test all(isfinite, Array(fields.x))
    end
end

DEBUGGING &&
@testset "the merged solve: rule parts, held to equalities too \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(53)
    merged = DirectSolve(T; merged = true)
    for shape in RULE_SHAPES
        host = ruleQuadratic(rng, T; shape..., shift = 6.0)
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test haskey(result.details, :merged)
        @test mergedError(result.x, onS(ref), T) <= 64
        # Held to equalities, which the bordered systems of rule parts
        # refuse.
        held = ruleQuadratic(rng, T; shape..., shift = 6.0, extra = sizes ->
            [Quadratics.Equalities(rnd(rng, T, sum(sizes), 2),
                                   rnd(rng, T, 2))])
        ref = heldReference(held)
        @test_throws ArgumentError solve(B.to(held);
                                         method = DirectSolve(T))
        result = solve(B.to(held); method = merged)
        @test haskey(result.details, :merged)
        @test mergedError(result.x, onS(ref), T) <= 64
    end
end

DEBUGGING &&
@testset "the merged solve: single precision ($(B.name))" for
        B in SINGLE_BACKENDS
    rng = Xoshiro(59)
    for T in (Float32, ComplexF32)
        host = mergedProgram(rng, T, 40; decades = 3, stiffness = 1e4,
                             equalities = 1)
        ref = heldReference(host)
        result = solve(B.to(host); method = DirectSolve(T; merged = true))
        @test eltype(result.x) === T
        @test mergedError(result.x, onS(ref), T) <= 16
        @test result.negativeCount == exactCount(ref)
    end
end

DEBUGGING &&
@testset "the merged solve: the arrays over the rows ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(61)
    TW = extendedType(T)
    n, m = 70, 9
    X = rnd(rng, T, n, m)
    R = Matrix(UpperTriangular(rnd(rng, T, m, m))) + 4I
    # X R⁻¹ by blocks of the interface's products, row by row to rounding.
    Q = Array(Quadratics._rightSolve(B.to(X), R))
    exact = big.(X) / big.(R)
    @test maximum(abs, big.(Q) .- exact) <=
          tolerance(T) * Float64(maximum(abs, exact))
    # The products of a round in the wide type, to that type's rounding.
    c = TW.(rnd(rng, T, m))
    rows = Array(Quadratics._timesWide(B.to(X), c))
    @test eltype(rows) === TW
    @test maximum(abs, big.(rows) .- big.(X) * big.(c)) <=
          1e3 * Float64(eps(real(TW))) * Float64(norm(X) * norm(big.(c)))
    x = rnd(rng, T, n)
    sums = Quadratics._adjointWide(B.to(X), Matrix(X'), B.to(x), TW)
    @test maximum(abs, big.(sums) .- big.(X)' * big.(x)) <=
          1e3 * Float64(eps(real(TW))) * Float64(norm(X) * norm(x))
    # QᴴD⁻¹Q, Hermitian to rounding.
    d = real(T).(1 .+ rand(rng, n))
    N = Quadratics._weightedColumnsGram(B.to(X), B.to(d), B.to(sqrt.(d)))
    @test within(N, Matrix(X' * (X ./ d)); rtol = tolerance(T))
end
