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
# diagonal at zero or below. The first `dependent` groups have a column
# more, within `near` of their first, with a core of the other sign: the
# basis folds it, and at a `near` of a few roundings takes it for a
# multiple, so that the quadratic which the solve holds is not the one
# given.
function mergedProgram(rng, T, n; families = 3, width = 2, decades = 6,
                       stiffness = 1e8, negative = 0, equalities = 0,
                       nonpositive = Int[], dependent = 0, near = 1e-7)
    RealT = real(T)
    d = RealT.(10.0 .^ (-decades .* rand(rng, n)))
    d[nonpositive] .= RealT.(.-rand(rng, length(nonpositive)) ./ 4)
    groups = LowRank[]
    for g in 1:families
        weights = g <= negative ? .-(2 .+ rand(rng, width)) :
                                  stiffness .^ rand(rng, width)
        U = rnd(rng, T, n, width)
        if g <= dependent
            U = hcat(U, U[:, 1] .+ RealT(near) .* rnd(rng, T, n))
            weights = [weights; -weights[1] * (1 - 2.0^-20)]
        end
        push!(groups, LowRank(U, rnd(rng, T, size(U, 2)),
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

# A program of the merged solve's with its least eigenvalue on S's
# directions at `least`: its diagonal shifted in BigFloat by the
# reference's.
function mergedProgramAt(rng, T, n, least; options...)
    start = mergedProgram(rng, T, n; decades = 0, stiffness = 1e4,
                          negative = 1, options...)
    shift = big(least) - first(heldReference(start).values)
    return Quadratic{T}(n; b = start.b,
                        D = Diagonal(real(T).(big.(start.D.diag) .+ shift)),
                        lowRank = start.lowRank, completeSquares = false)
end

# A quadratic whose basis folds two columns a rounding apart under cores
# of opposite signs, 10^16 of the diagonal: the form that the solve holds
# has a norm of order ten, and the stored quadratic's terms one of 10^16.
function foldedStiffProgram(rng, T, n)
    RealT = real(T)
    u, v = rnd(rng, T, n), rnd(rng, T, n)
    U = hcat(u, u .+ RealT(1e-15) .* v, rnd(rng, T, n, 2))
    C = Matrix{T}(Diagonal(RealT.([1e16, -1e16, 3, 2])))
    return Quadratic{T}(n; b = rnd(rng, T, n),
                        D = Diagonal(RealT.(1 .+ rand(rng, n))),
                        lowRank = [LowRank(U, rnd(rng, T, 4), C)],
                        completeSquares = false)
end

# A quadratic with rule parts (`ruleQuadratic`) whose least eigenvalue on
# S's directions is `least` to the rounding of its diagonal: the diagonal
# shifted by the reference's.
function ruleQuadraticAt(rng, T, least; options...)
    start = ruleQuadratic(rng, T; shift = 6.0, options...)
    by = real(T)(first(heldReference(start).values) - big(least))
    return Quadratic{T}(start.n; c = start.c, b = start.b,
                        D = start.D.diag .- by, lowRank = start.lowRank,
                        blockSizes = start.layout.sizes,
                        couplings = start.couplings, labels = start.labels,
                        rules = start.rules, completeSquares = false)
end

# What makes a part of a quadratic of `mergedProgram`'s, held to
# equalities, not finite: an entry of the diagonal, of a column, of a core,
# of an equality's column.
notFinite() = (q -> (q.D.diag[5] = NaN), q -> (q.D.diag[5] = Inf),
               q -> (q.lowRank[1].U[3, 1] = NaN),
               q -> (q.lowRank[1].C[1, 1] = Inf),
               q -> (q.lowRank[1].C[1, 1] = NaN),
               q -> (q.lowRank[end].U[2, 1] = NaN))

# The status that a direct solve's counts give, from the reference: none
# below the window's upper end, some below its lower one, or neither (at a
# window of zero, by the count of negative eigenvalues alone).
exactStatus(ref, window) =
    count(<(big(window)), ref.values) == 0 ? :converged :
    count(<(-big(window)), ref.values) > 0 ? :notConcave : :singular

# The verdict of a definite check by inertia counts, from the reference:
# none below the upper shift (the window's end, or `above` where that is
# more), some below the lower one, or neither.
exactVerdict(ref, window; above = window) =
    count(<(big(max(window, above))), ref.values) == 0 ? :definite :
    count(<(-big(window)), ref.values) > 0 ? :notConcave : :singular

# What a definite check by the merged counts must say of q (`host` on a
# device or not): the exact verdict where those counts decide, with a
# bracket that holds the least eigenvalue, and otherwise what the bordered
# systems say, which take the check. Returns whether the merged counts
# decided.
function mergedVerdictChecks(q, host, T; options...)
    method = InertiaCount(T; merged = true, options...)
    bordered = Quadratics._withoutMerged(method)
    ref = heldReference(host)
    window = real(T)(method.singularTolerance) * Quadratics._windowScale(q)
    exact = exactVerdict(ref, window; above = real(T)(method.above))
    check = definiteCheck(q; method)
    @test check.λ === nothing && check.w === nothing
    @test check.status in (exact, :singular)
    @test big(check.bracket[1]) <= first(ref.values) <= big(check.bracket[2])
    decided = haskey(check.details, :merged)
    if decided
        @test check.status === exact
        check.status === :singular ||
            @test check.negativeCount ==
                  count(<(-big(window)), ref.values)
    else
        other = definiteCheck(q; method = bordered)
        @test check.status === other.status
        @test check.bracket == other.bracket
        @test check.negativeCount == other.negativeCount
    end
    return decided
end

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
        @test result.status === exactStatus(ref, 0)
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
        # The definite check by the same counts, without an eigenpair.
        check = definiteCheck(q; method = InertiaCount(T; merged = true))
        @test haskey(check.details, :merged)
        @test check.status === exactVerdict(ref, 0)
        @test check.negativeCount == exactCount(ref)
        @test check.λ === nothing && check.w === nothing
    end
    # As many stored columns as rows: the dense solve, before anything
    # else.
    host = mergedProgram(rng, T, 12; families = 3, width = 4)
    ref = heldReference(host)
    result = solve(B.to(host); method = merged)
    @test result.details.merged.factor === :dense
    @test mergedError(result.x, onS(ref), T) <= 64
    @test result.negativeCount == exactCount(ref)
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

@testset "the merged solve: what a result says (CPU, Float64)" begin
    T = Float64
    rng = Xoshiro(20261231)
    merged = DirectSolve(T; merged = true)
    # The residual is the stored quadratic's, by its own norm.
    q = foldedStiffProgram(rng, T, 24)
    ref = heldReference(q)
    result = solve(q; method = merged)
    @test haskey(result.details, :merged)
    @test mergedError(result.x, onS(ref), T) <= 64
    @test result.residual <= tolerance(T)
    @test Quadratics._mergedSetup(merged, q).normA ≈ normBound(q)
    # The core's rank is that of the columns, the equalities' among them.
    for (n, equalities) in ((40, 0), (40, 2), (12, 2))
        q = mergedProgram(rng, T, n; equalities)
        columns = reduce(hcat, [Array(g.U) for g in q.lowRank])
        result = solve(q; method = merged)
        @test haskey(result.details, :merged)
        @test result.coreRank == rank(columns)
    end
    # Beside rule parts, a core with a null direction (a column without a
    # core): the count is that of the quadratic, and the status follows it.
    for shift in (0.0, 6.0)
        rng = Xoshiro(13)
        q = ruleQuadratic(rng, T; kind = :operator, shift, extra = sizes ->
            [LowRank(rnd(rng, T, sum(sizes), 2), rnd(rng, T, 2),
                     T[0 0; 0 2])])
        ref = heldReference(q)
        result = solve(q; method = merged)
        @test haskey(result.details, :merged)
        @test result.negativeCount == exactCount(ref)
        @test result.status === exactStatus(ref, 0)
        @test mergedError(result.x, onS(ref), T) <= 64
    end
    # The status's window there: an eigenvalue within it is :singular,
    # whatever its sign, and leaves no count (none is certified beside rule
    # parts, and an eigenvalue within a rounding of zero is counted on
    # either side); one a million windows from it is not, and the count is
    # the exact one.
    for (least, status) in ((1e-16, :singular), (-1e-15, :singular),
                            (1e-6, :converged), (-1e-6, :notConcave))
        q = ruleQuadraticAt(Xoshiro(14), T, least; kind = :operator)
        ref = heldReference(q)
        result = solve(q; method = merged)
        @test haskey(result.details, :merged)
        @test result.status === status
        @test result.negativeCount ===
              (status === :singular ? nothing : exactCount(ref))
    end
    # A part of A that is not finite is refused, as by the bordered
    # systems.
    for spoil in notFinite()[[1, 4]]
        q = mergedProgram(Xoshiro(3), T, 40; equalities = 2)
        spoil(q)
        @test_throws ArgumentError solve(q; method = merged)
        @test_throws ArgumentError definiteCheck(
            q; method = InertiaCount(T; merged = true))
    end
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
        @test result.negativeCount == exactCount(ref)
    end
    # A row far below what its columns hold it by is raised, and the solve
    # is as right as beside it.
    start = mergedProgram(rng, T, n; decades = 0, stiffness = 1e10)
    d = Array(start.D.diag)
    d[7] = real(T)(1e-13)
    host = Quadratic{T}(n; b = start.b, D = Diagonal(d),
                        lowRank = start.lowRank, completeSquares = false)
    ref = heldReference(host)
    result = solve(B.to(host); method = merged)
    @test result.details.merged.raised >= 1
    @test mergedError(result.x, onS(ref), T) <= 64
    # The dense point as the solve's: as many stored columns as rows (the
    # dense solve before anything else), held to equalities too, and no
    # positive entry of the diagonal (nothing to factor about); with the
    # status counts and without them, and with a wall's span (any span
    # serves: the least eigenvector's). The status is the exact one where
    # no eigenvalue lies within a thousand windows of the window's ends,
    # and the exact one or :singular nearer.
    quiet = DirectSolve(T; merged = true, statusCounts = false)
    for host in (mergedProgram(rng, T, 12; families = 3, width = 4),
                 mergedProgram(rng, T, 12; families = 3, width = 4,
                               equalities = 2),
                 mergedProgram(rng, T, n; nonpositive = collect(1:n)))
        q, ref = B.to(host), heldReference(host)
        window = real(T)(merged.singularTolerance) * Quadratics._windowScale(q)
        far = all(v -> abs(abs(v) - big(window)) > 1e3 * window, ref.values)
        wall = B.to(T.(ref.vectors[:, 1:1]))
        for method in (merged, quiet), span in (nothing, wall)
            result = solve(q; method, wall = span)
            @test result.details.merged.factor === :dense
            @test mergedError(result.x, onS(ref), T) <= 64
            if method.statusCounts
                @test result.negativeCount == exactCount(ref)
                @test result.status === exactStatus(ref, window) ||
                      (!far && result.status === :singular)
            else
                @test result.status === :converged
                @test result.negativeCount in (nothing, exactCount(ref))
            end
        end
    end
    # Beyond the dense solve's rows a diagonal without a positive entry is
    # declined, to the bordered systems, with their result.
    if B.name == "CPU"
        host = mergedProgram(rng, T, 300; nonpositive = collect(1:300))
        declined = solve(host; method = merged)
        bordered = solve(host; method = DirectSolve(T))
        @test !haskey(declined.details, :merged)
        @test declined.x == bordered.x
        @test declined.status === bordered.status
    end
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
    # The solve, its fields, its count and the definite check by its
    # counts, against the references.
    function checks(host)
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test haskey(result.details, :merged)
        @test mergedError(result.x, onS(ref), T) <= 32
        @test result.status === exactStatus(ref, 0)
        @test result.negativeCount == exactCount(ref)
        W = rnd(rng, T, n, 2)
        fields = solve(B.to(host), B.to(W); method = merged)
        @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 32
        mergedVerdictChecks(B.to(host), host, T)
        return ref
    end
    for host in programs
        @test exactCount(checks(host)) == 0
    end
    # The caller's options of the pointwise factorization reach the point.
    options = Quadratics.PointwiseFactorization(; pivotThreshold = 0.5)
    setup = Quadratics._mergedSetup(
        DirectSolve(T; merged = true, pointwise = options), first(programs))
    @test setup.point.pointwise.options === options
    # Blocks apart, the first group's core negative: the counts of the
    # parts sum to A's.
    negative = LowRank(rnd(rng, T, 14, 2), rnd(rng, T, 2),
                       Matrix{T}(Diagonal(RealT.(.-(2 .+ rand(rng, 2)))));
                       support = [1])
    host = Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(1 .+ rand(rng, n)),
                        lowRank = [negative, group(14, 2, [2]),
                                   group(10, 2, [3])], blockSizes = sizes)
    @test exactCount(checks(host)) > 0
    # A group on each block, the blocks joined by couplings alone: one
    # quadratic with several sets of columns.
    joins = PointwiseCoupling(2, 3, 1:10, 1:10, 0.3 .* rnd(rng, T, 10))
    host = Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(1 .+ rand(rng, n)),
                        lowRank = [group(14, 2, [1]), group(14, 2, [2]),
                                   group(10, 2, [3])],
                        couplings = [pairs, joins], blockSizes = sizes)
    @test length(Quadratics._solveComponents(host)) == 1
    @test exactCount(checks(host)) == 0
end

DEBUGGING &&
@testset "the merged solve: the wall's span ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(47)
    merged = DirectSolve(T; merged = true)
    RealT = real(T)
    n = 36
    # A quadratic whose least eigenvalue on S's directions is `gap`, above
    # zero and below it; the status is the exact one or :singular, by the
    # window as the solve has it, and where it is not :singular the count
    # is the exact one.
    for gap in (1e-6, 1e-10, -1e-6), equalities in (0, 1)
        host = mergedProgramAt(rng, T, n, gap; equalities)
        ref = heldReference(host)
        wall = T.(ref.vectors[:, 1:1])
        window = RealT(merged.singularTolerance) *
                 Quadratics._windowScale(B.to(host))
        result = solve(B.to(host); method = merged, wall = B.to(wall))
        @test haskey(result.details, :merged)
        @test result.details.merged.span == 1
        @test mergedError(result.x, onS(ref), T) <= 64
        @test result.status in (exactStatus(ref, window), :singular)
        result.status === :singular ||
            @test result.negativeCount == exactCount(ref)
        W = rnd(rng, T, n, 2)
        fields = solve(B.to(host), B.to(W); method = merged,
                       wall = B.to(wall))
        @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 64
    end
end

DEBUGGING &&
@testset "the merged solve: rule parts, held to equalities too \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(53)
    # (Draws of its own for what follows the solves: the instances stay
    # those of before.)
    own = Xoshiro(54)
    merged = DirectSolve(T; merged = true)
    # The count and the status by it, against the exact count.
    function counted(result, ref)
        @test result.negativeCount == exactCount(ref)
        @test result.status === exactStatus(ref, 0)
    end
    # With a wall's span named (any span serves: the least eigenvector's):
    # the solve and the fields of wall sources.
    function spanned(host, ref)
        wall = B.to(T.(ref.vectors[:, 1:1]))
        result = solve(B.to(host); method = merged, wall)
        @test haskey(result.details, :merged)
        @test result.details.merged.span == 1
        @test mergedError(result.x, onS(ref), T) <= 64
        W = rnd(own, T, host.n, 2)
        fields = solve(B.to(host), B.to(W); method = merged, wall)
        @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 64
    end
    for shape in RULE_SHAPES
        host = ruleQuadratic(rng, T; shape..., shift = 6.0)
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test haskey(result.details, :merged)
        @test mergedError(result.x, onS(ref), T) <= 64
        counted(result, ref)
        spanned(host, ref)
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
        counted(result, ref)
        spanned(held, ref)
    end
    # Unshifted, the core indefinite: counts that are not zero, held to
    # equalities or not; without the status counts, none reported.
    for shape in RULE_SHAPES, equalities in (0, 2)
        host = ruleQuadratic(own, T; shape..., extra = sizes ->
            equalities == 0 ? [] :
            [Quadratics.Equalities(rnd(own, T, sum(sizes), equalities),
                                   rnd(own, T, equalities))])
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test haskey(result.details, :merged)
        @test mergedError(result.x, onS(ref), T) <= 64
        counted(result, ref)
    end
    host = ruleQuadratic(own, T; first(RULE_SHAPES)...)
    ref = heldReference(host)
    quiet = solve(B.to(host); method = DirectSolve(T; merged = true,
                                                   statusCounts = false))
    @test haskey(quiet.details, :merged)
    @test quiet.status === :converged && quiet.negativeCount === nothing
    @test mergedError(quiet.x, onS(ref), T) <= 64
end

DEBUGGING &&
@testset "the merged solve: a rule block solved by iterations \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # A rule without a factorization: the direct solve of the quadratic
    # without its factor groups, inside the point, takes the rule block by
    # MINRES with the caller's rule options; there is no count, and the
    # status is the residual's, as the bordered systems' is.
    rng = Xoshiro(67)
    tolerance = DirectSolve(T).ruleTolerance
    short = (; ruleIterations = 1, ruleRefinementSteps = 0)
    for kind in (:operator, :ports)
        shape = (; kind, factorization = false, preconditioner = :identity,
                 shift = 6.0)
        host = ruleQuadratic(rng, T; shape...)
        ref = heldReference(host)
        result = solve(B.to(host); method = DirectSolve(T; merged = true))
        @test haskey(result.details, :merged)
        @test result.status === :converged
        @test result.negativeCount === nothing
        @test result.residual <= tolerance
        @test mergedError(result.x, onS(ref), T) <= 64
        # One iteration and no refinement of it: neither path has solved
        # the rule block, and each says so.
        bordered = solve(B.to(host); method = DirectSolve(T; short...))
        @test bordered.status === :maxIterations
        cut = solve(B.to(host);
                    method = DirectSolve(T; merged = true, short...))
        @test haskey(cut.details, :merged)
        @test cut.status === :maxIterations
        @test cut.residual > tolerance
        # Held to equalities, where the package's default is conjugate
        # gradients on the restricted quadratic.
        held = ruleQuadratic(rng, T; shape..., extra = sizes ->
            [Quadratics.Equalities(rnd(rng, T, sum(sizes), 2),
                                   rnd(rng, T, 2))])
        ref = heldReference(held)
        result = solve(B.to(held); method = DirectSolve(T; merged = true))
        @test haskey(result.details, :merged)
        @test result.status === :converged
        @test mergedError(result.x, onS(ref), T) <= 64
    end
    # With a wall's span named (any span serves: the least eigenvector's):
    # the rule's span point, its held quadratic's block by iterations.
    host = ruleQuadratic(rng, T; kind = :operator, factorization = false,
                         preconditioner = :identity, shift = 6.0)
    ref = heldReference(host)
    wall = B.to(T.(ref.vectors[:, 1:1]))
    result = solve(B.to(host); method = DirectSolve(T; merged = true), wall)
    @test haskey(result.details, :merged)
    @test result.details.merged.span == 1
    @test result.status === :converged
    @test mergedError(result.x, onS(ref), T) <= 64
end

DEBUGGING &&
@testset "the merged solve: single precision ($(B.name))" for
        B in SINGLE_BACKENDS
    rng = Xoshiro(59)
    # Definite and with a negative eigenvalue: the count, the status by it,
    # and the definite check by the same counts.
    for T in (Float32, ComplexF32), negative in (0, 1)
        host = mergedProgram(rng, T, 40; decades = 3, stiffness = 1e4,
                             equalities = 1, negative)
        ref = heldReference(host)
        result = solve(B.to(host); method = DirectSolve(T; merged = true))
        @test eltype(result.x) === T
        @test mergedError(result.x, onS(ref), T) <= 16
        @test result.negativeCount == exactCount(ref)
        @test result.status === exactStatus(ref, 0)
        @test (exactCount(ref) > 0) == (negative > 0)
        mergedVerdictChecks(B.to(host), host, T)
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

DEBUGGING &&
@testset "the merged solve: certified counts and the status's window \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(67)
    merged = DirectSolve(T; merged = true)
    RealT = real(T)
    n = 40
    shifted = Ref(0)
    # The counts below zero and below the window's ends hold the exact
    # ones, by the point's own certificate alone too (`escalate` = false);
    # the status is the exact one wherever the window's ends are a million
    # times the window from the least eigenvalue, and the exact one or
    # :singular nearer.
    function checked(host; far::Bool)
        q, ref = B.to(host), heldReference(host)
        window = RealT(merged.singularTolerance) * Quadratics._windowScale(q)
        point = Quadratics._mergedPoint(q)
        counted = Quadratics._pointCounter(point, q)
        for σ in (zero(window), -window, window), escalate in (true, false)
            c = counted(σ; escalate)
            @test c.low <= count(<(big(σ)), ref.values) <= c.high
        end
        # The count below a window's end by the point at the shifted
        # diagonal, on the same factor, where it is made.
        if point isa Quadratics._FactoredPoint
            for σ in (-window, window)
                s = Quadratics._shiftedCount(point, σ)
                s === nothing && continue
                shifted[] += 1
                @test s.low <= count(<(big(σ)), ref.values) <= s.high
            end
        end
        result = solve(q; method = merged)
        expected = exactStatus(ref, window)
        @test result.status === expected ||
              (!far && result.status === :singular)
        @test result.negativeCount == exactCount(ref) ||
              (!far && result.negativeCount === nothing)
        return result
    end
    scale = RealT(merged.singularTolerance)
    for equalities in (0, 2), dependent in (0, 1),
        (least, far) in ((1e6, true), (-1e6, true), (30.0, false),
                         (-30.0, false))
        checked(mergedProgramAt(rng, T, n, least * scale; equalities,
                                dependent); far)
    end
    # An eigenvalue within the window: :singular either side of zero.
    for least in (1 / 8, -1 / 8)
        host = mergedProgramAt(rng, T, n, least * scale)
        @test checked(host; far = false).status === :singular
    end
    # A column that the basis takes for a multiple of another, beside a
    # stiff core of the other sign: what is solved is not the quadratic as
    # given, by more than the least eigenvalue, and no count is certified
    # that the given one does not have.
    for least in (1e3, -1e3), near in (1e-13, 1e-15)
        checked(mergedProgramAt(rng, T, n, least * scale; dependent = 1,
                                near); far = false)
    end
    # A positive diagonal beside cores without a negative eigenvalue: no
    # eigenvalue below its least entry, whatever is computed.
    host = mergedProgram(rng, T, n; decades = 12)
    result = checked(host; far = false)
    @test result.negativeCount == 0
    # Above the dense solve's size the point's certificate decides by
    # itself (a reference in BigFloat by its inertias).
    big_ = mergedProgram(rng, T, 300; negative = 2, equalities = 1,
                         stiffness = 1e6)
    exact = exactly(T) do
        Q, _ = denseHomogeneous(big_)
        A, F = -Q[2:end, 2:end], denseEqualities(big_)[2:end, :]
        Z = (qr(F).Q * Matrix{eltype(F)}(I, 300, 300))[:, 2:300]
        hermitianInertia(JuliaBackend(), hermitianPart(Z' * A * Z))[2]
    end
    result = solve(B.to(big_); method = merged)
    @test result.negativeCount == exact
    @test result.status === :notConcave
    # (Some shifted counts were made, and checked.)
    @test shifted[] > 0
end

DEBUGGING &&
@testset "the merged solve: the definite check by its counts \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(83)
    RealT = real(T)
    n = 40
    # The least eigenvalue far from the window on either side, a million
    # windows from it, and within it: the exact verdict where the merged
    # counts decide, which they do away from the window, and the bordered
    # systems' where they do not.
    for least in (1e-3, -1e-3, 1e-8, -1e-8, 1e-15, -1e-15, 0.0),
        equalities in (0, 2)
        host = mergedProgramAt(rng, T, n, least; equalities)
        decided = mergedVerdictChecks(B.to(host), host, T)
        abs(least) >= 1e-8 && @test decided
    end
    # Entries of the diagonal that are not positive, columns that the basis
    # folds, and a positive diagonal beside cores without a negative
    # eigenvalue, which is definite by its parts alone.
    for options in ((; nonpositive = [3, 17], stiffness = 1e6),
                    (; dependent = 1), (; dependent = 1, near = 4e-16),
                    (; decades = 2, stiffness = 1e4))
        host = mergedProgram(rng, T, n; options...)
        mergedVerdictChecks(B.to(host), host, T)
    end
    # With `above`: an eigenvalue between the window and it is :singular,
    # and the bracket's lower end is `above` where none lies below it.
    host = mergedProgramAt(rng, T, n, 1e-3)
    @test mergedVerdictChecks(B.to(host), host, T; above = 1e-4)
    high = definiteCheck(B.to(host); method = InertiaCount(
        T; merged = true, above = 1e-4))
    @test high.status === :definite && high.bracket[1] == RealT(1e-4)
    @test mergedVerdictChecks(B.to(host), host, T; above = 1e-2)
    # With the wall's span named: the counts of the complement and of the
    # span's small matrix.
    for gap in (1e-6, 1e-10)
        host = mergedProgramAt(rng, T, n, gap)
        ref = heldReference(host)
        wall = B.to(T.(ref.vectors[:, 1:1]))
        method = InertiaCount(T; merged = true)
        window = RealT(method.singularTolerance) *
                 Quadratics._windowScale(B.to(host))
        check = definiteCheck(B.to(host); method, wall)
        @test check.status in (exactVerdict(ref, window), :singular)
        @test big(check.bracket[1]) <= first(ref.values) <=
              big(check.bracket[2])
        haskey(check.details, :merged) &&
            @test check.status === exactVerdict(ref, window)
    end
    # What the merged counts do not take is the bordered systems', with
    # their result: rule parts, an element type beyond the machine's
    # floats, and a block plan's chunks.
    function same(q; o...)
        check = definiteCheck(q; method = InertiaCount(eltype(q);
                                                       merged = true), o...)
        other = definiteCheck(q; method = InertiaCount(eltype(q)), o...)
        return !haskey(check.details, :merged) &&
               check.status === other.status &&
               check.bracket == other.bracket &&
               check.negativeCount == other.negativeCount
    end
    @test same(B.to(ruleQuadratic(rng, T; first(RULE_SHAPES)...,
                                  shift = 6.0)))
    B.name == "CPU" &&
        @test same(Quadratic{Twice64}(mergedProgram(rng, Float64, 24;
                                                    decades = 2)))
    blocks = Quadratic{T}(n; D = Diagonal(1 .+ rand(rng, n)),
                          lowRank = [LowRank(rnd(rng, T, 20, 2),
                                             Matrix{T}(I, 2, 2);
                                             support = [k]) for k in 1:2],
                          blockSizes = [20, 20])
    @test same(B.to(blocks); plan = blockPlan(B.to(blocks); path = :blocks))
    host = mergedProgramAt(rng, T, n, 1e-3)
    # Into a caller's vector, with the wall's span named and without it:
    # the merged counts take the check as they take `definiteCheck`'s, with
    # its status (and the least eigenvalue a thousandth from zero, they
    # decide it without a span).
    ref = heldReference(host)
    method = InertiaCount(T; merged = true)
    for wall in (nothing, B.to(T.(ref.vectors[:, 1:1])))
        into = definiteCheck!(B.to(zeros(T, n)), B.to(host); method, wall)
        check = definiteCheck(B.to(host); method, wall)
        @test haskey(into.details, :merged) == haskey(check.details, :merged)
        wall === nothing && @test haskey(into.details, :merged)
        @test into.status === check.status === :definite
    end
    # A warm start, which the counts do not read: the same check, into a
    # caller's vector too.
    warm = B.to(rnd(rng, T, n))
    plain = definiteCheck(B.to(host); method)
    for check in (definiteCheck(B.to(host); method, warmStart = warm),
                  definiteCheck!(B.to(zeros(T, n)), B.to(host); method,
                                 warmStart = warm))
        @test haskey(check.details, :merged)
        @test check.status === plain.status && check.bracket == plain.bracket
    end
    @test_throws ArgumentError InertiaCount(T; amplification = 1)
    @test Quadratics._withoutMerged(
        InertiaCount(T; merged = true, above = 0.5)).above == 0.5
end

# A Lagrangian's slot by the merged solve: the slot's solve and its solve
# of a caller's columns through the setup that the caller keeps, against
# references from the slot's quadratic as stored, and the factor held from
# one assembly to the next.
function mergedSlotChecks(L, T, B; wall = nothing, points = 2,
                          decided = false)
    merged = DirectSolve(T; merged = true, statusCounts = false)
    slot, setup = L.evalSlots[1], SolveSetup()
    rng = Xoshiro(73)
    n = L.objective.n
    for point in 1:points
        assemble!(L, 1)
        ref = heldReference(slot.quadratic)
        stationary, _ = solve!(L, 1; method = merged, setup, wall)
        @test setup.setup isa Quadratics._MergedSetup
        @test haskey(stationary.details, :merged)
        # The setup's bound of ‖A‖ is one: on S's directions the largest
        # eigenvalue's size is at most ‖A‖.
        @test big(Quadratics._setupNormA(setup.setup)) >=
              maximum(abs, ref.values) * (1 - 1e-12)
        @test stationary.status === :converged
        @test mergedError(moments(L, 1)[1], onS(ref), T) <= 16
        @test Quadratics._keptSetup(slot, setup) === setup.setup
        G = B.to(rnd(rng, T, n, 3))
        Z = similar(G)
        columns = solve!(Z, L, 1, G; method = merged, setup)
        @test columns.status === :converged
        @test mergedError(Z, fieldsOnS(ref, Array(G)), T) <= 16
        # The checks and certificates beside it run as they do, with the
        # merged setup kept.
        @test definiteCheck!(L, 1; setup) isa EigenResult
        @test certificates(L, 1; setup) isa DualCertificates
        # The check by the merged counts reads the kept setup's point: the
        # exact verdict where its counts decide, the bordered systems'
        # otherwise, and the slot's label by it.
        counting = InertiaCount(T; merged = true)
        window = real(T)(counting.singularTolerance) *
                 Quadratics._windowScale(slot.quadratic)
        made = setup.factor.made
        check = definiteCheck!(L, 1; setup, method = counting)
        @test check.status in (exactVerdict(ref, window), :singular)
        if haskey(check.details, :merged)
            @test check.status === exactVerdict(ref, window)
            @test setup.factor.made == made
        end
        decided && @test haskey(check.details, :merged)
        @test slot.definiteness ===
              (check.status === :definite ? :verified :
               check.status === :notConcave ? :violated : :singular)
        @test Quadratics._keptSetup(slot, setup) === setup.setup
        setMultipliers!(L, 1, slot.multipliers .*
                              (1 .+ rand(rng, length(slot.multipliers)) ./ 16))
    end
    return setup
end

@testset "the merged solve: a Lagrangian's slot ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(71)
    # (Away from the wall, its least eigenvalue a thousandth of its
    # largest: at the wall the span is named, below.)
    L, _ = wallLagrangian(rng, T, B.to; target = 1e-3)
    setup = mergedSlotChecks(L, T, B; decided = true)
    # (The columns stay from one assembly to the next: the factor serves.)
    @test setup.factor.made == 1 && setup.factor.served >= 1
    # The same setup given to another Lagrangian's slot, of the same shapes
    # and other values: its columns are other, and the factor is made
    # again.
    other, _ = wallLagrangian(Xoshiro(72), T, B.to; target = 1e-3)
    ref = heldReference(other.evalSlots[1].quadratic)
    stationary, _ = solve!(other, 1; setup, method = DirectSolve(
        T; merged = true, statusCounts = false))
    @test haskey(stationary.details, :merged)
    @test stationary.status === :converged
    @test mergedError(moments(other, 1)[1], onS(ref), T) <= 16
    @test setup.factor.made == 2
end

DEBUGGING &&
@testset "the merged solve: slots with a span, equalities and chunks \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(79)
    # (Draws of its own for the columns: the instances stay those of
    # before.)
    own = Xoshiro(80)
    for equalities in (0, 2)
        L, v = wallLagrangian(rng, T, B.to; equalities)
        wall = B.to(reshape(v, :, 1))
        setup = mergedSlotChecks(L, T, B; wall)
        # A kept setup that does not serve the call's method (another
        # bound τ): the columns are solved by a setup of the call's own.
        assemble!(L, 1)
        ref = heldReference(L.evalSlots[1].quadratic)
        G = B.to(rnd(own, T, L.objective.n, 3))
        Z = similar(G)
        columns = solve!(Z, L, 1, G; setup, method = DirectSolve(
            T; merged = true, amplification = 32, statusCounts = false))
        @test columns.status === :converged
        @test mergedError(Z, fieldsOnS(ref, Array(G)), T) <= 16
        # And the slot's solve without a setup, with its counts.
        stationary, _ = solve!(L, 1; wall,
                               method = DirectSolve(T; merged = true))
        @test haskey(stationary.details, :merged)
        @test mergedError(moments(L, 1)[1], onS(ref), T) <= 16
    end
    # A block plan's chunks are the bordered systems': the same results.
    merged = DirectSolve(T; merged = true, statusCounts = false)
    L, _ = wallLagrangian(rng, T, B.to; blockPath = :blocks)
    setup = SolveSetup()
    solve!(L, 1; method = merged, setup)
    @test !(setup.setup isa Quadratics._MergedSetup)
    x = copy(Array(moments(L, 1)[1]))
    solve!(L, 1; method = DirectSolve(T; statusCounts = false))
    @test Array(moments(L, 1)[1]) == x
end

DEBUGGING &&
@testset "the merged solve: what a kept setup answers ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(83)
    merged = DirectSolve(T; merged = true, statusCounts = false)
    L, v = wallLagrangian(rng, T, B.to; equalities = 2)
    slot, setup = L.evalSlots[1], SolveSetup()
    wall = B.to(reshape(copy(v), :, 1))
    named = copy(Array(wall))
    solve!(L, 1; method = merged, setup, wall)
    kept = setup.setup
    @test kept isa Quadratics._MergedSetup
    # The span is kept in a copy: the caller's array may be written since.
    fill!(wall, 0)
    @test Array(Quadratics._setupSpan(kept)) == named
    @test Quadratics._sameSpan(kept, B.to(named))
    # Held to equalities the slot's bound of ‖A‖ is of the slot's quadratic
    # itself, whatever setup the caller keeps: the merged setup's own is of
    # the form on the equalities' directions.
    ref = heldReference(slot.quadratic)
    bound = Quadratics._slotNormBound(L, slot, setup)
    @test bound == Quadratics._slotNormBound(L, slot)
    @test bound >= (1 - 1e-12) * Float64(maximum(abs, hermitianEigenvalues(
        JuliaBackend(), (ref.A .+ ref.A') ./ 2)))
    # A check starts from the setup where its point would be the setup's:
    # the check by the merged counts with the solve's options.
    workspace = Workspace()
    start(check) = Quadratics._setupCheckStart(kept, check, workspace)
    @test start(InertiaCount(T; merged = true)) === kept
    @test start(InertiaCount(T; merged = true, amplification = 32)) ===
          nothing
    @test start(InertiaCount(T)) === nothing
    # Two merged methods share a setup with the options that make its
    # point, which a bordered setup does not read.
    same(a, b) = Quadratics._sameSetup(DirectSolve(T; a...),
                                       DirectSolve(T; b...))
    @test same((; merged = true), (; merged = true))
    @test !same((; merged = true), (; merged = true, amplification = 32))
    @test !same((; merged = true),
                (; merged = true, ruleRefinementSteps = 0))
    @test same((;), (; amplification = 32))
    # A count that the point's certificate leaves open is formed again by
    # the dense solve in the wide type, and the result says how many were:
    # the least eigenvalue a rounding from zero, which no certificate made
    # beforehand tells from one of the other sign.
    host = mergedProgramAt(rng, T, 36, 1e-15)
    result = solve(B.to(host); method = DirectSolve(T; merged = true))
    @test haskey(result.details, :merged)
    @test result.reformations >= 1
end

DEBUGGING &&
@testset "the merged solve: what a result says, on every backend \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(20261231)
    merged, bordered = DirectSolve(T; merged = true), DirectSolve(T)
    host = foldedStiffProgram(rng, T, 24)
    q, ref = B.to(host), heldReference(host)
    result = solve(q; method = merged)
    @test haskey(result.details, :merged)
    @test mergedError(result.x, onS(ref), T) <= 64
    @test result.residual <= tolerance(T)
    @test Quadratics._mergedSetup(merged, q).normA ≈ normBound(q)
    # The products are the certificate's and the errors that the rounds
    # formed, two at the least for each kind of round and column.
    W = B.to(rnd(rng, T, 24, 3))
    fields = solve(q, W; method = merged)
    @test fields.products >= 3 * (1 + 2)
    plain = solve(q, W; method = DirectSolve(T; merged = true,
                                             refinementSteps = 0))
    @test plain.products == 3 && plain.iterations == 0
    # The core's rank with a wall's span: the span's columns beside the
    # groups'. (A graded diagonal: under a flat one the least eigenvector
    # is in the columns' span.)
    for equalities in (0, 2)
        start = mergedProgram(rng, T, 36; decades = 2, stiffness = 1e4,
                              negative = 1, equalities)
        least = first(heldReference(start).values)
        host = Quadratic{T}(36; b = start.b,
                            D = Diagonal(real(T).(big.(start.D.diag) .+
                                                  (big(1e-6) - least))),
                            lowRank = start.lowRank,
                            completeSquares = false)
        ref = heldReference(host)
        wall = T.(ref.vectors[:, 1:1])
        columns = [reduce(hcat, [Array(g.U) for g in host.lowRank]) wall]
        result = solve(B.to(host); method = merged, wall = B.to(wall))
        @test result.details.merged.span == 1
        @test result.coreRank == rank(columns)
    end
    # A part of A that is not finite is refused, as by the bordered
    # systems, from the factored form and from the dense solve.
    for spoil in notFinite(), n in (40, 12)
        host = mergedProgram(Xoshiro(3), T, n; equalities = 2)
        spoil(host)
        @test_throws ArgumentError solve(B.to(host); method = bordered)
        @test_throws ArgumentError solve(B.to(host); method = merged)
        @test_throws ArgumentError definiteCheck(
            B.to(host); method = InertiaCount(T; merged = true))
    end
end

DEBUGGING &&
@testset "the merged solve: columns of another element type" begin
    # Columns that the merged solve does not take go to the bordered
    # systems, in the type that those solve in: complex ones of a real
    # quadratic, and those of a wider precision. A narrower precision's are
    # its own, in the quadratic's type.
    T = Float64
    rng = Xoshiro(20261232)
    merged, bordered = DirectSolve(T; merged = true), DirectSolve(T)
    q = mergedProgram(rng, T, 30)
    ref = heldReference(q)
    for W in (rnd(rng, ComplexF64, 30, 2), Twice64.(rnd(rng, T, 30, 2)))
        fields = solve(q, W; method = merged)
        @test !haskey(fields.details, :merged)
        @test eltype(fields.x) === eltype(W)
        @test fields.x == solve(q, W; method = bordered).x
    end
    W = rnd(rng, Float32, 30, 2)
    fields = solve(q, W; method = merged)
    @test haskey(fields.details, :merged) && eltype(fields.x) === T
    @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 16
end

DEBUGGING &&
@testset "the merged solve: rule parts, the count, the status and the \
          certificates ($(B.name), $T)" for B in BACKENDS,
                                            T in machineTypes(B)
    merged = DirectSolve(T; merged = true)
    # A core with a null direction (a column without a core): the count is
    # that of the quadratic, and the status follows it.
    for kind in (:operator, :ports), shift in (0.0, 6.0)
        rng = Xoshiro(13)
        host = ruleQuadratic(rng, T; kind, shift, extra = sizes ->
            [LowRank(rnd(rng, T, sum(sizes), 2), rnd(rng, T, 2),
                     T[0 0; 0 2])])
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test haskey(result.details, :merged)
        @test result.negativeCount == exactCount(ref)
        @test result.status === exactStatus(ref, 0)
    end
    # The status's window, held to equalities too: an eigenvalue within it
    # is :singular, whatever its sign, and leaves no count; one a million
    # windows from it is not, and the count is the exact one.
    for kind in (:operator, :ports),
        (least, status) in ((1e-16, :singular), (-1e-15, :singular),
                            (1e-6, :converged), (-1e-6, :notConcave)),
        equalities in (0, 2)

        rng = Xoshiro(14)
        extra = sizes -> equalities == 0 ? [] :
            [Quadratics.Equalities(rnd(rng, T, sum(sizes), equalities),
                                   rnd(rng, T, equalities))]
        host = ruleQuadraticAt(rng, T, least; kind, extra)
        ref = heldReference(host)
        result = solve(B.to(host); method = merged)
        @test haskey(result.details, :merged)
        @test result.status === status
        @test result.negativeCount ===
              (status === :singular ? nothing : exactCount(ref))
        # Without the status's counts there is none, and no window.
        quiet = solve(B.to(host); method = DirectSolve(T; merged = true,
                                                       statusCounts = false))
        @test quiet.status === :converged && quiet.negativeCount === nothing
    end
    # A rule block whose iterations are starved shows in the result's
    # factorization error, as in the bordered systems'.
    rng = Xoshiro(15)
    host = ruleQuadratic(rng, T; kind = :operator, m = 20,
                         factorization = false, preconditioner = :identity)
    short = (; ruleIterations = 1, ruleRefinementSteps = 1)
    starved = solve(B.to(host); method = DirectSolve(T; merged = true,
                                                     short...))
    @test haskey(starved.details, :merged)
    @test starved.status === :maxIterations
    @test starved.factorizationError > DirectSolve(T).ruleTolerance
    full = solve(B.to(ruleQuadratic(rng, T; kind = :operator, shift = 6.0));
                 method = merged)
    @test full.factorizationError <= 64 * eps(real(T))
end

DEBUGGING &&
@testset "the merged solve: after a decline beside rule parts" begin
    # An element type that the merged solve declines: equalities beside
    # rule parts go on to the bordered systems, which hold them; a wall's
    # span beside rule parts is refused, by name and with the reason.
    T = Twice64
    merged = DirectSolve(T; merged = true)
    for shape in RULE_SHAPES, shift in (0.0, 6.0)
        rng = Xoshiro(53)
        held = ruleQuadratic(rng, T; shape..., shift, extra = sizes ->
            [Quadratics.Equalities(rnd(rng, T, sum(sizes), 2),
                                   rnd(rng, T, 2))])
        ref = heldReference(held)
        result = solve(held; method = merged)
        @test !haskey(result.details, :merged)
        condition = Float64(maximum(abs, ref.values) /
                            minimum(abs, ref.values))
        @test mergedError(result.x, onS(ref), T) <= 64 * condition
        @test result.negativeCount == exactCount(ref)
        @test result.equalityError <=
              tolerance(T) * Float64(norm(ref.F) * norm(onS(ref)))
        W = rnd(rng, T, held.n, 2)
        fields = solve(held, W; method = merged)
        @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 64 * condition
        wall = T.(ref.vectors[:, 1:1])
        refusal = try
            solve(held; method = merged, wall)
        catch err
            err
        end
        @test refusal isa ArgumentError &&
              occursin("Twice64", sprint(showerror, refusal))
    end
end
