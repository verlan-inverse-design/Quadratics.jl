# The least eigenvalue by merged points (src/solve/merged/eigen.jl;
# developer notes §6, "The least eigenvalue by merged points"):
# `DirectEigen(T; merged = true)` and its enclosure, against references in
# BigFloat from the quadratic's stored parts (`heldReference`), or where
# those cost too much DirectEigen by the bordered systems in twice the
# precision; and beside the bordered systems, which take what it declines.
using Quadratics: EigenResult, Equalities, SolveSetup, solve!,
    wallDirection

# A program of the search's subject: a diagonal spread over `decades`
# decades, three groups of two columns with cores between 1 and
# `stiffness`, the first `negative` groups' of the other sign, and
# `equalities` equality columns.
function eigenProgram(rng, T, n; decades = 0, stiffness = 1e4, negative = 1,
                      equalities = 0)
    groups = LowRank[LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                             Matrix{T}(Diagonal(
                                 g <= negative ? .-(2 .+ rand(rng, 2)) :
                                 stiffness .^ rand(rng, 2)))) for g in 1:3]
    equalities > 0 && push!(groups, Equalities(rnd(rng, T, n, equalities),
                                               rnd(rng, T, equalities)))
    d = real(T).(10.0 .^ (-decades .* rand(rng, n)))
    return Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                        lowRank = groups, completeSquares = false)
end

# q with its diagonal shifted so that its least eigenvalue goes from λ to
# `least`, to the rounding of the entries.
shifted(q::Quadratic{T}, λ, least) where {T} = Quadratic{T}(
    q.n; b = q.b, D = Diagonal(real(T).(big.(q.D.diag) .+ least .- λ)),
    lowRank = q.lowRank, completeSquares = false)
function eigenProgramAt(rng, T, n, least; options...)
    q = eigenProgram(rng, T, n; options...)
    return shifted(q, first(heldReference(q).values), least)
end

# What a search on merged points must say of q (`host` on a device or not)
# beside the reference `ref`: it took the check; its bracket holds the
# least eigenvalue as stored, at DirectEigen's resolution, and λ is within
# it; the count of negative eigenvalues; and a unit vector on the device
# whose residual against the dense A on S's directions is small.
function searchChecks(q, host, B; ref = heldReference(host), options...)
    T = eltype(host)
    method = DirectEigen(T; merged = true)
    result = definiteCheck(q; method, options...)
    λ, dMax = first(ref.values), maximum(abs, host.D.diag)
    lo, hi = result.bracket
    @test haskey(result.details, :merged)
    @test result.status === :converged
    @test big(lo) <= λ <= big(hi)
    width = method.tolerance * max(abs(lo), abs(hi), dMax)
    @test hi - lo <= width && result.details.merged.resolved
    @test within(result.λ, λ; rtol = 0, atol = width)
    @test result.negativeCount == count(<(0), ref.values)
    @test B.name == "CPU" || result.w isa B.array
    w = big.(Array(result.w))
    @test within(norm(w), 1; rtol = 0, atol = 16ε(T))
    e = ref.A * w .- λ .* w
    @test norm(ref.Z' * e) <= tolerance(T) * opnorm(ref.A, 1)
    @test result.residual <= tolerance(T)
    isempty(ref.F) ||
        @test norm(ref.F' * w) <= tolerance(T) * norm(ref.F)
    return result
end

@testset "the least eigenvalue by merged points ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(41)
    for equalities in (0, 2), least in (1e-2, 1e-8, -1e-2, -1e-8)
        host = eigenProgramAt(rng, T, 40, least; equalities)
        result = searchChecks(B.to(host), host, B)
        # (A few points, where the bisection takes some fifty counts; no
        # count left open.)
        @test result.iterations <= 40
        @test result.details.merged.open == 0
        @test result.reformations == result.details.merged.eliminations +
                                     result.details.merged.denseCounts
    end
    # Inside the diagonal's spectrum, every core positive; and stiffer.
    for (decades, stiffness) in ((6, 1e4), (1, 1e8))
        host = eigenProgram(rng, T, 40; decades, stiffness, negative = 0)
        searchChecks(B.to(host), host, B)
    end
end

@testset "the least eigenvalue by merged points in single precision \
          ($(B.name), $T)" for B in BACKENDS, T in singleTypes(B)
    rng = Xoshiro(43)
    for equalities in (0, 2), least in (1e-2, -1e-4)
        host = eigenProgramAt(rng, T, 40, least; equalities)
        searchChecks(B.to(host), host, B)
    end
end

@testset "the merged points' other forms ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng, RealT = Xoshiro(47), real(T)
    # The wall's span named: the least eigenvector, alone and with another.
    host = eigenProgramAt(rng, T, 40, 1e-6)
    ref = heldReference(host)
    for columns in (1:1, 1:2)
        searchChecks(B.to(host), host, B; ref,
                     wall = B.to(T.(ref.vectors[:, columns])))
    end
    # Blocks that nothing joins, and fewer rows than columns.
    apart = Quadratic{T}(40; D = Diagonal(RealT.(1 .+ rand(rng, 40))),
                         lowRank = [LowRank(rnd(rng, T, 20, 2), zeros(T, 2),
                                            RealT[-0.01 0; 0 2];
                                            support = [k]) for k in 1:2],
                         blockSizes = [20, 20])
    searchChecks(B.to(apart), apart, B)
    few = Quadratic{T}(6; D = Diagonal(RealT.(1 .+ rand(rng, 6))),
                       lowRank = [LowRank(rnd(rng, T, 6, 4), zeros(T, 4),
                                          Matrix{T}(Diagonal(
                                              RealT[-0.1, 1, 2, 3])))
                                  for _ in 1:2])
    searchChecks(B.to(few), few, B)
    # No positive entry in the diagonal, where the merged solve has no
    # point at zero.
    below = eigenProgram(rng, T, 40)
    below = shifted(below, maximum(below.D.diag), -1)
    searchChecks(B.to(below), below, B)
    # Couplings, up to the rows of the dense solve in the wide type.
    for shift in (0.0, 8.0)
        coupled = coupledQuadratic(rng, T, shift)
        λ = first(heldReference(coupled).values)
        q = B.to(coupled)
        result = definiteCheck(q; method = DirectEigen(T; merged = true))
        @test haskey(result.details, :merged)
        @test big(result.bracket[1]) <= λ <= big(result.bracket[2])
        @test result.status === :converged && result.residual <= tolerance(T)
    end
end

# Beyond the dense solve's rows, where a point's certificate alone leaves
# the counts near the eigenvalue open, and the count by the diagonal first
# decides them.
@testset "the merged points at more rows ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng, n = Xoshiro(53), 300
    @test n > Quadratics._DENSE_ROWS
    wide = Quadratics.extendedType(T)
    reference(q) = definiteCheck(
        Quadratic{wide}(q); method = DirectEigen(wide; merged = false)).λ
    for equalities in (0, 2), least in (1e-2, -1e-8)
        start = eigenProgram(rng, T, n; equalities)
        host = shifted(start, big(reference(start)), least)
        λ = big(reference(host))
        q, dMax = B.to(host), maximum(abs, host.D.diag)
        method = DirectEigen(T; merged = true)
        result = definiteCheck(q; method)
        taken, (lo, hi) = result.details.merged, result.bracket
        @test lo <= λ <= hi
        @test hi - lo <= method.tolerance * max(abs(lo), abs(hi), dMax)
        @test taken.eliminations > 0
        @test taken.open == taken.denseCounts == 0
        @test result.residual <= tolerance(T)
        @test result.negativeCount == (least < 0 ? 1 : 0)
    end
end

@testset "the count by the diagonal first ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(59)
    for equalities in (0, 2), stiffness in (1.0, 1e8)
        host = eigenProgram(rng, T, 40; equalities, decades = 1, stiffness)
        values = heldReference(host).values
        stacked = Quadratics._stackedColumns(B.to(host))
        # Beside the least eigenvalues, at entries of the diagonal, at zero.
        for σ in [Float64.(values[1:6]) .* (1 - 1e-13);
                  Float64.(values[1:6]) .* (1 + 1e-13);
                  host.D.diag[1:3]; 0.0]
            count_ = Quadratics._eliminatedCount(stacked, σ)
            @test count_.low == count_.high == count(<(σ), values)
        end
    end
end

# Whether the merged points decline q: their check gives nothing, for the
# bordered systems to take it, and leaves the generator of the start as it
# was.
function declined(q; plan = nothing)
    rng = Xoshiro(5)
    given = Quadratics._mergedCheckFirst(
        DirectEigen(eltype(q); merged = true), q, nothing, plan, nothing,
        rng, "definiteCheck")
    return given === nothing && rng == Xoshiro(5)
end

# Whether the option left the check to the bordered systems, with their
# result to the bit.
function leftToBordered(q; o...)
    T = eltype(q)
    check(merged) = definiteCheck(q; method = DirectEigen(T; merged),
                                  rng = Xoshiro(5), o...)
    by, other = check(true), check(false)
    return !haskey(by.details, :merged) &&
           all(name -> sameStructure(getfield(by, name),
                                     getfield(other, name)),
               fieldnames(EigenResult))
end

# (Each reason is asked of the merged check itself, `declined`, which runs
# no bordered system; the result to the bit is compared once, where the
# points decline last, after counts: what runs after a decline is one path,
# and test_solve.jl compares it beside rule parts.)
@testset "what the merged points do not take ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng, RealT = Xoshiro(61), real(T)
    @test declined(B.to(ruleQuadratic(
        rng, T; first(RULE_SHAPES)..., shift = 6.0)))
    q = B.to(eigenProgram(rng, T, 24; decades = 2))
    @test !declined(q) && !leftToBordered(q)
    B.name == "CPU" && @test declined(Quadratic{Twice64}(
        eigenProgram(rng, Float64, 24; decades = 2)))
    # A diagonal alone, columns alone, and A = 0 held to an equality.
    d = Diagonal(RealT.(1 .+ rand(rng, 12)))
    @test declined(B.to(Quadratic{T}(12; D = d)))
    columns = LowRank(rnd(rng, T, 12, 2), Matrix{T}(I, 2, 2))
    @test declined(B.to(Quadratic{T}(12; lowRank = columns)))
    @test declined(B.to(Quadratic{T}(
        12; b = rnd(rng, T, 12),
        lowRank = Equalities(rnd(rng, T, 12, 1), rnd(rng, T, 1)))))
    # A block plan's chunks; and more coupled rows than the dense solve's,
    # which the points decline once a count has stayed open below the
    # spectrum.
    blocks = B.to(Quadratic{T}(
        24; D = Diagonal(RealT.(1 .+ rand(rng, 24))),
        lowRank = [LowRank(rnd(rng, T, 12, 2), Matrix{T}(I, 2, 2);
                           support = [k]) for k in 1:2],
        blockSizes = [12, 12]))
    @test declined(blocks; plan = blockPlan(blocks; path = :blocks))
    m = Quadratics._DENSE_ROWS ÷ 2 + 2
    coupled = B.to(Quadratic{T}(
        2m; D = Diagonal(RealT.(1 .+ rand(rng, 2m))),
        couplings = PointwiseCoupling(1, 2, rnd(rng, T, m) ./ 8),
        lowRank = LowRank(rnd(rng, T, m, 1), Matrix{T}(2I, 1, 1);
                          support = [1]),
        blockSizes = [m, m]))
    @test declined(coupled) && leftToBordered(coupled)
    # Equalities over parts that would be apart without them, beyond a size
    # (`_heldApart`): a point's making declines them at every shift, so the
    # check is the bordered systems' before a count of the whole is taken,
    # and to the bit. Fewer such blocks are the merged points'.
    many, few = B.to(tiedBlocks(rng, T, 128)), B.to(tiedBlocks(rng, T, 32))
    @test declined(many) && leftToBordered(many) && !declined(few)
    points = Quadratics._eigenPoints(
        Quadratics._workingQuadratic(many), DirectEigen(T; merged = true),
        nothing, nothing)
    @test Quadratics._mergedSearch(DirectEigen(T; merged = true), points,
                                   Xoshiro(1)) === nothing
    @test points.made == points.eliminations == points.denseCounts == 0
    @test last.(points.declined) == [:parts]
    # Equalities that leave no direction are refused, as without it.
    none = B.to(Quadratic{T}(3; D = Diagonal(RealT[1, 2, 3]),
                             lowRank = Equalities(rnd(rng, T, 3, 3),
                                                  zeros(T, 3))))
    for merged in (false, true)
        @test_throws ArgumentError definiteCheck(
            none; method = DirectEigen(T; merged))
    end
end

@testset "the merged points' option" begin
    plain = Quadratics._withoutMerged(
        DirectEigen(; merged = true, tolerance = 1e-9))
    @test !plain.merged && plain.tolerance == 1e-9
    # The search's limits are options, which the method's copy keeps.
    @test_throws ArgumentError DirectEigen(; raisedRows = -1)
    @test_throws ArgumentError DirectEigen(; openReach = -1)
    @test_throws ArgumentError DirectEigen(; clusterColumns = 0)
    limits = Quadratics._withoutMerged(DirectEigen(
        ; merged = true, raisedRows = 7, openReach = 3, clusterColumns = 2))
    @test (limits.raisedRows, limits.openReach, limits.clusterColumns) ==
          (7, 3.0, 2)
    # A search whose points raise a row: with no row allowed those shifts
    # have no point (the check is the bordered systems' where that leaves
    # no certified count), and the bracket holds the eigenvalue either way.
    # The reach that a search reports is its option's multiple.
    q = eigenProgramAt(Xoshiro(7), Float64, 60, 1e-2; decades = 2,
                       negative = 0)
    λ = first(heldReference(q).values)
    searched(; limits...) = definiteCheck(
        q; method = DirectEigen(; merged = true, limits...))
    taken = searched()
    @test taken.details.merged.raised >= 1
    none = searched(; raisedRows = 0)
    @test !haskey(none.details, :merged) ||
          (none.details.merged.raised == 0 &&
           !isempty(none.details.merged.declined))
    @test big(none.bracket[1]) <= λ <= big(none.bracket[2])
    @test searched(; openReach = 5).details.merged.reach ==
          2 * taken.details.merged.reach > 0
end

# Into a caller's vector, and at a Lagrangian's slot with the wall
# direction written, with a setup kept and the span named.
@testset "the merged points' vector and a slot ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng, method = Xoshiro(67), DirectEigen(T; merged = true)
    q = B.to(eigenProgram(rng, T, 40; equalities = 1))
    w = B.to(zeros(T, 40))
    into, check = definiteCheck!(w, q; method), definiteCheck(q; method)
    @test into.w === w && into.bracket == check.bracket
    @test isequal(Array(w), Array(check.w))
    for equalities in (0, 2)
        L, v = wallLagrangian(rng, T, B.to; equalities, sign = -1)
        slot = L.evalSlots[1]
        ref = heldReference(slot.quadratic)
        for wall in (nothing, B.to(v))
            # (A setup for each: on a device a factor kept without a span is
            # refused by the merged solve's parts beside one, on the host.)
            setup = SolveSetup()
            solve!(L, 1; method = DirectSolve(T; merged = true), setup, wall)
            result = definiteCheck!(L, 1; method, setup, wall)
            @test haskey(result.details, :merged)
            @test big(result.bracket[1]) <= first(ref.values) <=
                  big(result.bracket[2])
            @test slot.definiteness === :violated
            @test wallDirection(L, 1) === result.w === slot.wall
            @test abs(dot(ref.vectors[:, 1], Array(result.w))) >= 1 - 1e-6
        end
    end
end

@testset "the enclosure below the working precision ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng, RealT = Xoshiro(71), real(T)
    for equalities in (0, 2), least in (1e-2, 1e-8, -1e-8)
        host = eigenProgramAt(rng, T, 40, least; equalities)
        q, λ = B.to(host), first(heldReference(host).values)
        result = definiteCheck(q; method = DirectEigen(T; merged = true))
        # From the search's margin, and with none known.
        for one in (result.details.merged.one, nothing)
            e = Quadratics._enclosure(q, result.w; one)
            @test e.status === :enclosed && e.columns == 1
            @test e.lo <= λ <= e.hi
            @test e.hi - e.lo <= 1e-3 * ε(T)
        end
    end
    # A double eigenvalue, two copies of one block, by a block of two.
    d, U = RealT.(1 .+ rand(rng, 20)), rnd(rng, T, 20, 2)
    host = Quadratic{T}(40; D = Diagonal([d; d]),
                        lowRank = [LowRank(U, zeros(T, 2),
                                           RealT[-0.01 0; 0 2];
                                           support = [k]) for k in 1:2],
                        blockSizes = [20, 20])
    q, λ = B.to(host), first(heldReference(host).values)
    w = definiteCheck(q; method = DirectEigen(T; merged = true)).w
    e = Quadratics._enclosure(q, w)
    @test e.status === :enclosed && e.columns == 2
    @test e.lo <= λ <= e.hi
    # With one column allowed for a cluster no block is taken: the upper
    # end alone.
    single = Quadratics._enclosure(q, w; method = DirectEigen(
        T; merged = true, clusterColumns = 1))
    @test single.status === :open && λ <= single.hi
    # No margin is searched for beside rule parts: the upper end alone, with
    # an allowance of the wide type's rounding at the norm's bound (the dense
    # rule's products are had in it).
    host = ruleQuadratic(rng, T; first(RULE_SHAPES)..., shift = 6.0)
    w = definiteCheck(host; method = DirectEigen(T)).w
    above = Quadratics._enclosure(B.to(host), B.to(w))
    @test above.status === :open
    @test above.allowance >= 8 * (host.n + 10) *
                             eps(real(extendedType(T))) * normBound(host)
    @test first(heldReference(host).values) <= above.hi
end
