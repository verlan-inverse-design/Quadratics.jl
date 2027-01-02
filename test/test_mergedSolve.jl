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

# A quadratic of five blocks in four sets that nothing joins: a group and
# an equality on the first block, a group on the third, one on the fourth
# and fifth, and the second block with its diagonal alone; the diagonal in
# two parts with centres, the second on blocks 1, 3 and 4. Each part's
# quadratic needs its rows of b, its centres and its groups.
function splitProgram(rng, T)
    RealT = real(T)
    sizes = [6, 5, 7, 4, 6]
    n = sum(sizes)
    group(rows, blocks) =
        LowRank(rnd(rng, T, rows, 2), rnd(rng, T, 2),
                Matrix{T}(Diagonal(RealT.(1e6 .^ rand(rng, 2))));
                support = blocks)
    return Quadratic{T}(n; b = rnd(rng, T, n),
                        D = [OffsetDiagonal(RealT.(1 .+ rand(rng, n)),
                                            rnd(rng, T, n)),
                             OffsetDiagonal(RealT.(rand(rng, n)),
                                            rnd(rng, T, n);
                                            support = [1, 3, 4])],
                        lowRank = [group(6, [1]), group(7, [3]),
                                   group(10, [4, 5]),
                                   Quadratics.Equalities(rnd(rng, T, 6, 1),
                                                         rnd(rng, T, 1);
                                                         support = [1])],
                        blockSizes = sizes)
end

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

# A quadratic of n rows that the dense point takes before anything else,
# as many stored columns as rows: A = D + UCUᴴ with U's columns
# orthonormal, the core's entries spread geometrically over `spread` (the
# first `negative` of them of the other sign) and a diagonal of 10⁻⁸, so
# that A's condition number is a few times `spread`.
function conditionedProgram(rng, T, n, spread; negative = 0)
    RealT = real(T)
    U = Matrix(qr(rnd(rng, T, n, n)).Q)
    c = RealT.(spread .^ range(0, 1; length = n))
    c[1:negative] .*= -1
    return Quadratic{T}(n; b = rnd(rng, T, n),
                        D = Diagonal(fill(RealT(1e-8), n)),
                        lowRank = LowRank(U, rnd(rng, T, n),
                                          Matrix{T}(Diagonal(c))),
                        completeSquares = false)
end

# A program of the merged solve's with one entry of a flat diagonal far
# below what the stiff columns hold its row by: with the guard turned off
# (`amplification = Inf`) the terms of its solution cancel there by 10^13.
function unguardedProgram(T)
    start = mergedProgram(Xoshiro(41), T, 40; decades = 0, stiffness = 1e10)
    d = Array(start.D.diag)
    d[7] = real(T)(1e-13)
    return Quadratic{T}(40; b = start.b, D = Diagonal(d),
                        lowRank = start.lowRank, completeSquares = false)
end

# What a merged solve says of a solution that its residual shows to be
# lost (`unguardedProgram` with the guard off; `host` on a device or not):
# without rounds the status is :unsettled; with the method's one the
# rounds go on while they contract, to the working precision.
function unsettledChecks(q, host, T)
    x = onS(heldReference(host))
    loose = solve(q; method = DirectSolve(T; merged = true,
                                          amplification = Inf,
                                          refinementSteps = 0))
    @test loose.status === :unsettled
    @test loose.residual > 16ε(T) && loose.iterations == 0
    settled = solve(q; method = DirectSolve(T; merged = true,
                                            amplification = Inf))
    @test settled.status === :converged
    @test settled.residual <= 16ε(T) && settled.iterations > 2
    @test mergedError(settled.x, x, T) <= 16
end

# subSetSum-playground's graded subset sum with an auxiliary block
# (experiments/bitIdentity.jl, `gradedLagrangian` at κ = 1 with multipliers
# of the order 1e-6): forty integers up to 2^40 as one column, a diagonal
# 1e-31 of its square beside it, and an entrywise-coupled copy of the
# block. A is definite, its least eigenvalue 6e-32 of its largest entry.
# `bits`, `scale`: the integers' and the multipliers' order (that harness's
# κ = bits/40).
function gradedAuxiliary(T; bits = 40, scale = 1e-6)
    rng = Xoshiro(11)
    n = 40
    s = Float64.(rand(rng, 1:2^bits, n))
    λ = scale .* (0.5 .+ rand(rng, n))
    objective = Quadratic{T}(n; lowRank = LowRank(s, -(floor(sum(s) / 2) + 1)))
    constraints = Quadratic{T}(n; b = λ ./ 2, D = Diagonal(λ))
    μ = scale .* (0.5 .+ rand(rng, n))
    ξ = 0.9 .* sqrt.(λ .* μ) .* sign.(randn(rng, n))
    coupling = Quadratic{T}(2n; D = Diagonal(vcat(zeros(n), μ)),
                            couplings = PointwiseCoupling(1, 2, ξ),
                            blockSizes = [n, n])
    return weightedSum([1, 1, 1], [place(objective, [1]),
                                   place(constraints, [1]), coupling])
end

# Rows that equalities tie (the "chain" of subSetSum-playground's
# experiments/heldIdentity.jl, which `Xoshiro(6)` draws at the defaults): K
# blocks of three rows, a group of rank one on each and one of rank two on
# the first two, and the blocks' first rows tied in a chain by K − 1
# equalities, each row equal to the next, which leave those K rows one
# direction. `entry`: the diagonal's entry at the first row of the fifth
# block (nothing: as drawn, in [2, 3] as all the others); `stiff`: the
# weight of one more core, on the tied direction; `offsets`: whether the
# equalities have them.
function tiedProgram(rng, T; K = 12, entry = nothing, stiff = nothing,
                     offsets = false)
    RealT = real(T)
    n = 3K
    groups = LowRank[LowRank(rnd(rng, T, 3, 1), rnd(rng, T, 1),
                             RealT[1//2;;]; support = [k]) for k in 1:K]
    push!(groups, LowRank(rnd(rng, T, 6, 2), rnd(rng, T, 2),
                          RealT[1 1//4; 1//4 1]; support = [1, 2]))
    if stiff !== nothing
        u = zeros(T, n, 1)
        u[1:3:n] .= 1
        push!(groups, LowRank(u, rnd(rng, T, 1), RealT[stiff;;]))
    end
    for e in 1:K-1
        push!(groups, Quadratics.Equalities(
            T[1, 0, 0, -1, 0, 0], offsets ? rnd(rng, T, 1)[1] : zero(T);
            support = [e, e + 1]))
    end
    d = RealT.(2 .+ rand(rng, n))
    entry === nothing || (d[13] = entry)
    return Quadratic{T}(n; blockSizes = fill(3, K), D = d,
                        b = rnd(rng, T, n), lowRank = groups)
end

# A row that an equality pins (that file's "threeBlocks, no couplings",
# which `Xoshiro(2)` draws at the defaults): nine rows in blocks of three,
# two and four, a diagonal in [2, 3] with the entry `entry` at the second
# row, two factor groups, and four equalities, the last of them the
# column (η, 1, η) on the first block, which holds the second row alone
# for η = 0 and through a lever's arm otherwise.
function pinnedProgram(rng, T; entry = -30, η = 0, offsets = true)
    RealT = real(T)
    sizes, n = [3, 2, 4], 9
    d = RealT.(2 .+ rand(rng, n))
    d[2] = entry
    soft = [LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                    RealT[1 1//5; 1//5 1//2]),
            LowRank(rnd(rng, T, 2), T(3 // 10); support = [2])]
    offset(k) = offsets ? rnd(rng, T, k) : zeros(T, k)
    held = [Quadratics.Equalities(rnd(rng, T, 5, 2), offset(2);
                                  support = [1, 2]),
            Quadratics.Equalities(rnd(rng, T, n, 1), offset(1)),
            Quadratics.Equalities(T[η, 1, η], only(offset(1));
                                  support = [1])]
    return Quadratic{T}(n; c = randn(rng), b = rnd(rng, T, n), D = d,
                        blockSizes = sizes, lowRank = [soft; held])
end

# What a merged solve of a quadratic with rows that equalities hold must
# return (`host` on a device or not, by the method's rounds or without):
# the status and the count of the reference, the solution to 16ε with a
# round and to 64ε without, as many rows raised and Gram matrices taken as
# named, and the cores' part of every row's amplification within the
# bound. Returns what the point took.
function heldRowsChecks(q, host, T, method; raised, grams)
    ref = heldReference(host)
    result = solve(q; method)
    taken = result.details.merged
    @test result.status === :converged
    @test result.negativeCount == exactCount(ref)
    @test (taken.raised, taken.grams) == (raised, grams)
    @test taken.left <= method.amplification
    @test mergedError(result.x, onS(ref), T) <=
          (method.refinementSteps > 0 ? 16 : 64)
    return taken
end

# A drawn quadratic held to equalities, a mix of what `tiedProgram` and
# `pinnedProgram` have one of at a time: three to twelve blocks of two to
# four rows, a group of rank one on each and one of rank two on the first
# two, a diagonal in [2, 3] or spread over three to fourteen decades, and,
# each by its own draw: a chain that ties the first rows of the first
# blocks (weighted or not), one of its entries 1e-10 to 1e10, a stiff core
# on the tied direction, a pin of a tied row; on any block a pin of its
# second row or a column a lever's arm of 1e-3 to 1e-9 from one, under an
# entry that is not positive, far below or far above the others; a dense
# equality on two blocks; a stiff column on a lever's arm of 1e-4; and
# offsets for all the equalities or for none.
function heldDraw(rng, T)
    RealT = real(T)
    K, nb = rand(rng, 3:12), rand(rng, 2:4)
    n = K * nb
    decades = rand(rng, (0, 0, 3, 8, 14))
    d = (2 .+ rand(rng, n)) .* 10.0 .^ (decades .* (rand(rng, n) .- 0.5))
    groups = LowRank[LowRank(rnd(rng, T, nb, 1), rnd(rng, T, 1),
                             RealT[1//2;;]; support = [k]) for k in 1:K]
    push!(groups, LowRank(rnd(rng, T, 2nb, 2), rnd(rng, T, 2),
                          RealT[1 1//4; 1//4 1]; support = [1, 2]))
    offsets = rand(rng, Bool)
    φ() = offsets ? rnd(rng, T, 1)[1] : zero(T)
    held(column, blocks) =
        push!(groups, Quadratics.Equalities(column, φ(); support = blocks))
    stiff(u, weight) =
        push!(groups, LowRank(reshape(u, n, 1), rnd(rng, T, 1),
                              RealT[weight;;]))
    at(e, j = 1) = (e - 1) * nb + j
    if rand(rng) < 0.7
        tied = rand(rng, 2:K)
        weighted = rand(rng) < 0.3
        for e in 1:tied-1
            column = zeros(T, 2nb)
            column[1] = 1
            column[nb + 1] = weighted ? -(1 + rand(rng)) : -1
            held(column, [e, e + 1])
        end
        if rand(rng) < 0.4
            entry = rand(rng, (1e-10, 1e-6, 1e6, 1e10))
            d[at(rand(rng, 1:tied))] = entry
        end
        if rand(rng) < 0.3
            u = zeros(T, n)
            u[1:nb:at(tied)] .= 1
            stiff(u, rand(rng, (1e6, 1e12, -1e8)))
        end
        if rand(rng) < 0.15
            column, offset = zeros(T, nb), φ()
            column[1] = 1
            push!(groups, Quadratics.Equalities(
                column, offset; support = [rand(rng, 1:tied)]))
        end
    end
    for e in 1:K
        rand(rng) < 0.25 || continue
        column = fill(T(rand(rng, (0.0, 0.0, 1e-3, 1e-6, 1e-9))), nb)
        column[2] = 1
        held(column, [e])
        rand(rng) < 0.6 || continue
        d[at(e, 2)] = rand(rng, (-30.0, 1e-10, 1e10, 2.5))
    end
    if rand(rng) < 0.4
        e = rand(rng, 1:K-1)
        held(rnd(rng, T, 2nb, 1)[:, 1], [e, e + 1])
    end
    if rand(rng) < 0.2
        u = RealT(1e-4) .* rnd(rng, T, n)
        u[rand(rng, 1:n)] = 1
        stiff(u, 1e12)
    end
    return Quadratic{T}(n; blockSizes = fill(nb, K), D = RealT.(d),
                        b = rnd(rng, T, n), lowRank = groups)
end

# The seeds of `heldDraw` that the batteries take: in Float64 and in
# ComplexF64 each draws a quadratic with no eigenvalue on S's directions
# within 1e-10 of zero on the diagonal's scale, far outside a status's
# window. (Before the equalities' hold was read apart, the first six came
# back wrong and :converged in Float64, by 5e4 to 1e18ε, and the next five
# in ComplexF64, by 1e15 to 1e23ε.)
const HELD_SEEDS = (55, 82, 97, 148, 188, 335, 67, 131, 208, 219, 381, 2,
                    5, 21)

# The seeds of `heldDraw` whose solve without rounds the batteries take
# too: in Float64 and in ComplexF64 each draws a quadratic with a row
# raised. (Before the raised rows' way back was taken on the multipliers
# in the wide type, those solves were off by 2e2 to 2e9ε in Float64, and
# the first three by 2e2 to 2e6ε in ComplexF64.)
const UNREFINED_SEEDS = (257, 264, 102, 111, 75, 2, 31, 61)

# What a merged solve of such a quadratic must return, at the method's
# defaults or with `refinementSteps` (`host` on a device or not): the
# reference's status and count, its own solve, and the solution to 16ε.
function heldDrawChecks(q, host, T; options...)
    ref = heldReference(host)
    result = solve(q; method = DirectSolve(T; merged = true, options...))
    @test haskey(result.details, :merged)
    @test result.status === exactStatus(ref, 0)
    @test result.negativeCount == exactCount(ref)
    @test mergedError(result.x, onS(ref), T) <= 16
end

# A refinement's correction beside a wall through a merged setup (a
# slot's, of fields that a recombination left stale: `_refineFields!`),
# for the wall's span of the reference's least eigenvector: the setup's
# answer to the errors of such fields, which are formed in the working
# precision, is off the span (the complement's part alone), so that the
# fields' part along the wall, which a solve leaves right to a rounding,
# stays as right as it was.
function correctionChecks(host, ref, B, T, rng)
    RealT = real(T)
    merged = DirectSolve(T; merged = true)
    v = ref.vectors[:, 1]
    wall = T.(ref.vectors[:, 1:1])
    setup = Quadratics._mergedSetup(merged, B.to(host); wall = B.to(wall))
    @test setup isa Quadratics._MergedSetup
    W = rnd(rng, T, host.n, 2)
    exact = fieldsOnS(ref, W)
    C = rnd(rng, T, 2, 2) + 3I
    stale = (T.(exact) * C) / C
    E = similar(B.to(W))
    Quadratics._solveErrors!(E, B.to(host), B.to(stale), B.to(W))
    Δ = similar(E)
    Quadratics._mergedColumns!(Δ, setup, merged, E, Workspace();
                               correction = true)
    Δ = Array(Δ)
    @test all(isfinite, Δ)
    @test norm(wall' * Δ) <= 64 * eps(RealT) * norm(Δ)
    along(Y)::Float64 = Float64(maximum(
        abs(dot(v, big.(Y[:, j]) .- exact[:, j])) /
        abs(dot(v, exact[:, j])) for j in 1:2))
    @test along(stale .+ Δ) <= along(stale) + 16 * eps(RealT)
    return nothing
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
    # (A dense system of so few rows is solved by its factorization in the
    # wide type: that solve, and no step of refinement.)
    @test result.details.merged.steps == 0 < result.details.merged.widened
    # Blocks in sets that nothing joins, each solved as a quadratic of its
    # own: the solution of all of them, without rounds too (the rounds,
    # against the whole quadratic, would mend a part's right-hand side).
    host = splitProgram(Xoshiro(20261231), T)
    ref = heldReference(host)
    result = solve(B.to(host); method = merged)
    @test haskey(result.details, :merged)
    @test mergedError(result.x, onS(ref), T) <= 32
    plain = solve(B.to(host); method = DirectSolve(T; merged = true,
                                                   refinementSteps = 0))
    @test mergedError(plain.x, onS(ref), T) <= 256
end

DEBUGGING &&
@testset "the merged solve: the dense point's solves \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(20261231)
    n = 12
    merged = DirectSolve(T; merged = true)
    TW = Quadratics.extendedType(T)
    limit = ε(T) / (Quadratics._DENSE_GROWTH * eps(real(TW)))
    inBig(x) = T <: Complex ? complex(BigFloat(real(x)), BigFloat(imag(x))) :
                              BigFloat(x)
    # Definite and indefinite, far from the limit on the condition number
    # and near it, where the limit is read in the wide type: the solutions
    # of q's own right-hand side and of columns within a rounding or two of
    # the reference. A system of so few rows is solved by its factorization
    # in the wide type, made at the first solve (or where the limit is read
    # in it) and kept: a solve of it a column, and no step of refinement.
    # The same system by refinement, which a larger one takes, gives the
    # same solution to the working precision's rounding: refinement on the
    # definite systems and GMRES on the indefinite ones, a step or more
    # each, and no solve in the wide type.
    for spread in (1e2, limit / 8), negative in (0, 1)
        host = conditionedProgram(rng, T, n, spread; negative)
        ref = heldReference(host)
        W = rnd(rng, T, n, 3)
        result = solve(B.to(host); method = merged)
        fields = solve(B.to(host), B.to(W); method = merged)
        @test result.details.merged.factor === :dense
        @test fields.details.merged.factor === :dense
        @test mergedError(result.x, onS(ref), T) <= 2
        exact = fieldsOnS(ref, W)
        @test all(mergedError(Array(fields.x)[:, j], exact[:, j], T) <= 2
                  for j in 1:3)
        @test result.negativeCount == exactCount(ref) == negative
        point = Quadratics._densePoint(host)
        @test point.system.definite == (negative == 0)
        @test (point.system.wide !== nothing) ==
              (point.done.κ > limit / Quadratics._DENSE_MARGIN)
        X, taken = Quadratics._pointSolve(point, host, W)
        @test taken.steps == 0 && taken.widened == 3
        @test point.system.wide !== nothing
        # A column's solution is the one it has alone.
        @test all(Quadratics._pointSolve(point, host, W[:, j:j])[1] ==
                  X[:, j:j] for j in 1:3)
        v = TW.(rnd(rng, T, n))
        exact = inBig.(point.system.A) \ inBig.(v)
        offBy(z) = Float64(norm(inBig.(z) .- exact) / norm(exact)) / ε(T)
        refined = Quadratics._solveSmall!(point.system, v)
        @test point.system.steps >= 1 && point.system.widened == 6
        @test offBy(refined) <= 1
        @test offBy(Quadratics._luSolution(point.system.wide, v)) <= 1
        # Beside a column that is not finite the others are what they are
        # alone: the package's substitution answers a block that holds
        # such a column by none that is finite, and each is then solved
        # alone.
        beside = copy(W)
        beside[1, 2] = T(NaN)
        Y = first(Quadratics._pointSolve(point, host, beside))
        @test Y[:, [1, 3]] == X[:, [1, 3]]
        @test !any(isfinite, Y[:, 2])
    end
    # A dense system beyond `_DENSE_WIDE` rows: each column by refinement,
    # and no factorization in the wide type.
    wider = Quadratics._DENSE_WIDE + 8
    host = conditionedProgram(rng, T, wider, 1e2)
    W = rnd(rng, T, wider, 3)
    point = Quadratics._densePoint(host)
    X, taken = Quadratics._pointSolve(point, host, W)
    @test taken.widened == 0 && taken.steps >= 3
    @test point.system.wide === nothing
    exact = fieldsOnS(heldReference(host), W)
    @test all(mergedError(X[:, j], exact[:, j], T) <= 2 for j in 1:3)
    # Beyond the limit the dense point declines.
    host = conditionedProgram(rng, T, n, 4 * limit)
    @test Quadratics._densePoint(host) === nothing
    result = solve(B.to(host); method = merged)
    @test get(get(result.details, :merged, (;)), :factor, nothing) !== :dense
    # Where the factorization in the working precision breaks down (an LU
    # factorization of zeros stands in for it), each solve is the wide
    # type's, its factorization made at the first and kept.
    system = Quadratics._densePoint(conditionedProgram(rng, T, n, 1e2)).system
    broken = typeof(system)(system.A, system.words,
                            Quadratics.factorLU(zeros(T, n, n)), false,
                            nothing, 0, 0)
    v = TW.(rnd(rng, T, n))
    exact = inBig.(system.A) \ inBig.(v)
    z = Quadratics._solveSmall!(broken, v)
    @test broken.widened == 1 && broken.wide !== nothing
    made = broken.wide
    @test Quadratics._solveSmall!(broken, v) == z
    @test broken.widened == 2 && broken.wide === made
    @test Float64(norm(inBig.(z) .- exact) / norm(exact)) <=
          1e3 * eps(real(TW))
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
    # A status that the counts leave open (:singular with no eigenvalue
    # certified within the window) is the bordered systems' to decide.
    # With couplings a point has no certificate for its counts, which are
    # then the dense solve's in the wide type: beyond the 256 directions
    # that it takes there is none; beside a wall's span, above the rows up
    # to which the dense solve takes a quadratic whole there, the span's
    # count has none of the held quadratic to stand on; and where the
    # diagonal is further below the norm than twice the working precision
    # resolves, the dense solve's own is open (`gradedAuxiliary`). A solve
    # that is not asked for the status's counts is taken.
    merged = DirectSolve(T; merged = true)
    quiet = DirectSolve(T; merged = true, statusCounts = false)
    small = sparseCoupledQuadratic(Xoshiro(5), T, 8.0)
    span = rnd(rng, T, small.n)
    # (Draws of their own: the instances below stay those of before.)
    middle = sparseCoupledQuadratic(Xoshiro(5), T, 8.0; m = 17)
    beside = rnd(Xoshiro(6), T, middle.n)
    # (The first has one negative eigenvalue, its core of negative sign on
    # 270 rows.)
    for (q, wall, status, negative) in (
            (sparseCoupledQuadratic(Xoshiro(5), T, 8.0; m = 90), nothing,
             :notConcave, 1),
            (middle, beside, :converged, 0),
            (gradedAuxiliary(T), nothing, :converged, 0))
        bordered = solve(q; method = DirectSolve(T), wall)
        declined = solve(q; method = merged, wall)
        @test !haskey(declined.details, :merged)
        @test declined.x == bordered.x
        @test declined.status === bordered.status === status
        @test declined.negativeCount == bordered.negativeCount == negative
    end
    for (q, wall) in ((sparseCoupledQuadratic(Xoshiro(5), T, 8.0; m = 90),
                       nothing), (middle, beside))
        taken = solve(q; method = quiet, wall)
        A, b = exactSystem(q)
        @test haskey(taken.details, :merged) && taken.status === :converged
        @test mergedError(taken.x, A \ b, T) <= 64
    end
    # (Without a span the small one's counts are the dense solve's, and the
    # solve the merged solve's; with one both are the dense solve's, which
    # takes so small a quadratic whole and leaves the span unread.)
    counted = solve(small; method = merged)
    @test haskey(counted.details, :merged) && counted.reformations > 0
    @test counted.status === :converged && counted.negativeCount == 0
    walled = solve(small; method = merged, wall = span)
    @test haskey(walled.details, :merged)
    @test walled.details.merged.factor === :dense
    @test walled.status === :converged && walled.negativeCount == 0
    A, b = exactSystem(small)
    @test mergedError(walled.x, A \ b, T) <= 16
    # The third, taken: its round on the stored errors is kept and right. A
    # solution of the working precision lies off the stiff column's plane
    # by its rounding, and the column's term of the stored errors is that
    # by the column's weight, 5e8 of errors of 1e-22: split on the columns
    # as given it has no part off them. (Split on the columns in the basis
    # of the pointwise factorization, 1e-8 of it was left to the weak rows:
    # the solve came back 1 % off and :converged.)
    graded = gradedAuxiliary(T)
    A, b = exactSystem(graded)
    W = rnd(Xoshiro(3), T, graded.n, 2)
    for method in (quiet, DirectSolve(T; merged = true, statusCounts = false,
                                      refinementSteps = 0))
        taken = solve(graded; method)
        @test haskey(taken.details, :merged) && taken.status === :converged
        @test taken.details.merged.stored == method.refinementSteps
        @test mergedError(taken.x, A \ b, T) <= 16
        fields = solve(graded, W; method)
        @test haskey(fields.details, :merged)
        @test mergedError(fields.x, A \ big.(W), T) <= 16
    end
    # A wall's span is refused as the bordered systems refuse it: columns
    # that are not independent, a complex span of a real quadratic, a
    # column that the equalities' columns span. Whatever the point: of
    # blocks that nothing joins, each of which takes its own piece of the
    # span; dense from the start, the span unread; or factored whole.
    check = InertiaCount(T; merged = true)
    F = rnd(rng, T, 40, 2)
    held = Quadratic{T}(40; b = rnd(rng, T, 40),
                        D = Diagonal(1 .+ rand(rng, 40)),
                        lowRank = [LowRank(rnd(rng, T, 40, 2),
                                           Matrix{T}(I, 2, 2)),
                                   Quadratics.Equalities(F, rnd(rng, T, 2))])
    for q in (blocks, mergedProgram(rng, T, 12; families = 3, width = 4),
              mergedProgram(rng, T, 40), held)
        v = rnd(rng, T, q.n)
        for wall in ([v v], [v zero(v)], complex.(v))
            @test_throws ArgumentError solve(q; method = merged, wall)
            @test_throws ArgumentError solve(q; method = quiet, wall)
            @test_throws ArgumentError definiteCheck(q; method = check, wall)
        end
        @test haskey(solve(q; method = merged, wall = v).details, :merged)
    end
    @test_throws ArgumentError solve(held; method = merged, wall = F[:, 1])
    # A plan's border. Without a plan, blocks with groups of their own and
    # one group more over all of them are asked of the package's plan, and
    # where that sets the joining group aside the merged solve leaves the
    # quadratic to the block path, as it leaves a caller's chunks (all the
    # columns would be one factor over all the rows); a few such blocks,
    # which the package's plan keeps whole, are the merged solve's, and so
    # are the many where the caller's plan says whole.
    joined(K) = Quadratic{T}(
        16K; b = rnd(rng, T, 16K), D = Diagonal(1 .+ rand(rng, 16K)),
        blockSizes = fill(16, K),
        lowRank = [[LowRank(rnd(rng, T, 16, 2), rnd(rng, T, 2),
                            Matrix{T}(I, 2, 2); support = [k]) for k in 1:K];
                   LowRank(rnd(rng, T, 16K, 1), rnd(rng, T, 1),
                           Matrix{T}(I, 1, 1))])
    many, few = joined(64), joined(3)
    @test !isempty(blockPlan(many).border) && isempty(blockPlan(few).border)
    @test !Quadratics._mergedTakes(many, nothing)
    @test Quadratics._mergedTakes(few, nothing)
    bordered = solve(many; method = DirectSolve(T))
    declined = solve(many; method = merged)
    @test !haskey(declined.details, :merged) && declined.x == bordered.x
    @test !haskey(definiteCheck(many; method = check).details, :merged)
    @test haskey(solve(few; method = merged).details, :merged)
    @test haskey(definiteCheck(few; method = check).details, :merged)
    whole = solve(many; method = merged,
                  plan = blockPlan(many; path = :whole))
    @test haskey(whole.details, :merged) && whole.status === :converged
    @test norm(whole.x - bordered.x) <= 1e3 * ε(T) * norm(bordered.x)
    # Equalities over parts that would be apart without them. An equality
    # joins the blocks of its support, and all the columns of what is
    # joined are one factor over all its rows, where the bordered systems
    # form their matrix block by block. Beyond a size the merged solve
    # leaves such a quadratic to them (`_heldApart`: a factor of more than
    # 2²⁴ terms, its rows by the square of its columns, that holds more
    # than twice the entries of the parts' own), whatever the caller's
    # plan says, and so does the definite check. Not so a few blocks; nor
    # two parts alike or a large part with small ones tied to it, however
    # large. An equality on one block beside blocks that are apart joins
    # nothing: those blocks are the solve's own parts, each asked by
    # itself (`_heldApart` is asked of blocks that are one set).
    many, few = tiedBlocks(rng, T, 128), tiedBlocks(rng, T, 32)
    @test Quadratics._heldApart(many) && !Quadratics._heldApart(few)
    @test Quadratics._mergedSetup(merged, many) === :parts
    bordered = solve(many; method = DirectSolve(T))
    for plan in (nothing, blockPlan(many; path = :whole))
        declined = solve(many; method = merged, plan)
        @test !haskey(declined.details, :merged) && declined.x == bordered.x
        @test declined.status === bordered.status === :converged
    end
    @test !haskey(definiteCheck(many; method = check).details, :merged)
    taken = solve(few; method = merged)
    @test haskey(taken.details, :merged) && taken.status === :converged
    bordered = solve(few; method = DirectSolve(T))
    @test norm(taken.x - bordered.x) <= 1e3 * ε(T) * norm(bordered.x)
    @test haskey(definiteCheck(few; method = check).details, :merged)
    @test Quadratics._heldApart(tiedBlocks(rng, T, 4; rows = 10_000, r = 6))
    @test !Quadratics._heldApart(tiedBlocks(rng, T, 4; rows = 1000, r = 6))
    @test !Quadratics._heldApart(tiedBlocks(rng, T, 2; rows = 100_000, r = 6))
    lopsided = Quadratic{T}(
        20_032; b = rnd(rng, T, 20_032), blockSizes = [20_000, 16, 16],
        D = Diagonal(1 .+ rand(rng, 20_032)),
        lowRank = [LowRank(rnd(rng, T, 20_000, 30), Matrix{T}(I, 30, 30);
                           support = [1]);
                   [LowRank(rnd(rng, T, 16, 2), Matrix{T}(I, 2, 2);
                            support = [k]) for k in 2:3];
                   Quadratics.Equalities(rnd(rng, T, 20_032, 1))])
    @test !Quadratics._heldApart(lopsided)
    own = solve(tiedBlocks(rng, T, 128; on = [1]); method = merged)
    @test haskey(own.details, :merged) && own.status === :converged
    # The options are checked, and kept by what copies a method.
    @test_throws ArgumentError DirectSolve(T; amplification = 1)
    method = DirectSolve(T; merged = true, amplification = 32)
    kept = Quadratics._withoutStatusCounts(method)
    @test kept.merged && kept.amplification == 32 && !kept.statusCounts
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
    # A residual above sixteen roundings shows a solution lost: the status
    # is :unsettled where it would be :converged, and no other status
    # changes by it.
    q = unguardedProgram(T)
    unsettledChecks(q, q, T)
    setup = Quadratics._mergedSetup(merged, q)
    left(residual, open, method = merged) =
        Quadratics._solutionOpen(setup, method, residual, (; open))
    status(residual, otherwise; open = 0.0) = Quadratics._residualStatus(
        setup, merged, residual, otherwise, left(residual, open))
    @test status(17ε(T), :converged) === :unsettled
    @test status(16ε(T), :converged) === :converged
    @test status(17ε(T), :notConcave) === :notConcave
    @test status(Inf, :converged) === :singular
    # So does what the rounds leave of a solution whose sum cancels, at any
    # residual, where rounds were asked for.
    @test status(ε(T), :converged; open = 17ε(T)) === :unsettled
    @test status(ε(T), :converged; open = 16ε(T)) === :converged
    @test status(ε(T), :notConcave; open = 1.0) === :notConcave
    @test !left(ε(T), 1.0, DirectSolve(T; merged = true, refinementSteps = 0))
    @test !left(Inf, 1.0)
end

# The guard beside equalities (developer notes §6, "The merged solve", *The
# guard*): their hold is read apart from the cores', and raised against
# only to bring a row level with the others.
@testset "the merged solve: rows that equalities hold (CPU, Float64)" begin
    T = Float64
    methods = (DirectSolve(T; merged = true),
               DirectSolve(T; merged = true, refinementSteps = 0))
    for method in methods
        # The rows of a chain are amplified by its size at the least, which
        # no entry changes: none is raised, and one Gram matrix is taken.
        for K in (12, 40)
            q = tiedProgram(Xoshiro(6), T; K)
            taken = heldRowsChecks(q, q, T, method; raised = 0, grams = 1)
            @test K <= taken.tied <= 2K
        end
        # One of them far below the others is brought level with them; and
        # where a core holds the tie, its rows are raised together to what
        # the core holds them by, once.
        q = tiedProgram(Xoshiro(6), T; entry = 1e-10)
        heldRowsChecks(q, q, T, method; raised = 1, grams = 2)
        q = tiedProgram(Xoshiro(6), T; K = 20, stiff = 1e12)
        heldRowsChecks(q, q, T, method; raised = 20, grams = 2)
        # A row that an equality pins has no reading at any entry: its
        # entry, not positive here, stays where it started, at the largest;
        # so does that of a row held through a lever's arm.
        for η in (0, 1e-5)
            q = pinnedProgram(Xoshiro(2), T; η)
            heldRowsChecks(q, q, T, method; raised = 1, grams = 1)
        end
    end
    # Drawn mixes of these; and without rounds those whose raised rows
    # carry a value that the raise moves onto the other rows (a stiff
    # column on a lever's arm at an offset, rows tied to one under an entry
    # far above theirs).
    for seed in HELD_SEEDS[2:4]
        q = heldDraw(Xoshiro(seed), T)
        heldDrawChecks(q, q, T)
    end
    for seed in UNREFINED_SEEDS[1:3]
        q = heldDraw(Xoshiro(seed), T)
        heldDrawChecks(q, q, T; refinementSteps = 0)
    end
end

DEBUGGING &&
@testset "the merged solve: rows that equalities hold, on every backend \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    methods = (DirectSolve(T; merged = true),
               DirectSolve(T; merged = true, refinementSteps = 0))
    # Each with the rows raised and the Gram matrices taken: chains of
    # twelve, twenty and forty rows; an entry far below the others and one
    # far above (the other eleven are raised to it); a core on the tied
    # direction.
    tied = [((;), 0, 1), ((; offsets = true), 0, 1), ((; K = 20), 0, 1),
            ((; K = 40), 0, 1), ((; entry = 1e-10), 1, 2),
            ((; entry = 1e-10, offsets = true), 1, 2),
            ((; entry = 1e10), 11, 2), ((; stiff = 1e12), 12, 2),
            ((; K = 20, stiff = 1e12), 20, 2)]
    # A pin and the rows near one (a lever's arm of 1e-3 to 1e-7), under an
    # entry that is not positive, one as the others, and one far below.
    pinned = [((;), 1, 1), ((; offsets = false), 1, 1),
              ((; entry = 2.5), 0, 1), ((; entry = 1e-12), 1, 2),
              ((; η = 1e-3), 1, 1), ((; η = 1e-5), 1, 1),
              ((; η = 1e-7), 1, 1), ((; η = 1e-5, entry = 2.5), 0, 1),
              ((; η = 1e-5, entry = 2.5, offsets = false), 0, 1),
              ((; η = 1e-5, entry = 1e-12), 1, 2)]
    for method in methods
        for (options, raised, grams) in tied
            host = tiedProgram(Xoshiro(6), T; options...)
            taken = heldRowsChecks(B.to(host), host, T, method;
                                   raised, grams)
            K = get(options, :K, 12)
            @test K - 1 <= taken.tied <= 2K
        end
        for (options, raised, grams) in pinned
            host = pinnedProgram(Xoshiro(2), T; options...)
            heldRowsChecks(B.to(host), host, T, method; raised, grams)
        end
    end
    # Drawn mixes of these, and those taken without rounds.
    for seed in HELD_SEEDS
        host = heldDraw(Xoshiro(seed), T)
        heldDrawChecks(B.to(host), host, T)
    end
    for seed in UNREFINED_SEEDS
        host = heldDraw(Xoshiro(seed), T)
        heldDrawChecks(B.to(host), host, T; refinementSteps = 0)
    end
    # A solution whose squares leave the type's range. The rounds on the
    # stored errors run on a solution of the wide type, whose length they
    # take in the working precision: where the squares are under the range
    # a device's reduction asks for the entries' own lengths, and a complex
    # wide type's do not compile there (the solve threw).
    R = real(T)
    tiny = ldexp(one(R), -(exponent(floatmax(R)) ÷ 2 + 40))
    scaled(by) = Quadratic{T}(
        12; b = rnd(Xoshiro(8), T, 12) .* by,
        D = Diagonal(R.(1 .+ rand(Xoshiro(9), 12))),
        lowRank = [LowRank(rnd(Xoshiro(10), T, 12, 2), zeros(T, 2),
                           Matrix{T}(I, 2, 2)),
                   Quadratics.Equalities(rnd(Xoshiro(11), T, 12, 1),
                                         zeros(T, 1))])
    merged = DirectSolve(T; merged = true)
    unit = solve(B.to(scaled(one(R))); method = merged)
    small = solve(B.to(scaled(tiny)); method = merged)
    @test haskey(small.details, :merged) && small.details.merged.stored == 1
    @test small.status === unit.status === :converged
    @test mergedError(small.x, big.(Array(unit.x)) .* tiny, T) <= 16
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
    # More rows raised in one pass than the factor has columns: a column
    # with a core of the other sign, −c, and equal entries on m rows of a
    # flat diagonal holds each of them alike, λ = c/((c − 1)m) of its
    # entry, and amplifies them 25 times at these numbers. The pass's
    # readings are then one product of the factor's size (`_droppedBy`),
    # where up to as many rows as columns they are read off the rows' own
    # columns over all the rows.
    R = real(T)
    m = 12
    u = zeros(T, n, 1)
    u[1:m] .= 1 / sqrt(R(m))
    host = Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(ones(R, n)),
                        lowRank = LowRank(u, rnd(rng, T, 1), R[-1.095;;]),
                        completeSquares = false)
    ref = heldReference(host)
    result = solve(B.to(host); method = merged)
    @test result.details.merged.raised >= m
    @test mergedError(result.x, onS(ref), T) <= 64
    @test result.negativeCount == exactCount(ref) == 1
    # That product against the columns formed: the diagonal of
    # B·inner⁻¹·Bᴴ for B = −D̂₀^(-1/2)Q_E Y with the rows S set to `own`.
    k, s = 3, 7
    QE, d̂₀ = rnd(rng, T, n, k), R.(1 .+ rand(rng, n))
    Y, S = rnd(rng, T, k, s), sort(randperm(rng, n)[1:s])
    own = rnd(rng, T, s, s)
    own = (own .+ own') ./ 2
    inner = own + (s + 1) * I
    columns = .-(QE * Y) ./ sqrt.(d̂₀)
    columns[S, :] .= own
    formed = real.(diag(columns * (inner \ Matrix(columns'))))
    product = Quadratics._droppedBy(B.to(QE), B.to(d̂₀), Y, own, inner, S)
    @test Array(product) ≈ formed rtol = 1e3 * ε(T)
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
        # A point raises `_GUARD_LIMITS.raised` rows at the most, whatever
        # the rows: the raised rows' own systems are of their order, and
        # their work its cube. On more than twice as many rows, a diagonal
        # with more entries that are not positive is declined in the same
        # way; with fewer it is the merged solve's, which agrees with the
        # bordered systems' (cores of order one: both are right to a few
        # roundings there).
        most = Quadratics._GUARD_LIMITS.raised
        rows = 2 * most + 40
        for (low, taken) in ((most + 1, false), (most - 20, true))
            host = mergedProgram(rng, T, rows; decades = 0, stiffness = 1,
                                 nonpositive = collect(1:low))
            result = solve(host; method = merged)
            bordered = solve(host; method = DirectSolve(T))
            @test haskey(result.details, :merged) == taken
            @test result.status === bordered.status === :notConcave
            if taken
                @test low <= result.details.merged.raised <= most
                @test norm(result.x - bordered.x) <=
                      1e3 * ε(T) * norm(bordered.x)
            else
                @test result.x == bordered.x
            end
        end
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
        W = rnd(rng, T, host.n, 2)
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
    # Five blocks in four sets, a diagonal in parts with centres and an
    # equality in one block: the split's solution against the reference,
    # with right-hand sides and the counts too, and each part's rows of the
    # solution without rounds (which, against the whole quadratic, would
    # mend a part's right-hand side) against that part's own reference
    # (its retraction's), which a part that lost its rows of b, its
    # centres or a group would miss.
    host = splitProgram(Xoshiro(44), T)
    parts = Quadratics._solveComponents(host)
    @test parts == [[1], [3], [4, 5], [2]]
    ref = checks(host)
    x = big.(Array(solve(B.to(host); method = DirectSolve(
        T; merged = true, refinementSteps = 0)).x))
    for blocks in parts
        rows = Quadratics._globalRows(host.layout, blocks)
        own = heldReference(Quadratics.retract(host, blocks))
        @test mergedError(x[rows], onS(own), T) <= 256
    end
end

DEBUGGING &&
@testset "the merged solve: the wall's span ($(B.name), $T)" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(47)
    merged = DirectSolve(T; merged = true)
    RealT = real(T)
    # A quadratic whose least eigenvalue on S's directions is `gap`, above
    # zero and below it; the status is the exact one or :singular, by the
    # window as the solve has it, and where it is not :singular the count
    # is the exact one. Above the dense solve's rows the point is the
    # span's; up to them the dense solve takes the quadratic whole, the
    # span unread, where its matrix's condition number lets it (with the
    # least eigenvalue 10⁻¹⁰ under cores of 10⁴ it does not in double
    # precision, and the span's point is the solve).
    for n in (36, 60), gap in (1e-6, 1e-10, -1e-6), equalities in (0, 1)
        host = mergedProgramAt(rng, T, n, gap; equalities)
        ref = heldReference(host)
        wall = T.(ref.vectors[:, 1:1])
        window = RealT(merged.singularTolerance) *
                 Quadratics._windowScale(B.to(host))
        result = solve(B.to(host); method = merged, wall = B.to(wall))
        @test haskey(result.details, :merged)
        taken = result.details.merged
        @test taken.factor === :dense || taken.span == 1
        n > Quadratics._DENSE_FIRST && @test taken.span == 1
        @test mergedError(result.x, onS(ref), T) <= 64
        @test result.status in (exactStatus(ref, window), :singular)
        result.status === :singular ||
            @test result.negativeCount == exactCount(ref)
        W = rnd(rng, T, n, 2)
        fields = solve(B.to(host), B.to(W); method = merged,
                       wall = B.to(wall))
        @test mergedError(fields.x, fieldsOnS(ref, W), T) <= 64
    end
    # (Up to those rows the dense solve is the point beside a wall whatever
    # the quadratic's columns: two of them under 24 rows.)
    if T <: Union{Float64, ComplexF64}
        host = mergedProgramAt(rng, T, 24, 1e-6; families = 1, width = 2)
        ref = heldReference(host)
        wall = B.to(T.(ref.vectors[:, 1:1]))
        @test solve(B.to(host); method = merged).details.merged.factor !==
              :dense
        result = solve(B.to(host); method = merged, wall)
        @test result.details.merged.factor === :dense
        @test mergedError(result.x, onS(ref), T) <= 16
        @test result.negativeCount == exactCount(ref)
    end
    # A refinement's correction beside the wall is the complement's part
    # alone from the dense point as from the span's (`correctionChecks`):
    # the dense point's own solve of the errors left the fields' part
    # along the wall εκ(A) off at a lower residual (10⁷ roundings and more
    # at these walls in double precision).
    for n in (24, 60)
        host = mergedProgramAt(rng, T, n, RealT === Float32 ? 1e-3 : 1e-6)
        correctionChecks(host, heldReference(host), B, T, rng)
    end
    # A correction that has none to give, in a quadratic in parts: three
    # rows with the matrix [0 1 0; 1 0 0; 0 0 1], a core's alone (no entry
    # of their diagonal is positive), which the dense point takes whole
    # beside their piece of the span, the first row's direction, and which
    # held off that direction are singular and have no point; beside six
    # rows that the span does not reach. The solve stands; the correction
    # is not finite on the three rows, which a caller reads as none, and
    # is the other part's own on its rows. (What it reported of the part
    # that has none lacked what a quadratic in parts reads of each part's
    # solve, and threw.)
    apart = Quadratic{T}(
        9; b = rnd(rng, T, 9),
        D = Diagonal(RealT.(vcat(zeros(3), 2 .+ rand(rng, 6)))),
        lowRank = [LowRank(Matrix{T}(I, 3, 3), zeros(T, 3),
                           T[0 1 0; 1 0 0; 0 0 1]; support = [1]),
                   LowRank(rnd(rng, T, 6, 1), rnd(rng, T, 1),
                           fill(T(3), 1, 1); support = [2])],
        blockSizes = [3, 6])
    wall = zeros(T, 9, 1)
    wall[1] = 1
    @test haskey(solve(B.to(apart); method = merged,
                       wall = B.to(wall)).details, :merged)
    setup = Quadratics._mergedSetup(merged, B.to(apart); wall = B.to(wall))
    @test setup isa Quadratics._MergedSetup
    E = B.to(rnd(rng, T, 9, 2))
    Δ = similar(E)
    result = Quadratics._mergedColumns!(Δ, setup, merged, E, Workspace();
                                        correction = true)
    @test result.status === :singular
    @test !any(isfinite, Array(Δ)[1:3, :])
    @test all(isfinite, Array(Δ)[4:9, :])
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
    # A refinement's correction beside a wall is the complement's part
    # alone from a rule's span point too, which answered with the whole
    # solve: at a wall of 1e-6 the fields' part along it was 1e5 to 1e6
    # roundings off after it.
    near = ruleQuadraticAt(Xoshiro(55), T,
                           real(T) === Float32 ? 1e-3 : 1e-6;
                           first(RULE_SHAPES)...)
    correctionChecks(near, heldReference(near), B, T, Xoshiro(56))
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
    # Scales beyond single precision (drawn quadratics whose diagonal and
    # stiff cores span more decades than it holds), where the columns'
    # factor at a point can lose a column: the solve is then the bordered
    # systems', and where the factor keeps its columns the merged solve's
    # status is theirs. (The point's triangular solves threw.)
    for seed in (124, 351)
        host = heldDraw(Xoshiro(seed), Float32)
        bordered = solve(B.to(host); method = DirectSolve(Float32))
        result = solve(B.to(host);
                       method = DirectSolve(Float32; merged = true))
        @test result.status === bordered.status !== :converged
    end
    # A stiff column beside couplings, 1e13 of the diagonal where single
    # precision holds 1e7: the rounds on the stored errors, split on the
    # columns as given. (The fields of W came back 3 % off.)
    host = gradedAuxiliary(Float32; bits = 20, scale = 1)
    A, b = exactSystem(host)
    W = rnd(Xoshiro(3), Float32, host.n, 2)
    quiet = DirectSolve(Float32; merged = true, statusCounts = false)
    taken = solve(B.to(host); method = quiet)
    @test haskey(taken.details, :merged) && taken.status === :converged
    @test mergedError(taken.x, A \ b, Float32) <= 16
    fields = solve(B.to(host), B.to(W); method = quiet)
    @test haskey(fields.details, :merged)
    @test mergedError(fields.x, A \ big.(W), Float32) <= 16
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
    # The adjoint as the host's kernel takes it, in double precision with
    # rows of zeros to a multiple of four: the sums of the columns' own rows
    # to the bit, of a vector of the working precision and of the wide type.
    wide = TW.(x) .+ TW.(rnd(rng, T, n)) .* eps(real(T))
    for k in (1, 3, 6, 8)
        M = X[:, 1:k]
        laid = Quadratics._laidAdjoint(M)
        @test laid[1:k, :] == Matrix(M') && all(iszero, laid[k+1:end, :])
        @test size(laid, 1) == (T === Float64 ? 4 * cld(k, 4) : k)
        @test all(Quadratics._adjointWide(M, laid, y, TW) ==
                  Quadratics._adjointWide(M, Matrix(M'), y, TW)
                  for y in (x, wide))
    end
    # QᴴD⁻¹Q, Hermitian to rounding.
    d = real(T).(1 .+ rand(rng, n))
    N = Quadratics._weightedColumnsGram(B.to(X), B.to(d), B.to(sqrt.(d)))
    @test within(N, Matrix(X' * (X ./ d)); rtol = tolerance(T))
    # A solve's columns are each that column's own solve, to the bit. Their
    # rounds go to tasks on Julia's threads, each with arrays of its own
    # from the workspace (with a variable that the tasks shared, columns
    # came back with each other's solutions), and a second solve finds
    # those arrays as the first left them.
    host = mergedProgram(Xoshiro(62), T, 60; equalities = 1)
    sides = rnd(Xoshiro(63), T, 60, 24)
    q, method = B.to(host), DirectSolve(T; merged = true)
    workspace = Workspace()
    given = B.to(sides)
    for turn in 1:4
        fields = solve(q, given; method, workspace)
        @test haskey(fields.details, :merged)
        alone = reduce(hcat, [Array(solve(q, B.to(sides[:, j:j]); method).x)
                              for j in axes(sides, 2)])
        @test alone == Array(fields.x)
    end
    # The caller's columns are read where they are, and are theirs still.
    @test Array(given) == sides
    # The same of a quadratic solved in parts, a few rows each, whose
    # columns' tasks end together: it is there, at the tests' BLAS
    # threads, that the shared variable showed (180 to 227 of 2472 solves
    # other from one run to the next, experimental/mergedScaling's
    # bits.jl), where the solve above passed with it. (Columns enough for
    # two tasks of so little work each, `_TASK_TERMS`.)
    apart = heldDraw(Xoshiro(404), T)
    sides = rnd(Xoshiro(77), T, apart.n, 24)
    q = B.to(apart)
    alone = reduce(hcat, [Array(solve(q, B.to(sides[:, j:j]); method).x)
                          for j in axes(sides, 2)])
    for turn in 1:8
        fields = solve(q, B.to(sides); method)
        @test haskey(fields.details, :merged)
        @test Array(fields.x) == alone
    end
    # A product of the small system's factors with a vector of the wide
    # type, on the system's own arrays: the package's product to the bit,
    # again and again.
    point = Quadratics._mergedPoint(host)
    if point isa Quadratics._FactoredPoint
        small = point.small
        y = TW.(rnd(rng, T, size(small.TD, 1))) .*
            (TW(1) + TW(eps(real(T)) / 3))
        for M in (small.TD, small.TE, small.TDt, small.TEt), turn in 1:2
            @test Quadratics._smallTimes(small, M, y) ==
                  vec(Quadratics._wideTimes(M, y))
        end
        @test (small.words === nothing) == (T !== Float64)
    end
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
    # So are equalities over parts that would be apart without them, which
    # a Lagrangian's plan keeps whole: the slot's quadratic is declined at
    # each of its solves (`_heldApart`), and the results are the same.
    L = Lagrangian(B.to(tiedBlocks(rng, T, 128)),
                   (binaryFamily(T, 16; into = [2]),);
                   multipliers = [real(T)(1 // 2)])
    assemble!(L, 1)
    @test Quadratics._heldApart(L.evalSlots[1].quadratic)
    setup = SolveSetup()
    stationary, _ = solve!(L, 1; method = merged, setup)
    @test !haskey(stationary.details, :merged)
    @test !(setup.setup isa Quadratics._MergedSetup)
    x = copy(Array(moments(L, 1)[1]))
    solve!(L, 1; method = DirectSolve(T; statusCounts = false))
    @test Array(moments(L, 1)[1]) == x
end

DEBUGGING &&
@testset "the merged solve: one setup with the span and without it \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # A slot solved without the wall's span and then with it, and in the
    # other order, from one `SolveSetup`. A quadratic on a device is solved
    # there without a span and on the host beside one, and what the setup
    # holds from one side is not the other's (`_heldOn!`): both orders
    # threw on a device (the restructuring session's finding of
    # 2026-12-31). Each solve and its columns are right as those of a setup
    # of their own are.
    merged = DirectSolve(T; merged = true, statusCounts = false)
    own = Xoshiro(89)
    for spanFirst in (false, true)
        L, v = wallLagrangian(Xoshiro(67), T, B.to; sign = -1)
        slot, setup = L.evalSlots[1], SolveSetup()
        ref = heldReference(slot.quadratic)
        wall = B.to(reshape(copy(v), :, 1))
        for w in (spanFirst ? (wall, nothing) : (nothing, wall))
            stationary, _ = solve!(L, 1; method = merged, setup, wall = w)
            @test setup.setup isa Quadratics._MergedSetup
            @test haskey(stationary.details, :merged)
            @test stationary.status === :converged
            @test mergedError(moments(L, 1)[1], onS(ref), T) <= 16
            G = B.to(rnd(own, T, L.objective.n, 3))
            Z = similar(G)
            columns = solve!(Z, L, 1, G; method = merged, setup)
            @test columns.status === :converged
            @test mergedError(Z, fieldsOnS(ref, Array(G)), T) <= 16
        end
    end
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
    # formed, one at the least for each kind of round and column.
    W = B.to(rnd(rng, T, 24, 3))
    fields = solve(q, W; method = merged)
    @test fields.products >= 3 * (1 + 2)
    plain = solve(q, W; method = DirectSolve(T; merged = true,
                                             refinementSteps = 0))
    @test plain.products == 3 && plain.iterations == 0
    # A solution that its residual shows to be lost.
    loose = unguardedProgram(T)
    unsettledChecks(B.to(loose), loose, T)
    # The core's rank with a wall's span: the span's columns beside the
    # groups'. (A graded diagonal: under a flat one the least eigenvector
    # is in the columns' span. Above the dense solve's rows, which takes a
    # smaller quadratic whole beside a wall, the span unread.)
    for equalities in (0, 2)
        start = mergedProgram(rng, T, 60; decades = 2, stiffness = 1e4,
                              negative = 1, equalities)
        least = first(heldReference(start).values)
        host = Quadratic{T}(60; b = start.b,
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

# A quadratic whose solution is as much smaller than its right-hand side as
# its columns are stiff (test_columnBasis.jl's, of the bordered systems'
# refinement): n rows under a diagonal of order one, m columns with the
# core 2^k, and a right-hand side along the columns (in two rows: any), in
# whole numbers; with its solution in BigFloat.
function smallSolution(T, n, m, k, seed)
    rng = Xoshiro(100n + seed)
    small(dims...) = T <: Complex ?
        T.(complex.(rand(rng, 1:9, dims...), rand(rng, -9:9, dims...))) :
        T.(rand(rng, 1:9, dims...))
    U = small(n, m)
    D = Diagonal(real(T).(1 .+ rand(rng, 0:63, n) .// 64))
    b = n == 2 ? small(n) .- 5 : U * small(m)
    q = Quadratic{T}(n; b, D, lowRank = LowRank(
        U, zeros(T, m), Matrix{T}(real(T)(2)^k * I, m, m)))
    x = setprecision(BigFloat, 16 * precision(real(T))) do
        A, rhs = exactSystem(q)
        A \ rhs
    end
    return q, x
end

# What is asked of the merged solve on such a quadratic `given` (its copy
# on the host, with the solution x): the solution right against itself,
# and where the solve was handed on (`details.refinement`), that it says
# :extended. Returns whether it was. `refinementSteps`: the method's
# rounds.
function smallSolutionChecks(q, x, T; refinementSteps = 1)::Bool
    solved = solve(q; method = DirectSolve(T; merged = true,
                                           refinementSteps))
    @test haskey(solved.details, :merged)
    @test solved.status === :converged
    @test solved.residual <= 16 * ε(T)
    @test relativeError(solved.x, x) <= 100 * ε(T)
    refinement = get(solved.details, :refinement, nothing)
    refinement === nothing || @test refinement.outcome === :extended
    return refinement !== nothing
end

# The quadratics of test_columnBasis.jl whose solutions are zero: a
# right-hand side that two equalities take (`along`: on two coordinates, or
# on any columns) beside stiff columns, with a second right-hand side that
# they do not; and a linear part that a group's offsets cancel.
function takenByEqualities(T, along::Symbol)
    n, stiff = 8, real(T)(real(T) === Float32 ? 1e9 : 1e15)
    rng = Xoshiro(51)
    F = zeros(T, n, 2)
    F[1, 1], F[6, 2] = 1, 1
    along === :any && (F .+= T.(rand(rng, -2:2, n, 2)))
    U = rnd(rng, T, n, 2)
    V = U[1:4, :] .+ T(1 // 1000) .* rnd(rng, T, 4, 2)
    core = Matrix{T}(Diagonal(T[stiff, stiff / 3]))
    W = [F * T[1, 2] rnd(rng, T, n)]
    q = Quadratic{T}(n; b = W[:, 1], D = Diagonal(ones(T, n)),
                     blockSizes = [4, 4], lowRank = [
        LowRank(U, zeros(T, 2), core; support = [1, 2]),
        LowRank(V, zeros(T, 2), copy(core); support = [1]),
        Quadratics.Equalities(F, zeros(T, 2); support = [1, 2])])
    return q, W
end
function cancelledByOffsets(T)
    U = T[1 2; 3 -1; 2 2; 1 0; -1 3; 2 1; 0 1; 1 1]
    core = Matrix{T}(real(T)(2)^(real(T) === Float32 ? 30 : 50) * I, 2, 2)
    return Quadratic{T}(8; b = U * (core * T[1, 2]),
                        D = Diagonal(ones(T, 8)), blockSizes = [4, 4],
                        lowRank = [
        LowRank(U, T[1, 2], core; support = [1, 2]),
        LowRank(U[1:4, :] .+ T[1 0], zeros(T, 2), copy(core);
                support = [1])])
end

# Solutions that are small against what they are the sum of (developer
# notes §6, "The merged solve", *Sums that cancel*): the residual, measured
# against the right-hand side, says nothing of them.
@testset "the merged solve: solutions small against their right-hand \
          sides (CPU, Float64)" begin
    T = Float64
    merged = DirectSolve(T; merged = true)
    # Along a column with a core of 2⁴⁵ the rounds settle it, as a rule;
    # of 2⁶³, 2⁷⁹ and 2²¹² the wide type's errors do not show it, and the
    # solve is the extended type's. (:converged at 10⁴ roundings off, at
    # 2⁶³; lost and :unsettled beyond.)
    smallSolutionChecks(smallSolution(T, 4, 1, 45, 1)..., T)
    for k in (63, 79, 212)
        @test smallSolutionChecks(smallSolution(T, 4, 1, k, 1)..., T)
    end
    @test smallSolutionChecks(smallSolution(T, 6, 2, 79, 2)..., T)
    # With two rounds too: under 2²¹² the stored errors are all rounding, a
    # correction made of it is not formed, and the solve is handed on (two
    # such rounds were kept, at 10⁵⁰ times the solution, where the next
    # correction cancelled to zero).
    @test smallSolutionChecks(smallSolution(T, 4, 1, 212, 3)..., T;
                              refinementSteps = 2)
    # In two rows the right-hand side is not along the column, and the
    # solution is not small. Under a core at the wide type's bits the split
    # of the stored errors leaves a remainder larger than the solution, and
    # it is split again: rounded as it was, its last digits made a
    # correction (3.8 and 3.9 roundings off).
    for k in (104, 110)
        q, x = smallSolution(T, 2, 1, k, 4)
        solved = solve(q; method = merged)
        @test solved.status === :converged
        @test relativeError(solved.x, x) <= 2 * ε(T)
    end
    # A right-hand side that the equalities take, and a linear part that the
    # offsets cancel: zero, where the rounds left 10⁻³¹.
    q, W = takenByEqualities(T, :coordinates)
    for r in (solve(q; method = merged), solve(q, W; method = merged))
        @test haskey(r.details, :merged)
        @test r.status === :converged && r.residual <= 16 * ε(T)
        @test all(iszero, r.x[:, 1])
    end
    solved = solve(cancelledByOffsets(T); method = merged)
    @test solved.status === :converged && all(iszero, solved.x)
    @test solved.details.merged.rounds == 0
    # Equalities' columns far down the range: their Gram matrix is zero as
    # they are given, and the certificate of a solution that was right
    # threw. The solution is that of the same columns at one, to the bit.
    held(e) = Quadratic{T}(
        3; b = ones(T, 3), D = Diagonal(ones(T, 3)),
        lowRank = Quadratics.Equalities(T[1 0; 1 2.0^e; 0 2.0^e], T[1, 0]))
    low, level = solve(held(-516); method = merged),
                 solve(held(0); method = merged)
    @test haskey(low.details, :merged) && isequal(low.x, level.x)
end

DEBUGGING &&
@testset "the merged solve: solutions small against their right-hand \
          sides, on every backend ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    R = real(T)
    merged = DirectSolve(T; merged = true)
    p = precision(R)
    # Every one right against itself, as the bordered systems' refinement
    # has them: by the rounds below the wide type's reach, as a rule, and
    # beyond it by the extended type's solve, wherever the right-hand side
    # lies along the columns. (Below it a backend's rounding may leave a
    # correction above sixteen roundings, which is handed on as well: one
    # in single precision with LAPACK.)
    own = 0
    for seed in 1:4, (n, m) in ((2, 1), (4, 1), (6, 2)),
        k in (p - 8, p + 10, 3p ÷ 2, 2p, (R === Float32 ? 2p + 6 : 4p))
        q, x = smallSolution(T, n, m, k, seed)
        handed = smallSolutionChecks(B.to(q), x, T)
        (n > 2 && k > p) ? (@test handed) : (own += !handed)
    end
    @test own >= 20                     # (of 28)
    # With more rounds than one, beyond the wide type's reach: no round is
    # made of the stored errors' own rounding.
    for seed in 1:12, k in (2p, (R === Float32 ? 2p + 6 : 4p)), steps in (2, 3)
        q, x = smallSolution(T, 4, 1, k, seed)
        @test smallSolutionChecks(B.to(q), x, T; refinementSteps = steps)
    end
    # In two rows, where the solution is not small, around the wide type's
    # bits: within two roundings, the stored errors' remainder split again.
    for seed in 1:12, k in (2p - 2, 2p, 2p + 4)
        q, x = smallSolution(T, 2, 1, k, seed)
        solved = solve(B.to(q); method = merged)
        @test solved.status === :converged
        @test relativeError(solved.x, x) <= 2 * ε(T)
    end
    # A type that the hardware does not have is for small quadratics: a
    # large one keeps what the rounds reached, and says so.
    if R === Float64
        rng = Xoshiro(41)
        U = T.(rand(rng, 1:9, 2000, 80))
        large = B.to(Quadratic{T}(
            2000; b = U * T.(rand(rng, 1:9, 80)),
            D = Diagonal(R.(1 .+ rand(rng, 0:63, 2000) .// 64)),
            lowRank = LowRank(U, zeros(T, 80),
                              Matrix{T}(R(2)^79 * I, 80, 80))))
        solved = solve(large; method = merged)
        @test haskey(solved.details, :merged) &&
              !haskey(solved.details, :refinement)
        @test solved.status === :unsettled && all(isfinite, Array(solved.x))
        @test solved.details.merged.open > 16 * ε(T)
        # (Without rounds nothing is asked of the sum.)
        plain = solve(large; method = DirectSolve(T; merged = true,
                                                  refinementSteps = 0))
        @test plain.details.merged.open == 0
    end
    # Solutions that are zero: the solve's own, a slot's, and beside a
    # column whose solution is not.
    for along in (:coordinates, :any)
        q, W = takenByEqualities(T, along)
        y = exactly(() -> fieldsOnS(heldReference(q), W[:, 2:2]), T)
        L = Lagrangian(B.to(q), [DiagonalFamily(
            ones(T, 4), zeros(T, 4), ones(R, 4); label = :equality)];
                       multipliers = [0.0])
        assemble!(L, 1)
        setup = SolveSetup()
        point, _ = solve!(L, 1; setup, method = merged)
        further = solve!(similar(B.to(W)), L, 1, B.to(W); setup,
                         method = merged)
        fields = solve(B.to(q), B.to(W); method = merged)
        for r in (solve(B.to(q); method = merged), point, fields, further)
            @test haskey(r.details, :merged)
            @test r.status === :converged && r.residual <= 16 * ε(T)
            @test all(iszero, Array(r.x)[:, 1])
        end
        @test relativeError(fields.x[:, 2:2], y) <= 100 * ε(T)
        @test relativeError(further.x[:, 2:2], y) <= 100 * ε(T)
    end
    # Beside a stiff core of negative sign, however small the right-hand
    # side (the squares of the second are under the type's range).
    single = R === Float32
    U = T[1 2; 3 -1; 2 2; 1 0; -1 3; 2 1; 0 1; 1 1]
    core = Matrix{T}(Diagonal(T[3, 1] .* R(2)^(single ? 30 : 52)))
    F = zeros(T, 8, 2)
    F[1, 1], F[6, 2] = 1, 1
    q = Quadratic{T}(8; D = Diagonal(ones(T, 8)), blockSizes = [4, 4],
                     lowRank = [
        LowRank(U, zeros(T, 2), core; support = [1, 2]),
        LowRank(U[1:4, :], zeros(T, 2), -core ./ 2; support = [1]),
        Quadratics.Equalities(F, zeros(T, 2); support = [1, 2])])
    W = [F * T[1, 2] R(2)^(single ? -100 : -660) .* (F * T[1, 2])]
    solved = solve(B.to(q), B.to(W); method = merged)
    @test solved.status === :notConcave && all(iszero, Array(solved.x))
    @test solved.details.merged.rounds == 0
    # A linear part that the offsets cancel.
    solved = solve(B.to(cancelledByOffsets(T)); method = merged)
    @test solved.status === :converged && all(iszero, Array(solved.x))
    # Equalities' columns far down the range, to the bit.
    down = exponent(floatmax(R)) ÷ 2 + 2
    held(e) = B.to(Quadratic{T}(
        3; b = ones(T, 3), D = Diagonal(ones(R, 3)),
        lowRank = Quadratics.Equalities(
            T[1 0; 1 ldexp(one(R), e); 0 ldexp(one(R), e)], T[1, 0])))
    low, level = solve(held(-down - 3); method = merged),
                 solve(held(0); method = merged)
    @test haskey(low.details, :merged)
    @test isequal(Array(low.x), Array(level.x))
end

# The merged solve's limits are options of the direct methods (developer
# notes §6, "The merged solve", *The limits*): each is read where its
# default was, a kept setup serves only a method of the same limits, and a
# copy of a method keeps them.
@testset "the merged solve: its limits are options (CPU, Float64)" begin
    T, rng = Float64, Xoshiro(97)
    defaults = Quadratics._mergedLimits(nothing)
    limits = (; raisedRows = 7, denseFirst = 3, denseRows = 9,
              heldTerms = 1e3, heldEntries = 1.5)
    for make in (DirectSolve, InertiaCount)
        @test Quadratics._mergedLimits(make(T; merged = true)) == defaults
        given = make(T; merged = true, limits...)
        @test Quadratics._mergedLimits(given) == limits
        @test Quadratics._mergedLimits(Quadratics._withoutMerged(given)) ==
              limits
        for name in keys(limits)
            @test_throws ArgumentError make(T; NamedTuple{(name,)}((-1,))...)
        end
    end
    eigen = DirectEigen(T; merged = true, limits...)
    @test (eigen.raisedRows, eigen.denseFirst, eigen.denseRows,
           eigen.heldTerms, eigen.heldEntries) == (7, 3, 9, 1e3, 1.5)
    @test_throws ArgumentError DirectEigen(T; denseRows = -1)
    @test DirectSolve(T; extendedWork = 5).extendedWork == 5
    @test_throws ArgumentError DirectSolve(T; extendedWork = -1)
    # A merged setup is another method's only with the same limits; the
    # bordered systems' setup is made by none of them.
    same(a, b)::Bool = Quadratics._sameSetup(a, b)
    @test same(DirectSolve(T; merged = true), DirectSolve(T; merged = true))
    @test !same(DirectSolve(T; merged = true),
                DirectSolve(T; merged = true, denseRows = 9))
    @test same(DirectSolve(T), DirectSolve(T; denseRows = 9))
    details(q; options...) = solve(
        q; method = DirectSolve(T; merged = true, options...)).details
    taken(q; options...)::Bool = haskey(details(q; options...), :merged)
    # `denseFirst`: a small quadratic whose solve names a wall's span is
    # solved densely before anything else, and by the span's point where
    # the limit is below its directions.
    small = mergedProgramAt(rng, T, 24, 1e-6; families = 1, width = 2)
    wall = T.(heldReference(small).vectors[:, 1:1])
    beside(; options...) = solve(
        small; wall, method = DirectSolve(T; merged = true, options...)
    ).details.merged
    @test beside().factor === :dense
    @test beside(; denseFirst = 23).factor !== :dense
    @test beside(; denseFirst = 23).span == 1
    # `denseRows`: a diagonal without a positive entry is the dense solve's
    # up to that many directions, and declined beyond.
    bare = mergedProgram(rng, T, 60; nonpositive = collect(1:60))
    @test details(bare).merged.factor === :dense
    @test !taken(bare; denseRows = 59)
    # `raisedRows`: with the dense solve out of reach, a point raises that
    # many rows at the most on more than twice as many.
    for (low, whether) in ((8, true), (9, false))
        raising = mergedProgram(rng, T, 56; decades = 0, stiffness = 1,
                                nonpositive = collect(1:low))
        @test taken(raising)
        @test taken(raising; raisedRows = 8, denseFirst = 0,
                    denseRows = 0) == whether
    end
    # `heldTerms`, `heldEntries`: blocks tied by one equality are declined
    # where the one factor is beyond both, and not where either allows it.
    tied = tiedBlocks(rng, T, 32)
    @test taken(tied)
    @test !taken(tied; heldTerms = 0)
    @test taken(tied; heldTerms = 0, heldEntries = Inf)
    checked(; options...) = definiteCheck(
        tied; method = InertiaCount(T; merged = true, options...)).details
    @test haskey(checked(), :merged)
    @test !haskey(checked(; heldTerms = 0), :merged)
    # `extendedWork`: a solution that the rounds leave open is the extended
    # type's, and stays open where that solve is beyond the limit.
    q, _ = smallSolution(T, 4, 1, 79, 1)
    handed = solve(q; method = DirectSolve(T; merged = true))
    @test handed.status === :converged
    @test handed.details.refinement.outcome === :extended
    kept = solve(q; method = DirectSolve(T; merged = true, extendedWork = 0))
    @test kept.status === :unsettled
    @test !haskey(kept.details, :refinement) ||
          kept.details.refinement.outcome !== :extended
end
