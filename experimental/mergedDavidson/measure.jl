# The measurements of the Davidson methods on merged points beside the
# methods as they are (README.md has the tables). From the repository's
# root, in an environment with the test dependencies:
#
#     julia --project=ENV --threads=2 experimental/mergedDavidson/measure.jl \
#         MODES
#
# with MODES any of
#     ask       what TwoPathDavidson asks of the package side, and each
#               question answered again by the bordered systems and by the
#               merged points, beside BigFloat (1, 2 and 3)
#     method    TwoPathDavidson end to end, both ways (4)
#     inverted  ShiftInvertDavidson without rule parts, both ways (4)
#     long      TwoPathDavidson with a package side of many rows
#     longCoupled   the same with couplings (5)
#     deep      a shift with many entries of the diagonal below it (5)
#     coupled   couplings on the package side, below and above the dense
#               solve's rows (5)
#     most      more free rows than the dense solve takes, most of them
#               raised (5)
#     stiff     a stiff core on the package side
#     single    single precision (5)
#     sign      the counts of PreconditionedLanczos's sign (6)
#
# Each writes its table, tab-separated, one line an instance (or a
# question), to `$MERGED_DAVIDSON_OUT/MODE.tsv` as it goes and prints a
# summary. Errors are in units of ε times the solution's norm, or times
# ‖A‖ where they are an eigenvalue's. Times are in milliseconds.
include(joinpath(@__DIR__, "references.jl"))
using Quadratics: _countBelow, _packageSolve, _packageQuadratic, blockPlan
const LeastEigen = MergedDavidson.MergedEigen

# =============================================================================
# One question, answered every way
# =============================================================================

# The shifted systems of the package side `Qy`: the package's, or with
# `options` the merged points'.
bordered(Qy, method)::_ShiftedSystems =
    _ShiftedSystems(Qy, method, Workspace(), blockPlan(Qy; path = :whole))
function merged(Qy, method; options...)::_ShiftedSystems
    systems = onMergedPoints(() -> _ShiftedSystems(Qy, method, Workspace());
                             options...)
    systems.pairs isa _MergedPairs || error("no merged points were made")
    return systems
end

# Where a shift lies in the diagonal d: the entries below it, those within
# a factor `FACTOR` of it (of its sign), and those that a shifted entry of
# the largest one's `FACTOR`-th part leaves.
const FACTOR = 16
function placed(d::AbstractVector, σ::Real)::NamedTuple
    apart = abs.(d .- σ)
    return (; rows = length(d), under = count(<(σ), d),
            within = count(x -> 1 / FACTOR <= x / σ <= FACTOR, d),
            close = count(<=(maximum(apart) / FACTOR), apart))
end

# f(), or what it threw.
function guarded(f)::Any
    try
        return f()
    catch err
        err isa InterruptException && rethrow()
        return err
    end
end

# The solve of B and the count at σ by the systems of `kind`; the systems
# are made new for the question, so that no question is helped by the one
# before.
function answered(Qy, method, B, σ, reference, exact::Int, T; options...
                  )::NamedTuple
    systems = isempty(options) ? bordered(Qy, method) :
              merged(Qy, method; options...)
    found = guarded(() -> _packageSolve(systems, Qy, B, σ, Workspace()))
    found isa Exception &&
        return (; error = NaN, judge = :threw, raised = 0, grams = 0,
                point = nameof(typeof(found)))
    count_, Z = found
    pairs = systems.pairs
    onPoints = pairs isa _MergedPairs
    at = onPoints ? pairs.last.point : nothing
    done = at === nothing || at isa Symbol ? (;) : at.done
    return (; error = Z === nothing ? NaN : solveError(Z, reference, T),
            judge = judged(count_, exact), raised = get(done, :raised, 0),
            grams = get(done, :grams, 0),
            point = !onPoints ? :bordered : at isa Symbol ? at :
                    nameof(typeof(at)))
end

# The count alone below σ by the point's own certificate, and the further
# one named (`eliminated`, `escalate`).
function counted(Qy, method, σ, exact::Int; options...)::Symbol
    systems = merged(Qy, method; options...)
    found = guarded(() -> _countBelow(systems, σ))
    return found isa Exception ? :threw : judged(found, exact)
end

# One question in every way, as a line of a table.
function questioned(Qy, method, B, σ, reference, T)::NamedTuple
    σ = real(T)(σ)
    exact = reference.below(σ)
    X = reference.solve(σ, B)
    ways = (b = answered(Qy, method, B, σ, X, exact, T),
            m = answered(Qy, method, B, σ, X, exact, T; amplification = 16),
            i = answered(Qy, method, B, σ, X, exact, T; amplification = Inf),
            r = answered(Qy, method, B, σ, X, exact, T; rounds = 1))
    gaps = abs.(reference.values .- big(σ))
    condition = Float64(maximum(gaps) / minimum(gaps))
    own = counted(Qy, method, σ, exact; eliminated = false, escalate = false)
    eliminated = counted(Qy, method, σ, exact; escalate = false)
    dense = counted(Qy, method, σ, exact; eliminated = false)
    return (; exact, condition, bOff = ways.b.error, mOff = ways.m.error,
            iOff = ways.i.error, rOff = ways.r.error,
            bJudge = ways.b.judge, own, eliminated, dense,
            all = ways.m.judge, inf = ways.i.judge, point = ways.m.point,
            raised = ways.m.raised, iRaised = ways.i.raised,
            grams = ways.m.grams, iGrams = ways.i.grams)
end

# The errors of the solves in a table: the bordered systems', the points',
# those with the guard's bound at Inf, and those with a round.
const OFFS = (:bOff, :mOff, :iOff, :rOff)

# How many of a table's rows have each value of the columns `of`, by `by`.
function tally(table::Table, by::Tuple, of::Tuple)::Nothing
    keysOf(row) = map(k -> getfield(row, k), by)
    for key in unique(keysOf.(table.rows)), column in of
        rows = [row for row in table.rows if keysOf(row) == key]
        found = [getfield(row, column) for row in rows]
        println(join(shown.(key), '\t'), '\t', column, '\t',
                join(["$v: $(count(==(v), found))" for v in unique(found)],
                     ", "))
    end
    flush(stdout)
    return nothing
end

# =============================================================================
# 1 to 3: what the method asks, and the answers
# =============================================================================

# Every question of the method on the instances, and each distinct one
# (package side, shift, right-hand sides) answered again.
function ask()::Nothing
    asked, answers = Table("ask"), Table("answers")
    for instance in testInstances()
        (; name, seed, T, q) = instance
        method = TwoPathDavidson(T)
        _, trace = traced(() -> definiteCheck(q; method))
        references = IdDict{Any, NamedTuple}()
        seen = Set{Any}()
        for a in trace
            Qy = a.systems.q
            place = placed(Quadratics._rowsDiagonal(Qy), a.σ)
            columns = a.rhs === nothing ? 0 : size(a.rhs, 2)
            deflated = a.asker === :_deflatedRoot
            record!(asked, (; name, seed, T, asker = a.asker, a.σ, place...,
                            columns, solved = a.solved))
            key = (objectid(Qy), a.σ)
            (a.rhs === nothing || key in seen) && continue
            push!(seen, key)
            reference = get!(() -> packageReference(Qy), references, Qy)
            record!(answers, merge(
                (; name, seed, T, asker = a.asker, a.σ, place..., columns,
                 coupled = Qy.couplings !== nothing, deflated),
                questioned(Qy, method, a.rhs, a.σ, reference, T)))
        end
    end
    println("what is asked")
    summarize(asked, (:asker,), (:rows, :under, :within, :close, :columns))
    println("the answers")
    of = (:condition, OFFS..., :raised, :iRaised,
          :grams, :iGrams)
    judges = (:bJudge, :own, :eliminated, :dense, :all, :inf)
    summarize(answers, (:asker,), of)
    summarize(answers, (:coupled, :point), of)
    summarize(answers, (:name, :T), of)
    tally(answers, (:coupled,), (judges..., :point))
    tally(answers, (:asker,), judges)
    return nothing
end

# =============================================================================
# 4: the methods end to end
# =============================================================================

# The least of `RUNS` times of each of the two ways, taken alternately, in
# milliseconds, after one run of each to compile.
const RUNS = 5
function alternately(f, g)::Tuple{Float64, Float64}
    f(); g()
    times = [(@elapsed(f()), @elapsed(g())) for _ in 1:RUNS]
    return 1e3 * minimum(first, times), 1e3 * minimum(last, times)
end

# What a run of the method took and gave, beside λ_min (`exact`, nothing
# where there is no reference) in units of ε‖A‖.
function outcome(q, method, exact, normA, T, prefix::String)::NamedTuple
    found = guarded(() -> traced(() -> definiteCheck(q; method)))
    names = Symbol.(prefix .* ("Status", "Error", "Iterations", "Products",
                               "Solves", "Counts", "Open", "Residual",
                               "Holds"))
    if found isa Exception
        println("FAILURE: ", sprint(showerror, found))
        flush(stdout)
        return NamedTuple{names}((:threw, NaN, 0, 0, 0, 0, 0, NaN, false))
    end
    result, trace = found
    unit = big(ε(T)) * big(normA)
    lo, hi = result.bracket
    # (To a product's rounding, as the method claims it: `rounding` of the
    # rows.)
    holds = exact === nothing ? missing :
            lo - q.n * unit <= exact <= hi + q.n * unit
    return NamedTuple{names}((
        result.status, exact === nothing ? NaN :
        Float64(abs(big(result.λ) - exact) / unit), result.iterations,
        result.products, count(a -> a.rhs !== nothing, trace),
        count(a -> a.rhs === nothing, trace),
        count(a -> !Quadratics._isCertain(a.count), trace), result.residual,
        holds))
end

# The method on q as it is, on merged points, and on merged points with the
# guard's bound at Inf or with one round of correction, as one line's
# columns. `times`: whether to time.
function besides(q, method, T; exact = nothing, times::Bool = true
                 )::NamedTuple
    normA = Float64(Quadratics.normBound(q))
    check() = definiteCheck(q; method)
    row = merge(outcome(q, method, exact, normA, T, "b"),
                onMergedPoints(() -> outcome(q, method, exact, normA, T,
                                             "m")),
                onMergedPoints(() -> outcome(q, method, exact, normA, T,
                                             "i"); amplification = Inf),
                onMergedPoints(() -> outcome(q, method, exact, normA, T,
                                             "r"); rounds = 1))
    times || return row
    bTime, mTime = alternately(check, () -> onMergedPoints(check))
    return merge(row, (; bTime, mTime, ratio = mTime / bTime))
end

leastOf(q)::BigFloat = first(hermitianEigen(
    JuliaBackend(), denseRuleA(q; W = BigFloat))[1])

const OUTCOMES = (:bError, :mError, :bIterations, :mIterations, :bProducts,
                  :mProducts, :bSolves, :mSolves, :bCounts, :mCounts, :bOpen,
                  :mOpen, :rError, :rIterations, :rProducts)
const TIMED = (:bTime, :mTime, :ratio)
const STATUSES = (:bStatus, :mStatus, :iStatus, :rStatus)
const HOLDS = (:bHolds, :mHolds, :iHolds, :rHolds)

function method()::Nothing
    table = Table("method")
    for (; name, seed, T, q) in testInstances()
        record!(table, merge((; name, seed, T, n = q.n), besides(
            q, TwoPathDavidson(T), T; exact = leastOf(q))))
    end
    summarize(table, (:name,), (OUTCOMES..., TIMED...))
    summarize(table, (:T,), (OUTCOMES..., :iError, :iIterations, TIMED...))
    tally(table, (:name,), (STATUSES..., HOLDS...))
    return nothing
end

# ShiftInvertDavidson on programs without rule parts (`mergedProgram` with
# the least eigenvalue placed: `programAt` of the least eigenvalue's
# references).
function inverted()::Nothing
    table = Table("inverted")
    seed = 35_000
    for n in (48, 300), T in TYPES, stiffness in (1.0, 1e8),
        least in (1e-2, 1e-8, -1e-2)
        seed += 1
        q, exact, _ = programAt(Xoshiro(seed), T, n, least; stiffness)
        record!(table, merge((; seed, n, T, stiffness, least), besides(
            q, ShiftInvertDavidson(T), T; exact)))
    end
    summarize(table, (:n,), (OUTCOMES..., :iError, TIMED...))
    tally(table, (:n,), (STATUSES..., HOLDS...))
    return nothing
end

# A package side of many rows: no reference; the two results beside each
# other in ε‖A‖.
long()::Nothing = longer("long", (100, 1000, 10_000), (4, 20); seed = 36_000)
# The same with couplings, on more rows than the dense solve takes: no way
# of the points certifies a count there.
longCoupled()::Nothing = longer("longCoupled", (300, 1000), (4,);
                                seed = 42_000, couplings = true)
function longer(name::String, sizes, ranks; seed::Integer, options...
                )::Nothing
    table = Table(name)
    for rows in sizes, T in TYPES, rank in ranks
        seed += 1
        q = longInstance(seed, T, rows; rank, options...)
        Qmethod = TwoPathDavidson(T)
        line = besides(q, Qmethod, T)
        λ, μ = definiteCheck(q; method = Qmethod).λ,
               onMergedPoints(() -> definiteCheck(q; method = Qmethod)).λ
        apart = abs(λ - μ) / (ε(T) * Quadratics.normBound(q))
        record!(table, merge((; seed, rows, T, rank, apart), line))
    end
    summarize(table, (:rows, :rank), (:apart, OUTCOMES[3:end]..., TIMED...))
    tally(table, (:rows,), STATUSES)
    return nothing
end

# =============================================================================
# 5: the limits
# =============================================================================

# One question timed: a count and a solve at σ by each way, milliseconds.
function questionTimes(Qy, method, B, σ)::NamedTuple
    asked(make) = () -> _packageSolve(make(), Qy, B, σ, Workspace())
    b, m = alternately(asked(() -> bordered(Qy, method)),
                       asked(() -> merged(Qy, method)))
    _, i = alternately(() -> nothing, asked(
        () -> merged(Qy, method; amplification = Inf)))
    return (; bTime = b, mTime = m, iTime = i)
end

# The package side of a long instance at a shift with a given part of its
# diagonal below: half-way between two entries, or one off either end.
function between(d::AbstractVector, under::Integer)::Real
    sorted = sort(d)
    under == 0 && return first(sorted) - 1
    under == length(d) && return last(sorted) + 1
    return (sorted[under] + sorted[under+1]) / 2
end
function limited(name::String, sizes, parts; types = TYPES, seed::Integer,
                 options...)::Nothing
    table = Table(name)
    for rows in sizes, T in types, part in parts
        seed += 1
        Qy = _packageQuadratic(longInstance(seed, T, rows; options...))
        σ = real(T)(between(Quadratics._rowsDiagonal(Qy),
                            round(Int, part * rows)))
        B = rnd(Xoshiro(seed), T, rows, 4)
        method = TwoPathDavidson(T)
        reference = packageReference(Qy)
        record!(table, merge((; seed, rows, T, part,
                              under = count(<(σ),
                                            Quadratics._rowsDiagonal(Qy))),
                             questioned(Qy, method, B, σ, reference, T),
                             questionTimes(Qy, method, B, σ)))
    end
    summarize(table, (:rows, :part), (
        :condition, OFFS..., :raised, :iRaised, :grams, :bTime, :mTime,
        :iTime))
    tally(table, (:rows, :part), (:bJudge, :own, :eliminated, :dense, :all,
                                  :point))
    return nothing
end
deep()::Nothing =
    limited("deep", (100, 240), (0.0, 0.1, 0.5, 0.9, 1.0); seed = 37_000)
coupled()::Nothing =
    limited("coupled", (60, 240, 330), (0.0, 0.1, 0.5);
                    seed = 38_000, couplings = true)
most()::Nothing =
    limited("most", (330,), (0.1, 0.5, 0.9, 1.0); seed = 39_000)

# A stiff core: one more column over the package side's rows and the rule's,
# at the stiffness given.
function stiff()::Nothing
    table = Table("stiff")
    seed = 40_000
    for T in TYPES, stiffness in (1e4, 1e8, 1e12), shape in RULE_SHAPES[1:3]
        seed += 1
        rng = Xoshiro(seed)
        extra(sizes) = [LowRank(rnd(rng, T, sum(sizes), 1), zeros(T, 1),
                                fill(T(stiffness), 1, 1))]
        q = ruleQuadratic(rng, T; shape..., m = 10, factorization = false,
                          preconditioner = :diagonal, shift = 3.0, extra)
        method = TwoPathDavidson(T)
        line = besides(q, method, T; exact = leastOf(q))
        _, trace = traced(() -> definiteCheck(q; method))
        solves = [a for a in trace if a.rhs !== nothing]
        a = last(solves)
        answer = questioned(a.systems.q, method, a.rhs, a.σ,
                            packageReference(a.systems.q), T)
        record!(table, merge((; seed, T, stiffness,
                              coupled = a.systems.q.couplings !== nothing),
                             answer, (; line...)))
    end
    summarize(table, (:stiffness,), (
        :condition, OFFS..., OUTCOMES..., TIMED...))
    tally(table, (:stiffness,), (:bJudge, :own, :eliminated, :all,
                                 STATUSES..., HOLDS...))
    return nothing
end

function single()::Nothing
    table = Table("single")
    seed = 41_000
    for T in (Float32, ComplexF32), shape in RULE_SHAPES,
        shift in (0.0, 8.0)
        seed += 1
        q = ruleQuadratic(Xoshiro(seed), T; shape..., m = 10,
                          factorization = false, preconditioner = :diagonal,
                          shift)
        record!(table, merge((; seed, T, n = q.n), besides(
            q, TwoPathDavidson(T), T; exact = leastOf(q))))
    end
    summarize(table, (:T,), (OUTCOMES..., :iError, TIMED...))
    tally(table, (:T,), (STATUSES..., HOLDS...))
    return nothing
end

# =============================================================================
# 6: the counts of Lanczos's sign
# =============================================================================

# The family of the sign's tests (test/test_solve.jl, "the sign by
# structured counts"): one column under a diagonal far below ‖A‖, its first
# entry as the others, lowered or negated, and the counts at both ends of
# the window, by the bordered systems of `_signSystems` and by the points.
function sign_()::Nothing
    table = Table("sign")
    method = PreconditionedLanczos()
    for n in (12, 300), (kind, first_) in ((:definite, 1.0),
                                           (:lowered, 2.5e-4),
                                           (:negated, -0.25)),
        power in (-19, -16, -13, -10, -7, -4, -1, 2)
        d = fill(4 * 10.0^power, n)
        d[1] *= first_
        q = Quadratic(n; D = d,
                      lowRank = LowRank(collect(1.0:n) .* 2.0^20, 0.0))
        window = method.singularTolerance * maximum(abs, d)
        systems = Quadratics._signSystems(method, q, Workspace())
        exact = exactCounts(q)
        for σ in (window, -window)
            truth = exact(σ)
            way(eliminated, escalate) = guarded() do
                points = LeastEigen._pointsOf(q, nothing, 16, escalate;
                                         eliminated)
                judged(LeastEigen._countAt!(
                    points, LeastEigen._pointAt!(points, σ), σ), truth)
            end
            record!(table, (; n, kind, δ = 4 * 10.0^power,
                            end_ = σ > 0 ? :above : :below, truth,
                            bJudge = judged(_countBelow(systems, σ), truth),
                            own = way(false, false),
                            eliminated = way(true, false),
                            dense = way(false, true)))
        end
    end
    tally(table, (:n, :kind), (:bJudge, :own, :eliminated, :dense))
    return nothing
end

const DAVIDSON_MODES = Dict(
    "ask" => ask, "method" => method, "inverted" => inverted, "long" => long,
    "longCoupled" => longCoupled,
    "deep" => deep, "coupled" => coupled, "most" => most, "stiff" => stiff,
    "single" => single, "sign" => sign_)
setprecision(BigFloat, 256) do
    for mode in ARGS
        haskey(DAVIDSON_MODES, mode) ||
            error("$mode is none of $(keys(DAVIDSON_MODES))")
        println("===== ", mode)
        flush(stdout)
        # (A mode that fails says so and leaves the others to run.)
        failed = guarded(DAVIDSON_MODES[mode])
        failed isa Exception &&
            println("FAILURE of $mode: ", sprint(showerror, failed))
    end
end
println("DONE")
