# The measurements of the merged points' least eigenvalue beside
# DirectEigen's (README.md has the tables). From the repository's root, in
# an environment with the test dependencies:
#
#     julia --project=ENV --threads=2 experimental/mergedEigen/measure.jl MODES
#
# with MODES any of
#     programs   the points taken, the errors of λ and the brackets, on
#                programs with the least eigenvalue placed (1 and 2)
#     walls      the same on the tests' subset-sum Lagrangians at the wall
#     longWalls  the same at more rows, and with a wall's span named
#     inside     shifts inside the diagonal's spectrum (3a)
#     deeper     points at shifts deeper inside it than the search goes
#     reach      the certificate's reach at many rows (3b)
#     farBelow   the diagonal far below the norm (3d)
#     remedy     the search with open counts taken by the diagonal first
#     remedyWalls  the same on the walls of the largest columns
#     guards     the bound of the points' guard
#     others     couplings and rule parts (3c)
#     times      times beside DirectEigen (4)
#     enclosure  the enclosure below the working precision (5: W31)
#
# Each writes its table, tab-separated, one line an instance, to
# `$MERGED_EIGEN_OUT/MODE.tsv` as it goes and prints a summary. Every
# instance has a seed of its own, which is in its line. Errors, widths and
# misses are in units of ε times the scale (the diagonal's largest entry);
# `miss`: how far the reference lies outside the bracket, zero inside.
include(joinpath(@__DIR__, "references.jl"))
using Statistics: median

# A table that is written line by line, its columns the first line's.
mutable struct Table
    file::IOStream
    rows::Vector{NamedTuple}
end
Table(name::String)::Table = Table(open(joinpath(SCRATCH, "$name.tsv"), "w"),
                                   NamedTuple[])
shown(x)::String = x isa AbstractFloat ? @sprintf("%.3g", x) : string(x)
function record!(table::Table, row::NamedTuple)::Nothing
    isempty(table.rows) && println(table.file, join(keys(row), '\t'))
    push!(table.rows, row)
    println(table.file, join(shown.(values(row)), '\t'))
    flush(table.file)
    return nothing
end

# A summary: for each group of rows by the columns `by`, their number and
# the median and the largest of each of the columns `of`.
function summarize(table::Table, by::Tuple, of::Tuple)::Nothing
    keysOf(row) = map(k -> getfield(row, k), by)
    println(join(string.(by), '\t'), "\trows\t",
            join(string.(of) .* " (median, most)", '\t'))
    for key in unique(keysOf.(table.rows))
        rows = [row for row in table.rows if keysOf(row) == key]
        cells = map(of) do column
            found = [Float64(getfield(row, column)) for row in rows]
            filter!(!isnan, found)
            isempty(found) ? "-" :
            shown(median(found)) * ", " * shown(maximum(found))
        end
        println(join(shown.(key), '\t'), '\t', length(rows), '\t',
                join(cells, '\t'))
    end
    flush(stdout)
    return nothing
end

# DirectEigen's and the merged points' results on q as one line's columns.
# DirectEigen's `iterations` are its search's counts; the ends of its
# bracket take two more at the least and its eigenvector a system more.
# `naive`: the merged points asked for DirectEigen's own resolution
# whatever their certificates resolve.
function compared(q, exact::BigFloat, scale::Real, T; naive::Bool = true,
                  wall = nothing)::NamedTuple
    direct = definiteCheck(q; method = DirectEigen(T), wall)
    d = beside(direct, exact, scale, T)
    row = (; dCounts = direct.iterations, dError = d.error, dWidth = d.width,
           dMiss = d.misses, dStatus = direct.status,
           dResidual = direct.residual, dNegative = direct.negativeCount)
    return merge(row, mergedColumns(q, exact, scale, T, "m"; wall),
                 naive ? mergedColumns(q, exact, scale, T, "n"; wall,
                                       reach = false) : (;))
end
function mergedColumns(q, exact::BigFloat, scale::Real, T, prefix::String;
                       options...)::NamedTuple
    names = ("Points", "Grams", "Counts", "Dense", "Open", "Raised", "Error",
             "Width", "Miss", "Status", "Resolved", "Residual", "Negative")
    result = try
        mergedEigen(q; options...)
    catch err
        err isa InterruptException && rethrow()
        println("FAILURE on n = $(q.n): ", sprint(showerror, err))
        flush(stdout)
        :threw
    end
    values = if result isa Symbol
        (0, 0, 0, 0, 0, 0, NaN, NaN, NaN, result, false, NaN, nothing)
    else
        m, b = result.details.merged, beside(result, exact, scale, T)
        (m.points, m.grams, result.iterations, m.denseCounts, m.open,
         m.raised, b.error, b.width, b.misses, result.status, m.resolved,
         result.residual, result.negativeCount)
    end
    return NamedTuple{Symbol.(prefix .* names)}(values)
end

const TYPES = (Float64, ComplexF64)
const LEASTS = (1e-2, 1e-5, 1e-8, 1e-11, -1e-2, -1e-8)

# -----------------------------------------------------------------------------
# 1 and 2: the points, the errors and the brackets
# -----------------------------------------------------------------------------

function programs()::Nothing
    table = Table("programs")
    seed = 1000
    for n in (48, 300, 1000, 4000), T in TYPES, equalities in (0, 2),
        stiffness in (n < 4000 ? (1.0, 1e4, 1e8) : (1e4,)), least in LEASTS
        seed += 1
        q, exact, scale = programAt(Xoshiro(seed), T, n, least; stiffness,
                                    equalities)
        record!(table, merge((; seed, n, T, equalities, stiffness, least),
                             compared(q, exact, scale, T)))
    end
    of = (:dCounts, :mPoints, :nPoints, :dError, :mError, :dWidth, :mWidth,
          :nWidth)
    println("by n"); summarize(table, (:n,), of)
    println("by n and least"); summarize(table, (:n, :least), of)
    println("by n and stiffness"); summarize(table, (:n, :stiffness), of)
    println("misses and statuses")
    summarize(table, (:n, :dStatus, :mStatus, :mResolved),
              (:dMiss, :mMiss, :nMiss, :mDense, :mOpen, :nOpen, :mRaised))
    return nothing
end

# -----------------------------------------------------------------------------
# The walls
# -----------------------------------------------------------------------------

# Level one of subset sum (test/helpers.jl, `levelOne`) on n coordinates at
# graded multipliers, the binary family's tuned by DirectEigen until the
# least eigenvalue is about `target` of the scale: `wallCase`, whose exact
# reference is dense, for more rows. The reference is of what comes out.
function levelOneAt(seed::Int, T, n::Int, target::Real)::Tuple
    rng = Xoshiro(seed)
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1;
                                   l = 2.0, u = 5.0)
    λ = vcat(1.0, 10.0 .^ (rand(rng, 5) .* 10 .- 9))
    L = Lagrangian(objective, families; multipliers = λ, evalSlots = 1)
    function at(λ₁)
        m = multipliers(L, 1)
        m[1] = λ₁
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        q = quadratic(L, 1)
        return q, definiteCheck(q), maximum(abs, Array(q.D.diag))
    end
    lo, hi = -1e3, 1e9
    for _ in 1:100
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        _, check, scale = at(mid)
        check.λ > target * scale ? (hi = mid) : (lo = mid)
    end
    return at(hi)
end

function walls()::Nothing
    table = Table("walls")
    targets = (1e-5, 1e-8, 1e-11, -1e-8)
    kinds = ((:levelOne, (;)), (:large, (; large = true)),
             (:fold, (; fold = true)), (:lifted, (; lifted = true)),
             (:complexLift, (; complexLift = true)))
    for (kind, options) in kinds, target in targets, seed in 1:10
        T = Float64
        q, _, values, dMax = wallCase(seed, T; target, options...)
        record!(table, merge((; kind, seed, n = q.n, target),
                             compared(q, BigFloat(values[1]), Float64(dMax),
                                      real(eltype(q)))))
    end
    summarizeWalls(table)
    return nothing
end

function longWalls()::Nothing
    table = Table("longWalls")
    for n in (100, 1000), target in (1e-5, 1e-8, 1e-11, -1e-8), seed in 1:3
        q, check, dMax = levelOneAt(seed, Float64, n, target)
        exact = exactLeast(q; near = check.λ, width = 1e-13 * dMax)
        record!(table, merge((; kind = :levelOneLong, seed, n, target),
                             compared(q, exact, dMax, Float64)))
    end
    # A wall's span named: the least eigenvector as DirectEigen gives it,
    # and the same turned by a thousandth.
    for n in (48, 300, 1000), T in TYPES, equalities in (0, 2),
        target in (1e-5, 1e-11, -1e-8), turn in (0.0, 1e-3)
        seed = 5000 + length(table.rows)
        rng = Xoshiro(seed)
        q, exact, scale = programAt(rng, T, n, target; equalities)
        w = definiteCheck(q).w
        wall = w .+ turn .* normalize(rnd(rng, T, n))
        kind = turn == 0 ? :named : :namedTurned
        record!(table, merge((; kind, seed, n, target),
                             compared(q, exact, scale, T; wall)))
    end
    summarizeWalls(table)
    return nothing
end

function summarizeWalls(table::Table)::Nothing
    of = (:dCounts, :mPoints, :nPoints, :dError, :mError, :dWidth, :mWidth,
          :dMiss, :mMiss)
    println("by kind and n"); summarize(table, (:kind, :n), of)
    println("statuses")
    summarize(table, (:kind, :dStatus, :mStatus, :mResolved),
              (:n, :mDense, :mOpen, :mRaised))
    return nothing
end

# -----------------------------------------------------------------------------
# 3: the limits
# -----------------------------------------------------------------------------

# The least eigenvalue inside a graded diagonal's spectrum (cores of one
# sign), and points at shifts deeper inside it than the search goes: how
# many rows lie below the shift, how many the point raises, whether it is
# made and whether its count is certified.
function inside(sizes = (100, 300, 1000))::Nothing
    table = Table("inside")
    seed = 24 * findfirst(==(first(sizes)), (100, 300, 1000)) + 6975
    for n in sizes, decades in (1, 6, 12),
        (families, width) in ((1, 2), (3, 2), (3, 8), (4, 20)),
        equalities in (0, 2)
        seed += 1
        # (The reference costs n columns² a count in BigFloat: minutes at
        # 80 columns and 300 rows, the most that is run.)
        n * (families * width)^2 <= 2_000_000 || continue
        q, exact, scale = programAt(Xoshiro(seed), Float64, n, 1e-5;
                                    decades, families, width, negative = 0,
                                    equalities, digits = 24)
        rows = count(<(exact), big.(q.D.diag))
        record!(table, merge((; seed, n, decades, columns = families * width,
                              equalities, rows),
                             compared(q, exact, scale, Float64;
                                      naive = false),
                             mergedColumns(q, exact, scale, Float64, "e";
                                           amplification = Inf,
                                           eliminated = true)))
    end
    of = (:rows, :mRaised, :dCounts, :mPoints, :mGrams, :dError, :mError,
          :dWidth, :mWidth, :mMiss, :ePoints, :eError, :eWidth, :eMiss)
    println("the least eigenvalue inside the diagonal's spectrum")
    summarize(table, (:columns, :n), of)
    summarize(table, (:decades, :dStatus, :mStatus), of)
    return nothing
end

function deeper()::Nothing
    deeper = Table("deeper")
    for n in (300, 1000), columns in (6, 60), below in
        (0, 1, 5, 10, 20, 50, 100, 200, 400, 600, 900)
        below < n || continue
        seed = 8000 + columns
        q = mergedProgram(Xoshiro(seed), Float64, n; families = 3,
                          width = columns ÷ 3, decades = 1, stiffness = 1e4)
        d = sort(q.D.diag)
        σ = below == 0 ? d[1] / 2 : (d[below] + d[below+1]) / 2
        exact = exactCounts(q)(σ)
        points = MergedEigen._pointsOf(q, nothing, 16, false)
        seconds = @elapsed point = MergedEigen._pointAt!(points, σ)
        count_ = MergedEigen._countAt!(points, point, σ)
        sound = count_.low <= exact <= count_.high
        most = point isa Symbol ? point : Symbol(point.done.setup, :_,
                                                 point.done.factor)
        record!(deeper, (; seed, n, columns, below, exact,
                         raised = points.raised, grams = points.grams,
                         point = most, low = count_.low, high = count_.high,
                         sound, seconds))
        println(join(shown.(values(last(deeper.rows))), '\t'))
        flush(stdout)
    end
    return nothing
end

# A program with its least eigenvalue near `least` of the scale, placed by
# DirectEigen (to its own error), for as many rows as memory allows.
function programNear(rng, T, n, least; options...)::Tuple
    start = mergedProgram(rng, T, n; decades = 0, stiffness = 1e4,
                          negative = 1, options...)
    λ₀ = definiteCheck(start).λ
    shift = least * (maximum(start.D.diag) - λ₀) / (1 - least) - λ₀
    q = Quadratic{T}(n; b = start.b, D = Diagonal(start.D.diag .+ shift),
                     lowRank = start.lowRank, completeSquares = false)
    return q, maximum(abs, q.D.diag)
end

# The search with the count by the diagonal first in place of an open one
# (`eliminated`), on the programs of the same seeds as `programs`.
function remedy()::Nothing
    table = Table("remedy")
    seed = 1000
    for n in (48, 300, 1000, 4000), T in TYPES, equalities in (0, 2),
        stiffness in (n < 4000 ? (1.0, 1e4, 1e8) : (1e4,)), least in LEASTS
        seed += 1
        (isodd(seed) && n > 48) || continue
        q, exact, scale = programAt(Xoshiro(seed), T, n, least; stiffness,
                                    equalities)
        r = mergedEigen(q; eliminated = true)
        taken = r isa Symbol ? -1 : r.details.merged.eliminations
        record!(table, merge((; seed, n, T, equalities, stiffness, least,
                              eTaken = taken),
                             mergedColumns(q, exact, scale, T, "e";
                                           eliminated = true)))
    end
    of = (:ePoints, :eCounts, :eTaken, :eOpen, :eError, :eWidth, :eMiss)
    summarize(table, (:n, :eStatus, :eResolved), of)
    summarize(table, (:n, :least), of)
    return nothing
end

# The same on the Lagrangians of `walls` whose columns are the largest.
function remedyWalls()::Nothing
    table = Table("remedyWalls")
    for target in (1e-5, 1e-8, 1e-11, -1e-8), seed in 1:10
        q, _, values, dMax = wallCase(seed, Float64; target, large = true)
        record!(table, merge((; seed, n = q.n, target),
                             mergedColumns(q, BigFloat(values[1]),
                                           Float64(dMax), Float64, "e";
                                           eliminated = true)))
    end
    summarize(table, (:target, :eStatus, :eResolved),
              (:ePoints, :eOpen, :eError, :eWidth, :eMiss))
    return nothing
end

# The bound that a point's guard holds its rows to (`amplification`): 16 is
# the merged solve's, and Inf raises only the rows whose entry is not
# positive or not told from zero.
function guards()::Nothing
    table = Table("guards")
    seed = 1000
    for n in (48, 300, 1000), T in TYPES, equalities in (0, 2),
        stiffness in (1.0, 1e4, 1e8), least in LEASTS
        seed += 1
        (seed % 4 == 0 && n > 48) || continue
        q, exact, scale = programAt(Xoshiro(seed), T, n, least; stiffness,
                                    equalities, digits = 24)
        for amplification in (16, 1e6, Inf)
            record!(table, merge((; seed, n, T, equalities, stiffness, least,
                                  amplification),
                                 mergedColumns(q, exact, scale, T, "m";
                                               amplification)))
        end
    end
    of = (:mPoints, :mGrams, :mOpen, :mRaised, :mError, :mWidth, :mMiss,
          :mResidual)
    summarize(table, (:n, :amplification), of)
    summarize(table, (:least, :amplification), of)
    return nothing
end

# The certified count below zero as the least eigenvalue nears it, at many
# rows, and the bracket that the search closes to. The bracket is checked
# by two exact counts, at its ends. (No row is raised for the guard's sake,
# `amplification = Inf`: README.md, "Many rows".)
function reach()::Nothing
    table = Table("reach")
    T = Float64
    for n in (1000, 10_000, 100_000, 1_000_000)
        for least in (1e-4, 1e-6, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13)
            seed = 9000 + length(table.rows)
            q, scale = programNear(Xoshiro(seed), T, n, least)
            points = MergedEigen._pointsOf(q, nothing, Inf, false)
            zero_ = MergedEigen._countAt!(
                points, MergedEigen._pointAt!(points, 0.0), 0.0)
            c = points.last === nothing ? nothing :
                Quadratics._countModel(points.last)
            bordered = definiteCheck(q; method = InertiaCount(T))
            row = (; seed, n, least,
                   interval = c === nothing ? NaN : c.c,
                   mergedZero = "$(zero_.low)..$(zero_.high)",
                   bordered = bordered.status,
                   reformed = bordered.reformations)
            if least in (1e-6, 1e-10)
                unit = ε(T) * scale
                m = mergedEigen(q; amplification = Inf)
                e = mergedEigen(q; amplification = Inf, eliminated = true)
                d = definiteCheck(q; method = DirectEigen(T))
                below = exactCounts(q)
                holds(r) = below(r.bracket[1]) == 0 && below(r.bracket[2]) > 0
                wide(r) = Float64((big(r.bracket[2]) - r.bracket[1]) / unit)
                row = merge(row, m isa Symbol ?
                    (; mPoints = 0, mOpen = 0, mWidth = NaN, mHolds = false) :
                    (; mPoints = m.details.merged.points,
                     mOpen = m.details.merged.open, mWidth = wide(m),
                     mHolds = holds(m)),
                    e isa Symbol ?
                    (; ePoints = 0, eTaken = 0, eWidth = NaN,
                     eHolds = false) :
                    (; ePoints = e.details.merged.points,
                     eTaken = e.details.merged.eliminations,
                     eWidth = wide(e), eHolds = holds(e)),
                    (; dCounts = d.iterations, dWidth = wide(d),
                     dHolds = holds(d), dStatus = d.status,
                     apart = m isa Symbol ? NaN :
                             Float64(abs(big(m.λ) - d.λ) / unit)))
            else
                row = merge(row, (; mPoints = -1, mOpen = -1, mWidth = NaN,
                                  mHolds = "-", ePoints = -1, eTaken = -1,
                                  eWidth = NaN, eHolds = "-", dCounts = -1,
                                  dWidth = NaN, dHolds = "-", dStatus = "-",
                                  apart = NaN))
            end
            record!(table, row)
            println(join(shown.(values(row)), '\t'))
            flush(stdout)
        end
    end
    return nothing
end

# The family of the tests' signs below the norm's rounding
# (test/test_solve.jl): one column s = 2²⁰(1, …, n) beside the diagonal δ,
# whose first entry is δ too, lowered or negated, for δ from 10⁻¹⁹ to 10¹⁰,
# so that ‖A‖/d_max runs over some thirty decades. `off`: by how much the
# farther end of the bracket lies from the exact λ_min, in ε·d_max and in
# ε‖A‖ (the stress campaign asks 10³ε·d_max of DirectEigen's).
function farBelow()::Nothing
    table = Table("farBelow")
    T = Float64
    for n in (12, 300), (kind, first_) in ((:definite, 1.0),
                                           (:lowered, 2.5e-4),
                                           (:negated, -0.25)),
        power in (-19, -16, -13, -10, -7, -4, -1, 2, 5, 8, 10)
        d = fill(4 * 10.0^power, n)
        d[1] *= first_
        q = Quadratic(n; D = d, lowRank = LowRank(
                          collect(1.0:n) .* 2.0^20, 0.0))
        scale = maximum(abs, d)
        normA = Float64(sum(g -> sum(abs2, g.U), q.lowRank)) + scale
        exact = exactLeast(q; near = 0, width = scale)
        off(r) = Float64(max(abs(big(r.bracket[1]) - exact),
                             abs(big(r.bracket[2]) - exact)) / ε(T))
        direct = definiteCheck(q; method = DirectEigen(T))
        merged = mergedEigen(q)
        ends = merged isa Symbol ? NaN : off(merged)
        remedied = mergedEigen(q; eliminated = true)
        remedy = remedied isa Symbol ? (; eTaken = -1, eOff = NaN) :
                 (; eTaken = remedied.details.merged.eliminations,
                  eOff = off(remedied) / scale)
        record!(table, merge((; kind, n, δ = 4 * 10.0^power,
                              ratio = normA / scale, exact = Float64(exact),
                              dOff = off(direct) / scale,
                              dOffA = off(direct) / normA,
                              mOff = ends / scale, mOffA = ends / normA),
                             remedy, compared(q, exact, scale, T),
                             mergedColumns(q, exact, scale, T, "e";
                                           eliminated = true)))
    end
    of = (:dOff, :mOff, :mOffA, :mError, :dMiss, :mMiss, :mPoints, :mCounts,
          :mDense, :mOpen, :nPoints, :nOpen, :nWidth)
    remedied = (:eOff, :eError, :eWidth, :eMiss, :ePoints, :eCounts, :eTaken,
                :eOpen)
    println("with the count by the diagonal first")
    summarize(table, (:n, :kind, :eStatus), remedied)
    summarize(table, (:n, :kind), of)
    summarize(table, (:n, :kind, :δ, :dStatus, :mStatus, :dNegative,
                      :mNegative), of)
    return nothing
end

# Couplings between two blocks, on pairs and on larger components, with as
# many rows as the dense solve takes and more; and rule parts.
function others()::Nothing
    function report(name, q, T)
        merged = mergedEigen(q)
        direct = definiteCheck(q; method = DirectEigen(T))
        unit = ε(T) * Float64(Quadratics._windowScale(
            Quadratics._workingQuadratic(q)))
        println(name, "\tn = ", q.n, "\tDirectEigen: ", direct.status, ", ",
                direct.iterations, " counts, λ = ", direct.λ)
        if merged isa Symbol
            println("\tmerged: declined, ", merged)
        else
            exact = q.n <= 120 ? first(heldReference(q).values) : big(NaN)
            m, b = merged.details.merged, beside(merged, exact, 1, T)
            d = beside(direct, exact, 1, T)
            println("\tmerged: ", merged.status, ", ", m.points,
                    " points, dense counts ", m.denseCounts, ", open ",
                    m.open, "; errors ", shown(b.error * ε(T) / unit),
                    " and DirectEigen's ", shown(d.error * ε(T) / unit),
                    "; misses ", shown(b.misses * ε(T) / unit), " and ",
                    shown(d.misses * ε(T) / unit))
        end
        flush(stdout)
    end
    rng = Xoshiro(11)
    for T in TYPES, n in (20, 60, 100, 200)
        # Pairs: every row of the first block coupled to one of the second.
        q = Quadratic{T}(2n; b = rnd(rng, T, 2n),
                         D = Diagonal(real(T).(1 .+ rand(rng, 2n))),
                         couplings = PointwiseCoupling(
                             1, 2, T.(rnd(rng, T, n) ./ 8)),
                         blockSizes = [n, n],
                         lowRank = LowRank(rnd(rng, T, n, 3), zeros(T, 3),
                                           Matrix{T}(Diagonal([-0.5 / n, 1,
                                                               1e4]));
                                           support = [1]),
                         completeSquares = false)
        report("pairs, $T", q, T)
    end
    for T in TYPES, m in (12, 40, 100)
        report("components, $T", sparseCoupledQuadratic(rng, T, 1.0; m), T)
    end
    for T in TYPES
        report("rule parts, $T", ruleQuadratic(rng, T; shift = 6.0), T)
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 4: the times
# -----------------------------------------------------------------------------

# The least of five runs each, after one to compile. Indications: the
# machine is shared.
function times()::Nothing
    table = Table("times")
    T = Float64
    searched(q; o...) = mergedEigen(q; amplification = Inf, o...)
    function best(f)::Float64
        f()
        GC.gc()
        return minimum(@elapsed(f()) for _ in 1:5)
    end
    for n in (1000, 10_000, 100_000), columns in (6, 30), equalities in (0, 2),
        least in (1e-2, 1e-8)
        seed = 9500 + length(table.rows)
        q, _ = programNear(Xoshiro(seed), T, n, least; width = columns ÷ 3,
                           equalities)
        direct = definiteCheck(q; method = DirectEigen(T))
        merged = searched(q)
        seconds = (; direct = best(() -> definiteCheck(
                                       q; method = DirectEigen(T))),
                   merged = best(() -> searched(q)),
                   eliminated = best(() -> searched(q; eliminated = true)),
                   factor = best(() -> MergedEigen._pointsOf(
                                     q, nothing, Inf, true)),
                   point = best() do
                       points = MergedEigen._pointsOf(q, nothing, Inf, true)
                       MergedEigen._countAt!(
                           points, MergedEigen._pointAt!(points, 0.0), 0.0)
                   end)
        record!(table, merge((; seed, n, columns, equalities, least,
                              dCounts = direct.iterations,
                              mPoints = merged isa Symbol ? 0 :
                                        merged.details.merged.points,
                              ratio = seconds.merged / seconds.direct),
                             map(t -> 1e3 * t, seconds)))
        println(join(shown.(values(last(table.rows))), '\t'))
        flush(stdout)
    end
    println(join(keys(first(table.rows)), '\t'), "   (milliseconds)")
    summarize(table, (:n, :columns), (:ratio, :direct, :merged,
                                      :eliminated, :factor, :point))
    return nothing
end

# -----------------------------------------------------------------------------
# 5: the enclosure (W31)
# -----------------------------------------------------------------------------

function enclosures()::Nothing
    table = Table("enclosure")
    # From the vector and the margin of the merged points' own search, and
    # from DirectEigen's vector with no margin known.
    function row(about, q, exact, scale, T)
        merged = mergedEigen(q)
        w = merged isa Symbol ? nothing : merged.w
        known = merged isa Symbol ? nothing : merged.details.merged.one
        e = try
            enclosure(q, w === nothing ? definiteCheck(q).w : w; one = known)
        catch err
            println("FAILURE ", about, ": ", sprint(showerror, err))
            return nothing
        end
        cold = enclosure(q, definiteCheck(q).w)
        digits(e) = e.status === :enclosed ?
                    Float64(-log10((e.hi - e.lo) / abs(exact))) : NaN
        width(e) = Float64((e.hi - e.lo) / scale)
        margin(e) = e.β === nothing ? NaN : Float64((e.β - e.θ) / scale)
        record!(table, merge(about, (;
            status = e.status, holds = e.lo <= exact <= e.hi,
            columns = e.columns, width = width(e), digits = digits(e),
            margin = margin(e), ρ = Float64(e.ρ / scale),
            allowance = Float64(e.allowance / scale), tries = e.tries,
            misses = e.misses, coldStatus = cold.status,
            coldHolds = cold.lo <= exact <= cold.hi,
            coldColumns = cold.columns, coldWidth = width(cold),
            coldDigits = digits(cold), coldTries = cold.tries,
            coldMisses = cold.misses)))
        return nothing
    end
    seed = 1000
    for n in (48, 300, 1000), T in TYPES, equalities in (0, 2),
        stiffness in (1.0, 1e4, 1e8), least in LEASTS
        seed += 1
        q, exact, scale = programAt(Xoshiro(seed), T, n, least; stiffness,
                                    equalities)
        row((; kind = :program, seed, n, T, equalities, stiffness, least), q,
            exact, scale, T)
    end
    for (kind, options) in ((:levelOne, (;)), (:fold, (; fold = true)),
                            (:lifted, (; lifted = true)),
                            (:complexLift, (; complexLift = true))),
        least in (1e-5, 1e-8, 1e-11, -1e-8), seed in 1:10
        q, _, values, dMax = wallCase(seed, Float64; target = least,
                                      options...)
        row((; kind, seed, n = q.n, T = eltype(q), equalities = 0,
             stiffness = NaN, least), q, BigFloat(values[1]), Float64(dMax),
            Float64)
    end
    # The tests' wall Lagrangians, held to equalities among them.
    for T in TYPES, everyBlock in (false, true), equalities in (0, 2),
        target in (1e-8, 1e-11), sign in (1, -1), seed in 1:3
        L, _ = wallLagrangian(Xoshiro(seed), T, identity; sign, everyBlock,
                              equalities, target)
        q = quadratic(L, 1)
        row((; kind = :wallLagrangian, seed, n = q.n, T, equalities,
             stiffness = NaN, least = sign * target), q,
            first(heldReference(q).values),
            Float64(maximum(abs, q.D.diag)), T)
    end
    of = (:width, :digits, :margin, :ρ, :allowance, :tries, :misses,
          :coldDigits, :coldTries, :coldMisses)
    println("by kind and n"); summarize(table, (:kind, :n), of)
    println("by status and whether the reference is held")
    summarize(table, (:kind, :status, :holds, :columns, :coldStatus,
                      :coldHolds, :coldColumns), (:digits, :coldDigits))
    println("programs by least")
    summarize(table, (:kind, :least), of)
    return nothing
end

const MODES = Dict("programs" => programs, "walls" => walls,
                   "longWalls" => longWalls, "inside" => inside,
                   "deeper" => deeper,
                   "reach" => reach, "farBelow" => farBelow,
                   "remedy" => remedy, "guards" => guards,
                   "remedyWalls" => remedyWalls,
                   "others" => others, "times" => times,
                   "enclosure" => enclosures)
setprecision(BigFloat, 256) do
    for mode in ARGS
        haskey(MODES, mode) || error("$mode is none of $(keys(MODES))")
        println("===== ", mode)
        flush(stdout)
        MODES[mode]()
    end
end
println("DONE")
