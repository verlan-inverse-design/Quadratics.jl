# The fast form of the prototype (fastForms.jl) held against the prototype,
# the package's `solve` and exact solutions in BigFloat. From the
# repository's root:
#
#     julia --project=. --threads=4 \
#         experimental/familyForms/measureFast.jl SET...
#
# with the sets
#
# - `tables` (the default): the lines of measure.jl's tables, 200 quadratics
#   a line or `SEEDS`: the errors of x by `solve`, by `solveForms` and by
#   `solveFast` with twice the precision where the terms ask for it, always
#   and never; the clusters done in twice the precision, and the solutions
#   it marks;
# - `stress`: 2500 random quadratics, or `SEEDS`, with the hard features at
#   once, and each again with other cores on the setup that the first was
#   made for;
# - `times`: measure.jl's quadratics, with the setup's time;
# - `scaling`: rows from 10³ to 10⁶ in one block, 8 to 512 blocks in pairs
#   that no family joins, and 8 to 64 blocks in a chain.
#
# The times are the least of a few calls, in ms: take them on a quiet
# machine.
include(joinpath(@__DIR__, "measure.jl"))
include(joinpath(@__DIR__, "fastForms.jl"))
using .FastForms: FastForms, formsSetup, solveFast

const SEEDS = haskey(ENV, "SEEDS") ? parse(Int, ENV["SEEDS"]) : nothing
# (`KAPPA` in the environment: another threshold for twice the precision.)
const KAPPA = parse(Float64, get(ENV, "KAPPA", string(FastForms.KAPPA)))
fast(setup, q; options...) = solveFast(setup, q; κ = KAPPA, options...)
clustersOf(setup)::Int = sum(part -> length(part.clusters), setup.parts)
settled(now)::Bool = now.status in (:converged, :notConcave)

# =============================================================================
# The tables
# =============================================================================

function fastReport(name::String, make;
                    seeds = 1:something(SEEDS, 200))::Nothing
    errors = zeros(length(seeds), 5)
    wide = clusters = marked = 0
    for (s, seed) in enumerate(seeds)
        q = make(Xoshiro(seed))
        x = exact(q)
        setup = formsSetup(q)
        now = fast(setup, q)
        errors[s, :] .= apart.(
            (solve(q).x, solveForms(q).x, now.x,
             fast(setup, q; wide = :always).x,
             fast(setup, q; wide = :never).x), Ref(x))
        wide += now.wide
        clusters += clustersOf(setup)
        marked += !settled(now)
    end
    shown = [@sprintf("%7.1e %7.1e", sort(e)[end÷2], maximum(e))
             for e in eachcol(errors)]
    @printf("%-58s %s | %s || %s | %s | %s | %d of %d, %d\n", name, shown...,
            wide, clusters, marked)
    flush(stdout)
    return nothing
end

function tables()::Nothing
    println("errors of x in ε, median and worst: solve | solveForms || ",
            "solveFast | always in twice the precision | never | the ",
            "clusters done in it, and the solutions marked")
    oneBlock(fastReport)
    acrossBlocks(fastReport)
    return nothing
end

# =============================================================================
# Random quadratics
# =============================================================================

# One to three blocks of 6 to 10 rows and two to six families of one to
# three columns on one or two blocks: a family's columns random, in the
# span of an earlier family's on the same blocks, or 10⁻⁴ to 10⁻¹² of their
# length off it; weights from 10⁻² to 10¹⁶; cores positive, of rank one,
# indefinite, or the opposite of the earlier family's but for a part of
# order one; a light row of D in one of five.
function hard(rng)::Quadratic
    blocks = rand(rng, 1:3)
    sizes = rand(rng, 6:10, blocks)
    made = Family[]
    for _ in 1:rand(rng, 2:6)
        on = sort(randperm(rng, blocks)[1:min(blocks, rand(rng, (1, 1, 2)))])
        rows = sum(sizes[on])
        earlier = [family for family in made if family[4] == on]
        kind = rand(rng, 1:4)
        if !isempty(earlier) && rand(rng) < 0.6
            V, C, _, _ = rand(rng, earlier)
            if kind == 4 && rand(rng) < 0.5
                G = randn(rng, size(V, 2), size(V, 2))
                push!(made, (V, symmetric(G * G' + I - C),
                             randn(rng, size(V, 2)), on))
                continue
            end
            r = rand(rng, 1:3)
            U = V * randn(rng, size(V, 2), r)
            rand(rng) < 0.4 &&
                (U .+= 10.0^(-rand(rng, 4:12)) .* norm(U) .*
                       randn(rng, rows, r) ./ sqrt(rows))
        else
            r = rand(rng, 1:3)
            U = randn(rng, rows, r)
        end
        push!(made, (U, core(rng, r, kind), randn(rng, r), on))
    end
    n = sum(sizes)
    light = rand(rng) < 0.2 ? [i == 1 ? 1e-3 : 1.0 for i in 1:n] : ones(n)
    return Quadratic{Float64}(n; b = randn(rng, n), blockSizes = sizes,
                              D = Diagonal((1 .+ rand(rng, n)) .* light),
                              lowRank = [LowRank{Float64}(U, β, C; support)
                                         for (U, C, β, support) in made])
end
function core(rng, r::Int, kind::Int)::Matrix{Float64}
    w, G = 10.0^(18 * rand(rng) - 2), randn(rng, r, r)
    return kind == 1 ? symmetric(w * (G * G' / 3 + I)) :
           kind == 2 ? symmetric(w * G[:, 1:1] * G[:, 1:1]') :
           kind == 3 ? symmetric(w * (G + G')) : symmetric(w * (G * G'))
end

# q with other cores and offsets on the same columns.
recored(rng, q::Quadratic)::Quadratic =
    Quadratic{Float64}(q.n; b = randn(rng, q.n), D = q.D,
                       blockSizes = q.layout.sizes,
                       lowRank = [LowRank{Float64}(
                                      group.U, randn(rng, size(group.U, 2)),
                                      core(rng, size(group.U, 2),
                                           rand(rng, 1:4));
                                      support = group.support)
                                  for group in q.lowRank])

# The exact solution of q and the condition number of its matrix.
function conditioned(q::Quadratic)::Tuple
    A, h = Matrix{BigFloat}(Diagonal(big.(q.D.diag))), big.(q.b)
    for (; U, C, β, support) in q.lowRank
        rows = rowsOf(q.layout.sizes, support)
        UC = big.(U) * big.(C)
        A[rows, rows] .+= UC * big.(U)'
        h[rows] .-= UC * big.(β)
    end
    return A \ h, Float64(opnorm(A, 1) * opnorm(inv(A), 1))
end

# The errors of x relative to its size and the solutions marked, by each
# way, of the quadratics with a condition number under 10²⁵: those made by
# `hard`, and each of them with other cores on the first one's setup.
function stress(seeds = 1:something(SEEDS, 2500))::Nothing
    ways = ["solve", "solveForms", "solveFast", "always", "never"]
    errors, marked = Vector{Float64}[], Vector{Bool}[]
    wide = clusters = singular = 0
    for seed in seeds, again in (false, true)
        rng = Xoshiro(seed)
        first_ = hard(rng)
        setup = formsSetup(first_)
        q = again ? recored(rng, first_) : first_
        x, condition = try
            conditioned(q)
        catch
            (nothing, Inf)
        end
        (condition < 1e25 && all(isfinite, x)) || (singular += 1; continue)
        package, prototype, now = solve(q), solveForms(q), fast(setup, q)
        results = (package, prototype, now,
                   fast(setup, q; wide = :always),
                   fast(setup, q; wide = :never))
        push!(errors, [all(isfinite, r.x) ?
                       Float64(norm(big.(r.x) .- x) / norm(x)) : Inf
                       for r in results])
        push!(marked, [package.status != :converged ||
                       haskey(package.details, :refinement);
                       [!settled(r) for r in results[2:end]]])
        wide += now.wide
        clusters += clustersOf(setup)
    end
    errors, marked = reduce(hcat, errors), reduce(hcat, marked)
    println(size(errors, 2), " quadratics, half of them on a setup made ",
            "for other cores; ", singular, " more with a condition number ",
            "over 1e25")
    println("solutions without a mark off by more than 1e-3 | 1e-6 | 1e-10 ",
            "| 1e-13 of their size; marked; the median error in ε")
    for (k, way) in enumerate(ways)
        e, m = errors[k, :], marked[k, :]
        @printf("%-11s %5d | %5d | %5d | %5d ; %5d ; %8.2f\n", way,
                (count(i -> !m[i] && e[i] > t, eachindex(e))
                 for t in (1e-3, 1e-6, 1e-10, 1e-13))..., count(m),
                sort(e)[end÷2] / eps())
    end
    needs = [i for i in axes(errors, 2)
             if errors[5, i] > 100 * max(errors[4, i], 1e-14)]
    @printf("twice the precision for %d of %d clusters\n", wide, clusters)
    println("the working precision alone is off by 100 times what twice ",
            "the precision leaves at ", length(needs), " quadratics; ",
            "solveFast is within 10 times that, or 1e-13, at ",
            count(i -> errors[3, i] <= max(10 * errors[4, i], 1e-13), needs))
    println("solveFast off by 100 times what twice the precision leaves, ",
            "by over 1e-12, without a mark: ",
            count(i -> errors[3, i] > max(100 * errors[4, i], 1e-12) &&
                       !marked[3, i], axes(errors, 2)))
    return nothing
end

# =============================================================================
# Times and scaling
# =============================================================================

# Families on pairs of blocks that no family joins to another pair: `per`
# families of three columns on each pair, and one more in the directions of
# the pair's first.
function inPairs(blocks::Int, rows::Int, per::Int; w = 1e8)::Quadratic
    rng = Xoshiro(1)
    made = Family[]
    for pair in 1:blocks÷2
        on = [2pair - 1, 2pair]
        push!(made, heavy(rng, randn(rng, 2rows, 3), w, on))
        one = made[end]
        for _ in 2:per
            push!(made, heavy(rng, randn(rng, 2rows, 3), w, on))
        end
        push!(made, heavy(rng, one[1] * randn(rng, 3, 3), w, on))
    end
    return quadratic(rng, fill(rows, blocks), made)
end

# A chain: a family of three columns on each two neighbouring blocks, and
# on every fourth link one more in the directions of that link's.
function inChain(blocks::Int, rows::Int; w = 1e8)::Quadratic
    rng = Xoshiro(1)
    made = Family[]
    for link in 1:blocks-1
        on = [link, link + 1]
        push!(made, heavy(rng, randn(rng, 2rows, 3), w, on))
        link % 4 == 1 &&
            push!(made, heavy(rng, made[end][1] * randn(rng, 3, 3), w, on))
    end
    return quadratic(rng, fill(rows, blocks), made)
end

# One line: the package's solve, the setup, `solveFast` as the prototype
# has it (refined, with its estimate) and with one refinement and no
# estimate, and how far its x is from the package's.
function timeLine(name::String, q::Quadratic)::Nothing
    seconds = @elapsed (setup = formsSetup(q))
    now, package = fast(setup, q), solve(q)
    @printf("%-26s %8d rows %5d columns | %9.2f | %8.2f s | %9.2f | ", name,
            q.n, sum(group -> size(group.U, 2), q.lowRank),
            milliseconds(() -> solve(q)), seconds,
            milliseconds(() -> fast(setup, q)))
    @printf("%9.2f | %7.1e | %d of %d, %s\n",
            milliseconds(() -> fast(setup, q; estimate = false, rounds = 1)),
            norm(now.x - package.x) / norm(package.x), now.wide,
            clustersOf(setup), now.status)
    flush(stdout)
    return nothing
end
const HEADER = "solve, ms | the setup | solveFast, ms | with one " *
               "refinement and no estimate | apart from solve's x | " *
               "clusters in twice the precision"

function fastTimes()::Nothing
    println("measure.jl's quadratics: ", HEADER, "; and solveForms, ms")
    for (blocks, rows, families) in TIMED
        q = timed(blocks, rows, families)
        formsSetup(q)                                   # (compiled)
        timeLine("$blocks × $rows, $(families + 2) families", q)
        @printf("%74s solveForms %9.2f\n", "",
                milliseconds(() -> solveForms(q)))
    end
    return nothing
end

function scaling()::Nothing
    formsSetup(timed(1, 100, 6))                        # (compiled)
    println("one block, 8 families of three columns: ", HEADER)
    for rows in (1_000, 10_000, 100_000, 1_000_000)
        timeLine("1 × $rows", timed(1, rows, 6))
    end
    println("pairs of blocks of 200 rows, five families a pair")
    for blocks in (8, 32, 128, 512)
        timeLine("$blocks × 200 in pairs", inPairs(blocks, 200, 4))
    end
    println("a chain of blocks of 200 rows, a family a link")
    for blocks in (8, 16, 32, 64)
        timeLine("$blocks × 200 in a chain", inChain(blocks, 200))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    for set in (isempty(ARGS) ? ["tables"] : ARGS)
        set == "tables" ? tables() : set == "stress" ? stress() :
        set == "times" ? fastTimes() : set == "scaling" ? scaling() :
        error("no set $set")
    end
end
