# What the merged solve costs beside the package's solve and the column
# factor's, in one process. From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/cost.jl sizes [n:F ...]
#     julia --project=ENV experimental/mergedFactor/cost.jl points FILE...
#
# `sizes`: `grown(F; n)` programs of developer notes §9's sizes (default
# 1000:12 20000:38 4000:115, as experimental/columnFactor/costFinal.jl),
# each solve fresh and at a point whose basis is held, and the merged
# point's parts. `points`: the quadratics dumped at every outer step of
# dual solves (experimental/mergedFactor/points.jl), each dual solve's
# points in order, fresh and with what a caller holds from point to point.
#
# Times are the least of a few calls (`best`, costFinal.jl's), in ms, on
# whatever cores the process has: the first line printed says which threads.
# Nothing here measures accuracy but the points' last columns, which check
# that the held path solves what the fresh one does.
include(joinpath(@__DIR__, "..", "columnFactor", "costFinal.jl"))
include(joinpath(@__DIR__, "mergedFactor.jl"))
using .MergedFactor: MergedFactor, mergedSolve
using Serialization
const MF = MergedFactor
const Quad = Quadratics

# The package's solve at a point whose bases a caller holds, as a
# Lagrangian's slot runs it: the solved form from the held bases
# (`_solvedForm`), and the solve on it (`_solveEntry!`).
function packagePoint(q::Quadratic{T}, bases::Tuple)::Vector{T} where {T}
    solved = Quad._solvedForm(q, bases)
    x = zeros(T, q.n)
    Quad._solveEntry!(x, nothing, solved, nothing,
                      Quad._defaultSolveMethod(q), Workspace(), nothing,
                      nothing, nothing; solved, given = q)
    return x
end
heldBases()::Tuple = (Dict{Int, Quad._HeldBasis}(),
                      Dict{Int, Quad._HeldBasis}())

function sizeLine(n::Int, F::Int; seed::Int = 1)::Nothing
    q = grown(F; n)(Xoshiro(seed))
    bases = heldBases()
    packagePoint(q, bases)
    held = MF.Held()
    found = mergedSolve(q; held)
    form, one = MF.formOf(q, held)
    setup = held.setup
    W, f = MF.coreOf(form, setup, Float64)
    d = Vector(q.D.diag)
    point = MF.pointFactor(setup, d, W, f)
    plain = DirectSolve(Float64; statusCounts = false)
    t = (; solve = best(() -> solve(q)),
         noCount = best(() -> solve(q; method = plain)),
         packageBasis = best(() -> Quad._solvedForm(q)),
         packagePoint = best(() -> packagePoint(q, bases)),
         column = best(() -> columnSolve(q; count = false)),
         columnPlain = best(() -> columnSolve(q; count = false, rounds = 0)),
         merged = best(() -> mergedSolve(q; count = false)),
         certified = best(() -> mergedSolve(q; count = :certified)),
         mergedPoint = best(() -> mergedSolve(q; held, count = false)),
         mergedEntries = best(() -> mergedSolve(q; held, count = false,
                                                byEntries = true)),
         mergedRound = best(() -> mergedSolve(q; count = false, rounds = 1)),
         pointRound = best(() -> mergedSolve(q; held, count = false,
                                             rounds = 1)),
         entriesRound = best(() -> mergedSolve(q; held, count = false,
                                               rounds = 1, byEntries = true)),
         coreEntries = best(() -> MF.coreOf(form, setup, Float64;
                                            byEntries = true)),
         basis = best(() -> MF.formOf(q)),
         basisHeld = best(() -> MF.formOf(q, held)),
         factor = best(() -> MF.columnSetup(form, one.n, Float64)),
         core = best(() -> MF.coreOf(form, setup, Float64)),
         point = best(() -> MF.pointFactor(setup, d, W, f)),
         apply = best(() -> MF.solveAt(point, q)))
    @printf("\nn %d, F %d: %d stored columns, m = %d; the merged solve %s\n",
            n, F, size(form.R̃, 2), size(form.U′, 2), found.done)
    @printf("  %-52s %10.3f ms\n", "solve(q)", t.solve)
    line(name, ms) = @printf("  %-52s %10.3f ms  %6.2f × solve(q)\n", name,
                             ms, ms / t.solve)
    line("solve(q) without the status' count", t.noCount)
    line("the package's basis (_solvedForm), made", t.packageBasis)
    line("the package at a point, its bases held", t.packagePoint)
    line("columnSolve, rounds as it has them", t.column)
    line("columnSolve, no rounds", t.columnPlain)
    line("merged, all made at the call", t.merged)
    line("merged with the count certified, made at the call", t.certified)
    line("merged at a point, basis and factor held", t.mergedPoint)
    line("  the basis, made (reducedForm)", t.basis)
    line("  the basis, held and checked", t.basisHeld)
    line("  the factor off the basis (one triangular solve)", t.factor)
    line("  W and f in the wide type (wideCore)", t.core)
    line("  the point: Gram matrix, small system, guard", t.point)
    line("  the solve at the point", t.apply)
    line("merged at a point, W by its entries", t.mergedEntries)
    line("  W and f by the entries that are not zero", t.coreEntries)
    line("merged with one round, all made at the call", t.mergedRound)
    line("merged with one round at a point, held", t.pointRound)
    line("merged with one round at a point, W by its entries", t.entriesRound)
    @printf("  merged point / package point: %.2f (W by its entries: %.2f); %s",
            t.mergedPoint / t.packagePoint,
            t.mergedEntries / t.packagePoint,
            @sprintf("merged / solve(q): %.2f\n", t.merged / t.solve))
    @printf("  with one round: %.2f (W by its entries: %.2f); %.2f\n",
            t.pointRound / t.packagePoint, t.entriesRound / t.packagePoint,
            t.mergedRound / t.solve)
    flush(stdout)
    return nothing
end

# The quadratic of a dumped point (as points.jl rebuilds it).
function pointQuadratic(r)::Quadratic{Float64}
    lowRank = [LowRank{Float64}(g.U, g.β, g.C; support = g.support)
               for g in r.groups]
    return Quadratic{Float64}(r.n; b = r.b, D = Diagonal(r.d),
                              blockSizes = r.sizes, lowRank)
end

# Each call of `run(i)` for i in 1:count once, in order, `passes` times
# over with what `fresh()` returns held through a pass: the least time of
# each call over the passes, in ms, summed.
function sequence(run::Function, fresh, count::Int;
                  passes::Integer = 4)::Float64
    least = fill(Inf, count)
    for _ in 1:passes
        kept = fresh()
        for i in 1:count
            least[i] = min(least[i], 1e3 * @elapsed run(i, kept))
        end
    end
    return sum(least)
end

function pointsFile(file::String)::Nothing
    records = deserialize(file)
    solves = Dict{Any, Vector{Any}}()
    for r in records
        push!(get!(Vector{Any}, solves, (r.w, r.seed)), r)
    end
    total = zeros(13)
    worst = zeros(3)
    points, made, served, declined = 0, 0, 0, 0
    for key in sort(collect(keys(solves)); by = string)
        steps = sort(solves[key]; by = r -> r.step)
        qs = pointQuadratic.(steps)
        k = length(qs)
        points += k
        each(f) = sum(q -> best(() -> f(q); reps = 3), qs)
        total[1] += each(q -> solve(q))
        total[2] += sequence((i, bases) -> packagePoint(qs[i], bases),
                             heldBases, k)
        total[3] += each(q -> columnSolve(q; count = false))
        total[4] += each(q -> columnSolve(q; count = false, rounds = 0))
        total[5] += each(q -> mergedSolve(q; count = false, dense = false))
        total[6] += sequence((i, held) -> mergedSolve(qs[i]; held,
                                                      count = false,
                                                      dense = false),
                             MF.Held, k)
        total[9] += sequence((i, held) -> mergedSolve(qs[i]; held,
                                                      count = false,
                                                      dense = false,
                                                      byEntries = true),
                             MF.Held, k)
        total[10] += each(q -> mergedSolve(q; count = false, rounds = 1,
                                           dense = false))
        total[11] += sequence((i, held) -> mergedSolve(qs[i]; held,
                                                       count = false,
                                                       rounds = 1,
                                                       dense = false,
                                                       byEntries = true),
                              MF.Held, k)
        total[12] += each(q -> mergedSolve(q; count = false))
        total[13] += each(q -> mergedSolve(q))
        total[7] += each(q -> Quad._solvedForm(q))
        total[8] += sequence((i, bases) -> Quad._solvedForm(qs[i], bases),
                             heldBases, k)
        # What the held path solves, beside the fresh one and the package.
        held = MF.Held()
        for q in qs
            x, _ = exactDense(q; bits = 320)
            fresh = mergedSolve(q)
            kept = mergedSolve(q; held, rounds = 1, byEntries = true,
                               dense = false)
            worst[1] = max(worst[1], errorIn(fresh.x, x, Float64))
            worst[2] = max(worst[2], errorIn(kept.x, x, Float64))
            worst[3] = max(worst[3], errorIn(solve(q).x, x, Float64))
            declined += columnSolve(q; count = false).x === nothing
        end
        made += held.made
        served += held.served
    end
    n = first(records).n
    @printf("\n%s: %d points of %d dual solves, n = %d, %s\n", basename(file),
            points, length(solves), n, first(records).grouping)
    line(name, ms) = @printf("  %-48s %9.3f ms a point  %6.2f × solve(q)\n",
                             name, ms / points, ms / total[1])
    line("solve(q)", total[1])
    line("the package at a point, its bases held", total[2])
    line("  of which the basis, made", total[7])
    line("  of which the basis, held", total[8])
    line("columnSolve, rounds as it has them", total[3])
    line("columnSolve, no rounds", total[4])
    line("factored form, all made at the call", total[5])
    line("factored form at a point, basis and factor held", total[6])
    line("factored form at a point, W by its entries", total[9])
    line("factored form with one round, made at the call", total[10])
    line("factored form, one round, held, W by entries", total[11])
    line("merged as it chooses (dense here), no count", total[12])
    line("merged as it chooses (dense here), with its count", total[13])
    @printf("  merged point / package point: %.2f; the factor made %d times, %s",
            total[6] / total[2], made, "served $served\n")
    @printf("  worst error in ε: merged as it chooses %.2f; factored, held, %s",
            worst[1], @sprintf("one round %.2f; solve(q) %.3g; ",
                               worst[2], worst[3]))
    println("columnSolve declined ", declined)
    flush(stdout)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("threads: Julia ", Threads.nthreads(), ", BLAS ",
            LinearAlgebra.BLAS.get_num_threads(), " (",
            LinearAlgebra.BLAS.get_config().loaded_libs[1].libname |> basename,
            "); the package's backend ", Quad.linearAlgebraBackend(zeros(1)),
            "; times in ms, the least of a few calls")
    if ARGS[1] == "sizes"
        wanted = length(ARGS) > 1 ? ARGS[2:end] :
                 ["1000:12", "20000:38", "4000:115"]
        for s in wanted
            n, F = parse.(Int, split(s, ':'))
            sizeLine(n, F)
        end
    else
        foreach(pointsFile, ARGS[2:end])
    end
end
