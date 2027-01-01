# The seconds of the playground's dual solves on a tree of Quadratics
# (README.md of this folder): the ten cases of subSetSum-playground's
# experiments/dualSolveProfile.jl at the solver's defaults, each solved
# once to compile it and then TURNS times, at one BLAS thread (a busy
# machine makes each threaded BLAS call wait). For each case: the least
# seconds and the middle ones, and of the fastest solve its steps, its
# stop, the columns solved, the checks, and its ledger's seconds by kind.
#
#     julia --project=ENV --threads=2 PATH/dualTimes.jl TURNS [CASE...]
#
# from the playground's root, ENV its experiments' environment with
# Quadratics by the path of the tree to measure: one with the merged solve
# as the default of `DirectSolve` and of `InertiaCount` (the two
# `merged = false` of src/solve/methods.jl switched) or one without. Its
# output is a record for `tables.jl dual`.
include(joinpath(pwd(), "experiments", "dualSolveProfile.jl"))
using Statistics: median
using Printf
BLAS.set_num_threads(1)
const TURNS = parse(Int, ARGS[1])
const LINE = Printf.Format(
    "%-18s n %3d  least %8.4f s  middle %8.4f s  %s after %d steps of " *
    "%d outer, K %d, %d columns, %d checks; ledger s: %s\n")
println("merged by default: ", Quad.DirectSolve(Float64).merged, "; ",
        Threads.nthreads(), " Julia threads, ", BLAS.get_num_threads(),
        " of BLAS; load ", readchomp("/proc/loadavg"))
for case in profileCases()
    (length(ARGS) == 1 || case.name in ARGS[2:end]) || continue
    profiledSolve(case)
    runs = [@timed(profiledSolve(case)) for _ in 1:TURNS]
    best = runs[argmin([run.time for run in runs])]
    (; state, out) = best.value
    work = DualSolve.workDone(state.ledger)
    kinds = Dict{Symbol, Float64}()
    for row in state.ledger.rows
        kinds[row.kind] = get(kinds, row.kind, 0.0) + row.seconds
    end
    Printf.format(stdout, LINE, case.name, case.n, best.time,
                  median([run.time for run in runs]), out.stop, state.steps,
                  out.outer, DualSolve.wallCount(state), work.columns,
                  work.checks,
                  join([@sprintf("%s %.4f", kind, seconds)
                        for (kind, seconds) in sort(collect(kinds); by = last,
                                                    rev = true)], ", "))
    flush(stdout)
end
