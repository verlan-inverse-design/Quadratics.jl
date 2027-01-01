# The playground's dual solves from many starts on a tree of Quadratics
# (README.md of this folder): the two dependent programs of
# subSetSum-playground's experiments/dualSolveProfile.jl (own, joint) and
# its stress sum at 21 rows, each from the starts 1 to N, at the solver's
# defaults and one BLAS thread. A dual solve's path turns on its solves'
# last digits, and its steps from one start say little of a change of the
# solve: over the starts they say whether a change moves them. One line a
# solve: the case, the start, how it ended, the outer iterations, the
# steps, the wall's sources at the end and those added, the walls
# overshot, the directions named again, the polish's steps and columns,
# the checks, the columns solved, the seconds, the best certified dual,
# and the ledger's seconds of the solves and of the checks.
#
#     julia --project=ENV --threads=2 PATH/dualStarts.jl N
#
# from the playground's root, ENV as for dualTimes.jl. Each case's first
# solve compiles; a record for `tables.jl starts`.
include(joinpath(pwd(), "experiments", "dualSolveProfile.jl"))
using Printf
BLAS.set_num_threads(1)
const COUNT = parse(Int, ARGS[1])
const ROW = Printf.Format(
    "%-6s %3d %-10s %-10s %3d %4d %3d %3d %3d %3d %3d %5d %4d %7d %7.3f " *
    "%.15e %8.4f %8.4f\n")
println("merged by default: ", Quad.DirectSolve(Float64).merged, "; ",
        Threads.nthreads(), " Julia threads, ", BLAS.get_num_threads(),
        " of BLAS; load ", readchomp("/proc/loadavg"))
println("case start status stop outer steps K sources overshot named ",
        "polishSteps polishColumns checks columns seconds dual solve check")

function studied()::Vector{Pair{String, Function}}
    own = dependentAcross(12, 7, 1e-5)
    joint = dependentAcross(12, 7, 1e-5; joint = true)
    sum = subsetSumProblem(ones(21), 21 / 2; name = "sum21", P = -0.25)
    return ["own" => index -> dependentStart(own, index),
            "joint" => index -> dependentStart(joint, index),
            "sum21" => index -> dualStart(sum, DualSolve.DualPolicy(),
                                          index)]
end

for (name, start) in studied(), index in 1:COUNT
    state = start(index)
    timed = @timed quietly(() -> DualSolve.solveDual!(state; maxOuter = 300))
    out = timed.value
    work = DualSolve.workDone(state.ledger)
    spent(kind::Symbol)::Float64 =
        sum(row -> row.kind === kind ? row.seconds : 0.0, state.ledger.rows;
            init = 0.0)
    Printf.format(stdout, ROW, name, index, String(out.status),
                  String(out.stop), out.outer, state.steps,
                  DualSolve.wallCount(state), state.sources, state.overshot,
                  state.named, out.polishSteps, out.polishColumns,
                  work.checks, work.columns, timed.time, state.best,
                  spent(:solve), spent(:check))
    flush(stdout)
end
