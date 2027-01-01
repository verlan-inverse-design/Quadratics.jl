# How often a dual solve refines stale fields of a slot, and what that
# costs: the playground's ten cases (experiments/dualSolveProfile.jl), each
# solved once to compile and once counted, with a counting method of
# Quadratics' `_refineFields!` (src/qcqp/walls.jl) in front of the package's
# own: the calls, the stale columns, and the seconds inside them, beside the
# dual solve's steps, checks, columns and seconds. Run on a tree with the
# merged default (a `flip*` tree) and on one without, to see what a
# refinement's correction beside a wall costs through each.
#
#     julia --project=ENV --threads=2 PATH/dualRefines.jl [CASE...]
#
# from the playground's root.
include(joinpath(pwd(), "experiments", "dualSolveProfile.jl"))
using Printf
BLAS.set_num_threads(1)
const CALLS = Ref(0)
const STALE = Ref(0)
const SPENT = Ref(0.0)
@eval Quad function _refineFields!(L::Lagrangian{T}, s::_EvalSlot,
                                   errors::AbstractMatrix,
                                   residuals::AbstractVector,
                                   stale::AbstractVector,
                                   workspace::Workspace,
                                   setup::Union{Nothing, SolveSetup}
                                   )::Tuple where {T<:Union{Float64,
                                                            ComplexF64}}
    began = time_ns()
    out = invoke(_refineFields!,
                 Tuple{Lagrangian, _EvalSlot, AbstractMatrix, AbstractVector,
                       AbstractVector, Workspace,
                       Union{Nothing, SolveSetup}},
                 L, s, errors, residuals, stale, workspace, setup)
    Main.CALLS[] += 1
    Main.STALE[] += length(stale)
    Main.SPENT[] += (time_ns() - began) / 1e9
    return out
end
println("merged by default: ", Quad.DirectSolve(Float64).merged, "; ",
        Threads.nthreads(), " Julia threads, ", BLAS.get_num_threads(),
        " of BLAS; load ", readchomp("/proc/loadavg"))
println("case steps checks columns seconds refinements stale ",
        "refinementSeconds")
for case in profileCases()
    (isempty(ARGS) || case.name in ARGS) || continue
    profiledSolve(case)
    CALLS[], STALE[], SPENT[] = 0, 0, 0.0
    timed = @timed profiledSolve(case)
    (; state) = timed.value
    work = DualSolve.workDone(state.ledger)
    @printf("%-18s %4d %4d %7d %8.4f %5d %6d %8.4f\n", case.name,
            state.steps, work.checks, work.columns, timed.time, CALLS[],
            STALE[], SPENT[])
    flush(stdout)
end
