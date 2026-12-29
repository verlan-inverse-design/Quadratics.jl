# The certified count beside the exact one over accuracy.jl's three sets:
# by the factored form with its fallback, and by the path the solve
# chooses. One line a program to stdout. From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/certifiedCounts.jl
#
# (results/certified-counts.tsv.)
include(joinpath(@__DIR__, "accuracy.jl"))
using Printf
for set in ("spread", "lines", "signs"), (key, make) in programs(set), seed in (set == "spread" ? (1:8) : (1:10))
    q = make(seed)
    exact = setprecision(BigFloat, BITS) do
        _, A = exactDense(q; bits = BITS)
        exactInertia(A)[1]
    end
    sure = mergedSolve(q; count = :certified, dense = false)
    plain = mergedSolve(q; dense = false)
    chosen = mergedSolve(q; count = :certified)
    @printf("%s\t%s\t%d\texact %d\tplain %s\tcertified %s\t%s\tτ %.2g\traised %d\tchosen %s\t%s\t%s\n", set, join(key, " "), seed, exact,
            plain.negativeCount, sure.negativeCount, sure.status, sure.done.τ, sure.done.raised, chosen.negativeCount, chosen.status, chosen.done.factor)
    flush(stdout)
end
