# Where the dense solve in the wide type stops being the faster: a wall
# program of seven columns, and a program with two more columns than rows,
# at growing sizes. Times are the least of a few calls, as cost.jl's. From
# the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/crossover.jl
#
# (results/crossover.txt.)
include(joinpath(@__DIR__, "cost.jl"))
include(joinpath(@__DIR__, "accuracy.jl"))
function full(n::Int)::Quadratic{Float64}
    rng = Xoshiro(n)
    return Quadratic{Float64}(n; b = randn(rng, n), D = Diagonal(1 .+ rand(rng, n)),
                              lowRank = [LowRank{Float64}(randn(rng, n, n + 2), randn(rng, n + 2),
                                                          Matrix(Diagonal(10 .^ (3 .+ 3 .* rand(rng, n + 2)))))])
end
for (name, make) in (("seven columns", n -> first(wallProgram(n, 1e-3, 1))), ("as many columns as rows", full)), n in (12, 16, 20, 24, 32, 48, 64)
    q = make(n)
    chosen = mergedSolve(q; count = false)
    t = (; solve = best(() -> solve(q)), chosen = best(() -> mergedSolve(q; count = false)),
         dense = best(() -> MF.solveAt(MF.reducedPoint(q), q)),
         factored = best(() -> mergedSolve(q; count = false, dense = false)),
         round = best(() -> mergedSolve(q; count = false, dense = false, rounds = 1)))
    @printf("%-24s n %3d: solve(q) %.3f ms; as it chooses (%s) %.2f ×; dense %.3f ms (%.2f ×); factored %.3f (%.2f ×); factored with one round %.3f (%.2f ×); rows raised by the factored form %d\n",
            name, n, t.solve, chosen.done.factor, t.chosen / t.solve, t.dense, t.dense / t.solve, t.factored, t.factored / t.solve, t.round, t.round / t.solve,
            mergedSolve(q; count = false, dense = false).done.raised)
end
