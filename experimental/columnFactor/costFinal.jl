# What columnSolve.jl's final path costs beside the package's solve, in one
# process, on `grown(F; n)` programs of developer notes §9's sizes (32
# columns of 1000 rows, 100 of 20 000, 300 of 4000). From the repository's
# root:
#
#     julia --project=ENV experimental/columnFactor/costFinal.jl [SIZES...]
#
# with SIZES of the form n:F (default 1000:12 20000:38 4000:115). Times are
# the least of a few calls, in ms, on whatever cores the process has: read
# them as ratios within a line.
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnSolve
const CS = ColumnSolve

function best(f::Function; reps::Integer = 5)::Float64
    f()
    return minimum(1:reps) do _
        1e3 * @elapsed f()
    end
end

function costLine(n::Int, F::Int; seed::Int = 1)::Nothing
    q = grown(F; n)(Xoshiro(seed))
    form = CS.stackedForm(q)
    m = size(form.U′, 2)
    p = sortperm(real.(diag(form.W)); rev = true)
    d = q.D.diag
    X = form.U′[:, p] ./ sqrt.(d)
    Q, T̂, _ = CS.factorOf(X)
    W, f = form.W[p, p], form.f[p]
    found = columnSolve(q)
    t = (; solve = best(() -> solve(q)),
         column = best(() -> columnSolve(q)),
         noCount = best(() -> columnSolve(q; count = false)),
         basis = best(() -> CS.stackedForm(q)),
         factor = best(() -> CS.factorOf(X)),
         system = best(() -> CS.formSolve(d, q.b, form.U′[:, p], W, f, Q, T̂,
                                          nothing, nothing)),
         count = best(() -> CS.certifiedCount(X, Q, T̂,
                                              (; W, R̃ = form.R̃[p, :],
                                               C = form.C))))
    @printf("n %6d F %4d m %4d | solve %9.2f ms | ", n, F, m, t.solve)
    @printf("columnSolve %9.2f (%.2f×), ", t.column, t.column / t.solve)
    @printf("without count %9.2f (%.2f×) | ", t.noCount, t.noCount / t.solve)
    @printf("basis %.2f factor %.2f system %.2f count %.2f ms | ", t.basis,
            t.factor, t.system, t.count)
    println(found.done.factor, " ", found.done.small, " ", found.status,
            " rounds ", found.done.rounds)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    shapes = isempty(ARGS) ? ["1000:12", "20000:38", "4000:115"] : ARGS
    for s in shapes
        n, F = parse.(Int, split(s, ':'))
        costLine(n, F)
    end
end
