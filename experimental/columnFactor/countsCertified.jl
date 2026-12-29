# counts.jl's 1414 shifted programs again, counted by columnSolve.jl (the
# certificate's norms in floating point, the package's `_countWithin`):
# per shift the exact count, columnSolve's (nothing where not certified)
# and its τ. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/countsCertified.jl n F FIRST LAST OUT
include(joinpath(@__DIR__, "counts.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnSolve

function certifiedCounts(n::Int, F::Int, seeds, out::String)::Nothing
    make = grownCase(F; n, negative = 0.5)
    open(out, "a") do io
        println(io, join(["n", "F", "seed", "lambda", "delta", "exact",
                          "counted", "tau", "factor"], '\t'))
        for seed in seeds
            q = make(Xoshiro(seed))
            g = only(q.lowRank)
            d = q.D.diag
            _, A = exactDense(q)
            λ, k = setprecision(BigFloat, 256) do
                values = eigvals(Symmetric(Float64.(A)))
                below = filter(<(minimum(d) - 0.1), values)
                isempty(below) && return big(NaN), 0
                guess = below[argmin(abs.(below))]
                width = 1 + 1e-12 * maximum(abs, values)
                eigenvalueAbove(A, big(guess - width), big(guess + width))
            end
            (k == 0 || !(λ < minimum(d) - 1e-3)) && continue
            for δ in (1e-4, 1e-8, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15),
                side in (-1, 1)

                σ = Float64(λ + side * δ * maximum(d))
                qσ = Quadratic{Float64}(n; b = q.b, D = Diagonal(d .- σ),
                                        lowRank = [LowRank{Float64}(g.U, g.β,
                                                                    g.C)])
                _, Aσ = exactDense(qσ)
                exactCount = setprecision(() -> exactInertia(Aσ)[1],
                                          BigFloat, 256)
                found = columnSolve(qσ)
                println(io, join(string.([n, F, seed]), '\t'), '\t',
                        @sprintf("%.6g", Float64(λ)), '\t',
                        @sprintf("%.0e", side * δ), '\t', exactCount, '\t',
                        string(found.negativeCount), '\t',
                        @sprintf("%.3g", found.done.τ), '\t',
                        found.done.factor)
                flush(io)
            end
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    n, F, first_, last_ = parse.(Int, ARGS[1:4])
    certifiedCounts(n, F, first_:last_, ARGS[5])
end
