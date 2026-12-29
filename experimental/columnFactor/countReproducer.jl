# Reproducers of counts.jl's wrong counts: the package's
# `solve(q).negativeCount` (an integer, so certified) off by one at a shift
# within about 1e-16 of the shifted diagonal's scale from an eigenvalue. For
# each: the exact count of q as stored, of the package's form on its column
# basis (`_solvedForm`, Float64, as the solve holds it) and the package's
# count with its status. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/countReproducer.jl
include(joinpath(@__DIR__, "counts.jl"))
using Quadratics: _solvedForm

function shifted(F::Int, seed::Int, δ::Float64)::Tuple
    q = grownCase(F; n = 32, negative = 0.5)(Xoshiro(seed))
    g = only(q.lowRank)
    d = q.D.diag
    _, A = exactDense(q)
    λ, _ = setprecision(BigFloat, 256) do
        values = eigvals(Symmetric(Float64.(A)))
        below = filter(<(minimum(d) - 0.1), values)
        guess = below[argmin(abs.(below))]
        width = 1 + 1e-12 * maximum(abs, values)
        eigenvalueAbove(A, big(guess - width), big(guess + width))
    end
    σ = Float64(λ + δ * maximum(d))
    qσ = Quadratic{Float64}(32; b = q.b, D = Diagonal(d .- σ),
                            lowRank = [LowRank{Float64}(g.U, g.β, g.C)])
    return qσ, λ, σ
end

if abspath(PROGRAM_FILE) == @__FILE__
    for (F, seed, δ) in ((8, 38, 1e-11), (8, 29, -1e-13), (8, 42, 1e-4),
                         (16, 26, 1e-14), (16, 32, -1e-12))
        qσ, λ, σ = shifted(F, seed, δ)
        exactCount = setprecision(() -> exactInertia(exactDense(qσ)[2])[1],
                                  BigFloat, 256)
        basisForm = _solvedForm(qσ)
        basisCount = setprecision(BigFloat, 256) do
            exactInertia(exactDense(basisForm)[2])[1]
        end
        result = solve(qσ)
        dShift = maximum(abs, qσ.D.diag)
        @printf("F %2d seed %2d δ %6.0e: λ = %.6g, gap %.1e of max|d − σ|; ",
                F, seed, δ, Float64(λ), abs(δ) * 2 / dShift)
        @printf("exact count %d, of the basis form %d; ", exactCount,
                basisCount)
        @printf("solve: negativeCount %s, status %s\n",
                string(result.negativeCount), result.status)
    end
end
