# A reproducer for Sean, found by the fan-out study's roofline (the README
# beside this file, "Found on the way", 10): on the host, from 2¹⁸ rows, the
# direct solve of the playground's L0 instance loses digits before its
# refinement, and the refinement then takes its heavy terms in BigFloat
# over all the rows.
#
# L0 is the subset-sum Lagrangian of the playground's roofline
# (`experiments/instances.jl`): a diagonal of multipliers of order one and
# one group of one column, the weights s, of 40 bits, with the offset −v.
# uᴴD⁻¹u is about 10²⁹. Its solution is Sherman–Morrison's, which BigFloat
# gives exactly enough.
#
# From the repository's root:
#
#     julia --project=. --threads=4 experimental/fanOut/hostSolveLoss.jl
#
# prints, by the rows: `solve(q)`'s seconds, what it allocated, whether it
# refined, and its error; and the residual and the error of the same solve
# with `refinementSteps = 0`. With `cuda` (from an environment that has
# CUDA.jl and Adapt) the device's solve of the same quadratic beside them.
using LinearAlgebra, Printf, Random
using Quadratics: Quadratics, DirectSolve, LowRank, Quadratic, solve,
                  weightedSum
const DEVICE = "cuda" in ARGS
DEVICE && @eval using CUDA, Adapt
BLAS.set_num_threads(4)

function subsetSum(n::Int)::Quadratic{Float64}
    rng = Xoshiro(1)
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    λ = 0.5 .+ rand(rng, n)
    objective = Quadratic(n; lowRank = LowRank(s, -v))
    constraints = Quadratic(n; b = λ ./ 2, D = Diagonal(λ))
    return weightedSum([1.0, 1.0], [objective, constraints])
end

# (D + u c uᴴ) x = b − u c β, by Sherman–Morrison in 512 bits.
function exactly(q::Quadratic)::Vector{BigFloat}
    return setprecision(BigFloat, 512) do
        d, b = big.(q.D.diag), big.(q.b)
        group = only(q.lowRank)
        u, c, β = big.(vec(group.U)), big(only(group.C)), big(only(group.β))
        y = (b .- u .* (c * β)) ./ d
        y .- (u ./ d) .* (c * dot(u, y) / (1 + c * dot(u, u ./ d)))
    end
end

function line(n::Int)::Nothing
    q = subsetSum(n)
    x = exactly(q)
    off(z)::Float64 = Float64(norm(big.(Array(z)) .- x) / norm(x)) / eps()
    solve(q)                                              # (compiled)
    stats = @timed solve(q)
    plain = solve(q; method = DirectSolve(Float64; refinementSteps = 0))
    @printf("%8d rows | solve(q) %10.3f s, %8.1f MiB allocated, %-13s error %6.2f ε | refinementSteps = 0: residual %8.1f ε, error %7.1f ε",
            n, stats.time, stats.bytes / 2^20,
            haskey(stats.value.details, :refinement) ? "refined," :
            "not refined,", off(stats.value.x), plain.residual / eps(),
            off(plain.x))
    if DEVICE
        qd = Base.invokelatest(adapt, CuArray, q)
        solve(qd)
        seconds = @elapsed (device = solve(qd))
        @printf(" | device: %8.4f s, %-13s error %5.2f ε", seconds,
                haskey(device.details, :refinement) ? "refined," :
                "not refined,", off(device.x))
    end
    println()
    flush(stdout)
    return nothing
end

for n in (100_000, 200_000, 262_144, 262_145, 270_000, 300_000, 1_000_000)
    line(n)
end
