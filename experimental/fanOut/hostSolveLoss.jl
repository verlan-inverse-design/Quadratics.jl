# A reproducer for Sean, found by the fan-out study's roofline (the README
# beside this file, "Found on the way", 10): on the host, from 2¹⁸ rows, the
# direct solve of the playground's L0 instance loses digits before its
# refinement, and the refinement then takes its heavy terms in BigFloat
# over all the rows. What loses them is one sum.
#
# L0 is the subset-sum Lagrangian of the playground's roofline
# (`experiments/instances.jl`): a diagonal of multipliers of order one and
# one group of one column, the weights s, of 40 bits, with the offset −v.
# uᴴD⁻¹u is about 10²⁹. Its solution is Sherman–Morrison's, which BigFloat
# gives exactly enough.
#
# The solve measures X = (D − σ)⁻¹b by the stiff column, h = uᴴX, and adds
# the offset, which cancels h to its last digits (`_smallRightHandSide`): the
# solution's error is the absolute error of that sum over all the rows. On
# the host the sum is faer's inner product (0.24.4, `linalg/matmul/mod.rs`,
# `inner_prod_no_conj_simd`): four vector accumulators by fused
# multiply-adds over the whole length, 16 partial sums with AVX2. Here X is
# one half, or one unit in the last place under it on an eighth of the rows
# (a multiplier's reciprocal, rounded, times half the multiplier), and the
# weights are whole numbers, so that every term is a whole number or a half
# or just under one. Each partial sum is exact up to 2⁵², which this
# instance reaches at 2¹⁸ rows; from there a term just under a half goes
# down where a tie would go either way, a quarter of a unit for every row
# whose X is under one half. The residual that decides on the refinement
# measures the solution by the same product.
#
# From the repository's root:
#
#     julia --project=. --threads=4 experimental/fanOut/hostSolveLoss.jl
#
# prints, by the rows, for the instance as it is and with the multipliers
# of the rows whose X is under one half drawn again:
#
#   - the rows whose X is not one half;
#   - uᴴX against BigFloat: by the package's product over all the rows, by
#     the same product 4096 rows at a time, by BLAS and by Julia's `sum`;
#     and the error of the solution made by hand from each;
#   - uᴴx − v of the package's solution with `refinementSteps = 0`, by the
#     package's product, by the same in pieces and in BigFloat;
#   - that solve's error and residual, and `solve(q)`'s seconds, what it
#     allocated, whether it refined, and its error.
#
# With `cuda` (from an environment that has CUDA.jl and Adapt) the device's
# solve of the same quadratic beside them.
using LinearAlgebra, Printf, Random
using Quadratics: Quadratics, DirectSolve, LowRank, Quadratic, multiply,
                  solve, weightedSum
const DEVICE = "cuda" in ARGS
DEVICE && @eval using CUDA, Adapt
BLAS.set_num_threads(4)

# The playground's L0 at n rows; with `again`, the multipliers whose
# reciprocal brings X under one half are drawn until it does not.
function subsetSum(n::Int, again::Bool)::NamedTuple
    rng = Xoshiro(1)
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    λ = 0.5 .+ rand(rng, n)
    if again
        for i in eachindex(λ)
            while inv(λ[i]) * (λ[i] / 2) != 0.5
                λ[i] = 0.5 + rand(rng)
            end
        end
    end
    objective = Quadratic(n; lowRank = LowRank(s, -v))
    constraints = Quadratic(n; b = λ ./ 2, D = Diagonal(λ))
    return (; s, v, λ, q = weightedSum([1.0, 1.0], [objective, constraints]))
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

# uᴴx by the package's product: over all the rows, and `rows` at a time.
whole(u::AbstractVector{Float64}, x::AbstractVector{Float64})::Float64 =
    only(multiply(reshape(u, :, 1)', reshape(x, :, 1)))
function pieces(u::Vector{Float64}, x::Vector{Float64}, rows::Int)::Float64
    return sum(whole(view(u, i:min(i + rows - 1, length(u))),
                     view(x, i:min(i + rows - 1, length(u))))
               for i in 1:rows:length(u))
end
inBig(u::Vector{Float64}, x::Vector{Float64})::BigFloat =
    setprecision(() -> dot(big.(u), big.(x)), BigFloat, 256)

function line(n::Int, again::Bool)::Nothing
    (; s, v, λ, q) = subsetSum(n, again)
    w = inv.(λ)
    X = w .* q.b                               # as `_borderedSolve!` has it
    exact = inBig(s, X)
    hs = (whole(s, X), pieces(s, X, 4096), dot(s, X), sum(s .* X))
    x = exactly(q)
    off(z)::Float64 = Float64(norm(big.(Array(z)) .- x) / norm(x)) / eps()
    G = whole(s, w .* s)
    byHand(h::Float64)::Float64 = off(X .- (w .* s) .* ((h - v) / (1 + G)))
    plain = solve(q; method = DirectSolve(Float64; refinementSteps = 0))
    y = Array(vec(plain.x))
    solve(q)                                              # (compiled)
    stats = @timed solve(q)
    @printf("%8d rows%s | X under one half on %d rows (%.1f%%), over it on %d\n",
            n, again ? ", multipliers drawn again" : "", count(<(0.5), X),
            100 * count(<(0.5), X) / n, count(>(0.5), X))
    @printf("    uᴴX − exact (of %.3e, last place %g): the package's product %9.1f | 4096 rows at a time %6.1f | BLAS %6.1f | sum(u .* X) %6.1f\n",
            Float64(exact), eps(Float64(exact)),
            (Float64(big(h) - exact) for h in hs)...)
    @printf("    the solution by hand from each, error in ε:               %9.1f |                     %6.1f |      %6.1f |             %6.1f\n",
            byHand.(hs)...)
    @printf("    uᴴx − v of the solve with refinementSteps = 0: the package's product %9.1f | 4096 rows at a time %7.1f | exact %7.1f\n",
            whole(s, y) - v, pieces(s, y, 4096) - v,
            Float64(inBig(s, y) - big(v)))
    @printf("    that solve: error %7.1f ε, residual %7.1f ε | solve(q) %8.3f s, %8.1f MiB allocated, %s, error %5.2f ε",
            off(plain.x), plain.residual / eps(), stats.time,
            stats.bytes / 2^20, haskey(stats.value.details, :refinement) ?
            "refined" : "not refined", off(stats.value.x))
    if DEVICE
        qd = Base.invokelatest(adapt, CuArray, q)
        solve(qd)
        seconds = @elapsed (device = solve(qd))
        @printf(" | device: %7.4f s, %s, error %5.2f ε", seconds,
                haskey(device.details, :refinement) ? "refined" :
                "not refined", off(device.x))
    end
    println()
    flush(stdout)
    return nothing
end

for n in (100_000, 200_000, 262_144, 262_145, 270_000, 300_000, 1_000_000),
    again in (false, true)
    line(n, again)
end
