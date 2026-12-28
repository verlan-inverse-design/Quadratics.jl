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
#     the same product 4096 rows at a time with the pieces' sums added in
#     pairs, by BLAS and by Julia's `sum`; and the error of the solution
#     made by hand from each;
#   - uᴴx − v of the package's solution with `refinementSteps = 0`, by the
#     package's product, by the same in pieces and in BigFloat;
#   - that solve's error and residual, and `solve(q)`'s seconds, what it
#     allocated, whether it refined, and its error;
#   - the quadratic's value at `solve(q)`'s solution, and how far
#     `evaluate` is from it, which measures by the same product.
#
# With `cuda` (from an environment that has CUDA.jl and Adapt) the device's
# solve of the same quadratic beside them.
#
# And last, what the package's own solve does with that measurement taken
# in the same pieces: a method of `_measure` for host arrays that this
# script defines for itself, after the lines above (nothing under `src/` is
# touched, and nothing here is a proposal of where the pieces should go).
# Then the same solves again, and those of 3·10⁶ and 10⁷ rows, which the
# roofline has at 282 s on the host.
#
# With `package` the script defines no method of its own, and those last
# lines are the package's as it is: for a checkout that takes its
# measurement in pieces itself (the first is `e082eba`, 2026-12-28).
using LinearAlgebra, Printf, Random
using Quadratics: Quadratics, DirectSolve, LowRank, Quadratic, evaluate,
                  multiply, multiply!, solve, weightedSum
const DEVICE = "cuda" in ARGS
const PACKAGE = "package" in ARGS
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

# (D + u c uᴴ) x = b − u c β, by Sherman–Morrison in `bits` bits.
function exactly(q::Quadratic; bits::Int = 512)::Vector{BigFloat}
    return setprecision(BigFloat, bits) do
        d, b = big.(q.D.diag), big.(q.b)
        group = only(q.lowRank)
        u, c, β = big.(vec(group.U)), big(only(group.C)), big(only(group.β))
        y = (b .- u .* (c * β)) ./ d
        y .- (u ./ d) .* (c * dot(u, y) / (1 + c * dot(u, u ./ d)))
    end
end

# q(x) in 512 bits, as `evaluate` has it: c + 2bᴴx − xᴴDx − C(uᴴx + β)².
function exactValue(q::Quadratic, x::Vector{Float64})::BigFloat
    return setprecision(BigFloat, 512) do
        group = only(q.lowRank)
        z = big.(x)
        ζ = dot(big.(vec(group.U)), z) + big(only(group.β))
        big(q.c) + 2 * dot(big.(q.b), z) - dot(z, big.(q.D.diag) .* z) -
            big(only(group.C)) * ζ^2
    end
end

# UᴴX by the package's product, `PIECE` rows at a time, the pieces' sums
# added in pairs.
const PIECE = 4096
function inPairs(U::AbstractMatrix{Float64}, X::AbstractMatrix{Float64},
                 rows::UnitRange{Int})::Matrix{Float64}
    if length(rows) <= PIECE
        Z = zeros(Float64, size(U, 2), size(X, 2))
        multiply!(Z, view(U, rows, :)', view(X, rows, :), true, true)
        return Z
    end
    half = PIECE * (nextpow(2, cld(length(rows), PIECE)) ÷ 2)
    middle = first(rows) + half - 1
    return inPairs(U, X, first(rows):middle) .+
           inPairs(U, X, middle + 1:last(rows))
end

# uᴴx by the package's product: over all the rows, and in pieces.
whole(u::AbstractVector{Float64}, x::AbstractVector{Float64})::Float64 =
    only(multiply(reshape(u, :, 1)', reshape(x, :, 1)))
pieces(u::Vector{Float64}, x::Vector{Float64})::Float64 =
    only(inPairs(reshape(u, :, 1), reshape(x, :, 1), 1:length(u)))
inBig(u::Vector{Float64}, x::Vector{Float64})::BigFloat =
    setprecision(() -> dot(big.(u), big.(x)), BigFloat, 256)

function line(n::Int, again::Bool)::Nothing
    (; s, v, λ, q) = subsetSum(n, again)
    w = inv.(λ)
    X = w .* q.b                               # as `_borderedSolve!` has it
    exact = inBig(s, X)
    hs = (whole(s, X), pieces(s, X), dot(s, X), sum(s .* X))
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
            whole(s, y) - v, pieces(s, y) - v,
            Float64(inBig(s, y) - big(v)))
    @printf("    that solve: error %7.1f ε, residual %7.1f ε | solve(q) %8.3f s, %8.1f MiB allocated, %s, error %5.2f ε",
            off(plain.x), plain.residual / eps(), stats.time,
            stats.bytes / 2^20, haskey(stats.value.details, :refinement) ?
            "refined" : "not refined", off(stats.value.x))
    xs = Array(vec(stats.value.x))
    held = exactValue(q, xs)
    away(value)::Float64 = Float64(abs(big(value) - held) / abs(held))
    values = @sprintf("\n    q(x) at solve(q)'s solution: %.9e; `evaluate` is off by %.1e of it on the host",
                      Float64(held), away(evaluate(q, xs)))
    if DEVICE
        qd = Base.invokelatest(adapt, CuArray, q)
        solve(qd)
        seconds = @elapsed (device = solve(qd))
        @printf(" | device: %7.4f s, %s, error %5.2f ε", seconds,
                haskey(device.details, :refinement) ? "refined" :
                "not refined", off(device.x))
        values *= @sprintf(", by %.1e on the device",
                           away(evaluate(qd, CuArray(xs))))
    end
    println(values)
    flush(stdout)
    return nothing
end

for n in (100_000, 200_000, 262_144, 262_145, 270_000, 300_000, 1_000_000),
    again in (false, true)
    line(n, again)
end

# The package's measurement of a host vector or matrix by a group that has
# all the rows, in pieces as above; every other case as the package has it.
# (Not with `package`.)
if !PACKAGE
    function Quadratics._measure(layout::Quadratics.BlockLayout, group,
                                 X::StridedVecOrMat{Float64})::AbstractVecOrMat
        U = group.U
        asItIs() = invoke(Quadratics._measure,
                          Tuple{Quadratics.BlockLayout, Any, AbstractVecOrMat},
                          layout, group, X)
        (U isa Matrix{Float64} && !Quadratics._onCoordinates(layout, group)) ||
            return asItIs()
        runs = Quadratics._sharedRuns(layout, group.support,
                                      Quadratics._allBlocks(layout))
        Quadratics._coversAll(runs, axes(U, 1), axes(X, 1)) || return asItIs()
        Z = inPairs(U, reshape(X, size(X, 1), :), 1:size(U, 1))
        return X isa AbstractVector ? vec(Z) : Z
    end
end

function inPieces(n::Int, again::Bool)::Nothing
    (; q) = subsetSum(n, again)
    x = exactly(q; bits = 256)
    off(z)::Float64 = Float64(norm(big.(Array(z)) .- x) / norm(x)) / eps()
    solve(q)                                              # (compiled)
    seconds = minimum(@elapsed(solve(q)) for _ in 1:3)
    stats = @timed solve(q)
    xs = Array(vec(stats.value.x))
    held = exactValue(q, xs)
    @printf("%9d rows%s | solve(q) %8.3f s, %8.1f MiB allocated, %s, error %5.2f ε, residual %5.2f ε | `evaluate` off by %.1e of q(x)\n",
            n, again ? ", multipliers drawn again" : "", seconds,
            stats.bytes / 2^20, haskey(stats.value.details, :refinement) ?
            "refined" : "not refined", off(stats.value.x),
            stats.value.residual / eps(),
            Float64(abs(big(evaluate(q, xs)) - held) / abs(held)))
    flush(stdout)
    return nothing
end

println("\nthe package's solve and `evaluate` ", PACKAGE ?
        "as this checkout has them (no method of this script's)" :
        "with its measurement on the host $PIECE rows at a time (a " *
        "method of `_measure` of this script's)")
for (n, again) in ((262_144, false), (262_145, false), (270_000, false),
                   (270_000, true), (300_000, false), (300_000, true),
                   (1_000_000, false), (1_000_000, true),
                   (3_000_000, false), (3_000_000, true),
                   (10_000_000, false), (10_000_000, true))
    Base.invokelatest(inPieces, n, again)
end
