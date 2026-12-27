# A reproducer for Sean, found by the fan-out study's roofline (the README
# beside this file, "Found on the way"): in Float32 the direct methods'
# small set takes two rows in five of a diagonal graded over six orders.
#
# The direct solve keeps the rows with |dᵢ| ≤ smallDiagonal · max|d| in a
# dense system (the small set S; `DirectSolve`'s docstring), and
# smallDiagonal is √ε: 1.5e-8 in Float64, 3.5e-4 in Float32. A diagonal
# whose entries are spread evenly in their logarithms over 10⁻³ to 10³ (the
# playground's graded instances, `experiments/instances.jl`) has no row
# under the first and 42% of its rows under the second. The solve then
# forms and factors a dense system of that order: its memory grows with the
# square of the rows and its time with their cube, and nothing says so
# before it is asked for. At 10⁵ rows that is a matrix of order 42 237,
# 7 GB a copy in Float32; the process that met it held 31 GB when it was
# stopped. On a device, where Float32 is the type one wants, the same
# quadratic is out of reach of the direct methods as they are set.
#
# From the repository's root:
#
#     julia --project=. --threads=4 experimental/fanOut/float32SmallSet.jl
#
# prints, for a few sizes, the small set's order in both types, the
# seconds and the peak memory of `solve`, and how far each x is from the
# Float64 solve's; and the same with the threshold lowered until the small
# set is empty, which is what a caller can do today.
using LinearAlgebra, Printf, Random
using Quadratics: Quadratics, ConjugateGradient, DirectSolve, LowRank,
                  Quadratic, solve

# The subset-sum Lagrangian of the playground's `L0(; graded = true)`: a
# rank-one group on a diagonal of multipliers 10^(6u − 3), u uniform.
function graded(n::Int)::Quadratic{Float64}
    rng = Xoshiro(1)
    λ = 10.0 .^ (6 .* rand(rng, n) .- 3)
    s = rand(rng, n) .+ 0.5
    return Quadratic{Float64}(n; b = λ ./ 2, D = Diagonal(λ),
                              lowRank = [LowRank{Float64}(
                                  reshape(s, :, 1), [-sum(s) / 2], [1.0;;])])
end

# The peak of this process's memory since `reset`, in MiB (Linux).
reset()::Nothing = (GC.gc(); write("/proc/self/clear_refs", "5"); nothing)
function peak()::Float64
    for line in eachline("/proc/self/status")
        startswith(line, "VmHWM:") && return parse(Int, split(line)[2]) / 2^10
    end
    return NaN
end

function line(name::String, f, reference)::Nothing
    f()                                                   # (compiled)
    reset()
    before = peak()
    seconds = @elapsed (result = f())
    x = Float64.(vec(result.x))
    @printf("    %-44s %9.3f s  %9.1f MiB above what it had | %-10s | x apart %.1e\n",
            name, seconds, peak() - before, result.status,
            reference === nothing ? 0.0 :
            norm(x .- reference) / norm(reference))
    return nothing
end

for n in (2_000, 4_000, 8_000, 16_000)
    q = graded(n)
    q32 = Quadratic{Float32}(q)
    d = q.D.diag
    under(T) = count(<=(sqrt(eps(T)) * maximum(d)), d)
    @printf("\n%d rows: the small set has %d of them in Float64 and %d (%.0f%%) in Float32\n",
            n, under(Float64), under(Float32), 100 * under(Float32) / n)
    reference = vec(solve(q).x)
    line("Float64, solve(q)", () -> solve(q), nothing)
    line("Float32, solve(q)", () -> solve(q32), reference)
    line("Float32, smallDiagonal = ε",
         () -> solve(q32; method = DirectSolve(Float32;
                                               smallDiagonal = eps(Float32))),
         reference)
    line("Float32, conjugate gradients",
         () -> solve(q32; method = ConjugateGradient(Float32)), reference)
end
