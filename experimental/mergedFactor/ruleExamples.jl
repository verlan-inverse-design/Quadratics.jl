# The merged solve with rule parts on the package's own rule examples
# (packageExamples.jl), against their dense references in BigFloat: the
# shapes that the direct methods distinguish with stiff columns added, the
# same held to equalities, the photonic shape on mixed fields, and a rule
# known by its products in the working precision. From the repository's
# root:
#
#     julia --project=ENV experimental/mergedFactor/ruleExamples.jl [FILE]
#
# One line a quadratic (to FILE, tab-separated, where one is named): the
# least eigenvalue of A on the equalities' subspace; ‖x̂ − x‖/(ε‖x‖) of the
# merged solve without rounds, with one and with two, and of `solve(q)`
# with its status; the counts (merged, exact, the package's); what the
# merged solve's step amplifies (`done.cancellation`) and the rounds it
# kept without being asked and when asked for two.
using LinearAlgebra, Random, Printf
include(joinpath(@__DIR__, "mergedFactor.jl"))
include(joinpath(@__DIR__, "packageExamples.jl"))
using .MergedFactor: MergedFactor, mergedSolve
using .PackageExamples: ruleQuadratic, RULE_SHAPES, ProductsOnlyRule,
    mixedQuadratic, photonicData, heldReference, onS, rnd
using Quadratics: Quadratics, Quadratic, LowRank, Equalities, solve
const Quad = Quadratics

relativeTo(found, x)::Float64 = found === nothing ? NaN :
    Float64(norm(big.(Array(found)) .- x) / norm(x)) / eps()

const LINES = String[]
function report(kind::String, label::String, q::Quadratic,
                reference::Quadratic = q)::Nothing
    R = Quad.isMixed(reference) ? Quad._realification(reference) : reference
    ref = heldReference(R)
    x, exact = onS(ref), count(<(0), ref.values)
    package = solve(q)
    plain = mergedSolve(q)
    one = mergedSolve(q; rounds = 1)
    two = mergedSolve(q; rounds = 2)
    line = join((kind, label, @sprintf("%.3e", Float64(minimum(ref.values))),
                 @sprintf("%.3g", relativeTo(plain.x, x)),
                 @sprintf("%.3g", relativeTo(one.x, x)),
                 @sprintf("%.3g", relativeTo(two.x, x)),
                 @sprintf("%.3g", relativeTo(package.x, x)), package.status,
                 something(plain.negativeCount, "none"), exact,
                 something(package.negativeCount, "none"),
                 @sprintf("%.3g", plain.done.cancellation), plain.done.rounds,
                 two.done.rounds), '\t')
    push!(LINES, line)
    println(line)
    flush(stdout)
    return nothing
end

stiff(T) = sizes -> [LowRank(rnd(MersenneTwister(77), T, sum(sizes), 3),
                             rnd(MersenneTwister(78), T, 3),
                             Matrix{T}(Diagonal([1e10, 1e5, 1.0])))]
println(join(("kind", "quadratic", "λmin", "merged", "oneRound", "twoRounds",
              "package", "status", "count", "exact", "packageCount",
              "amplifies", "roundsUnasked", "roundsOfTwo"), '\t'))
for T in (Float64, ComplexF64), (i, shape) in enumerate(RULE_SHAPES),
        shift in (3.0, 0.0), factorization in (true, false), seed in 1:2
    q = ruleQuadratic(MersenneTwister(100 * seed + i), T; shape..., shift,
                      factorization, extra = stiff(T))
    report("shapes", "$T shape $i shift $shift " *
           (factorization ? "factored" : "products") * " seed $seed", q)
end
for T in (Float64, ComplexF64), (i, shape) in enumerate(RULE_SHAPES),
        shift in (3.0, 0.0), seed in 1:2
    both = sizes -> [stiff(T)(sizes);
                     Equalities(rnd(MersenneTwister(79), T, sum(sizes), 2),
                                rnd(MersenneTwister(80), T, 2))]
    q = ruleQuadratic(MersenneTwister(200 * seed + i), T; shape..., shift,
                      extra = both)
    report("held", "$T shape $i shift $shift held to 2 seed $seed", q)
end
for (shift, factorization, improper) in
        ((2.0, true, false), (2.0, false, true), (-0.5, true, true),
         (-0.5, false, false)), m in (6, 24, 48), heavy in (false, true)
    rng = MersenneTwister(400 + m)
    data = photonicData(rng, m; shift, improper)
    if heavy
        U = randn(rng, ComplexF64, 2m, 3) ./ sqrt(2m)
        C = ComplexF64[1e10 0 0; 0 1e5 0; 0 0 1.0]
        data = merge(data, (groups = [
            data.groups; (U = U, β = randn(rng, ComplexF64, 3), C = C,
                          support = [1, 2])],))
    end
    report("photonic", "m $m shift $shift " *
           (factorization ? "factored" : "products") *
           (improper ? " improper" : "") * (heavy ? " stiff" : ""),
           mixedQuadratic(data, Float64; factorization))
end
for seed in 1:8
    rng = MersenneTwister(500 + seed)
    m, n₂ = 12, 8
    n = m + n₂
    R₀ = Matrix(Symmetric(randn(rng, m, m)))
    parts = (; b = randn(rng, n), D = [zeros(m); 1 .+ rand(rng, n₂)],
             blockSizes = [m, n₂],
             couplings = Quad.PointwiseCoupling(2, 1, 1:n₂, 1:n₂,
                                                0.4 .* randn(rng, n₂)),
             lowRank = LowRank(randn(rng, n, 3), randn(rng, 3),
                               Matrix(Diagonal([1e10, 1e5, 1.0]))))
    ϑ = Quad.DiagonalParameter(0.5, 3 .+ rand(rng, m))
    term(rule) = Quad.RuleTerm(1, rule, ϑ)
    report("products", "seed $seed",
           Quadratic{Float64}(n; parts..., rules = term(ProductsOnlyRule(R₀))),
           Quadratic{Float64}(n; parts..., rules = term(
               Quad.DenseRule(R₀; factorization = false))))
end
isempty(ARGS) || write(ARGS[1], join(LINES, '\n') * '\n')
