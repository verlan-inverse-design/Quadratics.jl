# What the merged solve costs on the parts beyond a diagonal and factor
# groups (offset parts, couplings, mixed fields, no factor group, rule
# parts), beside the package's solve, in one process. From the
# repository's root:
#
#     julia --project=ENV experimental/mergedFactor/costParts.jl
#
# Times are the least of a few calls (`best`, costFinal.jl's), in ms, on
# whatever cores the process has: the first line printed says which
# threads. The rule examples are the package's own (packageExamples.jl:
# `ruleQuadratic`, the photonic shape), at sizes above its tests'.
include(joinpath(@__DIR__, "..", "columnFactor", "costFinal.jl"))
include(joinpath(@__DIR__, "mergedFactor.jl"))
using .MergedFactor: MergedFactor, mergedSolve
const MF = MergedFactor
const Quad = Quadratics
include(joinpath(@__DIR__, "packageExamples.jl"))
using .PackageExamples: ruleQuadratic, RULE_SHAPES, mixedQuadratic,
    photonicData, rnd
BLAS.set_num_threads(parse(Int, get(ENV, "BLAS_THREADS", "1")))

function partsLine(name::String, q::Quadratic)::Nothing
    found = mergedSolve(q)
    found.x === nothing &&
        return println(rpad(name, 58), " declined: ", found.done.declined)
    package = solve(q)
    agree = Float64(norm(Array(found.x) .- Array(package.x)) /
                    norm(Array(package.x)))
    t = (; solve = best(() -> solve(q)),
         merged = best(() -> mergedSolve(q; count = false)),
         counted = best(() -> mergedSolve(q)),
         round = best(() -> mergedSolve(q; count = false, rounds = 1)))
    @printf("%-58s n %6d  solve(q) %9.3f ms  merged %9.3f (%5.2f×)  counted %9.3f (%5.2f×)  one round %9.3f (%5.2f×)  factor %s, differs %.1e\n",
            name, q.n, t.solve, t.merged, t.merged / t.solve, t.counted,
            t.counted / t.solve, t.round, t.round / t.solve,
            found.done.factor, agree)
    flush(stdout)
    return nothing
end

@printf("%d Julia threads, %d BLAS threads\n", Threads.nthreads(),
        BLAS.get_num_threads())
for (n, F) in ((4000, 115), (20000, 38))
    rng = Xoshiro(1)
    base = grown(F; n)(rng)
    g = only(base.lowRank)
    U, β, C = Array(g.U), Array(g.β), Array(g.C)
    b, d = Array(base.b), Array(base.D.diag)
    half = n ÷ 2
    across = [LowRank{Float64}(U, β, C; support = [1, 2])]
    partsLine("diagonal and groups (the cost table's program)", base)
    partsLine("an offset part",
              Quadratic{Float64}(n; b, lowRank = [g],
                                 D = Quad.OffsetDiagonal(d, randn(rng, n))))
    partsLine("couplings in pairs",
              Quadratic{Float64}(n; b, D = 2 .+ d, blockSizes = [half, half],
                                 lowRank = across,
                                 couplings = Quad.PointwiseCoupling(
                                     1, 2, 0.5 .* randn(rng, half))))
    third = n ÷ 4
    partsLine("couplings in chains of three",
              Quadratic{Float64}(
                  n; b, D = 3 .+ d, blockSizes = [third, third, n - 2third],
                  lowRank = [LowRank{Float64}(U, β, C; support = [1, 2, 3])],
                  couplings = [Quad.PointwiseCoupling(
                                   1, 2, 0.5 .* randn(rng, third)),
                               Quad.PointwiseCoupling(
                                   2, 3, collect(1:third), collect(1:third),
                                   0.5 .* randn(rng, third))]))
    partsLine("pairs without a factor group",
              Quadratic{Float64}(n; b, D = 2 .+ d, blockSizes = [half, half],
                                 couplings = Quad.PointwiseCoupling(
                                     1, 2, 0.5 .* randn(rng, half))))
    # Groups on separate blocks, which the merged solve stacks into one
    # basis, beside the one group across both blocks above.
    partsLine("two real blocks, a group on each",
              Quadratic{Float64}(
                  n; b, D = d, blockSizes = [half, half],
                  lowRank = [LowRank{Float64}(U[1:half, :], β, C;
                                              support = [1]),
                             LowRank{Float64}(U[half+1:n, :], β, C;
                                              support = [2])]))
    partsLine("two real blocks, one group across both",
              Quadratic{Float64}(n; b, D = d, blockSizes = [half, half],
                                 lowRank = across))
    # Mixed fields: a real block of half the rows and a complex one of a
    # quarter as many coordinates, a group on each and one across both.
    quarter = half ÷ 2
    Uc = complex.(U[half+1:half+quarter, :], U[half+quarter+1:n, :])
    partsLine("mixed fields, one complex group across both",
              Quadratic(n; blockSizes = [half, quarter],
                        fields = [:real, :complex], b, D = d[1:half+quarter],
                        lowRank = [LowRank(vcat(complex.(U[1:half, :]), Uc),
                                           complex.(β), Matrix{ComplexF64}(C);
                                           support = [1, 2])]))
    partsLine("a complex field on one block",
              Quadratic{ComplexF64}(
                  half; b = complex.(b[1:half], b[half+1:n]), D = d[1:half],
                  lowRank = [LowRank{ComplexF64}(
                      complex.(U[1:half, :], U[half+1:n, :]), complex.(β),
                      Matrix{ComplexF64}(C))]))
    partsLine("mixed fields, a group on each",
              Quadratic(n; blockSizes = [half, quarter],
                        fields = [:real, :complex], b, D = d[1:half+quarter],
                        lowRank = [LowRank(U[1:half, :], β, C; support = [1]),
                                   LowRank(Uc, complex.(β),
                                           Matrix{ComplexF64}(C);
                                           support = [2])]))
end
# Rule parts: the package's shapes with stiff columns added, the rule
# factored and known by its products, and the photonic shape on mixed
# fields.
stiff(T) = sizes -> [LowRank(rnd(MersenneTwister(77), T, sum(sizes), 12),
                             rnd(MersenneTwister(78), T, 12),
                             Matrix{T}(Diagonal(10.0 .^ range(10, 0; length = 12))))]
for m in (128, 512), factorization in (true, false)
    how = factorization ? "factored" : "by products"
    partsLine("an operator rule of $m pixels, $how",
              ruleQuadratic(MersenneTwister(1), Float64; RULE_SHAPES[2]..., m,
                            n₂ = m, n₃ = m, shift = 3.0, factorization,
                            extra = stiff(Float64)))
    partsLine("a port rule of $m pixels, $how",
              ruleQuadratic(MersenneTwister(2), Float64; RULE_SHAPES[4]..., m,
                            n₂ = m, n₃ = m, shift = 3.0, factorization,
                            extra = stiff(Float64)))
    data = photonicData(MersenneTwister(3), m; shift = 2.0)
    U = randn(MersenneTwister(4), ComplexF64, 2m, 12) ./ sqrt(2m)
    data = merge(data, (groups = [
        data.groups; (U = U, β = randn(MersenneTwister(5), ComplexF64, 12),
                      C = Matrix{ComplexF64}(Diagonal(
                          10.0 .^ range(10, 0; length = 12))),
                      support = [1, 2])],))
    partsLine("the photonic shape, $m pixels, $how",
              mixedQuadratic(data, Float64; factorization))
end
