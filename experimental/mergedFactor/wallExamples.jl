# The merged solve near a wall, with the wall's span named and without it:
# the package's rule examples brought to a wall, and quadratics without
# rule parts held to equalities there. Against dense references in
# BigFloat (packageExamples.jl: `heldReference`, `onS`). From the
# repository's root:
#
#     julia --project=ENV experimental/mergedFactor/wallExamples.jl [OUT]
#
# A quadratic is brought to a wall by a group along the eigenvectors of its
# least eigenvalues on the equalities' subspace, which moves them to δ (and
# the second to 10δ where two are moved). A line has the errors of x in ε:
# without a span after 0, 1 and 2 rounds; with every moved vector named as
# the span after 0 and 1; where two were moved, with the first alone named
# after 0, 1 and 2; where one was moved, with it moved off by 1e-3 of its
# length; then the count beside the exact one, what the span's fields kept
# of their coupling to the complement, and the package's solve with the
# span (conjugate gradients beside rule parts, where its direct method
# refuses a span; `solve(q; wall)` without them) with its status.
using LinearAlgebra, Random, Printf
include(joinpath(@__DIR__, "mergedFactor.jl"))
include(joinpath(@__DIR__, "packageExamples.jl"))
using .MergedFactor: MergedFactor, mergedSolve
using .PackageExamples: ruleQuadratic, RULE_SHAPES, ProductsOnlyRule,
    mixedQuadratic, photonicData, heldReference, onS, rnd
using Quadratics: Quadratics, Quadratic, LowRank, Equalities, solve,
    ConjugateGradient
const Quad = Quadratics

relativeTo(found, x)::Float64 = found === nothing ? NaN :
    Float64(norm(big.(Array(found)) .- x) / norm(x)) / eps()

const LINES = String[]
# One line: q at its wall with the moved vectors V (on the rows of the
# quadratic that is solved), against the reference of `reference`.
function report(kind::String, label::String, q::Quadratic, V::Matrix,
                reference::Quadratic = q; o...)::Nothing
    R = Quad.isMixed(reference) ? Quad._realification(reference) : reference
    ref = heldReference(R)
    x, exact = onS(ref), count(<(0), ref.values)
    e(; kw...) = relativeTo(mergedSolve(q; o..., kw...).x, x)
    spanned = mergedSolve(q; o..., wall = V)
    two = size(V, 2) == 2
    off = V .+ 1e-3 .* rnd(MersenneTwister(3), eltype(V), size(V)...) ./
               sqrt(size(V, 1))
    package = try
        found = q.rules === nothing ? solve(q; wall = V) :
                solve(q; wall = V, method = ConjugateGradient(real(eltype(R))))
        (relativeTo(found.x, x), found.status)
    catch err
        (NaN, Symbol(nameof(typeof(err))))
    end
    number(v) = isnan(v) ? "" : @sprintf("%.3g", v)
    line = join((kind, label, size(V, 1),
                 @sprintf("%.2e", Float64(ref.values[1])),
                 @sprintf("%.2e", Float64(ref.values[2])),
                 number(e()), number(e(; rounds = 1)), number(e(; rounds = 2)),
                 number(relativeTo(spanned.x, x)),
                 number(e(; wall = V, rounds = 1)),
                 number(two ? NaN : e(; wall = off)),
                 (number(two ? e(; wall = V[:, 1:1], rounds = r) : NaN)
                  for r in 0:2)...,
                 something(spanned.negativeCount, "none"), exact,
                 @sprintf("%.1e", spanned.done.coupling), number(package[1]),
                 package[2]), '\t')
    push!(LINES, line)
    println(line)
    flush(stdout)
    return nothing
end

# `make(extra)` brought to its wall: its least eigenvalues on the
# equalities' subspace moved to δ, 10δ, … by a group along their vectors;
# with the vectors.
function atWall(make, δ::Float64, vectors::Int = 1)::Tuple
    base = make(sizes -> [])
    T = eltype(base)
    ref = heldReference(base)
    V = ref.vectors[:, 1:vectors]
    V = T <: Complex ? T.(V) : T.(real.(V))
    to = [10.0^(j - 1) * δ - Float64(ref.values[j]) for j in 1:vectors]
    return make(sizes -> [LowRank(V, zeros(T, vectors),
                                  Matrix{T}(Diagonal(to)))]), V
end

stiff(T, core) = sizes -> [LowRank(rnd(MersenneTwister(77), T, sum(sizes), 3),
                                   rnd(MersenneTwister(78), T, 3),
                                   Matrix{T}(Diagonal([core, sqrt(core),
                                                       1.0])))]
println(join(("kind", "quadratic", "rows", "λ₁", "λ₂", "plain", "plain1",
              "plain2", "span", "span1", "movedOff", "one", "one1", "one2",
              "count", "exact", "coupling", "package", "status"), '\t'))
# The package's operator rule and port rule (shapes 2 and 4), real and
# complex, beside stiff columns, the rule factored or by products.
for T in (Float64, ComplexF64), i in (2, 4), core in (1e4, 1e10),
        δ in (1e-4, 1e-8), factorization in (true, false)
    make = extra -> ruleQuadratic(
        MersenneTwister(600 + i), T; RULE_SHAPES[i]..., shift = 3.0,
        factorization, extra = sizes -> [stiff(T, core)(sizes); extra(sizes)])
    q, V = atWall(make, δ)
    report("shapes", "$T shape $i core $core δ $δ " *
           (factorization ? "factored" : "products"), q, V)
end
# The same held to two equalities, two eigenvalues moved.
for T in (Float64, ComplexF64), i in (2, 4), δ in (1e-4, 1e-8)
    held = sizes -> [stiff(T, 1e10)(sizes);
                     Equalities(rnd(MersenneTwister(79), T, sum(sizes), 2),
                                rnd(MersenneTwister(80), T, 2))]
    make = extra -> ruleQuadratic(
        MersenneTwister(700 + i), T; RULE_SHAPES[i]..., shift = 3.0,
        extra = sizes -> [held(sizes); extra(sizes)])
    q, V = atWall(make, δ, 2)
    report("held", "$T shape $i held to 2 δ $δ", q, V)
end
# The photonic shape on mixed fields, the span on the realification's rows.
for m in (6, 24), factorization in (true, false), δ in (1e-4, 1e-8)
    rng = MersenneTwister(400 + m)
    data = photonicData(rng, m; shift = 2.0)
    U = randn(rng, ComplexF64, 2m, 3) ./ sqrt(2m)
    data = merge(data, (groups = [
        data.groups; (U = U, β = randn(rng, ComplexF64, 3),
                      C = ComplexF64[1e10 0 0; 0 1e5 0; 0 0 1.0],
                      support = [1, 2])],))
    base = heldReference(Quad._realification(
        mixedQuadratic(data, Float64; factorization)))
    v = Float64.(real.(base.vectors[:, 1]))
    data = merge(data, (groupsRows = [
        (U = reshape(v, :, 1), β = zeros(1),
         C = fill(δ - Float64(base.values[1]), 1, 1), support = [1, 2])],))
    report("photonic", "m $m δ $δ " * (factorization ? "factored" : "products"),
           mixedQuadratic(data, Float64; factorization), reshape(v, :, 1))
end
# A rule known by its products in the working precision.
for seed in 1:3, δ in (1e-4, 1e-8)
    rng = MersenneTwister(500 + seed)
    m, n₂ = 12, 8
    n = m + n₂
    R₀ = Matrix(Symmetric(randn(rng, m, m)))
    parts = (; b = randn(rng, n), D = [zeros(m); 1 .+ rand(rng, n₂)],
             blockSizes = [m, n₂],
             couplings = Quad.PointwiseCoupling(2, 1, 1:n₂, 1:n₂,
                                                0.4 .* randn(rng, n₂)))
    ϑ = Quad.DiagonalParameter(0.5, 3 .+ rand(rng, m))
    heavy = LowRank(randn(rng, n, 3), randn(rng, 3),
                    Matrix(Diagonal([1e10, 1e5, 1.0])))
    dense(groups) = Quadratic{Float64}(
        n; parts..., lowRank = groups,
        rules = Quad.RuleTerm(1, Quad.DenseRule(R₀; factorization = false), ϑ))
    base = heldReference(dense([heavy]))
    v = Float64.(real.(base.vectors[:, 1]))
    along = LowRank(reshape(v, :, 1), zeros(1),
                    fill(δ - Float64(base.values[1]), 1, 1))
    report("products", "seed $seed δ $δ",
           Quadratic{Float64}(n; parts..., lowRank = [heavy, along],
                              rules = Quad.RuleTerm(1, ProductsOnlyRule(R₀),
                                                    ϑ)),
           reshape(v, :, 1), dense([heavy, along]))
end
# Without rule parts: stiff columns and two equalities, two eigenvalues
# moved; the factored form held to.
for T in (Float64, ComplexF64), n in (24, 60), seed in 1:3
    rng = Xoshiro(900 + seed)
    parts = (; b = randn(rng, T, n), D = 0.5 .+ rand(rng, n))
    groups = [LowRank(randn(rng, T, n, 4), randn(rng, T, 4),
                      Matrix{T}(Diagonal([1e10, 1e5, 1.0, -0.3]))),
              Equalities(randn(rng, T, n, 2), randn(rng, T, 2))]
    base = heldReference(Quadratic{T}(n; parts..., lowRank = groups))
    V = base.vectors[:, 1:2]
    V = T <: Complex ? T.(V) : T.(real.(V))
    to = [1e-8 - Float64(base.values[1]), 1e-7 - Float64(base.values[2])]
    along = LowRank(V, zeros(T, 2), Matrix{T}(Diagonal(to)))
    report("plain", "$T n $n seed $seed δ 1e-8",
           Quadratic{T}(n; parts..., lowRank = [groups; along]), V;
           dense = false)
end
isempty(ARGS) || write(ARGS[1], join(LINES, '\n') * '\n')
