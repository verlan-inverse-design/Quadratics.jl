# The prototype's own tests, run by hand, from the repository's root:
#
#     julia --project=. experimental/familyForms/tests.jl
#
# The package's tests do not run them.
using LinearAlgebra, Random, Test
using Quadratics: Quadratics, Equalities, LowRank, PointwiseCoupling,
                  Quadratic, solve
include(joinpath(@__DIR__, "familyForms.jl"))
using .FamilyForms: formBasis, independentFactors, independentForms, solveForms

setprecision(BigFloat, 400)

# A quadratic's matrix and its solution on the equalities, both exact.
function exact(q::Quadratic{T}; b = q.b, offsets = true)::NamedTuple where {T}
    TB = Complex{BigFloat}
    A = q.D === nothing ? zeros(TB, q.n, q.n) : Matrix{TB}(q.D)
    h = b === nothing ? zeros(TB, q.n) : TB.(b)
    B, φ = zeros(TB, q.n, 0), TB[]
    for (; ξ, globalRows, globalCols) in something(q.couplings, ())
        A[CartesianIndex.(globalRows, globalCols)] .+= ξ
        A[CartesianIndex.(globalCols, globalRows)] .+= conj.(ξ)
    end
    for (; U, C, β, support, hard) in q.lowRank
        rows = Quadratics._globalRows(q.layout, support)
        V = zeros(TB, q.n, size(U, 2))
        V[rows, :] .= U
        hard && ((B, φ) = ([B V], [φ; offsets .* β]); continue)
        A += V * TB.(C) * V'
        offsets && (h -= V * (TB.(C) * TB.(β)))
    end
    m = length(φ)
    x = ([A B; B' zeros(TB, m, m)] \ [h; -φ])[1:q.n]
    N = nullspace(ComplexF64.(B)')
    return (; x, negatives = count(<(0), eigvals(Hermitian(
        ComplexF64.(N' * A * N)))))
end
apart(x, y, T) = Float64(norm(big.(x) .- y) / norm(y)) / eps(real(T))

# The value Σ (Uᴴx + β)ᴴC(Uᴴx + β) of factor groups at x.
value(parts, x) = sum(parts) do (U, C, β)
    v = big.(U)' * x .+ big.(β)
    real(dot(v, big.(C) * v))
end

@testset "a basis of the columns, T = $T" for T in (Float32, Float64,
                                                    ComplexF64)
    rng = Xoshiro(3)
    V = randn(rng, T, 7, 3)
    U = [V V * randn(rng, T, 3, 2) V[:, 1] .+ T(1e-4) .* randn(rng, T, 7)]
    basis = formBasis(U, [1.0, 2.0, 3.0, 10.0, 20.0, 5.0])
    TE = Quadratics._extendedType(T)
    @test !basis.apart && size(basis.R, 2) <= 7
    @test norm(big.(basis.R) * big.(basis.N) .- big.(U)) <=
          1000 * eps(real(TE)) * norm(U)
    @test formBasis(V, ones(3)).apart
end

@testset "the same function of x, T = $T" for T in (Float64, ComplexF64)
    rng = Xoshiro(5)
    V = randn(rng, T, 6, 2)
    U = [V V * randn(rng, T, 2, 2)]
    G = randn(rng, T, 4, 4)
    C = Matrix(Hermitian(G + G')) .* [1e9 1 1 1; 1 1e9 1 1; 1 1 1 1; 1 1 1 1]
    β = randn(rng, T, 4)
    d = 1 .+ rand(rng, 6)
    form = independentFactors(formBasis(U, [4, 3, 2, 1]), C, β, d)
    @test size(form.U, 2) == 2
    for _ in 1:3
        x = big.(randn(rng, T, 6))
        now = value([(form.U, Diagonal(form.Δ), form.β)], x) +
              2 * real(dot(x, form.force)) + form.constant
        given = value([(U, C, β)], x)
        @test abs(now - given) <= 1e-28 * abs(given)
    end
end

# Two families of products xᵢ(aᵀx + β), with offsets of their own, beside a
# heavy square of aᵀx: most of the core's entries are zero until the
# elimination fills them, with rounding where nothing is left, and the forces
# do not lie in what the core reaches.
@testset "products of the entries with one form, $seed" for seed in 1:20
    rng = Xoshiro(seed)
    n = 6
    a = abs.(randn(rng, n))
    U = [Matrix(1.0I, n, n) a a]
    C = zeros(n + 2, n + 2)
    C[1:n, n+1:n+2] .= 1e-3 .* randn(rng, n, 2) .* rand(rng, Bool, n, 2)
    C .+= C'
    C[n+1, n+1] = 1e4
    β = [zeros(n); randn(rng, 2)]
    form = independentFactors(formBasis(U, sum(abs, C; dims = 2)[:]), C, β,
                              ones(n))
    f = big.(form.U) * (form.Δ .* form.β) .+ form.force
    @test norm(f .- big.(U) * (big.(C) * big.(β))) <= 1e-28 * norm(f)
end

# Heavy columns whose core has rank two to its rounding, and a light one in
# their span, which that rounding hides from a sum of the cores.
function lightOne(w)
    rng = Xoshiro(7)
    V, G = randn(rng, 6, 3), randn(rng, 3, 2)
    C = w * G * G'
    return Quadratic{Float64}(6; b = randn(rng, 6), blockSizes = [6],
        D = Diagonal(1 .+ rand(rng, 6)),
        lowRank = [LowRank{Float64}(V, randn(rng, 3), (C + C') / 2;
                                    support = [1]),
                   LowRank{Float64}(V * randn(rng, 3, 1), randn(rng, 1),
                                    [1.0;;]; support = [1])])
end

@testset "a light family in the span of heavy ones, 2^$e" for e in (30, 40)
    q = lightOne(2.0^e)
    (; x, negatives) = exact(q)
    @test apart(solve(q).x, x, Float64) > 1e4       # (what it is for)
    @test apart(solve(independentForms(q)).x, x, Float64) < 100
    now = solveForms(q)
    @test apart(now.x, x, Float64) < 100
    @test now.negativeCount == negatives
end

# Three heavy columns beside a diagonal with one light row, which all three
# forces could be scaled to.
@testset "one light row of the diagonal, T = $T" for T in (Float32, Float64)
    rng = Xoshiro(13)
    top = 1 / eps(T)
    q = Quadratic{T}(3; b = top .* randn(rng, T, 3),
                     D = Diagonal(T[1, 2 * top, top]), blockSizes = [3],
                     lowRank = [LowRank{T}(randn(rng, T, 3, 3), zeros(T, 3),
                                           Matrix{T}(-top^2 * I, 3, 3);
                                           support = [1])])
    (; x, negatives) = exact(q)
    now = solveForms(q)
    @test apart(now.x, x, T) < 200
    @test now.negativeCount == negatives == 3
    @test now.status === :notConcave
end

@testset "nothing to combine" begin
    rng = Xoshiro(9)
    q = Quadratic{Float64}(6; b = randn(rng, 6), D = Diagonal(ones(6)),
        blockSizes = [6], lowRank = [LowRank{Float64}(randn(rng, 6, 2),
            randn(rng, 2), Matrix(2.0I, 2, 2); support = [1])])
    @test independentForms(q) === q
end

# Three heavy families on two blocks, the third's column in the span of the
# others', with an equality, couplings and a core of the opposite sign.
function across(T, w; equality, coupled, sign = 1)
    rng = Xoshiro(11)
    V, W = randn(rng, T, 5, 2), randn(rng, T, 4, 1)
    heavy(r) = Matrix{T}(w * I, r, r)
    groups = Any[LowRank{T}(V, randn(rng, T, 2), heavy(2); support = [1]),
              LowRank{T}(W, randn(rng, T, 1), heavy(1); support = [2]),
              LowRank{T}([V * randn(rng, T, 2, 1); 2 .* W],
                         randn(rng, T, 1), T(sign) .* heavy(1);
                         support = [1, 2])]
    equality && push!(groups, Equalities(randn(rng, T, 9, 1),
                                         randn(rng, T, 1); support = [1, 2]))
    couplings = coupled ? [PointwiseCoupling(1, 2, [1, 2], [1, 2],
                                             randn(rng, T, 2) ./ 4)] : nothing
    q = Quadratic{T}(9; b = randn(rng, T, 9), lowRank = groups, couplings,
                     D = Diagonal(1 .+ rand(rng, real(T), 9)),
                     blockSizes = [5, 4])
    return q, randn(rng, T, 9, 2)
end

@testset "across blocks, T = $T, equality $equality, coupled $coupled, \
          $sign" for T in (Float32, Float64, ComplexF64),
    equality in (false, true), coupled in (false, true), sign in (1, -1)

    q, W = across(T, T === Float32 ? 1e5 : 1e12; equality, coupled, sign)
    (; x, negatives) = exact(q)
    now = solveForms(q)
    @test apart(now.x, x, T) < 200
    @test now.negativeCount == negatives
    @test now.status === (negatives == 0 ? :converged : :notConcave)
    fields = solveForms(q, W).x
    for k in 1:2
        y = exact(q; b = W[:, k], offsets = false).x
        @test apart(fields[:, k], y, T) < 200
    end
end
