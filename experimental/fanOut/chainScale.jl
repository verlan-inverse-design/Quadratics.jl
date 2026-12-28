# A reproducer for Sean, found by the fan-out study's sweep of a chain (the
# README beside this file, "Found on the way", 12): on a long chain of
# blocks most of the direct solve is one number.
#
# The solve's compression takes ‖A‖, whose factored term is ‖U|C|Uᴴ‖
# (`_factoredScale`, src/quadratic.jl): the largest eigenvalue of the
# stacked groups' Gram matrix balanced by their cores, which `_gramNorm²`
# takes from all of that matrix's eigenvalues (`hermitianEigenvalues`). A
# block plan takes it chunk by chunk, and `:auto` takes a chain as one
# chunk: the matrix is of the order of all the chain's columns, and its
# eigenvalues are a tridiagonalization of that order on one thread, at
# every solve. The matrix itself is a band: a family joins two neighbouring
# blocks, so its columns meet those of its own link and of the links beside
# it only.
#
# From the repository's root:
#
#     julia --project=. --threads=4 experimental/fanOut/chainScale.jl [--long]
#
# prints, for chains of 32 to 1024 blocks of 200 rows (and 2048 with
# `--long`, a minute a solve), a family of three columns a link
# (`inChain` of `experimental/familyForms/measureFast.jl`):
#
#   - the direct solve's time (the least of three warm calls with a reused
#     workspace), the time of `_factoredScale` on the Gram matrix already
#     formed, and the share of the solve that it is;
#   - the matrix's order, and its half-band;
#   - the same number by other ways, each with its time and how far it is
#     from the package's: LAPACK's eigenvalues, all of them and the largest
#     alone; the largest Ritz value of 10, 20 and 40 steps of Lanczos from a
#     fixed start (from below); the largest row sum of the matrix's moduli
#     (a bound from above, one pass);
#   - the number as a bound that is proven (asked by the session on the
#     solve, 2026-12-27): Lanczos until two steps in a row move its Ritz
#     value θ by no more than 4ε of itself, then the Cholesky factorization
#     of μ − G with μ = θ(1 + c·p·ε), p the order, whose success says that
#     no eigenvalue lies above μ. On the dense matrix (the products by
#     BLAS, the factorization by LAPACK and by the package's
#     `isPositiveDefinite`) and on the band (BLAS's `sbmv`, LAPACK's
#     `dpbtrf`), with the c at which the factorization succeeds.
#
# Nothing here changes the package: the ways beside its own are for the
# cost of the number only. What the solve needs of it (a bound, or the
# norm to the last place, which `normBound(q)` shares bit for bit) is the
# package's to say.
using LinearAlgebra, Printf, Random
using LinearAlgebra: BlasInt
using Quadratics: Quadratics, solve
include(joinpath(@__DIR__, "..", "familyForms", "measureFast.jl"))
BLAS.set_num_threads(4)

const LONG = "--long" in ARGS

# The least of `calls` timings of f, in seconds.
function least(f::Function; calls::Int = 3)::Float64
    return minimum([(@elapsed f()) for _ in 1:calls])
end

# Lanczos for the largest eigenvalue of a real symmetric operator on
# vectors of length n, `times!(w, v)` writing its product with v into w,
# from a fixed random start and without reorthogonalization: the largest
# Ritz value after `steps` steps (at most the largest eigenvalue, but for
# rounding), and the steps taken. With `steps = 0` it stops when two steps
# in a row have moved the Ritz value by no more than 4ε of itself, or
# after `most` steps.
function lanczos(times!::Function, n::Int; steps::Int = 0,
                 most::Int = 500)::Tuple{Float64, Int}
    v = randn(Xoshiro(2), n)
    v ./= norm(v)
    before, w = zero(v), similar(v)
    α, β = Float64[], Float64[]
    θ, still = -Inf, 0
    last_ = steps > 0 ? steps : most
    for step in 1:last_
        times!(w, v)
        push!(α, dot(v, w))
        w .-= α[end] .* v
        isempty(β) || (w .-= β[end] .* before)
        now = eigmax(SymTridiagonal(α, β))
        still = abs(now - θ) <= 4eps(Float64) * abs(now) ? still + 1 : 0
        θ = now
        steps == 0 && still == 2 && return θ, step
        left = norm(w)
        (step == last_ || iszero(left)) && return θ, step
        push!(β, left)
        before, v, w = v, w ./ left, before
    end
    return θ, last_
end

# The largest |i − j| of a nonzero entry of M.
function halfBand(M::AbstractMatrix)::Int
    return maximum(abs(index[1] - index[2]) for index in findall(!iszero, M);
                   init = 0)
end

# The upper band of the symmetric M as LAPACK stores it: M[i, j] at
# [kd + 1 + i − j, j] for j − kd ≤ i ≤ j.
function banded(M::Matrix{Float64}, kd::Int)::Matrix{Float64}
    n = size(M, 1)
    band = zeros(kd + 1, n)
    for above in 0:min(kd, n - 1)
        view(band, kd + 1 - above, 1+above:n) .= diag(M, above)
    end
    return band
end

# Whether the Cholesky factorization of μ − M succeeds: by LAPACK on the
# dense matrix, by the package (`isPositiveDefinite`, through its backend),
# and by LAPACK on the band.
function provenDense(M::Matrix{Float64}, μ::Float64)::Bool
    return issuccess(cholesky!(Hermitian(μ * I - M); check = false))
end
function provenByPackage(M::Matrix{Float64}, μ::Float64)::Bool
    return Quadratics.isPositiveDefinite(μ * I - M)
end
function provenOnBand(band::Matrix{Float64}, kd::Int, μ::Float64)::Bool
    shifted = -band
    view(shifted, kd + 1, :) .+= μ
    return bandCholesky!(shifted, kd) == 0
end

# LAPACK's Cholesky factorization of a symmetric band in its upper storage
# (`dpbtrf`, which LinearAlgebra does not wrap), in place: its `info`, zero
# where the band is positive definite to the factorization's rounding.
function bandCholesky!(band::Matrix{Float64}, kd::Int)::Int
    info = Ref{BlasInt}(0)
    ccall((BLAS.@blasfunc(dpbtrf_), BLAS.libblastrampoline), Cvoid,
          (Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{Float64},
           Ref{BlasInt}, Ptr{BlasInt}, Clong),
          'U', size(band, 2), kd, band, size(band, 1), info, 1)
    return Int(info[])
end

# One way of taking the number: its time (the least of `calls`) and how far
# its value is from `exact`.
function way(name::String, f::Function, exact::Real; calls::Int = 3)::Nothing
    value = f()
    @printf("    %-44s %10.2f ms   %+.2e of the package's\n", name,
            1e3 * least(f; calls), value / exact - 1)
    flush(stdout)
    return nothing
end

# The number as a proven bound, on the dense matrix and on its band.
function boundLines(M::Matrix{Float64}, scale::Real, eigenvalues::Float64;
                    calls::Int = 3)::Nothing
    order, kd = size(M, 1), halfBand(M)
    band = banded(M, kd)
    dense! = (w, v) -> mul!(w, M, v)
    band! = (w, v) -> BLAS.sbmv!('U', kd, 1.0, band, v, 0.0, w)
    margins = (0, 1, 4, 16)
    μ(θ, c) = θ * (1 + c * order * eps(Float64))
    said(proven) = join(["c = $c " * (proven(c) ? "yes" : "no")
                         for c in margins], ", ")
    println("  as a proven bound, μ = θ(1 + c·p·ε) with p = ", order, ":")
    θ, taken = lanczos(dense!, order)
    steps = least(() -> lanczos(dense!, order); calls)
    lapack = least(() -> provenDense(M, μ(θ, 4)); calls)
    package = least(() -> provenByPackage(M, μ(θ, 4)); calls)
    @printf("    dense: θ after %d steps of Lanczos, %.2f ms, %+.2e of the ",
            taken, 1e3 * steps, θ / scale - 1)
    @printf("package's; the factorization %.2f ms by LAPACK and %.2f ms ",
            1e3 * lapack, 1e3 * package)
    @printf("by the package; together %.2f and %.2f ms for %.2f ms now\n",
            1e3 * (steps + lapack), 1e3 * (steps + package),
            1e3 * eigenvalues)
    println("      it succeeds, by LAPACK: ",
            said(c -> provenDense(M, μ(θ, c))), "; by the package: ",
            said(c -> provenByPackage(M, μ(θ, c))))
    θ, taken = lanczos(band!, order)
    steps = least(() -> lanczos(band!, order); calls)
    factorization = least(() -> provenOnBand(band, kd, μ(θ, 4)); calls)
    @printf("    on the band (half-band %d): θ after %d steps, %.3f ms, ",
            kd, taken, 1e3 * steps)
    @printf("%+.2e of the package's; the factorization %.3f ms; together ",
            θ / scale - 1, 1e3 * factorization)
    @printf("%.3f ms\n", 1e3 * (steps + factorization))
    println("      it succeeds: ", said(c -> provenOnBand(band, kd, μ(θ, c))))
    flush(stdout)
    return nothing
end

function chainLine(blocks::Int)::Nothing
    q = inChain(blocks, 200)
    ws = Quadratics.Workspace()
    solve(q; workspace = ws)
    calls = blocks > 1024 ? 1 : 3
    whole = least(() -> solve(q; workspace = ws); calls)
    gram = Quadratics._stackedGram(q.layout, q.lowRank)
    forming = least(() -> Quadratics._stackedGram(q.layout, q.lowRank))
    scale = Quadratics._factoredScale(q.lowRank, gram)
    scaling = least(() -> Quadratics._factoredScale(q.lowRank, gram); calls)
    M = first(Quadratics._balancedGram(q.lowRank, gram))
    M = (M + M') / 2
    order = size(M, 1)
    @printf("\na chain of %d blocks of 200 rows: %d rows, %d columns in ",
            blocks, q.n, order)
    println(length(q.lowRank), " groups")
    @printf("  solve(q), direct: %.1f ms; the Gram matrix of all the ",
            1e3 * whole)
    @printf("columns %.1f ms; `_factoredScale` on it %.1f ms, ",
            1e3 * forming, 1e3 * scaling)
    @printf("%.0f%% of the solve\n", 100 * scaling / whole)
    @printf("  the balanced matrix: order %d, half-band %d, ", order,
            halfBand(M))
    @printf("%.2f%% of its entries not zero\n",
            100 * count(!iszero, M) / length(M))
    println("  its largest eigenvalue, ", @sprintf("%.6e", scale), ":")
    value = Ref(0.0)
    eigenvalues = least(() -> (value[] = Quadratics._gramNorm²(M)); calls)
    @printf("    %-44s %10.2f ms   %+.2e of the package's\n",
            "the package's: all the eigenvalues", 1e3 * eigenvalues,
            value[] / scale - 1)
    way("LAPACK, all the eigenvalues",
        () -> last(eigvals(Hermitian(M))), scale; calls)
    way("LAPACK, the largest alone",
        () -> only(eigvals(Hermitian(M), order:order)), scale; calls)
    dense! = (w, v) -> mul!(w, M, v)
    for steps in (10, 20, 40)
        way("Lanczos, $steps steps (from below)",
            () -> first(lanczos(dense!, order; steps)), scale)
    end
    way("the largest row sum of moduli (from above)",
        () -> maximum(sum(abs, M; dims = 2)), scale)
    boundLines(M, scale, eigenvalues; calls)
    return nothing
end

function main()::Nothing
    println("# chainScale.jl: Quadratics' CPU backend ",
            Quadratics.cpuBackend(), ", ", BLAS.get_num_threads(),
            " BLAS threads, ", Threads.nthreads(), " Julia threads")
    sizes = LONG ? (32, 64, 128, 512, 1024, 2048) : (32, 64, 128, 512, 1024)
    foreach(chainLine, sizes)
    return nothing
end
main()
