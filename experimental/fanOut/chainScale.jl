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
# prints, for chains of 128, 512 and 1024 blocks of 200 rows (and 2048 with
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
#     (a bound from above, one pass).
#
# Nothing here changes the package: the ways beside its own are for the
# cost of the number only. What the solve needs of it (a bound, or the
# norm to the last place, which `normBound(q)` shares bit for bit) is the
# package's to say.
using LinearAlgebra, Printf, Random
using Quadratics: Quadratics, solve
include(joinpath(@__DIR__, "..", "familyForms", "measureFast.jl"))
BLAS.set_num_threads(4)

const LONG = "--long" in ARGS

# The least of `calls` timings of f, in seconds.
function least(f::Function; calls::Int = 3)::Float64
    return minimum([(@elapsed f()) for _ in 1:calls])
end

# The largest Ritz value of `steps` steps of Lanczos on the Hermitian M from
# a fixed random start, without reorthogonalization: at most M's largest
# eigenvalue.
function lanczosLargest(M::AbstractMatrix, steps::Int)::Float64
    n = size(M, 1)
    v = randn(Xoshiro(2), eltype(M), n)
    v ./= norm(v)
    before, w = zero(v), similar(v)
    α, β = Float64[], Float64[]
    for step in 1:steps
        mul!(w, M, v)
        push!(α, real(dot(v, w)))
        w .-= α[end] .* v
        isempty(β) || (w .-= β[end] .* before)
        (step == steps || iszero(norm(w))) && break
        push!(β, norm(w))
        before, v, w = v, w ./ β[end], before
    end
    return eigmax(SymTridiagonal(α, β[1:length(α)-1]))
end

# The largest |i − j| of a nonzero entry of M.
function halfBand(M::AbstractMatrix)::Int
    return maximum(abs(index[1] - index[2]) for index in findall(!iszero, M);
                   init = 0)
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

function chainLine(blocks::Int)::Nothing
    q = inChain(blocks, 200)
    ws = Quadratics.Workspace()
    solve(q; workspace = ws)
    long = blocks > 1024
    whole = least(() -> solve(q; workspace = ws); calls = long ? 1 : 3)
    gram = Quadratics._stackedGram(q.layout, q.lowRank)
    forming = least(() -> Quadratics._stackedGram(q.layout, q.lowRank))
    scale = Quadratics._factoredScale(q.lowRank, gram)
    scaling = least(() -> Quadratics._factoredScale(q.lowRank, gram);
                    calls = long ? 1 : 3)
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
    calls = long ? 1 : 3
    way("the package's: all the eigenvalues",
        () -> Quadratics._gramNorm²(M), scale; calls)
    way("LAPACK, all the eigenvalues",
        () -> last(eigvals(Hermitian(M))), scale; calls)
    way("LAPACK, the largest alone",
        () -> only(eigvals(Hermitian(M), order:order)), scale; calls)
    for steps in (10, 20, 40)
        way("Lanczos, $steps steps (from below)",
            () -> lanczosLargest(M, steps), scale)
    end
    way("the largest row sum of moduli (from above)",
        () -> maximum(sum(abs, M; dims = 2)), scale)
    return nothing
end

function main()::Nothing
    println("# chainScale.jl: Quadratics' CPU backend ",
            Quadratics.cpuBackend(), ", ", BLAS.get_num_threads(),
            " BLAS threads, ", Threads.nthreads(), " Julia threads")
    foreach(chainLine, LONG ? (128, 512, 1024, 2048) : (128, 512, 1024))
    return nothing
end
main()
