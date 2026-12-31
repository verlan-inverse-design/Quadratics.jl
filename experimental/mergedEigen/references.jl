# What the scripts of this folder share: the tests' helpers, the merged
# solve's programs, and the least eigenvalue in BigFloat from the stored
# parts, independent of the code under test.
#
# The tests' helpers are loaded as they stand (test/helpers.jl with the
# first lines of test/runtests.jl, which it needs), and of
# test/test_mergedSolve.jl and test/test_stress.jl the functions alone that
# are named here.
const TREE = normpath(joinpath(@__DIR__, "..", ".."))
let runner = readlines(joinpath(TREE, "test", "runtests.jl"))
    stop = findfirst(startswith("include(\"helpers.jl\")"), runner)
    include_string(Main, join(runner[1:stop-1], "\n"))
end
include(joinpath(TREE, "test", "helpers.jl"))

# The functions `names` of a test file, by their source: from the line that
# opens one to its `end` in the first column.
function takeFunctions(file::String, names)::Nothing
    lines = readlines(joinpath(TREE, "test", file))
    for name in names
        first_ = findfirst(startswith("function $name("), lines)
        last_ = findnext(==("end"), lines, first_)
        include_string(Main, join(lines[first_:last_], "\n"), file)
    end
    return nothing
end
takeFunctions("test_mergedSolve.jl", ("mergedProgram", "mergedProgramAt"))
takeFunctions("test_stress.jl", ("wallCase", "liftedWallCase",
                                 "complexLiftedWallCase"))

include(joinpath(@__DIR__, "mergedEigen.jl"))
using .MergedEigen: mergedEigen, enclosure
using Printf: @printf, @sprintf

const SCRATCH = get(ENV, "MERGED_EIGEN_OUT",
                    "/tmp/claude-0/s/744010621588/scratchpad/w30")

# The exact counts of A's eigenvalues below a shift on the equalities'
# directions, σ ↦ #{λ < σ}, for a diagonal with factor groups and equalities
# on every row: with B = [U F] the columns, the matrix
#
#     [D − σ  B; Bᴴ  diag(−C⁻¹, 0)]
#
# has the inertia of D − σ and of M(σ) = diag(−C⁻¹, 0) − Bᴴ(D − σ)⁻¹B, and
# that of −C⁻¹ and of the saddle-point matrix of A − σ and F, whose is A's
# on S with p positive and p negative more (Haynsworth, twice): so
#
#     #{λ < σ} = #{dᵢ < σ} + neg M(σ) − pos C − p.
#
# By loops in BigFloat over the stored parts.
function exactCounts(q)::Function
    T = eltype(q) <: Complex ? Complex{BigFloat} : BigFloat
    d = big.(q.D.diag)
    soft = [g for g in q.lowRank if !g.hard]
    hard = [g for g in q.lowRank if g.hard]
    B = Matrix{T}(reduce(hcat, [g.U for g in [soft; hard]]))
    m, p = sum(g -> size(g.U, 2), soft; init = 0),
           sum(g -> size(g.U, 2), hard; init = 0)
    Z = zeros(T, m + p, m + p)
    at, positive = 0, 0
    for g in soft
        k = size(g.U, 2)
        C = Matrix{T}(g.C)
        Z[at+1:at+k, at+1:at+k] .= -inv(C)
        positive += count(>(0), hermitianEigenvalues(JuliaBackend(), C))
        at += k
    end
    Bt = permutedims(B)                           # its rows as columns
    function below(σ::Real)::Int
        σ = big(σ)
        M = copy(Z)
        for i in eachindex(d)
            r = inv(d[i] - σ)
            for a in axes(M, 2)
                t = r * conj(Bt[a, i])
                for b in 1:a
                    M[a, b] -= t * Bt[b, i]
                end
            end
        end
        for a in axes(M, 2), b in 1:a-1
            M[b, a] = conj(M[a, b])
        end
        return count(<(σ), d) +
               hermitianInertia(JuliaBackend(), M)[2] - positive - p
    end
    return below
end

# The least eigenvalue of A on the equalities' directions to `digits`
# digits of the diagonal's scale, by bisection on the exact counts from an
# interval of half `width` about `near`, widened until it holds it.
function exactLeast(q; near::Real, width::Real, digits::Integer = 40
                    )::BigFloat
    below = exactCounts(q)
    lo, hi, w = big(near) - big(width), big(near) + big(width), big(width)
    while below(lo) > 0
        w *= 4
        lo -= w
    end
    w = big(width)
    while below(hi) == 0
        w *= 4
        hi += w
    end
    scale = maximum(abs, big.(q.D.diag))
    while hi - lo > scale * big(10.0)^(-digits)
        mid = (lo + hi) / 2
        below(mid) == 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# A program of the merged solve's subject (`mergedProgram`) with its least
# eigenvalue at `relative` times the largest entry of its diagonal, by a
# shift of the diagonal, as `mergedProgramAt` does it with a dense
# reference: here by `exactLeast`, so that n may be thousands. Returns the
# program and its least eigenvalue in BigFloat, of the diagonal as rounded.
function programAt(rng, T, n, relative; decades = 0, stiffness = 1e4,
                   negative = 1, options...)
    start = mergedProgram(rng, T, n; decades, stiffness, negative,
                          options...)
    guess = definiteCheck(start).λ
    λ₀ = exactLeast(start; near = guess, width = 1e-12 * n)
    top = maximum(big.(start.D.diag))
    rel = big(relative)
    shift = rel * (top - λ₀) / (1 - rel) - λ₀
    d = real(T).(big.(start.D.diag) .+ shift)
    q = Quadratic{T}(n; b = start.b, D = Diagonal(d), lowRank = start.lowRank,
                     completeSquares = false)
    scale = Float64(maximum(abs, d))
    return q, exactLeast(q; near = λ₀ + shift, width = 1e-15 * scale), scale
end

# The table's columns of one result beside the reference: the error of λ,
# the bracket's width and by how much it misses the reference (zero where it
# holds it), in ε times the scale.
function beside(result, exact::BigFloat, scale::Real, T)::NamedTuple
    unit = big(ε(T)) * big(scale)
    lo, hi = big.(result.bracket)
    return (; error = Float64(abs(big(result.λ) - exact) / unit),
            width = Float64((hi - lo) / unit),
            misses = Float64(max(lo - exact, exact - hi, big(0)) / unit))
end
