# What is lost where families depend on each other, by three ways of solving:
# the package's `solve`; the same on the independent factors of each support
# (`independentForms`); and the whole method, which combines the forces
# across supports too (`solveForms`). Each is held against the exact solution
# in BigFloat. From the repository's root:
#
#     julia --project=. --threads=4 experimental/familyForms/measure.jl
#
# It prints the errors of x in units of ε, the median and the worst of 200
# quadratics of each kind, and how many the package marked (refined or
# unsettled). `measure.jl times` times larger quadratics instead.
using LinearAlgebra, Printf, Random
using Quadratics: Quadratics, LowRank, Quadratic, solve
include(joinpath(@__DIR__, "familyForms.jl"))
using .FamilyForms: independentForms, solveForms

setprecision(BigFloat, 400)

# A family: its columns, its core, its offsets and the blocks that it meets.
const Family = Tuple{Matrix{Float64}, Matrix{Float64}, Vector{Float64},
                     Vector{Int}}

symmetric(A::Matrix)::Matrix = (A + A') / 2
directions(rng, n, r)::Matrix = Matrix(qr(randn(rng, n, r)).Q)[:, 1:r]
rowsOf(sizes, blocks)::Vector{Int} =
    reduce(vcat, [sum(sizes[1:b-1])+1:sum(sizes[1:b]) for b in blocks])

# A family of weight w on the columns V, one of weight w on one column, and
# the quadratic of some with a diagonal in [1, 2].
function heavy(rng, V, w, blocks = [1])::Family
    r = size(V, 2)
    G = randn(rng, r, r)
    return V, symmetric(w * (G * G' / 3 + I)), randn(rng, r), blocks
end
single(rng, u, w, blocks = [1])::Family =
    reshape(u, :, 1), [w;;], randn(rng, 1), blocks
function quadratic(rng, sizes, families)::Quadratic
    n = sum(sizes)
    return Quadratic{Float64}(n; b = randn(rng, n),
                              D = Diagonal(1 .+ rand(rng, n)),
                              blockSizes = sizes,
                              lowRank = [LowRank{Float64}(U, β, C; support)
                                         for (U, C, β, support) in families])
end

# The single direction V a of weight `one` inside the family of weight w on
# the columns V, n rows and r directions (the tables' line, at any size).
inside(w, one; n = 8, r = 3) = rng -> begin
    V = directions(rng, n, r)
    quadratic(rng, [n], [heavy(rng, V, w),
                         single(rng, V * randn(rng, r), one)])
end

# F families on n rows: a family of three random directions; or, two in five
# from the second on, a family in the directions of an earlier one's
# columns; or, one in five, a single direction there. Weights 10⁰ to 10¹⁵.
# With `whole` the columns are whole multiples of a power of two near
# 1/(16√n) and the combinations have whole coefficients up to 2, so that
# every product is exact and the columns depend on each other exactly as
# they are stored.
grown(F; n, whole = false) = rng -> begin
    made = Family[]
    unit = 2.0^-(4 + round(Int, log2(sqrt(n))))
    fresh() = whole ? unit .* round.(16 .* randn(rng, n, 3)) :
                      directions(rng, n, 3)
    function mixed(r, k)
        whole || return randn(rng, r, k)
        while true
            M = Float64.(rand(rng, -2:2, r, k))
            all(!iszero, eachcol(M)) && return M
        end
    end
    for f in 1:F
        w, kind = 10.0^(15 * rand(rng)), rand(rng)
        if f == 1 || kind < 0.4
            push!(made, heavy(rng, fresh(), w))
        else
            V = made[rand(rng, 1:f-1)][1]
            r = size(V, 2)
            push!(made, kind < 0.8 ? heavy(rng, V * mixed(r, 3), w) :
                                     single(rng, vec(V * mixed(r, 1)), w))
        end
    end
    quadratic(rng, [n], made)
end

# The solution of A x = b − Σ U C β in BigFloat.
function exact(q::Quadratic)::Vector{BigFloat}
    A, h = Matrix{BigFloat}(Diagonal(big.(q.D.diag))), big.(q.b)
    for (; U, C, β, support) in q.lowRank
        rows = rowsOf(q.layout.sizes, support)
        UC = big.(U) * big.(C)
        A[rows, rows] .+= UC * big.(U)'
        h[rows] .-= UC * big.(β)
    end
    return A \ h
end
apart(x, y)::Float64 =
    all(isfinite, x) ? norm(big.(x) .- y) / norm(y) / eps() : Inf

function report(name::String, make; seeds = 1:200)::Nothing
    errors, marked = zeros(length(seeds), 3), 0
    for (s, seed) in enumerate(seeds)
        q = make(Xoshiro(seed))
        x, now = exact(q), solve(q)
        marked += haskey(now.details, :refinement)
        errors[s, :] .= apart.((now.x, solve(independentForms(q)).x,
                                solveForms(q).x), Ref(x))
    end
    shown = [@sprintf("%8.1e %8.1e", sort(e)[end÷2], maximum(e))
             for e in eachcol(errors)]
    @printf("%-58s %s | %s | %s | %d\n", name, shown..., marked)
    return nothing
end

# The tables' lines, each given to `report` with what makes its quadratics.
function oneBlock(report = report)::Nothing
    println("one block of 8 rows, families on three directions")
    three(rng) = directions(rng, 8, 3)
    for w in (1e8, 1e15)
        report("one in the other's directions, both $w", rng -> begin
            V = three(rng)
            quadratic(rng, [8], [heavy(rng, V, w),
                                 single(rng, V * randn(rng, 3), w)])
        end)
        report("the same, a part of 1e-8 outside them, both $w", rng -> begin
            V = three(rng)
            u = V * randn(rng, 3) + 1e-8 * randn(rng, 8)
            quadratic(rng, [8], [heavy(rng, V, w), single(rng, u, w)])
        end)
        report("two nearly opposite, $w, that leave 1", rng -> begin
            V, G = three(rng), randn(rng, 3, 3)
            a = heavy(rng, V, w)
            b = (V, symmetric(G * G' + I - a[2]), randn(rng, 3), [1])
            quadratic(rng, [8], [a, b])
        end)
        report("five that cancel, $w, and leave 1", rng -> begin
            V, G = three(rng), randn(rng, 3, 3)
            most = [heavy(rng, V, w) for _ in 1:4]
            last = (V, symmetric(G * G' + I - sum(f[2] for f in most)),
                    randn(rng, 3), [1])
            quadratic(rng, [8], [most; last])
        end)
    end
    for (w, one) in ((1e15, 1e8), (1e8, 1e15), (1e4, 1e15))
        report("one of $one in the directions of a family of $w", rng -> begin
            V = three(rng)
            quadratic(rng, [8], [heavy(rng, V, w),
                                 single(rng, V * randn(rng, 3), one)])
        end)
    end
    for e in (30, 40, 52)
        report("rank two to their rounding, 2^$e, and a light one", rng -> begin
            V, G = three(rng), randn(rng, 3, 2)
            quadratic(rng, [8], [(V, symmetric(2.0^e * G * G'),
                                  randn(rng, 3), [1]),
                                 single(rng, V * randn(rng, 3), 1.0)])
        end)
    end
    return nothing
end

function acrossBlocks(report = report;
                      weights = (1e4, 1e8, 1e12))::Nothing
    println("across blocks")
    for w in weights
        report("three blocks of 8, one in the span of two others, $w",
               rng -> begin
            V, W = randn(rng, 16, 2), randn(rng, 16, 2)
            a, c = randn(rng, 2), randn(rng, 2)
            u = [V * a; zeros(8)] + [zeros(8); W * c]
            quadratic(rng, [8, 8, 8], [heavy(rng, V, w, [1, 2]),
                                       heavy(rng, W, w, [2, 3]),
                                       single(rng, u, w, [1, 2, 3])])
        end)
        report("two blocks of 8, one with 1e-6 on the second, $w", rng -> begin
            v = randn(rng, 8)
            quadratic(rng, [8, 8], [single(rng, v, w, [1]),
                                    single(rng, [v; 1e-6 * randn(rng, 8)], w,
                                           [1, 2])])
        end)
        # One incident field: every family has the same column on a block, and
        # they differ in how much of it they take.
        for families in (6, 14)
            report("12 blocks of 6, one field, $families families, $w",
                   rng -> begin
                fields = [randn(rng, 6) for _ in 1:12]
                quadratic(rng, fill(6, 12), map(1:families) do _
                    blocks = sort(randperm(rng, 12)[1:10])
                    single(rng, reduce(vcat, [randn(rng) * fields[b]
                                              for b in blocks]), w, blocks)
                end)
            end)
        end
    end
    return nothing
end

# The least time of a call among a few, in milliseconds.
function milliseconds(f)::Float64
    f()
    return 1000 * minimum(_ -> @elapsed(f()), 1:7)
end

# The quadratic that is timed: `families` families of three columns at 10⁸
# on at most two of the blocks, and two more in the directions of the first.
function timed(blocks::Int, rows::Int, families::Int)::Quadratic
    rng = Xoshiro(1)
    made = map(1:families) do _
        on = sort(randperm(rng, blocks)[1:min(blocks, 2)])
        heavy(rng, randn(rng, rows * length(on), 3), 1e8, on)
    end
    U, _, _, on = made[1]
    for _ in 1:2
        push!(made, heavy(rng, U * randn(rng, 3, 3), 1e8, on))
    end
    return quadratic(rng, fill(rows, blocks), made)
end

const TIMED = ((1, 100, 6), (1, 1000, 6), (4, 200, 10), (4, 1000, 10),
               (12, 400, 15))

function times()::Nothing
    println("times in ms: solve | the independent factors and solve | ",
            "the whole method; blocks × rows, families of three columns")
    for (blocks, rows, families) in TIMED
        q = timed(blocks, rows, families)
        @printf("%2d × %4d, %2d families: %8.2f | %8.2f | %8.2f\n", blocks,
                rows, families + 2, milliseconds(() -> solve(q)),
                milliseconds(() -> solve(independentForms(q))),
                milliseconds(() -> solveForms(q)))
    end
    return nothing
end

# (measureFast.jl includes this file for what makes the quadratics.)
if abspath(PROGRAM_FILE) == @__FILE__
    if "times" in ARGS
        times()
    else
        println("errors of x in ε, median and worst: solve | on independent ",
                "factors | the whole method | marked by the package")
        oneBlock()
        acrossBlocks()
    end
end
