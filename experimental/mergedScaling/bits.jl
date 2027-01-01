# What a change of the merged solve's speed must leave as it is (README.md
# of this folder): the results of a few hundred solves to the bit, the
# solutions, the statuses, the counts and what `details` reports.
#
#     julia --project=ENV --threads=2 experimental/mergedScaling/bits.jl OUT
#     julia experimental/mergedScaling/bits.jl compare OUT OTHER [solutions]
#
# from the repository's root, ENV an environment with the package by this
# tree's path and the tests' dependencies. The first writes OUT/bits.txt, a
# line a solve (its name, a hash of the solution's bits and what the result
# says), and OUT/solutions.jls, the solutions themselves up to 4096 rows.
# The second names the solves whose lines differ between two such folders,
# each with the largest difference of the two solutions in roundings of
# their size. With `solutions`, for a change of the rounds, which changes
# what `details` reports of them: it names only the solves whose solution,
# status or count differs, and counts those whose report alone does, with
# the products that the two folders' results formed in all.
#
# The quadratics are the batteries' own (test/test_mergedSolve.jl's
# programs, read from that file without its testsets), in the four machine
# types, with the quadratic's own right-hand side and with columns, at the
# method's rounds, without rounds and with three, with and without the
# status's counts, a few of many rows, where the products in the wide
# type run in pieces on the threads, and quadratics beside a wall with the
# wall's span named (`WALLED=false` in the environment: without those, as
# the records before 2026-12-31 19:30 are).
using Serialization

if get(ARGS, 1, "") == "compare"
    lines(folder)::Dict{String, String} = Dict(
        String(first(split(line, " | "))) => String(line)
        for line in eachline(joinpath(folder, "bits.txt")))
    one, other = lines(ARGS[2]), lines(ARGS[3])
    solved(folder)::Dict = deserialize(joinpath(folder, "solutions.jls"))
    X, Y = solved(ARGS[2]), solved(ARGS[3])
    results = get(ARGS, 4, "") == "solutions"
    # (A line's solution, status and count: its second to fourth fields.)
    result(line::String)::Vector = split(line, " | ")[2:min(end, 4)]
    products(line::String)::Int =
        something(tryparse(Int, something(
            match(r"products=(\d+)", line), (; captures = [""])).captures[1]),
                  0)
    differing, reports, most = 0, 0, 0.0
    for name in sort!(collect(union(keys(one), keys(other))))
        a, b = get(one, name, ""), get(other, name, "")
        a == b && continue
        if results && !isempty(a) && !isempty(b) && result(a) == result(b)
            global reports += 1
            continue
        end
        global differing += 1
        println(isempty(a) ? name * " | absent" : a)
        println(isempty(b) ? name * " | absent" : b)
        if haskey(X, name) && haskey(Y, name) && size(X[name]) == size(Y[name])
            x, y = X[name], Y[name]
            top = maximum(abs, x; init = zero(real(eltype(x))))
            by = Float64(maximum(abs, x .- y; init = zero(top)) /
                         (eps(real(eltype(x))) * max(top, floatmin(top))))
            global most = max(most, by)
            println("    the solutions differ by ", by,
                    " roundings of the largest entry")
        end
    end
    println(differing, " of ", length(union(keys(one), keys(other))),
            " solves differ", results ? " in their solution, status or " *
            "count (by $most roundings at the most); $reports more in " *
            "what is reported alone" : "")
    results && println("products formed: ", sum(products, values(one)),
                       " and ", sum(products, values(other)))
    exit()
end

let preamble = read(joinpath(pwd(), "test", "runtests.jl"), String)
    include_string(Main, first(split(preamble, "include(\"helpers.jl\")")))
end
include(joinpath(pwd(), "test", "helpers.jl"))
include(ex -> occursin("@testset", string(ex)) ? nothing : ex,
        joinpath(pwd(), "test", "test_mergedSolve.jl"))
BLAS.set_num_threads(4)

const OUT = ARGS[1]
const SOLUTIONS = Dict{String, Array}()
const LINES = String[]

bitsOf(x::AbstractArray)::String =
    string(hash(collect(reinterpret(UInt8, vec(collect(x))))); base = 16)

# One solve's line: what the result says, and a hash of its solution.
function record(name::String, solve::Function)::Nothing
    line = try
        result = solve()
        x = Array(result.x)
        size(x, 1) <= 4096 && (SOLUTIONS[name] = x)
        merged = get(result.details, :merged, nothing)
        said = merged === nothing ? "declined" :
               join(("$key=$(getproperty(merged, key))"
                     for key in (:rounds, :stored, :estimate, :cancellation,
                                 :open, :products, :steps, :widened, :raised,
                                 :grams, :factor, :span)
                     if haskey(merged, key)), " ")
        join((name, bitsOf(x), result.status, result.negativeCount,
              result.residual, result.equalityError, result.iterations,
              said), " | ")
    catch err
        name * " | threw " * first(sprint(showerror, err), 80)
    end
    push!(LINES, line)
    return nothing
end

# The solves of one quadratic: its own right-hand side and five columns, at
# the method's rounds, without rounds and with three, and without the
# status's counts; with `wall`, the wall's span that they name.
function solves(name::String, q, ::Type{T}; wall = nothing
                )::Nothing where {T}
    W = rnd(Xoshiro(77), T, q.n, 5)
    for (tag, options) in (("", (;)), (" r0", (; refinementSteps = 0)),
                           (" r3", (; refinementSteps = 3)),
                           (" quiet", (; statusCounts = false)))
        method = DirectSolve(T; merged = true, options...)
        record(name * tag, () -> solve(q; method, wall))
        record(name * tag * " W", () -> solve(q, W; method, wall))
    end
    return nothing
end

for T in (Float64, ComplexF64, Float32, ComplexF32)
    R = real(T)
    stiff = R === Float32 ? 1e4 : 1e8
    for seed in 1:6, n in (12, 40, 200)
        rng = Xoshiro(seed)
        options = ((;), (; decades = 0), (; equalities = 2),
                   (; negative = 1), (; nonpositive = [3, n - 1]),
                   (; dependent = 1), (; families = 1, width = 1),
                   (; decades = 0, stiffness = 1e12, equalities = 1))[seed]
        solves("program $T n=$n seed=$seed",
               mergedProgram(rng, T, n; stiffness = stiff, options...), T)
    end
    for seed in (HELD_SEEDS..., UNREFINED_SEEDS..., 401:430...)
        solves("held $T seed=$seed", heldDraw(Xoshiro(seed), T), T)
    end
    for (name, q) in (
            ("tied", tiedProgram(Xoshiro(6), T)),
            ("tied entry", tiedProgram(Xoshiro(6), T; entry = 1e-6)),
            ("tied stiff", tiedProgram(Xoshiro(6), T; stiff = 1e6,
                                       offsets = true)),
            ("pinned", pinnedProgram(Xoshiro(2), T)),
            ("pinned lever", pinnedProgram(Xoshiro(2), T; η = 1e-3)),
            ("folded", foldedStiffProgram(Xoshiro(3), T, 30)),
            ("unguarded", unguardedProgram(T)))
        solves("$name $T", q, T)
    end
end
# Beside a wall, the least eigenvalue on the equalities' directions at
# `gap`, with the wall's span named: the least eigenvector, and with it two
# directions more.
if get(ENV, "WALLED", "true") == "true"
    for T in (Float64, ComplexF64, Float32, ComplexF32), n in (24, 36, 60),
        gap in (1e-6, 1e-10, -1e-6), equalities in (0, 1)
        rng = Xoshiro(1000 + n + equalities)
        q = mergedProgramAt(rng, T, n, gap; equalities)
        least = T.(heldReference(q).vectors[:, 1:1])
        name = "walled $T n=$n gap=$gap equalities=$equalities"
        solves(name, q, T; wall = least)
        solves(name * " span=3", q, T; wall = [least rnd(rng, T, n, 2)])
    end
end
# Many rows: the products in the wide type in pieces, on the threads.
for (T, n) in ((Float64, 200_000), (Float64, 30_000), (ComplexF64, 30_000),
               (Float32, 30_000))
    q = mergedProgram(Xoshiro(9), T, n; decades = 2,
                      stiffness = real(T) === Float32 ? 1e3 : 1e6,
                      equalities = 1, nonpositive = [5])
    method = DirectSolve(T; merged = true)
    record("rows $T n=$n", () -> solve(q; method))
    record("rows $T n=$n W", () -> solve(q, rnd(Xoshiro(78), T, n, 3); method))
end

mkpath(OUT)
write(joinpath(OUT, "bits.txt"), join(LINES, "\n") * "\n")
serialize(joinpath(OUT, "solutions.jls"), SOLUTIONS)
println(length(LINES), " solves; ",
        count(line -> occursin("| threw ", line), LINES), " threw, ",
        count(line -> occursin("| declined", line), LINES), " declined")
