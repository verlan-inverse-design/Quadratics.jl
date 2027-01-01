# The merged solve's accuracy beside a wall (README.md of this folder): its
# solutions of drawn quadratics whose least eigenvalue is a given distance
# from zero, with the wall's span named, against references in BigFloat, to
# compare two versions of the solve.
#
#     julia --project=ENV --threads=2 \
#         experimental/mergedScaling/walledAccuracy.jl OUT
#     julia experimental/mergedScaling/walledAccuracy.jl compare OUT OTHER
#
# from the repository's root, ENV an environment with the package by this
# tree's path and the tests' dependencies. The first writes OUT, a line a
# quadratic: its name, the point that the merged solve took (its factor, or
# the span's columns; `declined` where the bordered systems solved), the
# status and the count with the exact count, and the errors of the
# solutions of q's own right-hand side and of three columns, each in
# roundings of T relative to the reference's length (`mergedError` of the
# tests). The second prints, for each element type, how many quadratics
# each file's solve took by each point, and the largest and the middle
# error of each file; then the quadratics whose largest error grew by more
# than two roundings, and those whose status or count is another.
#
# The quadratics are the tests' `mergedProgramAt`: 8 to 64 rows under 2 and
# 6 columns, the least eigenvalue on the equalities' directions 10⁻³, 10⁻⁶,
# 10⁻⁹ and 10⁻¹² from zero (10⁻³ and 10⁻⁵ in single precision), above it
# and, the second seed's, below it, with and without an equality; the
# wall's span is the least eigenvector alone, with two directions more,
# and with half as many as the rows.
if get(ARGS, 1, "") == "compare"
    function readLines(file)::Dict{String, Vector{String}}
        return Dict(String(first(split(line, " | "))) =>
                    String.(split(line, " | "))[2:end]
                    for line in eachline(file))
    end
    one, other = readLines(ARGS[2]), readLines(ARGS[3])
    errorsOf(fields)::Vector{Float64} = parse.(Float64, split(fields[3]))
    middle(v)::Float64 = isempty(v) ? 0.0 : sort(v)[(length(v)+1)÷2]
    println("type         points (first file; second file), the largest ",
            "and the middle error of each")
    for T in ("Float64", "ComplexF64", "Float32", "ComplexF32")
        names = [name for name in keys(one)
                 if split(name)[1] == T && haskey(other, name)]
        function points(file)::String
            kinds = Dict{String, Int}()
            for name in names
                kind = first(split(file[name][1], "="))
                kinds[kind] = get(kinds, kind, 0) + 1
            end
            return join(["$kind $count" for (kind, count) in sort!(
                collect(kinds); by = first)], ", ")
        end
        tops(file)::Vector{Float64} =
            [maximum(errorsOf(file[name])) for name in names]
        a, b = tops(one), tops(other)
        println(rpad(T, 12), " ", points(one), "; ", points(other), "; ",
                round(maximum(a; init = 0.0); digits = 3), " and ",
                round(middle(a); digits = 3), "; ",
                round(maximum(b; init = 0.0); digits = 3), " and ",
                round(middle(b); digits = 3))
    end
    for name in sort!(collect(intersect(keys(one), keys(other))))
        a, b = one[name], other[name]
        a[2] == b[2] || println("another status or count: ", name, " | ",
                                a[1], " ", a[2], " | ", b[1], " ", b[2])
        maximum(errorsOf(b)) > maximum(errorsOf(a)) + 2 &&
            println("grew: ", name, " | ", a[1], " ", a[3], " | ", b[1],
                    " ", b[3])
    end
    exit()
end

let preamble = read(joinpath(pwd(), "test", "runtests.jl"), String)
    include_string(Main, first(split(preamble, "include(\"helpers.jl\")")))
end
include(joinpath(pwd(), "test", "helpers.jl"))
include(ex -> occursin("@testset", string(ex)) ? nothing : ex,
        joinpath(pwd(), "test", "test_mergedSolve.jl"))
BLAS.set_num_threads(4)

const LINES = String[]
for T in (Float64, ComplexF64, Float32, ComplexF32)
    gaps = real(T) === Float32 ? (1e-3, 1e-5) : (1e-3, 1e-6, 1e-9, 1e-12)
    merged = DirectSolve(T; merged = true)
    for seed in 1:2, n in (8, 12, 21, 36, 48, 64), families in (1, 3),
        gap in gaps, equalities in (0, 1)
        rng = Xoshiro(1000 * seed + n + 7 * families)
        q = mergedProgramAt(rng, T, n, seed == 2 ? -gap : gap; families,
                            equalities)
        ref = heldReference(q)
        least = T.(ref.vectors[:, 1:1])
        W = rnd(rng, T, n, 3)
        for span in (1, 3, n ÷ 2)
            wall = span == 1 ? least : [least rnd(rng, T, n, span - 1)]
            name = "$T seed=$seed n=$n columns=$(2 * families) gap=$gap " *
                   "equalities=$equalities span=$span"
            result = solve(q; method = merged, wall)
            fields = solve(q, W; method = merged, wall)
            taken = get(result.details, :merged, nothing)
            point = taken === nothing ? "declined" :
                    haskey(taken, :span) ? "span=$(taken.span)" :
                    "factor=$(taken.factor)"
            errors = [mergedError(result.x, onS(ref), T);
                      [mergedError(fields.x[:, j], fieldsOnS(ref, W)[:, j],
                                   T) for j in 1:3]]
            push!(LINES, join((name, point,
                               "$(result.status) $(result.negativeCount) " *
                               "of $(exactCount(ref))",
                               join(round.(errors; digits = 4), " ")),
                              " | "))
        end
    end
end
write(ARGS[1], join(LINES, "\n") * "\n")
println(length(LINES), " quadratics, ",
        count(line -> occursin("| declined |", line), LINES), " declined")
