# The dense point's accuracy (README.md of this folder): its solutions of
# a thousand drawn quadratics against references in BigFloat, to compare
# two versions of the point.
#
#     julia --project=ENV --threads=2 \
#         experimental/mergedScaling/denseAccuracy.jl OUT
#     julia experimental/mergedScaling/denseAccuracy.jl compare OUT OTHER
#
# from the repository's root, ENV an environment with the package by this
# tree's path and the tests' dependencies. The first writes OUT, a line a
# quadratic: its name, what the dense point says (`declined` where it takes
# none, else its condition number κ, the steps of refinement and the solves
# in the wide type), and the errors of its solutions, of q's own right-hand
# side and of three columns, each in roundings of T relative to the
# reference's length (`mergedError` of the tests), and the merged solve's
# point and error for q's own right-hand side. The second prints the
# largest errors of each element type in both files, and the quadratics
# whose errors grew by more than two roundings, whose point declined in
# one file only, or whose merged solve took another point or came to
# another error.
#
# The quadratics are the tests' `mergedProgram`s: 4 to 64 rows, as many
# columns as rows and twice as many, with and without two equalities, cores
# up to 10² and 10⁸ (10⁴ in single precision), a diagonal over eight
# decades and a flat one (where the factored point raises no row, so that
# the merged solve takes the dense point by `_DENSE_FIRST` alone), the
# second seed's with a group of the other sign; the point is
# made and solved directly (`_densePoint`, `_pointSolve`), whatever rows
# the merged solve takes it at.
if get(ARGS, 1, "") == "compare"
    function readErrors(file)::Dict{String, Vector{String}}
        return Dict(String(first(split(line, " | "))) =>
                    String.(split(line, " | "))[2:end]
                    for line in eachline(file))
    end
    one, other = readErrors(ARGS[2]), readErrors(ARGS[3])
    errorsOf(fields)::Vector{Float64} =
        fields[1] == "declined" ? Float64[] :
        parse.(Float64, split(fields[2]))
    println("type         largest error (first file, second file), ",
            "declined")
    for T in ("Float64", "ComplexF64", "Float32", "ComplexF32")
        names = [name for name in keys(one) if split(name)[1] == T]
        top(file) = maximum((maximum(errorsOf(file[name]); init = 0.0)
                             for name in names if haskey(file, name));
                            init = 0.0)
        declined(file) = count(name -> haskey(file, name) &&
                                       file[name][1] == "declined", names)
        println(rpad(T, 12), " ", round(top(one); digits = 3), "  ",
                round(top(other); digits = 3), "   ", declined(one), "  ",
                declined(other), " of ", length(names))
    end
    for name in sort!(collect(intersect(keys(one), keys(other))))
        a, b = errorsOf(one[name]), errorsOf(other[name])
        solved(fields) = length(fields) > 2 ? fields[3] : ""
        solved(one[name]) == solved(other[name]) ||
            println("the merged solve: ", name, " | ", solved(one[name]),
                    " | ", solved(other[name]))
        if isempty(a) != isempty(b)
            println("declined in one only: ", name, " | ", one[name][1],
                    " | ", other[name][1])
        elseif !isempty(a) && maximum(b .- a) > 2
            println("grew: ", name, " | ", a, " | ", b)
        end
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

# The maximizer over S and the fields of W in BigFloat, from the stored
# parts (`exactSystem`, `denseEqualities`), as `onS` and `fieldsOnS` give
# them from `heldReference`, without its eigenvalues.
function references(q, W)::Tuple
    A, b = exactSystem(q)
    F̂ = denseEqualities(q)
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    n, m = size(F)
    K = [A F; F' zeros(eltype(F), m, m)]
    solved = K \ [b big.(W); -φ zeros(eltype(F), m, size(W, 2))]
    return solved[1:n, 1], solved[1:n, 2:end]
end

const LINES = String[]
for T in (Float64, ComplexF64, Float32, ComplexF32)
    stiffest = real(T) === Float32 ? 1e4 : 1e8
    for seed in 1:2, n in (4, 8, 12, 16, 24, 32, 48, 64), wide in (1, 2),
        equalities in (0, 2), stiffness in (1e2, stiffest), decades in (8, 0)
        rng = Xoshiro(1000 * seed + n)
        q = mergedProgram(rng, T, n; families = 4, width = wide * n ÷ 4,
                          decades, stiffness, equalities,
                          negative = seed == 2 ? 1 : 0)
        W = rnd(rng, T, n, 3)
        name = "$T seed=$seed n=$n columns=$(wide * n) " *
               "equalities=$equalities stiffness=$stiffness decades=$decades"
        point = Quadratics._densePoint(q)
        if point === nothing
            push!(LINES, name * " | declined")
            continue
        end
        x, _ = Quadratics._pointSolve(point, q)
        X, taken = Quadratics._pointSolve(point, q, W)
        own, fields = references(q, W)
        errors = [mergedError(x, own, T);
                  [mergedError(X[:, j], fields[:, j], T) for j in 1:3]]
        result = solve(q; method = DirectSolve(T; merged = true))
        merged = get(result.details, :merged, (; factor = :declined))
        push!(LINES, join((name, "κ=$(point.done.κ) steps=$(taken.steps) " *
                                 "widened=$(taken.widened)",
                           join(round.(errors; digits = 4), " "),
                           "solve factor=$(merged.factor) error=" *
                           string(round(mergedError(result.x, own, T);
                                        digits = 4))), " | "))
    end
end
write(ARGS[1], join(LINES, "\n") * "\n")
println(length(LINES), " quadratics, ",
        count(line -> occursin("declined", line), LINES), " declined")
