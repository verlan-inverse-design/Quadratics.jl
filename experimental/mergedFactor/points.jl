# The merged solve at the points of dual solves: the quadratics dumped by
# the session of 2026-12-23 (every outer step of dual solves of the
# playground's dependent constraints, 12 or 20 variables in two blocks, a
# form on each block and their sum; `own`: each on its blocks, three groups;
# `joint`: all of them in one group), each rebuilt from its plain arrays and
# measured as accuracy.jl measures a program, and again with the wall's
# span named (`walled`). From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/points.jl OUT EVERY FILE...
#
# EVERY: every how-manieth point of a file is taken (1: all).
include(joinpath(@__DIR__, "accuracy.jl"))
using Serialization

# The same with a wall's span named: the eigenvector of A's least
# eigenvalue (from A in double precision: a span need not be exact), for
# the merged solve by the factored form and the package's.
function walled(q::Quadratic{Float64})::NamedTuple
    setprecision(BigFloat, BITS) do
        x, A = exactDense(q; bits = BITS)
        values, vectors = eigen(Symmetric(Float64.(A)))
        Z = vectors[:, 1:1]
        err(found) = found === nothing || found.x === nothing ? NaN :
                     errorIn(found.x, x, Float64)
        plain, _ = attempt(() -> mergedSolve(q; wall = Z, dense = false))
        one, _ = attempt(() -> mergedSolve(q; wall = Z, dense = false,
                                           rounds = 1))
        package, _ = attempt(() -> solve(q; wall = Z))
        (; least = values[1], walled = err(plain), walledRound = err(one),
         packageWalled = err(package))
    end
end

function measurePoints(out::String, every::Int, files::Vector{String}
                       )::Nothing
    open(out, "w") do io
        first_ = true
        for file in files, (at, r) in enumerate(deserialize(file))
            at % every == 0 || continue
            lowRank = [LowRank{Float64}(g.U, g.β, g.C; support = g.support)
                       for g in r.groups]
            q = Quadratic{Float64}(r.n; b = r.b, D = Diagonal(r.d),
                                   blockSizes = r.sizes, lowRank)
            record, why = attempt(() -> merge(measure(q), walled(q)))
            label = [basename(file), r.grouping, r.w, r.seed, r.step, r.n,
                     count(<=(0), r.d)]
            if record === nothing
                println(io, "# ", join(label, ' '), ": threw ", why)
                flush(io)
                continue
            end
            if first_
                println(io, join(["file", "grouping", "w", "seed", "step",
                                  "n", "notPositive",
                                  string.(keys(record))...], '\t'))
                first_ = false
            end
            println(io, join(shown.([label..., values(record)...]), '\t'))
            flush(io)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    measurePoints(ARGS[1], parse(Int, ARGS[2]), String.(ARGS[3:end]))
end
