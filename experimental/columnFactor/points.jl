# The quadratics that dual solves produce: the points dumped by the session
# of 2026-12-23 (`families/results/points/*.jls` under its log folder, made
# by its `scripts3/dumpPoints.jl`: every outer step of dual solves of the
# playground's dependent constraints, 12 or 20 variables in two blocks, a
# form on each block and their sum; `own`: each on its blocks, three
# groups; `joint`: all of them in one group). Each point is rebuilt from
# its plain arrays and measured as lines.jl measures a program. From the
# repository's root:
#
#     julia --project=ENV experimental/columnFactor/points.jl OUT FILE...
include(joinpath(@__DIR__, "lines.jl"))
using Serialization

function measurePoints(out::String, files::Vector{String})::Nothing
    open(out, "a") do io
        for file in files, r in deserialize(file)
            lowRank = [LowRank{Float64}(g.U, g.β, g.C; support = g.support)
                       for g in r.groups]
            q = Quadratic{Float64}(r.n; b = r.b, D = Diagonal(r.d),
                                   blockSizes = r.sizes, lowRank)
            t = time()
            record, why = attempt(() -> measureProgram(q))
            if record === nothing
                println(io, "# ", basename(file), " ", r.grouping, " w ", r.w,
                        " seed ", r.seed, " step ", r.step, ": threw ", why)
                flush(io)
                continue
            end
            if position(io) == 0
                println(io, join(["file", "grouping", "w", "seed", "step",
                                  "n", string.(keys(record))...,
                                  "seconds"], '\t'))
            end
            row = [basename(file), r.grouping, r.w, r.seed, r.step, r.n,
                   values(record)..., round(time() - t; digits = 2)]
            println(io, join([v isa AbstractFloat ? @sprintf("%.4g", v) :
                              string(v) for v in row], '\t'))
            flush(io)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    measurePoints(ARGS[1], String.(ARGS[2:end]))
end
