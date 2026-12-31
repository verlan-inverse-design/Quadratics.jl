# The tables of README.md, from the records of measure.jl: one table a
# study, a row a size and a column a path, each cell the seconds of a call
# and the mebibytes it allocates.
#
#     julia experimental/mergedScaling/tables.jl RECORDS [OTHER]
#
# RECORDS: a folder of measure.jl's outputs, STUDY.txt (those of
# `records/` here). With OTHER, a second such folder: each cell is then
# RECORDS' seconds, OTHER's, and their ratio (the allocations left out),
# for a change beside its baseline. A cell marked † is a solve that the
# merged method declined, the bordered systems' beneath it.
using Printf

const STUDIES = ["blocks", "joined", "held", "rows", "counted", "raised",
                 "sides", "device"]
const LINE = Regex(raw"^(\w+): (.*?)\s{2,}(\S.*?)\s+([\d.]+) s\s+" *
                   raw"([\d.]+) MiB\s+(\S+)\s+(\S+)\s+residual (\S+)$")

# A study's lines: (size, path) => (seconds, mebibytes, declined), with the
# sizes and the paths in the order they come.
function record(file::String)::NamedTuple
    cells = Dict{Tuple{String, String}, NamedTuple}()
    sizes, paths = String[], String[]
    for line in eachline(file)
        found = match(LINE, line)
        found === nothing && continue
        size, path = String(found[2]), String(found[3])
        size in sizes || push!(sizes, size)
        path in paths || push!(paths, path)
        cells[(size, path)] =
            (; seconds = parse(Float64, found[4]),
             mebibytes = parse(Float64, found[5]),
             declined = startswith(path, "merged") && found[7] == "other")
    end
    return (; cells, sizes, paths)
end

# Seconds at three figures.
function seconds(t::Float64)::String
    t >= 1 && return @sprintf("%.2f s", t)
    t >= 1e-3 && return @sprintf("%.3g ms", 1e3 * t)
    return @sprintf("%.3g µs", 1e6 * t)
end
mebibytes(m::Float64)::String =
    m >= 100 ? @sprintf("%.0f MiB", m) : @sprintf("%.3g MiB", m)

function table(study::String, one::NamedTuple,
               other::Union{Nothing, NamedTuple})::Nothing
    println("**", study, "**\n")
    println("| ", join(["size"; one.paths], " | "), " |")
    println("|", repeat("---|", length(one.paths) + 1))
    for size in one.sizes
        row = map(one.paths) do path
            cell = get(one.cells, (size, path), nothing)
            cell === nothing && return ""
            mark = cell.declined ? " †" : ""
            if other === nothing
                return seconds(cell.seconds) * ", " *
                       mebibytes(cell.mebibytes) * mark
            end
            beside = get(other.cells, (size, path), nothing)
            beside === nothing && return seconds(cell.seconds) * mark
            return seconds(cell.seconds) * ", " * seconds(beside.seconds) *
                   @sprintf(" (%.2f)", cell.seconds / beside.seconds) * mark
        end
        println("| ", join([size; row], " | "), " |")
    end
    println()
    return nothing
end

function main()::Nothing
    for study in STUDIES
        file = joinpath(ARGS[1], study * ".txt")
        isfile(file) || continue
        beside = length(ARGS) > 1 ? joinpath(ARGS[2], study * ".txt") : ""
        table(study, record(file), isfile(beside) ? record(beside) : nothing)
    end
    return nothing
end

main()
