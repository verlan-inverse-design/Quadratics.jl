# The tables of README.md, from the records of measure.jl: one table a
# study, a row a size and a column a path, each cell the seconds of a call
# and the mebibytes it allocates.
#
#     julia experimental/mergedScaling/tables.jl RECORDS [OTHER [memory]]
#
# RECORDS: a folder of measure.jl's outputs, STUDY.txt (those of
# `records/` here). With OTHER, a second such folder: each cell is then
# RECORDS' seconds, OTHER's, and their ratio (the allocations left out;
# with `memory`, the mebibytes in the seconds' place), for a change beside
# its baseline. A cell marked † is a solve that the merged method
# declined, the bordered systems' beneath it. After a study of right-hand
# sides, what a further one costs (`furtherSides`).
#
#     julia experimental/mergedScaling/tables.jl dual DIR ONE OTHER [NAMES]
#
# The table of the playground's dual solves (dualTimes.jl's records in
# DIR, ONE-<round>.txt and OTHER-<round>.txt), with the two columns' names
# where given.
#
#     julia experimental/mergedScaling/tables.jl starts DIR ONE OTHER
#
# The table of dualStarts.jl's records DIR/ONE.txt and DIR/OTHER.txt: for
# each case, over the starts that both hold, the steps' mean and median of
# each, at how many starts OTHER takes fewer steps and at how many more,
# the columns solved, the milliseconds a step (those of a solve that
# compiled, three times the median or more, left out), the median of a
# dual solve's seconds over the starts at which neither record's solve
# compiled and, where the records have the ledger's seconds, the
# milliseconds of the solves a step and of the checks a check.
using Printf

const STUDIES = ["blocks", "joined", "held", "rows", "counted", "raised",
                 "sides", "sides-norounds", "dense", "device"]
const MEMORY = get(ARGS, 3, "") == "memory"
# (A path's name begins with the method's, which no size's does: a long
# size leaves one space before it.)
const LINE = Regex(raw"^(\w+): (.*?)\s+((?:merged|bordered), .*?)\s+" *
                   raw"([\d.]+) s\s+([\d.]+) MiB\s+(\S+)\s+(\S+)\s+" *
                   raw"residual (\S+)$")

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
            MEMORY &&
                return mebibytes(cell.mebibytes) * ", " *
                       mebibytes(beside.mebibytes) *
                       @sprintf(" (%.2f)", cell.mebibytes / beside.mebibytes) *
                       mark
            return seconds(cell.seconds) * ", " * seconds(beside.seconds) *
                   @sprintf(" (%.2f)", cell.seconds / beside.seconds) * mark
        end
        println("| ", join([size; row], " | "), " |")
    end
    println()
    return nothing
end

# What a further right-hand side costs, from a study of sizes "N rows, M
# sides": for each N and path, the seconds at the most sides less those at
# the fewest, by the sides between them; with OTHER, its figure beside.
function furtherSides(study::String, one::NamedTuple,
                      other::Union{Nothing, NamedTuple})::Nothing
    parsed = [match(r"^(\d+) rows, (\d+) sides$", size) for size in one.sizes]
    any(isnothing, parsed) && return nothing
    rows = unique(parse(Int, m[1]) for m in parsed)
    function further(from::NamedTuple, n::Int, path::String)::String
        sides = sort!([parse(Int, m[2]) for m in parsed
                       if parse(Int, m[1]) == n])
        cell(m::Int) = get(from.cells, ("$n rows, $m sides", path), nothing)
        low, high = cell(first(sides)), cell(last(sides))
        (low === nothing || high === nothing) && return ""
        return seconds((high.seconds - low.seconds) /
                       (last(sides) - first(sides)))
    end
    println("**", study, ", a further right-hand side**\n")
    println("| ", join(["rows"; one.paths], " | "), " |")
    println("|", repeat("---|", length(one.paths) + 1))
    for n in rows
        row = map(one.paths) do path
            here = further(one, n, path)
            other === nothing ? here : here * ", " * further(other, n, path)
        end
        println("| ", join([string(n); row], " | "), " |")
    end
    println()
    return nothing
end

# The table of dualTimes.jl's records in the folder `dir`, ONE-<round>.txt
# and OTHER-<round>.txt: for each case the least seconds of each over the
# rounds, their ratio, the steps and the columns solved of those solves,
# and the ledger's seconds of `solve` and `check` (ONE / OTHER where they
# differ).
const DUAL = Regex(raw"^(.{18}) n\s+(\d+)\s+least\s+([\d.]+) s\s+middle\s+" *
                   raw"([\d.]+) s\s+(\S+) after (\d+) steps of (\d+) outer, " *
                   raw"K (\d+), (\d+) columns, (\d+) checks; ledger s: (.*)$")
function dualRecord(dir::String, tree::String)::Tuple{Dict, Vector{String}}
    best, order = Dict{String, NamedTuple}(), String[]
    for file in sort(readdir(dir; join = true))
        occursin(Regex("^" * tree * raw"-\d+\.txt$"), basename(file)) ||
            continue
        for line in eachline(file)
            found = match(DUAL, line)
            found === nothing && continue
            name = String(strip(found[1]))
            ledger = Dict(String(first(split(part))) =>
                          parse(Float64, last(split(part)))
                          for part in split(found[11], ", "))
            row = (; seconds = parse(Float64, found[3]), steps = found[6],
                   columns = found[9], ledger)
            name in order || push!(order, name)
            (!haskey(best, name) || row.seconds < best[name].seconds) &&
                (best[name] = row)
        end
    end
    return best, order
end
function dualTable(dir::String, one::String, other::String,
                   names::Tuple{String, String})::Nothing
    a, order = dualRecord(dir, one)
    b, _ = dualRecord(dir, other)
    println("| case | ", names[1], ", s | ", names[2], ", s | ratio | ",
            "steps | columns | `solve` s | `check` s |")
    println("|---|---|---|---|---|---|---|---|")
    both(x, y)::String = x == y ? String(x) : "$x / $y"
    sums = [0.0, 0.0]
    for name in order
        haskey(b, name) || continue
        x, y = a[name], b[name]
        sums .+= (x.seconds, y.seconds)
        part(kind)::String = @sprintf("%.3f / %.3f", get(x.ledger, kind, 0.0),
                                      get(y.ledger, kind, 0.0))
        @printf("| %s | %.3f | %.3f | %.2f | %s | %s | %s | %s |\n", name,
                x.seconds, y.seconds, y.seconds / x.seconds,
                both(x.steps, y.steps), both(x.columns, y.columns),
                part("solve"), part("check"))
    end
    @printf("| all | %.2f | %.2f | %.2f | | | | |\n", sums[1], sums[2],
            sums[2] / sums[1])
    return nothing
end

# dualStarts.jl's lines of a file: case => start => (steps, columns,
# seconds), with the cases in the order they come.
function startsRecord(file::String)::Tuple{Dict, Vector{String}}
    rows, order = Dict{String, Dict{Int, NamedTuple}}(), String[]
    for line in eachline(file)
        parts = split(line)
        (length(parts) in (16, 18) && tryparse(Int, parts[2]) !== nothing) ||
            continue
        name = String(parts[1])
        name in order || push!(order, name)
        ledger = length(parts) == 18 ? parse.(Float64, parts[17:18]) :
                                       [NaN, NaN]
        get!(rows, name, Dict{Int, NamedTuple}())[parse(Int, parts[2])] =
            (; steps = parse(Int, parts[6]),
             checks = parse(Int, parts[13]),
             columns = parse(Int, parts[14]),
             seconds = parse(Float64, parts[15]),
             solve = ledger[1], check = ledger[2])
    end
    return rows, order
end
function startsTable(dir::String, one::String, other::String)::Nothing
    a, order = startsRecord(joinpath(dir, one * ".txt"))
    b, _ = startsRecord(joinpath(dir, other * ".txt"))
    mean(v)::Float64 = sum(v) / length(v)
    middle(v)::Float64 = (s = sort(v); n = length(s);
                          isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
    # (Milliseconds a step, without the solves that compiled.)
    function rate(rows, starts)::Float64
        each = [1e3 * rows[i].seconds / rows[i].steps for i in starts]
        return mean(filter(<(3 * middle(each)), each))
    end
    # (Of the starts that did not compile, by their seconds a step.)
    function part(rows, starts, of)::Float64
        each = [1e3 * rows[i].seconds / rows[i].steps for i in starts]
        kept = [i for (i, e) in zip(starts, each) if e < 3 * middle(each)]
        return mean([1e3 * of(rows[i]) for i in kept])
    end
    # (The starts whose solve did not compile.)
    function ran(rows, starts)::Vector{Int}
        each = [1e3 * rows[i].seconds / rows[i].steps for i in starts]
        return [i for (i, e) in zip(starts, each) if e < 3 * middle(each)]
    end
    println("| case | starts | steps, mean | steps, median | fewer / more",
            " | columns, mean | ms a step | seconds, median | ",
            "solves, ms a step | checks, ms a check |")
    println("|---|---|---|---|---|---|---|---|---|---|")
    for name in order
        haskey(b, name) || continue
        starts = sort(collect(intersect(keys(a[name]), keys(b[name]))))
        x = [a[name][i].steps for i in starts]
        y = [b[name][i].steps for i in starts]
        @printf("| %s | %d | %.1f / %.1f | %.1f / %.1f | %d / %d | ", name,
                length(starts), mean(x), mean(y), middle(Float64.(x)),
                middle(Float64.(y)), count(y .< x), count(y .> x))
        both = intersect(ran(a[name], starts), ran(b[name], starts))
        @printf("%.0f / %.0f | %.2f / %.2f | %.2f / %.2f | ",
                mean([a[name][i].columns for i in starts]),
                mean([b[name][i].columns for i in starts]),
                rate(a[name], starts), rate(b[name], starts),
                middle([a[name][i].seconds for i in both]),
                middle([b[name][i].seconds for i in both]))
        bySteps(row)::Float64 = row.solve / row.steps
        byChecks(row)::Float64 = row.check / row.checks
        # (A record without the ledger's seconds: no figure.)
        shown(t::Float64)::String = isnan(t) ? "–" : @sprintf("%.2f", t)
        println(shown(part(a[name], starts, bySteps)), " / ",
                shown(part(b[name], starts, bySteps)), " | ",
                shown(part(a[name], starts, byChecks)), " / ",
                shown(part(b[name], starts, byChecks)), " |")
    end
    return nothing
end

function main()::Nothing
    if get(ARGS, 1, "") == "dual"
        dualTable(ARGS[2], ARGS[3], ARGS[4],
                  (get(ARGS, 5, ARGS[3]), get(ARGS, 6, ARGS[4])))
        return nothing
    elseif get(ARGS, 1, "") == "starts"
        startsTable(ARGS[2], ARGS[3], ARGS[4])
        return nothing
    end
    for study in STUDIES
        file = joinpath(ARGS[1], study * ".txt")
        isfile(file) || continue
        beside = length(ARGS) > 1 ? joinpath(ARGS[2], study * ".txt") : ""
        one = record(file)
        other = isfile(beside) ? record(beside) : nothing
        table(study, one, other)
        startswith(study, "sides") && furtherSides(study, one, other)
    end
    return nothing
end

main()
