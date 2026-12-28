# Where a test file's compilation goes, from Julia's own trace of it (the
# README beside this file). Run the file with every method instance that is
# compiled written with its milliseconds (Julia 1.12 on),
#
#     julia --startup-file=no --threads=4 --project=ENV \
#         --trace-compile=TRACE --trace-compile-timing -e 'empty!(ARGS);
#         push!(ARGS, "test_columnBasis.jl");
#         s = @timed include("test/runtests.jl");
#         println(s.time, " ", s.compile_time, " ", s.recompile_time)'
#
# and then, with no package needed,
#
#     julia experimental/testTime/traceSummary.jl TRACE [TOP]
#
# prints the instances and their seconds by the module that owns the
# function called, by the device and the element type among the argument
# types, and by the function called (with its instances by device and
# element type); the functions with the most instances; the dearest
# instances; and three bounds: what is compiled again for the same
# function, device and element type (what the structure of the arguments
# costs), what has a closure of the tests among its argument types, and how
# few instances hold half of the time.
#
# A line of the trace is the method instance that a call was dispatched to
# when it had to be compiled, and its time is that of all that was compiled
# with it: what it calls by static dispatch has no line of its own.
using Printf

const LINE = r"^#=\s*([0-9.]+) ms =#\s*precompile\(Tuple\{(.*)\}\)" *
             r"\s*(# recompile)?\s*$"

# The elements of a signature's parameters, split at its outermost commas.
function elements(signature::AbstractString)::Vector{String}
    parts, depth, start, quoted = String[], 0, firstindex(signature), false
    for (i, c) in pairs(signature)
        if c == '"'
            quoted = !quoted
        elseif quoted
            continue
        elseif c in ('{', '(')
            depth += 1
        elseif c in ('}', ')')
            depth -= 1
        elseif c == ',' && depth == 0
            push!(parts, strip(signature[start:prevind(signature, i)]))
            start = nextind(signature, i)
        end
    end
    push!(parts, strip(signature[start:end]))
    return parts
end

# A type's name without its parameters.
bare(name::AbstractString)::String = String(first(split(name, '{'; limit = 2)))

# The function that a signature calls, by a name without what closures and
# keyword methods add to it: `f (keywords)` for a call through
# `Core.kwcall`, `f (body)` for a keyword method's body, `closure` for one
# without a name.
function called(parts::Vector{String})::String
    head = parts[1]
    head == "typeof(Core.kwcall)" && length(parts) > 2 &&
        return called(parts[3:end]) * " (keywords)"
    inner = match(r"^typeof\((.*)\)$", head)
    name = inner === nothing ? bare(head) : String(inner[1])
    startswith(head, "Type{") &&
        (name = "(::Type) " * bare(chop(head; head = 5, tail = 1)))
    name = replace(name, r"var\"#(\d+)#(\d+)\"" => "closure",
                   r"var\"##?([^#\"]+)#(\d+)\"" => s"\1 (body)",
                   r"#(\d+)#(\d+)" => "closure")
    return name
end

# The module that owns a function called.
function owner(name::AbstractString)::String
    name = replace(name, "(::Type) " => "")
    return occursin('.', name) ? String(first(split(name, '.'))) : "(none)"
end

device(signature::AbstractString)::String =
    occursin("CuArray", signature) ? "CuArray" :
    occursin("JLArray", signature) ? "JLArray" : "host"

function elementType(signature::AbstractString)::String
    occursin("BigFloat", signature) && return "BigFloat"
    occursin("DoubleFloat", signature) && return "Double64"
    occursin("Float32", signature) && return "Float32"
    occursin("Complex{Float64}", signature) && return "ComplexF64"
    occursin("Float64", signature) && return "Float64"
    return "none"
end

struct Instance
    ms::Float64
    name::String
    signature::String
end

function instancesOf(path::String)::Vector{Instance}
    rows = Instance[]
    for line in eachline(path)
        found = match(LINE, line)
        found === nothing && continue
        signature = String(found[2])
        push!(rows, Instance(parse(Float64, found[1]),
                             called(elements(signature)), signature))
    end
    return rows
end

# The instances' seconds by a key, the largest first, with a tail to print
# for each key.
function table(title::String, rows::Vector{Instance}, key::Function,
               most::Int; tail::Function = _ -> "")::Nothing
    sums, counts = Dict{String, Float64}(), Dict{String, Int}()
    dearest = Dict{String, Float64}()
    for row in rows
        k = key(row)
        sums[k] = get(sums, k, 0.0) + row.ms
        counts[k] = get(counts, k, 0) + 1
        dearest[k] = max(get(dearest, k, 0.0), row.ms)
    end
    total = sum(row -> row.ms, rows)
    println("\n", title)
    for (k, ms) in first(sort(collect(sums); by = last, rev = true), most)
        @printf("  %8.1f s %5.1f%% %6d instances, the dearest %7.0f ms  %s%s\n",
                ms / 1e3, 100 * ms / total, counts[k], dearest[k],
                first(k, 100), tail(k))
    end
    return nothing
end

function main()::Nothing
    path = ARGS[1]
    most = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 40
    rows = instancesOf(path)
    total = sum(row -> row.ms, rows)
    @printf("%d instances, %.1f s in all\n", length(rows), total / 1e3)
    table("by the module that owns the function called:", rows,
          row -> owner(row.name), 12)
    table("by the device among the argument types:", rows,
          row -> device(row.signature), 4)
    table("by the element type among the argument types:", rows,
          row -> elementType(row.signature), 8)
    both(row) = device(row.signature) * ", " * elementType(row.signature)
    table("by device and element type:", rows, both, 16)
    mixes = Dict{String, Dict{String, Int}}()
    for row in rows
        mix = get!(mixes, row.name, Dict{String, Int}())
        mix[both(row)] = get(mix, both(row), 0) + 1
    end
    mixOf(name) = " | " * join(["$k $v" for (k, v) in
        first(sort(collect(mixes[name]); by = last, rev = true), 5)], "; ")
    table("by the function called:", rows, row -> row.name, most;
          tail = mixOf)
    println("\nthe functions with the most instances:")
    counts = Dict{String, Int}()
    foreach(row -> counts[row.name] = get(counts, row.name, 0) + 1, rows)
    for (name, count) in first(sort(collect(counts); by = last, rev = true),
                               most)
        @printf("  %6d instances  %s\n", count, first(name, 110))
    end
    println("\nthe dearest instances:")
    for row in first(sort(rows; by = row -> row.ms, rev = true), most)
        @printf("  %8.0f ms  %s  <- %s\n", row.ms, first(row.name, 60),
                first(row.signature, 140))
    end
    # What is compiled again for one function, device and element type.
    groups = Dict{String, Vector{Float64}}()
    for row in rows
        push!(get!(groups, row.name * " | " * both(row), Float64[]), row.ms)
    end
    again = sum(ms -> sum(ms) - maximum(ms), values(groups))
    byName = Dict{String, Vector{Float64}}()
    foreach(row -> push!(get!(byName, row.name, Float64[]), row.ms), rows)
    onceEach = sum(ms -> sum(ms) - maximum(ms), values(byName))
    withClosure = filter(row -> occursin("Main.var\"#", row.signature), rows)
    println("\nbounds:")
    @printf("  beyond the dearest instance of each function, device and element type: %.1f s (%.0f%%)\n",
            again / 1e3, 100 * again / total)
    @printf("  beyond the dearest instance of each function: %.1f s (%.0f%%)\n",
            onceEach / 1e3, 100 * onceEach / total)
    @printf("  with a closure of the tests among the argument types: %d instances, %.1f s (%.1f%%)\n",
            length(withClosure), sum(row -> row.ms, withClosure; init = 0.0) /
            1e3, 100 * sum(row -> row.ms, withClosure; init = 0.0) / total)
    ordered = sort([row.ms for row in rows]; rev = true)
    running = cumsum(ordered)
    for share in (0.5, 0.8, 0.9)
        count = searchsortedfirst(running, share * total)
        @printf("  %.0f%% of the time is in the %d dearest instances (each over %.0f ms)\n",
                100 * share, count, ordered[count])
    end
    return nothing
end
main()
