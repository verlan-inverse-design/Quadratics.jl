# What a merged solve allocates over the rows (README.md of this folder):
# one of profile.jl's quadratics solved once under Julia's allocation
# profiler, every allocation recorded, and those of the rows' order (a
# quarter of a vector of the working precision over the rows, or more) by
# the package's line that asked for them.
#
#     julia --project=ENV --threads=1 \
#         experimental/mergedScaling/allocations.jl KIND:SIZE[:SIDES] ...
#
# KIND, SIZE and SIDES as profile.jl has them (`bordered` too). A line of
# the output: the megabytes of the solve's allocations that the line
# asked for, how many arrays, the largest in vectors over the rows (8 n
# bytes each, so that 6 is an array of the rows by six columns and 2 a
# vector in twice the precision), and the function and line. The solve is
# the second of its kind, with a workspace kept from the first as a loop of
# solves keeps one, so that what the workspace holds is not counted.
include(joinpath(@__DIR__, "profile.jl"))

# The innermost frame of the package in an allocation's stack, as
# "function (file:line)"; nothing where none is.
function asked(stack)::Union{Nothing, String}
    for frame in stack
        file = String(frame.file)
        startswith(file, SOURCES) || continue
        name = replace(String(frame.func), r"#+(\w+)#\d+" => s"\1",
                       r"^#\d+$" => "a closure")
        return name * " (" * chopprefix(file, SOURCES) * ":" *
               string(frame.line) * ")"
    end
    return nothing
end

function allocated(spec::String; most::Integer = 60)::Nothing
    parts = split(spec, ":")
    kind, size = parts[1], parse(Int, parts[2])
    sides = length(parts) > 2 && !isempty(parts[3]) ? parse(Int, parts[3]) : 0
    bordered = "bordered" in parts
    T = Float64
    q = kind == "rows" ? rowsQuadratic(T, size) :
        kind == "counted" ? rowsQuadratic(T, size; signed = true) :
        kind == "small" ? rowsQuadratic(T, size; k = max(1, size ÷ 10)) :
        kind == "raised" ? rowsQuadratic(T, 100_000; low = size) :
        blocksQuadratic(T, size; joined = kind == "joined" ? 1 : 0)
    W = sides == 0 ? nothing : T.(randn(Xoshiro(2), q.n, sides))
    method = Quad.DirectSolve(T; merged = !bordered)
    plan = bordered ? Quad.blockPlan(q) : nothing
    workspace = Quad.Workspace()
    solve()::Any = W === nothing ? Quad.solve(q; method, plan, workspace) :
                   Quad.solve(q, W; method, plan, workspace)
    solve()
    timed = @timed solve()
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = 1.0 solve()
    results = Profile.Allocs.fetch()
    least = 2 * q.n
    lines = Dict{String, Tuple{Int, Int, Int}}()
    over, all = 0, 0
    for a in results.allocs
        all += a.size
        a.size >= least || continue
        over += a.size
        key = something(asked(a.stacktrace), "outside the package")
        bytes, count, largest = get(lines, key, (0, 0, 0))
        lines[key] = (bytes + a.size, count + 1, max(largest, a.size))
    end
    println(spec, ": ", q.n, " rows")
    @printf("%.2f MiB a solve; recorded %.2f MiB, of the rows' order %.2f\n",
            timed.bytes / 2^20, all / 2^20, over / 2^20)
    for (key, (bytes, count, largest)) in
        first(sort(collect(lines); by = first ∘ last, rev = true), most)
        @printf("  %9.2f MiB %4d arrays, the largest %5.1f n  %s\n",
                bytes / 2^20, count, largest / (8 * q.n), key)
    end
    println()
    flush(stdout)
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && foreach(allocated, ARGS)
