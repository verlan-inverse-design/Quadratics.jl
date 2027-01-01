# Where a merged solve's time goes (README.md of this folder): one of
# measure.jl's quadratics solved again and again under Julia's sampling
# profiler, and the shares of the samples by the package's functions.
#
#     julia --project=ENV --threads=1 experimental/mergedScaling/profile.jl \
#         KIND:SIZE[:SIDES[:bordered]] ...
#
# KIND: `rows` (one block of SIZE rows under 6 columns), `counted` (the
# same with one core of the other sign: measure.jl), `small` (SIZE
# rows under a tenth as many columns), `raised` (100 000 rows under 6
# columns, SIZE of them with an entry that is not positive), `blocks` (SIZE
# blocks of 16 rows with 2 columns each) or `joined` (the same with one
# column more over all the rows). SIDES: the number of right-hand sides (0,
# the default: the quadratic's own). `bordered`: the bordered systems'
# solve in place of the merged one. One profile after another, each of its
# own solve.
#
# Two lists, in per cent of the samples that hold a frame of the package:
# `own`, by the innermost frame of the package (where the time is spent, a
# call into Base or the linear algebra counted with its caller), and `in
# all`, by any frame (what each function takes with all that it calls).
# One thread: the samples are of the calling thread's work.
include(joinpath(@__DIR__, "measure.jl"))
using Profile

const SOURCES = joinpath(pkgdir(Quad), "src") * "/"

# The package's frames of a sample, innermost first, as "function (file)".
function ownFrames(frames)::Vector{String}
    names = String[]
    for frame in frames
        file = String(frame.file)
        startswith(file, SOURCES) || continue
        name = replace(String(frame.func), r"#+(\w+)#\d+" => s"\1",
                       r"^#\d+$" => "a closure")
        push!(names, name * " (" * chopprefix(file, SOURCES) * ")")
    end
    return names
end

function shares(solve::Function; seconds::Real = 8, most::Integer = 28
                )::Nothing
    solve()
    timed = @timed solve()
    turns = clamp(ceil(Int, seconds / max(timed.time, 1e-4)), 1, 20_000)
    Profile.clear()
    Profile.init(; n = 2 * 10^7, delay = 0.0005)
    Profile.@profile for _ in 1:turns
        solve()
    end
    data, lookup = Profile.retrieve(; include_meta = false)
    own, all = Dict{String, Int}(), Dict{String, Int}()
    samples, sample = 0, UInt64[]
    for ip in data
        if ip != 0
            push!(sample, ip)
            continue
        end
        names = ownFrames(Iterators.flatten(lookup[p] for p in sample))
        empty!(sample)
        isempty(names) && continue
        samples += 1
        own[first(names)] = get(own, first(names), 0) + 1
        for name in unique(names)
            all[name] = get(all, name, 0) + 1
        end
    end
    @printf("%.6f s a solve, %.2f MiB allocated, %.0f %% in the collector; ",
            timed.time, timed.bytes / 2^20, 100 * timed.gctime / timed.time)
    @printf("%d solves, %d samples\n", turns, samples)
    for (title, counts) in (("own", own), ("in all", all))
        println(title, ", %:")
        for (name, count) in first(sort(collect(counts); by = last,
                                        rev = true), most)
            @printf("  %5.1f  %s\n", 100 * count / samples, name)
        end
    end
    return nothing
end

function profiled(spec::String)::Nothing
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
    println(spec, ": ", Threads.nthreads(), " Julia threads, ",
            BLAS.get_num_threads(), " of BLAS")
    shares(() -> W === nothing ? Quad.solve(q; method, plan) :
                                 Quad.solve(q, W; method, plan))
    println()
    flush(stdout)
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && foreach(profiled, ARGS)
