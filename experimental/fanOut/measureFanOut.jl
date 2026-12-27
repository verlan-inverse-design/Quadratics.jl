# The measurements of the fan-out study (the plan's W28, §5.11; the README
# beside this file has its questions and what these sets answer). From the
# repository's root, from an environment with CUDA.jl, JLArrays, Adapt and
# Quadratics (the machine's `deviceTests`, or a copy of it), one process
# alone on the machine:
#
#     julia --project=ENV --threads=T experimental/fanOut/measureFanOut.jl \
#         SET... [--quick]
#
# with the sets
#
# - `kernels`: what a point does over the rows, each piece by itself, on the
#   host (faer by one thread, OpenBLAS by four) and on the device, in
#   Float64 and Float32: the weighted Gram matrix, by a product and by a
#   rank-k update, the two products with a vector, and a pass of vectors;
# - `point`: a fanned-out point, stage by stage, with what crosses, against
#   `solveFast` and the package's `solve`, over rows, blocks and columns;
# - `scaling`: one program over more workers (strong), and rows a worker
#   fixed (weak), on the host's threads, where the workers are real, and as
#   tasks on the one device;
# - `precision`: the Gram matrices of the host and of the device against
#   exact ones, in ε of their terms, and the errors of a point's x on
#   quadratics whose terms cancel, from either, in Float64 and Float32;
# - `small`: a part's small system by its order, factored on the host and
#   on the device (cuSOLVER), dense and by a chain's band, and many parts'
#   systems one after another, in tasks and in one batch on the device;
# - `setup`: how the fast form's setup grows, the share of its products in
#   twice the precision, and those products on the device in two words;
# - `beside`: N programs at once, a task each, on the one device and on the
#   host's threads, against one after another;
# - `counts`: the launches and transfers of a point on JLArrays, as the
#   playground's `gpuCounts.jl` counts them, beside the package's solve.
#
# `--quick` runs small sizes, to check the script. Every set prints the
# machine's sheet first. The times are the least of a few warm calls unless
# a line says otherwise; a time on the device is taken with the device
# synchronized.
using LinearAlgebra, Printf, Random, Statistics
using Adapt, CUDA, JLArrays
include(joinpath(@__DIR__, "..", "familyForms", "measureFast.jl"))
include(joinpath(@__DIR__, "fanOut.jl"))
using .FanOut: FanOut, fanOut, gather, loadPoint, solvePoint!
import Quadratics as Quad

const QUICK = "--quick" in ARGS
const SETS = filter(a -> !startswith(a, "--"), ARGS)
# The tests' and the harnesses' thread count (the plan's W8), for
# LinearAlgebra's own products and factorizations; faer's are sequential.
BLAS.set_num_threads(4)

# -----------------------------------------------------------------------------
# The machine, and timing

# The playground's sheet where its checkout is beside this one, and a short
# one otherwise.
const SHEET = joinpath(pkgdir(Quad), "..", "subSetSum-playground",
                       "experiments", "machineSheet.jl")
isfile(SHEET) && include(SHEET)
function sheet()::Nothing
    if isfile(SHEET)
        machineSheet()
    else
        println("# ", Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS,
                " logical processors; Julia ", VERSION)
    end
    git(arguments...) = strip(read(`git -C $(pkgdir(Quad)) $arguments`,
                                   String))
    println("# Quadratics at ", git("rev-parse", "--short", "HEAD"),
            " (its src/ as of ", git("log", "-1", "--format=%h", "--", "src"),
            "), its CPU backend ", Quad.cpuBackend(),
            "; ", BLAS.get_num_threads(), " BLAS threads, ",
            Threads.nthreads(), " Julia threads")
    return nothing
end

# The least, the median and the worst seconds of up to `most` warm calls of
# f within `budget` seconds, after one that compiles; `sync` waits for a
# device.
function seconds(f; sync::Bool = false, most::Int = 7,
                 budget::Float64 = QUICK ? 1.0 : 6.0)::NamedTuple
    run() = sync ? CUDA.@sync(f()) : f()
    run()
    times, start = Float64[], time()
    while length(times) < most
        push!(times, @elapsed run())
        time() - start > budget && break
    end
    return (; least = minimum(times), median = median(times),
            worst = maximum(times))
end
least(f; options...)::Float64 = seconds(f; options...).least

release()::Nothing = (GC.gc(); CUDA.reclaim(); nothing)

# Where a fan's arrays live: the host, JLArrays or the device.
const PLACES = (host = (; to = identity, synchronize = () -> nothing),
                jl = (; to = JLArray, synchronize = () -> nothing),
                device = (; to = CuArray, synchronize = CUDA.synchronize))

# One block of `rows` rows with `columns` columns, in families of three as
# `timed` makes them, a quarter of them in the directions of the first.
function oneBlock(rows::Int, columns::Int)::Quadratic
    rng = Xoshiro(1)
    families = max(columns ÷ 3, 2)
    made = [heavy(rng, randn(rng, rows, 3), 1e8, [1])
            for _ in 1:families - families ÷ 4]
    for k in 1:families ÷ 4
        push!(made, heavy(rng, made[k][1] * randn(rng, 3, 3), 1e8, [1]))
    end
    return quadratic(rng, [rows], made)
end

# =============================================================================
# kernels: the pieces of a point, each by itself
# =============================================================================

# The weighted Gram matrix of R, n × m, by a product, G = Rᴴ(W R), and by a
# rank-k update of the columns scaled by √w; the products Rᴴv and Rγ; and
# the pass y = w(b − t). `engine` says who makes the products: `:faer`
# (the package's `multiply!` on the host, one thread), `:blas`
# (LinearAlgebra's on the host, OpenBLAS's threads) or `:device`.
function kernelLine(::Type{T}, n::Int, m::Int, engine::Symbol)::Nothing where {T}
    device = engine === :device
    to = device ? CuArray : identity
    rng = Xoshiro(4)
    R = to(randn(rng, T, n, m))
    w = to(rand(rng, T, n) .+ T(0.5))
    v, b, t = to(randn(rng, T, n)), to(randn(rng, T, n)), to(randn(rng, T, n))
    γ = to(randn(rng, T, m))
    S, G, h, y = similar(R), similar(R, m, m), similar(R, m), similar(v)
    product!(C, A, B) = engine === :blas ? mul!(C, A, B) :
                        Quad.multiply!(C, A, B)
    scale = least(() -> (S .= R .* w); sync = device)
    gemm = least(() -> product!(G, R', S); sync = device)
    update!(G, S) = device ? CUDA.cuBLAS.syrk!('U', 'T', one(T), S, zero(T), G) :
                    BLAS.syrk!('U', 'T', one(T), S, zero(T), G)
    syrk = engine === :faer ? NaN : least(() -> update!(G, S); sync = device)
    adjoint = least(() -> product!(h, R', v); sync = device)
    times = least(() -> product!(y, R, γ); sync = device)
    pass = least(() -> (y .= w .* (b .- t)); sync = device)
    bytes = sizeof(T) * n * m
    @printf("  %-7s %-7s %9d × %-5d | scale %8.2f ms %6.1f GB/s | Rᴴ(WR) %9.2f ms %7.1f Gflop/s | rank-k %9.2f ms %7.1f Gflop/s | Rᴴv %8.2f ms %6.1f GB/s | Rγ %8.2f ms %6.1f GB/s | pass %7.3f ms %6.1f GB/s\n",
            engine, T, n, m, 1e3scale, 2bytes / scale / 1e9, 1e3gemm,
            2.0 * n * m^2 / gemm / 1e9, 1e3syrk, 1.0 * n * m^2 / syrk / 1e9,
            1e3adjoint, bytes / adjoint / 1e9, 1e3times, bytes / times / 1e9,
            1e3pass, 4 * sizeof(T) * n / pass / 1e9)
    flush(stdout)
    return nothing
end

function kernels()::Nothing
    println("\n## kernels: R of n × m and its weights; a product's flops ",
            "are 2nm², a rank-k update's nm²; GB/s of R's bytes read ",
            "(scale: read and written; pass: four vectors)")
    entries = QUICK ? 2 * 10^6 : 24 * 10^7
    for m in (QUICK ? (8, 64) : (8, 24, 64, 200, 600, 2000)),
        T in (Float64, Float32)
        n = entries ÷ m
        for engine in (:faer, :blas, :device)
            try
                kernelLine(T, n, m, engine)
            catch err
                @printf("  %-7s %-7s %9d × %-5d | none: %s\n", engine, T, n,
                        m, first(replace(sprint(showerror, err),
                                         '\n' => ' '), 120))
            end
            release()
        end
    end
    return nothing
end

# =============================================================================
# point: a fanned-out point, stage by stage
# =============================================================================

megabytes(bytes::Real)::String = @sprintf("%.2f", bytes / 2^20)

# A fanned-out point's line: its stages' seconds (the least call's), what
# crossed, and how far its x is from `reference` where one is given.
function fanLine(name::String, setup, q; place::Symbol = :host,
                 rounds::Int = 1, reference = nothing, B = nothing,
                 options...)::NamedTuple
    there = PLACES[place]
    fan = fanOut(setup; to = there.to, synchronize = there.synchronize,
                 options...)
    point = loadPoint(fan, q, B)
    solvePoint!(fan, point; rounds)                       # (compiled)
    best, result = Inf, nothing
    start = time()
    for _ in 1:7
        now = solvePoint!(fan, point; rounds)
        now.seconds[:all] < best && ((best, result) = (now.seconds[:all], now))
        time() - start > (QUICK ? 1.0 : 6.0) && break
    end
    s, c = result.seconds, result.crossed
    rows = s[:gram] + s[:rows] + s[:correct]
    host = s[:cores] + s[:system] + s[:solves]
    apart = reference === nothing ? NaN :
            norm(vec(gather(fan, point)) .- vec(reference)) / norm(reference)
    @printf("  %-30s %9.3f ms | Gram %8.3f rows %8.3f correct %8.3f | cores %7.3f system %7.3f solves %7.3f | over the rows %5.1f%% host %5.1f%% else %4.1f%% | to host %9s MiB in %4d, to device %8s MiB in %4d, %5d calls | rounds %d, wide %d, %s, apart %.1e\n",
            name, 1e3best, 1e3s[:gram], 1e3s[:rows], 1e3s[:correct],
            1e3s[:cores], 1e3s[:system], 1e3s[:solves], 100rows / best,
            100host / best, 100 * (best - rows - host) / best,
            megabytes(c.toHost), c.reads, megabytes(c.toDevice), c.sends,
            c.calls, result.rounds, result.wide, result.status, apart)
    flush(stdout)
    return (; seconds = best, rows, host, result)
end

# The lines of one quadratic: the package's solve and `solveFast` on the
# host, the package's solve on the device, and the fanned-out point on the
# host (one worker), on the host's threads and on the device.
function pointLines(name::String, q::Quadratic; device::Bool = true,
                    workers::Int = min(8, Threads.nthreads()))::Nothing
    columns = sum(group -> size(group.U, 2), q.lowRank)
    setupSeconds = @elapsed (setup = formsSetup(q))
    @printf("\n%s: %d rows, %d blocks, %d columns; %d parts, the largest of %d columns and %d clusters; the setup %.2f s\n",
            name, q.n, length(q.layout.sizes), columns, length(setup.parts),
            maximum(part -> part.m, setup.parts),
            maximum(part -> length(part.clusters), setup.parts),
            setupSeconds)
    ws = Quad.Workspace()
    package = Quad.solve(q; workspace = ws)
    @printf("  %-30s %9.3f ms | %s\n", "the package's solve, host",
            1e3least(() -> Quad.solve(q; workspace = ws)), package.status)
    fast = solveFast(setup, q; estimate = false, rounds = 1)
    @printf("  %-30s %9.3f ms | one round, no estimate; apart %.1e\n",
            "solveFast, host",
            1e3least(() -> solveFast(setup, q; estimate = false, rounds = 1)),
            norm(fast.x - package.x) / norm(package.x))
    @printf("  %-30s %9.3f ms | six rounds at most, with its estimate\n",
            "solveFast as it is, host", 1e3least(() -> solveFast(setup, q)))
    if device
        try
            qd = adapt(CuArray, q)
            wd = Quad.Workspace()
            @printf("  %-30s %9.3f ms\n", "the package's solve, device",
                    1e3least(() -> Quad.solve(qd; workspace = wd);
                             sync = true))
        catch err
            @printf("  %-30s none: %s\n", "the package's solve, device",
                    first(replace(sprint(showerror, err), '\n' => ' '), 100))
        end
        release()
    end
    reference = package.x
    fanLine("fanned out, host, 1 worker", setup, q; reference)
    workers > 1 && fanLine("fanned out, host, $workers workers", setup, q;
                           reference, workers,
                           chunk = max(q.n ÷ (4 * workers), 1000))
    if device
        try
            fanLine("fanned out, device", setup, q; place = :device,
                    reference)
            fanLine("fanned out, device, panels", setup, q; place = :device,
                    reference, panel = 2^18)
        catch err
            @printf("  %-30s none: %s\n", "fanned out, device",
                    first(replace(sprint(showerror, err), '\n' => ' '), 100))
        end
        release()
    end
    flush(stdout)
    return nothing
end

function point()::Nothing
    println("\n## point: one round of refinement; times in ms, the stages ",
            "as the host waits for them; \"apart\" from the package's x")
    for rows in (QUICK ? (10^4,) : (10^4, 10^5, 10^6, 10^7))
        pointLines("one block, 24 columns", timed(1, rows, 6))
    end
    for columns in (QUICK ? (96,) : (96, 384, 768))
        pointLines("one block of 10⁵ rows", oneBlock(10^5, columns))
    end
    for blocks in (QUICK ? (8,) : (8, 128, 512))
        pointLines("pairs of blocks of 200 rows", inPairs(blocks, 200, 4))
    end
    for blocks in (QUICK ? (8,) : (8, 32, 64))
        pointLines("a chain of blocks of 200 rows", inChain(blocks, 200))
    end
    QUICK || for blocks in (8, 32)
        pointLines("pairs of blocks of 10⁵ rows", inPairs(blocks, 10^5, 4))
    end
    return nothing
end

# =============================================================================
# scaling: one program over more workers, and rows a worker fixed
# =============================================================================

function scaling()::Nothing
    counts = filter(<=(Threads.nthreads()), [1, 2, 4, 8, 16])
    println("\n## scaling, strong: one block of 24 columns over W workers ",
            "of the host (a thread each, faer's products), its rows in W ",
            "runs; one round")
    for rows in (QUICK ? (10^5,) : (10^6, 10^7))
        q = timed(1, rows, 6)
        setup = formsSetup(q)
        reference = solveFast(setup, q; estimate = false, rounds = 1).x
        first_ = nothing
        for workers in counts
            now = fanLine("$rows rows, $workers workers", setup, q;
                          reference, workers, chunk = cld(rows, workers))
            first_ === nothing && (first_ = now)
            @printf("  %-30s speed-up %.2f; the rows' stages %.2f; the host's share %.1f%%\n",
                    "", first_.seconds / now.seconds, first_.rows / now.rows,
                    100 * now.host / now.seconds)
        end
    end
    println("\n## scaling, weak: W workers of the host, each with a run of ",
            "rows of its own; one round")
    for each in (QUICK ? (10^5,) : (10^6,))
        first_ = nothing
        for workers in counts
            q = timed(1, each * workers, 6)
            setup = formsSetup(q)
            now = fanLine("$workers × $each rows", setup, q; workers,
                          chunk = each)
            first_ === nothing && (first_ = now)
            @printf("  %-30s efficiency %.2f (the time of one worker's rows over this one)\n",
                    "", first_.seconds / now.seconds)
        end
    end
    println("\n## scaling on the one device: its rows in W runs, a task ",
            "each (W streams on one device, not W devices)")
    for rows in (QUICK ? (10^5,) : (10^5, 10^6, 10^7))
        q = timed(1, rows, 6)
        setup = formsSetup(q)
        for workers in filter(<=(Threads.nthreads()), [1, 2, 4])
            fanLine("$rows rows, $workers tasks", setup, q; place = :device,
                    workers, chunk = cld(rows, workers))
        end
        release()
    end
    return nothing
end

# =============================================================================

const RUN = Dict("kernels" => kernels, "point" => point,
                 "scaling" => scaling)

if abspath(PROGRAM_FILE) == @__FILE__
    sheet()
    for set in SETS
        haskey(RUN, set) || error("no set $set")
        RUN[set]()
    end
end
