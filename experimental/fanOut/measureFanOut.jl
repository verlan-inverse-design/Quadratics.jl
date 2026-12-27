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
using LinearAlgebra, Printf, Profile, Random, Statistics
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
# precision: what a device's sums and its Float32 do to a point
# =============================================================================

# The type that holds a product of two numbers of T exactly enough.
wider(::Type{Float64}) = Quad.Double64
wider(::Type{Float32}) = Float64

# Rᴴ(W R) with every product and sum in the wider type, by loops.
function exactGram(R::Matrix{T}, w::Vector{T})::Matrix where {T}
    E, m = wider(T), size(R, 2)
    G = zeros(E, m, m)
    for j in 1:m, i in 1:j
        s = zero(E)
        @inbounds for k in axes(R, 1)
            s += (E(R[k, i]) * E(w[k])) * E(R[k, j])
        end
        G[i, j] = G[j, i] = s
    end
    return G
end

# The weighted Gram matrix of n × m columns by each way, against the exact
# one: the largest and the median error of an entry in ε of the entry's
# terms, Σ|r||w||r|.
function gramErrors(::Type{T}, n::Int, m::Int)::Nothing where {T}
    rng = Xoshiro(6)
    R, w = randn(rng, T, n, m), rand(rng, T, n) .+ T(0.5)
    exact = exactGram(R, w)
    terms = Float64.(abs.(R))' * (Float64.(w) .* Float64.(abs.(R)))
    S, G = R .* w, zeros(T, m, m)
    Rd, Sd, Gd = CuArray(R), CuArray(S), CUDA.zeros(T, m, m)
    runs(k) = [(i - 1) * n ÷ k + 1:i * n ÷ k for i in 1:k]
    ways = [
        "faer" => () -> Quad.multiply!(G, R', S),
        "OpenBLAS" => () -> mul!(G, R', S),
        "faer, 8 runs summed" =>
            () -> sum(Quad.multiply!(similar(G), view(R, r, :)',
                                     view(S, r, :)) for r in runs(8)),
        "device" => () -> Array(Quad.multiply!(Gd, Rd', Sd)),
        "device, 8 runs summed" =>
            () -> sum(Array(Quad.multiply!(similar(Gd), view(Rd, r, :)',
                                           view(Sd, r, :)))
                      for r in runs(8)),
        "device, panels of 2¹⁴ rows" =>
            function ()
                fill!(Gd, 0)
                for r in runs(cld(n, 2^14))
                    Quad.multiply!(Gd, view(Rd, r, :)', view(Sd, r, :), true,
                                   true)
                end
                return Array(Gd)
            end]
    @printf("  %-7s %8d × %-4d |", T, n, m)
    for (name, way) in ways
        errors = Float64.(abs.(wider(T).(way()) .- exact)) ./
                 (eps(T) .* terms)
        @printf(" %s %.2f, %.2f |", name, maximum(errors), median(errors))
    end
    println()
    flush(stdout)
    return nothing
end

# The exact stationary point of q, through its structure: with h the right
# -hand side less the offsets' force and G = UᴴD⁻¹U of all its columns,
# x = D⁻¹(h − U (I + C G)⁻¹ C Uᴴ D⁻¹ h), every product in BigFloat (no core
# is inverted, so that one of low rank is no obstacle). Blocks are stacked
# as the quadratic's rows.
function exactByStructure(q::Quadratic)::Vector{BigFloat}
    n = q.n
    d = big.(q.D.diag)
    h = q.b === nothing ? zeros(BigFloat, n) : big.(Vector(q.b))
    columns = sum(group -> size(group.U, 2), q.lowRank)
    U, C = zeros(BigFloat, n, columns), zeros(BigFloat, columns, columns)
    at = 0
    for group in q.lowRank
        rows = rowsOf(q.layout.sizes, group.support)
        r = size(group.U, 2)
        U[rows, at+1:at+r] .= big.(group.U)
        C[at+1:at+r, at+1:at+r] .= big.(group.C)
        h[rows] .-= big.(group.U) * (big.(group.C) * big.(group.β))
        at += r
    end
    weighted = U ./ d
    G = U' * weighted
    y = (I + C * G) \ (C * (weighted' * h))
    return (h .- U * y) ./ d
end

# One to three blocks of 200 to 400 rows and two to six families of one to
# three columns on one or two blocks, as measureFast.jl's `hard` makes them
# on a few rows: a family's columns random, in the span of an earlier
# family's on the same blocks, or 10⁻⁴ to 10⁻¹² of their length off it;
# weights from 10⁻² to 10^`decades`⁻²; cores positive, of rank one,
# indefinite, or the opposite of the earlier family's but for a part of
# order one. No light row of D: the prototype puts none in a small system.
function hardRows(rng, decades::Int)::Quadratic
    blocks = rand(rng, 1:3)
    sizes = rand(rng, 200:400, blocks)
    weight() = 10.0^(decades * rand(rng) - 2)
    function core_(r, kind)
        w, G = weight(), randn(rng, r, r)
        return kind == 1 ? symmetric(w * (G * G' / 3 + I)) :
               kind == 2 ? symmetric(w * G[:, 1:1] * G[:, 1:1]') :
               kind == 3 ? symmetric(w * (G + G')) : symmetric(w * (G * G'))
    end
    made = Family[]
    for _ in 1:rand(rng, 2:6)
        on = sort(randperm(rng, blocks)[1:min(blocks, rand(rng, (1, 1, 2)))])
        rows = sum(sizes[on])
        earlier = [family for family in made if family[4] == on]
        kind = rand(rng, 1:4)
        if !isempty(earlier) && rand(rng) < 0.6
            V, C, _, _ = rand(rng, earlier)
            if kind == 4 && rand(rng) < 0.5
                G = randn(rng, size(V, 2), size(V, 2))
                push!(made, (V, symmetric(G * G' + I - C),
                             randn(rng, size(V, 2)), on))
                continue
            end
            r = rand(rng, 1:3)
            U = V * randn(rng, size(V, 2), r)
            rand(rng) < 0.4 &&
                (U .+= 10.0^(-rand(rng, 4:12)) .* norm(U) .*
                       randn(rng, rows, r) ./ sqrt(rows))
        else
            r = rand(rng, 1:3)
            U = randn(rng, rows, r)
        end
        push!(made, (U, core_(r, kind), randn(rng, r), on))
    end
    n = sum(sizes)
    return Quadratic{Float64}(n; b = randn(rng, n), blockSizes = sizes,
                              D = Diagonal(1 .+ rand(rng, n)),
                              lowRank = [LowRank{Float64}(U, β, C; support)
                                         for (U, C, β, support) in made])
end

# The errors of x by each way on `number` hard quadratics in the type T,
# against their exact solutions: those off by more than each of `marks`
# without a mark, those marked, and the median error in ε.
function hardErrors(::Type{T}, number::Int, decades::Int,
                    marks::Tuple)::Nothing where {T}
    ways = ["the package's solve", "solveFast", "fanned out, host",
            "fanned out, device", "fanned out, device, 4 runs"]
    errors = [Float64[] for _ in ways]
    marked = [Bool[] for _ in ways]
    wide = clusters = refused = 0
    for seed in 1:number
        q = hardRows(Xoshiro(seed), decades)
        T === Float64 || (q = Quadratic{T}(q))
        x = exactByStructure(q)
        setup = formsSetup(q)
        fan(place; options...) = try
            there = PLACES[place]
            f = fanOut(setup; to = there.to, synchronize = there.synchronize,
                       options...)
            p = loadPoint(f, q)
            r = solvePoint!(f, p)
            (vec(gather(f, p)), !(r.status in (:converged, :notConcave)), r)
        catch err
            err isa ArgumentError || rethrow()
            nothing
        end
        package, fast = solve(q), solveFast(setup, q)
        results = Any[
            (package.x, package.status != :converged ||
                        haskey(package.details, :refinement), nothing),
            (fast.x, !(fast.status in (:converged, :notConcave)), nothing),
            fan(:host), fan(:device), fan(:device; chunk = 100)]
        if any(isnothing, results)
            refused += 1
            continue
        end
        wide += results[4][3].wide
        clusters += clustersOf(setup)
        for (k, (y, mark, _)) in enumerate(results)
            push!(errors[k], all(isfinite, y) ?
                             Float64(norm(big.(y) .- x) / norm(x)) : Inf)
            push!(marked[k], mark)
        end
    end
    println("  $T: ", length(errors[1]), " quadratics (", refused,
            " more that the prototype refuses), weights over $decades ",
            "decades; without a mark and off by more than ",
            join(marks, " | "), "; marked; the median error in ε; the worst ",
            "without a mark")
    for (k, way) in enumerate(ways)
        e, m = errors[k], marked[k]
        unmarked = [e[i] for i in eachindex(e) if !m[i]]
        @printf("    %-28s %s ; %4d ; %8.2f ; %.1e\n", way,
                join([@sprintf("%4d", count(>(t), unmarked))
                      for t in marks], " | "), count(m),
                median(e) / eps(T), maximum(unmarked; init = 0.0))
    end
    @printf("    twice the precision for %d of %d clusters (on the device)\n",
            wide, clusters)
    flush(stdout)
    return nothing
end

function precision_()::Nothing
    println("\n## precision: a Gram matrix's entries against exact ones, ",
            "the largest and the median error in ε of the entry's terms")
    for (n, m) in (QUICK ? ((10^4, 24),) :
                   ((10^4, 24), (10^5, 24), (10^6, 24), (10^4, 200))),
        T in (Float64, Float32)
        gramErrors(T, n, m)
    end
    println("\n## precision: the errors of x where families depend on ",
            "each other and cancel, relative to its size")
    hardErrors(Float64, QUICK ? 20 : 300, 18, (1e-3, 1e-6, 1e-10, 1e-13))
    hardErrors(Float32, QUICK ? 20 : 300, 9, (1e-2, 1e-4, 1e-6))
    return nothing
end

# =============================================================================
# small: a part's small system by its order
# =============================================================================

# A symmetric matrix as a part's small system is: minus a Gram matrix of P
# columns and a diagonal of both signs.
function smallSystem(::Type{T}, P::Int)::Matrix{T} where {T}
    rng = Xoshiro(8)
    L = randn(rng, T, P + 8, P) ./ T(sqrt(P))
    Δ = (rand(rng, T, P) .+ T(0.1)) .* ifelse.(rand(rng, P) .< 0.2, -1, 1)
    K = -(L' * L)
    for i in 1:P
        K[i, i] -= inv(Δ[i])
    end
    return K
end

function smallLine(::Type{T}, P::Int)::Nothing where {T}
    K = smallSystem(T, P)
    b = randn(Xoshiro(9), T, P)
    work = similar(K)
    host = least(() -> bunchkaufman!(Hermitian(copyto!(work, K)), true;
                                     check = false))
    plain = least(() -> lu!(copyto!(work, K); check = false))
    inertia = T <: Union{Float32, Float64} ?
              least(() -> Quad.hermitianInertia(K)) : NaN
    factors = bunchkaufman(Hermitian(K), true; check = false)
    solve_ = least(() -> factors \ b)
    Kd = CuArray(K)
    workd = similar(Kd)
    there = least(() -> copyto!(workd, K); sync = true)
    back = least(() -> Array(workd); sync = true)
    symmetric_ = least(() -> CUDA.cuSOLVER.sytrf!('U', copyto!(workd, Kd));
                       sync = true)
    general = least(() -> CUDA.cuSOLVER.getrf!(copyto!(workd, Kd));
                    sync = true)
    copied = least(() -> copyto!(workd, Kd); sync = true)
    @printf("  %-7s order %5d | host: Bunch–Kaufman %9.3f ms, LU %9.3f ms, faer's inertia %9.3f ms, a solve %7.3f ms | device: Bunch–Kaufman %9.3f ms, LU %9.3f ms (less the copy's %.3f) | crossing: to the device %7.3f ms, back %7.3f ms\n",
            T, P, 1e3host, 1e3plain, 1e3inertia, 1e3solve_, 1e3symmetric_,
            1e3general, 1e3copied, 1e3there, 1e3back)
    flush(stdout)
    return nothing
end

# K's band in LAPACK's storage for a banded LU, with room for its pivots.
function inBand!(banded::Matrix, K::Matrix, band::Int)::Matrix
    fill!(banded, 0)
    P = size(K, 1)
    for j in 1:P, i in max(1, j - band):min(P, j + band)
        banded[2band + 1 + i - j, j] = K[i, j]
    end
    return banded
end

# The bandwidth of a symmetric matrix's pattern as it stands.
bandwidthOf(K::Matrix)::Int =
    maximum(abs(i - j) for i in axes(K, 1), j in axes(K, 2)
            if !iszero(K[i, j]); init = 0)

# A chain's small system, dense and by its band: the system of the real
# chain of `blocks` blocks, whose band is measured, and factored whole
# (Bunch–Kaufman), as a band (LAPACK's banded LU, with partial pivoting)
# and by a sparse LU.
function chainLine(blocks::Int)::Nothing
    q = inChain(blocks, 200)
    setup = formsSetup(q)
    fan = fanOut(setup)
    point = loadPoint(fan, q)
    K = only(solvePoint!(fan, point; rounds = 1).systems)
    P, band = size(K, 1), bandwidthOf(K)
    work = similar(K)
    dense = least(() -> bunchkaufman!(Hermitian(copyto!(work, K)), true;
                                      check = false))
    banded = zeros(3band + 1, P)
    fillBand!() = inBand!(banded, K, band)
    byBand = least(() -> LAPACK.gbtrf!(band, band, P, fillBand!()))
    filling = least(fillBand!)
    sparse_ = FamilyForms.sparse(K)
    bySparse = least(() -> lu(sparse_))
    @printf("  a chain of %4d blocks: order %5d, %6d entries (%.1f%%), band %3d | dense Bunch–Kaufman %9.3f ms | banded LU %8.3f ms (less %.3f to fill it) | sparse LU %8.3f ms\n",
            blocks, P, count(!iszero, K), 100 * count(!iszero, K) / P^2,
            band, 1e3dense, 1e3byBand, 1e3filling, 1e3bySparse)
    flush(stdout)
    return nothing
end

# A banded matrix of the chain's pattern at a larger order (the setup of a
# long chain is dense and is not made here): dense, banded and sparse.
function bandLine(P::Int, band::Int)::Nothing
    rng = Xoshiro(10)
    K = zeros(P, P)
    for j in 1:P, i in max(1, j - band):j
        K[i, j] = K[j, i] = i == j ? -(2band + rand(rng)) : randn(rng)
    end
    work = similar(K)
    dense = P <= 16384 ?
            least(() -> bunchkaufman!(Hermitian(copyto!(work, K)), true;
                                      check = false); most = 3) : NaN
    banded = zeros(3band + 1, P)
    fillBand!() = inBand!(banded, K, band)
    byBand = least(() -> LAPACK.gbtrf!(band, band, P, fillBand!()))
    filling = least(fillBand!)
    sparse_ = FamilyForms.sparse(K)
    bySparse = least(() -> lu(sparse_))
    @printf("  order %6d, band %3d | dense Bunch–Kaufman %10.3f ms | banded LU %8.3f ms (less %.3f to fill it) | sparse LU %8.3f ms\n",
            P, band, 1e3dense, 1e3byBand, 1e3filling, 1e3bySparse)
    flush(stdout)
    return nothing
end

# Many parts' small systems: `number` of order P, factored and solved one
# after another, in tasks, and in one batch on the device.
function batchLine(::Type{T}, number::Int, P::Int)::Nothing where {T}
    systems = [smallSystem(T, P) for _ in 1:number]
    b = randn(Xoshiro(11), T, P)
    one_(K) = bunchkaufman(Hermitian(K), true; check = false) \ b
    inTurn = least(() -> foreach(one_, systems))
    function spawned()
        @sync for run in Iterators.partition(systems,
                                             cld(number, Threads.nthreads()))
            Threads.@spawn foreach(one_, run)
        end
    end
    BLAS.set_num_threads(1)
    inTasks = least(spawned)
    BLAS.set_num_threads(4)
    there = [CuArray(K) for K in systems]
    batched = least(() -> CUDA.cuBLAS.getrf_batched(there, true); sync = true)
    @printf("  %-7s %5d systems of order %3d | one after another %9.3f ms | in %d tasks %9.3f ms | one batch on the device (LU) %9.3f ms\n",
            T, number, P, 1e3inTurn, Threads.nthreads(), 1e3inTasks,
            1e3batched)
    flush(stdout)
    return nothing
end

function small()::Nothing
    println("\n## small: a dense symmetric system of a part, factored")
    for P in (QUICK ? (128, 512) : (64, 128, 256, 512, 1024, 2048, 4096, 8192)),
        T in (Float64, Float32)
        smallLine(T, P)
        release()
    end
    println("\n## small: a chain's system, whole and by its band")
    for blocks in (QUICK ? (8, 16) : (8, 16, 32, 64))
        chainLine(blocks)
    end
    println("  the chain's pattern at larger orders")
    for P in (QUICK ? (1000,) : (1000, 4000, 16000, 64000))
        bandLine(P, 12)
    end
    println("\n## small: many parts' systems")
    for (number, P) in (QUICK ? ((64, 16),) :
                        ((256, 16), (2048, 16), (256, 64), (64, 256))),
        T in (Float64, Float32)
        batchLine(T, number, P)
        release()
    end
    return nothing
end

# =============================================================================
# setup: how it grows, and its products in twice the precision on a device
# =============================================================================

# a + b as it rounds, and what that leaves of it, exactly (the package's
# `_twoSum`).
@inline function twoSum(a::Float64, b::Float64)::Tuple{Float64, Float64}
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)
end

# One row of Y += M X for X in two words (`high`, `low`), as the package's
# `_addTwiceTimes!` sums it, operation for operation, in three words: the
# sum's first two and what every step rounded off them. Every product is a
# fused multiply-add with nothing added: a device's compiler may fuse a
# bare product with the sum after it, which an error-free transformation
# does not survive (developer notes §9).
@inline function rowInThreeWords(M, high, low, k::Integer)::NTuple{3, Float64}
    h = l = rest = 0.0
    @inbounds for j in eachindex(high)
        u, t, tₗ = M[k, j], high[j], low[j]
        q, qₗ = fma(u, t, 0.0), fma(u, tₗ, 0.0)
        h, e = twoSum(h, q)
        s, e₁ = twoSum(l, fma(u, t, -q))
        s, e₂ = twoSum(s, qₗ)
        l, e₃ = twoSum(s, e)
        rest += (e₁ + e₂) + (e₃ + fma(u, tₗ, -qₗ))
    end
    return (h, l, rest)
end

# M x for x in two words, row by row in one kernel: each row's three words.
function timesInThreeWords(M::AbstractMatrix{Float64}, high::AbstractVector,
                           low::AbstractVector)::AbstractVector
    rows = similar(M, NTuple{3, Float64}, size(M, 1))
    rows .= rowInThreeWords.(Ref(M), Ref(high), Ref(low), axes(M, 1))
    return rows
end

function threeWordsLine(n::Int, p::Int)::Nothing
    rng = Xoshiro(12)
    M = randn(rng, n, p)
    x = Quad.Double64.(randn(rng, p)) .+ 1e-17 .* randn(rng, p)
    high, low = [v.hi for v in x], [v.lo for v in x]
    Y = zeros(Quad.Double64, n, 1)
    host = least(() -> Quad._addTwiceTimes!(fill!(Y, 0), M, reshape(x, :, 1));
                 most = 3)
    reference = vec(copy(Y))
    generic = n * p <= 5 * 10^6 ?
              least(() -> M * x; most = 2) : NaN
    words(rows) = [Quad.Double64(h) + l + r for (h, l, r) in Array(rows)]
    onJL = words(timesInThreeWords(JLArray(M), JLArray(high), JLArray(low)))
    Md, highd, lowd = CuArray(M), CuArray(high), CuArray(low)
    onDevice = words(timesInThreeWords(Md, highd, lowd))
    device = least(() -> timesInThreeWords(Md, highd, lowd); sync = true)
    plain = least(() -> Md * highd; sync = true)
    @printf("  %8d × %-4d | the host's kernel %9.2f ms (%.2f ns an entry) | Double64 by loops %9.2f ms | the device, one kernel %8.3f ms (%.1f GB/s of M) | a plain product there %7.3f ms | as the host's to the bit: JLArray %s, CuArray %s (%d of %d rows differ)\n",
            n, p, 1e3host, 1e9host / (n * p), 1e3generic, 1e3device,
            8.0 * n * p / device / 1e9, 1e3plain, onJL == reference,
            onDevice == reference, count(onDevice .!= reference), n)
    flush(stdout)
    return nothing
end

# Where the seconds of a setup go, by the functions on a profile's samples:
# what a column has outside those before it, in twice the precision
# (`_covered`, `_few!`); a column joining the basis (`_joined`); and the
# rest, the first test in the working precision among it.
function setupLine(name::String, q::Quadratic)::Nothing
    formsSetup(q)
    seconds_ = @elapsed formsSetup(q)
    Profile.clear()
    Profile.init(; n = 10^7, delay = 0.002)
    Profile.@profile formsSetup(q)
    data, lineInfo = Profile.retrieve()
    counts = Dict(:twice => 0, :joined => 0, :rest => 0)
    first_ = 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        frames = reduce(vcat, [lineInfo[ip]
                               for ip in data[first_:i - Profile.nmeta - 2]];
                        init = Base.StackTraces.StackFrame[])
        asleep = data[i - Profile.META_OFFSET_SLEEPSTATE] == 2
        first_ = i + 1
        (asleep || !any(frame -> frame.func === :formsSetup, frames)) &&
            continue
        class = any(frame -> frame.func in (:_covered, :_few!), frames) ?
                :twice :
                any(frame -> frame.func === :_joined, frames) ? :joined :
                :rest
        counts[class] += 1
    end
    all_ = max(sum(values(counts)), 1)
    columns = sum(group -> size(group.U, 2), q.lowRank)
    covered = sum(part -> part.m, formsSetup(q).parts)
    @printf("  %-28s %8d rows %5d columns (%5d on the basis) | %9.3f s | in twice the precision %4.0f%%, a column joining %4.0f%%, the rest %4.0f%%\n",
            name, q.n, columns, covered, seconds_,
            100 * counts[:twice] / all_, 100 * counts[:joined] / all_,
            100 * counts[:rest] / all_)
    flush(stdout)
    return nothing
end

function setup_()::Nothing
    println("\n## setup: its seconds, and where a profile's samples fall")
    for rows in (QUICK ? (10^4,) : (10^4, 10^5, 10^6))
        setupLine("one block, 24 columns", timed(1, rows, 6))
    end
    for columns in (QUICK ? (48,) : (48, 96, 192, 384))
        setupLine("one block of 2·10⁴ rows", oneBlock(2 * 10^4, columns))
    end
    for blocks in (QUICK ? (8,) : (8, 16, 32, 64))
        setupLine("a chain of blocks of 200", inChain(blocks, 200))
    end
    for blocks in (QUICK ? (8,) : (8, 128, 512))
        setupLine("pairs of blocks of 200", inPairs(blocks, 200, 4))
    end
    println("\n## setup: a product in twice the precision, M x for x in ",
            "two words (what a column leaves outside the columns that ",
            "cover it)")
    for (n, p) in (QUICK ? ((10^5, 24),) :
                   ((10^5, 24), (10^6, 24), (10^7, 24), (10^6, 96),
                    (10^5, 960)))
        threeWordsLine(n, p)
        release()
    end
    return nothing
end

# =============================================================================
# beside: N programs at once
# =============================================================================

# N programs of one block each, a fan each with one worker: their points
# one after another and at once, a task each; and one program of N times
# the rows over N workers.
function besideLines(rows::Int, place::Symbol)::Nothing
    counts = filter(<=(Threads.nthreads()), [1, 2, 4, 8])
    there = PLACES[place]
    q = timed(1, rows, 6)
    setup = formsSetup(q)
    for N in counts
        fans = [fanOut(setup; to = there.to, synchronize = there.synchronize)
                for _ in 1:N]
        points = [loadPoint(fan, q) for fan in fans]
        foreach((fan, point) -> solvePoint!(fan, point; rounds = 1), fans,
                points)
        inTurn = least(() -> foreach(
            (fan, point) -> solvePoint!(fan, point; rounds = 1), fans,
            points))
        function spawned()
            @sync for (fan, point) in zip(fans, points)
                Threads.@spawn solvePoint!(fan, point; rounds = 1)
            end
        end
        atOnce = least(spawned)
        @printf("  %-7s %8d rows, %d programs | one after another %9.3f ms | at once %9.3f ms | points a second %8.1f and %8.1f (%.2f times)\n",
                place, rows, N, 1e3inTurn, 1e3atOnce, N / inTurn, N / atOnce,
                inTurn / atOnce)
        flush(stdout)
        fans = points = nothing
        release()
    end
    return nothing
end

function beside()::Nothing
    println("\n## beside: N programs of one block of 24 columns, each on ",
            "one worker, one after another and at once (a task each)")
    for rows in (QUICK ? (10^4,) : (10^4, 10^5, 10^6, 3 * 10^6))
        besideLines(rows, :device)
    end
    for rows in (QUICK ? (10^4,) : (10^4, 10^5, 10^6))
        besideLines(rows, :host)
    end
    return nothing
end

# =============================================================================
# counts: launches and transfers on JLArrays
# =============================================================================

# JLArrays' kernel launch and element copy with counters, as the
# playground's `experiments/gpuCounts.jl` instruments them (Quadratics'
# developer notes §9, "The GPU's cost model"): every kernel goes through
# `KI.launch`, every transfer through `unsafe_copy_elements!`.
const COUNTS = Dict{Symbol, Int}(:launch => 0, :d2h => 0, :h2d => 0,
                                 :d2d => 0)
function instrument!()::Nothing
    KI = JLArrays.JLKernels.KI
    @eval JLArrays.JLKernels function KI.launch(obj::KI.Kernel{JLBackend},
                                                groups::Dims{3},
                                                items::Dims{3}, args::Tuple;
                                                kwargs...)
        $(COUNTS)[:launch] += 1
        f = obj.kern.f
        GC.@preserve f args KI.launch(obj.kern.kernel, groups, items,
                                      map(jlconvert, args); kwargs...)
    end
    @eval JLArrays function unsafe_copy_elements!(dest, d_offset, source,
                                                  s_offset, amount)
        key = dest isa Array ? :d2h : source isa Array ? :h2d : :d2d
        $(COUNTS)[key] += 1
        T = eltype(dest)
        GC.@preserve dest source begin
            Base.unsafe_copyto!(convert(Ptr{UInt8}, pointer(dest, d_offset)),
                                convert(Ptr{UInt8},
                                        pointer(source, s_offset)),
                                amount * aligned_sizeof(T))
            if Base.isbitsunion(T)
                Base.unsafe_copyto!(typetagdata(dest, d_offset),
                                    typetagdata(source, s_offset), amount)
            end
        end
        return dest
    end
    return nothing
end

# The counts of the second call of f (the first compiles).
function counted(f)::NamedTuple
    Base.invokelatest(f)
    for key in keys(COUNTS)
        COUNTS[key] = 0
    end
    Base.invokelatest(f)
    return (; COUNTS...)
end

function countLines(name::String, q::Quadratic)::Nothing
    setup = formsSetup(q)
    qd = adapt(JLArray, q)
    ws = Quad.Workspace()
    lines = Pair{String, Any}[
        "the package's solve" => () -> Quad.solve(qd; workspace = ws),
        "the same, no status counts" =>
            () -> Quad.solve(qd; workspace = ws, method = Quad.DirectSolve(
                Float64; statusCounts = false))]
    for (label, rounds, options) in (("fanned out, no round", 0, (;)),
                                     ("fanned out, one round", 1, (;)),
                                     ("fanned out, two rounds", 2, (;)),
                                     ("the same, rows in 4 runs", 1,
                                      (; chunk = cld(q.n, 4))))
        fan = fanOut(setup; to = JLArray, options...)
        point = loadPoint(fan, q)
        push!(lines, label => () -> solvePoint!(fan, point; rounds))
    end
    println("  $name: $(q.n) rows, $(length(q.layout.sizes)) blocks, ",
            length(setup.parts), " parts")
    for (label, f) in lines
        c = counted(f)
        @printf("    %-30s launches %5d   to the host %4d   to the device %4d   on the device %4d\n",
                label, c.launch, c.d2h, c.h2d, c.d2d)
    end
    flush(stdout)
    return nothing
end

function counts()::Nothing
    println("\n## counts: kernel launches and transfers of a point on ",
            "JLArrays (they do not depend on the machine)")
    instrument!()
    JLArrays.allowscalar(false)
    countLines("one block", timed(1, 10^4, 6))
    countLines("pairs", inPairs(8, 200, 4))
    countLines("a chain", inChain(8, 200))
    return nothing
end

# =============================================================================

const RUN = Dict("kernels" => kernels, "point" => point,
                 "scaling" => scaling, "precision" => precision_,
                 "small" => small, "setup" => setup_, "beside" => beside,
                 "counts" => counts)

if abspath(PROGRAM_FILE) == @__FILE__
    sheet()
    for set in SETS
        haskey(RUN, set) || error("no set $set")
        RUN[set]()
    end
end
