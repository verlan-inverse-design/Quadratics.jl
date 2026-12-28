# Levers beside the fan-out (the plan's W28, §5.11; the README beside this
# file says what each shows): what a device charges for a crossing and for a
# launch, what many small parts cost one by one and in one batch, the Gram
# matrix by its upper triangle, columns that stay on the host and reach the
# device in panels, the setup of a quarter of the groups, and the parts'
# small systems in tasks. From the repository's root, from an environment
# with CUDA.jl, JLArrays, Adapt and Quadratics, one process alone on the
# machine:
#
#     julia --project=ENV --threads=T experimental/fanOut/measureLevers.jl \
#         SET... [--quick]
#
# with the sets
#
# - `crossing`: a copy to the device and back by its size, from pageable and
#   from page-locked host memory, and the fixed costs of a stage: a wait for
#   the device, a kernel on one entry, a sum read back, a small product;
# - `batched`: P units of the same shape, their Gram matrices and their
#   products with coefficients one unit after another (a launch each, as
#   the prototype's stages go) and as one array of three dimensions with
#   one batched product; the host's loop beside them, in turn and threaded;
# - `triangle`: the weighted Gram matrix whole, and its upper triangle by
#   blocks of columns;
# - `streamed`: the Gram matrix of columns that live on the host, a panel of
#   rows at a time through the device, against columns that live there;
# - `partial`: the setup of all groups against that of the first three
#   quarters, the rest lighter and so taken last: what remaking a quarter
#   costs when the others' part of the basis is kept;
# - `tasks`: a point of many parts with the parts' small systems one after
#   another and in tasks;
# - `spread`: the least, the median and the worst of thirty calls of a
#   point, by each way of solving it;
# - `cores`: the fast form's factorization of a cluster's core by its
#   order, in the working precision and in twice the precision;
# - `stages`: stage A on W of the host's threads at once, each on rows of
#   its own, for few columns and for many (run it with 16 threads);
# - `widened`: one step of a core's factorization in twice the precision
#   and the search for its pivot, on the host and on the device;
# - `hosted`: a point whose columns stay on the host and pass through the
#   device a panel at a time, in Float64 and with its Gram matrix in
#   Float32, beside the same point with its columns on the device;
# - `toggle`: a fan placed by a budget of the device's memory, from what
#   the setup says it needs: all of its columns on the device, a share of
#   them, or none, the next panel copied ahead or not;
# - `beyond`: a unit whose columns the device cannot hold, stage by stage,
#   with the host's own time beside it, and several points' Gram matrices
#   in one crossing;
# - `rounds`: the errors of x on hard quadratics by the Gram matrix's type
#   and the number of refinement rounds;
# - `cells`: a diagonal that is constant on cells of rows, whose Gram
#   matrix at a point is a sum of the cells' own, formed once;
# - `runs`: a point on the host with its rows in runs of several lengths.
# - `hostPanels`: the host's own stages for columns that it holds, by the
#   rows of a panel of the weighted columns: one that stays in a core's
#   cache against one that does not.
# - `shapes`: the device's product AᴴB by the columns of A and of B.
# - `shared`: a point with its rows shared between the device and the
#   host's own workers, by the share of the fan given to the device.
# - `scaled`: the host's strong and weak scaling of `measureFanOut.jl`
#   again, with every unit in pieces that stay in a core's cache (run it
#   with 16 threads).
# - `twice`: the setup's product in twice the precision as the package
#   forms it, and with its rows in pieces on one task and on all.
# - `wide`: what a refinement on the errors of the quadratic as given needs
#   over the rows, by kernels in place of BigFloat: the measurement Uᴴz in
#   two words, on the host's tasks and on the device; the errors by rows in
#   three words; and a round made of them on the roofline's L0, whose
#   offset cancels its measurement.
#
# `--quick` runs small sizes, to check the script. The times are the least
# of a few warm calls, a device's with the device synchronized.
include(joinpath(@__DIR__, "measureFanOut.jl"))

# =============================================================================
# crossing: what a copy and a launch cost
# =============================================================================

# The host array's memory page-locked for the device's copies, where the
# driver takes it (false where it does not).
function pageLocked!(a::Array)::Bool
    try
        CUDA.pin(a)
        return true
    catch
        return false
    end
end

function crossingLine(::Type{T}, bytes::Int)::Nothing where {T}
    entries = max(bytes ÷ sizeof(T), 1)
    host, back = rand(Xoshiro(1), T, entries), zeros(T, entries)
    locked, lockedBack = rand(Xoshiro(2), T, entries), zeros(T, entries)
    isLocked = pageLocked!(locked) && pageLocked!(lockedBack)
    there, other = CuArray(host), CUDA.zeros(T, entries)
    up = least(() -> copyto!(there, host); sync = true)
    down = least(() -> copyto!(back, there); sync = true)
    upLocked = isLocked ? least(() -> copyto!(there, locked); sync = true) :
               NaN
    downLocked = isLocked ?
                 least(() -> copyto!(lockedBack, there); sync = true) : NaN
    within = least(() -> copyto!(other, there); sync = true)
    size_ = sizeof(T) * entries
    rate(seconds_) = size_ / seconds_ / 1e9
    @printf("  %12d bytes | to the device %9.4f ms %6.2f GB/s, page-locked %9.4f ms %6.2f GB/s | to the host %9.4f ms %6.2f GB/s, page-locked %9.4f ms %6.2f GB/s | on the device %8.4f ms %7.1f GB/s\n",
            size_, 1e3up, rate(up), 1e3upLocked, rate(upLocked), 1e3down,
            rate(down), 1e3downLocked, rate(downLocked), 1e3within,
            rate(within))
    flush(stdout)
    return nothing
end

# The fixed costs of a stage on the device: nothing here grows with rows.
function fixedCosts(::Type{T})::Nothing where {T}
    one_, small = CUDA.ones(T, 1), CUDA.rand(T, 24, 24)
    out, hostSmall = similar(small), rand(T, 24, 24)
    lines = [
        "a wait for the device, nothing pending" => () -> CUDA.synchronize(),
        "a kernel on one entry, waited for" =>
            () -> CUDA.@sync(one_ .= one_ .+ one_),
        "a sum of one entry, read back" => () -> sum(one_),
        "a product of 24 × 24, waited for" =>
            () -> CUDA.@sync(Quad.multiply!(out, small', small)),
        "24 × 24 to the host (Array)" => () -> Array(small),
        "24 × 24 to the device (copyto!)" =>
            () -> CUDA.@sync(copyto!(out, hostSmall)),
        "a task spawned and fetched" => () -> fetch(Threads.@spawn nothing)]
    for (name, f) in lines
        times = seconds(f; most = 2000, budget = 1.0)
        @printf("  %-7s %-40s least %8.1f µs, median %8.1f µs, worst %9.1f µs\n",
                T, name, 1e6times.least, 1e6times.median, 1e6times.worst)
    end
    flush(stdout)
    return nothing
end

function crossing()::Nothing
    println("\n## crossing: a copy between host and device by its size ",
            "(Float64), and within the device")
    for power in (QUICK ? (3, 20, 26) : (3, 10, 16, 20, 24, 28, 31))
        crossingLine(Float64, 2^power)
        release()
    end
    println("\n## crossing: the fixed costs of a stage")
    fixedCosts(Float64)
    fixedCosts(Float32)
    return nothing
end

# =============================================================================
# batched: many small units, one by one and in one batch
# =============================================================================

# Stage A on unit p of arrays of units: the weighted columns with the
# right-hand side's beside them, and their product with the columns.
function gramOf!(p::Int, R, w, b, S, out)::Nothing
    m = size(R[p], 2)
    view(S[p], :, 1:m) .= R[p] .* w[p]
    view(S[p], :, m+1:m+1) .= b[p] .* w[p]
    Quad.multiply!(out[p], R[p]', S[p])
    return nothing
end

# The first half of stage B on unit p: t = Rγ and y = w(b − t).
function rowsOf!(p::Int, R, w, b, γ, t, y)::Nothing
    Quad.multiply!(t[p], R[p], γ[p])
    y[p] .= w[p] .* (b[p] .- t[p])
    return nothing
end

# The host's loops over the units, by one thread and threaded: the seconds
# of stage A and of the rows, and the units' Gram matrices.
function hostUnits(R::Vector, w::Vector, b::Vector, γ::Vector)::NamedTuple
    T, P = eltype(first(R)), length(R)
    rows, m = size(first(R))
    S = [zeros(T, rows, m + 1) for _ in 1:P]
    out = [zeros(T, m, m + 1) for _ in 1:P]
    t, y = [zeros(T, rows, 1) for _ in 1:P], [zeros(T, rows, 1) for _ in 1:P]
    function threadedGram()
        Threads.@threads for p in 1:P
            gramOf!(p, R, w, b, S, out)
        end
    end
    function threadedRows()
        Threads.@threads for p in 1:P
            rowsOf!(p, R, w, b, γ, t, y)
        end
    end
    return (; gram = least(() -> foreach(p -> gramOf!(p, R, w, b, S, out),
                                         1:P)),
            rows = least(() -> foreach(p -> rowsOf!(p, R, w, b, γ, t, y),
                                       1:P)),
            gramThreaded = least(threadedGram),
            rowsThreaded = least(threadedRows), out)
end

# The device unit by unit: stage A with every unit's result waited for and
# read before the next unit's, as the prototype's stages go (`each`), and
# with every result read after the last was asked for (`after`); the rows
# with every unit's coefficients sent and its pass waited for.
function deviceUnits(R::Vector, w::Vector, b::Vector, γ::Vector)::NamedTuple
    T, P = eltype(first(R)), length(R)
    rows, m = size(first(R))
    Rd, wd, bd = CuArray.(R), CuArray.(w), CuArray.(b)
    γd = [CUDA.zeros(T, m, 1) for _ in 1:P]
    Sd = [CUDA.zeros(T, rows, m + 1) for _ in 1:P]
    outd = [CUDA.zeros(T, m, m + 1) for _ in 1:P]
    td = [CUDA.zeros(T, rows, 1) for _ in 1:P]
    yd = [CUDA.zeros(T, rows, 1) for _ in 1:P]
    function eachRead()
        for p in 1:P
            gramOf!(p, Rd, wd, bd, Sd, outd)
            CUDA.synchronize()
            Array(outd[p])
        end
    end
    function readAfter()
        foreach(p -> gramOf!(p, Rd, wd, bd, Sd, outd), 1:P)
        CUDA.synchronize()
        foreach(p -> Array(outd[p]), 1:P)
    end
    function eachRows()
        for p in 1:P
            copyto!(γd[p], γ[p])
            rowsOf!(p, Rd, wd, bd, γd, td, yd)
            CUDA.synchronize()
        end
    end
    return (; each = least(eachRead), after = least(readAfter),
            rows = least(eachRows))
end

# The device in one batch: the units as slices of arrays of three
# dimensions, a broadcast and one batched product a stage, one read.
function deviceBatch(R3::Array{T, 3}, w3::Array{T, 3}, b3::Array{T, 3},
                     γ3::Array{T, 3})::NamedTuple where {T}
    rows, m, P = size(R3)
    R3d, w3d, b3d = CuArray(R3), CuArray(w3), CuArray(b3)
    S3d = CUDA.zeros(T, rows, m + 1, P)
    G3d = CUDA.zeros(T, m, m + 1, P)
    γ3d, t3d = CUDA.zeros(T, m, 1, P), CUDA.zeros(T, rows, 1, P)
    y3d = CUDA.zeros(T, rows, 1, P)
    function batchGram()
        view(S3d, :, 1:m, :) .= R3d .* w3d
        view(S3d, :, m+1:m+1, :) .= b3d .* w3d
        CUDA.cuBLAS.gemm_strided_batched!('C', 'N', one(T), R3d, S3d, zero(T),
                                          G3d)
        CUDA.synchronize()
        return Array(G3d)
    end
    function batchRows()
        copyto!(γ3d, γ3)
        CUDA.cuBLAS.gemm_strided_batched!('N', 'N', one(T), R3d, γ3d, zero(T),
                                          t3d)
        y3d .= w3d .* (b3d .- t3d)
        CUDA.synchronize()
        return nothing
    end
    return (; gram = least(batchGram), rows = least(batchRows),
            out = batchGram())
end

# P units of `rows` × m with their weights, right-hand sides and
# coefficients: stage A (the weighted columns, the Gram matrix with the
# right-hand side's column, read back) and stage B's first half (the
# coefficients sent, the product with them, and the pass), by each of the
# ways above.
function batchedLine(::Type{T}, P::Int, rows::Int, m::Int)::Nothing where {T}
    rng = Xoshiro(13)
    R3 = randn(rng, T, rows, m, P)
    w3 = rand(rng, T, rows, 1, P) .+ T(0.5)
    b3 = randn(rng, T, rows, 1, P)
    γ3 = randn(rng, T, m, 1, P)
    slices(A) = [A[:, :, p] for p in 1:P]
    R, w, b, γ = slices(R3), slices(w3), slices(b3), slices(γ3)
    host = hostUnits(R, w, b, γ)
    device = deviceUnits(R, w, b, γ)
    release()
    batch = deviceBatch(R3, w3, b3, γ3)
    # (The batch's Gram matrices are the loop's, to rounding.)
    apart = maximum(abs, batch.out .- stack(host.out)) /
            maximum(abs, first(host.out))
    @printf("  %-7s %5d units of %7d × %-3d | Gram: host %9.3f ms, threaded %9.3f | device, each read %9.3f, read after %9.3f, one batch %8.3f ms (%5.1f times; apart %.0e) | rows: host %9.3f, threaded %9.3f | device, each %9.3f, one batch %8.3f ms (%5.1f times)\n",
            T, P, rows, m, 1e3host.gram, 1e3host.gramThreaded, 1e3device.each,
            1e3device.after, 1e3batch.gram, device.each / batch.gram, apart,
            1e3host.rows, 1e3host.rowsThreaded, 1e3device.rows, 1e3batch.rows,
            device.rows / batch.rows)
    flush(stdout)
    return nothing
end

function batched()::Nothing
    println("\n## batched: P units of one shape, their stage A and the ",
            "first half of stage B; ", Threads.nthreads(), " threads on ",
            "the host's threaded loops")
    shapes = QUICK ? ((64, 400, 15),) :
             ((256, 400, 15), (4096, 400, 15), (256, 4000, 15),
              (2048, 400, 60), (64, 100_000, 24), (8, 1_000_000, 24))
    for (P, rows, m) in shapes, T in (Float64, Float32)
        try
            batchedLine(T, P, rows, m)
        catch err
            @printf("  %-7s %5d units of %6d × %-3d | none: %s\n", T, P, rows,
                    m, first(replace(sprint(showerror, err), '\n' => ' '),
                             160))
        end
        release()
    end
    return nothing
end

# =============================================================================
# triangle: the Gram matrix by its upper triangle
# =============================================================================

# Rᴴ(W R) whole, by one product, and its upper triangle by `pieces` blocks
# of columns, a product a pair of blocks: (pieces + 1) / (2 pieces) of the
# whole's flops, and each block of columns read `pieces` times.
function triangleLine(::Type{T}, n::Int, m::Int)::Nothing where {T}
    rng = Xoshiro(14)
    R = CuArray(randn(rng, T, n, m))
    S = R .* CuArray(rand(rng, T, n) .+ T(0.5))
    G = CUDA.zeros(T, m, m)
    whole = least(() -> mul!(G, R', S); sync = true)
    reference = Array(G)
    @printf("  %-7s %9d × %-5d | whole %9.3f ms |", T, n, m, 1e3whole)
    for pieces in (2, 4, 8)
        ranges = [(i - 1) * m ÷ pieces + 1:i * m ÷ pieces for i in 1:pieces]
        function upper()
            for (i, I) in enumerate(ranges), J in view(ranges, i:pieces)
                mul!(view(G, I, J), view(R, :, I)', view(S, :, J))
            end
        end
        fill!(G, 0)
        byBlocks = least(upper; sync = true)
        apart = maximum(abs, triu(Array(G)) .- triu(reference)) /
                maximum(abs, reference)
        @printf(" %d blocks %9.3f ms (%.2f times, flops %.2f; apart %.0e) |",
                pieces, 1e3byBlocks, whole / byBlocks,
                (pieces + 1) / 2pieces, apart)
    end
    println()
    flush(stdout)
    return nothing
end

function triangle()::Nothing
    println("\n## triangle: the weighted Gram matrix on the device, whole ",
            "and by the blocks of its upper triangle")
    entries = QUICK ? 2 * 10^6 : 24 * 10^7
    for m in (QUICK ? (64,) : (24, 64, 200, 600, 2000)), T in (Float64, Float32)
        triangleLine(T, entries ÷ m, m)
        release()
    end
    return nothing
end

# =============================================================================
# streamed: columns that live on the host
# =============================================================================

# The weighted Gram matrix of n × m columns that live on the host, rows by
# rows through the device: the host holds them by rows (m × n, so that a
# panel of rows is one run of memory, page-locked), a panel is copied,
# weighted and its product added. Against the same panels of columns that
# live on the device, and against the host's own product.
function streamedLine(::Type{T}, n::Int, m::Int, panel::Int)::Nothing where {T}
    rng = Xoshiro(15)
    byRows = randn(rng, T, m, n)
    weights = rand(rng, T, 1, n) .+ T(0.5)
    isLocked = pageLocked!(byRows) && pageLocked!(weights)
    Pd, wd = CUDA.zeros(T, m, panel), CUDA.zeros(T, 1, panel)
    Sd, G = CUDA.zeros(T, m, panel), CUDA.zeros(T, m, m)
    function streamed()
        fill!(G, 0)
        for first_ in 1:panel:n
            last_ = min(first_ + panel - 1, n)
            width = last_ - first_ + 1
            P_, w_, S_ = width == panel ? (Pd, wd, Sd) :
                         (view(Pd, :, 1:width), view(wd, :, 1:width),
                          view(Sd, :, 1:width))
            # (By offsets on the page-locked arrays themselves: a view of
            # a host array would be copied on the host first.)
            copyto!(Pd, 1, byRows, (first_ - 1) * m + 1, m * width)
            copyto!(wd, 1, weights, first_, width)
            S_ .= P_ .* w_
            mul!(G, P_, S_', true, true)
        end
        return nothing
    end
    crossing_ = least(streamed; sync = true)
    fromHost = Array(G)
    onHost = least(() -> mul!(zeros(T, m, m), byRows,
                              (byRows .* weights)'); most = 2)
    there, wThere = CuArray(byRows), CuArray(weights)
    function held()
        fill!(G, 0)
        for first_ in 1:panel:n
            last_ = min(first_ + panel - 1, n)
            P_ = view(there, :, first_:last_)
            S_ = last_ - first_ + 1 == panel ? Sd :
                 view(Sd, :, 1:last_ - first_ + 1)
            S_ .= P_ .* view(wThere, :, first_:last_)
            mul!(G, P_, S_', true, true)
        end
        return nothing
    end
    resident = least(held; sync = true)
    apart = maximum(abs, fromHost .- Array(G)) / maximum(abs, fromHost)
    bytes = sizeof(T) * n * m
    @printf("  %-7s %9d × %-4d panels of %7d rows | streamed from the host (%s) %9.2f ms, %6.2f GB/s of columns | held on the device %9.2f ms, %7.2f GB/s | the host's own product (OpenBLAS) %9.2f ms | apart %.0e\n",
            T, n, m, panel, isLocked ? "page-locked" : "pageable",
            1e3crossing_, bytes / crossing_ / 1e9, 1e3resident,
            bytes / resident / 1e9, 1e3onHost, apart)
    flush(stdout)
    return nothing
end

function streamed_()::Nothing
    println("\n## streamed: the Gram matrix of columns that live on the ",
            "host (page-locked), a panel of rows at a time")
    entries = QUICK ? 2 * 10^6 : 12 * 10^7
    for m in (QUICK ? (24,) : (8, 24, 64, 200, 600)), T in (Float64, Float32)
        n = entries ÷ m
        streamedLine(T, n, m, min(n, 2^23 ÷ m))
        release()
    end
    return nothing
end

# =============================================================================
# partial: the setup of a quarter of the groups
# =============================================================================

# The setup of all of a quadratic's families and of all but its last
# quarter, which are lighter than the others and so taken after them: the
# difference is what the last quarter adds to a basis that is kept.
function partialLine(name::String, q::Quadratic, sub::Quadratic)::Nothing
    formsSetup(sub)                                       # (compiled)
    all_ = minimum(@elapsed(formsSetup(q)) for _ in 1:2)
    first_ = minimum(@elapsed(formsSetup(sub)) for _ in 1:2)
    whole, part = formsSetup(q), formsSetup(sub)
    columns(setup) = sum(p -> p.m, setup.parts)
    given(x) = sum(group -> size(group.U, 2), x.lowRank)
    # (The first families' part of the basis is the same in both.)
    same = all(all(a.R[i][:, 1:size(b.R[i], 2)] == b.R[i]
                   for i in eachindex(b.R))
               for (a, b) in zip(whole.parts, part.parts))
    @printf("  %-48s %7d rows | all %4d columns (%4d on the basis) %8.3f s | the first %4d columns (%4d on the basis) %8.3f s | the last quarter %8.3f s, %5.1f%% of all | the first families' basis kept as it is: %s\n",
            name, q.n, given(q), columns(whole), all_, given(sub),
            columns(part), first_, all_ - first_,
            100 * (all_ - first_) / all_, same)
    flush(stdout)
    return nothing
end

# One block of `rows` rows: families of three columns of weight 10⁸, and a
# last quarter of weight 10⁶, in the directions of the first ones'
# (`dependent`) or random; and the same without that last quarter.
function quartered(rows::Int, families::Int,
                   dependent::Bool)::NTuple{2, Quadratic}
    rng = Xoshiro(16)
    keep = families - families ÷ 4
    made = [heavy(rng, randn(rng, rows, 3), 1e8, [1]) for _ in 1:keep]
    for k in 1:families ÷ 4
        push!(made, heavy(rng, dependent ? made[k][1] * randn(rng, 3, 3) :
                               randn(rng, rows, 3), 1e6, [1]))
    end
    return (quadratic(Xoshiro(17), [rows], made),
            quadratic(Xoshiro(17), [rows], made[1:keep]))
end

function partial_()::Nothing
    println("\n## partial: the setup with and without the last quarter of ",
            "the families")
    for families in (QUICK ? (16,) : (16, 32, 64))
        rows = QUICK ? 5000 : 20_000
        partialLine("one block, the last quarter random",
                    quartered(rows, families, false)...)
        partialLine("one block, the last quarter in the first's span",
                    quartered(rows, families, true)...)
    end
    return nothing
end

# =============================================================================
# tasks: the parts' small systems in tasks
# =============================================================================

# A point of q with the parts' small systems in turn and in tasks: its
# least seconds, and the stages of that call.
function tasksLine(name::String, q::Quadratic, place::Symbol)::Nothing
    setup = formsSetup(q)
    there = PLACES[place]
    fan = fanOut(setup; to = there.to, synchronize = there.synchronize)
    point = loadPoint(fan, q)
    function best(hostTasks)
        solvePoint!(fan, point; rounds = 1, hostTasks)
        times, result = Float64[], nothing
        start = time()
        while length(times) < 7 && time() - start < (QUICK ? 1.0 : 6.0)
            now = solvePoint!(fan, point; rounds = 1, hostTasks)
            (isempty(times) || now.seconds[:all] < minimum(times)) &&
                (result = now)
            push!(times, now.seconds[:all])
        end
        return minimum(times), result
    end
    inTurn, a = best(false)
    inTasks, b = best(true)
    hostOf(r) = r.seconds[:cores] + r.seconds[:system] + r.seconds[:solves]
    rowsOf_(r) = r.seconds[:gram] + r.seconds[:rows] + r.seconds[:correct]
    @printf("  %-34s %-6s %4d parts | in turn %9.3f ms: rows %8.3f, the host's small algebra %8.3f (cores %7.3f, system %7.3f, solves %7.3f) | in %d tasks %9.3f ms: rows %8.3f, the rest %8.3f | %.2f times\n",
            name, place, length(setup.parts), 1e3inTurn, 1e3rowsOf_(a),
            1e3hostOf(a), 1e3a.seconds[:cores], 1e3a.seconds[:system],
            1e3a.seconds[:solves], Threads.nthreads(), 1e3inTasks,
            1e3rowsOf_(b), 1e3 * (inTasks - rowsOf_(b)), inTurn / inTasks)
    flush(stdout)
    return nothing
end

function tasks_()::Nothing
    println("\n## tasks: the parts' small systems one after another and in ",
            "tasks (one round; the units stay one after another)")
    for blocks in (QUICK ? (16,) : (32, 128, 512, 2048)),
        place in (:host, :device)
        tasksLine("pairs of $blocks blocks of 200 rows",
                  inPairs(blocks, 200, 4), place)
        release()
    end
    return nothing
end

# =============================================================================
# stages: stage A on W threads at once
# =============================================================================

# Stage A (the weighted columns and their Gram matrix, by faer, one thread
# a worker) on W threads at once, each on arrays of its own of `rows` × m:
# the time of the slowest against one thread's alone. Workers that share
# nothing would take the same time whatever W; what the host's threads
# share is its memory's bandwidth (and its heat), which few columns ask
# much of (m / 8 flops a byte read) and many columns little.
function stagesLine(::Type{T}, rows::Int, m::Int)::Nothing where {T}
    counts = filter(<=(Threads.nthreads()), [1, 2, 4, 8, 16])
    most = maximum(counts)
    rng = Xoshiro(18)
    R = [randn(rng, T, rows, m) for _ in 1:most]
    w = [rand(rng, T, rows) .+ T(0.5) for _ in 1:most]
    S, G = [similar(r) for r in R], [zeros(T, m, m) for _ in 1:most]
    function stage(k)
        S[k] .= R[k] .* w[k]
        Quad.multiply!(G[k], R[k]', S[k])
        return nothing
    end
    @printf("  %-7s %8d × %-4d a worker (%5.1f MiB of columns, %5.1f flops a byte) |",
            T, rows, m, sizeof(T) * rows * m / 2^20, m / sizeof(T))
    alone = NaN
    for W in counts
        function together()
            @sync for k in 1:W
                Threads.@spawn stage(k)
            end
        end
        now = least(together)
        W == 1 && (alone = now)
        @printf(" %2d at once %9.3f ms (%.2f) |", W, 1e3now, alone / now)
    end
    println()
    flush(stdout)
    return nothing
end

function stages()::Nothing
    println("\n## stages: stage A on W of the host's threads at once, each ",
            "with rows of its own (in brackets: one worker's time over ",
            "this one, 1.00 where the workers share nothing)")
    shapes = QUICK ? ((20_000, 24), (2_000, 256)) :
             ((1_000_000, 24), (250_000, 96), (93_750, 256), (46_875, 512),
              (2_000, 24), (500, 96))
    for (rows, m) in shapes, T in (Float64, Float32)
        stagesLine(T, rows, m)
    end
    return nothing
end

# =============================================================================
# cores: a cluster's core factored, by its order
# =============================================================================

# The fast form's factorization of a cluster's core (`FastForms._factored!`:
# the largest pivot first, with the sizes of every entry's terms carried
# through) on a random Hermitian matrix of order m with a force, in the
# working precision and in twice the precision, which is where a cluster
# whose terms cancel is formed again; beside LAPACK's Bunch–Kaufman of the
# same matrix and a plain LU of it in twice the precision, for what the
# order alone costs.
function coresLine(m::Int)::Nothing
    rng = Xoshiro(17)
    A = randn(rng, m, m)
    W, F = (A + A') / 2, randn(rng, m)
    terms, termsF = abs.(W) .+ 1, abs.(F) .+ 1
    beside = ones(m)
    WE, FE = Quad.Double64.(W), Quad.Double64.(F)
    factored(W_, F_) = FastForms._factored!(copy(W_), copy(F_), copy(terms),
                                            copy(termsF), beside, 1.0)
    working = least(() -> factored(W, F))
    twice = least(() -> factored(WE, FE); most = 3)
    lapack = least(() -> bunchkaufman!(Hermitian(copy(W)), true;
                                       check = false))
    plain = least(() -> lu!(copy(WE)); most = 3)
    @printf("  order %4d | the fast form's factors: working precision %10.3f ms (%6.1f ns an m³), twice the precision %10.3f ms (%6.1f ns an m³) | LAPACK's Bunch–Kaufman %8.3f ms | a plain LU in twice the precision %10.3f ms (%5.1f ns an m³)\n",
            m, 1e3working, 1e9working / m^3, 1e3twice, 1e9twice / m^3,
            1e3lapack, 1e3plain, 1e9plain / m^3)
    flush(stdout)
    return nothing
end

function cores()::Nothing
    println("\n## cores: a cluster's core factored on the host, by its ",
            "order (", BLAS.get_num_threads(), " BLAS threads)")
    for m in (QUICK ? (24, 48) : (12, 24, 48, 96, 192, 384, 768))
        coresLine(m)
    end
    return nothing
end

# =============================================================================
# hosted: a point whose columns stay on the host
# =============================================================================

# One line: a fanned-out point by where its columns live and in which type
# its Gram matrix is formed: the stages of the least call, the rounds it
# took, the bytes of columns that crossed to the device and at what rate,
# and how far its x is from `reference`.
function hostedLine(name::String, setup, q; reference, rounds::Int = 6,
                    predict::Bool = false, place::Symbol = :device,
                    options...)::Nothing
    there = PLACES[place]
    fan = fanOut(setup; to = there.to, synchronize = there.synchronize,
                 options...)
    point = loadPoint(fan, q)
    solvePoint!(fan, point; rounds, predict)              # (compiled)
    best, result = Inf, nothing
    start = time()
    for _ in 1:7
        now = solvePoint!(fan, point; rounds, predict)
        now.seconds[:all] < best && ((best, result) = (now.seconds[:all], now))
        time() - start > (QUICK ? 1.0 : 6.0) && break
    end
    s, c = result.seconds, result.crossed
    over = s[:gram] + s[:rows] + s[:correct]
    apart = norm(vec(gather(fan, point)) .- vec(reference)) / norm(reference)
    @printf("  %-42s %10.3f ms | Gram %9.3f rows %9.3f correct %9.3f | host %8.3f | rounds %d | columns crossed %7.3f GB in %5d panels, %6.2f GB/s | apart %.1e, %s\n",
            name, 1e3best, 1e3s[:gram], 1e3s[:rows], 1e3s[:correct],
            1e3 * (best - over), result.rounds, c.streamed / 1e9, c.panels,
            c.streamed / over / 1e9, apart, result.status)
    flush(stdout)
    return nothing
end

# The lines of one quadratic: its columns on the device and on the host,
# its Gram matrix in Float64 and in Float32, with no round, one, and as
# many as it takes.
function hostedLines(name::String, q::Quadratic; panel::Int = 2^18)::Nothing
    setup = formsSetup(q)
    columns = sum(part -> sum(length, part.R), setup.parts)
    @printf("\n%s: %d rows, %d parts; the columns held %.2f GB\n", name, q.n,
            length(setup.parts), 8.0 * columns / 1e9)
    reference = solveFast(setup, q; estimate = false).x
    fromHost = (; streamed = true, lock = CUDA.pin, panel)
    workers = min(8, Threads.nthreads())
    lines = [
        ("on the device, no round", (; rounds = 0)),
        ("on the device, one round", (; rounds = 1)),
        ("on the device, rounds as needed", (;)),
        ("on the device, Gram in Float32", (; gram = Float32, predict = true)),
        ("from the host, no round", (; rounds = 0, fromHost...)),
        ("from the host, one round", (; rounds = 1, fromHost...)),
        ("from the host, Gram in Float32",
         (; gram = Float32, predict = true, fromHost...)),
        ("from the host, one round, panels of 2¹⁶",
         (; rounds = 1, fromHost..., panel = 2^16)),
        ("from the host, one round, panels of 2²⁰",
         (; rounds = 1, fromHost..., panel = 2^20)),
        ("the host's $workers workers, no round",
         (; rounds = 0, place = :host, workers,
          chunk = max(q.n ÷ (4 * workers), 1000))),
        ("the host's $workers workers, one round",
         (; rounds = 1, place = :host, workers,
          chunk = max(q.n ÷ (4 * workers), 1000)))]
    for (label, options) in lines
        try
            hostedLine(label, setup, q; reference, options...)
        catch err
            @printf("  %-42s none: %s\n", label,
                    first(replace(sprint(showerror, err), '\n' => ' '), 140))
        end
        release()
    end
    return nothing
end

function hosted()::Nothing
    println("\n## hosted: a point whose columns stay on the host and pass ",
            "through the device a panel of rows at a time (2¹⁸ unless a ",
            "line says otherwise), beside the same point with its columns ",
            "on the device; the vectors are on the device in both")
    if QUICK
        hostedLines("one block, 24 columns", timed(1, 10^5, 6); panel = 2^14)
        return nothing
    end
    for rows in (10^6, 10^7)
        hostedLines("one block, 24 columns", timed(1, rows, 6))
    end
    hostedLines("pairs of blocks of 10⁵ rows", inPairs(32, 10^5, 4))
    for columns in (96, 384)
        hostedLines("one block of 10⁵ rows, $columns columns",
                    oneBlock(10^5, columns); panel = 2^14)
    end
    return nothing
end

# =============================================================================
# toggle: where the columns live, by what the device has free
# =============================================================================

# What a fan of the setup asks of a device, and what the device has: the
# budget that the toggle would give `fanOut`.
function deviceBudget(; margin::Float64 = 0.9)::Float64
    release()
    return margin * CUDA.free_memory()
end

# One quadratic through the toggle: what its fan needs against what the
# device has free and what `fanOut` then does with that budget; and, as if
# the device were smaller, budgets that hold all of the vectors and a share
# of the columns, with the others streamed, the next panel copied ahead or
# not. Runs of `chunk` rows, panels of `panel`.
function toggleLines(name::String, q::Quadratic; chunk::Int, panel::Int,
                     gram::Type = Float64)::Nothing
    setup = formsSetup(q)
    reference = solveFast(setup, q; estimate = false).x
    needs(ahead) = FanOut.footprint(setup; chunk, panel, gram, ahead)
    need, has = needs(true), deviceBudget()
    @printf("\n%s: %d rows, %d parts, runs of %d rows, panels of %d, Gram in %s | the fan needs %.3f GB of vectors, %.3f GB of buffers and %.3f GB of columns; the device has %.1f GB to give\n",
            name, q.n, length(setup.parts), chunk, panel, gram,
            need.vectors / 1e9, need.buffers / 1e9, need.columns / 1e9,
            has / 1e9)
    hostWorkers = min(8, Threads.nthreads())
    function line(label, budget, ahead, rounds; overflow = :streamed)
        there = PLACES[:device]
        fan = fanOut(setup; to = there.to, synchronize = there.synchronize,
                     chunk, panel, lock = CUDA.pin, gram, budget, ahead,
                     overflow, hostWorkers)
        share = FanOut.residentShare(fan) - FanOut.hostShare(fan)
        point = loadPoint(fan, q)
        predict = gram !== Float64
        solvePoint!(fan, point; rounds, predict)
        best, result = Inf, nothing
        start = time()
        for _ in 1:7
            now = solvePoint!(fan, point; rounds, predict)
            now.seconds[:all] < best &&
                ((best, result) = (now.seconds[:all], now))
            time() - start > (QUICK ? 1.0 : 5.0) && break
        end
        s, c = result.seconds, result.crossed
        apart = norm(vec(gather(fan, point)) .- vec(reference)) /
                norm(reference)
        @printf("  %-34s %5.1f%% of the columns on the device, the others %-28s | %10.3f ms | Gram %9.3f rows %9.3f correct %9.3f | rounds %d | crossed %7.3f GB | apart %.1e\n",
                label, 100share,
                overflow === :host ? "the host's own ($hostWorkers workers)" :
                ahead ? "streamed, copied ahead" : "streamed",
                1e3best, 1e3s[:gram], 1e3s[:rows], 1e3s[:correct],
                result.rounds, c.streamed / 1e9, apart)
        flush(stdout)
        return nothing
    end
    rounds = gram === Float64 ? 0 : 6
    attempt(label, budget, ahead; options...) = try
        line(label, budget, ahead, rounds; options...)
    catch err
        @printf("  %-34s none: %s\n", label,
                first(replace(sprint(showerror, err), '\n' => ' '), 160))
    finally
        release()
    end
    attempt("what the device has free", has, true)
    for share in (1.0, 0.75, 0.5, 0.25, 0.0), ahead in (false, true)
        share == 1.0 && ahead && continue
        now = needs(ahead)
        attempt(@sprintf("a budget for %3.0f%% of the columns", 100share),
                now.vectors + now.buffers + share * now.columns + 1, ahead)
    end
    # The same shares with the units that do not fit left to the host.
    all_ = need.vectors + need.buffers + need.columns
    for share in (0.75, 0.5, 0.25, 0.0)
        attempt(@sprintf("a budget for %3.0f%% of the fan", 100share),
                share * all_ + 1, false; overflow = :host)
    end
    return nothing
end

function toggle()::Nothing
    println("\n## toggle: a fan placed by a budget of the device's memory: ",
            "the vectors and the buffers first, then as many runs' columns ",
            "as fit, the others page-locked on the host and streamed; no ",
            "round with the Gram matrix in Float64, rounds as needed with ",
            "it in Float32")
    if QUICK
        toggleLines("one block, 24 columns", timed(1, 10^5, 6);
                    chunk = 2^14, panel = 2^12)
        return nothing
    end
    q = timed(1, 10^7, 6)
    toggleLines("one block, 24 columns", q; chunk = 2^20, panel = 2^18)
    toggleLines("one block, 24 columns", q; chunk = 2^20, panel = 2^18,
                gram = Float32)
    q = nothing
    q = inPairs(32, 10^5, 4)
    toggleLines("pairs of blocks of 10⁵ rows", q; chunk = 2^17, panel = 2^17)
    q = oneBlock(10^5, 384)
    toggleLines("one block of 10⁵ rows, 384 columns", q; chunk = 2^14,
                panel = 2^14)
    toggleLines("one block of 10⁵ rows, 384 columns", q; chunk = 2^14,
                panel = 2^14, gram = Float32)
    return nothing
end

# =============================================================================
# shared: the rows shared between the device and the host's workers
# =============================================================================

# A fan whose units are the device's, whole, or the host's own, in pieces
# of `hostPanel` rows that stay in a core's cache, by the share of the fan
# that the device is given: all of it is the device alone, none the host
# alone, and between them both work at once on rows of their own.
function sharedLines(name::String, q::Quadratic; chunk::Int,
                     hostPanel::Int = 2^10,
                     gram::Type = Float64)::Nothing
    setup = formsSetup(q)
    reference = solveFast(setup, q; estimate = false).x
    need = sum(FanOut.footprint(setup; chunk, gram))
    # (One thread is left to the task that drives the device: a host
    # worker's stage does not yield, and with a worker on every thread the
    # device's launches wait behind one of them.)
    hostWorkers = max(1, min(8, Threads.nthreads() - 1))
    @printf("\n%s: %d rows, %d parts, runs of %d rows, the host's units on %d workers in pieces of %d rows, Gram in %s; the fan whole on the device needs %.3f GB\n",
            name, q.n, length(setup.parts), chunk, hostWorkers, hostPanel,
            gram, need / 1e9)
    rounds, predict = gram === Float64 ? (0, false) : (6, true)
    there = PLACES[:device]
    for share in (QUICK ? (1.0, 0.5, 0.0) :
                  (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0))
        fan = fanOut(setup; to = there.to, synchronize = there.synchronize,
                     chunk, gram, budget = share * need + 1,
                     overflow = :host, hostWorkers, hostPanel)
        onDevice = FanOut.residentShare(fan) - FanOut.hostShare(fan)
        point = loadPoint(fan, q)
        solvePoint!(fan, point; rounds, predict)
        times, result = Float64[], nothing
        start = time()
        while length(times) < 15
            now = solvePoint!(fan, point; rounds, predict)
            (isempty(times) || now.seconds[:all] < minimum(times)) &&
                (result = now)
            push!(times, now.seconds[:all])
            time() - start > (QUICK ? 1.0 : 5.0) && break
        end
        s_ = result.seconds
        apart = norm(vec(gather(fan, point)) .- vec(reference)) /
                norm(reference)
        @printf("  %5.1f%% of the columns on the device | least %9.3f ms, median %9.3f, worst %9.3f | Gram %9.3f rows %9.3f correct %9.3f | the host's small algebra %7.3f | rounds %d | apart %.1e\n",
                100onDevice, 1e3minimum(times), 1e3median(times),
                1e3maximum(times), 1e3s_[:gram], 1e3s_[:rows],
                1e3s_[:correct],
                1e3 * (s_[:cores] + s_[:system] + s_[:solves]),
                result.rounds, apart)
        flush(stdout)
        fan = point = nothing
        release()
    end
    return nothing
end

function shared()::Nothing
    println("\n## shared: a point with its rows shared between the device ",
            "(whole units) and the host's own workers (pieces that stay in ",
            "a core's cache), by the share of the fan given to the device; ",
            "no round with the Gram matrix in Float64, rounds as needed ",
            "with it in Float32")
    if QUICK
        sharedLines("one block, 24 columns", timed(1, 10^5, 6); chunk = 2^12)
        return nothing
    end
    q = timed(1, 10^7, 6)
    sharedLines("one block, 24 columns", q; chunk = 2^17)
    sharedLines("one block, 24 columns", q; chunk = 2^17, gram = Float32)
    q = nothing
    sharedLines("pairs of blocks of 10⁵ rows", inPairs(32, 10^5, 4);
                chunk = 2^17)
    sharedLines("one block of 10⁶ rows, 96 columns", oneBlock(10^6, 96);
                chunk = 2^14, hostPanel = 2^8)
    return nothing
end

# =============================================================================
# beyond: columns that the device cannot hold
# =============================================================================

# A setup of nothing, for a fan of units made by hand.
function noSetup(n::Int)::FastForms.FormsSetup
    TE = Quad._extendedType(Float64)
    return FastForms.FormsSetup{Float64, TE, Float64}(
        n, FastForms.Part{Float64}[], Int[], Int[], Matrix{TE}[],
        Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[])
end

# The host's own stage A and first half of stage B on panels of columns, a
# task a share of the panels (faer's products, one thread each).
function hostAlone(held::Vector, w::Vector, b::Vector, γ::Matrix)::NamedTuple
    m, panel = size(first(held), 2), size(first(held), 1)
    shares = collect(Iterators.partition(eachindex(held),
                                         cld(length(held),
                                             Threads.nthreads())))
    starts = cumsum([1; size.(held, 1)])
    G = [zeros(m, m) for _ in shares]
    S = [zeros(panel, m) for _ in shares]
    t, y = zeros(length(w), 1), zeros(length(w))
    function gramShare(k)
        fill!(G[k], 0)
        for i in shares[k]
            rows = starts[i]:starts[i+1]-1
            Sk = length(rows) == panel ? S[k] : view(S[k], 1:length(rows), :)
            Sk .= held[i] .* view(w, rows)
            Quad.multiply!(G[k], held[i]', Sk, true, true)
        end
    end
    function rowsShare(k)
        for i in shares[k]
            rows = starts[i]:starts[i+1]-1
            Quad.multiply!(view(t, rows, :), held[i], γ)
            view(y, rows) .= view(w, rows) .* (view(b, rows) .-
                                              view(t, rows, 1))
        end
    end
    together(f) = @sync for k in eachindex(shares)
        Threads.@spawn f(k)
    end
    return (; gram = minimum(@elapsed(together(gramShare)) for _ in 1:2),
            rows = minimum(@elapsed(together(rowsShare)) for _ in 1:2))
end

# The Gram matrices of J points in one crossing of the columns: each panel
# is sent once and weighted J times.
function gramsACrossing(held::Vector, place::Dict, S::AbstractMatrix,
                        W::AbstractMatrix, G::Vector)::Nothing
    first_ = 1
    for host in held
        rows = first_:first_ + size(host, 1) - 1
        P = first(place[length(rows)])
        copyto!(P, host)
        Sp = size(S, 1) == length(rows) ? S : view(S, 1:length(rows), :)
        for j in eachindex(G)
            Sp .= P .* view(W, rows, j)
            Quad.multiply!(G[j], P', Sp, true, first_ > 1)
        end
        first_ = last(rows) + 1
    end
    CUDA.synchronize()
    return nothing
end

# One unit of n rows and m columns that live on the host in panels,
# page-locked, more of them than the device holds: the three stages as the
# prototype asks them of the device, the host's own stage A and rows beside
# them, and the Gram matrices of several points in one crossing.
function beyondLine(n::Int, m::Int, panel::Int, gram::Type;
                    ahead::Bool = false)::Nothing
    T = Float64
    rng = Xoshiro(21)
    locked(a) = (pageLocked!(a); a)
    held = [locked(randn(rng, T, min(panel, n - first_ + 1), m))
            for first_ in 1:panel:n]
    heldg = gram === T ? held : [locked(gram.(panel_)) for panel_ in held]
    none = CuArray{T}(undef, 0, m)
    noneg = gram === T ? none : CuArray{gram}(undef, 0, m)
    unit = FanOut.Unit{typeof(none), typeof(noneg)}(
        1, 1, collect(1:n), collect(1:m), none, noneg, held, heldg,
        FanOut.Tally())
    fan = FanOut.Fan{T, Quad._extendedType(T), T}(
        noSetup(n), FanOut.Unit[unit], [[1]], [[1]], CuArray,
        CUDA.synchronize, panel, panel, ahead, gram)
    d, b = rand(rng, n) .+ 1, randn(rng, n, 1)
    at = FanOut.unitPoint(fan, unit, d, b)
    γ = randn(rng, m, 1) ./ m
    twice(f) = minimum(@elapsed(f()) for _ in 1:2)
    A = twice(() -> FanOut.gramStage!(fan, unit, at, 1))
    B = twice(() -> FanOut.rowsStage!(fan, unit, at, γ, true))
    C = twice(() -> FanOut.correctStage!(fan, unit, at, 1e-8 .* γ, false))
    onDevice = CUDA.used_memory() / 2^30
    bytes, bytesg = 8.0 * n * m, sizeof(gram) * 1.0 * n * m
    @printf("  %9d × %-4d (%5.1f GB of columns on the host, %4.1f GiB in use on the device), Gram in %-7s%s | stage A %7.3f s (%5.2f GB/s crossing) | stage B %7.3f s (%5.2f GB/s) | stage C %7.3f s (%5.2f GB/s) | a point with one round %7.3f s, with none %7.3f s\n",
            n, m, bytes / 1e9, onDevice, gram,
            ahead ? ", the next panel copied ahead" : "", A, bytesg / A / 1e9,
            B, bytes / B / 1e9, C, bytes / C / 1e9, A + B + C, A + B)
    flush(stdout)
    ahead && (at = nothing; release(); return nothing)
    # Several points' Gram matrices in one crossing.
    most = QUICK ? 2 : 4
    W = CUDA.rand(gram, n, most) .+ one(gram)
    S = similar(noneg, gram, panel, m)
    @printf("  %9s   %-4s several points' Gram matrices a crossing, in %-7s |",
            "", "", gram)
    for J in (most == 4 ? (1, 2, 4) : (1, 2))
        G = [similar(noneg, gram, m, m) for _ in 1:J]
        seconds_ = twice(() -> gramsACrossing(heldg, at.Pg, S, W, G))
        @printf(" %d points %7.3f s, %7.3f s a point |", J, seconds_,
                seconds_ / J)
    end
    println()
    flush(stdout)
    W = S = at = nothing
    release()
    alone = hostAlone(held, d .^ -1, vec(b), γ)
    @printf("  %9s   %-4s the host alone, %d threads (Float64) | stage A %7.3f s | the rows of stage B %7.3f s\n",
            "", "", Threads.nthreads(), alone.gram, alone.rows)
    flush(stdout)
    return nothing
end

function beyond()::Nothing
    println("\n## beyond: one unit whose columns do not fit on the device ",
            "(its vectors do), streamed from the host a panel at a time")
    # (The stages, compiled on a small unit first.)
    beyondCompile() = (beyondLine(2^17, 24, 2^15, Float64);
                       beyondLine(2^17, 24, 2^15, Float32);
                       beyondLine(2^17, 24, 2^15, Float64; ahead = true);
                       beyondLine(2^17, 24, 2^15, Float32; ahead = true))
    redirect_stdout(beyondCompile, devnull)
    shapes = QUICK ? ((2 * 10^6, 24, 2^16),) :
             ((120_000_000, 24, 2^20), (7_500_000, 384, 2^16))
    for (n, m, panel) in shapes, gram in (Float64, Float32),
        ahead in (false, true)
        try
            beyondLine(n, m, panel, gram; ahead)
        catch err
            @printf("  %9d × %-4d, Gram in %s | none: %s\n", n, m, gram,
                    first(replace(sprint(showerror, err), '\n' => ' '), 200))
        end
        release()
    end
    return nothing
end

# =============================================================================
# cells: a diagonal that is constant on cells of rows
# =============================================================================

# Where every family's diagonal is constant on cells of rows (multipliers
# by region), a point's weighted Gram matrix is a sum of the cells' own,
# G = Σ_c G_c / δ_c with G_c = R_cᴴR_c formed once, and h likewise from
# R_cᴴb_c: stage A then reads no row. Here n rows of m columns in K cells
# of equal runs of rows: the cells' Gram matrices in one batched product
# (the setup), then a point's G and h from them, on the host and on the
# device, against stage A over the rows as the prototype asks it of the
# device.
function cellsLine(n::Int, m::Int, K::Int)::Nothing
    T = Float64
    rng = Xoshiro(22)
    each = n ÷ K
    R, b = randn(rng, T, each * K, m), randn(rng, T, each * K)
    δ = rand(rng, T, K) .+ T(0.5)
    Rd, bd = CuArray(R), CuArray(b)
    # The setup: the columns by cells, and each cell's Rᴴ[R b].
    byCells = CuArray(permutedims(reshape([R b], each, K, m + 1), (1, 3, 2)))
    cellsOf = CUDA.zeros(T, m, m + 1, K)
    formed = least(() -> CUDA.cuBLAS.gemm_strided_batched!(
        'C', 'N', one(T), view(byCells, :, 1:m, :), byCells, zero(T),
        cellsOf); sync = true, most = 3)
    byCells = nothing
    release()
    flat = reshape(cellsOf, m * (m + 1), K)
    flatHost = Array(flat)
    ω, ωd = inv.(δ), CuArray(inv.(δ))
    onHost = least(() -> reshape(flatHost * ω, m, m + 1))
    onDevice = least(() -> Array(reshape(flat * ωd, m, m + 1)))
    fromCells = reshape(flatHost * ω, m, m + 1)
    # Stage A over the rows, as the prototype asks it of the device.
    wd = CuArray(repeat(ω; inner = each))
    Sd, out = CUDA.zeros(T, each * K, m + 1), CUDA.zeros(T, m, m + 1)
    function overRows()
        view(Sd, :, 1:m) .= Rd .* wd
        view(Sd, :, m+1:m+1) .= bd .* wd
        Quad.multiply!(out, Rd', Sd)
        CUDA.synchronize()
        return Array(out)
    end
    rows = least(overRows)
    reference = overRows()
    apart = maximum(abs, fromCells .- reference) / maximum(abs, reference)
    @printf("  %9d × %-3d in %7d cells of %7d rows | the cells' matrices: %7.1f MiB, formed in %8.2f ms | a point's G and h from them: host %8.3f ms, device %7.3f ms | stage A over the rows, device %8.3f ms | %7.0f and %6.0f times | apart %.0e\n",
            each * K, m, K, each, sizeof(flatHost) / 2^20, 1e3formed,
            1e3onHost, 1e3onDevice, 1e3rows, rows / onHost, rows / onDevice,
            apart)
    flush(stdout)
    return nothing
end

function cells()::Nothing
    println("\n## cells: a diagonal that is constant on K cells of rows; a ",
            "point's Gram matrix from the cells' own, against stage A over ",
            "the rows")
    shapes = QUICK ? ((10^5, 24, 100),) :
             ((10^7, 24, 10^2), (10^7, 24, 10^4), (10^7, 24, 10^5),
              (10^6, 96, 10^2), (10^6, 96, 10^3))
    for (n, m, K) in shapes
        cellsLine(n, m, K)
        release()
    end
    return nothing
end

# =============================================================================
# runs: the host's passes in runs of rows
# =============================================================================

# A point on the host with its rows in runs of `chunk`, on one worker and
# on eight: each run's vectors stay in the cache through the stage's
# passes.
function runs()::Nothing
    println("\n## runs: a point on the host with its rows in runs (one ",
            "round); 24 columns")
    for rows in (QUICK ? (10^5,) : (10^6, 10^7))
        q = timed(1, rows, 6)
        setup = formsSetup(q)
        reference = solveFast(setup, q; estimate = false, rounds = 1).x
        for workers in (1, min(8, Threads.nthreads())),
            chunk in (QUICK ? (rows, 2^13) :
                      (rows, 2^20, 2^18, 2^16, 2^14, 2^12))
            workers > 1 && chunk == rows && continue
            fanLine("$rows rows, $workers workers, runs of $chunk", setup, q;
                    reference, workers, chunk)
        end
    end
    return nothing
end

# =============================================================================
# hostPanels: the host's own stages by the rows of a panel
# =============================================================================

# Stage A and the rows of stage B on the host's threads, for n × m columns
# that the host holds, the weighted columns formed `rows` rows at a time. A
# panel that stays in a core's cache through the broadcast and the product
# is read from memory once; a larger one is read and written again for
# each. In the columns' own type, a task a thread, each on rows of its own.
function hostPanelLine(R::Matrix{T}, w::Vector{T}, b::Vector{T},
                       γ::Matrix{T}, rows::Int)::NamedTuple where {T}
    n, m = size(R)
    firsts = collect(1:rows:n)
    shares = collect(Iterators.partition(
        firsts, cld(length(firsts), Threads.nthreads())))
    G = [zeros(T, m, m + 1) for _ in shares]
    S = [zeros(T, rows, m + 1) for _ in shares]
    t, y = zeros(T, n, 1), zeros(T, n)
    function gramShare(k)
        fill!(G[k], 0)
        for first_ in shares[k]
            piece = first_:min(first_ + rows - 1, n)
            Sk = length(piece) == rows ? S[k] :
                 view(S[k], 1:length(piece), :)
            Rk, wk = view(R, piece, :), view(w, piece)
            view(Sk, :, 1:m) .= Rk .* wk
            view(Sk, :, m + 1) .= view(b, piece) .* wk
            Quad.multiply!(G[k], Rk', Sk, true, true)
        end
        return nothing
    end
    function rowsShare(k)
        for first_ in shares[k]
            piece = first_:min(first_ + rows - 1, n)
            Quad.multiply!(view(t, piece, :), view(R, piece, :), γ)
            view(y, piece) .= view(w, piece) .*
                              (view(b, piece) .- view(t, piece, 1))
        end
        return nothing
    end
    together(f) = @sync for k in eachindex(shares)
        Threads.@spawn f(k)
    end
    together(gramShare)
    together(rowsShare)
    return (; gram = minimum(@elapsed(together(gramShare)) for _ in 1:3),
            rows = minimum(@elapsed(together(rowsShare)) for _ in 1:3),
            G = sum(G))
end

function hostPanelLines(n::Int, m::Int)::Nothing
    rng = Xoshiro(22)
    R = randn(rng, n, m)
    w, b = inv.(rand(rng, n) .+ 1), randn(rng, n)
    γ = randn(rng, m, 1) ./ m
    sizes = QUICK ? (2^16, 2^20) :
            (2^15, 2^17, 2^19, 2^21, 2^23, 2^25, 2^27)
    for T in (Float64, Float32)
        Rt = T === Float64 ? R : T.(R)
        wt, bt, γt = T.(w), T.(b), T.(γ)
        @printf("\n  %d × %d in %s: %.2f GB of columns\n", n, m, T,
                sizeof(Rt) / 1e9)
        reference = nothing
        for bytes in sizes
            rows = max(bytes ÷ (sizeof(T) * m), 8)
            line = hostPanelLine(Rt, wt, bt, γt, rows)
            reference === nothing && (reference = line.G)
            @printf("    panels of %8d rows (%9.3f MB) | stage A %8.3f s: %6.2f GB/s of columns, %7.1f Gflop/s | the rows of stage B %8.3f s: %6.2f GB/s | its Gram matrix from the first line's %.1e\n",
                    rows, rows * m * sizeof(T) / 1e6, line.gram,
                    sizeof(Rt) / line.gram / 1e9,
                    2.0 * n * m * (m + 1) / line.gram / 1e9, line.rows,
                    sizeof(Rt) / line.rows / 1e9,
                    norm(line.G .- reference) / norm(reference))
            flush(stdout)
        end
    end
    return nothing
end

# The same through the prototype: a point on the host's workers, the
# units' rows in pieces of `panel` rows at every stage.
function hostPanelPoints(rows::Int)::Nothing
    q = timed(1, rows, 6)
    setup = formsSetup(q)
    reference = solveFast(setup, q; estimate = false).x
    workers = min(8, Threads.nthreads())
    chunk = max(q.n ÷ (4 * workers), 1000)
    @printf("\n  a point of one block, 24 columns, %d rows on the host's %d workers, in runs of %d rows\n",
            rows, workers, chunk)
    panels = QUICK ? (0, 2^10) : (0, 2^16, 2^14, 2^12, 2^10, 2^8)
    for panel in panels, rounds in (0, 1)
        hostedLine("pieces of $panel rows, $rounds round(s)", setup, q;
                   reference, rounds, place = :host, workers, chunk, panel)
    end
    for panel in (QUICK ? (2^10,) : (2^12, 2^10))
        hostedLine("pieces of $panel rows, Gram in Float32", setup, q;
                   reference, gram = Float32, predict = true, place = :host,
                   workers, chunk, panel)
    end
    return nothing
end

function hostPanels()::Nothing
    println("\n## hostPanels: stage A and the rows of stage B on the ",
            "host's ", Threads.nthreads(), " threads, for columns that the ",
            "host holds, by the size of a panel of the weighted columns")
    shapes = QUICK ? ((2 * 10^5, 24),) :
             ((48_000_000, 24), (12_000_000, 96), (3_000_000, 384))
    for (n, m) in shapes
        hostPanelLines(n, m)
        GC.gc()
    end
    for rows in (QUICK ? (10^5,) : (10^6, 10^7))
        hostPanelPoints(rows)
    end
    return nothing
end

# =============================================================================
# shapes: the device's product AᴴB by the columns of its two operands
# =============================================================================

# The rate of AᴴB on the device for A of `rows` rows and a columns and B of
# b columns, b by b: cuBLAS chooses its kernel by the shape, and in Float64
# a square result of a few hundred columns can cost twice a result with one
# column more.
function shapeLine(::Type{T}, rows::Int, a::Int)::Nothing where {T}
    A = CUDA.randn(T, rows, a)
    @printf("  %-7s a = %4d |", T, a)
    for b in (a - 1, a, a + 1, a + 8, 2a)
        B, C = CUDA.randn(T, rows, b), CUDA.zeros(T, a, b)
        t = least(() -> Quad.multiply!(C, A', B, true, true); sync = true,
                  most = 20, budget = QUICK ? 0.2 : 1.0)
        @printf(" b = %4d: %8.3f ms, %8.1f Gflop/s |", b, 1e3t,
                2.0 * rows * a * b / t / 1e9)
    end
    println()
    flush(stdout)
    return nothing
end

function shapes()::Nothing
    println("\n## shapes: the product AᴴB on the device, A of 2¹⁶ rows and ",
            "a columns, B of b: its time and rate by the two")
    for T in (Float64, Float32),
        a in (QUICK ? (24, 384) :
              (24, 48, 64, 96, 128, 192, 200, 256, 383, 384, 385, 512, 600,
               768, 1024))
        shapeLine(T, 2^16, a)
        release()
    end
    return nothing
end

# =============================================================================
# scaled: the host's strong and weak scaling again, in pieces
# =============================================================================

# `measureFanOut.jl`'s scaling on the host's threads, with every unit
# taken in pieces of 2¹⁰ rows, which stay in a core's cache, where that
# set took its units whole: what is left of the host's scaling once each
# stage reads its columns from memory once.
function scaled()::Nothing
    counts = filter(<=(Threads.nthreads()), [1, 2, 4, 8, 16])
    pieces = 2^10
    println("\n## scaled, strong: one block of 24 columns over W workers ",
            "of the host (a thread each, faer's products), its rows in W ",
            "runs, each taken in pieces of $pieces rows")
    for rows in (QUICK ? (10^5,) : (10^6, 10^7))
        q = timed(1, rows, 6)
        setup = formsSetup(q)
        reference = solveFast(setup, q; estimate = false, rounds = 1).x
        for rounds in (0, 1)
            first_ = nothing
            for workers in counts
                now = fanLine("$rows rows, $workers workers, $rounds round(s)",
                              setup, q; reference, rounds, workers,
                              chunk = cld(rows, workers), panel = pieces)
                first_ === nothing && (first_ = now)
                @printf("  %-30s speed-up %.2f; the rows' stages %.2f; the host's share %.1f%%\n",
                        "", first_.seconds / now.seconds,
                        first_.rows / now.rows, 100 * now.host / now.seconds)
            end
        end
    end
    println("\n## scaled, weak: W workers of the host, each with a run of ",
            "rows of its own, in pieces of $pieces rows")
    for each in (QUICK ? (10^5,) : (10^6,))
        first_ = Dict{Int, Any}()
        for workers in counts
            q = timed(1, each * workers, 6)
            setup = formsSetup(q)
            for rounds in (0, 1)
                now = fanLine("$workers × $each rows, $rounds round(s)",
                              setup, q; rounds, workers, chunk = each,
                              panel = pieces)
                haskey(first_, rounds) || (first_[rounds] = now)
                @printf("  %-30s efficiency %.2f (the time of one worker's rows over this one)\n",
                        "", first_[rounds].seconds / now.seconds)
            end
        end
    end
    return nothing
end

# =============================================================================
# twice: the setup's product in twice the precision, rows first
# =============================================================================

# The package's `_addTwiceTimes!` on the rows `rows_` alone: its
# operations in its order for every sum, and only the order of the rows
# changed, which no sum sees.
function addTwiceOnRows!(high::Matrix{Float64}, low::Matrix{Float64},
                         rest::Matrix{Float64}, M::Matrix{Float64},
                         X::Matrix{Quad.Double64},
                         rows_::UnitRange{Int})::Nothing
    @inbounds for c in axes(X, 2), l in axes(X, 1)
        t, tₗ = X[l, c].hi, X[l, c].lo
        @simd ivdep for k in rows_
            u = M[k, l]
            q, qₗ = u * t, u * tₗ
            high[k, c], e = twoSum(high[k, c], q)
            s, e₁ = twoSum(low[k, c], fma(u, t, -q))
            s, e₂ = twoSum(s, qₗ)
            low[k, c], e₃ = twoSum(s, e)
            rest[k, c] += (e₁ + e₂) + (e₃ + fma(u, tₗ, -qₗ))
        end
    end
    return nothing
end

# Y += M X as the package forms it, a piece of `rows` rows at a time (all
# of a piece's columns before the next piece, so that its sums stay in a
# core's cache and M is read from memory once), on `tasks` tasks.
function addTwiceInPieces!(Y::Matrix{Quad.Double64}, M::Matrix{Float64},
                           X::Matrix{Quad.Double64}; rows::Int,
                           tasks::Int)::Matrix{Quad.Double64}
    high, low = [y.hi for y in Y], [y.lo for y in Y]
    rest = zeros(size(Y))
    firsts = collect(1:rows:size(M, 1))
    shares = Iterators.partition(firsts, cld(length(firsts), tasks))
    @sync for share in shares
        Threads.@spawn for first_ in share
            addTwiceOnRows!(high, low, rest, M, X,
                            first_:min(first_ + rows - 1, size(M, 1)))
        end
    end
    Y .= Quad.Double64.(high) .+ low .+ rest
    return Y
end

function twiceLine(n::Int, p::Int)::Nothing
    rng = Xoshiro(12)
    M = randn(rng, n, p)
    X = reshape(Quad.Double64.(randn(rng, p)) .+ 1e-17 .* randn(rng, p), :, 1)
    Y = zeros(Quad.Double64, n, 1)
    package = least(() -> Quad._addTwiceTimes!(fill!(Y, 0), M, X); most = 3)
    reference = copy(Y)
    @printf("  %9d × %-4d | the package's kernel %9.2f ms (%.2f ns an entry) |",
            n, p, 1e3package, 1e9package / (n * p))
    same = true
    for (rows, tasks) in ((n, 1), (2^12, 1), (2^10, 1),
                          (2^12, Threads.nthreads()),
                          (2^10, Threads.nthreads()))
        seconds_ = least(() -> addTwiceInPieces!(fill!(Y, 0), M, X; rows,
                                                 tasks); most = 5)
        same &= Y == reference
        @printf(" %s, %d task(s) %8.2f ms |",
                rows == n ? "whole" : "pieces of $rows rows", tasks,
                1e3seconds_)
    end
    high, low = [x.hi for x in vec(X)], [x.lo for x in vec(X)]
    Md, highd, lowd = CuArray(M), CuArray(high), CuArray(low)
    device = least(() -> timesInThreeWords(Md, highd, lowd); sync = true)
    @printf(" the device's kernel %8.3f ms | the pieces' bits are the package's: %s\n",
            1e3device, same)
    flush(stdout)
    return nothing
end

function twice()::Nothing
    println("\n## twice: the setup's product in twice the precision, ",
            "Y += M X, as the package forms it (one thread, a column at a ",
            "time over all rows) and with the rows in pieces, on one task ",
            "and on ", Threads.nthreads())
    for (n, p) in (QUICK ? ((10^5, 24),) :
                   ((10^5, 24), (10^6, 24), (10^7, 24), (10^6, 96),
                    (10^5, 960)))
        twiceLine(n, p)
        release()
    end
    return nothing
end

# =============================================================================
# rounds: what a point's accuracy asks of the columns
# =============================================================================

# The errors of x on `number` hard quadratics (measureFanOut.jl's
# `hardRows`) against their exact solutions, by the type of the Gram matrix
# and the number of rounds: every round is one more pass over the columns
# in the working precision, and for columns on the host one more crossing.
function roundsErrors(number::Int, decades::Int)::Nothing
    ways = [("Gram in Float64, no round", (;), 0, false),
            ("Gram in Float64, one round", (;), 1, false),
            ("Gram in Float64, two rounds", (;), 2, false),
            ("Gram in Float64, six at most", (;), 6, false),
            ("Gram in Float32, no round", (; gram = Float32), 0, false),
            ("Gram in Float32, one round", (; gram = Float32), 1, false),
            ("Gram in Float32, two rounds", (; gram = Float32), 2, false),
            ("Gram in Float32, three rounds", (; gram = Float32), 3, false),
            ("Gram in Float32, six at most", (; gram = Float32), 6, false),
            ("Gram in Float32, the last predicted", (; gram = Float32), 6,
             true)]
    errors = [Float64[] for _ in ways]
    marked = [Bool[] for _ in ways]
    took = [Int[] for _ in ways]
    refused = 0
    for seed in 1:number
        q = hardRows(Xoshiro(seed), decades)
        x = exactByStructure(q)
        setup = formsSetup(q)
        results = try
            map(ways) do (_, options, rounds, predict)
                fan = fanOut(setup; options...)
                point = loadPoint(fan, q)
                r = solvePoint!(fan, point; rounds, predict)
                (vec(gather(fan, point)), r)
            end
        catch err
            err isa ArgumentError || rethrow()
            refused += 1
            continue
        end
        for (k, (y, r)) in enumerate(results)
            push!(errors[k], all(isfinite, y) ?
                             Float64(norm(big.(y) .- x) / norm(x)) : Inf)
            push!(marked[k], !(r.status in (:converged, :notConcave)))
            push!(took[k], r.rounds)
        end
    end
    marks = (1e-3, 1e-6, 1e-10, 1e-13)
    println("  ", length(errors[1]), " quadratics (", refused, " more that ",
            "the prototype refuses), weights over $decades orders; without ",
            "a mark and off by more than ", join(marks, " | "), "; marked; ",
            "the median error in ε; the worst without a mark; the rounds ",
            "made, median and most")
    for (k, (label, _, _, _)) in enumerate(ways)
        e, m = errors[k], marked[k]
        unmarked = [e[i] for i in eachindex(e) if !m[i]]
        @printf("    %-38s %s ; %4d ; %10.2f ; %.1e ; %d, %d\n", label,
                join([@sprintf("%4d", count(>(t), unmarked)) for t in marks],
                     " | "), count(m), median(e) / eps(),
                maximum(unmarked; init = 0.0), round(Int, median(took[k])),
                maximum(took[k]; init = 0))
    end
    flush(stdout)
    return nothing
end

function rounds_()::Nothing
    println("\n## rounds: the errors of x where families depend on each ",
            "other and cancel, by the Gram matrix's type and the rounds")
    roundsErrors(QUICK ? 20 : 300, 18)
    return nothing
end

# =============================================================================
# widened: a core's elimination step in two words, on the host and on a device
# =============================================================================

# a × b for a and b in two words, to two words: the first words' product
# and what it rounds off, with the cross terms. Every product is a fused
# multiply-add with nothing added (developer notes §9: a device's compiler
# may fuse a bare product with the sum after it).
@inline function timesInTwoWords(a::NTuple{2, Float64},
                                 b::NTuple{2, Float64})::NTuple{2, Float64}
    p = fma(a[1], b[1], 0.0)
    e = fma(a[1], b[1], -p) + (fma(a[1], b[2], 0.0) + fma(a[2], b[1], 0.0))
    s = p + e
    return (s, e - (s - p))
end

# w − x y in two words: one entry of a core's elimination by a pivot.
@inline function lessProduct(w::NTuple{2, Float64}, x::NTuple{2, Float64},
                             y::NTuple{2, Float64})::NTuple{2, Float64}
    p = timesInTwoWords(x, y)
    s, e = twoSum(w[1], -p[1])
    e += w[2] - p[2]
    t = s + e
    return (t, e - (t - s))
end

# One step of a core's factorization at order m, W ← W − (lλ)lᴴ in twice
# the precision, and the search for the next pivot (the largest entry):
# as the fast form writes them on the host (`_factored!`, `_pivot`), as a
# broadcast of the two words on the host, and as the same broadcast on the
# device, with the search as a reduction there.
function widenedLine(m::Int)::Nothing
    rng = Xoshiro(19)
    TE = Quad.Double64
    A = randn(rng, m, m)
    W = TE.((A + A') / 2) .+ 1e-17 .* TE.(randn(rng, m, m))
    l = TE.(randn(rng, m, 1)) .+ 1e-17 .* TE.(randn(rng, m, 1))
    λ = [TE(1.5)]
    words(X) = [(Float64(x.hi), Float64(x.lo)) for x in X]
    asWritten = least(() -> (copy(W) .-= l .* transpose(λ) * l'); most = 3)
    search = least(() -> FamilyForms._pivot(W, collect(1:m)); most = 3)
    Ww, column, row = words(W), words(l .* λ[1]), words(permutedims(l))
    out = similar(Ww)
    inWords = least(() -> (out .= lessProduct.(Ww, column, row)))
    onHost = copy(out)
    Wd, columnd, rowd = CuArray(Ww), CuArray(column), CuArray(row)
    outd = similar(Wd)
    onDevice = least(() -> (outd .= lessProduct.(Wd, columnd, rowd));
                     sync = true)
    first_ = CuArray(first.(Ww))
    searchThere = least(() -> findmax(abs.(first_)))
    reference = W .- l .* transpose(λ) * l'
    apart = maximum(abs.(Float64.(reference .-
                                  [TE(a) + b for (a, b) in onHost]))) /
            Float64(maximum(abs.(reference)))
    @printf("  order %5d | a step as the fast form writes it %10.3f ms, its search for a pivot %9.3f ms | the step as a broadcast of two words: host %9.3f ms, device %8.3f ms (the device's bits are the host's: %s; apart from Double64's %.0e) | the search on the device %7.3f ms | m such steps and searches: %10.1f ms as written, %9.1f ms on the device\n",
            m, 1e3asWritten, 1e3search, 1e3inWords, 1e3onDevice,
            Array(outd) == onHost, apart, 1e3searchThere,
            1e3 * m * (asWritten + search), 1e3 * m * (onDevice + searchThere))
    flush(stdout)
    return nothing
end

function widened()::Nothing
    println("\n## widened: one step of a core's factorization in twice the ",
            "precision, and the search for its pivot, by the core's order")
    for m in (QUICK ? (48, 96) : (24, 96, 192, 384, 768, 1536))
        widenedLine(m)
        release()
    end
    return nothing
end

# =============================================================================
# spread: how much a point's time varies
# =============================================================================

# The least, the median and the worst of up to `most` warm calls of each
# way of solving q within `budget` seconds a way, in Float64 and, on the
# device, in Float32 too (on a setup of its own). Each way's arrays are
# made for it and let go after it.
function spreadLines(name::String, q::Quadratic; most::Int = 30,
                     budget::Float64 = QUICK ? 1.0 : 15.0)::Nothing
    setup = formsSetup(q)
    q32 = Quadratic{Float32}(q)
    setup32 = formsSetup(q32)
    function fanned(setup_, q_, place; options...)
        there = PLACES[place]
        fan = fanOut(setup_; to = there.to, synchronize = there.synchronize,
                     options...)
        point = loadPoint(fan, q_)
        return () -> solvePoint!(fan, point; rounds = 1)
    end
    function onDevice(q_)
        qd, wd = adapt(CuArray, q_), Quad.Workspace()
        return () -> CUDA.@sync(Quad.solve(qd; workspace = wd))
    end
    function onHost(q_)
        ws = Quad.Workspace()
        return () -> Quad.solve(q_; workspace = ws)
    end
    workers = min(8, Threads.nthreads())
    chunk = max(q.n ÷ (4 * workers), 1000)
    ways = Pair{String, Any}[
        "the package's solve, host" => () -> onHost(q),
        "solveFast, one round, no estimate" =>
            () -> (() -> solveFast(setup, q; estimate = false, rounds = 1)),
        "the package's solve, device" => () -> onDevice(q),
        "fanned out, host, 1 worker" => () -> fanned(setup, q, :host),
        "fanned out, host, $workers workers" =>
            () -> fanned(setup, q, :host; workers, chunk),
        "fanned out, device" => () -> fanned(setup, q, :device),
        "Float32: the package's solve, host" => () -> onHost(q32),
        "Float32: the package's solve, device" => () -> onDevice(q32),
        "Float32: fanned out, host, 1 worker" =>
            () -> fanned(setup32, q32, :host),
        "Float32: fanned out, device" => () -> fanned(setup32, q32, :device)]
    println("  $name: $(q.n) rows, $(length(setup.parts)) parts")
    for (way, make) in ways
        try
            f = make()
            times = seconds(f; most, budget)
            @printf("    %-38s least %10.3f ms, median %10.3f ms, worst %10.3f ms (worst over least %.2f)\n",
                    way, 1e3times.least, 1e3times.median, 1e3times.worst,
                    times.worst / times.least)
        catch err
            @printf("    %-38s none: %s\n", way,
                    first(replace(sprint(showerror, err), '\n' => ' '), 120))
        end
        flush(stdout)
        release()
    end
    # What `solveFast` does at every point over all of the columns' entries
    # on the host, and the prototype once, in `loadPoint`: the columns
    # brought to even lengths and held against the setup's.
    function checked()
        even = Quad._evenColumns(q)
        return all(setup.given[i] == even.lowRank[g].U
                   for (i, g) in enumerate(setup.groups))
    end
    times = seconds(checked; most, budget = budget / 3)
    @printf("    %-38s least %10.3f ms, median %10.3f ms, worst %10.3f ms\n",
            "the columns checked on the host", 1e3times.least,
            1e3times.median, 1e3times.worst)
    flush(stdout)
    return nothing
end

function spread()::Nothing
    println("\n## spread: the least, the median and the worst of up to 30 ",
            "warm calls of a point (one round of refinement where it is ",
            "fanned out)")
    for rows in (QUICK ? (10^4,) : (10^4, 10^5, 10^6, 10^7))
        spreadLines("one block, 24 columns", timed(1, rows, 6))
    end
    QUICK || spreadLines("pairs of 512 blocks of 200 rows",
                         inPairs(512, 200, 4))
    QUICK || spreadLines("a chain of 64 blocks of 200 rows", inChain(64, 200))
    return nothing
end

# =============================================================================

# =============================================================================
# wide: the errors of a quadratic as given, by kernels in place of BigFloat
# =============================================================================

# u z as it rounds and what that leaves of it, exactly. (A fused
# multiply-add with nothing added for the product: a device's compiler may
# fuse a bare one with the sum after it.)
@inline function twoProduct(u::Float64, z::Float64)::NTuple{2, Float64}
    p = fma(u, z, 0.0)
    return (p, fma(u, z, -p))
end

# Two sums in two words added: the first words exactly, the second ones as
# they round.
@inline function addWords(a::NTuple{2, Float64},
                          b::NTuple{2, Float64})::NTuple{2, Float64}
    s, e = twoSum(a[1], b[1])
    return (s, (a[2] + b[2]) + e)
end

# Uᴴz in two words, one reduction over the rows a column, on any array:
# every product exactly, and every sum's rounding kept in the second word.
# The order of the sums is the array's own, so the second word is not the
# host's to the bit on a device; the sum is right to about twice the
# working precision on either.
function measuredInTwoWords(U::AbstractMatrix{Float64},
                            z::AbstractVector{Float64}
                            )::Vector{NTuple{2, Float64}}
    return [mapreduce(twoProduct, addWords, view(U, :, j), z;
                      init = (0.0, 0.0)) for j in axes(U, 2)]
end

# The same on the host, `rows` at a time on `tasks` tasks: a piece's sum in
# two words, term after term (Ogita, Rump and Oishi's Dot2), and the pieces'
# sums added in their order.
function measuredInPieces(U::Matrix{Float64}, z::Vector{Float64};
                          rows::Int = 4096,
                          tasks::Int = Threads.nthreads()
                          )::Vector{NTuple{2, Float64}}
    starts = collect(1:rows:size(U, 1))
    sums = Matrix{NTuple{2, Float64}}(undef, length(starts), size(U, 2))
    shares = Iterators.partition(eachindex(starts),
                                 cld(length(starts), tasks))
    @sync for share in shares
        Threads.@spawn for p in share
            range = starts[p]:min(starts[p] + rows - 1, size(U, 1))
            for j in axes(U, 2)
                s = c = 0.0
                @inbounds for i in range
                    q, e = twoProduct(U[i, j], z[i])
                    s, r = twoSum(s, q)
                    c += e + r
                end
                sums[p, j] = (s, c)
            end
        end
    end
    return [foldl(addWords, view(sums, :, j); init = (0.0, 0.0))
            for j in axes(U, 2)]
end

# (h, l, rest) − u (t + tₗ), by the steps of `rowInThreeWords`.
@inline function lessInThreeWords(h::Float64, l::Float64, rest::Float64,
                                  u::Float64, t::Float64,
                                  tₗ::Float64)::NTuple{3, Float64}
    v = -u
    q, qₗ = fma(v, t, 0.0), fma(v, tₗ, 0.0)
    h, e = twoSum(h, q)
    s, e₁ = twoSum(l, fma(v, t, -q))
    s, e₂ = twoSum(s, qₗ)
    l, e₃ = twoSum(s, e)
    return (h, l, rest + ((e₁ + e₂) + (e₃ + fma(v, tₗ, -qₗ))))
end

# One row of the errors of z for a quadratic as given, b − d z − Σⱼ R[k, j]
# f[j], with z and the coefficients f in two words: summed in three words
# and rounded once. (The first two words are brought apart before the last
# sum: where the terms cancel the second has grown to the first one's size,
# and their sum would round twice.)
@inline function errorRow(R, high, low, b, d, z, zLow, k::Integer)::Float64
    h, l, rest = lessInThreeWords(b[k], 0.0, 0.0, d[k], z[k], zLow[k])
    @inbounds for j in eachindex(high)
        h, l, rest = lessInThreeWords(h, l, rest, R[k, j], high[j], low[j])
    end
    h, l = twoSum(h, l)
    return h + (l + rest)
end
function errorsByRows!(e::AbstractVector{Float64}, R::AbstractMatrix,
                       high::AbstractVector, low::AbstractVector,
                       b::AbstractVector, d::AbstractVector,
                       z::AbstractVector, zLow::AbstractVector
                       )::AbstractVector
    e .= errorRow.(Ref(R), Ref(high), Ref(low), Ref(b), Ref(d), Ref(z),
                   Ref(zLow), axes(R, 1))
    return e
end

inBig(f, bits::Int = 256) = setprecision(f, BigFloat, bits)

# The measurement of n rows by m columns: the package's product, the two
# words on the host's tasks and on the device, each against BigFloat where
# that is made, in ε and in ε² of the sum of the terms' sizes.
function wideMeasureLine(n::Int, m::Int)::Nothing
    rng = Xoshiro(21)
    U, z = randn(rng, n, m), randn(rng, n)
    Ud, zd = CuArray(U), CuArray(z)
    plain = least(() -> Quad.multiply(U', reshape(z, :, 1)); most = 5)
    one = least(() -> measuredInPieces(U, z; tasks = 1); most = 3)
    all_ = least(() -> measuredInPieces(U, z); most = 5)
    devicePlain = least(() -> Ud' * zd; sync = true)
    device = least(() -> measuredInTwoWords(Ud, zd); sync = true)
    off = "not held against BigFloat at this size"
    if n * m <= 24 * 10^6
        exact = inBig() do
            [sum(big.(view(U, :, j)) .* big.(z)) for j in 1:m]
        end
        terms = [sum(abs.(view(U, :, j)) .* abs.(z)) for j in 1:m]
        worst(sums) = inBig() do
            maximum(Float64(abs(big(sums[j][1]) + big(sums[j][2]) -
                                exact[j]) / terms[j]) for j in 1:m)
        end
        product = vec(Quad.multiply(U', reshape(z, :, 1)))
        off = @sprintf("the package's product off by %.1f ε of its terms, the two words by %.1f ε² on the host, %.1f ε² on JLArray and %.1f ε² on the device",
                       worst([(v, 0.0) for v in product]) / eps(),
                       worst(measuredInPieces(U, z)) / eps()^2,
                       worst(measuredInTwoWords(JLArray(U), JLArray(z))) /
                       eps()^2,
                       worst(measuredInTwoWords(Ud, zd)) / eps()^2)
    end
    @printf("  %8d × %-3d | the package's product %8.2f ms | in two words: one task %8.2f ms (%.2f ns an entry), %d tasks %8.2f ms | the device: its product %7.3f ms, in two words %7.3f ms (%.3f ns an entry) | %s\n",
            n, m, 1e3plain, 1e3one, 1e9one / (n * m), Threads.nthreads(),
            1e3all_, 1e3devicePlain, 1e3device, 1e9device / (n * m), off)
    flush(stdout)
    return nothing
end

# The errors by rows for n rows of m columns: the kernel in three words on
# the host and on the device, the same rows in BigFloat on the host (on at
# most 10⁵ of them, by the row), and whether the kernel's are BigFloat's
# rounded.
function wideErrorsLine(n::Int, m::Int)::Nothing
    rng = Xoshiro(22)
    R, d = randn(rng, n, m), 0.5 .+ rand(rng, n)
    high = 1e8 .* randn(rng, m)
    low = eps() .* high .* randn(rng, m)
    z = randn(rng, n)
    zLow = eps() .* z .* randn(rng, n)
    b = d .* z .+ R * high                       # (so that the terms cancel)
    e = zeros(n)
    host = least(() -> errorsByRows!(e, R, high, low, b, d, z, zLow);
                 most = 3)
    onDevice = map(CuArray, (R, high, low, b, d, z, zLow))
    ed = CUDA.zeros(Float64, n)
    device = least(() -> errorsByRows!(ed, onDevice...); sync = true)
    few = 1:min(n, 10^5)
    exact, big_ = inBig() do
        seconds_ = @elapsed (rows = big.(b[few]) .-
            big.(d[few]) .* (big.(z[few]) .+ big.(zLow[few])) .-
            big.(R[few, :]) * (big.(high) .+ big.(low)))
        Float64.(rows), seconds_
    end
    same = count(e[few] .== exact)
    sameDevice = count(Array(ed)[few] .== exact)
    apart = maximum(abs.(e[few] .- exact) ./ eps.(abs.(exact)))
    onJL = Array(errorsByRows!(JLArray(zeros(n)),
                               map(JLArray, (R, high, low, b, d, z, zLow))...))
    @printf("  %8d × %-3d | the kernel on the host %9.2f ms (%.2f ns an entry) | on the device %8.3f ms (%.3f ns an entry) | BigFloat %.1f µs a row | of %d rows, BigFloat's rounded: %d on the host (the others off by %.0f last places at the most), %d on JLArray, %d on the device\n",
            n, m, 1e3host, 1e9host / (n * m), 1e3device,
            1e9device / (n * m), 1e6big_ / length(few), length(few), same,
            apart, count(onJL[few] .== exact), sameDevice)
    flush(stdout)
    return nothing
end

# The playground's L0 at n rows (its `experiments/instances.jl`, κ = 1): a
# diagonal of multipliers and the weights as one stiff column with their
# offset, which cancels the column's measurement of the solution.
function subsetSumL0(n::Int)::NamedTuple
    rng = Xoshiro(1)
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    λ = 0.5 .+ rand(rng, n)
    made(b, β) = Quad.weightedSum([1.0, 1.0],
        [Quad.Quadratic(n; lowRank = Quad.LowRank(s, β)),
         Quad.Quadratic(n; b, D = Diagonal(λ))])
    return (; s, v, λ, q = made(λ ./ 2, -v), made)
end

# The form's solve of q for a right-hand side without offsets, in two
# passes: `formSolve` of the refactoring's
# `experimental/familyForms/refinementLevels.jl` (at `102d901`), which its
# rounds correct by.
function formSolve(q::Quadratic)::Function
    method = Quad.DirectSolve()
    compressed = Quad._compress(Quad._solvedForm(q), method.coreTolerance)
    workspace = Quad.Workspace()
    system = Quad._borderedSystem(compressed, 0.0, method.smallDiagonal *
                                  compressed.dMax, workspace)
    return function (v::Vector{Float64})
        X = zeros(length(v), 1)
        Quad._borderedSolve!(X, compressed, system, reshape(copy(v), :, 1),
                             false, workspace; again = true)
        return vec(X)
    end
end

# A round of refinement on L0 from the package's plain solve on the host,
# whose measurement is lost from 2¹⁸ rows (the README's "Found on the way",
# 10). The errors of x are (b − Dx) − u(uᴴx − v). In their factored form
# they are the rows b − Dx, each a fused multiply-add, and the measurement
# uᴴx − v, which needs two words; the correction is then a plain solve of
# the same quadratic with those rows for its b and that measurement for its
# offset. Beside it, the rounds of `refinementLevels.jl`: the same errors
# multiplied out by rows in BigFloat, rounded, and corrected by the form's
# solve of them as a right-hand side, the solution kept in BigFloat.
function wideRoundLine(n::Int)::Nothing
    (; s, v, λ, q, made) = subsetSumL0(n)
    plain = Quad.DirectSolve(Float64; refinementSteps = 0)
    exact = inBig() do
        d, b, u = big.(λ), big.(q.b), big.(s)
        y = (b .+ u .* big(v)) ./ d
        y .- (u ./ d) .* (dot(u, y) / (1 + dot(u, u ./ d)))
    end
    off(x)::Float64 = inBig() do
        Float64(norm(big.(vec(Array(x))) .- exact) / norm(exact)) / eps()
    end
    x = vec(Array(Quad.solve(q; method = plain).x))
    U = reshape(s, :, 1)
    ζExact = inBig(() -> Float64(dot(big.(s), big.(x)) - big(v)))
    less(pair) = ((h, e) = twoSum(pair[1], -v); h + (e + pair[2]))
    product = only(Quad.multiply(U', reshape(x, :, 1))) - v
    hostTime = least(() -> measuredInPieces(U, x); most = 5)
    ζHost = less(only(measuredInPieces(U, x)))
    Ud, xd = CuArray(U), CuArray(x)
    deviceTime = least(() -> measuredInTwoWords(Ud, xd); sync = true)
    ζDevice = less(only(measuredInTwoWords(Ud, xd)))
    rows = fma.(.-λ, x, q.b)                     # b − Dx, rounded once
    function corrected(ζ::Float64)::Tuple{Float64, Float64}
        other = made(rows, ζ)
        Quad.solve(other; method = plain)
        seconds_ = @elapsed (d = Quad.solve(other; method = plain))
        return off(x .+ vec(Array(d.x))), seconds_
    end
    byHost, solveTime = corrected(ζHost)
    byDevice, _ = corrected(ζDevice)
    byProduct, _ = corrected(product)
    asRows = fromRight = "not run at this size"
    if n <= 10^6
        form = formSolve(q)
        function rounds(z::Vector{BigFloat})::String
            after = Float64[]
            for _ in 1:3
                r = inBig() do
                    Float64.(big.(q.b) .- big.(λ) .* z .-
                             big.(s) .* (dot(big.(s), z) - big(v)))
                end
                z = z .+ form(r)
                push!(after, off(Float64.(z)))
            end
            return join([@sprintf("%.3g", e) for e in after], ", ") * " ε"
        end
        asRows = rounds(big.(x))
        fromRight = rounds(big.(Float64.(exact)))
    end
    @printf("  %9d rows | the plain solve's error %7.1f ε | uᴴx − v: %.1f; by the package's product %.1f, in two words on the host %.1f (%.2f ms) and on the device %.1f (%.3f ms)\n",
            n, off(x), ζExact, product, ζHost, 1e3hostTime, ζDevice,
            1e3deviceTime)
    @printf("                 after one round, the errors in their factored form (a plain solve, %.1f ms): %.2f ε with the host's two words, %.2f ε with the device's, %.1f ε with the package's product | by rounds on the errors multiplied out by rows, after one, two and three: %s; the same rounds from the exact solution rounded (%.2f ε): %s\n",
            1e3solveTime, byHost, byDevice, byProduct, asRows,
            off(Float64.(exact)), fromRight)
    flush(stdout)
    return nothing
end

function wide()::Nothing
    println("\n## wide: the measurement Uᴴz in two words")
    for (n, m) in (QUICK ? ((10^5, 1), (10^5, 24)) :
                   ((10^6, 1), (10^7, 1), (10^6, 24), (10^7, 24),
                    (10^6, 96)))
        wideMeasureLine(n, m)
        release()
    end
    println("\n## wide: the errors by rows in three words")
    for (n, m) in (QUICK ? ((10^5, 24),) :
                   ((10^6, 1), (10^6, 24), (10^7, 24), (10^6, 96)))
        wideErrorsLine(n, m)
        release()
    end
    println("\n## wide: a round on the roofline's L0 from such errors")
    for n in (QUICK ? (300_000,) : (300_000, 1_000_000, 10_000_000))
        wideRoundLine(n)
        release()
    end
    return nothing
end


const LEVERS = Dict("crossing" => crossing, "batched" => batched,
                    "triangle" => triangle, "streamed" => streamed_,
                    "partial" => partial_, "tasks" => tasks_,
                    "spread" => spread, "cores" => cores,
                    "stages" => stages, "widened" => widened,
                    "hosted" => hosted, "beyond" => beyond,
                    "rounds" => rounds_, "cells" => cells,
                    "runs" => runs, "toggle" => toggle,
                    "hostPanels" => hostPanels, "shapes" => shapes,
                    "shared" => shared, "scaled" => scaled,
                    "twice" => twice, "wide" => wide)

if abspath(PROGRAM_FILE) == @__FILE__
    sheet()
    for set in SETS
        haskey(LEVERS, set) || error("no set $set")
        LEVERS[set]()
    end
end
