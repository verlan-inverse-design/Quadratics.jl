# The merged solve's scaling, measured (README.md of this folder): what a
# solve takes and allocates as one size grows and the others stay, beside
# the bordered systems' whole path and their block path.
#
#     julia --project=ENV --threads=4 experimental/mergedScaling/measure.jl \
#         STUDY [SIZE...]
#
# from the repository's root, ENV an environment with Quadratics by this
# tree's path (and CUDA for `device`). STUDY is one of
#
#   blocks   K blocks of 16 rows with 2 columns each, nothing joining them;
#            SIZE: the numbers of blocks (64 128 256 512).
#   joined   the same with one more column over all the rows.
#   held     the same with one equality over all the rows.
#   tied     K blocks of m rows with r columns each under one equality over
#            all the rows, which nothing else joins: the merged solve as
#            it is (declined beyond the limits of `_heldApart`, the
#            bordered systems' after it), the bordered systems' whole
#            path, the merged solve of the same blocks without the
#            equality, which are its parts, and the merged solve with its
#            one factor (the limits lifted). SIZE: triples K m r (`TIED`
#            unless given).
#   rows     one block of n rows under 6 columns; SIZE: the rows
#            (1000 10000 100000 1000000).
#   counted  the same with one core of the other sign, small enough to
#            leave the quadratic definite: the status is then the count's
#            certificate, where `rows` has it by the parts alone.
#   raised   100 000 rows under 6 columns, s of them with an entry that is
#            not positive, which the merged solve raises; SIZE: the numbers
#            of such rows (0 30 100 300 1000 3000).
#   sides    m right-hand sides of one solve, at 21, 81 and 10 000 rows;
#            SIZE: the numbers of right-hand sides (1 8 40). ROUNDS in the
#            environment: the merged method's `refinementSteps` (1 unless
#            given; 0 for the solve at the point alone).
#   device   `rows` on a device beside the host (CuArrays where CUDA is in
#            the environment and works, else JLArrays).
#   dense    one block of n rows under k = n columns (SHARE=2 or 4 in the
#            environment: n/2 or n/4), with 1, 8 and 40 right-hand sides:
#            the merged solve with the dense point taken first and with the
#            factored point (`_DENSE_FIRST` set above every n and to zero),
#            beside the bordered systems' whole path; then the dense point
#            alone, its solves of the right-hand sides and its count's
#            certificate at zero (`_pointCounter`). SIZE: the rows
#            (12 16 24 32 48 64).
#   walled   one block of n rows under 2 columns, its least eigenvalue
#            10⁻⁸ above zero, with the wall's span named: the least
#            eigenvector and SPAN − 1 directions more (SPAN in the
#            environment; 1 unless given), with 1, 13 and 40 right-hand
#            sides: the merged solve beside the bordered systems' whole
#            path. SIZE: the rows (12 21 32 48 64 81).
#
# Each line is a call's seconds after the first (the least of TURNS calls,
# 3 unless the environment says otherwise, and of as many more as a
# twentieth of a second holds, for the solves of a few microseconds), what
# one call allocates, the status, whether the merged solve ran (`details`
# has `merged`) and the result's residual. One BLAS thread unless
# BLAS_THREADS says otherwise: a machine at work makes a threaded BLAS call
# wait. A timing is a measurement only with nothing else running beside it.
using Quadratics, LinearAlgebra, Random, Printf
const Quad = Quadratics
BLAS.set_num_threads(parse(Int, get(ENV, "BLAS_THREADS", "1")))
const TURNS = parse(Int, get(ENV, "TURNS", "3"))
const KEPT = get(ENV, "WORKSPACE", "true") == "true"
const ROUNDS = parse(Int, get(ENV, "ROUNDS", "1"))

# The paths compared: a name, and the solve of q (with the right-hand sides
# W, or nothing for q's own; `wall`: the wall's span that the solves name,
# or nothing). The plans are made outside the call: they are
# of the structure, and a caller keeps one. So is each path's workspace,
# kept from call to call as a loop of solves keeps one (WORKSPACE=false in
# the environment: a fresh one at each call, which a single solve has).
function paths(q::Quad.Quadratic{T}; wall = nothing
               )::Vector{Pair{String, Function}} where {T}
    merged = Quad.DirectSolve(T; merged = true, refinementSteps = ROUNDS)
    bordered = Quad.DirectSolve(T)
    function solved(method, plan)::Function
        kept = Quad.Workspace()
        return function (W)
            workspace = KEPT ? kept : Quad.Workspace()
            return W === nothing ?
                   Quad.solve(q; method, plan, workspace, wall) :
                   Quad.solve(q, W; method, plan, workspace, wall)
        end
    end
    whole = Quad.blockPlan(q; path = :whole)
    auto = Quad.blockPlan(q)
    return ["merged, no plan" => solved(merged, nothing),
            "merged, the package's plan" => solved(merged, auto),
            "bordered, whole path" => solved(bordered, whole),
            "bordered, the package's plan" => solved(bordered, auto)]
end

# One path's line: the least seconds of the calls after the first, what a
# call allocates, and what the result says.
function measured(solve::Function, W)::NamedTuple
    solve(W)
    best = @timed solve(W)
    spent, turns = best.time, 1
    while turns < TURNS || (spent < 0.05 && turns < 5000)
        run = @timed solve(W)
        spent, turns = spent + run.time, turns + 1
        run.time < best.time && (best = run)
    end
    result = best.value
    return (; seconds = best.time, mebibytes = best.bytes / 2^20,
            status = result.status,
            merged = haskey(result.details, :merged),
            residual = result.residual)
end

function report(label::String, q::Quad.Quadratic, W = nothing;
                only::Union{Nothing, Vector{String}} = nothing,
                wall = nothing)::Nothing
    for (name, solve) in paths(q; wall)
        only === nothing || name in only || continue
        m = measured(solve, W)
        @printf("%-34s %-30s %11.6f s %10.2f MiB  %-10s %-7s residual %.1e\n",
                label, name, m.seconds, m.mebibytes, m.status,
                m.merged ? "merged" : "other", m.residual)
        flush(stdout)
    end
    return nothing
end

# K blocks of `rows` rows, each with a positive diagonal and a group of r
# columns with a positive core; `joined` columns more over all the rows,
# `held` equalities over all the rows.
function blocksQuadratic(::Type{T}, K::Integer; rows::Integer = 16,
                         r::Integer = 2, joined::Integer = 0,
                         held::Integer = 0, seed::Integer = 1
                         )::Quad.Quadratic{T} where {T}
    rng = Xoshiro(seed)
    n = K * rows
    lowRank = Quad.LowRank[
        Quad.LowRank(T.(randn(rng, rows, r)), T.(randn(rng, r)),
                     Matrix{T}(I, r, r); support = [k]) for k in 1:K]
    joined > 0 && push!(lowRank, Quad.LowRank(
        T.(randn(rng, n, joined)), T.(randn(rng, joined)),
        Matrix{T}(I, joined, joined); support = collect(1:K)))
    held > 0 && push!(lowRank, Quad.Equalities(
        T.(randn(rng, n, held)), T.(randn(rng, held));
        support = collect(1:K)))
    return Quad.Quadratic{T}(n; b = T.(randn(rng, n)),
                             D = Diagonal(real(T).(1 .+ rand(rng, n))),
                             blockSizes = fill(rows, K), lowRank)
end

# One block of n rows under k columns with a positive core; `low` of the
# rows with an entry that is not positive; `signed`: the last column's core
# of the other sign, a quarter of what the diagonal's least entry holds
# against it.
function rowsQuadratic(::Type{T}, n::Integer; k::Integer = 6,
                       low::Integer = 0, signed::Bool = false,
                       seed::Integer = 1)::Quad.Quadratic{T} where {T}
    rng = Xoshiro(seed)
    d = real(T).(1 .+ rand(rng, n))
    d[randperm(rng, n)[1:low]] .= -real(T)(1) / 2
    U = T.(randn(rng, n, k))
    C = Matrix{T}(I, k, k)
    signed && (C[k, k] = -1 / (4 * sum(abs2, view(U, :, k))))
    return Quad.Quadratic{T}(n; b = T.(randn(rng, n)), D = Diagonal(d),
                             lowRank = Quad.LowRank(U, T.(randn(rng, k)), C))
end

# One block of n rows under k columns with a positive core, its diagonal
# moved so that the least eigenvalue is `gap`, and a wall's span of `span`
# columns: the least eigenvector and directions drawn beside it, made
# orthonormal.
function walledQuadratic(::Type{T}, n::Integer; k::Integer = 2,
                         gap::Real = 1e-8, span::Integer = 1,
                         seed::Integer = 1)::Tuple where {T}
    rng = Xoshiro(seed)
    d = 1 .+ rand(rng, n)
    U = randn(rng, n, k)
    least = eigen(Symmetric(Diagonal(d) + U * U'))
    d .-= least.values[1] - gap
    wall = Matrix(qr([least.vectors[:, 1] randn(rng, n, span - 1)]).Q)
    q = Quad.Quadratic{T}(n; b = T.(randn(rng, n)),
                          D = Diagonal(real(T).(d)),
                          lowRank = Quad.LowRank(T.(U), T.(randn(rng, k)),
                                                 Matrix{T}(I, k, k)))
    return q, T.(wall[:, 1:span])
end

sizes(default)::Vector{Int} =
    length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : collect(default)

function main()::Nothing
    study = isempty(ARGS) ? "blocks" : ARGS[1]
    T = Float64
    println(study, ": ", Threads.nthreads(), " Julia threads, ",
            BLAS.get_num_threads(), " of BLAS, the least of ", TURNS,
            " calls, ", KEPT ? "a kept workspace" : "fresh workspaces",
            ROUNDS == 1 ? "" : ", $ROUNDS rounds",
            "; load ", readchomp("/proc/loadavg"))
    if study in ("blocks", "joined", "held")
        for K in sizes((64, 128, 256, 512))
            q = blocksQuadratic(T, K; joined = study == "joined" ? 1 : 0,
                                held = study == "held" ? 1 : 0)
            report(@sprintf("%s: %d blocks, %d rows", study, K, q.n), q)
        end
    elseif study in ("rows", "counted")
        for n in sizes((1000, 10_000, 100_000, 1_000_000))
            report(@sprintf("%s: %d", study, n),
                   rowsQuadratic(T, n; signed = study == "counted");
                   only = study == "rows" ? nothing :
                          ["merged, no plan", "bordered, whole path"])
        end
    elseif study == "raised"
        for low in sizes((0, 30, 100, 300, 1000, 3000))
            report(@sprintf("raised: %d of 100000 rows", low),
                   rowsQuadratic(T, 100_000; low);
                   only = ["merged, no plan", "bordered, whole path"])
        end
    elseif study == "sides"
        for n in (21, 81, 10_000), m in sizes((1, 8, 40))
            q = rowsQuadratic(T, n; k = n <= 81 ? max(1, n ÷ 10) : 6)
            W = T.(randn(Xoshiro(2), n, m))
            report(@sprintf("sides: %d rows, %d sides", n, m), q, W;
                   only = ["merged, no plan", "bordered, whole path"])
        end
    elseif study == "walled"
        span = parse(Int, get(ENV, "SPAN", "1"))
        for n in sizes((12, 21, 32, 48, 64, 81)), m in (1, 13, 40)
            q, wall = walledQuadratic(T, n; span = min(span, n - 1))
            W = T.(randn(Xoshiro(2), n, m))
            report(@sprintf("walled: %d rows, span %d, %d sides", n,
                            size(wall, 2), m), q, W; wall,
                   only = ["merged, no plan", "bordered, whole path"])
        end
    elseif study == "tied"
        given = length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : Int[]
        shapes = isempty(given) ? TIED :
                 [Tuple(given[i:i+2]) for i in 1:3:length(given)]
        for (K, rows, r) in shapes
            tiedStudy(T, K, rows, r)
        end
    elseif study == "dense"
        share = parse(Int, get(ENV, "SHARE", "1"))
        for n in sizes((12, 16, 24, 32, 48, 64)), m in (1, 8, 40)
            denseStudy(rowsQuadratic(T, n; k = n ÷ share),
                       T.(randn(Xoshiro(2), n, m)))
        end
    elseif study == "device"
        # (Called as the latest methods have it: the device's package is
        # loaded while this runs, and a call under way would not see what
        # it defines, so that `adapt` left the quadratic on the host.)
        Base.invokelatest(deviceStudy, deviceArray(), T)
    else
        error("no such study: $study")
    end
    return nothing
end

# The shapes of `tied`, (K, m, r): a few large blocks, blocks of a middle
# size, and many small ones.
const TIED = [(2, 10_000, 6), (4, 10_000, 6), (8, 10_000, 6), (3, 2000, 4),
              (4, 1000, 6), (16, 256, 4), (8, 64, 4), (32, 16, 2),
              (64, 16, 2), (128, 16, 2), (256, 16, 2), (512, 16, 2)]

# K blocks of `rows` rows with r columns each under one equality over all
# the rows: the merged solve as it is, the bordered systems' whole path,
# the merged solve of the blocks without the equality, its parts, and
# last the merged solve with its one factor. (The one factor is measured
# with the limits of `_heldApart` lifted, by defining the constant again,
# which compiles again what reads it, as `denseStudy` sets its own; and
# last, since its calls allocate the most by far, and what is measured
# right after them waits on the collector.)
function tiedStudy(::Type{T}, K::Integer, rows::Integer,
                   r::Integer)::Nothing where {T}
    q = blocksQuadratic(T, K; rows, r, held = 1)
    label = @sprintf("tied: %d blocks of %d rows, %d columns", K, rows, r)
    method = Quad.DirectSolve(T; merged = true, refinementSteps = ROUNDS)
    limits = Quad._HELD_LIMITS
    function line(name::String, m::NamedTuple)::Nothing
        @printf("%-34s %-30s %11.6f s %10.2f MiB  %-10s %-7s residual %.1e\n",
                label, name, m.seconds, m.mebibytes, m.status,
                m.merged ? "merged" : "other", m.residual)
        flush(stdout)
        return nothing
    end
    solved(quadratic)::Function = let kept = Quad.Workspace()
        _ -> Quad.solve(quadratic; method, workspace = kept)
    end
    line("merged, as it is", measured(solved(q), nothing))
    report(label, q; only = ["bordered, whole path"])
    line("merged, the parts",
         measured(solved(blocksQuadratic(T, K; rows, r)), nothing))
    none = (; terms = typemax(Int), entries = typemax(Int))
    Core.eval(Quad, :(const _HELD_LIMITS = $none))
    line("merged, one factor",
         Base.invokelatest(measured, solved(q), nothing))
    Core.eval(Quad, :(const _HELD_LIMITS = $limits))
    return nothing
end

# The merged solve of q with the dense point first and with the factored
# point, the bordered systems' beside them, and the dense point's parts.
# (`_DENSE_FIRST` is set by defining the constant again, which compiles
# again what reads it. With fewer stored columns than rows the dense point
# is taken first by a method of `_storedColumns` for q's type that counts
# the rows, deleted after.)
function denseStudy(q::Quad.Quadratic{T}, W::Matrix{T})::Nothing where {T}
    label = @sprintf("dense: %d rows, %d columns, %d sides", q.n,
                     Quad._storedColumns(q), size(W, 2))
    fewer = Quad._storedColumns(q) < q.n
    for (name, first) in (("merged, dense first", typemax(Int)),
                          ("merged, factored", 0))
        Core.eval(Quad, :(const _DENSE_FIRST = $first))
        fewer && first > 0 &&
            Core.eval(Quad, :(_storedColumns(::$(typeof(q)))::Int = $(q.n)))
        fewer && first == 0 && Base.invokelatest(
            () -> Base.delete_method(which(Quad._storedColumns,
                                           (typeof(q),))))
        method = Quad.DirectSolve(T; merged = true)
        kept = Quad.Workspace()
        m = Base.invokelatest(measured,
                              _ -> Quad.solve(q, W; method,
                                              workspace = kept), W)
        factor = Base.invokelatest(
            () -> Quad.solve(q, W; method).details.merged.factor)
        @printf("%-34s %-30s %11.6f s %10.2f MiB  %-10s %-9s residual %.1e\n",
                label, name, m.seconds, m.mebibytes, m.status, factor,
                m.residual)
    end
    report(label, q, W; only = ["bordered, whole path"])
    for (name, part) in (
            ("the dense point", _ -> Quad._densePoint(q)),
            ("its solves", let point = Quad._densePoint(q)
                 _ -> Quad._pointSolve(point, q, W)
             end),
            ("its count at zero", let point = Quad._densePoint(q)
                 _ -> Quad._pointCounter(point, q)(0.0)
             end))
        part(nothing)
        best = @elapsed part(nothing)
        spent, turns = best, 1
        while turns < TURNS || (spent < 0.05 && turns < 5000)
            once = @elapsed part(nothing)
            spent, turns = spent + once, turns + 1
            best = min(best, once)
        end
        @printf("%-34s %-30s %11.6f s\n", label, name, best)
    end
    flush(stdout)
    return nothing
end

function deviceStudy(to::Type, ::Type{T})::Nothing where {T}
    for n in sizes((10_000, 100_000, 1_000_000))
        q = rowsQuadratic(T, n)
        report(@sprintf("device: %d rows, host", n), q;
               only = ["merged, no plan", "bordered, whole path"])
        moved = Quad.Adapt.adapt(to, q)
        moved.D.diag isa to || error("the quadratic is not on the device")
        report(@sprintf("device: %d rows, %s", n, nameof(to)), moved;
               only = ["merged, no plan", "bordered, whole path"])
    end
    return nothing
end

# The device's array type: CuArray where CUDA is in the environment and
# works, else JLArray.
function deviceArray()::Type
    try
        cuda = Base.require(Main, :CUDA)
        Base.invokelatest(cuda.functional) && return cuda.CuArray
    catch
    end
    return Base.require(Main, :JLArrays).JLArray
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
