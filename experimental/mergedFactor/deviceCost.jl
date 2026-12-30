# What the merged solve costs on a device beside the package's solve there,
# and both beside the host's, in one process. From the repository's root,
# from an environment with CUDA.jl, JLArrays and Adapt beside Quadratics:
#
#     QUADRATICS_CUDA=true julia --project=ENV \
#         experimental/mergedFactor/deviceCost.jl sizes [n:F[:T[:once]] ...]
#     julia --project=ENV experimental/mergedFactor/deviceCost.jl counts
#
# `sizes`: `grown(F; n)` programs (T = Float32: `grownSingle`, the same
# rounded to it), made on the host and moved to the device: each solve
# fresh and at a point whose basis is held, with one round and without,
# the merged point's parts, and the device's memory that a solve takes.
# Times are the least of five calls after a first in ms, each ended by the
# device's synchronization; the host's are the least of two, at the BLAS
# threads the process has (the first line says which; `once`: one call of
# the host's two solves, for a size whose host times would take the hour). `counts`: the kernel launches
# and transfers of a solve on JLArrays, which do not depend on the machine
# (instrumented as experimental/fanOut/measureFanOut.jl does).
#
# The errors printed are against the host's merged solve with two rounds
# (to its own rounding, README: "rounds"), in units of ε‖x‖: a check that
# every path solves the same quadratic, not a study of accuracy.
include(joinpath(@__DIR__, "..", "columnFactor", "costFinal.jl"))
include(joinpath(@__DIR__, "mergedFactor.jl"))
using .MergedFactor: MergedFactor, mergedSolve
using Adapt, JLArrays
const MF = MergedFactor
const Quad = Quadratics
const ON_CUDA = get(ENV, "QUADRATICS_CUDA", "false") == "true"
ON_CUDA && @eval using CUDA

# Where the device's arrays live, how to wait for it, how to give back
# what a line no longer holds, and the bytes that live arrays take there
# (`used`) and that its pool keeps (`pooled`).
const PLACE = ON_CUDA ?
    (; name = "CuArray", to = q -> adapt(CuArray, q),
     settle = () -> CUDA.synchronize(),
     release = () -> (GC.gc(); CUDA.reclaim(); nothing),
     used = () -> Int(CUDA.used_memory()),
     pooled = () -> Int(CUDA.used_memory() + CUDA.cached_memory())) :
    (; name = "JLArray", to = q -> adapt(JLArray, q), settle = () -> nothing,
     release = () -> (GC.gc(); nothing), used = () -> 0, pooled = () -> 0)

# The device's memory that a call takes beyond what is held before it: the
# pool's growth over the call, from an empty pool (what the device had to
# give, an upper bound on the arrays alive at once), in bytes.
function taken(f::Function)::Int
    f()
    PLACE.release()
    before = PLACE.used()
    f()
    PLACE.settle()
    return PLACE.pooled() - before
end

# The bytes of a quadratic's arrays.
footprint(q::Quadratic)::Int =
    sum(sizeof, (q.b, q.D.diag)) +
    sum(g -> sizeof(g.U) + sizeof(g.β) + sizeof(g.C), q.lowRank)

# The least time of a few calls of f, in ms, each with the device settled.
function least(f::Function; reps::Integer = 3)::Float64
    PLACE.release()
    return best(() -> (f(); PLACE.settle()); reps)
end

# The package's solve at a point whose bases a caller holds (cost.jl's
# `packagePoint`), its solution where q's arrays are; `method`: the
# default, which takes the status' counts, or one without them (as a
# Lagrangian's slot makes its setup, `_slotSetup`).
function packagePoint(q::Quadratic{T}, bases::Tuple;
                      method = Quad._defaultSolveMethod(q)
                      )::AbstractVector{T} where {T}
    solved = Quad._solvedForm(q, bases)
    x = fill!(similar(MF.arraysOf(q), T, q.n), 0)
    Quad._solveEntry!(x, nothing, solved, nothing, method, Workspace(),
                      nothing, nothing, nothing; solved, given = q)
    return x
end
heldBases()::Tuple = (Dict{Int, Quad._HeldBasis}(),
                      Dict{Int, Quad._HeldBasis}())

# ‖x̂ − x‖/(ε‖x‖) in x's working precision.
function off(found::AbstractVector, x::Vector)::Float64
    T = real(eltype(x))
    return Float64(norm(Array(found) .- x) / norm(x)) / eps(T)
end

function sizeLine(n::Int, F::Int, ::Type{T}; seed::Int = 1,
                  reps::Integer = 5, hostToo::Bool = true)::Nothing where {T}
    q = (T === Float32 ? grownSingle(F; n) : grown(F; n))(Xoshiro(seed))
    x = mergedSolve(q; rounds = 2).x
    plain = DirectSolve(T; statusCounts = false)
    # The host, for the scale (`hostToo` false: one call of each solve).
    bases, held = heldBases(), MF.Held()
    packagePoint(q, bases)
    mergedSolve(q; held)
    once(f) = 1e3 * @elapsed f()
    host = hostToo ?
        (; solve = least(() -> solve(q); reps = 2),
         packagePoint = least(() -> packagePoint(q, bases); reps = 2),
         merged = least(() -> mergedSolve(q; count = false); reps = 2),
         mergedPoint = least(() -> mergedSolve(q; held, count = false);
                             reps = 2),
         round = least(() -> mergedSolve(q; count = false, rounds = 1);
                       reps = 2),
         pointRound = least(() -> mergedSolve(q; held, count = false,
                                              rounds = 1); reps = 2)) :
        (; solve = once(() -> solve(q)), packagePoint = NaN,
         merged = once(() -> mergedSolve(q; count = false)),
         mergedPoint = NaN, round = NaN, pointRound = NaN)
    errors = (; solve = off(solve(q).x, x), merged = off(mergedSolve(q).x, x))
    # The device.
    qd = PLACE.to(q)
    bases, held = heldBases(), MF.Held()
    packagePoint(qd, bases)
    found = mergedSolve(qd; held)
    form, one = MF.formOf(qd, held)
    setup = held.setup
    W, f = MF.coreOf(form, setup, T)
    d = MF.diagonalOver(qd)
    point = MF.pointFactor(setup, d, W, f)
    t = (; solve = least(() -> solve(qd); reps),
         noCount = least(() -> solve(qd; method = plain); reps),
         packageBasis = least(() -> Quad._solvedForm(qd); reps),
         packagePoint = least(() -> packagePoint(qd, bases); reps),
         pointPlain = least(() -> packagePoint(qd, bases; method = plain);
                            reps),
         merged = least(() -> mergedSolve(qd; count = false); reps),
         certified = least(() -> mergedSolve(qd; count = :certified); reps),
         mergedPoint = least(() -> mergedSolve(qd; held, count = false);
                             reps),
         round = least(() -> mergedSolve(qd; count = false, rounds = 1);
                       reps),
         pointRound = least(() -> mergedSolve(qd; held, count = false,
                                              rounds = 1); reps),
         basis = least(() -> MF.formOf(qd); reps),
         basisHeld = least(() -> MF.formOf(qd, held); reps),
         factor = least(() -> MF.columnSetup(form, one.n, T); reps),
         core = least(() -> MF.coreOf(form, setup, T); reps),
         point = least(() -> MF.pointFactor(setup, d, W, f); reps),
         apply = least(() -> MF.solveAt(point, qd); reps))
    there = (; solve = off(solve(qd).x, x), merged = off(found.x, x),
             round = off(mergedSolve(qd; rounds = 1).x, x))
    bytes = footprint(q)
    memory = (; solve = taken(() -> solve(qd)) / bytes,
              merged = taken(() -> mergedSolve(qd; count = false)) / bytes,
              round = taken(() -> mergedSolve(qd; count = false,
                                              rounds = 1)) / bytes)
    @printf("\n%s, n %d, F %d: %d stored columns, m = %d; the merged solve %s\n",
            T, n, F, size(form.R̃, 2), size(form.U′, 2), found.done)
    @printf("  errors (ε‖x‖): host solve(q) %.3g, merged %.3g; %s solve(q) %.3g, merged %.3g, with one round %.3g\n",
            errors.solve, errors.merged, PLACE.name, there.solve,
            there.merged, there.round)
    @printf("  %-52s %10.3f ms\n", "host: solve(q)", host.solve)
    onHost(name, ms) = @printf("  %-52s %10.3f ms  %6.2f × host solve(q)\n",
                               name, ms, ms / host.solve)
    onHost("host: the package at a point, its bases held", host.packagePoint)
    onHost("host: merged, all made at the call", host.merged)
    onHost("host: merged at a point, basis and factor held", host.mergedPoint)
    onHost("host: merged with one round, made at the call", host.round)
    onHost("host: merged with one round at a point, held", host.pointRound)
    @printf("  %-52s %10.3f ms  %6.2f × host solve(q)\n",
            "$(PLACE.name): solve(q)", t.solve, t.solve / host.solve)
    line(name, ms) = @printf("  %-52s %10.3f ms  %6.2f × solve(q) there\n",
                             name, ms, ms / t.solve)
    line("solve(q) without the status' count", t.noCount)
    line("the package's basis (_solvedForm), made", t.packageBasis)
    line("the package at a point, its bases held", t.packagePoint)
    line("the same without the status' count", t.pointPlain)
    line("merged, all made at the call", t.merged)
    line("merged with the count certified, made at the call", t.certified)
    line("merged at a point, basis and factor held", t.mergedPoint)
    line("  the basis, made (reducedForm)", t.basis)
    line("  the basis, held and checked", t.basisHeld)
    line("  the factor off the basis (Q_E over the rows)", t.factor)
    line("  W and f in the wide type, by their entries", t.core)
    line("  the point: Gram matrix, small system, guard", t.point)
    line("  the solve at the point", t.apply)
    line("merged with one round, all made at the call", t.round)
    line("merged with one round at a point, held", t.pointRound)
    @printf("  merged / solve(q) there: %.2f; merged point / package point: %.2f; with one round: %.2f, %.2f\n",
            t.merged / t.solve, t.mergedPoint / t.packagePoint,
            t.round / t.solve, t.pointRound / t.packagePoint)
    @printf("  neither with a count: merged / solve(q) %.2f, merged point / package point %.2f\n",
            t.merged / t.noCount, t.mergedPoint / t.pointPlain)
    @printf("  the device's memory taken by a call, in the quadratic's own (%.2f GiB): solve(q) %.1f, merged %.1f, with one round %.1f\n",
            bytes / 2^30, memory.solve, memory.merged, memory.round)
    flush(stdout)
    return nothing
end

# =============================================================================
# counts: launches and transfers on JLArrays
# =============================================================================

# JLArrays' kernel launch and element copy with counters, as
# experimental/fanOut/measureFanOut.jl instruments them (developer notes
# §9, "The GPU's cost model"): every kernel goes through `KI.launch`, every
# transfer through `unsafe_copy_elements!`.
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

function countLines(name::String, q::Quadratic{T})::Nothing where {T}
    qd = adapt(JLArray, q)
    bases, held = heldBases(), MF.Held()
    packagePoint(qd, bases)
    mergedSolve(qd; held)
    plain = DirectSolve(T; statusCounts = false)
    lines = Pair{String, Any}[
        "the package's solve" => () -> solve(qd),
        "the same, no status counts" => () -> solve(qd; method = plain),
        "the package at a point, bases held" => () -> packagePoint(qd, bases),
        "merged, made at the call" => () -> mergedSolve(qd; count = false),
        "merged at a point, held" =>
            () -> mergedSolve(qd; held, count = false),
        "merged, certified count" => () -> mergedSolve(qd; count = :certified),
        "merged with one round" =>
            () -> mergedSolve(qd; count = false, rounds = 1),
        "merged with one round, held" =>
            () -> mergedSolve(qd; held, count = false, rounds = 1)]
    println("  $name: $(q.n) rows, $(sum(g -> size(g.U, 2), q.lowRank)) ",
            "stored columns in $(length(q.lowRank)) groups")
    for (label, f) in lines
        c = counted(f)
        @printf("    %-36s launches %5d   to the host %4d   to the device %4d   on the device %4d\n",
                label, c.launch, c.d2h, c.h2d, c.d2d)
    end
    flush(stdout)
    return nothing
end

function counts()::Nothing
    println("\n## counts: kernel launches and transfers of a solve on ",
            "JLArrays (they do not depend on the machine)")
    instrument!()
    JLArrays.allowscalar(false)
    countLines("grown(12; n = 1000)", grown(12; n = 1000)(Xoshiro(1)))
    countLines("grown(38; n = 4000)", grown(38; n = 4000)(Xoshiro(1)))
    countLines("the same in Float32", grownSingle(38; n = 4000)(Xoshiro(1)))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    git(arguments...) = strip(read(`git -C $(pkgdir(Quad)) $arguments`,
                                   String))
    println("# ", Sys.cpu_info()[1].model, "; Julia ", VERSION, ", ",
            Threads.nthreads(), " Julia threads, ", BLAS.get_num_threads(),
            " BLAS threads; Quadratics at ", git("rev-parse", "--short",
                                                 "HEAD"),
            ", its CPU backend ", Quad.cpuBackend())
    ON_CUDA && println("# ", CUDA.name(CUDA.device()), ", CUDA.jl ",
                       pkgversion(CUDA), ", ",
                       round(CUDA.total_memory() / 2^30; digits = 1),
                       " GiB")
    set = isempty(ARGS) ? "sizes" : ARGS[1]
    if set == "counts"
        counts()
    else
        JLArrays.allowscalar(false)
        shapes = length(ARGS) > 1 ? ARGS[2:end] :
                 ["100000:12:Float64", "100000:38:Float64"]
        for s in shapes
            parts = split(s, ':')
            n, F = parse.(Int, parts[1:2])
            T = length(parts) > 2 && parts[3] == "Float32" ? Float32 : Float64
            sizeLine(n, F, T; hostToo = !(length(parts) > 3 &&
                                          parts[4] == "once"))
        end
    end
end
