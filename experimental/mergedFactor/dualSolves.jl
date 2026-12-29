# The merged solve beside the package's slot solves inside the playground's
# dual solves: experimental/columnFactor/dualSolves.jl's hooks, sets and
# table, with the merged solve run after each of the package's slot solves
# on the same quadratic and nothing written back. The dual solve's path is
# then the shipped one, and the seconds of the two are of the same points:
# `package_s` in the package's slot and column solves, `factor_s` in the
# merged solve of the same right-hand sides (x, the wall's fields, the
# columns of a caller's G), with the wall's span that the slot's solve
# names eliminated. `change`: the most that a solution of the merged solve
# differs from the package's, relative to its size. From the repository's root, with the playground's experiments
# environment:
#
#     COLUMN_FACTOR_PLAYGROUND=<the playground's root> BLAS_THREADS=4 \
#         julia --project=ENV experimental/mergedFactor/dualSolves.jl OUT SET...
#
# SET, and WIDTHS to narrow one: as the earlier script's; MERGED_ROUNDS
# (1), MERGED_WALL (1). The package's solves also certify their counts,
# which the merged solve here does not take. MERGED_SAMPLES=FILE keeps some
# of the solves of a caller's columns for spanColumns.jl: every sixtieth
# of those where the two solutions differ by more than 1e-9 of their size
# (sixty at the most) and three where they agree to 1e-14, each with its
# quadratic, span, columns and the package's solution, as plain arrays.
include(joinpath(@__DIR__, "..", "columnFactor", "dualSolves.jl"))
include(joinpath(@__DIR__, "mergedFactor.jl"))
using .MergedFactor: MergedFactor
const MF = MergedFactor

# The rounds of each merged solve (MERGED_ROUNDS; the package's solves
# refine once by default).
const ROUNDS = parse(Int, get(ENV, "MERGED_ROUNDS", "1"))

# What is held for each slot of each Lagrangian, from solve to solve.
const HELDS = Dict{Tuple{UInt, Int}, MF.Held}()

# The merged point for the slot's quadratic as given, with the wall's span
# that the slot's solve names eliminated (MERGED_WALL=0: A whole, as the
# column factor took it), or why there is none. Without a span the basis,
# the factor and the last point are held for the slot from solve to solve;
# with one they are made at the solve, since the span's columns stand
# beside the basis as equalities and change with every solve.
const WITH_WALL = get(ENV, "MERGED_WALL", "1") == "1"
function mergedPoint(L, evalSlot::Integer, s, method, wall)
    method isa Quad.DirectSolve || return :method
    Quad._slotProjector(L, s) === nothing || return :equalities
    q = s.quadratic
    eltype(q) <: Real || return :complex
    if wall !== nothing && WITH_WALL
        note!(:merged_walls)
        return MF.pointOf(q; wall, byEntries = true)
    end
    held = get!(MF.Held, HELDS, (objectid(L), Int(evalSlot)))
    return MF.pointOf(q; held, byEntries = true)
end

# The solves of a caller's columns kept for spanColumns.jl (MERGED_SAMPLES).
const SAMPLES_FILE = get(ENV, "MERGED_SAMPLES", "")
const SAMPLES = Any[]
const DIFFERING = Ref(0)
function keepSample!(q, wall, G, Z, Y)::Nothing
    isempty(SAMPLES_FILE) && return nothing
    δ = norm(Y .- Z) / max(norm(Z), floatmin())
    δ > 1e-9 && (DIFFERING[] += 1)
    ((δ > 1e-9 && DIFFERING[] % 60 == 1 &&
      count(c -> c.δ > 1e-9, SAMPLES) < 60) ||
     (δ < 1e-14 && count(c -> c.δ < 1e-14, SAMPLES) < 3)) || return nothing
    push!(SAMPLES,
          (; δ, n = q.n, sizes = collect(q.layout.sizes),
           d = Array(q.D.diag), b = Array(q.b),
           groups = [(; U = Array(g.U), β = Array(g.β), C = Array(g.C),
                      support = collect(g.support), hard = g.hard)
                     for g in q.lowRank],
           wall = wall === nothing ? nothing : Array(wall), G = Array(G),
           package = Array(Z)))
    return nothing
end

# How far a solution of the merged solve is from the package's, relative to
# its size: the largest is kept.
function noteChange!(mine::AbstractArray, package::AbstractArray)::Nothing
    change = norm(mine .- package) / max(norm(package), floatmin())
    isfinite(change) &&
        (NOTE[:change] = max(get(NOTE, :change, 0.0), change))
    return nothing
end

# (These take the places of the earlier script's: they time and compare,
# and write nothing back.)
function afterSlotSolve!(L, evalSlot::Integer, method, wall, results,
                         seconds::Float64)::Nothing
    note!(:package_s, seconds)
    note!(:slot_solves)
    s = Quad._evalSlot(L, evalSlot)
    wall === nothing || note!(:with_span)
    FACTOR[] || return nothing
    t = time()
    q = s.quadratic
    point = try
        mergedPoint(L, evalSlot, s, method, wall)
    catch err
        noteError(err)
        :error
    end
    if point isa Symbol
        note!(Symbol("declined_", point))
        note!(:factor_s, time() - t)
        return nothing
    end
    x, _ = MF.solveAt(point, q; rounds = ROUNDS)
    _, fields = results
    K = length(L.μ)
    Y = fields === nothing || K == 0 ? nothing :
        first(MF.solveAt(point, q, Matrix(view(L.Ŵ, :, 1:K));
                         rounds = ROUNDS))
    note!(:factor_s, time() - t)
    KEPT[] = (; L, evalSlot, solves = s.solves, fac = point)
    note!(:taken)
    noteChange!(x, Array(s.x))
    Y === nothing || noteChange!(Y, Array(view(s.Ŷ, :, 1:K)))
    return nothing
end

function afterColumnsSolve!(Z, L, evalSlot::Integer, G, method, wall,
                            seconds::Float64)::Nothing
    note!(:package_s, seconds)
    note!(:column_solves)
    FACTOR[] || return nothing
    t = time()
    s = Quad._evalSlot(L, evalSlot)
    kept = KEPT[]
    point = try
        kept !== nothing && kept.L === L && kept.evalSlot == evalSlot &&
            kept.solves == s.solves ? kept.fac :
            mergedPoint(L, evalSlot, s, method, wall)
    catch err
        noteError(err)
        :error
    end
    if point isa Symbol
        note!(Symbol("columns_declined_", point))
        note!(:factor_s, time() - t)
        return nothing
    end
    Y, _ = MF.solveAt(point, s.quadratic, Matrix(G); rounds = ROUNDS)
    note!(:factor_s, time() - t)
    note!(:columns_taken)
    noteChange!(Y, Array(Z))
    keepSample!(s.quadratic, wall, G, Array(Z), Y)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    path = ARGS[1]
    hookSlotSolves!()
    FACTOR[] = true
    println("threads: Julia ", Threads.nthreads(), ", BLAS ",
            BLAS.get_num_threads(), "; rounds of a merged solve: ", ROUNDS,
            "; the wall's span eliminated: ", WITH_WALL)
    open(path, "w") do io
        println(io, join(["set", "program", "start", "stop", "moment",
                          "outer", "steps", "K", "checks", "margin",
                          "counts", "refines", "best", "gap", "residual",
                          "seconds", string.(KEYS)...], '\t'))
        for set in ARGS[2:end]
            Base.invokelatest(dualSolves, io, set)
        end
    end
    isempty(SAMPLES_FILE) || serialize(SAMPLES_FILE, SAMPLES)
end
