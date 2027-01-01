# The merged solve's results on quadratics whose blocks fall into sets that
# nothing joins (`_splitPoint`), recorded and compared bit for bit: so that
# a change to how the parts' quadratics are made is seen to change no
# result.
#
#     julia --project=ENV experimental/mergedScaling/splitBits.jl \
#         record FILE
#     julia --project=ENV experimental/mergedScaling/splitBits.jl \
#         compare FILE
#
# from the repository's root, ENV an environment with Quadratics by this
# tree's path and JLArrays. Each case is a quadratic of 1, 2, 5 or 40
# blocks of different sizes (groups on single blocks, a block that nothing
# touches, an equality in one block, a coupling and a group that join two
# blocks, a diagonal in parts with centres, entries that are not
# positive), in Float64, ComplexF64 and Float32 on the host and Float64 and
# ComplexF64 on JLArrays; of each: the solve, the solve of two right-hand
# sides, the solve and the definite check with a wall's span, the definite
# check, and two points through one held factor. A mixed quadratic and one
# with rule parts go as they did (through `retract`). Every field of every
# result is compared with `isequal`, an exception by its message.
using LinearAlgebra, Random, Serialization, JLArrays
import Quadratics as Quad
using Quadratics: Quadratic, LowRank, OffsetDiagonal, solve, definiteCheck,
    blockRange
using Quadratics.Adapt: adapt
JLArrays.allowscalar(false)
BLAS.set_num_threads(1)

rnd(rng, T, dims...) = T.(randn(rng, T <: Complex ? ComplexF64 : Float64,
                                dims...))

# A quadratic of K blocks as the head describes; `offsets`: the diagonal in
# two parts with centres, the second on some of the blocks; `low`: entries
# that are not positive; `linear`: with b.
function splitCase(rng, T, K; offsets = false, low = false, linear = true,
                   negative = false)
    RealT = real(T)
    sizes = rand(rng, 2:9, K)
    n = sum(sizes)
    groups = Quad.LowRank[]
    for k in 1:K
        (K >= 2 && k == 2) && continue          # a block nothing touches
        (K >= 4 && k >= K - 1) && continue      # joined below
        rand(rng) < 0.8 || continue
        width = rand(rng, 1:min(3, sizes[k]))
        core = RealT.(1e4 .^ rand(rng, width))
        negative && k == 1 && (core = .-(2 .+ rand(rng, width)))
        push!(groups, Quad.LowRank(rnd(rng, T, sizes[k], width),
                                   rnd(rng, T, width),
                                   Matrix{T}(Diagonal(core)); support = [k]))
    end
    if K >= 4
        rows = sizes[K-1] + sizes[K]
        push!(groups, Quad.LowRank(rnd(rng, T, rows, 2), rnd(rng, T, 2),
                                   Matrix{T}(I, 2, 2);
                                   support = [K - 1, K]))
    end
    held = K >= 3 ? 3 : 1
    push!(groups, Quad.Equalities(rnd(rng, T, sizes[held], 1),
                                  rnd(rng, T, 1); support = [held]))
    couplings = K >= 5 ?
        Quad.PointwiseCoupling(3, 4, 1:2, 1:2, RealT(0.3) .* rnd(rng, T, 2)) :
        nothing
    d = RealT.(1 .+ rand(rng, n))
    low && (d[rand(rng, 1:n, max(1, n ÷ 10))] .= -RealT(1) / 4)
    D = !offsets ? Diagonal(d) :
        [OffsetDiagonal(d, rnd(rng, T, n)),
         OffsetDiagonal(RealT.(rand(rng, n)), rnd(rng, T, n);
                        support = K >= 2 ? collect(1:2:K) : nothing)]
    return Quadratic{T}(n; b = linear ? rnd(rng, T, n) : nothing, D,
                        lowRank = groups, couplings, blockSizes = sizes,
                        completeSquares = false)
end

# The same quadratic with its diagonal scaled: another point of one
# structure.
rescaled(q::Quadratic{T}, s) where {T} =
    Quadratic{T}(q.n; c = q.c, b = q.b,
                 D = q.offsets === nothing ? Diagonal(s .* q.D.diag) :
                     [OffsetDiagonal(s .* part.d, part.o, part.support)
                      for part in q.offsets],
                 lowRank = q.lowRank, couplings = q.couplings,
                 blockSizes = q.layout.sizes, completeSquares = false)

# A value with its arrays on the host and its structs as named tuples, to
# a depth; functions by their types' names.
function plain(x, depth = 0)
    depth > 10 && return :deep
    x isa Union{Number, Symbol, String, Nothing, Bool} && return x
    x isa Function && return nameof(typeof(x))
    x isa Type && return x
    x isa AbstractArray && eltype(x) <: Number && return Array(x)
    x isa AbstractArray && return [plain(v, depth + 1) for v in x]
    x isa Union{Tuple, NamedTuple} && return map(v -> plain(v, depth + 1), x)
    x isa AbstractDict &&
        return Dict(k => plain(v, depth + 1) for (k, v) in x)
    names = fieldnames(typeof(x))
    return (typeof(x).name.name,
            NamedTuple{names}(Tuple(plain(getfield(x, f), depth + 1)
                                    for f in names)))
end

function attempt(f)
    try
        return plain(f())
    catch err
        return (:error, sprint(showerror, err))
    end
end

# Every result of one case.
function results(q, host, T, rng)
    to(x) = q isa Quadratic && Quad._isOnDevice(q) ? adapt(JLArray, x) : x
    merged = Quad.DirectSolve(T; merged = true)
    counts = Quad.InertiaCount(T; merged = true)
    W = to(rnd(rng, T, host.n, 2))
    wall = rnd(rng, T, host.n, 2)
    wall[blockRange(host, 1)[end]+1:end, 2] .= 0
    wall = to(wall)
    out = Any[]
    push!(out, attempt(() -> solve(q; method = merged)))
    push!(out, attempt(() -> solve(q, W; method = merged)))
    push!(out, attempt(() -> solve(q; method = merged, wall)))
    push!(out, attempt(() -> solve(q, W; method = merged, wall)))
    push!(out, attempt(() -> definiteCheck(q; method = counts)))
    push!(out, attempt(() -> definiteCheck(q; method = counts, wall)))
    push!(out, attempt(() -> begin
        held = Quad._HeldFactor()
        made = []
        for s in (1, 1, 2)
            p = s == 1 ? q : to(rescaled(host, real(T)(s)))
            point = Quad._mergedPoint(p; held)
            point isa Symbol && (push!(made, point); continue)
            x, taken = Quad._pointSolve(point, p)
            push!(made, (x, taken, point.done, Quad._pointCount(point),
                         held.made, held.served))
        end
        made
    end))
    return out
end

function cases()
    list = Tuple{String, Any, Any, Type}[]
    for T in (Float64, ComplexF64, Float32), seed in 1:3, K in (1, 2, 5, 40),
        (name, o) in (("plain", (;)), ("offsets", (; offsets = true)),
                      ("low", (; low = true)),
                      ("no b", (; linear = false, negative = true)),
                      ("all", (; offsets = true, low = true,
                               negative = true)))
        rng = Xoshiro(1000seed + K)
        host = splitCase(rng, T, K; o...)
        push!(list, ("$T $name seed $seed K $K", host, host, T))
        if T !== Float32 && seed == 1
            push!(list, ("JLArray $T $name K $K", adapt(JLArray, host),
                         host, T))
        end
    end
    # A mixed quadratic: a real block, a complex one and a real one, a
    # group on each.
    rng = Xoshiro(7)
    sizes, fields = [3, 2, 4], [:real, :complex, :real]
    n = 3 + 4 + 4
    mixed = try
        Quadratic{Float64}(n; b = randn(rng, n),
            D = Diagonal(1 .+ rand(rng, n)), blockSizes = sizes, fields,
            lowRank = [LowRank(randn(rng, 3, 1), randn(rng, 1),
                               ones(1, 1); support = [1]),
                       LowRank(randn(rng, ComplexF64, 2, 1),
                               randn(rng, ComplexF64, 1),
                               ones(ComplexF64, 1, 1); support = [2]),
                       LowRank(randn(rng, 4, 2), randn(rng, 2),
                               Matrix(1.0I, 2, 2); support = [3])],
            completeSquares = false)
    catch err
        @warn "no mixed case" err
        nothing
    end
    mixed === nothing || push!(list, ("mixed", mixed, mixed, Float64))
    return list
end

function differences(a, b, path, found)
    if a isa Union{Tuple, NamedTuple, AbstractArray} &&
       b isa Union{Tuple, NamedTuple, AbstractArray} &&
       !(a isa AbstractArray && eltype(a) <: Number) &&
       typeof(a) == typeof(b) && length(a) == length(b)
        for (i, (x, y)) in enumerate(zip(a, b))
            key = a isa NamedTuple ? keys(a)[i] : i
            differences(x, y, "$path.$key", found)
        end
    elseif !isequal(a, b)
        push!(found, path)
    end
    return found
end

function main()
    mode, file = ARGS[1], ARGS[2]
    recorded = Dict{String, Any}()
    for (name, q, host, T) in cases()
        parts = length(Quad._solveComponents(host))
        recorded[name] = (parts, results(q, host, T, Xoshiro(99)))
    end
    println(length(recorded), " cases, ",
            count(v -> first(v) > 1, values(recorded)), " of them split")
    if mode == "record"
        serialize(file, recorded)
        println("recorded in ", file)
        return
    end
    old = deserialize(file)
    keys(old) == keys(recorded) || error("the cases differ")
    bad = 0
    compared = 0
    for name in sort!(collect(keys(old)))
        for (j, (a, b)) in enumerate(zip(last(old[name]),
                                         last(recorded[name])))
            compared += 1
            found = differences(a, b, "", String[])
            isempty(found) && continue
            bad += 1
            println("DIFFERS: ", name, " result ", j, ": ",
                    join(first(found, 6), ", "))
        end
    end
    errors = count(v -> any(r -> r isa Tuple && first(r) === :error,
                            last(v)), values(recorded))
    println(compared, " results compared, ", bad, " differ; ", errors,
            " cases with an exception (recorded both times)")
end

main()
