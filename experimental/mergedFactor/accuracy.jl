# The merged solve's errors beside the column factor's and the package's,
# against exact solutions (BigFloat) of the quadratics as stored. From the
# repository's root:
#
#     julia --project=ENV experimental/mergedFactor/accuracy.jl SET OUT [SEEDS]
#
# SET: `spread` (the families of experimental/familyForms/measure.jl's
# `grown(F; n)` on a diagonal that is flat, spread down, 10^(−s·rand), or up,
# 10^(s·rand)); `lines` (the nine lines of the notes' table, flat);
# `signs` (a diagonal with a few entries zero, negative or tiny, and cores
# of both signs). One line a program to OUT. Errors are ‖x̂ − x‖/(ε‖x‖).
#
# Columns: what the merged solve took (the rows raised, the sweeps, the
# Gram matrices, the largest amplification left, κN and κK), what the sum
# that forms x cancels, and the errors: merged (no rounds), merged with one
# round and with four, the column factor as it is (its rounds, its guard by
# the diagonal's spread: NaN where it declines), the same with every entry
# divided by, and the package's solve.
include(joinpath(@__DIR__, "..", "columnFactor", "cases.jl"))
include(joinpath(@__DIR__, "mergedFactor.jl"))
using .ColumnSolve: ColumnSolve, columnSolve
using .MergedFactor: MergedFactor, mergedSolve
const CS = ColumnSolve
const MF = MergedFactor

const BITS = 320

# The families of `grown(F; n)` (seed) on a diagonal of the kind named.
function spreadProgram(kind::Symbol, n::Int, F::Int, s::Real, seed::Int
                       )::Quadratic
    rng = Xoshiro(seed)
    g = only(grown(F; n)(rng).lowRank)
    d = kind === :down ? 10.0 .^ (-s .* rand(rng, n)) :
        kind === :up ? 10.0 .^ (s .* rand(rng, n)) : 1 .+ rand(rng, n)
    return Quadratic{Float64}(n; b = randn(rng, n), D = Diagonal(d),
                              lowRank = [g])
end

# `grownCase` with cores of both signs where asked, on a diagonal in [1, 2]
# of which `few` entries are replaced: by zero, by a negative number of
# order one, or by 10^(−16·rand).
function signsProgram(kind::Symbol, n::Int, F::Int, few::Int, seed::Int
                      )::Quadratic
    rng = Xoshiro(seed)
    q = grownCase(F; n, negative = kind === :cores ? 0.5 : 0.0)(rng)
    d = copy(q.D.diag)
    for i in randperm(rng, n)[1:few]
        pick = rand(rng)
        d[i] = pick < 1 / 3 ? 0.0 : pick < 2 / 3 ? -rand(rng) :
               10.0^(-16 * rand(rng))
    end
    return Quadratic{Float64}(n; b = Array(q.b), D = Diagonal(d),
                              lowRank = collect(q.lowRank))
end

function programs(set::String)::Vector
    set == "spread" && return [
        ((kind, n, F, s), seed -> spreadProgram(kind, n, F, s, seed))
        for (kind, n, F, s) in ((:flat, 32, 8, 0), (:flat, 64, 16, 0),
                                (:flat, 256, 8, 0),
                                (:down, 32, 8, 4), (:down, 32, 8, 8),
                                (:down, 32, 8, 16), (:down, 64, 16, 4),
                                (:down, 64, 16, 8), (:down, 64, 16, 16),
                                (:up, 32, 8, 8), (:up, 32, 8, 16),
                                (:up, 64, 16, 8), (:up, 64, 16, 16),
                                (:down, 256, 8, 8), (:down, 256, 8, 16),
                                (:up, 256, 8, 16))]
    set == "lines" && return [
        ((:line, n, F, 0), seed -> grown(F; n)(Xoshiro(seed)))
        for (n, F) in ((32, 4), (32, 8), (32, 16), (32, 32), (32, 50),
                       (128, 8), (128, 16), (128, 32), (128, 50))]
    set == "signs" && return [
        ((kind, n, F, few), seed -> signsProgram(kind, n, F, few, seed))
        for (kind, n, F, few) in ((:diagonal, 32, 8, 1), (:diagonal, 32, 8, 3),
                                  (:diagonal, 64, 16, 3),
                                  (:diagonal, 128, 16, 6),
                                  (:cores, 32, 8, 0), (:cores, 32, 8, 2),
                                  (:cores, 64, 16, 3), (:cores, 128, 16, 6))]
    error("set $set")
end

function measure(q::Quadratic{Float64})::NamedTuple
    setprecision(BigFloat, BITS) do
        x, A = exactDense(q; bits = BITS)
        err(found) = found === nothing || found.x === nothing ? NaN :
                     errorIn(found.x, x, Float64)
        exactCount = exactInertia(A)[1]
        merged, why = attempt(() -> mergedSolve(q; diagnose = true))
        merged === nothing && println(stderr, "merged threw: ", why)
        one, _ = attempt(() -> mergedSolve(q; rounds = 1))
        four, _ = attempt(() -> mergedSolve(q; rounds = 4))
        done = merged === nothing ? nothing : merged.done
        read(name, default) = done === nothing || !haskey(done, name) ?
                              default : getfield(done, name)
        factor, _ = attempt(() -> columnSolve(q; count = false))
        open_, _ = attempt(() -> columnSolve(q; count = false,
                                             smallDiagonal = 1e-300))
        package, _ = attempt(() -> solve(q))
        (; raised = read(:raised, -1), sweeps = read(:sweeps, -1),
         grams = read(:grams, -1), left = read(:left, NaN),
         κN = read(:κN, NaN), κK = read(:κK, NaN),
         cancel = read(:cancellation, NaN),
         count = merged === nothing || merged.negativeCount === nothing ?
                 -1 : merged.negativeCount, exactCount,
         merged = err(merged), round1 = err(one), rounds4 = err(four),
         kept4 = four === nothing || four.x === nothing ? -1 :
                 four.done.rounds,
         factor = err(factor), factorOpen = err(open_),
         package = err(package),
         packageCount = package === nothing ||
                        package.negativeCount === nothing ? -1 :
                        package.negativeCount)
    end
end

shown(v)::String = v isa AbstractFloat ? @sprintf("%.3g", v) : string(v)

function study(io::IO, set::String, seeds)::Nothing
    first_ = true
    for (label, make) in programs(set), seed in seeds
        record, why = attempt(() -> measure(make(seed)))
        if record === nothing
            println(io, "# ", join([label..., seed], ' '), ": threw ", why)
            flush(io)
            continue
        end
        if first_
            println(io, join(["kind", "n", "F", "s", "seed",
                              string.(keys(record))...], '\t'))
            first_ = false
        end
        println(io, join(shown.([label..., seed, values(record)...]), '\t'))
        flush(io)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    seeds = length(ARGS) > 2 ? eval(Meta.parse(ARGS[3])) : 1:5
    open(io -> study(io, ARGS[1], seeds), ARGS[2], "w")
end
