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
# that forms x cancels, and the errors: merged by the factored form (no
# rounds), with one round and with four, the column factor as it is (its
# rounds, its guard by the diagonal's spread: NaN where it declines), the
# same with every entry divided by, and the package's solve; then the
# merged solve as it chooses its path, with one round (`auto`, and the path:
# held, dense), and the factored form's certified count (-1 where the
# certificate does not hold).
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

# The exact solution of q on its equalities' subspace, with A (BigFloat:
# the saddle-point system of A and the equalities' columns).
function exactHeld(q::Quadratic)::Tuple
    x, A = exactDense(q; bits = BITS)
    hard = [g for g in q.lowRank if g.hard]
    isempty(hard) && return x, A
    n = q.n
    F = zeros(BigFloat, n, sum(g -> size(g.U, 2), hard))
    φ, at = BigFloat[], 0
    for g in hard
        rows = Quadratics._supportRows(collect(1:n), q.layout, g.support)
        F[rows, at+1:at+size(g.U, 2)] .= big.(Array(g.U))
        append!(φ, big.(Array(g.β)))
        at += size(g.U, 2)
    end
    p = size(F, 2)
    return ([A F; F' zeros(BigFloat, p, p)] \ [A * x; -φ])[1:n], A
end

# The exact solution of any quadratic without rule parts, on its
# equalities' subspace, with A (BigFloat): A = D + Ξ + Σ U_gC_gU_gᴴ with the
# couplings as stored, the right-hand side b + Σ_t D_t o_t − Σ U_gC_gβ_g, and
# the saddle-point system with the equalities' columns. A mixed quadratic is
# taken on its realification without phases, the plain real quadratic on
# its rows.
function exactAny(q::Quadratic)::Tuple
    r = Quadratics.isMixed(q) ? Quadratics._realification(q; phases = false) :
        q
    T, n = eltype(r), r.n
    setprecision(BigFloat, BITS) do
        B = T <: Complex ? Complex{BigFloat} : BigFloat
        A = r.D === nothing ? zeros(B, n, n) :
            Matrix{B}(Diagonal(big.(Array(r.D.diag))))
        h = B.(r.b === nothing ? zeros(T, n) : Array(r.b))
        if r.offsets !== nothing
            for part in r.offsets
                h .+= big.(Array(part.d)) .* B.(Array(part.o))
            end
        end
        for (ξ, rows, cols) in Quadratics._couplingsOn(r)
            for (v, i, j) in zip(Array(ξ), collect(rows), collect(cols))
                A[i, j] += v
                A[j, i] += conj(v)
            end
        end
        F, φ = zeros(B, n, 0), B[]
        for g in something(r.lowRank, ())
            rows = Quadratics._supportRows(collect(1:n), r.layout, g.support)
            U = B.(Array(g.U))
            if g.hard
                column = zeros(B, n, size(U, 2))
                column[rows, :] .= U
                F = hcat(F, column)
                append!(φ, B.(Array(g.β)))
            else
                UC = U * B.(Array(g.C))
                A[rows, rows] .+= UC * U'
                h[rows] .-= UC * B.(Array(g.β))
            end
        end
        A = (A .+ A') ./ 2
        p = size(F, 2)
        p == 0 && return A \ h, A
        return ([A F; F' zeros(B, p, p)] \ [h; -φ])[1:n], A
    end
end

# A program with a wall: six columns of moderate cores on a diagonal in
# [1, 2], and a seventh, the eigenvector of the least eigenvalue λ, with
# the core θ − λ, which leaves θ of it. With the quadratic: that vector,
# moved by `off` of its length (a span need not be the wall's own).
function wallProgram(n::Int, θ::Real, seed::Int; off::Real = 1e-6)::Tuple
    rng = Xoshiro(seed)
    U = randn(rng, n, 6) ./ sqrt(n)
    C = Matrix(Diagonal(1 .+ 9 .* rand(rng, 6)))
    d = 1 .+ rand(rng, n)
    values, vectors = eigen(Symmetric(Matrix(Diagonal(d)) .+ U * C * U'))
    v = vectors[:, 1]
    q = Quadratic{Float64}(n; b = randn(rng, n), D = Diagonal(d),
                           lowRank = [LowRank{Float64}(U, randn(rng, 6), C),
                                      LowRank{Float64}(reshape(v, :, 1),
                                                       [0.0],
                                                       fill(θ - values[1],
                                                            1, 1))])
    return q, reshape(v .+ off .* randn(rng, n), :, 1)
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
        merged, why = attempt(() -> mergedSolve(q; diagnose = true,
                                                dense = false))
        merged === nothing && println(stderr, "merged threw: ", why)
        one, _ = attempt(() -> mergedSolve(q; rounds = 1, dense = false))
        four, _ = attempt(() -> mergedSolve(q; rounds = 4, dense = false))
        auto, _ = attempt(() -> mergedSolve(q; rounds = 1))
        sure, _ = attempt(() -> mergedSolve(q; count = :certified,
                                            dense = false))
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
                        package.negativeCount,
         auto = err(auto),
         autoKind = auto === nothing || auto.x === nothing ? :none :
                    auto.done.factor,
         certified = sure === nothing || sure.negativeCount === nothing ?
                     -1 : sure.negativeCount)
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
