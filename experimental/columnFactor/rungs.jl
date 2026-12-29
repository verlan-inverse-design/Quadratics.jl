# Which rung of columnSolve.jl's factor takes what: on the stacked forms of
# the dual solves' `own` points and on diagonals spread over 8 to 16 decades,
# each rung forced; and diagonals that are tiny or zero, as at the optimum
# of the subset sums (A = 11ᵀ + Diag(multipliers), the multipliers 1e-9 and
# falling). From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/rungs.jl KIND OUT
#
# KIND: own, spread, flat.
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnSolve
using Serialization

# The dual solves' points (the families study's `results/points`, files
# own-*.jls and joint-*.jls): their directory in COLUMN_FACTOR_POINTS.
const POINTS = get(ENV, "COLUMN_FACTOR_POINTS", "")

function rungRow(q::Quadratic, x::AbstractVector)::Vector
    row = Any[]
    for rung in (:cholQR2, :shiftedCholQR3, :householder)
        found, why = attempt(() -> columnSolve(q; factor = rung,
                                               count = false))
        if found === nothing || found.x === nothing
            append!(row, [NaN, "fail", 0])
        else
            append!(row, [errorIn(found.x, x, eltype(q)), found.done.factor,
                          found.done.rounds])
        end
    end
    s, _ = attempt(() -> solve(q).x)
    push!(row, s === nothing ? NaN : errorIn(s, x, eltype(q)))
    return row
end

const HEAD = ["auto", "autoRung", "autoRounds", "shifted", "shiftedRung",
              "shiftedRounds", "house", "houseRung", "houseRounds", "solve"]

shown(v)::String = v isa AbstractFloat ? @sprintf("%.4g", v) : string(v)

function own(io::IO)::Nothing
    println(io, join(["file", "index", HEAD...], '\t'))
    for file in ("own-1e-3.jls", "own-1e-4.jls", "own-1e-4-n20.jls",
                 "own-1e-5.jls", "own-1e-6.jls"),
        (i, r) in enumerate(deserialize(joinpath(POINTS, file)))
        i % 3 == 1 || continue
        lowRank = [LowRank{Float64}(g.U, g.β, g.C; support = g.support)
                   for g in r.groups]
        q = Quadratic{Float64}(r.n; b = r.b, D = Diagonal(r.d),
                               blockSizes = r.sizes, lowRank)
        println(io, join(shown.([file, i, rungRow(q, exact(q))...]), '\t'))
        flush(io)
    end
    return nothing
end

function spread(io::IO)::Nothing
    println(io, join(["n", "F", "spread", "seed", HEAD...], '\t'))
    for (n, F) in ((32, 16), (32, 32), (128, 32)), decades in (8, 12, 16),
        seed in 1:20
        q = grownCase(F; n, spread = decades)(Xoshiro(seed))
        println(io, join(shown.([n, F, decades, seed,
                                 rungRow(q, exact(q))...]), '\t'))
        flush(io)
    end
    return nothing
end

# A = c·11ᵀ (+ families) + Diag(μ), μ from `top` down over `decades`, some
# entries exactly zero where `zeros` > 0.
function flatCase(n::Int, F::Int, top::Real, decades::Real, zeros::Int,
                  rng)::Quadratic{Float64}
    μ = top .* 10.0 .^ (-decades .* rand(rng, n))
    zeros > 0 && (μ[1:zeros] .= 0)
    U = ones(n, 1)
    C = fill(1.0, 1, 1)
    groups = [LowRank{Float64}(U, randn(rng, 1), C)]
    if F > 0
        g = only(grown(F; n)(rng).lowRank)
        groups = [LowRank{Float64}([U g.U], [randn(rng, 1); g.β],
                                   cat(C, g.C; dims = (1, 2)))]
    end
    return Quadratic{Float64}(n; b = randn(rng, n), D = Diagonal(μ),
                              lowRank = groups)
end

function flat(io::IO)::Nothing
    println(io, join(["n", "F", "top", "decades", "zeros", "seed", "status",
                      "err", "factor", "small", "count", "exact", "solve",
                      "solveStatus"], '\t'))
    for (n, F) in ((32, 0), (32, 8)), (top, decades) in ((1.0, 4),
        (1e-9, 0.5), (1e-9, 7), (1e-12, 4), (1.0, 16)), zeros in (0, 1),
        seed in 1:5

        # Two zero entries make A singular (two equal rows of c·11ᵀ): one.
        q = flatCase(n, F, top, decades, zeros, Xoshiro(seed))
        ref, _ = attempt(() -> exactDense(q))
        ref === nothing && continue
        x, A = ref
        k = setprecision(() -> exactInertia(A)[1], BigFloat, 256)
        # The small set taken in as unit columns (columnSolve.jl's
        # `smallSet = :columns`; by default it declines them).
        found, why = attempt(() -> columnSolve(q; smallSet = :columns))
        s, _ = attempt(() -> solve(q))
        e = found === nothing || found.x === nothing ? NaN :
            errorIn(found.x, x, Float64)
        println(io, join(shown.([n, F, top, decades, zeros, seed,
                                 found === nothing ? "threw" : found.status,
                                 e,
                                 found === nothing ? "-" : found.done.factor,
                                 found === nothing ? "-" : found.done.small,
                                 found === nothing ? "-" :
                                 string(found.negativeCount), k,
                                 s === nothing ? NaN :
                                 errorIn(s.x, x, Float64),
                                 s === nothing ? "threw" : s.status]),
                     '\t'))
        flush(io)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    open(ARGS[2], "w") do io
        ARGS[1] == "own" && own(io)
        ARGS[1] == "spread" && spread(io)
        ARGS[1] == "flat" && flat(io)
    end
end
