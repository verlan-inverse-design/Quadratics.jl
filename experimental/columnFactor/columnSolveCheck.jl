# columnSolve.jl against the exact references on a few programs of each kind
# (one line a program: its error in ε‖x‖, the rungs taken, the count beside
# the exact one), and its row side on JLArrays. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/columnSolveCheck.jl KIND...
#
# KIND: lines, cases, points, jl.
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnSolve
using Serialization
using JLArrays

# The dual solves' points (the families study's `results/points`, files
# own-*.jls and joint-*.jls): their directory in COLUMN_FACTOR_POINTS.
const POINTS = get(ENV, "COLUMN_FACTOR_POINTS", "")

function report(io::IO, name::String, q::Quadratic, x::AbstractVector,
                negatives::Integer)::Nothing
    t = @elapsed found = columnSolve(q)
    e = found.x === nothing ? NaN : errorIn(found.x, x, eltype(q))
    s = solve(q)
    @printf(io, "%-28s err %8.3g (solve %8.3g)  %-14s %-8s steps %2d rounds %d  count %s exact %d  status %s  τ %.2g  %.2fs\n",
            name, e, errorIn(s.x, x, eltype(q)), found.done.factor,
            found.done.small, found.done.steps, found.done.rounds,
            string(found.negativeCount), negatives, found.status,
            found.done.τ, t)
    flush(io)
    return nothing
end

function exactCount(q::Quadratic)::Int
    _, A = exactDense(q)
    return setprecision(() -> exactInertia(A)[1], BigFloat, 256)
end

function checkLines(io::IO)::Nothing
    for (n, F) in ((32, 8), (32, 32), (32, 50), (128, 16), (128, 50)),
        seed in 1:3
        q = grown(F; n)(Xoshiro(seed))
        report(io, "grown $n/$F seed $seed", q, exact(q), 0)
    end
    return nothing
end

function checkCases(io::IO)::Nothing
    for (case, n, F) in (("signed", 32, 8), ("signed", 32, 32),
                         ("cancel", 32, 32), ("complex", 32, 16),
                         ("single", 32, 16)), seed in 1:3
        q = makeCase(case, F, n)(Xoshiro(seed))
        x, A = exactDense(q)
        k = setprecision(() -> exactInertia(A)[1], BigFloat, 256)
        report(io, "$case $n/$F seed $seed", q, x, k)
    end
    return nothing
end

function checkPoints(io::IO)::Nothing
    for file in ("joint-1e-4.jls", "own-1e-4.jls"), (i, r) in
        enumerate(deserialize(joinpath(POINTS, file)))
        i % 25 == 1 || continue
        lowRank = [LowRank{Float64}(g.U, g.β, g.C; support = g.support)
                   for g in r.groups]
        q = Quadratic{Float64}(r.n; b = r.b, D = Diagonal(r.d),
                               blockSizes = r.sizes, lowRank)
        report(io, "$file $i (D<0: $(count(<(0), r.d)))", q, exact(q),
               exactCount(q))
    end
    return nothing
end

function checkJL(io::IO)::Nothing
    X = randn(Xoshiro(1), 200, 12) .* (10.0 .^ (4 .* rand(Xoshiro(2), 200)))
    Xd = JLArray(X)
    host = ColumnSolve.cholQR(X, 2)
    device = ColumnSolve.cholQR(Xd, 2)
    @printf(io, "JLArray Cholesky QR twice: ‖Q − Q_host‖ = %.2e, ‖T̂ − T̂_host‖/‖T̂‖ = %.2e (device Q a %s)\n",
            norm(Array(device[1]) - host[1]),
            norm(device[2] - host[2]) / norm(host[2]), typeof(device[1]))
    q = grown(16; n = 64)(Xoshiro(3))
    qd = Quadratics._movedTo(Xd, q)
    found = columnSolve(qd)
    x = exact(q)
    @printf(io, "JLArray columnSolve on grown 64/16: err %.3g, x a %s, %s %s, rounds %d\n",
            errorIn(Array(found.x), x, Float64), typeof(found.x),
            found.done.factor, found.done.small, found.done.rounds)
    # D with negative entries (J, K, GMRES) on the device, its rounds'
    # errors by `wideErrors`.
    d = copy(q.D.diag)
    d[[3, 17]] .*= -1
    qn = Quadratic{Float64}(64; b = q.b, D = Diagonal(d), lowRank = q.lowRank)
    found = columnSolve(Quadratics._movedTo(Xd, qn))
    xn, _ = exactDense(qn)
    host = columnSolve(qn)
    @printf(io, "JLArray columnSolve, two entries of D negative: err %.3g (host %.3g), x a %s, %s %s, rounds %d (host %d)\n",
            errorIn(Array(found.x), xn, Float64), errorIn(host.x, xn, Float64),
            typeof(found.x), found.done.factor, found.done.small,
            found.done.rounds, host.done.rounds)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    for kind in ARGS
        kind == "lines" && checkLines(stdout)
        kind == "cases" && checkCases(stdout)
        kind == "points" && checkPoints(stdout)
        kind == "jl" && checkJL(stdout)
    end
end
