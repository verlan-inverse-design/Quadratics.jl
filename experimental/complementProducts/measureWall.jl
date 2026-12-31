# The wall's span and a caller's deflated directions as columns of Q_E, on
# the instances of the package's own tests, near the wall and beyond it:
#
# (a), (b), (e) `solve`: errors of the point and of the fields' energies
#     wᴴA⁻¹w (the measure of the tests of `wall`), products of the setup and
#     of a field, and H's least eigenvalue;
# (c) `check`: the definite check's verdicts on both sides of the wall;
# (d) `deflation`: the solves with and without deflated directions.
#
# An argument names the part to run; none runs all three. Distances to the
# wall are λ_min/‖A‖ (λ_min/d_max on the stress campaigns' Lagrangians, as
# they place it). Every line has its seed.
include(joinpath(@__DIR__, "common.jl"))
using Quadratics: Equalities
borrow("test_solve.jl", "plantedQuadratic")
borrow("test_stress.jl", "wallCase")
borrow("test_stress.jl", "heldWallCase")
borrow("test_stress.jl", "exactOnS")
borrow("test_equalities.jl", "definiteOnS")
borrow("test_equalities.jl", "positiveOnS")

asked(part) = isempty(ARGS) || part in ARGS
const DISTANCES = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14)

# =============================================================================
# The instances
# =============================================================================

# The quadratics at λ_min = `at`·‖A‖ (negative: beyond the wall): each with
# its kind, the caller's columns W and what solves are measured against.
function wallCases(T, at, seed)::Vector{NamedTuple}
    cases = NamedTuple[]
    rng() = Xoshiro(7000 + seed)
    # test_solve.jl's: a diagonal and a negative group of rank three.
    probe, _ = wallQuadratic(rng(), T, 24, 3, 1.0)
    scale = Float64(maximum(exactEigen(probe)[1]))
    q, _ = wallQuadratic(rng(), T, 24, 3, at * scale)
    push!(cases, (; kind = "wallQuadratic", q, W = rnd(rng(), T, 24, 2)))
    # The slots' Lagrangians, without and with a group on every block and
    # with equalities; W their stored wall sources.
    for (kind, options) in (
            "Lagrangian" => (;),
            "Lagrangian, every block" => (; everyBlock = true),
            "Lagrangian, equalities" => (; everyBlock = true,
                                         equalities = 2))
        L, _ = wallLagrangian(rng(), T, identity; target = abs(at),
                              sign = sign(at), options...)
        push!(cases, (; kind, q = Quadratics.quadratic(L, 1),
                      W = Matrix(Quadratics.wallSources(L)[1])))
    end
    # Conjugate gradients' tests: two eigenvalues planted, alone and beside
    # a stiff column off their vectors.
    planted(extra) = (r = rng(); plantedQuadratic(
        r, T, 60, [3at, 9at]; extra, b = rnd(r, T, 60), β = rnd(r, T, 3)))
    q, V = planted([])
    W = rnd(rng(), T, 60, 2)
    push!(cases, (; kind = "planted", q, W))
    u = rnd(Xoshiro(934 + seed), T, 60)
    u .-= V * (V' * u)
    u ./= norm(u)
    for weight in (1e10, 1e20)
        q, _ = planted([LowRank(sqrt(weight) .* u, T(sqrt(weight) / 2))])
        push!(cases, (; kind = "planted, a core of $weight", q, W))
    end
    # The stress campaigns' level-one Lagrangians, real as they are there.
    if T === Float64
        push!(cases, (; kind = "stress", q = first(
            wallCase(seed, T; target = at)), W = nothing))
        push!(cases, (; kind = "stress, large weights", q = first(
            wallCase(seed, T; target = at, large = true)), W = nothing))
        push!(cases, (; kind = "stress, equalities", q = first(
            heldWallCase(seed, T; target = at)), W = nothing))
    end
    return [case.W === nothing ?
            merge(case, (; W = rnd(rng(), T, case.q.n, 2))) : case
            for case in cases]
end

# A case's reference: λ_min on S and ‖A‖, the exact point and fields, and
# the span to name (two columns where two eigenvalues are at the wall).
function referenceOf(q, W)::NamedTuple
    ref = heldReference(q)
    normA = maximum(abs, exactEigen(q)[1])
    near = count(<=(100 * max(abs(ref.values[1]), big(0))), abs.(ref.values))
    return (; least = ref.values[1], normA, x = onS(ref),
            Y = fieldsOnS(ref, W),
            vectors = ref.vectors[:, 1:clamp(near, 1, 2)])
end

# The span as a caller has it: the eigenvectors, each turned by θ.
turnedSpan(seed, T, vectors, θ)::Matrix{T} = reduce(hcat, [
    θ == 0 ? T.(v) : turned(Xoshiro(100seed + j), T.(v), θ)
    for (j, v) in enumerate(eachcol(vectors))])

energies(W, Y) = [real(dot(big.(W[:, j]), big.(Y[:, j]))) for j in axes(W, 2)]
energyError(W, Y, exact) = Float64(maximum(
    abs.(energies(W, Y) .- energies(W, exact)) ./ abs.(energies(W, exact))))

# =============================================================================
# (a), (b), (e): the solves
# =============================================================================

# x, fields, status, products of the setup with the point's solve and of the
# fields alone, by each way with the span named.
function solved(way, q, W, wall, T)::NamedTuple
    if way == "complement"
        setup = complementSetup(q; wall)
        point = complementSolve(q; setup)
        fields = [complementSolve(q, W[:, j]; setup, countSetup = false)
                  for j in axes(W, 2)]
        bad = findfirst(f -> f.status !== :converged, fields)
        return (; point.x, Y = reduce(hcat, [f.x for f in fields]),
                status = point.status !== :converged || bad === nothing ?
                         point.status : fields[bad].status,
                setup = setup.products,
                point = point.products - setup.products,
                field = sum(f -> f.products, fields) / length(fields),
                iterations = maximum(f -> f.iterations, fields),
                H = Float64(minimum(svdvals(Matrix{BigFloat}(real(T) === T ?
                    setup.H : hcat([real.(setup.H); imag.(setup.H)],
                                   [-imag.(setup.H); real.(setup.H)]))))))
    end
    method = way == "cg, wall" ? ConjugateGradient(T) :
             way == "bordered, wall" ? DirectSolve(T) :
             DirectSolve(T; merged = true)
    x, Y = zeros(T, q.n), zeros(T, size(W))
    point, fields = solve!(x, Y, q, W; method, wall)
    return (; x, Y, status = point.status === :converged ? fields.status :
                             point.status,
            setup = 0, point = point.products,
            field = fields.products / size(W, 2), fields.iterations, H = NaN)
end

const WAYS = ("complement", "cg, wall", "bordered, wall", "merged, wall")
const TURNS = (0.0, 1e-6, 1e-3, 1e-1)

function measureSolves(io)::Nothing
    rows = NamedTuple[]
    for at in DISTANCES, T in (Float64, ComplexF64), seed in 1:2,
        (; kind, q, W) in wallCases(T, at, seed)

        exact = referenceOf(q, W)
        # (The stored quadratic's λ_min: at 1e-14 a planted one's rounding
        # may leave it beyond the wall, where a solve has nothing to give.)
        definite = exact.least > 0
        for turn in TURNS, way in WAYS
            wall = turnedSpan(seed, T, exact.vectors, turn)
            r = try
                solved(way, q, W, wall, T)
            catch err
                println(io, "THREW $at $T seed $seed $kind turn $turn $way: ",
                        first(sprint(showerror, err), 200))
                continue
            end
            row = (; at, T, seed, kind, turn, way, definite, r.status,
                   x = relativeError(r.x, exact.x) / ε(T),
                   energy = energyError(W, r.Y, exact.Y) / ε(T), r.setup,
                   r.point, r.field, r.iterations,
                   H = r.H / Float64(exact.normA))
            push!(rows, row)
            println(io, @sprintf(
                "%7.0e %-10s seed %d %-26s turn %5.0e %-15s λ/‖A‖ %9.2e \
                 %-19s x %8.2e energy %8.2e setup %3d point %4d field %6.1f \
                 it %4d σ(H)/‖A‖ %8.2e", at, T, seed, kind, turn, way,
                exact.least / exact.normA, r.status, row.x, row.energy,
                r.setup, r.point, r.field, r.iterations, row.H))
        end
        flush(io)
    end
    inside = filter(r -> r.definite, rows)
    show(some) = @sprintf(
        "%3d/%3d  x %-27s energy %-27s setup %-15s point %-17s field %s",
        count(r -> r.status === :converged, some), length(some),
        three([r.x for r in some if r.status === :converged]),
        three([r.energy for r in some if r.status === :converged]),
        three([r.setup for r in some]), three([r.point for r in some]),
        three([r.field for r in some]))
    say(io, "== definite quadratics: converged/all; errors in ε of the " *
            "converged, products")
    for turn in TURNS, at in DISTANCES, way in WAYS
        some = filter(r -> r.turn == turn && r.at == at && r.way == way,
                      inside)
        say(io, @sprintf("turn %5.0e at %5.0e %-15s %s", turn, at, way,
                         show(some)))
    end
    for turn in TURNS, kind in unique(r.kind for r in inside), way in WAYS
        some = filter(r -> r.turn == turn && r.kind == kind && r.way == way,
                      inside)
        say(io, @sprintf("turn %5.0e %-26s %-15s %s", turn, kind, way,
                         show(some)))
    end
    say(io, "== (e) by H's least singular value over ‖A‖: complement")
    for power in -1:-1:-17
        some = filter(r -> r.way == "complement" &&
                           10.0^(power - 1) <= r.H < 10.0^power, inside)
        isempty(some) || say(io, @sprintf("1e%d to 1e%d  %s", power - 1, power,
                                          show(some)))
    end
    say(io, "== not converged, or converged off by over 1e3 ε / (λ/‖A‖ rule)")
    for r in inside
        r.status === :converged && max(r.x, r.energy) <= 1e4 && continue
        r.way == "complement" && say(io, @sprintf(
            "%5.0e %s seed %d %s turn %5.0e %s x %.1e energy %.1e", r.at, r.T,
            r.seed, r.kind, r.turn, r.status, r.x, r.energy))
    end
    beyond = filter(r -> !r.definite, rows)
    for way in WAYS
        some = filter(r -> r.way == way, beyond)
        say(io, "beyond the wall by rounding, $way: " * join(
            ["$s $(count(r -> r.status === s, some))"
             for s in unique(r.status for r in some)], ", "))
    end
    return nothing
end

# =============================================================================
# (c): the definite check
# =============================================================================

# The checks with the span named; products by the method (none to count
# for a direct one).
checksOf(q, wall, T) = [
    "complement" => () -> (r = complementCheck(
        q; setup = complementSetup(q; wall)); (r.verdict === :singular ?
        :open : r.verdict, r.products, "by $(r.by)")),
    "DirectEigen" => () -> bracketed(definiteCheck(
        q; method = DirectEigen(T), wall)),
    "InertiaCount" => () -> (r = definiteCheck(
        q; method = InertiaCount(T), wall); (r.status in
        (:definite, :notConcave) ? r.status : :open, r.products, "")),
    "WallComplement" => () -> bracketed(definiteCheck(
        q; method = WallComplement(T), wall))]
bracketed(r) = (r.bracket[1] > 0 ? :definite :
                r.bracket[2] < 0 ? :notConcave : :open, r.products, "")

function measureChecks(io)::Nothing
    rows = NamedTuple[]
    for at in DISTANCES, side in (1, -1), T in (Float64, ComplexF64),
        seed in 1:2, (; kind, q, W) in wallCases(T, side * at, seed)

        exact = referenceOf(q, W)
        truth = exact.least > 0 ? :definite : :notConcave
        for turn in TURNS
            wall = turnedSpan(seed, T, exact.vectors, turn)
            for (way, run) in checksOf(q, wall, T)
                verdict, products, by = try
                    run()
                catch err
                    println(io, "THREW $at $T seed $seed $kind $way: ",
                            first(sprint(showerror, err), 200))
                    continue
                end
                outcome = verdict === :open ? :open :
                          verdict === truth ? :right : :wrong
                push!(rows, (; at, truth, turn, way, kind, outcome, products))
                println(io, @sprintf(
                    "%7.0e %-10s seed %d %-26s turn %5.0e %-14s λ/‖A‖ %9.2e \
                     %-10s %-5s prod %5d %s", side * at, T, seed, kind, turn,
                    way, exact.least / exact.normA, verdict, outcome,
                    products, by))
            end
        end
        flush(io)
    end
    n(some, o) = count(r -> r.outcome === o, some)
    line(some) = @sprintf("%3d / %3d / %3d  products %s", n(some, :right),
                          n(some, :open), n(some, :wrong),
                          three([r.products for r in some]))
    say(io, "== right / open / wrong")
    for truth in (:definite, :notConcave), at in DISTANCES, turn in TURNS,
        way in unique(r.way for r in rows)

        some = filter(r -> r.truth === truth && r.at == at && r.way == way &&
                           r.turn == turn, rows)
        say(io, @sprintf("%-10s %5.0e turn %5.0e %-14s %s", truth, at, turn,
                         way, line(some)))
    end
    for kind in unique(r.kind for r in rows), way in unique(r.way for r in rows)
        some = filter(r -> r.kind == kind && r.way == way, rows)
        say(io, @sprintf("%-26s %-14s %s", kind, way, line(some)))
    end
    return nothing
end

# =============================================================================
# (d): the deflated directions
# =============================================================================

# The tests' instances of `deflation`, each with its directions and a span.
function deflationCases(T, seed)::Vector{NamedTuple}
    rng = Xoshiro(8000 + seed)
    cases = NamedTuple[]
    for (kind, made) in ("definiteOnS" => definiteOnS,
                         "positiveOnS" => positiveOnS),
        structure in (:none, :pairs, :chain)

        q = first(made(rng, T; structure))
        low = heldReference(q).vectors[:, 1:2]
        push!(cases, (; kind, q, wall = nothing,
                      deflation = T.(low) .+ rnd(rng, T, q.n, 2) ./ 50))
    end
    for (kind, target, equalities) in (("Lagrangian", 1e-3, 0),
                                       ("Lagrangian, wall", 1e-8, 0),
                                       ("Lagrangian, equalities", 1e-3, 2))
        L, v = wallLagrangian(rng, T, identity; target, equalities)
        push!(cases, (; kind, q = Quadratics.quadratic(L, 1),
                      wall = target < 1e-3 ? turned(rng, v, 1e-4) : nothing,
                      deflation = rnd(rng, T, L.objective.n, 1)))
    end
    q, V = plantedQuadratic(rng, T, 60, [1e-9, 3e-9]; b = rnd(rng, T, 60))
    push!(cases, (; kind = "planted, wall", q,
                  wall = V .+ T.(1e-3 .* rnd(rng, T, 60, 2)),
                  deflation = rnd(rng, T, 60, 2)))
    # (The wall's own span as the directions to deflate, which the
    # conjugate gradients take no more than ordinary directions.)
    push!(cases, (; kind = "planted, the span deflated", q, wall = nothing,
                  deflation = V .+ T.(1e-3 .* rnd(rng, T, 60, 2))))
    return cases
end

function measureDeflation(io)::Nothing
    rows = NamedTuple[]
    for T in (Float64, ComplexF64), seed in 1:4,
        (; kind, q, wall, deflation) in deflationCases(T, seed)

        W = rnd(Xoshiro(seed), T, q.n, 2)
        exact = referenceOf(q, W)
        for (way, directions) in (("without", nothing), ("with", deflation))
            setup = complementSetup(q; wall, deflation = directions)
            fields = [complementSolve(q, W[:, j]; setup, countSetup = false)
                      for j in 1:2]
            Y = reduce(hcat, [f.x for f in fields])
            push!(rows, (; kind, way = "complement, $way",
                         good = all(f -> f.status === :converged, fields),
                         err = relativeError(Y, exact.Y) / ε(T),
                         setup = setup.products,
                         field = sum(f -> f.products, fields) / 2))
            println(io, "$T seed $seed ", rows[end])
            r = solve(q, W; method = ConjugateGradient(T), wall,
                      deflation = directions)
            push!(rows, (; kind, way = "cg, $way",
                         good = r.status === :converged,
                         err = relativeError(r.x, exact.Y) / ε(T), setup = 0,
                         field = r.products / 2))
            println(io, "$T seed $seed ", rows[end])
        end
        flush(io)
    end
    say(io, "== fields: converged/all, error/ε, setup products, products a " *
            "field (cg's two fields at once, its setup among them)")
    for kind in unique(r.kind for r in rows), way in unique(r.way for r in rows)
        some = filter(r -> r.kind == kind && r.way == way, rows)
        say(io, @sprintf("%-28s %-20s %2d/%2d  %-27s %-15s %s", kind, way,
                         count(r -> r.good, some), length(some),
                         three([r.err for r in some]),
                         three([r.setup for r in some]),
                         three([r.field for r in some])))
    end
    return nothing
end

for (part, run) in ("solve" => measureSolves, "check" => measureChecks,
                    "deflation" => measureDeflation)
    asked(part) && open(run, joinpath(OUTPUT, "wall-$part.txt"), "w")
end
