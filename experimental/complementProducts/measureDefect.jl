# Measurement 1: defect 5's quadratics (docs/plans/restructure.md, §2.6):
# the tests' rule examples with three factored columns across the blocks
# and two equalities, 56 at each set of cores, by the package's conjugate
# gradients as they are (`solve(q)`), the port's rule point and the solve
# on the columns' complement. The seeds are those of the script that found
# the defect. `large` for an argument: the same on blocks of 30, 20, 16
# (and 10) rows, where the complement is not a handful of directions; and
# `alone`: those large ones with a rule known by its products alone, without
# a factorization or a preconditioner of its own.
include(joinpath(@__DIR__, "common.jl"))
const LARGE = "large" in ARGS || "alone" in ARGS
const ALONE = "alone" in ARGS

function defectCases(cores)
    cases = NamedTuple[]
    for T in (Float64, ComplexF64), (i, shape) in enumerate(RULE_SHAPES),
        shift in (LARGE ? (20.0,) : (3.0, 0.0)), seed in 1:2

        sizes = !LARGE ? (;) :
                (; m = 30, n₂ = 20, n₃ = 16, n₄ = shape.n₄ > 0 ? 10 : 0)
        ALONE && (sizes = merge(sizes, (; factorization = false,
                                        preconditioner = :identity)))
        extra = sizes -> [
            LowRank(rnd(MersenneTwister(77), T, sum(sizes), 3),
                    rnd(MersenneTwister(78), T, 3),
                    Matrix{T}(Diagonal(cores)));
            Quadratics.Equalities(rnd(MersenneTwister(79), T, sum(sizes), 2),
                                  rnd(MersenneTwister(80), T, 2))]
        q = ruleQuadratic(MersenneTwister(200 * seed + i), T;
                          merge(shape, sizes)..., shift, extra)
        push!(cases, (; name = "$T shape $i shift $shift seed $seed", T, q))
    end
    return cases
end

# The ways compared: each gives x, a status, and what it took.
ways(q, T) = [
    "cg" => () -> solve(q),
    "rule point" => () -> solve(q; method = DirectSolve(T; merged = true)),
    "complement" => () -> complementSolve(q),
    "complement, no rounds" => () -> complementSolve(
        q; method = ConjugateGradient(T), storedRounds = 0)]

name = ALONE ? "defectAlone" : LARGE ? "defectLarge" : "defect"
open(joinpath(OUTPUT, "$name.txt"), "w") do io
    for cores in ([1e10, 1e5, 1.0], [1e5, 1e2, 1.0], [1.0, 1.0, 1.0])
        say(io, "== cores $cores")
        rows = NamedTuple[]
        for (; name, T, q) in defectCases(cores)
            ref = heldReference(q)
            least = Float64(first(ref.values))
            reference = onS(ref)
            for (way, run) in ways(q, T)
                r = run()
                err = mergedError(r.x, reference, T)
                estimate = r isa NamedTuple ? r.estimate / ε(T) : NaN
                push!(rows, (; name, way, least, r.status, err, estimate,
                             r.residual, r.iterations, r.products))
                println(io, @sprintf(
                    "%-38s %-22s λ %9.2e  %-18s err %8.2e \
                     est %8.2e res %7.1e it %4d prod %4d",
                    name, way, least, r.status, err, estimate, r.residual,
                    r.iterations, r.products))
            end
        end
        for way in unique(row.way for row in rows)
            mine = filter(row -> row.way == way, rows)
            for definite in (true, false)
                these = filter(row -> (row.least > 0) == definite, mine)
                for status in unique(row.status for row in these)
                    some = filter(row -> row.status === status, these)
                    say(io, @sprintf(
                        "%-22s A %-10s %3d %-18s error/ε %-28s \
                         residual %-28s iterations %-14s products %s",
                        way, definite ? "definite" : "indefinite",
                        length(some), status, three([r.err for r in some]),
                        three([r.residual for r in some]),
                        three([r.iterations for r in some]),
                        three([r.products for r in some])))
                end
            end
        end
    end
end
