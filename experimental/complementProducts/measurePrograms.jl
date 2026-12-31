# Measurement 2: programs without rule parts (`mergedProgram` of
# test_mergedSolve.jl), by the package's conjugate gradients with stiff
# columns held, the merged direct solve, and the solve on the columns'
# complement.
#
# The grid: n rows, cores up to `stiffness`, diagonals over `decades`
# decades, 0 or 2 equalities, Float64 and ComplexF64, two seeds each. The
# reference is the bordered system of the columns' order in BigFloat, by
# the stored parts (`columnsReference`), beside `heldReference` at n = 48,
# whose dense matrix is out of reach at the larger ones.
#
# `signed` for an argument: the programs with two more columns, each near
# one row's unit vector, and those rows' diagonals below zero, so that the
# columns hold 𝒫's negative directions (A is definite by the merged solve's
# count, or the instance is left out and counted): `:auto` then takes no
# preconditioner; with |D| for one beside it.
include(joinpath(@__DIR__, "common.jl"))
const SIGNED = "signed" in ARGS

# A program with the diagonals of rows 5 and 17 below zero, which two
# columns of core one near those rows' unit vectors make up for.
function signedProgram(rng, T, n; options...)::Quadratic
    q = mergedProgram(rng, T, n; nonpositive = [5, 17], options...)
    U = T(1e-3) .* rnd(rng, T, n, 2)
    U[5, 1] = U[17, 2] = 1
    return Quadratic{T}(n; q.b, q.D, completeSquares = false, lowRank =
        [LowRank(U, rnd(rng, T, 2), Matrix{T}(I, 2, 2)); q.lowRank])
end

# The maximizer over S of a quadratic of a positive diagonal and factor
# groups on every row, with u₁, … its groups' columns and F its equalities':
# x = D⁻¹(b − Uν − Fμ), where the columns' forces ν = C(Uᴴx + β) and
# Fᴴx + φ = 0 give a dense system of the columns' order. In BigFloat.
function columnsReference(q)
    d, b = big.(q.D.diag), big.(q.b)
    soft = [g for g in q.lowRank if !g.hard]
    hard = [g for g in q.lowRank if g.hard]
    V = big.(reduce(hcat, [g.U for g in [soft; hard]]))
    offsets = big.(reduce(vcat, [g.β for g in [soft; hard]]))
    r, k = sum(g -> size(g.U, 2), soft), size(V, 2)
    # ν = C(Uᴴx + β) as C⁻¹ν − Uᴴx = β, the cores being regular.
    M = V' * (V ./ d)
    at = 0
    for g in soft
        J = at+1:at+size(g.U, 2)
        M[J, J] .+= inv(big.(g.C))
        at = last(J)
    end
    ν = M \ (V' * (b ./ d) .+ offsets)
    return (b .- V * ν) ./ d
end

# (`cg to 10ε`: the same with a tolerance at the rounding, for what the
# iteration can reach beside the rounds.)
cg(T; o...) = ConjugateGradient(T; o...)
ways(q, T) = SIGNED ? [
    "cg" => () -> solve(q; method = cg(T)),
    "cg, |D|" => () -> solve(q; method = cg(T; preconditioner = :diagonal)),
    "merged direct" => () -> solve(q; method = DirectSolve(T; merged = true)),
    "complement" => () -> complementSolve(q),
    "complement, |D|" => () -> complementSolve(
        q; method = innerMethod(T; preconditioner = :diagonal))] : [
    "cg" => () -> solve(q; method = cg(T)),
    "cg to 10ε" => () -> solve(q; method = cg(T; tolerance = 10 * ε(T))),
    "merged direct" => () -> solve(q; method = DirectSolve(T; merged = true)),
    "complement" => () -> complementSolve(q),
    "complement, both rounds" =>
        () -> complementSolve(q; formRounds = 3),
    "complement, no rounds" => () -> complementSolve(
        q; method = cg(T), storedRounds = 0)]

const ROWS = SIGNED ? (48, 300, 1000) : (48, 300, 1000, 3000)
const CORES = SIGNED ? (1e4, 1e8) : (1.0, 1e4, 1e8, 1e12)
open(joinpath(OUTPUT, SIGNED ? "signed.txt" : "programs.txt"), "w") do io
    rows = NamedTuple[]
    for n in ROWS, T in (Float64, ComplexF64),
        stiffness in CORES, decades in (2, 6),
        equalities in (0, 2), seed in 1:2

        rng = Xoshiro(1000 * seed + n)
        q = (SIGNED ? signedProgram : mergedProgram)(
            rng, T, n; stiffness, decades, equalities)
        if SIGNED && solve(q; method = DirectSolve(T; merged = true)
                           ).status !== :converged
            println(io, "left out: n $n $T $stiffness $decades $equalities")
            continue
        end
        reference = columnsReference(q)
        n == 48 && seed == 1 && (@assert norm(
            reference .- onS(heldReference(q))) <= 1e-40 * norm(reference))
        for (way, run) in ways(q, T)
            r = run()
            err = mergedError(r.x, reference, T)
            estimate = r isa NamedTuple ? r.estimate / ε(T) : NaN
            push!(rows, (; n, T, stiffness, decades, equalities, way,
                         r.status, err, estimate, r.iterations, r.products))
            println(io, @sprintf(
                "n %4d %-10s stiff %7.0e dec %d eq %d seed %d %-24s \
                 %-18s err %8.2e est %8.2e res %7.1e it %4d prod %4d",
                n, T, stiffness, decades, equalities, seed, way, r.status, err,
                estimate, r.residual, r.iterations, r.products))
        end
        flush(io)
    end
    function table(title, groups)
        say(io, "== $title: count converged/all; error/ε, iterations, " *
                "products, each least / median / most")
        for (label, of) in groups, way in unique(row.way for row in rows)
            some = filter(row -> row.way == way && of(row), rows)
            say(io, @sprintf("%-28s %-24s %3d/%3d  %-26s %-14s %s", label, way,
                             count(r -> r.status === :converged, some),
                             length(some), three([r.err for r in some]),
                             three([r.iterations for r in some]),
                             three([r.products for r in some])))
        end
    end
    table("by stiffness and decades",
          ["cores to $s, decades $d" =>
               (r -> r.stiffness == s && r.decades == d)
           for s in CORES for d in (2, 6)])
    table("by rows", ["n $n" => (r -> r.n == n) for n in ROWS])
    table("by equalities", ["equalities $p" => (r -> r.equalities == p)
                            for p in (0, 2)])
end
