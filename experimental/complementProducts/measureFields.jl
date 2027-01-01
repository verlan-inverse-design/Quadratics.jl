# What the setup takes once and what each right-hand side takes after it, in
# products with 𝒫 or A, and how far Q_E is from orthonormal, Δ: programs of
# measurement 2 (300 rows) and rule examples of measurement 1 on larger
# blocks, with cores up to 1e10. Beside them the package's conjugate
# gradients on the same field.
include(joinpath(@__DIR__, "common.jl"))

function fieldCases(T)
    cases = Pair{String, Quadratic}[]
    for equalities in (0, 2), seed in 1:3
        push!(cases, "program, equalities $equalities" => mergedProgram(
            Xoshiro(seed), T, 300; stiffness = 1e10, equalities))
    end
    for (i, shape) in enumerate(RULE_SHAPES), seed in 1:2
        extra = sizes -> [
            LowRank(rnd(MersenneTwister(77), T, sum(sizes), 3),
                    rnd(MersenneTwister(78), T, 3),
                    Matrix{T}(Diagonal([1e10, 1e5, 1.0]))),
            Quadratics.Equalities(rnd(MersenneTwister(79), T, sum(sizes), 2),
                                  rnd(MersenneTwister(80), T, 2))]
        q = ruleQuadratic(MersenneTwister(200 * seed + i), T; shape...,
                          m = 30, n₂ = 20, n₃ = 16, shift = 20.0, extra)
        first(heldReference(q).values) > 0 &&
            push!(cases, "rule examples" => q)
    end
    return cases
end

open(joinpath(OUTPUT, "fields.txt"), "w") do io
    rows = NamedTuple[]
    for T in (Float64, ComplexF64), (name, q) in fieldCases(T)
        w = rnd(Xoshiro(9), T, q.n)
        setup = complementSetup(q)
        (; QE, p) = setup.factor
        Δ = opnorm(QE' * QE - I) / ε(T)
        field = complementSolve(q, w; setup, countSetup = false)
        plain = solve(q, w; method = ConjugateGradient(T))
        reference = startswith(name, "rule") ?
                    fieldsOnS(heldReference(q), w) : nothing
        error(x) = reference === nothing ? NaN :
                   mergedError(vec(x), reference, T)
        push!(rows, (; name, p, m = size(QE, 2) - p, Δ,
                     setup = setup.products, field.solves, field.iterations,
                     field.products, err = error(field.x),
                     cg = plain.products, cgErr = error(plain.x)))
        println(io, rows[end])
    end
    say(io, "== p and m columns, Δ/ε, setup products; a field's inner " *
            "solves, iterations, products, error/ε; cg's products, error/ε")
    for name in unique(row.name for row in rows)
        some = filter(row -> row.name == name, rows)
        of(key) = three([getfield(r, key) for r in some])
        say(io, "$name ($(length(some)))")
        for key in keys(rows[1])[2:end]
            say(io, @sprintf("    %-12s %s", key, of(key)))
        end
    end
end
