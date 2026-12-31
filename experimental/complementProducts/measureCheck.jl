# Measurement 3: the definite check by products in the complement's form
# (`complementCheck`: H's eigenvalues, and a check by products of K) beside
# the package's checks by products of A itself, `SplitLanczos` and
# `PreconditionedLanczos`, against the exact least eigenvalue on the
# equalities' directions. The programs are `mergedProgramAt`'s, 40 rows,
# and `ruleQuadraticAt`'s, with the least eigenvalue where asked.
include(joinpath(@__DIR__, "common.jl"))

# What a check says, by its bracket: :definite, :notConcave, or :open.
said(low, high)::Symbol = low > 0 ? :definite : high < 0 ? :notConcave : :open

function checks(q, T)
    split = definiteCheck(q; method = SplitLanczos(T))
    lanczos = definiteCheck(q; method = PreconditionedLanczos(T))
    ours = complementCheck(q)
    plain = complementCheck(q; method = PreconditionedLanczos(T;
                                                    signCounts = false))
    open(verdict) = verdict === :singular ? :open : verdict
    return ["split on A" => (said(split.bracket...), split.products, :A),
            "lanczos on A" => (said(lanczos.bracket...), lanczos.products, :A),
            "complement, split" => (open(ours.verdict), ours.products, ours.by),
            "complement, lanczos" =>
                (open(plain.verdict), plain.products, plain.by)]
end

const LEAST = (1e-1, 1e-4, 1e-8, 1e-11, -1e-11, -1e-8, -1e-4, -1e-1)
function instances()
    cases = NamedTuple[]
    for T in (Float64, ComplexF64), least in LEAST, equalities in (0, 2)
        for negative in (0, 1), decades in (0, 2), stiffness in (1e4, 1e10)
            rng = Xoshiro(500 + equalities)
            q = mergedProgramAt(rng, T, 40, least; negative, decades,
                                stiffness, equalities)
            push!(cases, (; kind = "program, cores to $stiffness", T, least,
                          name = "neg $negative dec $decades eq $equalities",
                          q))
        end
        for (i, shape) in enumerate(RULE_SHAPES), stiff in (1.0, 1e10)
            rng = Xoshiro(600 + i)
            extra = sizes -> [
                LowRank(rnd(rng, T, sum(sizes), 2), rnd(rng, T, 2),
                        Matrix{T}(Diagonal([stiff, 1.0])));
                equalities == 0 ? LowRank[] :
                [Quadratics.Equalities(rnd(rng, T, sum(sizes), equalities),
                                       rnd(rng, T, equalities))]]
            q = ruleQuadraticAt(rng, T, least; shape..., m = 12, n₂ = 8,
                                n₃ = 6, extra)
            push!(cases, (; kind = "rule, core of $stiff", T, least,
                          name = "shape $i eq $equalities", q))
        end
    end
    return cases
end

open(joinpath(OUTPUT, "check.txt"), "w") do io
    rows = NamedTuple[]
    for (; kind, T, least, name, q) in instances()
        exact = Float64(first(heldReference(q).values))
        for (way, (verdict, products, by)) in checks(q, T)
            truth = exact > 0 ? :definite : :notConcave
            outcome = verdict === :open ? :open :
                      verdict === truth ? :right : :wrong
            push!(rows, (; kind, least, way, outcome, products))
            println(io, @sprintf(
                "%-24s %-10s %-22s λ %10.3e  %-20s %-10s %-6s by %s prod %d",
                kind, T, name, exact, way, verdict, outcome, by, products))
        end
        flush(io)
    end
    say(io, "== right / open / wrong, and products least / median / most")
    for kind in unique(row.kind for row in rows), least in LEAST,
        way in unique(row.way for row in rows)

        some = filter(r -> r.kind == kind && r.least == least && r.way == way,
                      rows)
        n(o) = count(r -> r.outcome === o, some)
        say(io, @sprintf("%-26s λ %7.0e %-20s %2d / %2d / %2d   %s", kind,
                         least, way, n(:right), n(:open), n(:wrong),
                         three([r.products for r in some])))
    end
end
