# A rule known by its products alone, with every column that the rule
# multiplies counted in the rule itself: the merged solve's rule point
# solves the rule block by MINRES, whose products its result leaves out
# (`products` there counts those with A). Rule blocks of 30 and 200 pixels
# beside blocks of 20 and 16 rows, three factored columns across the blocks
# with cores up to 1e10 or of one, two equalities; no preconditioner. The
# errors at 30 pixels are against the dense reference; at 200, whose
# reference is out of reach, the distance from the rule point's solution.
# The table splits the quadratics by whether the elimination found a
# direction of negative curvature, at whose cores of one the conjugate
# gradients on A find one too.
include(joinpath(@__DIR__, "common.jl"))
using Quadratics: OperatorRule, RuleTerm

# DenseRule's product, norm and diagonal, with the columns multiplied.
struct CountingRule{TR} <: OperatorRule
    rule::TR
    columns::Base.RefValue{Int}
end
function Quadratics.applyOperator!(Y, rule::CountingRule, X)
    rule.columns[] += size(X, 2)
    return Quadratics.applyOperator!(Y, rule.rule, X)
end
Quadratics.operatorNormBound(rule::CountingRule) =
    Quadratics.operatorNormBound(rule.rule)
Quadratics.operatorDiagonal(rule::CountingRule) =
    Quadratics.operatorDiagonal(rule.rule)

# (For the dense reference of test/helpers.jl.)
denseRule(rule::CountingRule, ϑ, TB) = denseRule(rule.rule, ϑ, TB)

# The quadratic and its counting rule, the diagonal shifted past the rule's
# norm (that of its random matrix, about 2√m) for definiteness.
function aloneCase(T, m, stiff, seed)::Tuple
    extra = sizes -> [
        LowRank(rnd(MersenneTwister(77), T, sum(sizes), 3),
                rnd(MersenneTwister(78), T, 3),
                Matrix{T}(Diagonal([stiff, sqrt(stiff), 1.0]))),
        Quadratics.Equalities(rnd(MersenneTwister(79), T, sum(sizes), 2),
                              rnd(MersenneTwister(80), T, 2))]
    q = ruleQuadratic(MersenneTwister(seed), T; m, n₂ = 20, n₃ = 16,
                      shift = 4 * sqrt(m), factorization = false, extra)
    term = only(q.rules)
    rule = CountingRule(term.rule, Ref(0))
    return Quadratic{T}(q.n; q.c, q.b, q.lowRank, D = q.D.diag, q.couplings,
                        blockSizes = q.layout.sizes, completeSquares = false,
                        rules = RuleTerm(1, rule, term.ϑ)), rule.columns
end

ways(q, T) = [
    "cg" => () -> solve(q; method = ConjugateGradient(T)),
    "rule point" => () -> solve(q; method = DirectSolve(T; merged = true)),
    "complement" => () -> complementSolve(q)]

open(joinpath(OUTPUT, "alone.txt"), "w") do io
    rows = NamedTuple[]
    for m in (30, 200), stiff in (1.0, 1e10), T in (Float64, ComplexF64),
        seed in 1:4

        q, columns = aloneCase(T, m, stiff, seed)
        found = Dict{String, Any}()
        for (way, run) in ways(q, T)
            columns[] = 0
            found[way] = (run(), columns[])
        end
        reference = m == 30 ? onS(heldReference(q)) :
                    big.(first(found["rule point"]).x)
        for (way, _) in ways(q, T)
            r, taken = found[way]
            definite = found["complement"][1].status === :converged
            push!(rows, (; m, stiff, way, definite, r.status, r.products,
                         taken,
                         err = mergedError(vec(r.x), reference, T)))
            println(io, "$T seed $seed ", rows[end])
        end
        flush(io)
    end
    say(io, "== converged/all; error/ε; products reported; columns that " *
            "the rule multiplied (least / median / most)")
    for m in (30, 200), stiff in (1.0, 1e10), definite in (true, false),
        (way, _) in ways(nothing, Float64)

        some = filter(r -> r.m == m && r.stiff == stiff && r.way == way &&
                           r.definite == definite, rows)
        isempty(some) && continue
        say(io, @sprintf("m %3d cores to %7.0e A %-11s %-11s %d/%d  %-28s \
                         %-16s %s", m, stiff,
                         definite ? "definite" : "indefinite", way,
                         count(r -> r.status === :converged, some),
                         length(some), three([r.err for r in some]),
                         three([r.products for r in some]),
                         three([r.taken for r in some])))
    end
end
