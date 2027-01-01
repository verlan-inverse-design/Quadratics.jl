# The instances and references of this folder's tests and measurements: the
# package's own test helpers (test/helpers.jl), its stress campaign's
# quadratics with rule parts and its photonic shape of a mixed one, and
# rules that count what is asked of them.

const TREE = normpath(joinpath(@__DIR__, "..", ".."))
let runner = readlines(joinpath(TREE, "test", "runtests.jl"))
    stop = findfirst(startswith("include(\"helpers.jl\")"), runner)
    include_string(Main, join(runner[1:stop-1], "\n"))
end
include(joinpath(TREE, "test", "helpers.jl"))
let stress = read(joinpath(TREE, "test", "test_stress.jl"), String)
    # `ruleStressCase(seed, T)` alone, as it stands there.
    from = first(findfirst("function ruleStressCase", stress))
    to = last(findnext("\nend\n", stress, from))
    include_string(Main, stress[from:to])
end
let mixed = read(joinpath(TREE, "test", "test_mixedRules.jl"), String)
    from = first(findfirst("function photonicData", mixed))
    to = last(findnext("\nend\n", mixed, from))
    include_string(Main, mixed[from:to])
end
include("mergedRuleBlocks.jl")
import Quadratics as Quad
using .MergedRuleBlocks: ruleBlockPoint, pointSolve, pointCount, columnsPoint

# =============================================================================
# Rules that count what is asked of them
# =============================================================================

# What a rule was asked: its factorizations, the columns solved through
# them, the columns of its products, and the shifts it was factored at.
mutable struct Tally
    factorizations::Int
    solves::Int
    products::Int
    shifts::Vector{Float64}
end
Tally()::Tally = Tally(0, 0, 0, Float64[])
function reset!(t::Tally)::Tally
    t.factorizations = t.solves = t.products = 0
    empty!(t.shifts)
    return t
end

# A rule around another that tallies; it answers everything as its inner
# rule does, products in the wide type too.
struct TallyOperator{TR} <: Quad.OperatorRule
    inner::TR
    tally::Tally
end
struct TallyPorts{TR} <: Quad.PortRule
    inner::TR
    tally::Tally
end
const TallyRule = Union{TallyOperator, TallyPorts}
tallied(rule::Quad.OperatorRule, tally::Tally)::TallyOperator =
    TallyOperator(rule, tally)
tallied(rule::Quad.PortRule, tally::Tally)::TallyPorts =
    TallyPorts(rule, tally)

struct TallyFactorization{F}
    inner::F
    tally::Tally
end

function Quad.applyOperator!(Y, rule::TallyOperator, X)
    rule.tally.products += size(X, 2)
    return Quad.applyOperator!(Y, rule.inner, X)
end
function Quad.applyPort!(Y, rule::TallyPorts, j, X)
    j == 2 && (rule.tally.products += size(X, 2))
    return Quad.applyPort!(Y, rule.inner, j, X)
end
Quad.applyPortAdjoint!(Y, rule::TallyPorts, j, X) =
    Quad.applyPortAdjoint!(Y, rule.inner, j, X)
Quad.portCount(rule::TallyPorts) = Quad.portCount(rule.inner)
Quad.portNormBound(rule::TallyPorts, j::Integer) =
    Quad.portNormBound(rule.inner, j)
Quad.operatorNormBound(rule::TallyOperator) =
    Quad.operatorNormBound(rule.inner)
Quad.hasRuleFactorization(rule::TallyRule) =
    Quad.hasRuleFactorization(rule.inner)
Quad.hasImproperFactorization(rule::TallyRule) =
    Quad.hasImproperFactorization(rule.inner)
Quad.hasImproperPreconditioner(rule::TallyRule) =
    Quad.hasImproperPreconditioner(rule.inner)
Quad.rulePreconditioner(rule::TallyOperator, ϑ, σ) =
    Quad.rulePreconditioner(rule.inner, ϑ, σ)
Quad.rulePreconditioner(rule::TallyPorts, ϑ, σ) =
    Quad.rulePreconditioner(rule.inner, ϑ, σ)
function Quad.ruleFactorization(rule::TallyRule, ϑ, σ)
    rule.tally.factorizations += 1
    push!(rule.tally.shifts, Float64(σ))
    return TallyFactorization(Quad.ruleFactorization(rule.inner, ϑ, σ),
                              rule.tally)
end
function LinearAlgebra.ldiv!(Y, F::TallyFactorization, X)
    F.tally.solves += size(X, 2)
    return ldiv!(Y, F.inner, X)
end
Quad.ruleInertia(F::TallyFactorization) = Quad.ruleInertia(F.inner)
Quad.perturbedPivots(F::TallyFactorization) = Quad.perturbedPivots(F.inner)
Quad.backwardError(F::TallyFactorization) = Quad.backwardError(F.inner)
Quad._wideProducts(rule::TallyRule)::Bool = Quad._wideProducts(rule.inner)
Quad._ruleEltype(rule::TallyRule)::Type = Quad._ruleEltype(rule.inner)
denseRule(rule::TallyRule, ϑ, W = nothing) = denseRule(rule.inner, ϑ, W)
portMatrix(rule::TallyRule, j, W = nothing) = portMatrix(rule.inner, j, W)

# The dense form of a rule without its factorization, or with one that
# reports a perturbed pivot, is its inner rule's.
denseRule(rule::PerturbingRule, ϑ, W = nothing) = denseRule(rule.inner, ϑ, W)
denseRule(rule::Quad._WithoutFactorization, ϑ, W = nothing) =
    denseRule(rule.rule, ϑ, W)

# q with its rules tallied, and the tally that they share.
function withTally(q::Quadratic{T})::Tuple{Quadratic, Tally} where {T}
    tally = Tally()
    rules = [RuleTerm(term.blocks, tallied(term.rule, tally), term.ϑ)
             for term in q.rules]
    return Quadratic{T}(q, q.c, q.b, q.D, q.lowRank, q.couplings, q.offsets,
                        rules), tally
end

# =============================================================================
# The instances
# =============================================================================

# q with the package side's diagonal entries (all but the rule blocks')
# replaced by `entry(i, dᵢ)`, whatever else it has unchanged.
function withPackageDiagonal(entry, q::Quadratic{T})::Quadratic where {T}
    d = copy(q.D.diag)
    onRules = falses(q.n)
    for term in q.rules, block in term.blocks
        onRules[Quad.blockRange(q.layout, block)] .= true
    end
    for i in findall(.!onRules)
        d[i] = entry(i, d[i])
    end
    return Quadratic(q.n; c = q.c, b = q.b, D = d,
                     lowRank = q.lowRank, couplings = q.couplings,
                     blockSizes = q.layout.sizes, rules = q.rules,
                     completeSquares = false)
end

# The tests' shapes (RULE_SHAPES) at the shifts 0 and 6, one generator.
testQuadratics(T, seed::Integer)::Vector =
    (rng = Xoshiro(seed);
     [ruleQuadratic(rng, T; shape..., shift) for shape in RULE_SHAPES
      for shift in (0.0, 6.0)])

# The stress campaign's quadratics that have a factorization.
stressQuadratics(T, seeds)::Vector =
    [q for q in (ruleStressCase(seed, T) for seed in seeds)
     if all(term -> hasRuleFactorization(term.rule), q.rules)]

# The tests' shapes with a package diagonal whose entries are small: each,
# with probability one half, 10^-u of its sign with u uniform in [0, 18],
# and one in eight of those zero. The package's own families put next to no
# row in the small set at a shift of zero; this one does.
function smallQuadratics(T, seed::Integer)::Vector
    rng = Xoshiro(seed)
    entry(i, d) = rand(rng, Bool) ? d :
                  rand(rng, 1:8) == 1 ? zero(d) :
                  oftype(d, copysign(10.0^(-18rand(rng)), d))
    return [withPackageDiagonal(entry, q) for q in testQuadratics(T, seed)]
end

# The spectrum of 𝒫 or of A in BigFloat, from the stored parts.
spectrum(A::AbstractMatrix)::Vector{BigFloat} =
    sort(real.(hermitianEigen(JuliaBackend(), (A + A') / 2)[1]))
exactValues(q)::Vector{BigFloat} = spectrum(denseRuleA(q; W = BigFloat))

# ‖x − x★‖ in units of ε‖x★‖.
roundings(x, exact, T)::Float64 =
    all(isfinite, x) ? Float64(norm(big.(Array(x)) - exact) / norm(exact) /
                               eps(real(T))) : Inf
