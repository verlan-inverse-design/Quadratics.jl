# The default methods by the structure (developer notes §11, "Defaults by
# structure"): the solve and the definite check that `solve(q)`,
# `definiteCheck(q)` and a Lagrangian take where none is given.

# The default definite check by the structure (developer notes §11,
# "Defaults by structure"): DirectEigen, unless the direct counts fail for a
# rule, and then CertifiedDavidson. definiteCheck(q) asks of q: a rule
# known only by its products, or on a mixed quadratic a complex block's
# rule that factors proper parameters only where the realification's
# reduced parameter is improper and the forced rows cannot keep it proper
# within DirectEigen's ruleSchurLimit (§11, "The routes" and "Counts at an
# improper reduced parameter"; the test of `_checkCountable`). A rule over
# variable fields takes PreconditionedLanczos so far (`_overFields`), and
# so does a quadratic held to equalities beside rule parts, where the
# methods by products hold them and the others refuse (`_heldBesideRules`).
_defaultEigenMethod(q::Quadratic)::EigenMethod =
    _overFields(q) || _heldBesideRules(q) ?
        PreconditionedLanczos(eltype(q)) :
    _countsFail(q) ? CertifiedDavidson(eltype(q)) : DirectEigen(eltype(q))

# The default solve by the structure: the direct solve, and conjugate
# gradients for a quadratic held to equalities beside rule parts, which
# the direct solve refuses (developer notes §7, "Equalities by products",
# beside rule parts; decided by Sean on 2026-12-21).
_defaultSolveMethod(q::Quadratic)::SolveMethod =
    _heldBesideRules(q) ? ConjugateGradient(eltype(q)) :
                          DirectSolve(eltype(q))

# Whether q is held to equalities beside rule parts; for a Lagrangian,
# whether its objective is, its own rule parts or a family's.
_heldBesideRules(q::Quadratic)::Bool =
    _hasEqualities(q) && q.rules !== nothing
_heldBesideRules(objective::Quadratic, families::AbstractVector)::Bool =
    _hasEqualities(objective) &&
    (objective.rules !== nothing ||
     any(family -> family isa ConstraintFamily &&
                   family.representative.rules !== nothing, families))

# A Lagrangian's default solve: a direct solve that takes no counts beyond
# its own at zero, and conjugate gradients where its objective is held to
# equalities beside rule parts.
function _defaultSolveMethod(objective::Quadratic{T},
                             families::AbstractVector
                             )::SolveMethod where {T}
    _heldBesideRules(objective, families) && return ConjugateGradient(T)
    return DirectSolve(T; statusCounts = false)
end

# Whether q has a rule over variable fields, which only the methods that
# need its products alone take so far (`_termBlock`): its default check is
# PreconditionedLanczos, which bounds λ_min below.
_overFields(q)::Bool =
    q isa Quadratic && q.rules !== nothing &&
    any(term -> length(term.blocks) > 1, q.rules)

# A Lagrangian's, from its objective and its families' representatives,
# before any slot exists: a rule known only by its products, or one that
# factors proper parameters only on a complex block of a mixed objective's
# layout, where a slot's eliminations (the objective's couplings beside a
# family's rule) can leave its parameter improper, whatever the pixels, and
# the rows that would keep it proper are not known before a slot is
# assembled (a Lagrangian given DirectEigen counts within its
# ruleSchurLimit).
function _defaultEigenMethod(objective::Quadratic{T},
                             families::AbstractVector)::EigenMethod where {T}
    placed = Any[(objective, nothing)]
    for family in families
        family isa ConstraintFamily &&
            push!(placed, (family.representative, family.into))
    end
    fails = any(placed) do (q, into)
        (q isa Quadratic && q.rules !== nothing) || return false
        return any(q.rules) do term
            hasRuleFactorization(term.rule) || return true
            block = into === nothing ? first(term.blocks) :
                                       into[first(term.blocks)]
            return isMixed(objective) && !hasImproperFactorization(term.rule) &&
                   blockField(objective, block) === :complex
        end
    end
    (any(((q, _),) -> _overFields(q), placed) ||
     _heldBesideRules(objective, families)) &&
        return PreconditionedLanczos(T)
    return fails ? CertifiedDavidson(T) : DirectEigen(T)
end

# Whether the direct counts of q fail for one of its rules: one without a
# factorization, or on a mixed quadratic a complex block's rule that factors
# proper parameters only, at a realification whose reduced parameter there
# may be improper (`_factorsEverywhere`) and the forced rows cannot keep it
# proper within the default ruleSchurLimit (`_countsServe`).
function _countsFail(q::Quadratic)::Bool
    q.rules === nothing && return false
    any(term -> !hasRuleFactorization(term.rule), q.rules) && return true
    (isMixed(q) &&
     any(term -> _isComplexBlock(q.layout, first(term.blocks)) &&
                 !hasImproperFactorization(term.rule), q.rules)) ||
        return false
    return !_countsServe(_realification(q),
                         DirectEigen(eltype(q)).ruleSchurLimit)
end
