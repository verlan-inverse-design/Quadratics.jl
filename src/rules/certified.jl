# The definite check certified both ways from products (developer notes §11,
# "Defaults by structure"): a search for λ_min from above, whose negative
# Rayleigh quotient stands, then a certificate of the lower bound, by
# default the split certificate from its own start; and the default definite
# check, chosen by the structure. The type (CertifiedDavidson) is in
# src/types.jl.

"""
    CertifiedDavidson(T = Float64; search = TwoPathDavidson(T),
                      certificate = SplitLanczos(T))
    CertifiedDavidson(search, certificate)

The definite check certified both ways from products, in two stages: the
default of [`definiteCheck`](@ref) and of a [`Lagrangian`](@ref)'s
`eigenMethod` where a rule is known only by its products (no
factorization, [`hasRuleFactorization`](@ref)), or on a mixed layout
factors proper parameters only where its reduced parameter is improper,
since `DirectEigen`'s counts need a factorization of every rule there
(developer notes §11, "Defaults by structure"). `search`
([`TwoPathDavidson`](@ref)) runs first. Its λ is a Rayleigh quotient, so a
λ ≤ 0 stands as it is: a negative one certifies a
negative eigenvalue (on a Lagrangian's slot the label `:violated`), and
nothing is left to certify, as where the search bounded λ_min below itself.
Otherwise `certificate` bounds λ_min below: by default
[`SplitLanczos`](@ref) from its own start, whose lower end is certified
outright (the split certificate seeds its cluster with a warm start's
directions, which the search's vector would only duplicate: on the photonic
toy's graded instances up to 11 times the products; developer notes §11).
The result takes the lower of the two stages' λ, with its vector, residual
and status, as the bracket's upper end, and the better of their lower
ends. A definite A is certified (`:verified`), a negative eigenvalue the
search missed is found, and a lower end at or below zero under a positive
λ certifies neither sign (`:unverified`, as the search alone). `iterations`
and `products` are both stages', and `details` holds the search's own (a
`TwoPathDavidson`'s `verificationSteps`, `ruleMargin` and `ruleVector`,
which a program hands to its next check as a start, `definiteCheck!`'s
`ruleVector`), `searchProducts`, the certificate's result as `certificate`
(`nothing` where the search's λ stood), and a split certificate's `split`,
by which [`certificates`](@ref) bounds the dual's correction. Either stage
may be another eigenvalue method: the search takes the caller's
`warmStart`, the certificate its own start.
"""
CertifiedDavidson(T::Type{<:Number} = Float64;
                  search = TwoPathDavidson(T),
                  certificate = SplitLanczos(T))::CertifiedDavidson =
    CertifiedDavidson(search, certificate)

function _definiteCheck(method::CertifiedDavidson, q::Quadratic, warmStart,
                        rng, workspace::Workspace)::EigenResult
    search = _checkedDefiniteCheck(q, method.search, warmStart, rng,
                                   _subWorkspace(workspace, :certifiedSearch),
                                   nothing)
    # A Rayleigh quotient at or below zero, or a lower end the search
    # certified itself (a handover to Lanczos): nothing more to certify.
    (search.w === nothing || !(search.λ > 0) || search.bracket[1] > 0) &&
        return _withStages(search, search, nothing)
    return _certified(method.certificate, method, q, search, rng,
                      _subWorkspace(workspace, :certifiedCertificate))
end

# An eigenvalue method as the certificate, from its own start (the cold
# start of developer notes §11, "Defaults by structure").
function _certified(stage::EigenMethod, ::CertifiedDavidson, q::Quadratic,
                    search::EigenResult, rng,
                    workspace::Workspace)::EigenResult
    certificate = _checkedDefiniteCheck(q, stage, nothing, rng, workspace,
                                        nothing)
    lower = certificate.λ !== nothing && certificate.λ < search.λ
    return _withStages(lower ? certificate : search, search, certificate)
end

# The composite's result: λ, the vector, its residual and status from
# `best`, the bracket's lower end the better of the stages' (the search's
# alone without a certificate), both stages' counts, and the search's
# details with the certificate's.
function _withStages(best::EigenResult, search::EigenResult,
                     certificate::Union{Nothing, EigenResult})::EigenResult
    lower = certificate === nothing ? search.bracket[1] :
            max(search.bracket[1], certificate.bracket[1])
    details = (; search.details..., searchProducts = search.products,
               certificate)
    if certificate !== nothing && haskey(certificate.details, :split)
        details = (; details..., split = certificate.details.split)
    end
    stages(f) = certificate === nothing ? f(search) :
                                          f(search) + f(certificate)
    return EigenResult(best.λ, best.w, best.residual, best.status,
                       stages(r -> r.iterations), stages(r -> r.products),
                       best.negativeCount,
                       certificate === nothing ? search.factorizationError :
                       max(search.factorizationError,
                           certificate.factorizationError),
                       best.coreRank, (lower, best.λ), details)
end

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
