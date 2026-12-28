# The norms of a Lagrangian's rules that no parameter changes (developer
# notes §11): formed once at the Lagrangian's construction and kept by the
# rule object, and the norm bound of one of its quadratics with them.

# The norms that no parameter changes of every rule of the Lagrangian, by
# the rule object (`_RuleNorms`), formed once at its construction from its
# objective and its families' first representatives: the rules that every
# instance, compressed constraint and evaluation slot holds (copies and sums
# share their rules), and no update changes a rule, only its parameters.
# Every weight's ‖R₀‖ (the multipliers move the weights), and every port's
# norm that a bound or a coupling reads.
function _lagrangianRuleNorms(objective::Quadratic,
                              firsts::Vector{Quadratic}
                              )::IdDict{RulePart, _RuleNorms}
    # Each rule beside its first term, with the ports that carry couplings
    # in any of the quadratics.
    terms = IdDict{RulePart, Tuple{Any, AbstractArray, Vector{Int}}}()
    for q in Iterators.flatten(((objective,), firsts))
        q.rules === nothing && continue
        ports = _couplingPorts(q)
        for (r, term) in enumerate(q.rules)
            ϑ, like, coupled = get(terms, term.rule,
                                   (term.ϑ, _ruleLike(q, term), Int[]))
            terms[term.rule] = (ϑ, like, union(coupled, ports[r]))
        end
    end
    kept = IdDict{RulePart, _RuleNorms}()
    for (rule, (ϑ, like, ports)) in terms
        kept[rule] = _RuleNorms(rule, ϑ, like, ports; everyWeight = true)
    end
    return kept
end

# Each rule term's kept norms (`L.ruleNorms`), in term order: none for a rule
# the Lagrangian did not keep, whose norms are then formed as without them.
function _keptNorms(L::Lagrangian, q::Quadratic)::Vector{_RuleNorms}
    q.rules === nothing && return _RuleNorms[]
    return [get(() -> _RuleNorms(nothing, Union{Nothing, Real}[
                          nothing for _ in 2:portCount(term.rule)]),
                L.ruleNorms, _keptRule(term.rule)) for term in q.rules]
end

# The rule whose norms a term's rule reads: a realified rule's, the complex
# rule it wraps (a mixed slot's realification is made again after each
# assembly, its rules with it; the Lagrangian keeps the norms of the rules
# its quadratics hold).
_keptRule(rule::RulePart)::RulePart = rule
_keptRule(rule::_RealifiedRule)::RulePart = rule.rule

# normBound(q) of a quadratic of the Lagrangian (its objective, an instance,
# a compressed constraint or an evaluation slot's sum), its rules' norms read
# from the Lagrangian's kept ones: the same value bit for bit. A mixed one's
# through its realification, as normBound's.
_keptNormBound(L::Lagrangian, q::Quadratic;
               plan::Union{Nothing, BlockPlan} = nothing)::Real =
    isMixed(q) ? _keptNormBound(L, _realification(q);
                                plan = plan === nothing || _isChunked(plan) ?
                                       nothing : plan) :
                 _normBound(q, _pointwiseNorm(q); norms = _keptNorms(L, q),
                            plan)

# The rule parts' bound of `_evaluationScale` likewise (nothing without
# rule parts, where it reads none).
function _keptRulesBound(L::Lagrangian, q::Quadratic)::Union{Nothing, Real}
    q.rules === nothing && return nothing
    return _rulesNormBound(q; norms = _keptNorms(L, q))
end
