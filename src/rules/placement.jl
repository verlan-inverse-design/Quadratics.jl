# Rule terms in weighted sums and retractions (developer notes §11, with
# §4): the plan of a sum's rule terms, the terms that meet in one rule, and
# their parameters combined, fresh or in place. The sums themselves are in
# src/placement.jl.

# The rule terms of a sum: per container block, or range of blocks for a
# rule over variable fields (in block order), the members (term, rule term)
# placed there, which share one rule. A term's fields stay in order, and
# the blocks between two of them, which its parameter does not reach, are
# fields of the rule too, of its pixels (a lifted copy between x and the
# second field, beside the first); terms whose blocks overlap meet in one
# rule over the blocks of them all, each member's parameter at its own
# fields' ports (`_combinePlaced!`): x's rule beside a lifted family's over
# x and its variable fields is the rule over them all, x's parameter on x's
# ports alone. Such a rule is a port rule at port parameters, on blocks of
# one size, in a sum that is not mixed (`_checkFields`'s conditions).
function _rulePlan(quadratics, maps, layout::BlockLayout
                   )::Vector{Tuple{UnitRange{Int}, Vector{Tuple{Int, Int}}}}
    placed = Tuple{UnitRange{Int}, Int, Int}[]    # (blocks, term, rule term)
    for (t, q) in enumerate(quadratics), (r, term) in enumerate(something(
                                                       q.rules, ()))
        at = maps[t][term.blocks]
        blocks = first(at):last(at)
        (all(>(0), diff(at)) &&
         (at == blocks || allequal(layout.sizes[blocks]))) ||
            throw(ArgumentError(
                "a rule over variable fields keeps its blocks in order, " *
                "and the blocks between them are fields of its pixels: " *
                "term $t places $(_blocksName(term)) on the blocks $at of " *
                "the sum, of sizes $(layout.sizes[blocks])"))
        push!(placed, (blocks, t, r))
    end
    # Sorted by first block, then in term order: overlapping ranges are
    # then runs, each merged into the range of them all.
    sort!(placed; by = entry -> (first(entry[1]), entry[2], entry[3]))
    plan = Tuple{UnitRange{Int}, Vector{Tuple{Int, Int}}}[]
    for (blocks, t, r) in placed
        if !isempty(plan) && first(blocks) <= last(plan[end][1])
            members = plan[end][2]
            plan[end] = (first(plan[end][1]):max(last(plan[end][1]),
                                                 last(blocks)), members)
            push!(members, (t, r))
        else
            push!(plan, (blocks, [(t, r)]))
        end
    end
    for (blocks, members) in plan
        lead = _ruleTerm(quadratics, first(members))
        name = length(blocks) == 1 ? "block $(first(blocks))" :
                                     "blocks $blocks"
        for member in members
            _sameRule(lead.rule, _ruleTerm(quadratics, member).rule) ||
                throw(ArgumentError(
                    "the terms put different rules on $name of the sum; " *
                    "terms on one block must share their rule (the same " *
                    "object, or rules equal by ==), whose parameters then " *
                    "combine. Terms moved to a device one by one each " *
                    "carry a copy of the rule: move the rule once and build " *
                    "the terms with it, or define == for the rule"))
        end
        length(blocks) > 1 || continue
        _checkFields(layout, RuleTerm(blocks, lead.rule, lead.ϑ))
        all(member -> _ruleTerm(quadratics, member).ϑ isa PortParameter,
            members) || throw(ArgumentError(
            "the rule over variable fields on $name of the sum takes port " *
            "parameters"))
    end
    return plan
end

# The blocks of the sum that a member (term, rule term) of a rule part
# takes, its fields in order (`_rulePlan`).
_memberFields(plan::SumPlan, member::Tuple{Int, Int})::Vector{Int} =
    plan.maps[member[1]][_ruleTerm(plan.terms, member).blocks]

# Whether a rule part of the sum on `blocks` has a member on part of them
# alone, whose parameter goes at its fields' ports (`_combinePlaced!`).
_placesFields(plan::SumPlan, members, blocks::UnitRange{Int})::Bool =
    any(member -> _memberFields(plan, member) != blocks, members)

# The parameter a rule part of the sum is formed in, in S: the first
# member's kind (`_parameterAs`), or, for a part whose members take part of
# its blocks, a zero port parameter of its order (the rule's ports on each
# of its fields) on the first member's device.
function _sumParameter(::Type{S}, plan::SumPlan, members,
                       blocks::UnitRange{Int})::Any where {S}
    lead = _ruleTerm(plan.terms, first(members))
    _placesFields(plan, members, blocks) ||
        return _parameterAs(S, lead.ϑ, nothing)
    order = length(blocks) * portCount(lead.rule)
    zero = fill!(similar(lead.ϑ.blocks, S, size(lead.ϑ.blocks, 1), order,
                         order), 0)
    return PortParameter{S, typeof(zero)}(zero)
end

# The rule term of a member (term, rule term) of a sum's rule part; the
# first member's is the lead, whose rule the sum's term shares.
_ruleTerm(terms, (t, r)::Tuple{Int, Int})::RuleTerm = terms[t].rules[r]

# Whether an in-place sum forms a built-in parameter in fresh storage of the
# element type a new sum of type T forms it in (`_sumRules`: T, real on a
# diagonal) and copies it over, rounded once (`_copyParameter!`); a
# parameter of one's own is combined into dest by its own method, since the
# package cannot convert it.
(_freshParameter(ϑ::DiagonalParameter, ::Type{T})::Bool) where {T} =
    typeof(ϑ.weight) != real(T)
(_freshParameter(ϑ::PortParameter, ::Type{T})::Bool) where {T} =
    eltype(ϑ.blocks) != T
(_freshParameter(ϑ::ImproperParameter, ::Type{T})::Bool) where {T} =
    _freshParameter(ϑ.proper, T)
_freshParameter(ϑ, ::Type)::Bool = false

# A built-in parameter's values copied into one of its kind (another element
# type's, rounded once).
function _copyParameter!(dest::DiagonalParameter,
                         ϑ::DiagonalParameter)::DiagonalParameter
    dest.weight = ϑ.weight
    copyto!(dest.d, ϑ.d)
    return dest
end
_copyParameter!(dest::PortParameter, ϑ::PortParameter)::PortParameter =
    (copyto!(dest.blocks, ϑ.blocks); dest)
function _copyParameter!(dest::ImproperParameter,
                         ϑ::ImproperParameter)::ImproperParameter
    _copyParameter!(dest.proper, ϑ.proper)
    dest.K = size(dest.K) == size(ϑ.K) ? copyto!(dest.K, ϑ.K) :
                                         _copyAs(eltype(dest.K), ϑ.K, dest.K)
    return dest
end
# A sum without an improper part into a parameter with one, emptied.
function _copyParameter!(dest::ImproperParameter, ϑ)::ImproperParameter
    _copyParameter!(dest.proper, ϑ)
    isempty(dest.K) || (dest.K = similar(dest.K, 0, 0, 0))
    return dest
end

# A rule term with the fields it keeps where `map` sends each block to its
# place, 0 for a block that leaves (at least one kept): on the blocks they
# go to, adjacent and in order, its rule shared; its parameter copied, or,
# where some of its fields leave, their ports' rows and columns removed
# (`_keptFields`), the cross terms with them through the rule being the
# caller's (retract moves them into b, `_fixedLinear`).
function _keptTerm(map::AbstractVector{<:Integer}, term::RuleTerm)::RuleTerm
    at = map[term.blocks]
    kept = findall(>(0), at)
    placed = at[kept]
    blocks = first(placed):last(placed)
    placed == blocks || throw(ArgumentError(
        "a rule over variable fields keeps its blocks adjacent and in " *
        "order; $(_blocksName(term)) go to the blocks $placed"))
    length(kept) == length(term.blocks) &&
        return RuleTerm(blocks, term.rule, copy(term.ϑ))
    return RuleTerm(blocks, term.rule,
                    _keptFields(term.ϑ, portCount(term.rule), kept))
end

# A port parameter of a rule over variable fields restricted to the fields
# `kept` (in order): their ports' rows and columns, port j of field f at
# (f − 1)r + j, copied block by block (ranges: no gather on a device).
function _keptFields(ϑ::PortParameter, r::Integer,
                     kept::AbstractVector{<:Integer})::PortParameter
    m, order = size(ϑ.blocks, 1), length(kept) * r
    blocks = similar(ϑ.blocks, m, order, order)
    for (a, f) in enumerate(kept), (b, g) in enumerate(kept)
        view(blocks, :, (a - 1) * r .+ (1:r), (b - 1) * r .+ (1:r)) .=
            view(ϑ.blocks, :, (f - 1) * r .+ (1:r), (g - 1) * r .+ (1:r))
    end
    return PortParameter{eltype(blocks), typeof(blocks)}(blocks)
end

# The rule terms of the sum: on each block the shared rule with the
# parameter Σₜ αₜϑₜ, formed in the sum's element type T.
function _sumRules(α, plan::SumPlan,
                   ::Type{T})::Union{Nothing, Vector{<:RuleTerm}} where {T}
    isempty(plan.rules) && return nothing
    return map(plan.rules) do (blocks, members)
        lead = _ruleTerm(plan.terms, first(members))
        # A complex block of a mixed sum keeps its parameter in Complex{T}.
        ϑ = _sumParameter(_isComplexBlock(plan.layout, first(blocks)) ?
                          complex(T) : T, plan, members, blocks)
        RuleTerm(blocks, lead.rule,
                 _combineMembers!(ϑ, α, plan, members, blocks))
    end
end

# ϑ = Σₜ αₜϑₜ over the members (term, rule term) of a rule part of the sum,
# by the parameter's own combineParameters!; returns ϑ. Where ϑ or a
# member's parameter is improper (a complex block of a mixed sum), all are
# combined as improper ones, those without an improper part with an empty
# one, and ϑ returned as one (a new one where ϑ was proper, which an
# in-place sum's dest never is: `_checkDestination`).
function _combineMembers!(ϑ, α, plan::SumPlan, members,
                         blocks::UnitRange{Int})::Any
    _placesFields(plan, members, blocks) &&
        return _combinePlaced!(ϑ, α, plan, members, blocks)
    sources = [_ruleTerm(plan.terms, member).ϑ for member in members]
    if ϑ isa ImproperParameter ||
       any(source -> source isa ImproperParameter, sources)
        ϑ isa ImproperParameter ||
            (ϑ = _withoutImproper(ϑ, _complexArrayLike(ϑ, nothing)))
        sources = [source isa ImproperParameter ? source :
                   _withoutImproper(source, ϑ.K) for source in sources]
    end
    combineParameters!(ϑ, [α[t] for (t, _) in members], sources)
    return ϑ
end

# ϑ = Σₜ αₜϑₜ for a rule part of the sum over the variable fields `blocks`
# whose members take part of them (`_placesFields`): each member's port
# parameter added at its own fields' ports, port j of the part's field f
# at (f − 1)r + j, zero where no member reaches (developer notes §11, "The
# rule over variable fields"): in one block where the member's fields are
# adjacent, and otherwise each pair of its fields' block at theirs (a
# lifted copy between x and a field beyond the first); returns ϑ.
function _combinePlaced!(ϑ::PortParameter, α, plan::SumPlan, members,
                         blocks::UnitRange{Int})::PortParameter
    fill!(ϑ.blocks, 0)
    r = size(ϑ.blocks, 2) ÷ length(blocks)
    ports(f::Integer)::UnitRange{Int} = (f - first(blocks)) * r .+ (1:r)
    for member in members
        source = _ruleTerm(plan.terms, member).ϑ
        at = _memberFields(plan, member)
        if at == first(at):last(at)
            span = (first(at) - first(blocks)) * r .+ (1:(length(at) * r))
            view(ϑ.blocks, :, span, span) .+= α[member[1]] .* source.blocks
            continue
        end
        for (a, f) in enumerate(at), (b, g) in enumerate(at)
            view(ϑ.blocks, :, ports(f), ports(g)) .+=
                α[member[1]] .* view(source.blocks, :, (a - 1) * r .+ (1:r),
                                     (b - 1) * r .+ (1:r))
        end
    end
    return ϑ
end
