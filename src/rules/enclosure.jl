# The bracket of λ_min beside rule parts (developer notes §6, "A count
# beside rule parts"): the counts that steer a search, and the bracket from
# the eigenvector that the search finds, by Kato's and Temple's bound with
# one certified count. DirectEigen takes its bracket here
# (src/solve/direct/check.jl), and ShiftInvertDavidson its closing one
# (src/rules/shiftInvert.jl).

# A count that steers `search`, at the shift σ of a coupled system: the
# count with the rules' factorizations taken as exact. Beside it, at the
# same system and so without another factorization, the certified count is
# taken where the search needs it: at zero (`atZero`: the shift that was
# asked for was zero, where a singular block may have moved σ below it), for
# the count of negative eigenvalues, and, while the search has no margin,
# where the count is one. Returns the steering count, with the matrices that
# both formed again.
function _steeringCount!(search::_RuleSearch, compressed::_Compressed,
                         system::_CoupledSystem, σ;
                         atZero::Bool = iszero(σ))::_Count
    count = _inertiaCount(compressed, system; steering = true)
    search.error = maximum(system.errors; init = 0.0)
    search.several = count.low > 1
    (atZero || (count.value == 1 && search.margin === nothing)) ||
        return count
    certified = _inertiaCount(compressed, system)
    search.certified += 1
    atZero && (search.atZero = certified)
    search.margin === nothing && certified.low == certified.high == 1 &&
        (search.margin = σ)
    return _Count(count.value, count.low, count.high,
                  count.reformed + certified.reformed)
end

# A count at σ for a margin, certified where it is one: the shift at which
# exactly one eigenvalue certainly lies below (σ, or just below it where a
# rule block is singular there), or nothing. `search`'s margin becomes that.
# Without rule parts the count of the bordered system is the certified one
# as it is, and `search` takes the margin and whether it found several from
# it here.
function _marginAt!(search::_RuleSearch, systems::_ShiftedSystems,
                    σ)::Union{Nothing, Real}
    search.margin = nothing
    count = _countBelow(systems, σ; search)
    if systems.rules === nothing
        search.several = count.low > 1
        count.low == count.high == 1 && (search.margin = σ)
    end
    return search.margin
end

# The eigenvalue and the bracket of λ_min beside rule parts from the unit
# vector w that `search` found, on the quadratic as stored: the Rayleigh
# quotient θ of w, which bounds λ_min above, and below
#
#     θ − ρ²/(β − θ) ≤ λ_min,   ρ = ‖Aw − θw‖,
#
# for the search's margin β, each end widened by the allowance for θ's and
# ρ's rounding (`_ritzValues`, `_enclosed`) and rounded outward. Where the
# margin gives no lower end within the resolution of θ beyond the allowance
# (there is none, or it lies next to θ), one more certified count just above
# θ may give another; and where that does not serve either (a cluster
# closer than a count resolves), the lower end is a shift with a certified
# count of none, from the search's lower end `lo` outward (`_countedEnd`).
# Where there is none either it is `outer`, the lower end that the search
# started from, which no certified count stands behind: the bound on ‖A‖
# (`_ruleBracket`), rigorous where every rule bounds its norm
# (`operatorNormBound`) and an estimate otherwise. Returns λ = θ and the
# bracket in the working precision, w's residual ‖Aw − λw‖/‖A‖, the count of
# negative eigenvalues (certified, or nothing), and what was done: the margin
# and the allowance, whether the lower end is :enclosed, :counted or the
# :bound on ‖A‖, and the certified counts.
function _ruleEnclosure(systems::_ShiftedSystems, search::_RuleSearch,
                        w::AbstractVecOrMat, lo, outer)::NamedTuple
    RealT = real(eltype(systems.q))
    ritz = _storedRitz(systems, w)
    λ = RealT(first(ritz.θ))
    within = RealT(systems.method.tolerance) * max(abs(λ), systems.dMax) +
             2 * RealT(ritz.allowance)
    margin = search.margin
    lower, upper = _enclosedEnds(ritz, margin, RealT)
    by = :enclosed
    if !(λ - lower <= within)
        step = oftype(λ, _COUNTED_END.multiple *
                         max(search.error, Float64(_shiftNudge(systems, λ))))
        nearer = _marginAt!(search, systems, upper + step)
        other = first(_enclosedEnds(ritz, nearer, RealT))
        other > lower && ((lower, margin) = (other, nearer))
        if !(λ - lower <= within)
            counted = _countedEnd(systems, search, min(lo, λ), step, outer)
            other, kind = counted === nothing ? (outer, :bound) :
                          (counted, :counted)
            other > lower && ((lower, by) = (other, kind))
        end
    end
    negativeCount = 0
    if lower < 0
        search.atZero === nothing && _countBelow(systems, zero(RealT); search)
        negativeCount = _negativeCount(search.atZero, lower)
    end
    return (; λ, bracket = (lower, upper),
            residual = _ritzResidual(ritz, λ, systems.normA), negativeCount,
            enclosure = (; margin = by === :enclosed ? margin : nothing,
                         allowance = Float64(ritz.allowance), lower = by,
                         certifiedCounts = search.certified))
end

# The steps of a lower end that is counted: the first is `multiple` times
# what the rules' factorizations may be off by, each is twice the one
# before, and there are at most `steps` of them. Of 224 quadratics none was
# left open at 30, and a smaller multiple took more counts (developer notes
# §6, "A count beside rule parts").
const _COUNTED_END = (; multiple = 8, steps = 30)

# The first of the shifts σ, σ − step, σ − 3·step, … above `outer` below
# which a certified count finds no eigenvalue, as the shift at which that
# count was taken (`_countAt`), or nothing where none of them has one.
function _countedEnd(systems::_ShiftedSystems, search::_RuleSearch, σ, step,
                     outer)::Union{Nothing, Real}
    for _ in 0:_COUNTED_END.steps
        σ > outer || break
        search.certified += 1
        count, at = _countAt(systems, σ)
        _noneBelow(count) && return at
        σ -= step
        step *= 2
    end
    return nothing
end

# The ends of the enclosure from the Ritz values and the margin β
# (`_enclosed`), rounded outward to the working precision.
function _enclosedEnds(ritz::NamedTuple, β, ::Type{RealT}
                       )::Tuple{RealT, RealT} where {RealT<:Real}
    below, above = _extended(RealT) do
        ends = _enclosed(ritz, β, 0, 0)
        -ends.lo, ends.hi
    end
    return -_upperBound(RealT, below), _upperBound(RealT, above)
end

# ‖Aw − λw‖/‖A‖ for λ beside the Rayleigh quotient θ of w: the residual at θ
# is orthogonal to w.
_ritzResidual(ritz::NamedTuple, λ, normA)::Float64 =
    hypot(Float64(ritz.ρ), Float64(λ - first(ritz.θ))) / Float64(normA)

# The Rayleigh quotient of w, its residual and their allowance for the
# quadratic of `systems`, on the host: beside rule parts with the norms
# that the systems hold; without them from `given`, the quadratic whose
# solved form the systems' is, as it is stored (`_ritzValues`; a mixed
# one's realification, whose rows are the solved form's): the solved
# form's columns, on their bases, are right to ε of their terms, and the
# bracket is asked for more (developer notes §6, "The span of the given
# quadratic").
function _storedRitz(systems::_ShiftedSystems, w::AbstractVecOrMat,
                     given::Quadratic = systems.q)::NamedTuple
    stored = systems.rules === nothing ? given : systems.q
    _isOnDevice(stored) && (stored = _movedTo(eltype(stored)[], stored))
    systems.rules === nothing ||
        return _ruleRitzValues(stored, _onHost(w); systems.normA,
                               systems.rules.norms)
    return _ritzValues(_workingQuadratic(stored), _onHost(w);
                       systems.normA)
end

# `_ritzValues` beside rule parts: the Rayleigh–Ritz values of A on the span
# of w's columns, on the equalities' directions, the residual's norm off the
# span and the allowance, from the quadratic as stored (`_ruleStoredErrors`:
# the pointwise part and the factor groups in the wide type, and a rule's
# products in it where they can be had, `_wideProducts`, and in the working
# precision otherwise). The allowance is one sum's rounding, as the wall's
# parts take it (`_wallParts`): in the wide type at ‖A‖'s bound, and where a
# rule's products are the working precision's, in that at the rule parts'
# (its ε taken outside the wide computations: BigFloat's is that of the
# precision in force).
function _ruleRitzValues(q::Quadratic{T}, w::AbstractVecOrMat;
                         normA::Real = normBound(q), norms = nothing
                         )::NamedTuple where {T}
    own = _ownEqualities(q)
    none, bare = zeros(T, q.n), _explicitPart(q)
    working = eps(real(T))
    return _extended(real(T)) do
        X = extendedType(T).(reshape(w, q.n, :))
        V = first(columnQR(_onOwn(own, X)))
        AV = _onOwn(own, reduce(hcat, [
            .-_ruleStoredErrors(q, V[:, j], none; bare)
            for j in axes(V, 2)]))
        S = hermitianPart(multiply(V', AV))
        terms = 8 * (q.n + (own === nothing ? 0 : size(own.gram, 1)) + 10)
        allowance = terms * eps(real(eltype(V))) * normA
        all(term -> _wideProducts(term.rule), q.rules) || (allowance +=
            terms * working * _rulesNormBound(q; norms))
        (; θ = sort(hermitianEigenvalues(JuliaBackend(), S)),
         ρ = norm(AV .- multiply(V, S)), allowance = allowance * size(V, 2))
    end
end
