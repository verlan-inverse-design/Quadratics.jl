# Complex rules on mixed quadratics (developer notes §11 and §3): the
# improper parameter that eliminating real coordinates into a
# complex rule produces, the widely-linear products with it, and the real
# rule that a complex rule is in a mixed quadratic's realification. The
# types (ImproperParameter, _RealifiedRule and what it returns) are in
# src/types.jl.
#
# A complex rule on a complex block of m coordinates acts on the realified
# rows of the block, 2m of them, interleaved: its realification gathers the
# complex coordinates of the rows, applies the rule, and writes back real and
# imaginary parts. Every structural method of a mixed quadratic runs on its
# realification, a real quadratic, so the rule's products, preconditioner and
# factorization serve the real algorithms through these views. Eliminating a
# real coordinate into the rule's ports leaves a conjugate-linear part per
# pixel, K: the real-linear operator Θx + Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘ conj(Lₗx)).

# =============================================================================
# The improper parameter
# =============================================================================

function ImproperParameter(ϑ, K::AbstractArray{<:Number, 3}
                           )::ImproperParameter
    ϑ isa ImproperParameter && throw(ArgumentError(
        "an ImproperParameter's proper part is the rule's own parameter"))
    m, r, r₂ = size(K)
    r == r₂ || throw(DimensionMismatch(
        "an improper part is m × r × r; got $(size(K))"))
    m == parameterSize(ϑ) || throw(DimensionMismatch(
        "the improper part has $m pixels; the parameter has " *
        "$(parameterSize(ϑ))"))
    for j in 1:r, l in j+1:r
        view(K, :, j, l) == view(K, :, l, j) || throw(ArgumentError(
            "an improper part must be symmetric at every pixel " *
            "(K[i, j, l] = K[i, l, j]); entry ($j, $l) is not"))
    end
    S = complex(float(real(promote_type(_parameterEltype(ϑ), eltype(K)))))
    values = similar(K, S, size(K))
    values .= K
    return ImproperParameter{typeof(ϑ), typeof(values)}(copy(ϑ), values)
end

ImproperParameter(ϑ)::ImproperParameter =
    _withoutImproper(copy(ϑ), _complexArrayLike(ϑ, nothing))

parameterSize(ϑ::ImproperParameter)::Int = parameterSize(ϑ.proper)
parameterArrays(ϑ::ImproperParameter)::Tuple =
    (_collectArrays!(AbstractArray[], parameterArrays(ϑ.proper))..., ϑ.K)

# Updates on ports go into the proper part, as for the rule's own parameter;
# the improper part takes the eliminations' conjugate-linear updates
# (`_absorbImproper!`).
absorbsPorts(ϑ::ImproperParameter, ports::Tuple)::Bool =
    absorbsPorts(ϑ.proper, ports)

function absorb!(ϑ::ImproperParameter, j::Integer, l::Integer,
                 values::AbstractVector)::ImproperParameter
    absorb!(ϑ.proper, j, l, values)
    return ϑ
end

function combineParameters!(dest::ImproperParameter, α::AbstractVector,
                            sources::AbstractVector)::ImproperParameter
    combineParameters!(dest.proper, α, [source.proper for source in sources])
    if all(source -> isempty(source.K), sources)
        isempty(dest.K) || (dest.K = similar(dest.K, 0, 0, 0))
        return dest
    end
    shape = size(first(filter(source -> !isempty(source.K), sources)).K)
    aliased = any(source -> Base.mightalias(dest.K, source.K), sources)
    K = aliased || size(dest.K) != shape ? similar(dest.K, shape) : dest.K
    fill!(K, 0)
    for (αₜ, source) in zip(α, sources)
        isempty(source.K) || (K .+= αₜ .* source.K)
    end
    dest.K = K
    return dest
end

Base.copy(ϑ::ImproperParameter)::ImproperParameter =
    ImproperParameter{typeof(ϑ.proper), typeof(ϑ.K)}(copy(ϑ.proper),
                                                      copy(ϑ.K))

function Adapt.adapt_structure(to, ϑ::ImproperParameter)::ImproperParameter
    proper, K = adapt(to, ϑ.proper), adapt(to, ϑ.K)
    return ImproperParameter{typeof(proper), typeof(K)}(proper, K)
end

function Base.show(io::IO, ϑ::ImproperParameter)::Nothing
    print(io, "ImproperParameter(", ϑ.proper,
          isempty(ϑ.K) ? ", no improper part)" :
          ", K over $(size(ϑ.K, 2)) ports)")
    return nothing
end

"""
    hasImproperFactorization(rule)

Whether the rule's [`ruleFactorization`](@ref) accepts an
[`ImproperParameter`](@ref): a trait, `false` by default. The factorization
then factors the realified operator, real-linear on the rule's complex
block: `ldiv!` solves R(ϑ)x + Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘ conj(Lₗx)) − σx = b for
complex vectors, and [`ruleInertia`](@ref) counts in real dimensions
(summing to 2m). A rule that can factor its form only at proper parameters
leaves it `false`: a mixed quadratic's direct methods then solve its block
by MINRES where the reduced parameter is improper, and count only where it
is proper (developer notes §11). FDFD's augmented system, realified,
factors improper parameters; the reference rules do, from their dense
realified matrices, when they factor at all.
"""
hasImproperFactorization(::RulePart)::Bool = false

"""
    hasImproperPreconditioner(rule)

Whether the rule's [`rulePreconditioner`](@ref) accepts an
[`ImproperParameter`](@ref): a trait, `false` by default, which a rule sets
when it has a method for one. The preconditioner then approximates
|R̂ − σ|⁻¹ for the realified operator R̂ of the improper parameter, as a
positive definite map on complex vectors (`ldiv!`, real-linear: positive
definite for the real inner product Re⟨x, y⟩). Without it, a complex rule
on a mixed quadratic is preconditioned at the proper part of an improper
parameter (MINRES on its block, the iterative methods' rule rows), which
ignores K: a rule with a strong preconditioner, a volume integral's above
all, gains by giving one that sees K (developer notes §11). It is apart
from [`hasImproperFactorization`](@ref): a rule that factors improper
parameters may precondition at proper ones only. The reference rules take
improper parameters in each of their preconditioners.
"""
hasImproperPreconditioner(::RulePart)::Bool = false

# The parameter converted to a quadratic's element type T (complex parts
# in Complex{real(T)}), as a copy on the device of `like`, as `_parameterAs`
# converts the rule's own.
function _parameterAs(::Type{T}, ϑ::ImproperParameter,
                      like)::ImproperParameter where {T}
    proper = _parameterAs(_isRealParameter(ϑ.proper) ? T : complex(T),
                          ϑ.proper, like)
    K = _copyAs(complex(real(T)), ϑ.K, like === nothing ? ϑ.K : like)
    return ImproperParameter{typeof(proper), typeof(K)}(proper, K)
end

# Whether the rule's own parameter is stored real (a diagonal one, or port
# blocks of a real type).
_isRealParameter(ϑ)::Bool = _parameterEltype(ϑ) <: Real

# =============================================================================
# Products with the improper part
# =============================================================================

# Y = R(ϑ)X for complex vectors X over a rule's block, with the improper part
# of an ImproperParameter: the proper product, and Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘
# conj(LₗX)). A port rule at a port parameter takes both from one set of
# port values (`_improperPortProduct!`): the improper part costs no port
# product of its own. The temporaries come from `buffer`, as for
# `_portRuleProduct!`.
function _widelyLinearProduct!(Y::AbstractVecOrMat, rule::RulePart, ϑ,
                               X::AbstractVecOrMat,
                               buffer = _newBuffer)::AbstractVecOrMat
    ϑ isa ImproperParameter || return _properProduct!(Y, rule, ϑ, X, buffer)
    proper = ϑ.proper
    isempty(ϑ.K) && return _properProduct!(Y, rule, proper, X, buffer)
    proper isa PortParameter && _packageProduct(Y, rule, proper, X) &&
        return _improperPortProduct!(Y, rule, proper, ϑ.K, X, buffer)
    _properProduct!(Y, rule, proper, X, buffer)
    return _addImproperProduct!(Y, rule, ϑ.K, X)
end

# The rule's own product at its parameter: the package's port product with
# its temporaries from `buffer` where the package forms it.
function _properProduct!(Y::AbstractVecOrMat, rule::RulePart, ϑ,
                         X::AbstractVecOrMat, buffer)::AbstractVecOrMat
    _packageProduct(Y, rule, ϑ, X) &&
        return _portRuleProduct!(Y, rule, ϑ, X, buffer)
    return _applied(applyRule!, Y, rule, ϑ, X)
end

# Σⱼₗ Lⱼᴴ(ϑⱼₗ ∘ Zₗ + conj(Kⱼₗ) ∘ conj(Zₗ)), Zₗ = LₗX (Z₁ = X): the port
# rule's product with the improper part, as `_portRuleProduct!` forms the
# proper one.
function _improperPortProduct!(Y::AbstractVecOrMat, rule::RulePart,
                               ϑ::PortParameter, K::AbstractArray,
                               X::AbstractVecOrMat,
                               buffer)::AbstractVecOrMat
    r = portCount(rule)
    T = promote_type(eltype(ϑ.blocks), eltype(K), eltype(X))
    Z = [buffer((:portValues, l), X, T) for l in 2:r]
    for (l, Zₗ) in zip(2:r, Z)
        applyPort!(Zₗ, rule, l, X)
    end
    _portCombination!(Y, ϑ, X, Z, 1)
    _addImproperCombination!(Y, K, X, Z, 1)
    if r > 1
        W = buffer(:portCombination, Y, T)
        product = buffer(:portProduct, Y, T)
        for j in 2:r
            _portCombination!(W, ϑ, X, Z, j)
            _addImproperCombination!(W, K, X, Z, j)
            applyPortAdjoint!(product, rule, j, W)
            Y .+= product
        end
    end
    return Y
end

# Y += Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘ conj(LₗX)) for any rule with ports (port 1 alone
# for a rule without), with new port values.
function _addImproperProduct!(Y::AbstractVecOrMat, rule::RulePart,
                              K::AbstractArray,
                              X::AbstractVecOrMat)::AbstractVecOrMat
    r = size(K, 2)
    T = promote_type(eltype(K), eltype(X))
    Z = [_applied(applyPort!, similar(X, T), rule, l, X) for l in 2:r]
    W = similar(Y, T)
    for j in 1:r
        fill!(W, 0)
        _addImproperCombination!(W, K, X, Z, j)
        if j == 1
            Y .+= W
        else
            Y .+= _applied(applyPortAdjoint!, similar(W), rule, j, W)
        end
    end
    return Y
end

# W += Σₗ conj(Kⱼₗ) ∘ conj(Zₗ), the improper combination that port j
# receives: X on port 1 and Z[l − 1] = LₗX on port l ≥ 2.
function _addImproperCombination!(W::AbstractVecOrMat, K::AbstractArray,
                                  X::AbstractVecOrMat, Z::AbstractVector,
                                  j::Integer)::AbstractVecOrMat
    W .+= conj.(view(K, :, j, 1)) .* conj.(X)
    for l in 2:length(Z) + 1
        W .+= conj.(view(K, :, j, l)) .* conj.(Z[l - 1])
    end
    return W
end

# =============================================================================
# The realified rule
# =============================================================================

portCount(ρ::_RealifiedRule)::Int = portCount(ρ.rule)

function applyRule!(Y, ρ::_RealifiedRule, ϑ, X)::AbstractVecOrMat
    Z = _complexRows(X)
    return _setRealified!(Y, _widelyLinearProduct!(similar(Z), ρ.rule, ϑ, Z))
end

function applyPort!(Y, ρ::_RealifiedRule, j, X)::AbstractVecOrMat
    Z = _complexRows(X)
    return _setRealified!(Y, _applied(applyPort!, similar(Z), ρ.rule, j, Z))
end

function applyPortAdjoint!(Y, ρ::_RealifiedRule, j, X)::AbstractVecOrMat
    Z = _complexRows(X)
    return _setRealified!(Y, _applied(applyPortAdjoint!, similar(Z), ρ.rule,
                                      j, Z))
end

hasRuleFactorization(ρ::_RealifiedRule)::Bool = hasRuleFactorization(ρ.rule)
hasImproperFactorization(ρ::_RealifiedRule)::Bool =
    hasImproperFactorization(ρ.rule)
hasImproperPreconditioner(ρ::_RealifiedRule)::Bool =
    hasImproperPreconditioner(ρ.rule)

# The rule's factorization at a proper parameter, counted twice (R3), or its
# realified one at an improper parameter, for a rule that gives it.
function ruleFactorization(ρ::_RealifiedRule, ϑ,
                           σ)::_RealifiedFactorization
    proper = _isProper(ϑ)
    proper || hasImproperFactorization(ρ.rule) || throw(RuleUnsupportedError(
        "ruleFactorization",
        "the parameter is improper (real coordinates were eliminated into " *
        "the rule's ports), and the rule $(nameof(typeof(ρ.rule))) factors " *
        "proper parameters only (hasImproperFactorization is false)"))
    F = ruleFactorization(ρ.rule, proper ? _properPart(ϑ) : ϑ, σ)
    return _RealifiedFactorization(F, proper)
end

# The rule's preconditioner, at the proper part of an improper parameter
# unless the rule takes improper ones (`hasImproperPreconditioner`):
# positive definite for the real inner product, as MINRES needs.
function rulePreconditioner(ρ::_RealifiedRule, ϑ,
                            σ)::_RealifiedPreconditioner
    improper = hasImproperPreconditioner(ρ.rule) && !_isProper(ϑ)
    return _RealifiedPreconditioner(
        rulePreconditioner(ρ.rule, improper ? ϑ : _properPart(ϑ), σ))
end

# The rule's witnesses at the proper part, each complex v as the realified
# v and iv: the two directions of a pixel's coordinate.
function ruleWitnesses(ρ::_RealifiedRule, ϑ,
                       count)::Union{Nothing, AbstractMatrix}
    W = ruleWitnesses(ρ.rule, _properPart(ϑ), cld(count, 2))
    (W === nothing || size(W, 2) == 0) && return W === nothing ? nothing :
        similar(W, real(float(eltype(W))), 2size(W, 1), 0)
    Z = complex.(float.(W))
    R = similar(Z, real(eltype(Z)), 2size(Z, 1), 2size(Z, 2))
    _setRealified!(view(R, :, 1:size(Z, 2)), Z)
    _setRealified!(view(R, :, size(Z, 2)+1:2size(Z, 2)), im .* Z)
    return R
end

# ‖R̂(ϑ)‖, the realified operator's: its rule's bound at ϑ, on complex
# vectors (`like` made complex), the improper part's included
# (`_improperNormBound`).
_packageNormBound(ρ::_RealifiedRule, ϑ, like, norms = nothing)::Real =
    _ruleNormBound(ρ.rule, ϑ, _complexArrayLike(ϑ, like), norms)

# A bound as the rule's is (`_improperBounded`).
_packageBounded(ρ::_RealifiedRule, ϑ)::Bool = _ruleBounded(ρ.rule, ϑ)

_RuleNorms(ρ::_RealifiedRule, ϑ, like, ports = Int[];
           everyWeight::Bool = false)::_RuleNorms =
    _RuleNorms(ρ.rule, _properPart(ϑ), _complexArrayLike(ϑ, like), ports;
               everyWeight)

_portNorm(ρ::_RealifiedRule, ϑ, j::Integer, like = nothing,
          norms = nothing)::Real =
    _portNorm(ρ.rule, _properPart(ϑ), j, _complexArrayLike(ϑ, like), norms)

portNormBound(ρ::_RealifiedRule, j)::Union{Nothing, Real} =
    portNormBound(ρ.rule, j)

# A realified rule is the same as another when their rules are (`_sameRule`).
Base.:(==)(a::_RealifiedRule, b::_RealifiedRule)::Bool =
    _sameRule(a.rule, b.rule)
Base.hash(ρ::_RealifiedRule, h::UInt)::UInt =
    hash(ρ.rule, hash(:_RealifiedRule, h))

Adapt.adapt_structure(to, ρ::_RealifiedRule)::_RealifiedRule =
    _RealifiedRule(adapt(to, ρ.rule))

Base.show(io::IO, ρ::_RealifiedRule)::Nothing =
    print(io, "realified ", ρ.rule)

# The realified rule brings no element type of its own: the realification is
# real.
_ruleEltype(ρ::_RealifiedRule)::Type = Bool

# =============================================================================
# What the realified rule returns
# =============================================================================

function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, M::_RealifiedPreconditioner,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    Z = _complexRows(X)
    return _setRealified!(Y, ldiv!(similar(Z), M.inner, Z))
end

function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, F::_RealifiedFactorization,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    Z = _complexRows(X)
    return _setRealified!(Y, ldiv!(similar(Z), F.inner, Z))
end

ruleInertia(F::_RealifiedFactorization)::NTuple{3, Int} =
    F.doubled ? 2 .* ruleInertia(F.inner) : ruleInertia(F.inner)
perturbedPivots(F::_RealifiedFactorization)::Int =
    (F.doubled ? 2 : 1) * perturbedPivots(F.inner)
backwardError(F::_RealifiedFactorization)::Union{Nothing, Real} =
    backwardError(F.inner)

# =============================================================================
# Helpers
# =============================================================================

# Whether a parameter is proper: its improper part empty or zero, exactly
# (the closure zeroes it where the eliminations are proper, so this is
# never a tolerance; developer notes §11, "Properness is structural").
_isProper(ϑ)::Bool = true
_isProper(ϑ::ImproperParameter)::Bool = isempty(ϑ.K) || !any(!iszero, ϑ.K)

# The rule's own parameter of a parameter that may carry an improper part.
_properPart(ϑ)::Any = ϑ
_properPart(ϑ::ImproperParameter)::Any = ϑ.proper

# ‖R(ϑ)‖ of the real-linear operator at an improper parameter: the proper
# part's bound (`_ruleNormBound`, on complex vectors like `like`), and the
# improper part's, maxᵢ‖Kᵢ‖_F (1 + Σⱼ‖Lⱼ‖²) ≥ ‖Σⱼₗ Lⱼᴴ conj(Kⱼₗ) conj(Lₗ·)‖
# (Kᵢ the r × r block of pixel i), added.
function _improperNormBound(rule::RulePart, ϑ::ImproperParameter, like,
                            norms = nothing)::Real
    bound = _ruleNormBound(rule, ϑ.proper, like, norms)
    isempty(ϑ.K) && return bound
    RealT = real(eltype(ϑ.K))
    ports² = one(RealT) + sum(j -> _portNorm(rule, ϑ.proper, j, like,
                                             norms)^2,
                              2:size(ϑ.K, 2); init = zero(RealT))
    squares = sum(abs2, ϑ.K; dims = (2, 3))
    return bound + sqrt(maximum(squares; init = zero(RealT))) * ports²
end

# Whether that is a bound: the proper part's is, and with an improper part
# every port's norm is one (not an estimate).
_improperBounded(rule::RulePart, ϑ::ImproperParameter)::Bool =
    _ruleBounded(rule, ϑ.proper) &&
    (isempty(ϑ.K) ||
     all(j -> portNormBound(rule, j) !== nothing, 2:size(ϑ.K, 2)))

# The parameter with an empty improper part of the element type of `like`
# (a complex 3-array): what the realification gives a rule term.
_withoutImproper(ϑ, like::AbstractArray)::ImproperParameter =
    ImproperParameter{typeof(ϑ), typeof(like)}(ϑ, similar(like, 0, 0, 0))

# Adds per-pixel values to the improper part's entries (j, l) and (l, j)
# (K is symmetric at each pixel, not Hermitian), allocating K (m × r × r,
# zero) at the first update.
function _absorbImproper!(ϑ::ImproperParameter, j::Integer, l::Integer,
                          values::AbstractVector, r::Integer
                          )::ImproperParameter
    if isempty(ϑ.K)
        ϑ.K = fill!(similar(ϑ.K, parameterSize(ϑ), r, r), 0)
    end
    view(ϑ.K, :, j, l) .+= values
    j == l || (view(ϑ.K, :, l, j) .+= values)
    return ϑ
end

# A complex 3-array on the device of `like` (an array of the quadratic), or
# of the parameter's arrays when `like` is nothing, in the complex type of
# its precision: the template of an improper part, and the `like` of a
# realified rule's estimates, which run on complex vectors.
function _complexArrayLike(ϑ, like)::AbstractArray
    if like === nothing
        ϑ isa ImproperParameter && return similar(ϑ.K, 0, 0, 0)
        like = _parameterArray(ϑ)
        like === nothing && throw(ArgumentError(
            "a parameter that declares no arrays (parameterArrays) gives no " *
            "device for its improper part or its norm's estimate; use it " *
            "in a quadratic, whose arrays give one"))
    end
    return similar(like, complex(float(real(eltype(like)))), 0, 0, 0)
end

# The complex coordinates of the interleaved rows of a vector or a matrix
# (2m rows: m complex rows), a new array on its device.
_complexRows(X::AbstractVecOrMat)::AbstractVecOrMat =
    complex.(_rowView(X, 1:2:size(X, 1)), _rowView(X, 2:2:size(X, 1)))

# The realified rows of complex rows Z (m of them: 2m interleaved real rows),
# a new real array on Z's device.
function _realifiedRows(Z::AbstractVecOrMat)::AbstractVecOrMat
    R = Z isa AbstractVector ? similar(Z, real(eltype(Z)), 2length(Z)) :
                               similar(Z, real(eltype(Z)), 2size(Z, 1),
                                       size(Z, 2))
    return _setRealified!(R, Z)
end

# Y's interleaved rows set from the complex rows Z: the real parts on the odd
# rows, the imaginary parts on the even ones. Returns Y.
function _setRealified!(Y::AbstractVecOrMat,
                        Z::AbstractVecOrMat)::AbstractVecOrMat
    _rowView(Y, 1:2:size(Y, 1)) .= real.(Z)
    _rowView(Y, 2:2:size(Y, 1)) .= imag.(Z)
    return Y
end

# The rule terms of a realification as its rule structure sees them: a
# complex rule on a complex block realified (two rows per pixel), its
# parameter as it is (the structure reads only which ports it absorbs).
_realifiedTerms(layout::BlockLayout, rules::Vector)::Vector{RuleTerm} =
    [_isComplexBlock(layout, _termBlock(term, "a mixed quadratic")) ?
     RuleTerm(term.blocks, _RealifiedRule(term.rule), term.ϑ) : term
     for term in rules]

# The rule terms of the realification and its rule structure: (nothing,
# nothing) without rule parts. A term on a complex block becomes the
# realified rule with its parameter as an ImproperParameter, the term's own
# shared; the structure has no proper pixels at a call whose diagonal is
# improper on a complex coordinate (`_properDiagonal`), nor at one that
# takes the plain structure (`phases = false`) where the phases pair the
# pivots of complex–complex pairs, which the plain one does not.
function _realifiedRules(q::Quadratic; phases::Bool = true)::Tuple
    q.rules === nothing && return nothing, nothing
    structure = q.pointwise::_MixedStructure
    like = _typedPrototype(q)
    terms = [_isComplexBlock(q.layout,
                             _termBlock(term, "a mixed quadratic")) ?
             RuleTerm(term.blocks, _RealifiedRule(term.rule),
                      term.ϑ isa ImproperParameter ? term.ϑ :
                      _withoutImproper(term.ϑ,
                                       _complexArrayLike(term.ϑ, like))) :
             term
             for term in q.rules]
    proper = _properDiagonal(q) && (phases || !_pairsPhased(structure))
    ruleStructure = proper ? structure.rules :
                    _withoutProperPixels(structure.rules)
    return terms, ruleStructure
end
