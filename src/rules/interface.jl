# The interface of rule parts (developer notes §11): what a rule provides,
# what is optional, and the protocol of its parameter. The types (RulePart,
# OperatorRule, PortRule, RuleParameter, DiagonalParameter, PortParameter,
# RuleTerm) are in src/types/.
#
# A rule is a family R(ϑ) of Hermitian operators on one block of x, linear in
# its parameter ϑ. The package reaches a rule only through these functions:
#
#   every rule       applyRule!(Y, rule, ϑ, X)        Y = R(ϑ)X
#   OperatorRule     applyOperator!(Y, rule, X)        Y = R₀X  (applyRule!
#                                                      is then generic)
#   PortRule         portCount(rule), applyPort!,      Y = LⱼX, Y = LⱼᴴX
#                    applyPortAdjoint!                 (applyRule! generic)
#   optional         rulePreconditioner(rule, ϑ, σ)   M ≻ 0 ≈ |R(ϑ) − σ|,
#                                                      applied as ldiv!
#                    hasRuleFactorization(rule),       F with ldiv!,
#                    ruleFactorization(rule, ϑ, σ)    ruleInertia and
#                                                      perturbedPivots
#                    operatorNormBound, operatorDiagonal, portNormBound
#                    ruleWitnesses(rule, ϑ, count)     candidates for the
#                                                      bottom of R(ϑ)
#
# Everything generic (the elimination of the package side, the bordered
# systems, the counts, the iterative methods, the conformance kit) is written
# against these, never against a concrete rule.

# =============================================================================
# What a rule provides
# =============================================================================

"""
    applyRule!(Y, rule, ϑ, X)

`Y = R(ϑ)X` for the rule `rule` at its parameter `ϑ`, for a vector or a matrix
`X` over the rule's block (column by column), overwriting `Y`, which does not
alias `X`; on the device of `X`. Every rule provides it: an
[`OperatorRule`](@ref) and a [`PortRule`](@ref) through their products (the
generic methods), a rule with a parameter of its own directly.
"""
function applyRule! end

"""
    applyOperator!(Y, rule::OperatorRule, X)

`Y = R₀X` for the fixed operator R₀ of an [`OperatorRule`](@ref), for a vector
or a matrix `X` (column by column), overwriting `Y`. Required: it is all the
package needs of an operator rule, R(ϑ) = w·R₀ + Diagonal(d) being formed
from it.
"""
function applyOperator! end

"""
    portCount(rule)

The number of ports r of a rule: port 1 is its block's own coordinates and
ports 2, …, r the outputs Lⱼx of a [`PortRule`](@ref), to which pointwise
couplings may attach. Required for a port rule; 1 for every other rule.
"""
portCount(::RulePart)::Int = 1

"""
    applyPort!(Y, rule::PortRule, j, X)
    applyPortAdjoint!(Y, rule::PortRule, j, X)

`Y = LⱼX` and `Y = LⱼᴴX` for port j ≥ 2 of a [`PortRule`](@ref), for a vector
or a matrix `X` over the rule's block, overwriting `Y`. Required for a port
rule (port 1 is the identity and never asked for).
"""
function applyPort! end

@doc (@doc applyPort!) function applyPortAdjoint! end

# The generic methods constrain only the rule, so that a rule's own method,
# whatever its other arguments, is always the more specific (developer notes
# §11); so do the defaults of the optional methods below and the generic
# applyRule!. (A comment between a docstring and its function would detach
# the docstring.)

"""
    rulePreconditioner(rule, ϑ, σ)

A Hermitian positive definite M ≈ |R(ϑ) − σ|, returned as an object that
applies its inverse by `LinearAlgebra.ldiv!(Y, M, X)` (`Y = M⁻¹X`, column by
column). Optional. Where R(ϑ) − σ is indefinite it approximates the absolute
value, as |D − σ| does for a diagonal; it must be positive definite, since the
solves, congruences and certificates need M ≻ 0, and a fixed linear map
wherever the solvers iterate on it (developer notes §11). The default is the
identity, or Jacobi's, |diag R(ϑ) − σ| floored at √ε of its largest entry,
when the rule gives its diagonal: [`operatorDiagonal`](@ref) for an
[`OperatorRule`](@ref), [`portDiagonal`](@ref) (and
[`portColumnNorms`](@ref)) for a [`PortRule`](@ref).
"""
function rulePreconditioner(rule::RulePart, ϑ, σ)::Any
    return _IdentityPreconditioner()
end

function rulePreconditioner(rule::OperatorRule, ϑ, σ)::Any
    diagonal = operatorDiagonal(rule)
    (diagonal === nothing || !(ϑ isa DiagonalParameter)) &&
        return _IdentityPreconditioner()
    return _jacobiPreconditioner(ϑ.weight .* diagonal .+ ϑ.d .- σ)
end

# A port rule with portDiagonal for every port: Jacobi's preconditioner on
# the diagonal of R(ϑ), ϑ₁₁ + Σⱼ 2 Re(ϑ₁ⱼ ∘ diag(Lⱼ)) + Σⱼ ϑⱼⱼ ∘ ‖Lⱼeᵢ‖²
# (the last exact for a constant ϑⱼⱼ, and left out without
# portColumnNorms; the cross terms between ports j, l ≥ 2 are left out).
function rulePreconditioner(rule::PortRule, ϑ, σ)::Any
    ϑ isa PortParameter || return _IdentityPreconditioner()
    r = portCount(rule)
    diagonals = [portDiagonal(rule, j) for j in 2:r]
    any(isnothing, diagonals) && return _IdentityPreconditioner()
    d = real.(view(ϑ.blocks, :, 1, 1)) .+ zero(real(eltype(ϑ.blocks)))
    for (j, Lⱼⱼ) in zip(2:r, diagonals)
        d .+= 2 .* real.(view(ϑ.blocks, :, 1, j) .* Lⱼⱼ)
        norms = portColumnNorms(rule, j)
        norms === nothing || (d .+= real.(view(ϑ.blocks, :, j, j)) .* norms)
    end
    return _jacobiPreconditioner(d .- σ)
end

"""
    hasRuleFactorization(rule)

Whether the rule provides [`ruleFactorization`](@ref): a trait, `false` by
default. A rule that can factor its own form at any parameter of its family
defines it `true`, and the direct methods (exact solves, counts at every
shift, [`DirectEigen`](@ref) and [`InertiaCount`](@ref)) then apply to every
quadratic it is part of.
"""
hasRuleFactorization(::RulePart)::Bool = false

"""
    ruleFactorization(rule, ϑ, σ)

A factorization of R(ϑ) − σ, for a rule with
[`hasRuleFactorization`](@ref)`(rule) == true`: an object `F` that solves with
it for any number of columns, `LinearAlgebra.ldiv!(Y, F, X)`, reports its
inertia `(i₊, i₋, i₀)` by [`ruleInertia`](@ref)`(F)` (read off its pivots by
Sylvester's law), and the number of pivots it perturbed by
[`perturbedPivots`](@ref)`(F)` (a count from perturbed pivots is that of a
nearby matrix, and certifies nothing; developer notes §11). It may also
report its backward error by [`backwardError`](@ref)`(F)`.
"""
function ruleFactorization(rule::RulePart, ϑ, σ)::Any
    throw(RuleUnsupportedError(
        "ruleFactorization",
        "the rule $(nameof(typeof(rule))) provides no factorization " *
        "(hasRuleFactorization is false)"))
end

"""
    ruleInertia(F)

The inertia `(i₊, i₋, i₀)` of the matrix a rule factorization `F` factored
([`ruleFactorization`](@ref)).
"""
function ruleInertia end

"""
    perturbedPivots(F)

How many pivots a rule factorization `F` replaced or perturbed
([`ruleFactorization`](@ref)): 0 for a factorization with true inertia.
"""
function perturbedPivots end

"""
    backwardError(F)

The backward error of a rule factorization `F`, ‖(R(ϑ) − σ) − F‖/‖R(ϑ) − σ‖,
when it knows it; `nothing` by default, and the solvers then estimate the
error of its solves from a product (developer notes §11).
"""
backwardError(F)::Union{Nothing, Real} = nothing

"""
    operatorNormBound(rule::OperatorRule)

A bound on ‖R₀‖₂, or `nothing` (the default), in which case the norm is
estimated from products where a scale is needed.
"""
operatorNormBound(::OperatorRule)::Union{Nothing, Real} = nothing

"""
    operatorDiagonal(rule::OperatorRule)

The diagonal of R₀ as a real vector on the rule's device, or `nothing` (the
default). With it the default preconditioner is Jacobi's.
"""
operatorDiagonal(::OperatorRule)::Union{Nothing, AbstractVector} = nothing

"""
    portNormBound(rule, j)

A bound on ‖Lⱼ‖₂ for port j ≥ 2 of a rule with ports, or `nothing` (the
default), in which case it is estimated from products where a scale is
needed (fifteen Lanczos steps on LⱼᴴLⱼ, 30 products per call, so a rule
used often should give one).
"""
portNormBound(::RulePart, j)::Union{Nothing, Real} = nothing

"""
    portDiagonal(rule, j)
    portColumnNorms(rule, j)

The diagonal of port Lⱼ (j ≥ 2) as a vector on the rule's device, and the
squared norms of its columns, diag(LⱼᴴLⱼ), as a real vector; `nothing` by
default. Optional: with `portDiagonal` for every port, the default
[`rulePreconditioner`](@ref) of a [`PortRule`](@ref) is Jacobi's, on the
diagonal of R(ϑ) (with `portColumnNorms`, including the ϑⱼⱼ terms, which
the elimination of couplings on port j fills). For a translation-invariant
Lⱼ both are constant away from the boundary, so one product with a unit
vector at a central pixel gives them (developer notes §11).
"""
portDiagonal(::RulePart, j)::Union{Nothing, AbstractVector} = nothing

@doc (@doc portDiagonal) portColumnNorms(::RulePart,
                                          j)::Union{Nothing, AbstractVector} =
    nothing

"""
    ruleWitnesses(rule, ϑ, count)

Up to `count` candidate vectors for the bottom of the spectrum of R(ϑ), as
the columns of an m × k matrix on the rule's device, or `nothing` (the
default). Optional: [`TwoPathDavidson`](@ref) starts from them before random
vectors, so a rule that knows where its low modes lie (plane waves at the
extremes of the symbol of a translation-invariant operator, say) saves the
iterations that find them, and a witness with a negative Rayleigh quotient
on A shows a violation in the first step. They need not be accurate,
orthonormal or eigenvectors.
"""
ruleWitnesses(::RulePart, ϑ, count)::Union{Nothing, AbstractMatrix} = nothing

"""
    ruleNormBound(rule, ϑ)

A bound on ‖R(ϑ)‖₂ from the rule's bounds: |w|·‖R₀‖ + max|dᵢ| for an
[`OperatorRule`](@ref), maxᵢ‖ϑᵢ‖₂ · Σⱼ‖Lⱼ‖² for a [`PortRule`](@ref), with
the norms of R₀ and Lⱼ estimated by products where the rule gives no bound
(an estimate then, not a bound). A rule with a parameter of its own may
define it; otherwise the norm is estimated from products. The estimates run,
by the operations of a quadratic, on its device and in its element type;
called here, on the device of the parameter's arrays
([`parameterArrays`](@ref)): in their element type for a built-in parameter
(real for a [`DiagonalParameter`](@ref), so that a complex R₀ known only by
products is estimated by a quadratic's operations, or by
[`checkRule`](@ref) with its `T`), and in complex arithmetic for a parameter
of one's own (a parameter that declares no arrays throws).
"""
ruleNormBound(rule::RulePart, ϑ)::Real = _packageNormBound(rule, ϑ, nothing)

# =============================================================================
# The built-in rules: R(ϑ) from the products
# =============================================================================

# w·R₀X + d .* X, without the product with R₀ when the weight is zero (a term
# of a Lagrangian whose multiplier is inactive).
function applyRule!(Y, rule::OperatorRule, ϑ, X)::AbstractVecOrMat
    ϑ isa DiagonalParameter || throw(ArgumentError(
        "an OperatorRule takes a DiagonalParameter; got a " *
        "$(nameof(typeof(ϑ))) (define applyRule! for it)"))
    if iszero(ϑ.weight)
        Y .= ϑ.d .* X
    else
        applyOperator!(Y, rule, X)
        Y .= ϑ.weight .* Y .+ ϑ.d .* X
    end
    return Y
end

function applyRule!(Y, rule::PortRule, ϑ, X)::AbstractVecOrMat
    ϑ isa PortParameter || throw(ArgumentError(
        "a PortRule takes a PortParameter; got a $(nameof(typeof(ϑ))) " *
        "(define applyRule! for it)"))
    return _portRuleProduct!(Y, rule, ϑ, nothing, X)
end

# Y = R(ϑ)X for a port rule whose product the package forms, at its own
# parameter ϑ with the improper part K (nothing for none): Σⱼₗ Lⱼᴴ(ϑⱼₗ ∘ Zₗ +
# conj(Kⱼₗ) ∘ conj(Zₗ)). The ports' values Zₗ = LₗX are formed once (Z₁ = X),
# then per port j the pointwise combination Wⱼ of them, and Y = W₁ + Σⱼ
# LⱼᴴWⱼ, one product with each port's adjoint: the improper part costs no
# port product of its own. Before that product `atPort(j, Wⱼ, Zⱼ)` may read
# the port's values and add to its combination (a term's port couplings,
# `_sharedPortProduct!`). The temporaries come from `buffer(role, like, T)`:
# new arrays (`_newBuffer`), or a workspace's for a caller that applies the
# rule at every iteration (`_scratchBuffer`, MINRES), which must not keep
# what `atPort` is given.
function _portRuleProduct!(Y::AbstractVecOrMat, rule::RulePart,
                           ϑ::PortParameter, K, X::AbstractVecOrMat,
                           buffer = _newBuffer,
                           atPort = nothing)::AbstractVecOrMat
    r = portCount(rule)
    T = promote_type(eltype(ϑ.blocks), eltype(X),
                     K === nothing ? Bool : eltype(K))
    # The ports' values LₗX, l ≥ 2 (port 1's is X).
    Z = [buffer((:portValues, l), X, T) for l in 2:r]
    for (l, Zₗ) in zip(2:r, Z)
        applyPort!(Zₗ, rule, l, X)
    end
    _portCombination!(Y, ϑ, K, X, Z, 1)
    if r > 1
        W = buffer(:portCombination, Y, T)
        product = buffer(:portProduct, Y, T)
        for j in 2:r
            _portCombination!(W, ϑ, K, X, Z, j)
            atPort === nothing || atPort(j, W, Z[j - 1])
            applyPortAdjoint!(product, rule, j, W)
            Y .+= product
        end
    end
    return Y
end

# The temporaries of `_portRuleProduct!`: a new array like `like` in T, or
# the workspace's under the role.
(_newBuffer(role, like::AbstractArray, ::Type{T})::AbstractArray{T}) where {T} =
    similar(like, T)
_scratchBuffer(workspace::Workspace)::Function =
    (role, like, T) -> _scratch(workspace, (:portRule, role), like, T,
                                size(like)...)

# Whether the product of `rule` at ϑ with arrays like Y and X is the
# package's port rule product (`_portRuleProduct!`), rather than a rule's own
# applyRule!.
_packageProduct(Y, rule::RulePart, ϑ, X)::Bool =
    ϑ isa PortParameter &&
    which(applyRule!, Tuple{typeof(Y), typeof(rule), typeof(ϑ), typeof(X)}) ===
    which(applyRule!, Tuple{Any, PortRule, Any, Any})

# =============================================================================
# The parameter's protocol
# =============================================================================

"""
    parameterSize(ϑ)

The size m of the block a rule parameter acts on.
"""
parameterSize(ϑ::DiagonalParameter)::Int = length(ϑ.d)
parameterSize(ϑ::PortParameter)::Int = size(ϑ.blocks, 1)

"""
    parameterArrays(ϑ)

The arrays of a rule parameter, as a tuple (or any collection of arrays):
where it lives and what it brings to a quadratic's element type. A
quadratic's parts meet on one device, and the arrays say on which a
parameter is; a quadratic whose only arrays are its parameters' lives where
they do; and the norm estimate ([`ruleNormBound`](@ref)) and
[`checkRule`](@ref), given the parameter alone, work on their device.
Optional for a parameter of one's own: empty by default, and the device and
element type then come from the quadratic (or `checkRule`'s `like`). The
built-in parameters give `(ϑ.d,)` and `(ϑ.blocks,)`.
"""
parameterArrays(ϑ)::Any = ()
parameterArrays(ϑ::DiagonalParameter)::Tuple = (ϑ.d,)
parameterArrays(ϑ::PortParameter)::Tuple = (ϑ.blocks,)

"""
    absorbsPorts(ϑ, ports)

Whether the parameter `ϑ` absorbs per-pixel updates on the ports `ports` (a
sorted tuple): the Schur updates that eliminating a component of the
pointwise part touching those ports of one pixel produces (developer notes
§11). A [`DiagonalParameter`](@ref) absorbs port 1 only; a
[`PortParameter`](@ref) any of its ports.
"""
absorbsPorts(::DiagonalParameter, ports::Tuple)::Bool = ports == (1,)
absorbsPorts(ϑ::PortParameter, ports::Tuple)::Bool =
    all(j -> 1 <= j <= size(ϑ.blocks, 2), ports)

"""
    absorb!(ϑ, j, l, values)

Add the per-pixel `values` (a vector over the rule's block) to entry (j, l)
of the parameter, and their conjugates to (l, j), so that R(ϑ) gains
Lⱼᴴ Diagonal(values) Lₗ (and its adjoint for j ≠ l); j ≤ l, and for j = l the
values are real. Returns ϑ.
"""
function absorb!(ϑ::DiagonalParameter, j::Integer, l::Integer,
                 values::AbstractVector)::DiagonalParameter
    (j, l) == (1, 1) || throw(ArgumentError(
        "a DiagonalParameter absorbs updates on port 1 only; got ($j, $l)"))
    ϑ.d .+= real.(values)
    return ϑ
end

function absorb!(ϑ::PortParameter, j::Integer, l::Integer,
                 values::AbstractVector)::PortParameter
    r = size(ϑ.blocks, 2)
    (1 <= j <= l <= r) || throw(ArgumentError(
        "a PortParameter with $r ports absorbs entries (j, l) with " *
        "1 ≤ j ≤ l ≤ $r; got ($j, $l)"))
    if j == l
        view(ϑ.blocks, :, j, j) .+= real.(values)
    else
        view(ϑ.blocks, :, j, l) .+= values
        view(ϑ.blocks, :, l, j) .+= conj.(values)
    end
    return ϑ
end

"""
    combineParameters!(dest, α, sources)

`dest = Σₜ αₜ sourcesₜ` for parameters of one kind and size and real weights
`α`, as weighted sums of rule terms that share a rule need it (R is linear in
ϑ). `dest` may be one of the sources. Returns dest.
"""
function combineParameters!(dest::DiagonalParameter, α::AbstractVector,
                            sources::AbstractVector)::DiagonalParameter
    weight = sum(α[t] * sources[t].weight for t in eachindex(sources))
    # Into dest directly unless it is one of the sources.
    aliased = any(source -> Base.mightalias(dest.d, source.d), sources)
    d = aliased ? similar(dest.d) : dest.d
    fill!(d, 0)
    for (αₜ, source) in zip(α, sources)
        d .+= αₜ .* source.d
    end
    aliased && copyto!(dest.d, d)
    dest.weight = weight
    return dest
end

function combineParameters!(dest::PortParameter, α::AbstractVector,
                            sources::AbstractVector)::PortParameter
    aliased = any(source -> Base.mightalias(dest.blocks, source.blocks),
                  sources)
    blocks = aliased ? similar(dest.blocks) : dest.blocks
    fill!(blocks, 0)
    for (αₜ, source) in zip(α, sources)
        blocks .+= αₜ .* source.blocks
    end
    aliased && copyto!(dest.blocks, blocks)
    return dest
end

# =============================================================================
# Constructors, copies and devices
# =============================================================================

DiagonalParameter(d::AbstractVector)::DiagonalParameter =
    DiagonalParameter(one(real(eltype(d))), d)

function DiagonalParameter(weight::Real, d::AbstractVector)::DiagonalParameter
    all(isreal, d) || throw(ArgumentError(
        "the diagonal of a DiagonalParameter must be real (R is Hermitian)"))
    RealT = float(promote_type(real(eltype(d)), typeof(weight)))
    values = similar(d, RealT, length(d))
    values .= real.(d)
    return DiagonalParameter{RealT, typeof(values)}(RealT(weight), values)
end

function PortParameter(blocks::AbstractArray{<:Number, 3})::PortParameter
    m, r, r₂ = size(blocks)
    r == r₂ || throw(DimensionMismatch(
        "a PortParameter's blocks are m × r × r; got $(size(blocks))"))
    r >= 1 || throw(ArgumentError("a PortParameter needs at least one port"))
    T = float(eltype(blocks))
    values = similar(blocks, T, size(blocks))
    values .= blocks
    for j in 1:r, l in j:r
        a, b = view(values, :, j, l), view(values, :, l, j)
        (j == l ? all(iszero, imag.(a)) : a == conj.(b)) || throw(ArgumentError(
            "a PortParameter's blocks must be Hermitian at every pixel " *
            "(blocks[i, :, :]); entry ($j, $l) is not"))
    end
    return PortParameter{T, typeof(values)}(values)
end

Base.copy(ϑ::DiagonalParameter)::DiagonalParameter =
    DiagonalParameter{typeof(ϑ.weight), typeof(ϑ.d)}(ϑ.weight, copy(ϑ.d))
Base.copy(ϑ::PortParameter)::PortParameter =
    PortParameter{eltype(ϑ.blocks), typeof(ϑ.blocks)}(copy(ϑ.blocks))

Adapt.adapt_structure(to, ϑ::DiagonalParameter)::DiagonalParameter =
    (d = adapt(to, ϑ.d);
     DiagonalParameter{eltype(d), typeof(d)}(eltype(d)(ϑ.weight), d))
Adapt.adapt_structure(to, ϑ::PortParameter)::PortParameter =
    (blocks = adapt(to, ϑ.blocks);
     PortParameter{eltype(blocks), typeof(blocks)}(blocks))
Adapt.adapt_structure(to, term::RuleTerm)::RuleTerm =
    RuleTerm(term.blocks, adapt(to, term.rule), adapt(to, term.ϑ))

function Base.show(io::IO, ϑ::DiagonalParameter)::Nothing
    print(io, "DiagonalParameter(weight = ", ϑ.weight, ", m = ", length(ϑ.d),
          ")")
end

function Base.show(io::IO, ϑ::PortParameter)::Nothing
    print(io, "PortParameter(m = ", size(ϑ.blocks, 1), ", ports = ",
          size(ϑ.blocks, 2), ")")
end

function Base.show(io::IO, term::RuleTerm)::Nothing
    print(io, "RuleTerm(", _blocksName(term), ", ",
          nameof(typeof(term.rule)), ", ", term.ϑ, ")")
end

function Base.showerror(io::IO, err::RuleCouplingError)::Nothing
    print(io, "RuleCouplingError: ", err.message)
    return nothing
end

function Base.showerror(io::IO, err::RuleUnsupportedError)::Nothing
    print(io, "RuleUnsupportedError (", err.method, "): ", err.message)
    return nothing
end

# =============================================================================
# Helpers
# =============================================================================

# The parameter converted to the quadratic's element type T (real(T) for a
# diagonal, T for port blocks), as a copy on the device of `like` (that of
# the parameter when nothing). A parameter of another kind is copied in its
# own element type, and moved to the device of `like` (by its
# `adapt_structure`) when its arrays say it lives elsewhere.
function _parameterAs(::Type{T}, ϑ::DiagonalParameter,
                      like)::DiagonalParameter where {T}
    d = _copyAs(real(T), ϑ.d, like)
    return DiagonalParameter{real(T), typeof(d)}(real(T)(ϑ.weight), d)
end

function _parameterAs(::Type{T}, ϑ::PortParameter,
                      like)::PortParameter where {T}
    T <: Real && eltype(ϑ.blocks) <: Complex && throw(ArgumentError(
        "a real quadratic needs a real PortParameter; use a complex " *
        "quadratic"))
    blocks = _copyAs(T, ϑ.blocks, like)
    return PortParameter{T, typeof(blocks)}(blocks)
end

function _parameterAs(::Type{T}, ϑ, like)::Any where {T}
    array = _parameterArray(ϑ)
    (like === nothing || array === nothing || _sameDevice(like, array)) &&
        return copy(ϑ)
    return copy(adapt(_adaptorOf(like), ϑ))
end

# Whether terms with the rules a and b on one block may combine in a sum:
# the same object, or rules equal by `==` (the reference rules compare their
# matrices, so that copies made by adapting terms one by one combine).
_sameRule(a::RulePart, b::RulePart)::Bool = a === b || a == b

# The element type a parameter brings to a quadratic's promotion (that of
# its arrays for a parameter of one's own: neutral, Bool, without them), and
# its first array, which says where it lives (nothing without arrays).
_parameterEltype(ϑ::DiagonalParameter)::Type = typeof(ϑ.weight)
_parameterEltype(ϑ::PortParameter)::Type = eltype(ϑ.blocks)
_parameterEltype(ϑ)::Type =
    mapreduce(eltype, promote_type, parameterArrays(ϑ); init = Bool)
function _parameterArray(ϑ)::Union{Nothing, AbstractArray}
    arrays = _collectArrays!(AbstractArray[], parameterArrays(ϑ))
    return isempty(arrays) ? nothing : first(arrays)
end
# Whether the parameter is real (so that its rule maps real vectors to real
# ones), for the random vectors of the estimates.
_parameterReal(ϑ::DiagonalParameter)::Bool = true
_parameterReal(ϑ::PortParameter)::Bool = eltype(ϑ.blocks) <: Real
_parameterReal(ϑ)::Bool = false

# The vectors of a norm estimate of a rule at the parameter ϑ, as an array
# whose device and element type they take and whether they are real: those
# of `like`, an array of the quadratic, beside a quadratic (its element type,
# in which its rule products run: a complex R₀ of an operator rule needs
# complex vectors though its diagonal parameter is real); called alone, the
# array of a built-in parameter, real when it is, and for a parameter of
# one's own the device of its arrays, complex (which any rule can take).
# `caller` names the operation in the error for a parameter with neither.
function _estimateLike(ϑ, like, caller::String)::Tuple
    like === nothing || return like, eltype(like) <: Real
    ϑ isa Union{DiagonalParameter, PortParameter} &&
        return _parameterArray(ϑ), _parameterReal(ϑ)
    array = _parameterArray(ϑ)
    array === nothing && throw(ArgumentError(
        "$caller: the norm of a rule at a parameter of its own " *
        "($(nameof(typeof(ϑ)))) is estimated on the device of the " *
        "parameter's arrays, which it does not declare: declare them " *
        "(parameterArrays), or define ruleNormBound for the rule (in a " *
        "quadratic, the estimate runs on the quadratic's device)"))
    return array, false
end

# The estimate of ‖R(ϑ)‖₂ from products (`_normEstimate`), on vectors like
# `like` for a parameter of one's own (`_estimateLike`).
function _estimatedRuleNorm(rule::RulePart, ϑ, like)::Real
    probe, isReal = _estimateLike(ϑ, like, "ruleNormBound")
    return _normEstimate(X -> _applied(applyRule!, similar(X), rule, ϑ, X),
                         probe, parameterSize(ϑ), isReal)
end

# ‖R(ϑ)‖₂ beside a quadratic: `ruleNormBound(rule, ϑ)`, except that the
# package's estimates run on vectors like `like`, an array of the quadratic
# (developer notes §11). The method that applies is found by its positional
# arguments: a rule's own `ruleNormBound(rule::MyRule, ϑ)` is called as it
# is. (A keyword `like` on ruleNormBound would bypass such a method: a call
# with a keyword goes to the most specific method that takes keywords.)
# With `norms`, the rule's norms that no parameter changes (`_RuleNorms`),
# the package's bounds read them where they hold them: the same value bit for
# bit, without the products of an estimate.
function _ruleNormBound(rule::RulePart, ϑ, like, norms = nothing)::Real
    ϑ isa ImproperParameter && return _improperNormBound(rule, ϑ, like, norms)
    _genericNormBound(rule, ϑ) || return ruleNormBound(rule, ϑ)
    return _packageNormBound(rule, ϑ, like, norms)
end

# A rule term's ‖R(ϑ)‖₂ beside a quadratic (`_ruleNormBound`); over
# variable fields always the package's bound, maxᵢ‖ϑᵢ‖₂ · Σⱼ‖Lⱼ‖², which
# holds for a parameter of order (m + 1)r with each port's norm (the fields
# stacked, ‖[LⱼE_f]_fj‖² ≤ Σⱼ‖Lⱼ‖²): a rule's own ruleNormBound knows one
# field's parameter.
_termNormBound(term::RuleTerm, like, norms = nothing)::Real =
    length(term.blocks) > 1 ?
    _packageNormBound(term.rule, term.ϑ, like, norms) :
    _ruleNormBound(term.rule, term.ϑ, like, norms)

# Whether `ruleNormBound(rule, ϑ)` is the package's, from the rule's bounds
# and products (`_packageNormBound`), rather than a rule's own.
_genericNormBound(rule::RulePart, ϑ)::Bool =
    which(ruleNormBound, Tuple{typeof(rule), typeof(ϑ)}) ===
    which(ruleNormBound, Tuple{RulePart, Any})

# The package's ‖R(ϑ)‖₂, with its estimates on vectors like `like`
# (`_estimateLike`): from the bounds of the built-in kinds at their
# parameters, |w|·‖R₀‖ + max|dᵢ| and maxᵢ‖ϑᵢ‖₂ · Σⱼ‖Lⱼ‖² with each norm the
# rule does not bound estimated (or read from `norms`, `_RuleNorms`), and
# otherwise the estimate of R(ϑ) from products, which depends on ϑ.
_packageNormBound(rule::RulePart, ϑ, like, norms = nothing)::Real =
    _estimatedRuleNorm(rule, ϑ, like)

function _packageNormBound(rule::OperatorRule, ϑ::DiagonalParameter, like,
                           norms = nothing)::Real
    normR₀ = iszero(ϑ.weight) ? zero(ϑ.weight) :
                                _operatorNorm(rule, ϑ, like, norms)
    return abs(ϑ.weight) * normR₀ + _maxAbs(ϑ.d)
end

function _packageNormBound(rule::PortRule, ϑ::PortParameter, like,
                           norms = nothing)::Real
    RealT = real(eltype(ϑ.blocks))
    r = portCount(rule)
    ports² = one(RealT) + sum(j -> _portNorm(rule, ϑ, j, like, norms)^2, 2:r;
                              init = zero(RealT))
    return _largestBlockNorm(ϑ) * ports²
end

# The norms of `rule` that no parameter changes (`_RuleNorms`), formed beside
# its parameter ϑ on vectors like `like`, an array of the quadratic: where
# the package's bound reads them (not for a rule's own ruleNormBound), ‖R₀‖
# of an operator rule at a diagonal parameter (at a nonzero weight, or at any
# with `everyWeight`, for a caller whose weights vary) and ‖Lⱼ‖ of every port
# of a port rule at a port parameter; and ‖Lⱼ‖ of the ports `ports` of any
# rule (those that carry couplings).
function _RuleNorms(rule::RulePart, ϑ, like, ports = Int[];
                    everyWeight::Bool = false)::_RuleNorms
    ϑ isa ImproperParameter &&
        return _RuleNorms(rule, ϑ.proper, like, ports; everyWeight)
    package = _genericNormBound(rule, ϑ)
    operator = package && rule isa OperatorRule && ϑ isa DiagonalParameter &&
               (everyWeight || !iszero(ϑ.weight)) ?
               _operatorNorm(rule, ϑ, like) : nothing
    everyPort = package && rule isa PortRule && ϑ isa PortParameter
    return _RuleNorms(operator, Union{Nothing, Real}[
        everyPort || j in ports ? _portNorm(rule, ϑ, j, like) : nothing
        for j in 2:portCount(rule)])
end

# The element type a rule brings to a quadratic's promotion: that of its
# arrays for the references, neutral (Bool) for any other rule, whose
# products take the quadratic's element type.
_ruleEltype(rule::RulePart)::Type = Bool
_ruleEltype(term::RuleTerm)::Type =
    promote_type(_ruleEltype(term.rule), _parameterEltype(term.ϑ))

# The arrays of a rule term (its parameter's) for the device checks.
_collectArrays!(arrays::Vector{AbstractArray},
                term::RuleTerm)::Vector{AbstractArray} =
    _collectArrays!(arrays, parameterArrays(term.ϑ))

# Wⱼ = Σₗ ϑⱼₗ ∘ Zₗ, the pointwise combination of the ports' values that port
# j receives, into W: X on port 1 and Z[l − 1] = LₗX on port l ≥ 2.
function _portCombination!(W::AbstractVecOrMat, ϑ::PortParameter,
                           X::AbstractVecOrMat, Z::AbstractVector,
                           j::Integer)::AbstractVecOrMat
    W .= view(ϑ.blocks, :, j, 1) .* X
    for l in 2:length(Z) + 1
        W .+= view(ϑ.blocks, :, j, l) .* Z[l - 1]
    end
    return W
end

# The same with the improper part's combination added, K's (nothing for
# none).
function _portCombination!(W::AbstractVecOrMat, ϑ::PortParameter, K,
                           X::AbstractVecOrMat, Z::AbstractVector,
                           j::Integer)::AbstractVecOrMat
    _portCombination!(W, ϑ, X, Z, j)
    K === nothing || _addImproperCombination!(W, K, X, Z, j)
    return W
end

# maxᵢ ‖ϑᵢ‖₂ over the pixels, bounded by the Frobenius norm of each block:
# Σⱼₗ |ϑᵢ,ⱼₗ|² per pixel, one reduction.
function _largestBlockNorm(ϑ::PortParameter)::Real
    squares = sum(abs2, ϑ.blocks; dims = (2, 3))
    return sqrt(maximum(squares; init = zero(real(eltype(ϑ.blocks)))))
end

# ‖R₀‖₂ of an operator rule: the one `norms` (`_RuleNorms`) holds, else its
# bound, or an estimate from products (`_normEstimate`) on vectors like
# `like` (`_estimateLike`).
function _operatorNorm(rule::OperatorRule, ϑ::DiagonalParameter,
                       like = nothing, norms = nothing)::Real
    norms === nothing || norms.operator === nothing || return norms.operator
    bound = operatorNormBound(rule)
    bound === nothing || return bound
    probe, isReal = _estimateLike(ϑ, like, "the norm of R₀")
    return _normEstimate(X -> _applied(applyOperator!, similar(X), rule, X),
                         probe, length(ϑ.d), isReal)
end

# ‖Lⱼ‖₂ of port j of any rule with ports (the port functions are all that
# is asked, not the abstract type): the one `norms` (`_RuleNorms`) holds,
# else its bound, or the root of an estimate of ‖LⱼᴴLⱼ‖ from products
# (`_normEstimate`), on vectors like `like` (`_estimateLike`).
function _portNorm(rule::RulePart, ϑ, j::Integer, like = nothing,
                   norms = nothing)::Real
    if norms !== nothing
        kept = norms.ports[j - 1]
        kept === nothing || return kept
    end
    bound = portNormBound(rule, j)
    bound === nothing || return bound
    probe, isReal = _estimateLike(ϑ, like, "the norm of port $j")
    return sqrt(_normEstimate(
        X -> _applied(applyPortAdjoint!, similar(X), rule, j,
                      _applied(applyPort!, similar(X), rule, j, X)),
        probe, parameterSize(ϑ), isReal))
end

# An estimate of the largest |eigenvalue| of a Hermitian operator `apply` on
# vectors of size m, its norm, with a safety factor: a scale, not a bound.
# It is the largest |Ritz value| of `steps` Lanczos steps from a fixed random
# start (on the device of `like`, real or complex by `isReal`), one product
# a step, each new vector orthogonalized twice against the whole basis; the
# steps stop where the space is exhausted (m < steps) or β vanishes to the
# type's resolution (`_dependenceThreshold` of the product's norm: the space
# is invariant), and the tridiagonal's eigenvalues are taken on the host, in
# the real type. A product that is not finite, or a first one that is zero,
# ends it with that product's norm. Fifteen steps reached 0.9676 to 1 of the
# norm from 50 starts on the operators rules meet, on every one at least as
# close as the thirty power steps that it replaced (0.9541 to 1), and the
# factor lifts it above the norm; scaled by ¼ to 4, the estimate moved the
# methods' results by rounding only (developer notes §11).
function _normEstimate(apply, like, m::Integer, isReal::Bool;
                       steps::Integer = 15,
                       rng::AbstractRNG = Xoshiro(17))::Real
    T = isReal ? real(float(eltype(like))) : complex(float(eltype(like)))
    RealT = real(T)
    m == 0 && return zero(RealT)
    k = min(steps, m)
    v = _randomBlock(rng, like, T, m, 1)
    v ./= norm(v)
    basis = v
    α, β = RealT[], RealT[]
    for j in 1:k
        w = apply(v)
        ν = RealT(norm(w))
        (isfinite(ν) && (ν > 0 || j > 1)) || return ν
        push!(α, _rayleighQuotient(v, w))
        j == k && break
        # (Twice: orthogonal to working precision.)
        _offSpan!(_offSpan!(w, basis), basis)
        b = RealT(norm(w))
        b > _dependenceThreshold(RealT) * ν || break
        push!(β, b)
        v = w ./ b
        basis = hcat(basis, v)
    end
    values = hermitianEigenvalues(Matrix(SymTridiagonal(α, β)))
    return RealT(1.1) * max(abs(first(values)), abs(last(values)))
end

# Y after the in-place `f!(Y, args…)`: the user's methods need not return
# their output.
(_applied(f!::F, Y, args::Vararg{Any, N})::Any) where {F, N} =
    (f!(Y, args...); Y)

# The Jacobi preconditioner of a real vector of diagonal entries, |v|
# floored at √ε of its largest entry (of 1 for v = 0), so that it is
# positive definite.
function _jacobiPreconditioner(v::AbstractVector)::_DiagonalPreconditioner
    RealT = real(eltype(v))
    magnitudes = abs.(v)
    scale = _maxAbs(magnitudes)
    floor = sqrt(eps(RealT)) * (scale > 0 ? scale : one(RealT))
    return _DiagonalPreconditioner(inv.(max.(magnitudes, floor)))
end

# The preconditioners as the inverses they apply, Y = M⁻¹X.
function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, M::_DiagonalPreconditioner,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    Y .= M.inverse .* X
    return Y
end
LinearAlgebra.ldiv!(Y::AbstractVecOrMat, ::_IdentityPreconditioner,
                    X::AbstractVecOrMat)::AbstractVecOrMat = copyto!(Y, X)
