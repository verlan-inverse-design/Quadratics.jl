# The rule family (developer notes §11): underlying constraints through a
# port rule's parameter, with its functions and its lifted copies.

"""
    RuleFamily(rule, Θ; c = 0, b = 0, label, into = nothing,
               weights = nothing)
    RuleFamily{T}(rule, Θ; …)

The family of n constraints on the ports of the port rule `rule` (a
[`PortRule`](@ref) with r ports, L₁ = I, L₂, …, L_r), one at each of its n
pixels, on one block of them:

    qᵢ(x) = cᵢ + 2Re(conj(bᵢ)xᵢ) − Σⱼₗ conj((Lⱼx)ᵢ)Θ[i, j, l](Lₗx)ᵢ,
    i = 1, …, n,

with c real and Θ an n × r × r array Hermitian at each pixel, as a
[`PortParameter`](@ref)'s blocks are: Θ[i, j, l] and conj(Θ[i, l, j]) both
hold a cross term. `c` and `b` are vectors of length n or one number for
every pixel (zero by default). The local energy constraints of photonics,
cᵢ − Re(conj(xᵢ)(G₀x)ᵢ) on the ports I and G₀, have Θ[:, 1, 2] =
Θ[:, 2, 1] = 1/2 and the rest zero.

The representative for a real vector r is Σᵢ rᵢqᵢ: the constant Σᵢ rᵢcᵢ,
the linear part r ∘ b and the rule term `RuleTerm(1, rule,
PortParameter(r ∘ Θ))`, pixel i's block times rᵢ; `weights` sets the first
r (ones by default). The combine rule forms λR + νQ part by part, the
parameter by [`combineParameters!`](@ref), and the family has no factored
part. In a Lagrangian every term on the rule's block, the objective's
included, holds the same rule (the same object, or rules equal by `==`).

Its point errors are E[i, 1] = qᵢ(x) and E[i, 1 + k] =
−Σⱼₗ conj((Lⱼyₖ)ᵢ)Θ[i, j, l](Lₗyₖ)ᵢ, from one product with each port on the
columns of [x Y]; its pairings, cross pairings and their derivatives have
closed forms the same way, and its gradient norms from the Gram of the
ports' rows at each pixel, (LⱼLₗᴴ)ᵢᵢ, which the family forms once, here,
from the products of each port's adjoint with the n unit vectors (developer
notes §11, "A rule family and its lifted copies"). Its lifted copies are a
[`LiftedFamily`](@ref) of it, for real data.

The representative's element type is T: without `{T}`, the floating-point
promotion of the data's, the weights' and the rule's element types (a
reference rule's; give `{T}` for a complex rule of your own with real
data). Real data are kept in real(T) and complex data in T, as for
[`DiagonalFamily`](@ref), and `family isa RuleFamily` tests for the
structure.
"""
RuleFamily

function (::Type{RuleFamily{T}})(rule::PortRule, Θ::AbstractArray{<:Number, 3};
                                 c = 0, b = 0, label::Symbol, into = nothing,
                                 weights = nothing
                                 )::ConstraintFamily where {T}
    n, r, r₂ = size(Θ)
    n >= 1 || throw(ArgumentError("a rule family needs at least one pixel"))
    r == r₂ == portCount(rule) || throw(DimensionMismatch(
        "Θ has size $(size(Θ)); a rule family's blocks are n × r × r for " *
        "the rule's r = $(portCount(rule)) ports"))
    _checkHermitianBlocks(Θ, "Θ")
    c = vec(_pointwiseColumns(Θ, c, n, 1, "c"))
    b = vec(_pointwiseColumns(Θ, b, n, 1, "b"))
    all(isreal, c) || throw(ArgumentError(
        "c must be real (the form is Hermitian)"))
    T <: Real && !(all(isreal, b) && all(isreal, Θ)) && throw(ArgumentError(
        "b and Θ are complex; complex data need a complex element type, " *
        "not $T"))
    T <: Real && _ruleEltype(rule) <: Complex && throw(ArgumentError(
        "the rule is complex; its family needs a complex element type, " *
        "not $T"))
    # Copies in T's precision: real data in real(T), complex ones in T.
    c = _inPrecision(T, real.(c))
    b = T <: Real ? _inPrecision(T, real.(b)) : _inPrecision(T, b)
    Θ = T <: Real ? _inPrecision(T, real.(Θ)) : _inPrecision(T, Θ)
    data = _RuleData(c, b, Θ, _portGram(rule, n, Θ, T), rule)
    weights = _familyWeights(weights, n, c, real(T))
    representative = Quadratic{T}(n; c = sum(weights .* c),
                                  b = weights .* b,
                                  rules = RuleTerm(1, rule, PortParameter(
                                      weights .* Θ)))
    return _newFamily(representative, _RuleUpdate(data), _RuleCombine(),
                      _RuleErrors(data), n, label, into, nothing)
end

function (::Type{RuleFamily})(rule::PortRule, Θ::AbstractArray{<:Number, 3};
                              c = 0, b = 0, weights = nothing,
                              options...)::ConstraintFamily
    T = float(promote_type(eltype(Θ), _pointwiseEltype((c, b)),
                           _ruleEltype(rule),
                           weights === nothing ? Bool : eltype(weights)))
    return RuleFamily{T}(rule, Θ; c, b, weights, options...)
end

# RuleFamily: the representative for r is Σᵢ rᵢqᵢ, its rule term's
# parameter r ∘ Θ.
function (update::_RuleUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    (; c, b, Θ) = update.data
    R.c = sum(r .* c)
    R.b .= r .* b
    only(R.rules).ϑ.blocks .= r .* Θ
    return R
end

function (::_RuleCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                          Q::Quadratic)::Quadratic
    T.c = λ * R.c + ν * Q.c      # reads Q.c before writing T.c, which may be it
    T.b .= λ .* R.b .+ ν .* Q.b
    _combineRuleTerms!(T, λ, R, ν, Q)
    return T
end

# The pairings of the columns (1, x) and (0, yₖ) of the moment with
# themselves, from one product with each port on [x Y]
# (`_addRulePairing!`).
function (errors::_RuleErrors)(E::AbstractMatrix, x::AbstractVector,
                               Y::AbstractMatrix)::AbstractMatrix
    side = _ruleSide(errors.data, _withPoint(x, Y), _topRow(Y))
    _addRulePairing!(fill!(E, 0), errors.data, 1, side, side)
    return E
end

# -----------------------------------------------------------------------------
# A rule family and its lifted copies
# -----------------------------------------------------------------------------

# The rule term of a rule family's lifted copies for the vector r: the copy
# −Σᵢ rᵢ η_aᵀAᵢη_b through the rule, Aᵢ = Σⱼₗ Lⱼᵀeᵢ Θ[i, j, l] eᵢᵀLₗ. For a
# field's column with itself it is −yᵀR(r ∘ Θ)y, the rule on y's block at
# r ∘ Θ; between two columns, the point's block of x (x's last, Kx) and the
# field's or two fields' blocks, a rule over the two at order 2r, the
# blocks between their ports r ∘ Θ/2 each way (Θ is Hermitian at each
# pixel) and zero on each one's own (`_writeRuleLifted!`).
function _liftedRuleTerm(::Type{T}, data::_LiftedData, Kx::Integer,
                         r::AbstractVector)::RuleTerm where {T}
    (; kind, rule) = data
    order = size(rule.Θ, 2)
    blocks = kind === :square ? (Kx+1:Kx+1) :
             kind === :point ? (Kx:Kx+1) : (Kx+1:Kx+2)
    width = kind === :square ? order : 2order
    ϑ = fill!(similar(rule.Θ, T, size(rule.Θ, 1), width, width), 0)
    ϑ = PortParameter{T, typeof(ϑ)}(ϑ)
    _writeRuleLifted!(ϑ, data, r)
    return RuleTerm(blocks, rule.rule, ϑ)
end

# The rule term's parameter of a rule family's lifted copies for the vector
# r (`_liftedRuleTerm`): r ∘ Θ, or r ∘ Θ/2 between the two columns' ports.
function _writeRuleLifted!(ϑ::PortParameter, data::_LiftedData,
                           r::AbstractVector)::PortParameter
    Θ = data.rule.Θ
    if data.kind === :square
        ϑ.blocks .= r .* Θ
        return ϑ
    end
    order = size(Θ, 2)
    a, b = 1:order, order+1:2order
    view(ϑ.blocks, :, a, b) .= r .* Θ ./ 2
    view(ϑ.blocks, :, b, a) .= r .* Θ ./ 2
    return ϑ
end

# The rule terms of T as λ times R's and ν times Q's, term by term, by
# combineParameters! (which reads its sources before it writes, so that T
# may be Q).
function _combineRuleTerms!(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                            Q::Quadratic)::Nothing
    for (target, x, y) in zip(T.rules, R.rules, Q.rules)
        combineParameters!(target.ϑ, [λ, ν], [x.ϑ, y.ϑ])
    end
    return nothing
end

# Whether an n × r × r array is Hermitian at each pixel, as a
# PortParameter's blocks must be; throws an ArgumentError naming `name`
# where it is not.
function _checkHermitianBlocks(Θ::AbstractArray, name::String)::Nothing
    r = size(Θ, 2)
    for j in 1:r, l in j:r
        a, b = view(Θ, :, j, l), view(Θ, :, l, j)
        (j == l ? all(iszero, imag.(a)) : a == conj.(b)) ||
            throw(ArgumentError(
                "$name must be Hermitian at every pixel ($name[i, :, :]); " *
                "entry ($j, $l) is not"))
    end
    return nothing
end

# The entries of a block of unit vectors in the Gram's products
# (`_portGram`), at most: 16 MiB of complex numbers.
const _GRAM_ENTRIES = 2^20

# The Gram of a port rule's rows at each of its n pixels, G[i, j, l] =
# (LⱼLₗᴴ)ᵢᵢ = ⟨Lⱼᴴeᵢ, Lₗᴴeᵢ⟩ with L₁ = I, in S on the device of `like`:
# each port's adjoint applied to the unit vectors, a block of them at a time,
# and the inner products of their columns (the entry of Lₗᴴeᵢ at i for
# j = 1, exactly).
function _portGram(rule::PortRule, n::Integer, like::AbstractArray,
                   ::Type{S})::AbstractArray where {S}
    r = portCount(rule)
    G = fill!(similar(like, S, n, r, r), 0)
    view(G, :, 1, 1) .= 1
    r == 1 && return G
    width = clamp(_GRAM_ENTRIES ÷ n, 1, n)
    for start in 1:width:n
        pixels = start:min(start + width - 1, n)
        E = similar(like, S, n, length(pixels))
        E .= (1:n) .== reshape(pixels, 1, :)
        rows = vcat([E], [_applied(applyPortAdjoint!, similar(E), rule, j, E)
                          for j in 2:r])
        for j in 1:r, l in j:r
            (j, l) == (1, 1) && continue
            sums = vec(_columnSums(_innerTerm, rows[j], rows[l]))
            view(G, pixels, j, l) .= sums
            j == l || (view(G, pixels, l, j) .= conj.(sums))
        end
    end
    return G
end

# The columns [x Y] of the moment's factor as one matrix, and the top row of
# their homogeneous columns, 1 for the point's and 0 for the fields', in the
# real type of Y on its device.
function _withPoint(x::AbstractVector, Y::AbstractMatrix)::AbstractMatrix
    X = similar(Y, promote_type(eltype(x), eltype(Y)), length(x),
                1 + size(Y, 2))
    view(X, :, 1) .= x
    view(X, :, 2:size(X, 2)) .= Y
    return X
end
function _topRow(Y::AbstractMatrix)::AbstractMatrix
    RealT = real(eltype(Y))
    return _deviceRow(Y, [one(RealT); zeros(RealT, size(Y, 2))])
end

# The ports' values of each of the arrays ηs (of a rule family's n pixels,
# vectors or n × p matrices): (η, L₂η, …, L_rη) for each, from one product
# with each port on them side by side, in the promoted type of the arrays,
# the data and the rule.
function _portValues(data::_RuleData, ηs::Tuple)::Tuple
    rule = data.rule
    r = portCount(rule)
    r == 1 && return map(η -> (η,), ηs)
    S = promote_type(map(eltype, ηs)..., eltype(data.Θ), _ruleEltype(rule))
    widths = map(η -> size(η, 2), ηs)
    starts = cumsum((0, widths[1:end-1]...))
    H = similar(first(ηs), S, size(first(ηs), 1), sum(widths))
    foreach((η, o, w) -> (view(H, :, o+1:o+w) .= η), ηs, starts, widths)
    Z = [_applied(applyPort!, similar(H), rule, l, H) for l in 2:r]
    return map(ηs, starts, widths) do η, o, w
        (η, (η isa AbstractVector ? view(Zₗ, :, o+1) : view(Zₗ, :, o+1:o+w)
             for Zₗ in Z)...)
    end
end

# A side of a rule family's pairings for columns X of its block (a vector,
# or n × p): the top entries t of the homogeneous columns (t, η) (a number,
# or a 1 × p row) and the ports' values V of η = X.
_ruleSide(data::_RuleData, X::AbstractVecOrMat, top)::NamedTuple =
    (t = top, V = only(_portValues(data, (X,))))

# The two sides of a rule family's lifted copies for columns X of the
# family's variable (`_liftedColumns`): the point's, (top, x_F) with x_F the
# base's block of x, or a field's, (wᵀx, y), each with the ports' values of
# its block, from one product with each port on both (one side for a field's
# column with itself).
function _ruleLiftedSides(data::_LiftedData, X::AbstractVecOrMat,
                          top)::NTuple{2, NamedTuple}
    (; kind, W, at, nx) = data
    n = length(data.c)
    x = _rowView(X, 1:nx)
    field(j) = (_liftedScalar(view(W, :, j), x),
                _rowView(X, nx+(j-1)*n+1 : nx+j*n))
    if kind === :square
        t, η = field(1)
        side = (t = t, V = only(_portValues(data.rule, (η,))))
        return side, side
    end
    (t₁, η₁), (t₂, η₂) = kind === :point ?
        ((top, _rowView(X, only(at))), field(1)) : (field(1), field(2))
    V₁, V₂ = _portValues(data.rule, (η₁, η₂))
    return (t = t₁, V = V₁), (t = t₂, V = V₂)
end

# The columns `columns` of a side (a view of its top row where it has one).
_sideColumns(side::NamedTuple, columns::UnitRange{Int})::NamedTuple =
    (t = side.t isa AbstractMatrix ? view(side.t, :, columns) : side.t,
     V = map(V -> view(V, :, columns), side.V))

# The pairing Re(ĥ₁ᴴQ̂ᵢĥ₂) of two sides ĥ = (t, η) under each constraint of a
# rule family, Q̂ᵢ = [cᵢ bᵢeᵢᴴ; bᵢeᵢ −Aᵢ], weighted and added to `out`
# (n × p, or n):
#
#     cᵢ conj(t₁)t₂ + conj(t₁)conj(bᵢ)η₂ᵢ + t₂bᵢconj(η₁ᵢ)
#         − Σⱼₗ conj((Lⱼη₁)ᵢ)Θ[i, j, l](Lₗη₂)ᵢ.
function _addRulePairing!(out::AbstractVecOrMat, data::_RuleData,
                          weight::Real, one::NamedTuple,
                          two::NamedTuple)::AbstractVecOrMat
    (; c, b, Θ) = data
    t₁, V₁, t₂, V₂ = one.t, one.V, two.t, two.V
    out .+= weight .* real.(c .* conj.(t₁) .* t₂ .+
                            conj.(t₁) .* conj.(b) .* V₂[1] .+
                            t₂ .* b .* conj.(V₁[1]))
    for j in eachindex(V₁), l in eachindex(V₂)
        out .-= weight .* real.(conj.(V₁[j]) .* view(Θ, :, j, l) .* V₂[l])
    end
    return out
end

# The pairing of the columns p and q of a rule family's lifted copies under
# each constraint, added to `out`: with (a, b) the two sides of each
# (`_ruleLiftedSides`), half the pairing of a(p) with b(q) and half that of
# a(q) with b(p), as `_addLiftedPairings!` pairs a pointwise structure's.
function _addRuleLiftedPairings!(out::AbstractVecOrMat, data::_RuleData,
                                 p::NTuple{2, NamedTuple},
                                 q::NTuple{2, NamedTuple})::AbstractVecOrMat
    half = one(real(eltype(out))) / 2
    _addRulePairing!(out, data, half, p[1], q[2])
    _addRulePairing!(out, data, half, q[1], p[2])
    return out
end

# Q̂ᵢĥ for a side ĥ = (t, η) under each constraint of a rule family: its top
# entry, cᵢt + conj(bᵢ)ηᵢ, and the combinations γⱼ = Σₗ Θ[:, j, l] ∘ Lₗη that
# port j receives, of which its body is bᵢt eᵢ − Mᵢᴴγ, Mᵢ the r × n matrix
# of the ports' rows at pixel i (row j eᵢᵀLⱼ).
_ruleTop(data::_RuleData, side::NamedTuple)::AbstractVecOrMat =
    data.c .* side.t .+ conj.(data.b) .* side.V[1]
_ruleCombinations(data::_RuleData, side::NamedTuple)::Vector =
    [sum(view(data.Θ, :, j, l) .* side.V[l] for l in eachindex(side.V))
     for j in eachindex(side.V)]

# The body bᵢt eᵢ − Mᵢᴴγ of Q̂ᵢĥ for a side ĥ, through the Gram
# Gᵢ = MᵢMᵢᴴ of the ports' rows (`_portGram`): the combinations γ, its
# entry s = (Mᵢᴴγ)ᵢ = Σⱼ G[i, 1, j]γⱼ at pixel i, and
# ‖Mᵢᴴγ‖² = Σⱼₗ conj(γⱼ)G[i, j, l]γₗ.
function _ruleBody(data::_RuleData, side::NamedTuple)::NamedTuple
    G = data.G
    γ = _ruleCombinations(data, side)
    s = sum(view(G, :, 1, j) .* γ[j] for j in eachindex(γ))
    whole = sum(real.(conj.(γ[j]) .* view(G, :, j, l) .* γ[l])
                for j in eachindex(γ), l in eachindex(γ))
    return (; γ, s, whole)
end

# ‖bᵢt eᵢ − Mᵢᴴγ‖², the body's squared norm for each constraint
# (`_ruleBody`): |bᵢt − s|², at pixel i, plus ‖Mᵢᴴγ‖² − |s|², the rest,
# floored at zero; into `out`.
function _ruleBodyNorms!(out::AbstractVecOrMat, data::_RuleData,
                         side::NamedTuple)::AbstractVecOrMat
    (; s, whole) = _ruleBody(data, side)
    out .= abs2.(data.b .* side.t .- s) .+ max.(whole .- abs2.(s), 0)
    return out
end

# ‖ĝᵢ‖² of a rule family's lifted copies at columns of its variable, given
# their two sides, into `out` (`_gradientNorms!`, src/qcqp/underlying.jl,
# has the formulas): the directions' parts as for a pointwise structure
# (`_liftedNorms!`), the blocks' parts from the Gram (`_ruleBodyNorms!`).
# For the point's column the base's block of x is x's last (rows `at`),
# where the field's body βᵢ(ĥ_b) = bᵢt_b eᵢ − Mᵢᴴγ_b meets τᵢ(ĥ_a)w_F: with
# v = τw_F − Mᵢᴴγ_b, ‖v + bᵢt_b eᵢ‖² = ‖v‖² − |vᵢ|² + |vᵢ + bᵢt_b|², ‖v‖² from
# the Gram and ⟨w_F, Mᵢᴴγ_b⟩ = Σⱼ conj((Lⱼw_F)ᵢ)γ_bⱼ, and the rest of w
# apart.
function _ruleLiftedNorms!(out::AbstractVecOrMat, data::_LiftedData,
                           a::NamedTuple, b::NamedTuple)::AbstractVecOrMat
    (; kind, W, at) = data
    rule = data.rule
    w = view(W, :, 1)
    w² = real(_sumOf(abs2, w))
    if kind === :square
        _ruleBodyNorms!(out, rule, b)
        out .+= abs2.(_ruleTop(rule, b)) .* w²
        return out
    elseif kind === :cross
        w′ = view(W, :, 2)
        w′², ww′ = real(_sumOf(abs2, w′)), real(_sumOf(_innerTerm, w, w′))
        τa, τb = _ruleTop(rule, a), _ruleTop(rule, b)
        _ruleBodyNorms!(out, rule, a)
        out .+= _ruleBodyNorms!(similar(out), rule, b) .+
                max.(abs2.(τb) .* w² .+ 2 .* real.(conj.(τb) .* τa) .* ww′ .+
                     abs2.(τa) .* w′², 0)
        out ./= 4
        return out
    end
    # The point's column: x's rows before the base's block, then the block,
    # where v = τw_F − Mᵢᴴγ_b meets bᵢt_b at pixel i.
    F = only(at)
    rest = real(_sumOf(abs2, view(w, 1:first(F)-1)))
    wF = view(w, F)
    ω = only(_portValues(rule, (wF,)))
    τ = _ruleTop(rule, a)
    (; γ, s, whole) = _ruleBody(rule, b)
    along = sum(conj.(ω[j]) .* γ[j] for j in eachindex(γ))  # ⟨w_F, Mᵢᴴγ⟩
    vᵢ = τ .* wF .- s
    v² = abs2.(τ) .* real(_sumOf(abs2, wF)) .-
         2 .* real.(conj.(τ) .* along) .+ whole
    _ruleBodyNorms!(out, rule, a)
    out .+= abs2.(τ) .* rest .+ max.(v² .- abs2.(vᵢ), 0) .+
            abs2.(vᵢ .+ rule.b .* b.t)
    out ./= 4
    return out
end

# The rows of a product family's written blocks, consecutive ones (all by
# default), in its variable with blocks of `sizes`.
function _writtenRows(sizes::Vector{Int}, written)::UnitRange{Int}
    written === nothing && return 1:sum(sizes)
    blocks = collect(Int, written)
    (!isempty(blocks) && blocks == first(blocks):last(blocks)) ||
        throw(ArgumentError(
            "the written blocks are consecutive and in order; got " *
            "$blocks (place the family's blocks so that they are)"))
    1 <= first(blocks) && last(blocks) <= length(sizes) ||
        throw(ArgumentError(
            "the written blocks $blocks are not among the " *
            "$(length(sizes)) blocks"))
    offset = sum(sizes[1:first(blocks)-1])
    return offset+1 : offset+sum(sizes[blocks])
end
