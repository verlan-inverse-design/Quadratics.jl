# Constraint families: collections of underlying constraints that share one
# structure, each with a representative quadratic and the functions that
# write into it, combine it with its compressed constraint and give the point
# errors of the underlying constraints (developer notes §10). The types
# (ConstraintFamily and the built-in structures' callable structs) are in
# src/types.jl.
#
# A family f holds n_f underlying constraints q_{f,i}(x) ≥ 0 (or = 0). Its
# representative R_f is one quadratic of the family's structure on the
# family's own blocks; in the Lagrangian it carries one global multiplier
# λ_f, and its compressed constraint Q_f, of the same structure, another,
# ν_f (a family may hold several of each, its instances and stores: the
# Lagrangian's option, src/qcqp/lagrangian.jl). The functions follow any rule
# within the structure, unchecked, and
# never change the structure (supports, ranks, coupling patterns), so the
# Lagrangian's structure is fixed once it is built.

"""
    ConstraintFamily(representative, update!, combine!, errors!; count, label,
                     into = nothing, fixedColumns = nothing,
                     crossPairings = nothing, pairings = nothing,
                     errorsAlong = nothing, gradientNorms = nothing)

A family of `count` underlying constraints q_{f,i}(x) ≥ 0 (`label =
:inequality`) or q_{f,i}(x) = 0 (`label = :equality`) that share one
structure, for a [`Lagrangian`](@ref):

- `representative`: R, one quadratic of the structure on the family's own
  blocks, standing in for the collection with one global multiplier. Its
  compressed constraint Q, of the same structure, starts as a copy.
- `update!(R, r)` writes the vector `r` into the parts of R (the policies
  choose new representatives this way).
- `combine!(T, λ, R, ν, Q)` writes λR + νQ into T, within the structure: into
  Q it is the fold, and into an evaluation slot's copy of the structure it is
  the family's one term in the slot's quadratic. With `T === Q` the rule must
  read Q before writing it.
- `errors!(E, x, Y)` writes the point errors of the underlying constraints,
  `count` × (1 + K), given the rows of x and of the fields Y on the family's
  blocks, in the family's block order: E[i, 1] = q_{f,i}(x) and
  E[i, 1 + k] = −yₖᴴA_{f,i}yₖ, the quadratic part at the field yₖ = μₖŷₖ. Then
  e_f = E·1 is the gradient of the penalized dual with respect to the
  underlying multipliers; for an inequality, eᵢ < 0 means violated.
- `into`: where the family's blocks go in the Lagrangian (as in `place`), by
  default its first blocks.
- `fixedColumns`: the columns of R's factor groups, and so of Q's and of
  every copy's, that neither function writes (as for `sumPlan`): `nothing`,
  `:all`, the columns of R's only group, or one list per group. When an
  evaluation slot is assembled they merge with equal fixed columns of other
  terms.
- `crossPairings`: optionally, `crossPairings!(P, x, Y)`, which writes into
  the K × K real matrix `P` (on the host) the largest cross pairing of the
  fields with the underlying constraints, P[k, l] = maxᵢ |Re(yₖᴴA_{f,i}yₗ)|,
  given the rows of x and of the fields on the family's blocks as for
  `errors!`. Without it the cross pairings come from the family's
  `pairings!` where it has one, and otherwise from the polarization of
  `errors!` (K(K − 1)/2 more columns); the built-in structures have closed
  forms. The barrier model packs wall sources by them
  ([`crossPairings!`](@ref), developer notes §10).
- `pairings`: optionally, `pairings!(P, x, Y)`, which writes into the real
  array `P`, `count` × (1 + K) × (1 + K) on the Lagrangian's device, the
  pairings of the moment's columns ẑ₀ = (1, x) and ẑₖ = (0, yₖ) with each
  underlying constraint, P[i, 1 + k, 1 + l] = Re(ẑₖᴴQ̂_{f,i}ẑₗ) for k, l
  from 0 to K, given the rows of x and of the fields on the family's blocks
  as for `errors!`. For q_{f,i}(x) = c + 2Re(bᴴx) − xᴴA_{f,i}x that is
  P[i, 1, 1 + l] = Re((b − A_{f,i}x)ᴴyₗ) and P[i, 1 + k, 1 + l] =
  −Re(yₖᴴA_{f,i}yₗ) for k, l ≥ 1: symmetric in its last two indices, with
  the point errors on its diagonal, P[i, k, k] = E[i, k]. Without it the
  pairings come from the polarization of `errors!`, which rounds at ε times
  the constraints' terms at shifted points; the built-in structures have
  closed forms ([`pairings!`](@ref), developer notes §10).
- `errorsAlong`: optionally, `errorsAlong!(dE, x, Y, Z)`, which writes into
  the real matrix `dE`, `count` × (1 + K) on the Lagrangian's device, the
  derivative of the point errors along a motion `Z` of the moment's factor,
  the rows of [z₀ z₁ … z_K] on the family's blocks as x's and Y's are:
  dE[i, 1 + k] = 2 Re(ĝ_{f,i,k}ᴴzₖ), with ĝ_{f,i,k} the body of Q̂_{f,i}ẑₖ, so
  dE[i, 1] = 2 Re((b − A_{f,i}x)ᴴz₀) and dE[i, 1 + k] = −2 Re(yₖᴴA_{f,i}zₖ).
  Without it the derivative comes from the polarization of `errors!`, at
  the factors [x Y] ± Z diag(t), which rounds at ε times the constraints'
  terms there; the built-in structures have closed forms
  ([`errorsAlong!`](@ref), developer notes §10).
- `gradientNorms`: optionally, `gradientNorms!(N, x, Y)`, which writes into
  the real matrix `N`, `count` × (1 + K) on the Lagrangian's device,
  N[i, 1 + k] = ‖ĝ_{f,i,k}‖², a quarter of the squared norm of the gradient
  of E[i, 1 + k] in the factor's column k. Without it the norms are
  estimated from the derivatives along random motions, to about a half of
  each; the built-in structures have closed forms
  ([`gradientNorms!`](@ref), developer notes §10).

The functions may follow any rule within the structure, unchecked; they must
not change it. Keeping an inequality representative, and every fold of one, a
valid constraint is the caller's responsibility. Arrays the functions hold
should be on the Lagrangian's device; the built-in structures
([`DiagonalFamily`](@ref), [`ProductFamily`](@ref),
[`ScalarConstraint`](@ref)) hold theirs in callable structs that move with
the Lagrangian.
"""
function ConstraintFamily(representative::Quadratic, update!, combine!,
                          errors!; count::Integer, label::Symbol,
                          into = nothing, fixedColumns = nothing,
                          crossPairings = nothing, pairings = nothing,
                          errorsAlong = nothing,
                          gradientNorms = nothing)::ConstraintFamily
    combine! === nothing && throw(ArgumentError(
        "a family needs a combine function; a single constraint without one " *
        "is a ScalarConstraint"))
    return _newFamily(representative, update!, combine!, errors!, count, label,
                      into, fixedColumns, crossPairings, pairings,
                      errorsAlong, gradientNorms)
end

"""
    DiagonalFamily(c₀, b₀, d₀; label, into = nothing, weights = nothing)
    DiagonalFamily{T}(c₀, b₀, d₀; label, into = nothing, weights = nothing)

The family of n pointwise constraints on one block of n coordinates,

    qᵢ(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) − d₀ᵢ|xᵢ|²,   i = 1, …, n,

with c₀ and d₀ real. The representative for a real vector r is Σᵢ rᵢqᵢ: the
constant Σᵢ rᵢc₀ᵢ, the linear part r ∘ b₀ and the diagonal r ∘ d₀; `weights`
sets the first r (all ones by default). The combine rule forms the constant,
the linear part and the diagonal of λR + νQ, so its vector is λr + νr_Q; the
family has no factored part. Its point errors are E[i, 1] = qᵢ(x) and
E[i, 1 + k] = −d₀ᵢ|yₖᵢ|².

With `{T}` the representative has the element type T and the data are kept
in T's precision (real data in real(T), complex data in T); without it, T is
the floating-point promotion of the data's (and the weights') element types.
`family isa DiagonalFamily` tests for the structure. The binary constraints
xᵢ(1 − xᵢ) = 0 and the box (xᵢ − l)(u − xᵢ) ≥ 0, for example, are

    DiagonalFamily(zeros(n), fill(0.5, n), ones(n); label = :equality)
    DiagonalFamily(fill(-l * u, n), fill((l + u) / 2, n), ones(n);
                   label = :inequality)
"""
DiagonalFamily

function (::Type{DiagonalFamily{T}})(c₀::AbstractVector, b₀::AbstractVector,
                                     d₀::AbstractVector; label::Symbol,
                                     into = nothing, weights = nothing
                                     )::ConstraintFamily where {T}
    n = length(c₀)
    length(b₀) == n == length(d₀) || throw(DimensionMismatch(
        "c₀, b₀ and d₀ have lengths $(length(c₀)), $(length(b₀)) and " *
        "$(length(d₀)); they must match"))
    (all(isreal, c₀) && all(isreal, d₀)) || throw(ArgumentError(
        "c₀ and d₀ must be real (the form is Hermitian)"))
    c₀, b₀, d₀ = _inPrecision(T, real.(c₀)), _inPrecision(T, b₀),
                 _inPrecision(T, real.(d₀))                     # copies
    r = _familyWeights(weights, n, b₀, real(T))
    representative = Quadratic{T}(n; c = sum(r .* c₀), b = r .* b₀,
                                  D = r .* d₀)
    return _newFamily(representative, _DiagonalUpdate(c₀, b₀, d₀),
                      _DiagonalCombine(), _DiagonalErrors(c₀, b₀, d₀), n,
                      label, into, nothing)
end

function (::Type{DiagonalFamily})(c₀::AbstractVector, b₀::AbstractVector,
                                  d₀::AbstractVector; weights = nothing,
                                  options...)::ConstraintFamily
    T = float(promote_type(eltype(c₀), eltype(b₀), eltype(d₀),
                           weights === nothing ? Bool : eltype(weights)))
    return DiagonalFamily{T}(c₀, b₀, d₀; weights, options...)
end

"""
    ProductFamily(s, t, a, α; label, into = nothing, weights = nothing,
                  blockSizes = nothing, written = nothing)
    ProductFamily{T}(s, t, a, α; label, into = nothing, weights = nothing,
                     blockSizes = nothing, written = nothing)

The family of constraints each a coordinate's affine form times one fixed
affine form of the family's variable x,

    qᵢ(x) = Re[conj(sᵢwᵢ + tᵢ)(aᴴx + α)],   i = 1, …, n,

where w = x by default: one block of n coordinates. With `blockSizes` the
variable has blocks of those sizes, and the coordinates w are those of the
`written` blocks (consecutive ones, all by default) while the fixed side
spans every block: `a` has the length of x, and `s` and `t` that of the
written blocks. Level two of subset sum's pivots yⁱⱼ(yⁱₖ − xₖ) = 0, for
example, are written on yⁱ with the fixed side on x and yⁱ: `blockSizes =
[n, n]` and `written = [2]`.

The representative for a real vector r is Σᵢ rᵢqᵢ = Re[conj(uᴴx + β)(aᴴx + α)]
with the written side u = r ∘ conj(s) on the written rows (zero elsewhere)
and β = rᵀt, built as `LowRank([((u, β), (a, α))]; weights = [-1])`: rank 2
on every block, the update writing one column of U (the first) and one
offset, `weights` setting the first r (all ones by default). The combine
rule forms that column and its offset from λ times the representative's and
ν times the compressed constraint's, and copies the fixed side (a, α), the
family's fixed column, and the core. Its point errors are E[i, 1] = qᵢ(x)
and E[i, 1 + k] = Re[conj(sᵢyₖᵢ)(aᴴyₖ)], yₖᵢ the field's entry at wᵢ.
Families with equal fixed sides share one column in an evaluation slot.

The interval families of subset sum (`subsetSum.tex`, level one), for
example, are (s, t, a, α) = (1, 0, 1, −l), (1, 0, −1, u), (−1, 1, 1, −l) and
(−1, 1, −1, u): xᵢ(1ᵀx − l) ≥ 0, xᵢ(u − 1ᵀx) ≥ 0, (1 − xᵢ)(1ᵀx − l) ≥ 0 and
(1 − xᵢ)(u − 1ᵀx) ≥ 0. The element type T and `{T}` work as for
[`DiagonalFamily`](@ref).
"""
ProductFamily

function (::Type{ProductFamily{T}})(s::AbstractVector, t::AbstractVector,
                                    a::AbstractVector, α::Number;
                                    label::Symbol, into = nothing,
                                    weights = nothing, blockSizes = nothing,
                                    written = nothing
                                    )::ConstraintFamily where {T}
    n = length(s)
    length(t) == n || throw(DimensionMismatch(
        "s and t have lengths $(length(s)) and $(length(t)); they must " *
        "match"))
    sizes = blockSizes === nothing ? [length(a)] : collect(Int, blockSizes)
    rows = _writtenRows(sizes, written)
    length(a) == sum(sizes) || throw(DimensionMismatch(
        "a has length $(length(a)); the blocks hold $(sum(sizes))"))
    length(rows) == n || throw(DimensionMismatch(
        "s, t and a have lengths $(length(s)), $(length(t)) and " *
        "$(length(a)); s and t must have the length of the written " *
        "blocks, $(length(rows))"))
    s, t, a, α = _inPrecision(T, s), _inPrecision(T, t), _inPrecision(T, a),
                 _inPrecision(T, α)                             # copies
    r = _familyWeights(weights, n, s, real(T))
    u = fill!(similar(a, T, length(a)), 0)
    view(u, rows) .= r .* conj.(s)
    representative = Quadratic{T}(length(a); blockSizes, lowRank = LowRank{T}(
        [((u, sum(r .* t)), (a, α))]; weights = [-1]))
    return _newFamily(representative, _ProductUpdate(s, t, rows),
                      _ProductCombine(), _ProductErrors(s, t, a, α, rows), n,
                      label, into, [2])
end

function (::Type{ProductFamily})(s::AbstractVector, t::AbstractVector,
                                 a::AbstractVector, α::Number;
                                 weights = nothing,
                                 options...)::ConstraintFamily
    T = float(promote_type(eltype(s), eltype(t), eltype(a), typeof(α),
                           weights === nothing ? Bool : eltype(weights)))
    return ProductFamily{T}(s, t, a, α; weights, options...)
end

"""
    PointwiseFamily(n; fields, c = 0, b = 0, d = 0, couplings = (), label,
                    into = nothing, weights = nothing)
    PointwiseFamily{T}(n; fields, …)

The family of n pointwise constraints on m blocks of n coordinates each,
block k of field `fields[k]` (`:real` or `:complex`), constraint i joining
the i-th coordinates of every block,

    qᵢ(x) = cᵢ + 2 Σₖ Re(conj(bₖᵢ)xₖᵢ) − Σₖ dₖᵢ|xₖᵢ|²
            − 2 Σ₍ₖ,ₗ₎ Re(conj(xₖᵢ)ξₖₗᵢ xₗᵢ),   i = 1, …, n,

with c and d real. `c` is a vector of length n or a number for all; `b`
and `d` hold one entry per block, each a vector of length n or a number for
all (or are one number for every block); `couplings` holds pairs
`(k, l) => ξₖₗ` of different blocks, each ξₖₗ a vector of length n or a
number, a pair (l, k) read as (k, l) with conj(ξₖₗ). Blocks of different
fields make the family's variable mixed (manual §4.6): the perspective
envelope M²ρᵢ − |pᵢ|² ≥ 0 of a real density beside a complex field is
`PointwiseFamily(n; fields = [:real, :complex], b = [M² / 2, 0],
d = [0, 1], label = :inequality)`, and a field of several components takes
a block for each. A datum whose imaginary part real blocks would not see
(b on a real block, ξ between two real blocks) must be real.

The representative for a real vector r is Σᵢ rᵢqᵢ: the constant Σᵢ rᵢcᵢ,
on each block k the linear part r ∘ bₖ and the diagonal r ∘ dₖ, and for
each pair a pointwise coupling with values r ∘ ξₖₗ; `weights` sets the
first r (ones by default). The combine rule forms λR + νQ part by part.
Its point errors are E[i, 1] = qᵢ(x) and, for the field yⱼ, E[i, 1 + j]
= −Σₖ dₖᵢ|yⱼₖᵢ|² − 2Σ₍ₖ,ₗ₎ Re(conj(yⱼₖᵢ)ξₖₗᵢ yⱼₗᵢ); its cross pairings have
closed forms, as have its pairings (`pairings!`).

The representative's element type is T, made real for a mixed family and
complex for one on complex blocks (one on real blocks refuses a complex T);
without `{T}`, the floating-point promotion of the data's (and the
weights') element types, real on real blocks. `family isa PointwiseFamily`
tests for the structure.
"""
PointwiseFamily

function (::Type{PointwiseFamily{T}})(n::Integer; fields, c = 0, b = 0, d = 0,
                                      couplings = (), label::Symbol,
                                      into = nothing, weights = nothing
                                      )::ConstraintFamily where {T}
    n >= 1 || throw(ArgumentError("a pointwise family needs n ≥ 1"))
    fields = _pointwiseFields(fields)
    m = length(fields)
    onComplex = map(==(:complex), fields)
    mixed = any(onComplex) && !all(onComplex)
    S = mixed ? real(T) : all(onComplex) ? complex(T) : T
    S <: Complex && !any(onComplex) && throw(ArgumentError(
        "a family on real blocks has a real element type; got $T"))
    RealT = real(S)
    like = _pointwiseLike(c, b, d, couplings, m)
    # The data as columns, in their fields; then the checks of what real
    # blocks would not see.
    c = _pointwiseColumns(like, c, n, 1, "c")
    B = _pointwiseColumns(like, b, n, m, "b")
    D = _pointwiseColumns(like, d, n, m, "d")
    pairs, Ξ = _pointwiseCouplings(like, couplings, n, m)
    all(isreal, c) && all(isreal, D) || throw(ArgumentError(
        "c and d must be real (the form is Hermitian)"))
    for k in 1:m
        onComplex[k] || all(isreal, view(B, :, k)) || throw(ArgumentError(
            "b has imaginary parts on block $k, which is real"))
    end
    for (p, (k, l)) in enumerate(pairs)
        onComplex[k] || onComplex[l] || all(isreal, view(Ξ, :, p)) ||
            throw(ArgumentError(
                "the coupling between the real blocks $k and $l must be real"))
    end
    c, D = _inPrecision(RealT, real.(vec(c))), _inPrecision(RealT, real.(D))
    B = any(onComplex) ? Complex{RealT}.(B) : _inPrecision(RealT, real.(B))
    Ξ = any(p -> onComplex[p[1]] || onComplex[p[2]], pairs) ?
        Complex{RealT}.(Ξ) : _inPrecision(RealT, real.(Ξ))
    r = _familyWeights(weights, n, c, RealT)
    terms = isempty(pairs) ? nothing :
            [PointwiseCoupling(k, l, r .* view(Ξ, :, p))
             for (p, (k, l)) in enumerate(pairs)]
    rows = mixed ? n * (m + count(onComplex)) : n * m
    representative = Quadratic{S}(
        rows; c = sum(r .* c), b = vec(r .* B), D = vec(r .* D),
        couplings = terms, blockSizes = fill(n, m),
        fields = mixed ? fields : nothing)
    layout = representative.layout
    return _newFamily(representative,
                      _PointwiseUpdate(c, B, D, pairs, Ξ, layout),
                      _PointwiseCombine(),
                      _PointwiseErrors(c, B, D, pairs, Ξ, layout), n, label,
                      into, nothing)
end

function (::Type{PointwiseFamily})(n::Integer; fields, c = 0, b = 0, d = 0,
                                   couplings = (), weights = nothing,
                                   options...)::ConstraintFamily
    T = float(promote_type(_pointwiseEltype((c, b, d, couplings)),
                           weights === nothing ? Bool : eltype(weights)))
    # On real blocks alone the data are real, whatever their type: checked
    # by value, as on a mixed family's real blocks.
    any(==(:complex), _pointwiseFields(fields)) || (T = real(T))
    return PointwiseFamily{T}(n; fields, c, b, d, couplings, weights,
                              options...)
end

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

"""
    ScalarConstraint(q; label, into = nothing)
    ScalarConstraint{T}(q; label, into = nothing)

One constraint q(x) ≥ 0 (or = 0) as a family of one: n_f = 1. Its update
changes nothing and it has no compressed constraint, so its compressed
multiplier stays inactive; it enters an evaluation slot's quadratic as λ_f q,
the multiplier weighting the core of its factored part, all of whose columns
are fixed (and merge with equal fixed columns of other terms). Its point
errors pair q with each column: E[1, 1] = q(x) and E[1, 1 + k] = −yₖᴴAyₖ.
The family holds a copy of q, in T with `{T}`; a scalar constraint is the
family without a combine function. The interval constraint
(1ᵀx − l)(u − 1ᵀx) ≥ 0, for example, is

    ScalarConstraint(Quadratic(n; lowRank = LowRank(
        [((ones(n), -l), (-ones(n), u))]; weights = [-1])); label = :inequality)
"""
ScalarConstraint

function (::Type{ScalarConstraint{T}})(q::Quadratic; label::Symbol,
                                       into = nothing
                                       )::ConstraintFamily where {T}
    R = _asEltype(T, q)                                  # a copy
    return _newFamily(R, _ScalarUpdate(), nothing, _ScalarErrors(R), 1, label,
                      into, :all)
end

((::Type{ScalarConstraint})(q::Quadratic{T};
                            options...)::ConstraintFamily) where {T} =
    ScalarConstraint{T}(q; options...)

"""
    LiftedFamily(base, w, w′; blockSizes = nothing, at = nothing,
                 label = nothing, into = nothing, weights = nothing)
    LiftedFamily{T}(base, w, w′; …)

The lifted copies of the constraints of `base`, a [`DiagonalFamily`](@ref)
or a [`PointwiseFamily`](@ref) of real data on real blocks or of any data
on complex blocks, or a [`RuleFamily`](@ref) of real data (below), between
two columns of a lift's moment (developer notes §10, "Lifted copies"). A
lift along a direction w on the variable x adds the variable field
y = x(wᵀx), and beside the point's column (1, x) the column (wᵀx, y). With
Q̂ᵢ = [cᵢ bᵢᵀ; bᵢ −Aᵢ] the homogeneous matrix of the constraint
qᵢ(x) = cᵢ + 2bᵢᵀx − xᵀAᵢx of `base`, the lifted copy of qᵢ between two
columns is their pairing under Q̂ᵢ, a quadratic of x and the variable
fields with the scalars wᵀx substituted:

- `w = nothing`, the point's column with that of w′ and its field y′:

      cᵢ(w′ᵀx) + bᵢᵀy′ + (w′ᵀx)(bᵢᵀx) − xᵀAᵢy′,

  which is (w′ᵀx)qᵢ(x) at y′ = x(w′ᵀx);
- `w == w′` (equal entry for entry), a field's column with itself:

      cᵢ(wᵀx)² + 2(wᵀx)(bᵢᵀy) − yᵀAᵢy = (wᵀx)²qᵢ(x);

- otherwise the columns of two fields, y of w and y′ of w′:

      cᵢ(wᵀx)(w′ᵀx) + (wᵀx)(bᵢᵀy′) + (w′ᵀx)(bᵢᵀy) − yᵀAᵢy′
          = (wᵀx)(w′ᵀx)qᵢ(x).

The family's variable is x, every block of it, followed by the blocks of
`base` in each variable field (y, then y′), and a direction is a vector on
x. By default x is the variable of `base`; `blockSizes` gives x's blocks
when it has more, and `at` those of them that `base` is on (by default
`base.into`, or the first ones). `label` is that of `base` for an equality
and for a column with itself, where the copy keeps the sign of qᵢ; a copy
of an inequality between two different columns has the sign of the scalars'
product, which the caller states with `label`.

The representative for a real vector r is the sum of the copies weighted by
r, `weights` setting the first r (ones by default): a linear part (the
point's column), the diagonal r ∘ dₖ or pointwise couplings between the
columns' blocks for the terms through Aᵢ, a factor group on x of the
directions with the core Σᵢ rᵢcᵢ, and for each product of a scalar with
bᵢᵀy a rank-2 group whose written column is r ∘ bₖ. The directions are
fixed columns, which merge in an evaluation slot with those of every other
copy on the same blocks. The point errors are the copies at x and at each
field of the moment, and the pairings, their derivatives and gradient
norms have closed forms. On complex vectors the family is the Hermitian
form of these real quadratics, as a real family of a complex Lagrangian
is. The element type T and `{T}` work as for [`DiagonalFamily`](@ref),
and `family isa LiftedFamily` tests for the structure.

**A rule family's copies.** For a [`RuleFamily`](@ref) of real data,
Aᵢ = Σⱼₗ Lⱼᵀeᵢ Θ[i, j, l] eᵢᵀLₗ, and the terms through it are a rule term
of the representative's: for a field's column with itself the rule on the
field's block at the parameter r ∘ Θ, and otherwise a rule over the two
columns' blocks (x's block of `base`, which must then be x's last, and the
field's; or the two fields') at order 2r, r ∘ Θ/2 between the two
columns' ports and zero on each one's own. In a Lagrangian these meet the
objective's rule on x's block, and each other, in one rule over x's block
and every field's (manual §7.2), which the methods of products take
(developer notes §11, "A rule family and its lifted copies"). The copies
of a rule family of complex data are not built yet.

**Complex data, the complex lift.** For a `base` on complex blocks (a
complex `DiagonalFamily`, or a `PointwiseFamily` whose blocks are all
complex), with qᵢ(x) = cᵢ + 2Re(bᵢᴴx) − xᴴAᵢx, x is complex, every block
of it, the directions may be complex, and the lift is along the Hermitian
moment: a field's column is (t, y) with t = xᴴw and y = x(xᴴw), and the
copy between the columns (t, η) and (t′, η′) is

    conj(t)cᵢt′ + conj(t)bᵢᴴη′ + (ηᴴbᵢ)t′ − ηᴴAᵢη′,

conj(t)t′qᵢ(x) at a lifted point (t = 1, η = x for the point's column). A
field's column with itself gives the real copy |t|²qᵢ(x), one constraint
for each qᵢ, with the label of `base`. Between two different columns a
copy is complex: its real and imaginary parts are two equalities, so the
family holds 2n constraints, the real parts first, and its representative
for r ∈ ℝ²ⁿ is Re Σᵢ conj(ρᵢ) copyᵢ with ρ = r[1:n] + i·r[n+1:2n]; a copy
of an inequality there has no sign, and is refused. The representative is
then a mixed quadratic on complex blocks ([`isMixed`](@ref)), its element
type T real: the linear part, the terms through Aᵢ and the scalars'
product on x are proper, complex parts, and each product of a scalar with
bᵢᴴη, Re((uᴴx)(vᴴη)), is a real factor group of rank four on the realified
rows of x and η's blocks, the real and imaginary parts' columns of
ρ ∘ bₖ or conj(ρ) ∘ bₖ written and the direction's fixed. Such a family
goes into a mixed Lagrangian, its blocks onto complex ones (a complex
program's objective with `embed` or `realified`, manual §4.6).
"""
LiftedFamily

function (::Type{LiftedFamily{T}})(base::ConstraintFamily, w,
                                   w′::AbstractVector; blockSizes = nothing,
                                   at = nothing, label = nothing,
                                   into = nothing, weights = nothing
                                   )::ConstraintFamily where {T}
    T <: Real || throw(ArgumentError(
        "a family of lifted copies has a real element type, that of its " *
        "data or, for complex data, of its mixed representative; got $T " *
        "(a complex Lagrangian converts a real family)"))
    (; c, B, D, pairs, Ξ, complex, rule) = _pointwiseData(base)
    n, m = size(B)
    sizes = blockSizes === nothing ?
            copy(base.representative.layout.sizes) : collect(Int, blockSizes)
    blocks = at !== nothing ? collect(Int, at) :
             (blockSizes !== nothing && base.into !== nothing) ?
             copy(base.into) : collect(1:m)
    (length(blocks) == m && allunique(blocks) &&
     all(k -> 1 <= k <= length(sizes), blocks)) || throw(ArgumentError(
        "`at` names the $m blocks of x that the base family is on, among " *
        "its $(length(sizes)); got $blocks"))
    all(k -> sizes[k] == n, blocks) || throw(DimensionMismatch(
        "the base family's blocks hold $n coordinates each; the blocks " *
        "$blocks of x hold $(sizes[blocks])"))
    nx = sum(sizes)
    kind = w === nothing ? :point : _sameDirection(w, w′) ? :square : :cross
    # A rule over the point's block and a field's takes adjacent blocks.
    rule === nothing || kind !== :point || blocks == [length(sizes)] ||
        throw(ArgumentError(
            "the point's copy of a RuleFamily takes the rule over x's " *
            "block and the field's, adjacent: the base's block is the " *
            "last of x's (`at` = [$(length(sizes))]); got $blocks. Order " *
            "x's blocks so for the family, with the direction's rows, and " *
            "place them with `into`"))
    directions = kind === :cross ? (w, w′) : (w′,)
    for direction in directions
        length(direction) == nx || throw(DimensionMismatch(
            "a direction has length $(length(direction)); x has $nx " *
            (complex ? "coordinates" : "rows")))
        complex || all(isreal, direction) || throw(ArgumentError(
            "a direction of a family of lifted copies of real data is " *
            "real (a complex direction lifts a family on complex blocks)"))
    end
    if complex && kind !== :square
        (base.label === :equality && label in (nothing, :equality)) ||
            throw(ArgumentError(
                "a lifted copy of complex data between two different " *
                "columns is complex, its real and imaginary parts " *
                "equalities: a copy of an inequality there has no sign, " *
                "and is refused"))
        label = :equality
    elseif label === nothing
        (base.label === :equality || kind === :square) ||
            throw(ArgumentError(
                "a lifted copy of an inequality between two different " *
                "columns has the sign of the scalars' product: state it " *
                "with `label`"))
        label = base.label
    end
    if complex
        # c and D real, B, Ξ and the directions complex (copies).
        c, D = _inPrecision(T, c), _inPrecision(T, D)
        B, Ξ = Complex{T}.(B), Complex{T}.(Ξ)
    else
        c, B, D, Ξ = _inPrecision(T, c), _inPrecision(T, B),
                     _inPrecision(T, D), _inPrecision(T, Ξ)     # copies
    end
    S = complex ? Complex{T} : T
    W = similar(c, S, nx, length(directions))
    for (j, direction) in enumerate(directions)
        view(W, :, j) .= _movedTo(c, complex ? S.(direction) :
                                               T.(real.(direction)))
    end
    starts = cumsum([0; sizes[1:end-1]])
    # A rule family's data as copies in T (its rule shared).
    rule === nothing ||
        (rule = _RuleData(c, _inPrecision(T, rule.b), _inPrecision(T, rule.Θ),
                          _inPrecision(T, rule.G), rule.rule))
    data = _LiftedData(kind, c, B, D, pairs, Ξ, W,
                       [starts[k]+1 : starts[k]+n for k in blocks], nx,
                       complex, rule)
    count = complex && kind !== :square ? 2n : n
    r = _familyWeights(weights, count, c, T)
    representative, update, fixedColumns = complex ?
        _complexLiftedRepresentative(T, data, sizes, blocks, r) :
        _liftedRepresentative(T, data, sizes, blocks, r)
    return _newFamily(representative, update,
                      _LiftedCombine(update.coreGroup, complex ? 2 : 1),
                      _LiftedErrors(data), count, label, into, fixedColumns)
end

function (::Type{LiftedFamily})(base::ConstraintFamily, w, w′::AbstractVector;
                                weights = nothing,
                                options...)::ConstraintFamily
    T = float(promote_type(
        real(eltype(base.representative)), real(eltype(w′)),
        w === nothing ? Bool : real(eltype(w)),
        weights === nothing ? Bool : eltype(weights)))
    return LiftedFamily{T}(base, w, w′; weights, options...)
end

"""
    DefinitionFamily(w; blockSizes = nothing, label = :equality,
                     into = nothing, weights = nothing)
    DefinitionFamily{T}(w; …)

The definition of the variable field of a lift along the real direction w,
y = x(wᵀx), as a family of one constraint per coordinate of x,

    qᵢ(x, y) = yᵢ − xᵢ(wᵀx),   i = 1, …, n,

on x's blocks followed by their copies, the blocks of y (`blockSizes` gives
x's; one block by default). In a lift's moment it says that the column of
w, (wᵀx, y), is the moment's matrix applied to w (developer notes §10,
"Lifted copies").

The representative for a real vector r is Σᵢ rᵢqᵢ: the linear part r/2 on
y and a rank-2 factor group on x, the product −(rᵀx)(wᵀx), whose written
column is r and whose fixed column is w; `weights` sets the first r (ones
by default). Its point errors are E[i, 1] = qᵢ(x, y) and, for a field
(ξ, η) of the moment, E[i, 1 + k] = −ξᵢ(wᵀξ); its pairings, their
derivatives and gradient norms have closed forms. The element type T and
`{T}` work as for [`LiftedFamily`](@ref), and `family isa
DefinitionFamily` tests for the structure.

**The complex lift.** With a complex element type T, a complex w's or
`{T}`'s, the family is the definition of the complex lift's field,
y = x(xᴴw) on complex blocks, qᵢ(x, y) = yᵢ − xᵢ(xᴴw), whose real and
imaginary parts are two constraints: 2n of them, the real parts first. Its
representative for r ∈ ℝ²ⁿ is Re Σᵢ conj(ρᵢ)qᵢ with
ρ = r[1:n] + i·r[n+1:2n], a complex quadratic: the linear part ρ/2 on y and
the product −Re((ρᴴx)(xᴴw)), a complex group of rank two on x whose written
column is ρ and whose fixed column is w. Its point errors are the real and
imaginary parts of qᵢ(x, y) and of −ξᵢ(ξᴴw) for a field (ξ, η).
"""
DefinitionFamily

function (::Type{DefinitionFamily{T}})(w::AbstractVector;
                                       blockSizes = nothing,
                                       label::Symbol = :equality,
                                       into = nothing, weights = nothing
                                       )::ConstraintFamily where {T}
    complex = T <: Complex
    nx = length(w)
    nx >= 1 || throw(ArgumentError("a direction has at least one entry"))
    complex || all(isreal, w) || throw(ArgumentError(
        "the direction of a family of definitions of a real lift is real " *
        "(a complex element type defines the complex lift's field)"))
    sizes = blockSizes === nothing ? [nx] : collect(Int, blockSizes)
    sum(sizes) == nx || throw(DimensionMismatch(
        "the direction has length $nx; the blocks of x hold $(sum(sizes))"))
    w = complex ? T.(w) : _inPrecision(T, real.(w))             # a copy
    count = complex ? 2nx : nx
    r = _familyWeights(weights, count, w, real(T))
    # ρ = r[1:n] + i·r[n+1:2n] for the complex lift, and r otherwise.
    ρ = complex ? Base.complex.(view(r, 1:nx), view(r, nx+1:2nx)) : r
    b = fill!(similar(w, T, 2nx), 0)
    view(b, nx+1:2nx) .= ρ ./ 2
    U = similar(w, T, nx, 2)
    view(U, :, 1) .= ρ
    view(U, :, 2) .= w
    C = _movedTo(w, T[0 1; 1 0] ./ 2)
    group = LowRank{T}(U, fill!(similar(w, T, 2), 0), C;
                       support = collect(1:length(sizes)))
    # (The parts as given, which the update writes: no square is completed.)
    representative = Quadratic{T}(2nx; b, lowRank = group,
                                  blockSizes = [sizes; sizes],
                                  completeSquares = false)
    return _newFamily(representative, _DefinitionUpdate(nx, complex),
                      _DefinitionCombine(), _DefinitionErrors(w, complex),
                      count, label, into, [2])
end

function (::Type{DefinitionFamily})(w::AbstractVector; weights = nothing,
                                    options...)::ConstraintFamily
    T = float(promote_type(eltype(w),
                           weights === nothing ? Bool : real(eltype(weights))))
    return DefinitionFamily{T}(w; weights, options...)
end

function Base.show(io::IO, family::ConstraintFamily)::Nothing
    kind = family isa DiagonalFamily ? "DiagonalFamily" :
           family isa ProductFamily ? "ProductFamily" :
           family isa ScalarConstraint ? "ScalarConstraint" :
           family isa PointwiseFamily ? "PointwiseFamily" :
           family isa RuleFamily ? "RuleFamily" :
           family isa LiftedFamily ? "LiftedFamily" :
           family isa DefinitionFamily ? "DefinitionFamily" :
                                         "ConstraintFamily"
    # A mixed family's blocks by their coordinates, with their fields.
    layout = family.representative.layout
    print(io, kind, "{", eltype(family.representative), "}(", family.count,
          " ", family.label, " constraint", family.count == 1 ? "" : "s",
          " on blocks of sizes ", _coordinateSizes(layout))
    isMixed(layout) && print(io, " of fields ", layout.fields)
    family.into === nothing || print(io, " placed into ", family.into)
    print(io, ")")
end

Adapt.adapt_structure(to, family::ConstraintFamily)::ConstraintFamily =
    ConstraintFamily(adapt(to, family.representative),
                     adapt(to, family.update!), adapt(to, family.combine!),
                     adapt(to, family.errors!), family.count, family.into,
                     family.label, family.fixedColumns,
                     adapt(to, family.crossPairings!),
                     adapt(to, family.pairings!),
                     adapt(to, family.errorsAlong!),
                     adapt(to, family.gradientNorms!))

# =============================================================================
# The built-in structures' functions
# =============================================================================

# DiagonalFamily: the representative for r is Σᵢ rᵢqᵢ.
function (update::_DiagonalUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    R.c = sum(r .* update.c₀)
    R.b .= r .* update.b₀
    R.D.diag .= r .* update.d₀
    return R
end

function (::_DiagonalCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                              Q::Quadratic)::Quadratic
    T.c = λ * R.c + ν * Q.c      # reads Q.c before writing T.c, which may be it
    T.b .= λ .* R.b .+ ν .* Q.b
    T.D.diag .= λ .* R.D.diag .+ ν .* Q.D.diag
    return T
end

function (errors::_DiagonalErrors)(E::AbstractMatrix, x::AbstractVector,
                                   Y::AbstractMatrix)::AbstractMatrix
    (; c₀, b₀, d₀) = errors
    view(E, :, 1) .= c₀ .+ 2 .* real.(conj.(b₀) .* x) .- d₀ .* abs2.(x)
    size(Y, 2) > 0 && (view(E, :, 2:size(E, 2)) .= .-d₀ .* abs2.(Y))
    return E
end

# ProductFamily: column 1 of the representative's group and its offset are
# written; column 2, the fixed side (a, α), and the core never are.
function (update::_ProductUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    group = only(R.lowRank)
    # The other rows of the column stay zero.
    view(group.U, update.rows, 1) .= r .* conj.(update.s)
    fill!(view(group.β, 1:1), sum(r .* update.t))
    return R
end

function (::_ProductCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                             Q::Quadratic)::Quadratic
    target, representative, compressed =
        only(T.lowRank), only(R.lowRank), only(Q.lowRank)
    view(target.U, :, 1) .= λ .* view(representative.U, :, 1) .+
                            ν .* view(compressed.U, :, 1)
    view(target.β, 1:1) .= λ .* view(representative.β, 1:1) .+
                           ν .* view(compressed.β, 1:1)
    # The fixed side and the core, copied, never rounded.
    view(target.U, :, 2) .= view(representative.U, :, 2)
    view(target.β, 2:2) .= view(representative.β, 2:2)
    target.C .= representative.C
    T.c = λ * R.c + ν * Q.c
    return T
end

function (errors::_ProductErrors)(E::AbstractMatrix, x::AbstractVector,
                                  Y::AbstractMatrix)::AbstractMatrix
    (; s, t, a, α, rows) = errors
    # The fixed side's values as sums of broadcasts (developer notes §9):
    # nothing of size n (or n × K) is formed for them on a device.
    fixedSide = _sumOf(_innerTerm, a, x) + α             # aᴴx + α
    view(E, :, 1) .= real.(conj.(s .* view(x, rows) .+ t) .* fixedSide)
    if size(Y, 2) > 0
        fixedSides = _columnSums(_innerTerm, a, Y)       # aᴴyₖ, 1 × K
        view(E, :, 2:size(E, 2)) .= real.(conj.(s .* view(Y, rows, :)) .*
                                          fixedSides)
    end
    return E
end

# ScalarConstraint: nothing to write, and the pairing of q with each column.
(::_ScalarUpdate)(R::Quadratic, r)::Quadratic = R

function (errors::_ScalarErrors)(E::AbstractMatrix, x::AbstractVector,
                                 Y::AbstractMatrix)::AbstractMatrix
    q = errors.q
    values = [evaluate(q, x)]
    if size(Y, 2) > 0
        # ŷₖ = (0, yₖ): the quadratic part alone.
        top = fill!(similar(Y, eltype(Y), 1), 0)
        append!(values, [hPair(q, Lifted(top, view(Y, :, k:k)))
                         for k in axes(Y, 2)])
    end
    copyto!(E, reshape(values, 1, :))
    return E
end

# PointwiseFamily: the representative for r is Σᵢ rᵢqᵢ, each block's
# entries written through the representative's rows (`_writeBlock!`), each
# coupling's values in its field.
function (update::_PointwiseUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    (; c, B, D, Ξ, layout) = update
    R.c = sum(r .* c)
    for k in axes(B, 2)
        _writeBlock!(R.b, layout, k, r, view(B, :, k))
        _writeBlock!(R.D.diag, layout, k, r, view(D, :, k))
    end
    for (p, coupling) in enumerate(something(R.couplings, ()))
        ξ = view(Ξ, :, p)
        coupling.ξ .= r .* (eltype(coupling.ξ) <: Real ? real.(ξ) : ξ)
    end
    return R
end

function (::_PointwiseCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                               Q::Quadratic)::Quadratic
    T.c = λ * R.c + ν * Q.c      # reads Q.c before writing T.c, which may be it
    T.b .= λ .* R.b .+ ν .* Q.b
    T.D.diag .= λ .* R.D.diag .+ ν .* Q.D.diag
    for (target, x, y) in zip(something(T.couplings, ()),
                              something(R.couplings, ()),
                              something(Q.couplings, ()))
        target.ξ .= λ .* x.ξ .+ ν .* y.ξ
    end
    return T
end

function (errors::_PointwiseErrors)(E::AbstractMatrix, x::AbstractVector,
                                    Y::AbstractMatrix)::AbstractMatrix
    (; c, B, D, pairs, Ξ) = errors
    z = _pointwiseCoordinates(errors, x)
    e = view(E, :, 1)
    e .= c
    for k in axes(B, 2)
        zₖ = _pointwiseBlock(z, errors, k)
        e .+= 2 .* real.(conj.(view(B, :, k)) .* zₖ) .-
              view(D, :, k) .* abs2.(zₖ)
    end
    for (p, (k, l)) in enumerate(pairs)
        e .-= 2 .* real.(conj.(_pointwiseBlock(z, errors, k)) .*
                         view(Ξ, :, p) .* _pointwiseBlock(z, errors, l))
    end
    size(Y, 2) == 0 && return E
    Z = _pointwiseCoordinates(errors, Y)
    F = fill!(view(E, :, 2:size(E, 2)), 0)
    for k in axes(D, 2)
        F .-= view(D, :, k) .* abs2.(_pointwiseBlock(Z, errors, k))
    end
    for (p, (k, l)) in enumerate(pairs)
        F .-= 2 .* real.(conj.(_pointwiseBlock(Z, errors, k)) .*
                         view(Ξ, :, p) .* _pointwiseBlock(Z, errors, l))
    end
    return E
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

# LiftedFamily: the representative for r is Σᵢ rᵢ times the pairing of the
# family's two columns under Q̂ᵢ, written part by part (`_LiftedUpdate`,
# src/types.jl): the linear part of the point's column, the diagonal or the
# couplings' values, the core that carries Σᵢ rᵢcᵢ and the written columns
# r ∘ Bₖ; for complex data the complex lift's (`_writeComplexLifted!`).
function (update::_LiftedUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    update.data.complex && return _writeComplexLifted!(R, update, r)
    (; data, coreGroup, pattern, columnGroups, written, diagonalRows,
     couplingSources, halved) = update
    (; kind, c, B, D, Ξ, W, nx) = data
    n = length(c)
    constant = sum(r .* c)
    if kind === :point
        view(R.b, 1:nx) .= (constant / 2) .* view(W, :, 1)
        for k in axes(B, 2)
            view(R.b, nx+(k-1)*n+1 : nx+k*n) .= r .* view(B, :, k) ./ 2
        end
    end
    for (k, rows) in enumerate(diagonalRows)
        view(R.D.diag, rows) .= r .* view(D, :, k)
    end
    for (coupling, (source, index)) in zip(something(R.couplings, ()),
                                           couplingSources)
        values = view(source === :D ? D : Ξ, :, index)
        coupling.ξ .= halved ? r .* values ./ 2 : r .* values
    end
    coreGroup == 0 || (R.lowRank[coreGroup].C .= constant .* pattern)
    for (g, rows) in zip(columnGroups, written)
        U = R.lowRank[g].U
        for (k, range) in enumerate(rows)
            view(U, range, 1) .= r .* view(B, :, k)
        end
    end
    data.rule === nothing || _writeRuleLifted!(only(R.rules).ϑ, data, r)
    return R
end

# Every part of the representative is linear in r: the core of the group
# that carries Σᵢ rᵢcᵢ, whose columns are the directions, and the first
# column of every other group (the first two for complex data), whose
# other columns are a direction's and whose core is fixed; and a rule
# family's copies' rule term.
function (combine::_LiftedCombine)(T::Quadratic, λ::Real, R::Quadratic,
                                   ν::Real, Q::Quadratic)::Quadratic
    T.c = λ * R.c + ν * Q.c      # reads Q.c before writing T.c, which may be it
    T.b === nothing || (T.b .= λ .* R.b .+ ν .* Q.b)
    T.D === nothing || (T.D.diag .= λ .* R.D.diag .+ ν .* Q.D.diag)
    for (target, x, y) in zip(something(T.couplings, ()),
                              something(R.couplings, ()),
                              something(Q.couplings, ()))
        target.ξ .= λ .* x.ξ .+ ν .* y.ξ
    end
    T.rules === nothing || _combineRuleTerms!(T, λ, R, ν, Q)
    w = combine.written
    for (g, (target, x, y)) in enumerate(zip(something(T.lowRank, ()),
                                             something(R.lowRank, ()),
                                             something(Q.lowRank, ())))
        if g == combine.coreGroup
            target.C .= λ .* x.C .+ ν .* y.C
            target.U .= x.U
        else
            fixed = w+1:size(target.U, 2)
            view(target.U, :, 1:w) .= λ .* view(x.U, :, 1:w) .+
                                      ν .* view(y.U, :, 1:w)
            view(target.U, :, fixed) .= view(x.U, :, fixed)
            target.C .= x.C
        end
        target.β .= x.β
    end
    return T
end

# The copies at the point, the pairing of its two columns, and at each
# field of the moment, the pairing of the field's (`_liftedColumns`), the
# real parts and, for a complex copy, the imaginary parts below them
# (`_addLiftedPairing!`).
function (errors::_LiftedErrors)(E::AbstractMatrix, x::AbstractVector,
                                 Y::AbstractMatrix)::AbstractMatrix
    data = errors.data
    a, b = _liftedColumns(data, x, 1)
    _addLiftedPairing!(fill!(view(E, :, 1), 0), data, 1, a, b)
    size(Y, 2) == 0 && return E
    a, b = _liftedColumns(data, Y, 0)
    _addLiftedPairing!(fill!(view(E, :, 2:size(E, 2)), 0), data, 1, a, b)
    return E
end

# A rule family's copies: the same pairings, through the ports' values of
# their two sides on [x Y], from one product with each port
# (`_ruleLiftedSides`).
function (errors::_LiftedErrors{<:_RuleLiftedData})(E::AbstractMatrix,
                                                    x::AbstractVector,
                                                    Y::AbstractMatrix
                                                    )::AbstractMatrix
    data = errors.data
    a, b = _ruleLiftedSides(data, _withPoint(x, Y), _topRow(Y))
    _addRulePairing!(fill!(E, 0), data.rule, 1, a, b)
    return E
end

# DefinitionFamily: the representative for r is Σᵢ rᵢ(yᵢ − xᵢ(wᵀx)), the
# linear part r/2 on y and the written column r of the group on x; for the
# complex lift Re Σᵢ conj(ρᵢ)(yᵢ − xᵢ(xᴴw)), the same with
# ρ = r[1:n] + i·r[n+1:2n] in r's place.
function (update::_DefinitionUpdate)(R::Quadratic,
                                     r::AbstractVector)::Quadratic
    nx = update.nx
    if update.complex
        ρ = complex.(view(r, 1:nx), view(r, nx+1:2nx))
        view(R.b, nx+1:2nx) .= ρ ./ 2
        view(only(R.lowRank).U, :, 1) .= ρ
        return R
    end
    view(R.b, nx+1:2nx) .= r ./ 2
    view(only(R.lowRank).U, :, 1) .= r
    return R
end

function (::_DefinitionCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                                Q::Quadratic)::Quadratic
    target, representative, compressed =
        only(T.lowRank), only(R.lowRank), only(Q.lowRank)
    T.c = λ * R.c + ν * Q.c
    T.b .= λ .* R.b .+ ν .* Q.b
    view(target.U, :, 1) .= λ .* view(representative.U, :, 1) .+
                            ν .* view(compressed.U, :, 1)
    # The direction and the core, copied, never rounded.
    view(target.U, :, 2) .= view(representative.U, :, 2)
    target.β .= representative.β
    target.C .= representative.C
    return T
end

# The complex lift's: the real parts of yᵢ − xᵢ(xᴴw) and of −ξᵢ(ξᴴw) in the
# rows 1:n, the imaginary parts in the rows n+1:2n.
function (errors::_DefinitionErrors)(E::AbstractMatrix, x::AbstractVector,
                                     Y::AbstractMatrix)::AbstractMatrix
    w = errors.w
    nx = length(w)
    if errors.complex
        re, im = 1:nx, nx+1:2nx
        ξ, η = view(x, 1:nx), view(x, nx+1:2nx)
        t = _sumOf(_innerTerm, ξ, w)                     # xᴴw
        view(E, re, 1) .= real.(η .- ξ .* t)
        view(E, im, 1) .= imag.(η .- ξ .* t)
        if size(Y, 2) > 0
            Ξ = view(Y, 1:nx, :)
            ts = _columnSums(_innerTerm, Ξ, w)           # ξₖᴴw, 1 × K
            view(E, re, 2:size(E, 2)) .= .-real.(Ξ .* ts)
            view(E, im, 2:size(E, 2)) .= .-imag.(Ξ .* ts)
        end
        return E
    end
    t = _sumOf(_innerTerm, w, view(x, 1:nx))             # wᵀx
    view(E, :, 1) .= real.(view(x, nx+1:2nx) .-
                           conj.(view(x, 1:nx)) .* t)
    if size(Y, 2) > 0
        ts = _columnSums(_innerTerm, w, view(Y, 1:nx, :))
        view(E, :, 2:size(E, 2)) .= .-real.(conj.(view(Y, 1:nx, :)) .* ts)
    end
    return E
end

Adapt.adapt_structure(to, update::_DiagonalUpdate)::_DiagonalUpdate =
    _DiagonalUpdate(adapt(to, update.c₀), adapt(to, update.b₀),
                    adapt(to, update.d₀))
Adapt.adapt_structure(to, errors::_DiagonalErrors)::_DiagonalErrors =
    _DiagonalErrors(adapt(to, errors.c₀), adapt(to, errors.b₀),
                    adapt(to, errors.d₀))
Adapt.adapt_structure(to, update::_ProductUpdate)::_ProductUpdate =
    _ProductUpdate(adapt(to, update.s), adapt(to, update.t), update.rows)
Adapt.adapt_structure(to, errors::_ProductErrors)::_ProductErrors =
    _ProductErrors(adapt(to, errors.s), adapt(to, errors.t),
                   adapt(to, errors.a), errors.α, errors.rows)
Adapt.adapt_structure(to, errors::_ScalarErrors)::_ScalarErrors =
    _ScalarErrors(adapt(to, errors.q))
Adapt.adapt_structure(to, update::_PointwiseUpdate)::_PointwiseUpdate =
    _PointwiseUpdate(adapt(to, update.c), adapt(to, update.B),
                     adapt(to, update.D), update.pairs, adapt(to, update.Ξ),
                     update.layout)
Adapt.adapt_structure(to, errors::_PointwiseErrors)::_PointwiseErrors =
    _PointwiseErrors(adapt(to, errors.c), adapt(to, errors.B),
                     adapt(to, errors.D), errors.pairs, adapt(to, errors.Ξ),
                     errors.layout)
Adapt.adapt_structure(to, data::_RuleData)::_RuleData =
    _RuleData(adapt(to, data.c), adapt(to, data.b), adapt(to, data.Θ),
              adapt(to, data.G), adapt(to, data.rule))
Adapt.adapt_structure(to, update::_RuleUpdate)::_RuleUpdate =
    _RuleUpdate(adapt(to, update.data))
Adapt.adapt_structure(to, errors::_RuleErrors)::_RuleErrors =
    _RuleErrors(adapt(to, errors.data))
Adapt.adapt_structure(to, data::_LiftedData)::_LiftedData =
    _LiftedData(data.kind, adapt(to, data.c), adapt(to, data.B),
                adapt(to, data.D), data.pairs, adapt(to, data.Ξ),
                adapt(to, data.W), data.at, data.nx, data.complex,
                adapt(to, data.rule))
Adapt.adapt_structure(to, update::_LiftedUpdate)::_LiftedUpdate =
    _LiftedUpdate(adapt(to, update.data), update.coreGroup,
                  adapt(to, update.pattern),
                  adapt(to, update.conjugatePattern), update.columnGroups,
                  update.written, update.conjugated, update.diagonalRows,
                  update.couplingSources, update.halved)
Adapt.adapt_structure(to, errors::_LiftedErrors)::_LiftedErrors =
    _LiftedErrors(adapt(to, errors.data))
Adapt.adapt_structure(to, errors::_DefinitionErrors)::_DefinitionErrors =
    _DefinitionErrors(adapt(to, errors.w), errors.complex)

# =============================================================================
# Helpers
# =============================================================================

# A family, checked: its label, its count, and its placement (the blocks it
# goes to, if given: one per block of the representative, distinct).
function _newFamily(representative::Quadratic, update!, combine!, errors!,
                    count::Integer, label::Symbol, into, fixedColumns,
                    crossPairings = nothing, pairings = nothing,
                    errorsAlong = nothing,
                    gradientNorms = nothing)::ConstraintFamily
    label in (:equality, :inequality) || throw(ArgumentError(
        "a family's label is :equality or :inequality; got :$label"))
    count >= 1 || throw(ArgumentError(
        "a family holds at least one constraint; got count = $count"))
    _hasEqualities(representative) && throw(ArgumentError(
        "a family's representative holds no equalities (Equalities): a " *
        "program's equalities are its objective's"))
    if into !== nothing
        into = collect(Int, into)
        # Checks the length and that it is injective.
        place(representative, into)
    end
    return ConstraintFamily(representative, update!, combine!, errors!,
                            Int(count), into, label, fixedColumns,
                            crossPairings, pairings, errorsAlong,
                            gradientNorms)
end

# A family with the named fields replaced and the others kept: how a family
# is carried to another placement, element type or Lagrangian with whatever
# functions it holds.
function _familyWith(family::ConstraintFamily; changes...)::ConstraintFamily
    return ConstraintFamily((get(changes, name, getfield(family, name))
                             for name in fieldnames(ConstraintFamily))...)
end

# The first vector r of a built-in family: the weights (real) in RealT, all
# ones by default, on the device of the family's data.
function _familyWeights(weights, n::Integer, like::AbstractVector,
                        ::Type{RealT})::AbstractVector where {RealT}
    weights === nothing && return fill!(similar(like, RealT, n), 1)
    length(weights) == n || throw(DimensionMismatch(
        "weights has length $(length(weights)); the family has $n"))
    all(isreal, weights) || throw(ArgumentError(
        "a family's vector r is real"))
    return _movedTo(like, RealT.(real.(weights)))
end

# A family is a scalar constraint when it has no combine function.
_isScalar(family::ConstraintFamily)::Bool = family.combine! === nothing

# Arrays and numbers in the precision of T, keeping whether they are real:
# real ones in real(T), complex ones in T (new arrays, on the arrays'
# devices).
function _inPrecision(::Type{T},
                      A::AbstractArray{<:Real})::AbstractArray where {T}
    return real(T).(A)
end
(_inPrecision(::Type{T}, A::AbstractArray)::AbstractArray) where {T} = T.(A)
(_inPrecision(::Type{T}, a::Real)::Real) where {T} = real(T)(a)
(_inPrecision(::Type{T}, a::Number)::Number) where {T} = T(a)

# The built-in structures' functions with their data in the precision of T,
# so that a family adopted by a Lagrangian of another element type mixes no
# precisions in its updates and point errors; functions that hold no data,
# and a caller's own, are kept as they are.
_inPrecision(::Type, f)::Any = f
(_inPrecision(::Type{T}, u::_DiagonalUpdate)::_DiagonalUpdate) where {T} =
    _DiagonalUpdate(_inPrecision(T, u.c₀), _inPrecision(T, u.b₀),
                    _inPrecision(T, u.d₀))
(_inPrecision(::Type{T}, e::_DiagonalErrors)::_DiagonalErrors) where {T} =
    _DiagonalErrors(_inPrecision(T, e.c₀), _inPrecision(T, e.b₀),
                    _inPrecision(T, e.d₀))
(_inPrecision(::Type{T}, u::_ProductUpdate)::_ProductUpdate) where {T} =
    _ProductUpdate(_inPrecision(T, u.s), _inPrecision(T, u.t), u.rows)
(_inPrecision(::Type{T}, e::_ProductErrors)::_ProductErrors) where {T} =
    _ProductErrors(_inPrecision(T, e.s), _inPrecision(T, e.t),
                   _inPrecision(T, e.a), _inPrecision(T, e.α), e.rows)
# A pointwise family's data each in its field: a mixed family's T is real,
# and its complex data take complex(T).
(_inPrecision(::Type{T}, u::_PointwiseUpdate)::_PointwiseUpdate) where {T} =
    _PointwiseUpdate(_inFieldPrecision(T, u.c), _inFieldPrecision(T, u.B),
                     _inFieldPrecision(T, u.D), u.pairs,
                     _inFieldPrecision(T, u.Ξ), u.layout)
(_inPrecision(::Type{T}, e::_PointwiseErrors)::_PointwiseErrors) where {T} =
    _PointwiseErrors(_inFieldPrecision(T, e.c), _inFieldPrecision(T, e.B),
                     _inFieldPrecision(T, e.D), e.pairs,
                     _inFieldPrecision(T, e.Ξ), e.layout)
(_inFieldPrecision(::Type{T}, A::AbstractArray)::AbstractArray) where {T} =
    _inPrecision(eltype(A) <: Complex ? complex(T) : real(T), A)
# A lifted family's data each in its field too: the complex lift's family is
# mixed, its T real and its complex data in complex(T).
(_inPrecision(::Type{T}, d::_LiftedData)::_LiftedData) where {T} =
    _LiftedData(d.kind, _inPrecision(T, d.c), _inFieldPrecision(T, d.B),
                _inPrecision(T, d.D), d.pairs, _inFieldPrecision(T, d.Ξ),
                _inFieldPrecision(T, d.W), d.at, d.nx, d.complex,
                _inPrecision(T, d.rule))
# A rule family's data each in its field (the rule kept, as a quadratic
# keeps its rule terms' rules), and its functions'.
(_inPrecision(::Type{T}, d::_RuleData)::_RuleData) where {T} =
    _RuleData(_inPrecision(T, d.c), _inFieldPrecision(T, d.b),
              _inFieldPrecision(T, d.Θ), _inFieldPrecision(T, d.G), d.rule)
(_inPrecision(::Type{T}, u::_RuleUpdate)::_RuleUpdate) where {T} =
    _RuleUpdate(_inPrecision(T, u.data))
(_inPrecision(::Type{T}, e::_RuleErrors)::_RuleErrors) where {T} =
    _RuleErrors(_inPrecision(T, e.data))
(_inPrecision(::Type{T}, u::_LiftedUpdate)::_LiftedUpdate) where {T} =
    _LiftedUpdate(_inPrecision(T, u.data), u.coreGroup,
                  _inFieldPrecision(T, u.pattern),
                  _inFieldPrecision(T, u.conjugatePattern), u.columnGroups,
                  u.written, u.conjugated, u.diagonalRows,
                  u.couplingSources, u.halved)
(_inPrecision(::Type{T}, e::_LiftedErrors)::_LiftedErrors) where {T} =
    _LiftedErrors(_inPrecision(T, e.data))
(_inPrecision(::Type{T}, e::_DefinitionErrors)::_DefinitionErrors) where {T} =
    _DefinitionErrors(_inFieldPrecision(T, e.w), e.complex)

# A pointwise family's fields, checked: at least one, each :real or
# :complex.
function _pointwiseFields(fields)::Vector{Symbol}
    (!isempty(fields) && all(in((:real, :complex)), fields)) ||
        throw(ArgumentError(
            "a pointwise family's fields are one per block, each :real or " *
            ":complex; got $fields"))
    return collect(Symbol, fields)
end

# The element type of a pointwise family's data: numbers, arrays of them,
# pairs (their values) and collections of these.
_pointwiseEltype(v::Number)::Type = typeof(v)
_pointwiseEltype(v::AbstractArray{<:Number})::Type = eltype(v)
_pointwiseEltype(v::Pair)::Type = _pointwiseEltype(v.second)
_pointwiseEltype(v)::Type = mapreduce(_pointwiseEltype, promote_type, v;
                                      init = Bool)

# The array a pointwise family's data are made like, for their device: the
# first vector of n entries among them (c, an entry of b or d, a coupling's
# values; on one block, b or d itself, as `_pointwiseColumns` reads it), or
# a Vector.
function _pointwiseLike(c, b, d, couplings, m::Integer)::AbstractArray
    c isa AbstractArray && return c
    for entries in (b, d, (x isa Pair ? x.second : 0 for x in couplings))
        entries isa Number && continue
        if entries isa AbstractArray{<:Number}
            m == 1 && entries isa AbstractVector && length(entries) != 1 &&
                return entries
            continue
        end
        for x in entries
            x isa AbstractArray && return x
        end
    end
    return Float64[]
end

# A pointwise family's datum as an n × m matrix like `like`, one column per
# block: a number for every block, or m entries (an array of m numbers, or a
# collection of numbers and vectors of length n).
function _pointwiseColumns(like::AbstractArray, v, n::Integer, m::Integer,
                           name::String)::AbstractMatrix
    m == 1 && v isa AbstractVector{<:Number} && length(v) != 1 &&
        (v = (v,))                     # c, and a datum of one block
    entries = v isa Number ? fill(v, m) :
              v isa AbstractArray{<:Number} ? Array(v) : collect(v)
    length(entries) == m || throw(DimensionMismatch(
        "$name has $(length(entries)) entries, one per block; the family " *
        "has $m blocks"))
    S = float(_pointwiseEltype(v))
    columns = similar(like, S, n, m)
    for (k, x) in enumerate(entries)
        if x isa Number
            fill!(view(columns, :, k), x)
        else
            length(x) == n || throw(DimensionMismatch(
                "$name has $(length(x)) entries on a block; the family has " *
                "$n constraints"))
            copyto!(view(columns, :, k), x)
        end
    end
    return columns
end

# A pointwise family's couplings: the pairs of blocks (k < l, distinct, each
# of different blocks) and their values as the columns of an n × (number of
# pairs) matrix like `like`, a pair given as (l, k) conjugated.
function _pointwiseCouplings(like::AbstractArray, couplings, n::Integer,
                             m::Integer)::Tuple{Vector{Tuple{Int, Int}},
                                                AbstractMatrix}
    pairs, values = Tuple{Int, Int}[], Any[]
    for term in couplings
        term isa Pair && term.first isa Tuple{Integer, Integer} ||
            throw(ArgumentError(
                "a pointwise family's couplings are pairs (k, l) => ξ; got " *
                "$term"))
        (k, l), ξ = term
        (1 <= min(k, l) && max(k, l) <= m && k != l) || throw(ArgumentError(
            "a coupling joins two different blocks of the family's $m; got " *
            "($k, $l)"))
        k > l && ((k, l) = (l, k); ξ = conj.(ξ))
        (k, l) in pairs && throw(ArgumentError(
            "the pair ($k, $l) is coupled twice; give its values once"))
        push!(pairs, (k, l))
        push!(values, ξ)
    end
    P = length(pairs)
    P == 0 && return pairs, similar(like, Float64, n, 0)
    return pairs, _pointwiseColumns(like, values, n, P, "a coupling")
end

# r ∘ values into block k's part of `part` (b or D's entries) of a quadratic
# on `layout`: the coordinates' rows, each complex value of a complex block
# of a mixed layout as its real and imaginary parts, each real weight on
# both of its rows; on a real part, the real parts of values held complex
# (a mixed family's data on its real blocks, whose imaginary parts are
# zero).
function _writeBlock!(part::AbstractVector, layout::BlockLayout, k::Integer,
                      r::AbstractVector, values::AbstractVector)::Nothing
    rows = blockRange(layout, k)
    if !(isMixed(layout) && _isComplexBlock(layout, k))
        view(part, rows) .= r .* (eltype(part) <: Real ? real.(values) :
                                                         values)
    elseif eltype(part) <: Real && eltype(values) <: Complex
        view(part, rows[1:2:end]) .= r .* real.(values)
        view(part, rows[2:2:end]) .= r .* imag.(values)
    else
        view(part, rows[1:2:end]) .= r .* values
        view(part, rows[2:2:end]) .= r .* values
    end
    return nothing
end

# The coordinates of a pointwise family's blocks in its vectors (or the
# columns of a matrix): gathered from the rows for a mixed family.
_pointwiseCoordinates(errors::_PointwiseErrors,
                      X::AbstractVecOrMat)::AbstractVecOrMat =
    isMixed(errors.layout) ? _gatherCoordinates(X, errors.layout, nothing) : X

# Block k of the coordinates Z of a pointwise family's vectors.
_pointwiseBlock(Z::AbstractVecOrMat, errors::_PointwiseErrors,
                k::Integer)::AbstractVecOrMat =
    _rowView(Z, (k - 1) * length(errors.c) + 1 : k * length(errors.c))

# The data of a pointwise structure that lifted copies are built from: a
# DiagonalFamily's as one block, a PointwiseFamily's as they are; on blocks
# of one field, real data on real blocks or, for the complex lift
# (`complex`), any data on complex blocks. A RuleFamily's as one block (its
# linear part as B, no diagonal or pairs) with its data as `rule`, for real
# data alone; `rule` is nothing otherwise.
function _pointwiseData(base::ConstraintFamily)::NamedTuple
    rule = nothing
    if base isa DiagonalFamily
        (; c₀, b₀, d₀) = base.errors!
        n = length(c₀)
        data = (c = c₀, B = reshape(b₀, n, 1), D = reshape(d₀, n, 1),
                pairs = Tuple{Int, Int}[], Ξ = similar(c₀, n, 0))
    elseif base isa PointwiseFamily
        (; c, B, D, pairs, Ξ, layout) = base.errors!
        isMixed(layout) && throw(ArgumentError(
            "lifted copies are built for a family on blocks of one field, " *
            "real or complex; got a mixed one (developer notes §10, " *
            "\"Lifted copies\")"))
        data = (; c, B, D, pairs, Ξ)
    elseif base isa RuleFamily
        rule = base.errors!.data
        eltype(base.representative) <: Real || throw(ArgumentError(
            "lifted copies of a RuleFamily are built for real data: the " *
            "complex lift's products of two linear forms need a mixed " *
            "quadratic, which a rule over variable fields does not take " *
            "yet (developer notes §11, \"A rule family and its lifted " *
            "copies\")"))
        n = length(rule.c)
        data = (c = rule.c, B = reshape(rule.b, n, 1),
                D = fill!(similar(rule.c, n, 1), 0),
                pairs = Tuple{Int, Int}[], Ξ = similar(rule.c, n, 0))
    else
        throw(ArgumentError(
            "lifted copies are built for a DiagonalFamily, a " *
            "PointwiseFamily or a RuleFamily; got $base"))
    end
    complex = eltype(base.representative) <: Complex
    complex || (eltype(data.B) <: Real && eltype(data.Ξ) <: Real) ||
        throw(ArgumentError(
            "lifted copies of a family on real blocks are built for real " *
            "data (developer notes §10, \"Lifted copies\")"))
    return (; data..., complex, rule)
end

# Whether two directions are one: the same array, or equal entry for entry,
# compared where they live, or on the host when they live apart (a host
# array meets a CUDA array in no kernel).
function _sameDirection(w::AbstractVector, w′::AbstractVector)::Bool
    w === w′ && return true
    length(w) == length(w′) || return false
    storage(x) = typeof(_dataArray(x)).name.wrapper
    storage(w) === storage(w′) && return all(w .== w′)
    return all(_onHost(w) .== _onHost(w′))
end

# The representative of a family of lifted copies for the vector r, on x's
# blocks of `sizes` followed by the m blocks of each variable field, with
# the update that writes it and the fixed columns of its factor groups
# (`LiftedFamily`). The blocks `blocks` of x are those of the pointwise
# structure. Parts that the data leave zero for every r are left out: a
# coupling through a zero column of D, the core's group where c is zero,
# the written columns' groups where B is. A rule family's copies (`rule`)
# have their terms through Aᵢ in a rule term instead (`_liftedRuleTerm`),
# and no diagonal.
function _liftedRepresentative(::Type{T}, data::_LiftedData,
                               sizes::Vector{Int}, blocks::Vector{Int},
                               r::AbstractVector
                               )::Tuple{Quadratic, _LiftedUpdate,
                                        Vector{Vector{Int}}} where {T}
    (; kind, c, B, D, pairs, Ξ, W, at, nx) = data
    n, m = size(B)
    Kx = length(sizes)
    fields = kind === :cross ? 2 : 1
    N = nx + fields * m * n
    like(dims...) = fill!(similar(c, T, dims...), 0)
    yBlock(k, field = 1) = Kx + (field - 1) * m + k
    yRows(k, field = 1) = nx + ((field-1)*m+k-1)*n + 1 : nx + ((field-1)*m+k)*n
    constant = sum(r .* c)
    hasConstant, hasLinear = any(!iszero, c), any(!iszero, B)
    hasDiagonal = [any(!iszero, view(D, :, k)) for k in 1:m]

    # The terms through Aᵢ: between the two columns' blocks, a half each way
    # (the diagonal and the couplings of the one field for `:square`).
    ends, sources = Tuple{Int, Int}[], Tuple{Symbol, Int}[]
    aBlock(k) = kind === :point ? blocks[k] : yBlock(k)
    bBlock(k) = kind === :point ? yBlock(k) : yBlock(k, 2)
    if kind === :square
        for (p, (k, l)) in enumerate(pairs)
            push!(ends, (yBlock(k), yBlock(l)))
            push!(sources, (:Ξ, p))
        end
    else
        for k in 1:m
            hasDiagonal[k] || continue
            push!(ends, (aBlock(k), bBlock(k)))
            push!(sources, (:D, k))
        end
        for (p, (k, l)) in enumerate(pairs)
            push!(ends, (aBlock(k), bBlock(l)), (aBlock(l), bBlock(k)))
            push!(sources, (:Ξ, p), (:Ξ, p))
        end
    end
    halved = kind !== :square
    column(source, index) = view(source === :D ? D : Ξ, :, index)
    couplings = isempty(ends) ? nothing :
        [PointwiseCoupling(k, l, halved ? r .* column(source...) ./ 2 :
                                          r .* column(source...))
         for ((k, l), source) in zip(ends, sources)]

    # The linear part (the point's column) and the diagonal (a field's
    # column with itself).
    b = diagonal = nothing
    diagonalRows = UnitRange{Int}[]
    if kind === :point
        b = like(N)
        view(b, 1:nx) .= (constant / 2) .* view(W, :, 1)
        for k in 1:m
            view(b, yRows(k)) .= r .* view(B, :, k) ./ 2
        end
    elseif kind === :square && data.rule === nothing
        diagonal = like(N)
        diagonalRows = [yRows(k) for k in 1:m]
        for k in 1:m
            view(diagonal, yRows(k)) .= r .* view(D, :, k)
        end
    end

    # The factor groups: the directions with the core Σᵢ rᵢcᵢ, on x; then,
    # for each product of a scalar with bᵢᵀη, the written column r ∘ Bₖ
    # beside the scalar's direction, on x and the blocks of η.
    groups, fixedColumns = LowRank{T}[], Vector{Int}[]
    coreGroup, pattern = 0, like(0, 0)
    columnGroups, written = Int[], Vector{UnitRange{Int}}[]
    xSupport = collect(1:Kx)
    if kind !== :point && hasConstant
        pattern = _movedTo(c, kind === :square ? fill(-one(T), 1, 1) :
                                                 -T[0 1; 1 0] ./ 2)
        push!(groups, LowRank{T}(copy(W), like(size(W, 2)),
                                 constant .* pattern; support = xSupport))
        push!(fixedColumns, collect(1:size(W, 2)))
        coreGroup = 1
    end
    if hasLinear
        # (support, the rows of each written block in it, the direction,
        # the weight of the product)
        products = kind === :point ?
                   [(xSupport, at, 1, 1)] :
                   kind === :square ?
                   [(collect(1:Kx+m), [yRows(k) for k in 1:m], 1, 2)] :
                   [([xSupport; yBlock(1, 2):yBlock(m, 2)],
                     [yRows(k) for k in 1:m], 1, 1),
                    ([xSupport; yBlock(1, 1):yBlock(m, 1)],
                     [yRows(k) for k in 1:m], 2, 1)]
        for (support, rows, direction, weight) in products
            U = like(kind === :point ? nx : nx + m * n, 2)
            for k in 1:m
                view(U, rows[k], 1) .= r .* view(B, :, k)
            end
            view(U, 1:nx, 2) .= view(W, :, direction)
            C = _movedTo(c, -T[0 1; 1 0] .* T(weight) ./ 2)
            push!(groups, LowRank{T}(U, like(2), C; support))
            push!(fixedColumns, [2])
            push!(columnGroups, length(groups))
            push!(written, rows)
        end
    end
    # The parts as given: the update writes each in its place, so no square
    # is completed (the point's linear part lies along a direction).
    rules = data.rule === nothing ? nothing :
            _liftedRuleTerm(T, data, Kx, r)
    representative = Quadratic{T}(
        N; b, D = diagonal, couplings,
        lowRank = isempty(groups) ? nothing : groups,
        blockSizes = [sizes; fill(n, fields * m)], completeSquares = false,
        rules)
    [(x.k, x.l) for x in something(representative.couplings, ())] == ends ||
        error("internal: the representative's couplings are reordered")
    length(something(representative.lowRank, ())) == length(groups) ||
        error("internal: the representative's factor groups are merged")
    update = _LiftedUpdate(data, coreGroup, pattern, like(0, 0), columnGroups,
                           written, fill(false, length(columnGroups)),
                           diagonalRows, sources, halved)
    return representative, update, fixedColumns
end

# The representative of the complex lift's family of lifted copies for the
# vector r (developer notes §10, "Lifted copies"), as `_liftedRepresentative`
# gives the real data's: a mixed quadratic on complex blocks, x's of `sizes`
# and then the m blocks of each variable field, with the update that writes
# it and the fixed columns of its factor groups. Its structure is built
# with zeros where r enters, and the update writes them. The proper parts
# are complex: the linear part (the point's column), the diagonal or the
# couplings through Aᵢ (conj(Ξₚ) for the second of a coupled pair's two
# couplings), and the group of the directions on x with the core of
# κ = Σᵢ conj(ρᵢ)cᵢ, −κ for a field's column with itself and
# −[0 conj(κ)/2; κ/2 0] for two fields'. Each product of a scalar with bᵢᴴη
# is the real part of a product of two linear forms, a weight times
# Re((uᴴx)(vᴴη)): a real group on the realified rows of x and of η's blocks
# with the columns [ṽ₁ ṽ₂ ũ₁ ũ₂] of Re(vᴴη), Im(vᴴη), Re(uᴴx) and Im(uᴴx),
# the written vector v's first and the direction u's fixed after them, and
# the core −weight·C₄ (`_improperCore`). The products, by kind:
#
#     point:  Re((vᴴx_F)(wᴴx)),        v = conj(ρ) ∘ B on x_F's rows
#     square: 2Re((wᴴx)(vᴴy)),         v = r ∘ B on y's
#     cross:  Re((wᴴx)(vᴴy′)),         v = ρ ∘ B on y′'s, and
#             Re((w′ᴴx)(vᴴy)),         v = conj(ρ) ∘ B on y's.
function _complexLiftedRepresentative(::Type{T}, data::_LiftedData,
                                      sizes::Vector{Int},
                                      blocks::Vector{Int}, r::AbstractVector
                                      )::Tuple{Quadratic, _LiftedUpdate,
                                               Vector{Vector{Int}}} where {T}
    (; kind, c, B, D, pairs, W, at, nx) = data
    n, m = size(B)
    Kx = length(sizes)
    fields = kind === :cross ? 2 : 1
    N = nx + fields * m * n                    # coordinates
    S = Complex{T}
    like(U, dims...) = fill!(similar(c, U, dims...), 0)
    yBlock(k, field = 1) = Kx + (field - 1) * m + k
    # The realified rows of coordinates, and those of a field's block k
    # after x's in a stacking of x's blocks and that field's.
    rowsOf(range) = 2first(range)-1 : 2last(range)
    yRows(k) = 2nx .+ rowsOf((k-1)*n+1 : k*n)
    hasConstant, hasLinear = any(!iszero, c), any(!iszero, B)
    hasDiagonal = [any(!iszero, view(D, :, k)) for k in 1:m]

    # The terms through Aᵢ, as for real data: the couplings' ends and the
    # columns their values are made of.
    ends, sources = Tuple{Int, Int}[], Tuple{Symbol, Int}[]
    aBlock(k) = kind === :point ? blocks[k] : yBlock(k)
    bBlock(k) = kind === :point ? yBlock(k) : yBlock(k, 2)
    if kind === :square
        for (p, (k, l)) in enumerate(pairs)
            push!(ends, (yBlock(k), yBlock(l)))
            push!(sources, (:Ξ, p))
        end
    else
        for k in 1:m
            hasDiagonal[k] || continue
            push!(ends, (aBlock(k), bBlock(k)))
            push!(sources, (:D, k))
        end
        for (p, (k, l)) in enumerate(pairs)
            push!(ends, (aBlock(k), bBlock(l)), (aBlock(l), bBlock(k)))
            push!(sources, (:Ξ, p), (:Ξ̄, p))
        end
    end
    couplings = isempty(ends) ? nothing :
                [PointwiseCoupling(k, l, like(S, n)) for (k, l) in ends]
    b = kind === :point ? like(S, N) : nothing          # per coordinate
    diagonal = kind === :square ? like(T, N) : nothing  # per coordinate
    diagonalRows = kind === :square ?
                   [rowsOf(nx+(k-1)*n+1 : nx+k*n) for k in 1:m] :
                   UnitRange{Int}[]

    # The factor groups: the directions on x with the core of κ; then the
    # improper products, real on the rows.
    groups, fixedColumns = LowRank[], Vector{Int}[]
    coreGroup = 0
    pattern = conjugatePattern = like(S, 0, 0)
    columnGroups, written, conjugated = Int[], Vector{UnitRange{Int}}[],
                                        Bool[]
    xSupport = collect(1:Kx)
    if kind !== :point && hasConstant
        pattern, conjugatePattern = kind === :square ?
            (_movedTo(c, fill(-one(S), 1, 1)), like(S, 1, 1)) :
            (_movedTo(c, S[0 0; -1 0] ./ 2), _movedTo(c, S[0 -1; 0 0] ./ 2))
        columns = size(W, 2)
        push!(groups, LowRank{S}(copy(W), like(S, columns),
                                 like(S, columns, columns);
                                 support = xSupport))
        push!(fixedColumns, collect(1:columns))
        coreGroup = 1
    end
    if hasLinear
        # (support, the realified rows of each written block in its
        # stacking, the direction, the weight, whether v is conj(ρ) ∘ B)
        products = kind === :point ?
                   [(xSupport, [rowsOf(range) for range in at], 1, 1,
                     true)] :
                   kind === :square ?
                   [(collect(1:Kx+m), [yRows(k) for k in 1:m], 1, 2,
                     false)] :
                   [([xSupport; yBlock(1, 2):yBlock(m, 2)],
                     [yRows(k) for k in 1:m], 1, 1, false),
                    ([xSupport; yBlock(1, 1):yBlock(m, 1)],
                     [yRows(k) for k in 1:m], 2, 1, true)]
        for (support, rows, direction, weight, conjugate) in products
            U = like(T, kind === :point ? 2nx : 2(nx + m * n), 4)
            u = view(W, :, direction)
            view(U, 1:2:2nx, 3) .= real.(u)
            view(U, 2:2:2nx, 3) .= imag.(u)
            view(U, 1:2:2nx, 4) .= .-imag.(u)
            view(U, 2:2:2nx, 4) .= real.(u)
            push!(groups, LowRank{T}(U, like(T, 4),
                                     _movedTo(c, _improperCore(T, weight));
                                     support))
            push!(fixedColumns, [3, 4])
            push!(columnGroups, length(groups))
            push!(written, rows)
            push!(conjugated, conjugate)
        end
    end
    representative = Quadratic{T}(
        2N; b, D = diagonal, couplings,
        lowRank = isempty(groups) ? nothing : groups,
        blockSizes = [sizes; fill(n, fields * m)],
        fields = fill(:complex, Kx + fields * m), completeSquares = false)
    [(x.k, x.l) for x in something(representative.couplings, ())] == ends ||
        error("internal: the representative's couplings are reordered")
    length(something(representative.lowRank, ())) == length(groups) ||
        error("internal: the representative's factor groups are merged")
    update = _LiftedUpdate(data, coreGroup, pattern, conjugatePattern,
                           columnGroups, written, conjugated, diagonalRows,
                           sources, kind !== :square)
    update(representative, r)
    return representative, update, fixedColumns
end

# The complex lift's update (`_complexLiftedRepresentative`): every part of
# Re Σᵢ conj(ρᵢ)·copyᵢ written for r, with ρ = r[1:n] + i·r[n+1:2n] (ρ = r
# for a field's column with itself) and κ = Σᵢ conj(ρᵢ)cᵢ. Complex values go
# onto the realified rows of a vector part, their real parts on a
# coordinate's first row and their imaginary parts on its second, and a
# written group's two columns are those of Re(vᴴη) and Im(vᴴη),
# (Re v, Im v) and (−Im v, Re v) on each coordinate's rows.
function _writeComplexLifted!(R::Quadratic, update::_LiftedUpdate,
                              r::AbstractVector)::Quadratic
    (; data, coreGroup, pattern, conjugatePattern, columnGroups, written,
     conjugated, diagonalRows, couplingSources, halved) = update
    (; kind, c, B, D, Ξ, W, nx) = data
    n = length(c)
    r₁ = view(r, 1:n)
    ρ = kind === :square ? complex.(r₁) : complex.(r₁, view(r, n+1:2n))
    ρ̄ = conj.(ρ)
    κ = sum(ρ̄ .* c)
    if kind === :point
        _writeRealified!(view(R.b, 1:2nx), κ .* view(W, :, 1) ./ 2)
        for k in axes(B, 2)
            _writeRealified!(view(R.b, 2nx+2(k-1)*n+1 : 2nx+2k*n),
                             ρ .* view(B, :, k) ./ 2)
        end
    end
    for (k, rows) in enumerate(diagonalRows)
        view(R.D.diag, rows[1:2:end]) .= r₁ .* view(D, :, k)
        view(R.D.diag, rows[2:2:end]) .= r₁ .* view(D, :, k)
    end
    for (coupling, (source, index)) in zip(something(R.couplings, ()),
                                           couplingSources)
        values = view(source === :D ? D : Ξ, :, index)
        if !halved
            coupling.ξ .= ρ .* values
        elseif source === :Ξ̄
            coupling.ξ .= ρ̄ .* conj.(values) ./ 2
        else
            coupling.ξ .= ρ̄ .* values ./ 2
        end
    end
    coreGroup == 0 ||
        (R.lowRank[coreGroup].C .= κ .* pattern .+ conj(κ) .* conjugatePattern)
    for (g, rows, conjugate) in zip(columnGroups, written, conjugated)
        U = R.lowRank[g].U
        factor = conjugate ? ρ̄ : ρ
        for (k, range) in enumerate(rows)
            v = factor .* view(B, :, k)
            _writeRealified!(view(U, range, 1), v)
            _writeRealified!(view(U, range, 2), im .* v)
        end
    end
    return R
end

# The core of a real group [ṽ₁ ṽ₂ ũ₁ ũ₂] that adds weight·Re((uᴴx)(vᴴη)) to
# a quadratic, which subtracts its groups: −weight·C₄, with
# ζᵀC₄ζ = ζ₁ζ₃ − ζ₂ζ₄ = Re(vᴴη)Re(uᴴx) − Im(vᴴη)Im(uᴴx).
function _improperCore(::Type{T}, weight::Real)::Matrix{T} where {T}
    C₄ = T[0 0 1 0; 0 0 0 -1; 1 0 0 0; 0 -1 0 0] ./ 2
    return -T(weight) .* C₄
end

# Complex values onto realified rows: their real parts on the odd rows of
# `rows` and their imaginary parts on the even ones.
function _writeRealified!(rows::AbstractVector,
                          values::AbstractVector)::AbstractVector
    view(rows, 1:2:length(rows)) .= real.(values)
    view(rows, 2:2:length(rows)) .= imag.(values)
    return rows
end

# The two homogeneous columns that a family of lifted copies pairs, of the
# columns X of its variable (a vector, or a matrix of columns): each as
# (t, η), with t its top entry (a number, or a row of one per column) and
# η(k) its coordinates on block k of the pointwise structure. The first is
# the point's, (top, x_F) with x_F the structure's blocks of x and `top` 1
# for the point and 0 for a direction, or a variable field's, (wᵀx, y);
# the second is a field's. For the complex lift X holds realified rows, of
# which the columns are made on the coordinates, a field's top entry xᴴw.
_liftedColumns(data::_LiftedData, X::AbstractVecOrMat,
               top::Real)::NTuple{2, NamedTuple} =
    _liftedColumnsOf(data, data.complex ? _rowsAsCoordinates(X) : X, top)

function _liftedColumnsOf(data::_LiftedData, X::AbstractVecOrMat,
                          top::Real)::NTuple{2, NamedTuple}
    (; kind, B, W, at, nx) = data
    n, m = size(B)
    x = _rowView(X, 1:nx)
    scalar(w) = data.complex ? _antilinearScalar(w, x) : _liftedScalar(w, x)
    field(j) = (t = scalar(view(W, :, j)),
                η = k -> _rowView(X, nx+((j-1)*m+k-1)*n+1 : nx+((j-1)*m+k)*n))
    kind === :point &&
        return ((t = top, η = k -> _rowView(X, at[k])), field(1))
    kind === :square && return (field(1), field(1))
    return (field(1), field(2))
end

# wᴴx, and for the columns of a matrix the row of them.
_liftedScalar(w::AbstractVector, x::AbstractVector)::Number =
    _sumOf(_innerTerm, w, x)
_liftedScalar(w::AbstractVector, X::AbstractMatrix)::AbstractMatrix =
    _columnSums(_innerTerm, w, X)

# xᴴw, the complex lift's scalar, and for the columns of a matrix the row of
# them.
_antilinearScalar(w::AbstractVector, x::AbstractVector)::Number =
    _sumOf(_innerTerm, x, w)
_antilinearScalar(w::AbstractVector, X::AbstractMatrix)::AbstractMatrix =
    _columnSums(_innerTerm, X, w)

# The complex coordinates of realified rows, every block complex: a
# coordinate's real part on its first row and its imaginary part on its
# second.
_rowsAsCoordinates(X::AbstractVecOrMat)::AbstractVecOrMat =
    complex.(_rowView(X, 1:2:size(X, 1)), _rowView(X, 2:2:size(X, 1)))

# The pairing of two homogeneous columns (t₁, η₁) and (t₂, η₂) under each
# constraint of a pointwise structure, the real part of ĥ₁ᴴQ̂ᵢĥ₂ with
# Q̂ᵢ = [cᵢ bᵢᴴ; bᵢ −Aᵢ], weighted and added to `out` (n × columns, or a
# vector); for a complex copy (the complex lift's, between two different
# columns) the real parts into out's first n rows and the imaginary parts
# into the next n (`_addLiftedPart!`).
function _addLiftedPairing!(out::AbstractVecOrMat, data::_LiftedData,
                            weight::Real, a::NamedTuple,
                            b::NamedTuple)::AbstractVecOrMat
    (data.complex && data.kind !== :square) ||
        return _addLiftedPart!(out, data, weight, a, b, real)
    n = length(data.c)
    _addLiftedPart!(_rowView(out, 1:n), data, weight, a, b, real)
    _addLiftedPart!(_rowView(out, n+1:2n), data, weight, a, b, imag)
    return out
end

# The part `part` (real or imag) of ĥ₁ᴴQ̂ᵢĥ₂, weighted and added to `out`:
#
#     cᵢ conj(t₁)t₂ + conj(t₁)Σₖ conj(Bₖᵢ)η₂ₖᵢ + t₂Σₖ Bₖᵢconj(η₁ₖᵢ)
#         − Σₖ Dₖᵢconj(η₁ₖᵢ)η₂ₖᵢ
#         − Σ₍ₖ,ₗ₎ [conj(η₁ₖᵢ)Ξₖₗᵢη₂ₗᵢ + conj(η₁ₗᵢ)conj(Ξₖₗᵢ)η₂ₖᵢ].
function _addLiftedPart!(out::AbstractVecOrMat, data::_LiftedData,
                         weight::Real, a::NamedTuple, b::NamedTuple,
                         part::F)::AbstractVecOrMat where {F}
    (; c, B, D, pairs, Ξ) = data
    (t₁, η₁), (t₂, η₂) = a, b
    out .+= weight .* c .* part.(conj.(t₁) .* t₂)
    for k in axes(B, 2)
        Bₖ, Dₖ = view(B, :, k), view(D, :, k)
        y₁, y₂ = η₁(k), η₂(k)
        out .+= weight .* part.(conj.(t₁) .* conj.(Bₖ) .* y₂ .+
                                t₂ .* Bₖ .* conj.(y₁) .-
                                Dₖ .* conj.(y₁) .* y₂)
    end
    for (p, (k, l)) in enumerate(pairs)
        ξ = view(Ξ, :, p)
        out .-= weight .* part.(conj.(η₁(k)) .* ξ .* η₂(l) .+
                                conj.(η₁(l)) .* conj.(ξ) .* η₂(k))
    end
    return out
end

# The pairing of the columns p and q of a family of lifted copies' variable
# under each of its constraints, added to `out`: with (a, b) the two
# homogeneous columns of each (`_liftedColumns`), half the pairing of a(p)
# with b(q) and half that of a(q) with b(p).
function _addLiftedPairings!(out::AbstractVecOrMat, data::_LiftedData,
                             p::NTuple{2, NamedTuple},
                             q::NTuple{2, NamedTuple})::AbstractVecOrMat
    half = one(real(eltype(out))) / 2
    _addLiftedPairing!(out, data, half, p[1], q[2])
    _addLiftedPairing!(out, data, half, q[1], p[2])
    return out
end

# Q̂ᵢĥ for a homogeneous column ĥ = (t, η) and each constraint of a
# pointwise structure: its top entry, cᵢt + Σₖ conj(Bₖᵢ)ηₖᵢ, into `top`, and
# its entry at coordinate i of block k, Bₖᵢt − Dₖᵢηₖᵢ less the couplings'
# Ξₖₗᵢηₗᵢ, into `body` (the body of Q̂ᵢĥ is zero elsewhere).
function _liftedTop!(top::AbstractVecOrMat, data::_LiftedData,
                     column::NamedTuple)::AbstractVecOrMat
    (t, η) = column
    top .= data.c .* t
    for k in axes(data.B, 2)
        top .+= conj.(view(data.B, :, k)) .* η(k)
    end
    return top
end

function _liftedBody!(body::AbstractVecOrMat, data::_LiftedData,
                      column::NamedTuple, k::Integer)::AbstractVecOrMat
    (; B, D, pairs, Ξ) = data
    (t, η) = column
    body .= view(B, :, k) .* t .- view(D, :, k) .* η(k)
    for (p, (a, b)) in enumerate(pairs)
        a == k && (body .-= view(Ξ, :, p) .* η(b))
        b == k && (body .-= conj.(view(Ξ, :, p)) .* η(a))
    end
    return body
end

# ‖ĝᵢ‖² of a family of lifted copies at columns of its variable, given
# their two homogeneous columns, into `out`; `scratch` holds three arrays
# of out's shape (`_gradientNorms!`, src/qcqp/underlying.jl, has the
# formulas). A field's column with itself has the same form for the
# complex lift; its copies between two different columns have their own
# (`_complexLiftedNorms!`).
function _liftedNorms!(out::AbstractVecOrMat, data::_LiftedData,
                       columns::NTuple{2, NamedTuple},
                       scratch::NTuple{3, AbstractVecOrMat}
                       )::AbstractVecOrMat
    data.complex && data.kind !== :square &&
        return _complexLiftedNorms!(out, data, columns, scratch)
    (; kind, B, W, at) = data
    a, b = columns
    top, other, body = scratch
    w = view(W, :, 1)
    w² = real(_sumOf(abs2, w))
    if kind === :square
        out .= abs2.(_liftedTop!(top, data, b)) .* w²
        for k in axes(B, 2)
            out .+= abs2.(_liftedBody!(body, data, b, k))
        end
        return out
    elseif kind === :cross
        w′ = view(W, :, 2)
        w′², ww′ = real(_sumOf(abs2, w′)), real(_sumOf(_innerTerm, w, w′))
        _liftedTop!(top, data, a)
        _liftedTop!(other, data, b)
        # |τ(ĥ_b)w + τ(ĥ_a)w′|² from the directions' Gram
        out .= max.(abs2.(other) .* w² .+
                    2 .* real.(conj.(other) .* top) .* ww′ .+
                    abs2.(top) .* w′², 0)
        for k in axes(B, 2)
            out .+= abs2.(_liftedBody!(body, data, a, k))
            out .+= abs2.(_liftedBody!(body, data, b, k))
        end
        out ./= 4
        return out
    end
    # The point's column: Σₖ wₖᵢ² into `out`, then the rest of w.
    fill!(out, 0)
    for k in axes(B, 2)
        out .+= abs2.(view(w, at[k]))
    end
    _liftedTop!(top, data, a)
    out .= abs2.(top) .* max.(w² .- out, 0)
    for k in axes(B, 2)
        out .+= abs2.(top .* view(w, at[k]) .+ _liftedBody!(body, data, b, k))
        out .+= abs2.(_liftedBody!(body, data, a, k))
    end
    out ./= 4
    return out
end

# ‖ĝᵢ‖² of the complex lift's copies between two different columns, the
# real part's in out's first n rows and the imaginary part's in the next n
# (`_gradientNorms!`, src/qcqp/underlying.jl, has the formulas): with
# τ = τᵢ(ĥ), a field's direction meets conj(τ) of the other column on x, so
# two fields' columns give |conj(τ_b)w ± conj(τ_a)w′|² from the directions'
# Gram, + for the real part and − for the imaginary one, and the point's
# column conj(τ_a)w beside the field's βₖᵢ(ĥ_b), the same for both parts.
function _complexLiftedNorms!(out::AbstractVecOrMat, data::_LiftedData,
                              columns::NTuple{2, NamedTuple},
                              scratch::NTuple{3, AbstractVecOrMat}
                              )::AbstractVecOrMat
    (; kind, B, W, at) = data
    n = length(data.c)
    a, b = columns
    top, other, body = map(A -> _rowView(A, 1:n), scratch)
    re, im = _rowView(out, 1:n), _rowView(out, n+1:2n)
    w = view(W, :, 1)
    w² = real(_sumOf(abs2, w))
    if kind === :cross
        w′ = view(W, :, 2)
        w′², g = real(_sumOf(abs2, w′)), _sumOf(_innerTerm, w, w′)   # wᴴw′
        fill!(re, 0)
        for k in axes(B, 2)
            re .+= abs2.(_liftedBody!(body, data, a, k))
            re .+= abs2.(_liftedBody!(body, data, b, k))
        end
        im .= re
        _liftedTop!(top, data, a)
        _liftedTop!(other, data, b)
        re .+= max.(abs2.(other) .* w² .+ abs2.(top) .* w′² .+
                    2 .* real.(conj.(top) .* other .* g), 0)
        im .+= max.(abs2.(other) .* w² .+ abs2.(top) .* w′² .-
                    2 .* real.(conj.(top) .* other .* g), 0)
        out ./= 4
        return out
    end
    # The point's column: Σₖ |wₖᵢ|² into the real parts' rows, then the rest
    # of w.
    fill!(re, 0)
    for k in axes(B, 2)
        re .+= abs2.(view(w, at[k]))
    end
    _liftedTop!(top, data, a)
    re .= abs2.(top) .* max.(w² .- re, 0)
    for k in axes(B, 2)
        re .+= abs2.(conj.(top) .* view(w, at[k]) .+
                     _liftedBody!(body, data, b, k))
        re .+= abs2.(_liftedBody!(body, data, a, k))
    end
    re ./= 4
    im .= re
    return out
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
