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
#
# This file holds what every structure shares: the family's constructor and
# its helpers, and the built-in structures' functions on a device and in a
# precision. Each built-in structure has a file beside it: pointwise.jl (the
# diagonal and the pointwise families), product.jl (the product and the
# definition families), scalar.jl, rule.jl and lifted.jl.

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
