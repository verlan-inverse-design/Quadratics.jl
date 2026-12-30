# Constraint families: collections of underlying constraints that share one
# structure, each with a representative quadratic and the functions that
# write into it, combine it with its compressed constraint and give the point
# errors of the underlying constraints (developer notes §10). The types
# (ConstraintFamily and the built-in structures' data) are in src/types/.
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
# its helpers, a family's functions as methods on its structure's data
# (`_update!`, `_combine!`, `_errors!`) and as values read off the family,
# and the built-in structures' data on a device and in a precision. Each
# built-in structure has a file beside it: pointwise.jl (the diagonal and
# the pointwise families), product.jl (the product and the definition
# families), scalar.jl, rule.jl and lifted.jl.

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
[`ScalarConstraint`](@ref)) hold theirs as data that move with the
Lagrangian.

A family's functions are read off it as they were given, `family.update!`,
`family.combine!`, `family.errors!` and, where it has them,
`family.crossPairings!`, `family.pairings!`, `family.errorsAlong!` and
`family.gradientNorms!` (`nothing` otherwise, and for a built-in structure,
whose closed forms the operations find by its data). The first three of a
built-in structure given back to this constructor together make a family
of that structure again, on another representative.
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
    data = _structureData(update!, combine!, errors!, crossPairings,
                          pairings, errorsAlong, gradientNorms)
    return _newFamily(representative, data, count, label, into, fixedColumns)
end

# A family's functions, on its structure's data: each built-in structure has
# its methods in its file; a caller's own structure calls the functions it
# was given.
(_update!(data::_OwnFunctions, R::Quadratic, r)::Any) = data.update!(R, r)
(_combine!(data::_OwnFunctions, T::Quadratic, λ, R::Quadratic, ν,
           Q::Quadratic)::Any) = data.combine!(T, λ, R, ν, Q)
(_errors!(data::_OwnFunctions, E, x, Y)::Any) = data.errors!(E, x, Y)

# The combine rule of the built-in structures, λR + νQ into T within the
# structure: what the update writes is combined, and what nothing writes is
# R's. The constant, the linear part, the diagonal, the couplings' values
# and the rule terms' parameters are written wherever they are present. Of
# a factor group, the leading columns that the update writes
# (`_writtenColumns`) are combined, its other columns and its core being
# R's; a group without a written column holds what is written in its core,
# which is combined. A written column's offset is combined where the update
# writes it (`_writesOffsets`), and is R's otherwise. Each part is read
# before it is written, so that T may be Q (a fold).
function _combine!(data::_BuiltInData, T::Quadratic, λ::Real, R::Quadratic,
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
    for (g, (target, x, y)) in enumerate(zip(something(T.lowRank, ()),
                                             something(R.lowRank, ()),
                                             something(Q.lowRank, ())))
        written = _writtenColumns(data, g)
        if isempty(written)
            target.C .= λ .* x.C .+ ν .* y.C
            target.U .= x.U
            target.β .= x.β
            continue
        end
        fixed = last(written)+1:size(target.U, 2)
        view(target.U, :, written) .= λ .* view(x.U, :, written) .+
                                      ν .* view(y.U, :, written)
        view(target.U, :, fixed) .= view(x.U, :, fixed)
        if _writesOffsets(data)
            view(target.β, written) .= λ .* view(x.β, written) .+
                                       ν .* view(y.β, written)
            view(target.β, fixed) .= view(x.β, fixed)
        else
            target.β .= x.β
        end
        target.C .= x.C
    end
    return T
end

# The leading columns of factor group g that a built-in structure's update
# writes; its other columns are the fixed ones that the family names
# (`fixedColumns`). The product and the definition structures have one
# group, whose first column is written; the lifted copies have theirs in
# lifted.jl.
_writtenColumns(::Union{_ProductData, _DefinitionData},
                g::Integer)::UnitRange{Int} = 1:1

# Whether a built-in structure's update writes the offsets of its written
# columns: the product structure's does (Σᵢ rᵢtᵢ); the others leave them
# zero.
_writesOffsets(data::_BuiltInData)::Bool = data isa _ProductData

# A family's functions as values, read off the family: a caller's own as
# they were given, a built-in structure's first three as the functions on
# its data (`_FamilyFunction`) and its last four nothing, its closed forms
# being found by the data. A scalar constraint has no combine function.
const _FAMILY_FUNCTIONS = (:update!, :combine!, :errors!, :crossPairings!,
                           :pairings!, :errorsAlong!, :gradientNorms!)

function Base.getproperty(family::ConstraintFamily, name::Symbol)::Any
    (name === :update! || name === :combine! || name === :errors! ||
     name === :crossPairings! || name === :pairings! ||
     name === :errorsAlong! || name === :gradientNorms!) ||
        return getfield(family, name)
    return _familyFunction(getfield(family, :data), Val(name))
end

Base.propertynames(::ConstraintFamily)::Tuple =
    (fieldnames(ConstraintFamily)..., _FAMILY_FUNCTIONS...)

(_familyFunction(data::_OwnFunctions, ::Val{name})::Any) where {name} =
    getfield(data, name)
(_familyFunction(data, ::Val{name})::Any) where {name} =
    name in (:update!, :combine!, :errors!) ?
    _FamilyFunction{name, typeof(data)}(data) : nothing
_familyFunction(::_ScalarData, ::Val{:combine!})::Nothing = nothing

(f::_FamilyFunction{:update!})(R::Quadratic, r)::Any = _update!(f.data, R, r)
(f::_FamilyFunction{:combine!})(T::Quadratic, λ, R::Quadratic, ν,
                                Q::Quadratic)::Any =
    _combine!(f.data, T, λ, R, ν, Q)
(f::_FamilyFunction{:errors!})(E, x, Y)::Any = _errors!(f.data, E, x, Y)

# What a family's closed forms are found by (the operations' kernels take
# it): a built-in structure's data, also where a caller's own structure
# holds a built-in structure's errors function, and a caller's functions
# otherwise, for which the operations go by errors! alone.
_kernelData(family::ConstraintFamily)::Any = _kernelData(family.data)
_kernelData(data)::Any = data
_kernelData(own::_OwnFunctions)::Any =
    own.errors! isa _FamilyFunction ? own.errors!.data : own

# The data of a structure from the functions given to the constructor: a
# built-in structure's own three, read off one family, are that structure
# again; anything else is a caller's own structure.
function _structureData(update!, combine!, errors!, crossPairings, pairings,
                        errorsAlong, gradientNorms)::Any
    if update! isa _FamilyFunction{:update!} &&
       combine! isa _FamilyFunction{:combine!} &&
       errors! isa _FamilyFunction{:errors!} &&
       update!.data === combine!.data === errors!.data &&
       all(isnothing, (crossPairings, pairings, errorsAlong, gradientNorms))
        return update!.data
    end
    return _OwnFunctions(update!, combine!, errors!, crossPairings, pairings,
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
                     adapt(to, family.data), family.count, family.into,
                     family.label, family.fixedColumns)

Adapt.adapt_structure(to, own::_OwnFunctions)::_OwnFunctions =
    _OwnFunctions((adapt(to, getfield(own, name))
                   for name in fieldnames(_OwnFunctions))...)
(Adapt.adapt_structure(to, f::_FamilyFunction{name})::_FamilyFunction
 ) where {name} = _familyFunction(adapt(to, f.data), Val(name))
Adapt.adapt_structure(to, data::_DiagonalData)::_DiagonalData =
    _DiagonalData(adapt(to, data.c₀), adapt(to, data.b₀),
                  adapt(to, data.d₀))
Adapt.adapt_structure(to, data::_ProductData)::_ProductData =
    _ProductData(adapt(to, data.s), adapt(to, data.t), adapt(to, data.a),
                 data.α, data.rows)
Adapt.adapt_structure(to, data::_ScalarData)::_ScalarData =
    _ScalarData(adapt(to, data.q))
Adapt.adapt_structure(to, data::_PointwiseData)::_PointwiseData =
    _PointwiseData(adapt(to, data.c), adapt(to, data.B), adapt(to, data.D),
                   data.pairs, adapt(to, data.Ξ), data.layout)
Adapt.adapt_structure(to, data::_RuleData)::_RuleData =
    _RuleData(adapt(to, data.c), adapt(to, data.b), adapt(to, data.Θ),
              adapt(to, data.G), adapt(to, data.rule))
Adapt.adapt_structure(to, data::_LiftedData)::_LiftedData =
    _LiftedData(data.kind, adapt(to, data.c), adapt(to, data.B),
                adapt(to, data.D), data.pairs, adapt(to, data.Ξ),
                adapt(to, data.W), data.at, data.nx, data.complex,
                adapt(to, data.rule))
Adapt.adapt_structure(to, copies::_LiftedCopies)::_LiftedCopies =
    _LiftedCopies(adapt(to, copies.data), copies.coreGroup,
                  adapt(to, copies.pattern),
                  adapt(to, copies.conjugatePattern), copies.columnGroups,
                  copies.written, copies.conjugated, copies.diagonalRows,
                  copies.couplingSources, copies.halved)
Adapt.adapt_structure(to, data::_DefinitionData)::_DefinitionData =
    _DefinitionData(adapt(to, data.w), data.complex)

# A family, checked: its label, its count, and its placement (the blocks it
# goes to, if given: one per block of the representative, distinct).
function _newFamily(representative::Quadratic, data, count::Integer,
                    label::Symbol, into, fixedColumns)::ConstraintFamily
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
    return ConstraintFamily(representative, data, Int(count), into, label,
                            fixedColumns)
end

# A family with the named fields replaced and the others kept: how a family
# is carried to another placement, element type or Lagrangian with whatever
# structure it has.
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

# A scalar constraint: one constraint, with no combine function.
_isScalar(family::ConstraintFamily)::Bool = family.data isa _ScalarData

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

# The built-in structures' data in the precision of T, so that a family
# adopted by a Lagrangian of another element type mixes no precisions in its
# updates and point errors. A caller's own functions are kept as they are,
# but for a built-in structure's among them (`_FamilyFunction`), whose data
# are converted: its update and its errors, as a built-in family's are.
_inPrecision(::Type, f)::Any = f
(_inPrecision(::Type{T}, own::_OwnFunctions)::_OwnFunctions) where {T} =
    _OwnFunctions(_inPrecision(T, own.update!), own.combine!,
                  _inPrecision(T, own.errors!), own.crossPairings!,
                  own.pairings!, own.errorsAlong!, own.gradientNorms!)
(_inPrecision(::Type{T}, f::_FamilyFunction{name})::_FamilyFunction
 ) where {T, name} = _familyFunction(_inPrecision(T, f.data), Val(name))
(_inPrecision(::Type{T}, d::_DiagonalData)::_DiagonalData) where {T} =
    _DiagonalData(_inPrecision(T, d.c₀), _inPrecision(T, d.b₀),
                  _inPrecision(T, d.d₀))
(_inPrecision(::Type{T}, d::_ProductData)::_ProductData) where {T} =
    _ProductData(_inPrecision(T, d.s), _inPrecision(T, d.t),
                 _inPrecision(T, d.a), _inPrecision(T, d.α), d.rows)
# A pointwise family's data each in its field: a mixed family's T is real,
# and its complex data take complex(T).
(_inPrecision(::Type{T}, d::_PointwiseData)::_PointwiseData) where {T} =
    _PointwiseData(_inFieldPrecision(T, d.c), _inFieldPrecision(T, d.B),
                   _inFieldPrecision(T, d.D), d.pairs,
                   _inFieldPrecision(T, d.Ξ), d.layout)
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
# keeps its rule terms' rules).
(_inPrecision(::Type{T}, d::_RuleData)::_RuleData) where {T} =
    _RuleData(_inPrecision(T, d.c), _inFieldPrecision(T, d.b),
              _inFieldPrecision(T, d.Θ), _inFieldPrecision(T, d.G), d.rule)
(_inPrecision(::Type{T}, c::_LiftedCopies)::_LiftedCopies) where {T} =
    _LiftedCopies(_inPrecision(T, c.data), c.coreGroup,
                  _inFieldPrecision(T, c.pattern),
                  _inFieldPrecision(T, c.conjugatePattern), c.columnGroups,
                  c.written, c.conjugated, c.diagonalRows,
                  c.couplingSources, c.halved)
(_inPrecision(::Type{T}, d::_DefinitionData)::_DefinitionData) where {T} =
    _DefinitionData(_inFieldPrecision(T, d.w), d.complex)
