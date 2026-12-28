# The diagonal and the pointwise families (developer notes §10): one
# underlying constraint a coordinate, or a pair of coordinates, with the
# functions that write the representative, combine it and give the point
# errors.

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
