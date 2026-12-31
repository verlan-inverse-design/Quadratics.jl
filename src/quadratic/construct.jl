# Quadratic functions with separately stored constant, linear, diagonal,
# pointwise-coupled and factored parts (developer notes §2): the
# constructors, copies and the parts' checks. The types are in src/types/;
# the factored part is in factored.jl, the operations in operations.jl, the
# norm and spectrum bounds in bounds.jl and the dense and trace forms in
# reference.jl.
#
# In the maximization convention of the notes and of dolphindes,
#
#     q(x) = c + 2 Re(bᴴx) − xᴴ D x − xᴴ Ξ x − (Uᴴx + β)ᴴ C (Uᴴx + β),
#
# so the quadratic part is −xᴴAx with A = D + Ξ + U C Uᴴ, and q is concave
# exactly when A ⪰ 0. The variable may be real or complex; for complex x the
# form is Hermitian and q real-valued (see `ComplexQuadratic`). ζ = Uᴴx + β are
# the measurements of the factored part.
#
# The homogeneous form exists only inside the evaluation methods, never in
# storage: with x̂ = (1, x),
#
#     q(x) = x̂ᴴ Q̂ x̂,   Q̂ = [c  bᴴ; b  −D − Ξ] − Û C Ûᴴ,   Û = [βᴴ; U],
#
# so the pairing Tr(Q̂ X̂) with a moment matrix is c + 2 Re(bᴴx) − Tr(A X).
# Lifted arrays are stored as the pair (top row, body) of a `Lifted`, so that
# the homogeneous coordinate is never indexed out of a device array.
#
# Structure comes first: the dense work is r × n and r × r products, which go
# through the linear algebra pipelines of src/linalg (`multiply`,
# `innerProduct`); elementwise work stays as broadcasts and reductions, so
# every operation runs on GPU arrays. An argument on another device than the
# quadratic is copied to the quadratic's, with a warning (src/linalg/device.jl).

# -----------------------------------------------------------------------------
# Quadratic
# -----------------------------------------------------------------------------

"""
    Quadratic{T}(n; c = 0, b = nothing, D = nothing, lowRank = nothing,
                 blockSizes = [n], fields = nothing, couplings = nothing,
                 labels = nothing, rules = nothing, completeSquares = true)
    Quadratic(n; …)

A real-valued quadratic function of x ∈ 𝔽ⁿ, with 𝔽 = ℝ or ℂ set by the
element type `T`, in the maximization convention:

    q(x) = c + 2 Re(bᴴx) − xᴴ D x − (Uᴴx + β)ᴴ C (Uᴴx + β).

Its parts are stored separately, each `nothing` when absent (and then free):

- `c`: the real constant.
- `b`: the linear part, a length-n vector.
- `D`: the diagonal of A, as the real vector of its entries (wrapped in a
  `Diagonal`) or a real `Diagonal`; or the diagonal part with offsets,
  −Σ_t (x − o_t)ᴴD_t(x − o_t), as an [`OffsetDiagonal`](@ref) or a vector of
  them, `q.D` then being the diagonal of A, Σ_t D_t, and `q.offsets` the parts.
- `lowRank`: the factored part, a [`LowRank`](@ref) or a vector of them.

Without `{T}` the element type is promoted from the parts (Float64 when all
are absent); for complex x see [`ComplexQuadratic`](@ref).

!!! warning "Give squares with their offsets"
    Write a squared residual such as −(sᵀx − v)² as `lowRank = LowRank(s, -v)`,
    not expanded into `c = -v^2`, `b = v .* s` and `LowRank([(s, s)])`: the
    expanded form adds and subtracts terms of size v², so near the root its
    evaluation loses about log₁₀(v²) digits. The constructor repairs an
    expanded factored part (below), but not an expanded diagonal: give
    −Σᵢ dᵢ(xᵢ − aᵢ)² as `D = OffsetDiagonal(d, a)`. Couplings have no offsets.

**Completed squares.** A constant and linear part that complete the square of
a factor group are stored as its offsets: given `c = -v^2`, `b = v .* s` and
`LowRank([(s, s)])`, the constructor stores `LowRank(s, -v)`, up to rounding.
Group by group, with t the shift for which UCt is the least-squares
projection of b onto the group's columns, it rewrites

    c + 2 Re(bᴴx) − ζᴴCζ = c′ + 2 Re(b′ᴴx) − ζ′ᴴCζ′,   ζ′ = Uᴴx + β − t,

with b′ = b − UCt and c′ = c + tᴴCt − 2 Re(tᴴCβ), the same quadratic, when
that does not enlarge the constant (|c′| ≤ |c|); a weak core, whose square is
centred far away, keeps its terms. So `q.c` and `q.b` are the stored parts,
and [`constantTerm`](@ref) and [`linearTerm`](@ref) report the polynomial's.
`completeSquares = false` keeps the parts as given; the operations that build
quadratics from others (`weightedSum`, `adapt`, `copy`) never rewrite.

**Blocks** (developer notes §3). The variable splits into blocks, one per
optimization variable (the design variable and its auxiliaries):

- `blockSizes`: the sizes nₖ, positive and summing to n; one block by default.
  The blocks are index ranges into the flat x, b and D (see
  [`BlockLayout`](@ref), [`blockRange`](@ref), [`blockView`](@ref)).
- `fields`: a field for each block, `:real` or `:complex`, for a mixed
  quadratic (manual §4.6, developer notes §3): `blockSizes` then counts each
  block's coordinates nₖ, a complex one occupying 2nₖ entries of the real
  vectors (n = Σ_{real k} nₖ + 2 Σ_{complex k} nₖ), the element type is
  real, and the parts are given in their fields (per coordinate, or a
  vector or a diagonal on the rows). Without it every block has the field
  of T. Rule parts on a mixed layout: manual §7.6 (a rule over variable
  fields is not supported there yet).
- `couplings`: pointwise entries of A between two blocks, a
  [`PointwiseCoupling`](@ref) or a vector of them. The pointwise part of A is
  then P = D + Ξ, and q gains −xᴴΞx = −2 Re Σ conj(x_r) ξ x_c over the coupled
  pairs. Couplings with equal patterns merge.
- `rules`: rule parts, a [`RuleTerm`](@ref)`(block, rule, ϑ)` or a vector of
  them, no two on one block: block b gains −x_bᴴR(ϑ)x_b in addition to its
  stored parts, R(ϑ) known only through the rule's own code (developer notes
  §11), and a term over a range of blocks acts on them as variable fields
  ([`RuleTerm`](@ref)). The parameters are converted to T and copied; the
  rules are shared.
  Couplings attach to a rule's input (port 1) or, for a [`PortRule`](@ref),
  to its outputs (`PointwiseCoupling(…; ports)`).
- `labels`: a symmetric K × K matrix of `:matrix` or `:rule` (all `:matrix` by
  default); `:rule` marks a block with a rule part in addition to its stored
  parts. A block with a rule term is labelled `:rule`, and so is each pair
  of the blocks of a rule over variable fields; a `:rule` label without a
  term (off the diagonal, outside such a rule) makes every operation throw
  [`RuleUndefinedError`](@ref).

The factored part is stored as factor groups: group g keeps U_g on the rows
of its support only, with its own β_g and C_g, so that A contains U C Uᴴ with
the stacked U and the block-diagonal core blockdiag(C_g). Groups with the same
support merge (columns concatenated, cores joined block-diagonally), an
equality group apart from the others and, in a mixed quadratic, the real
apart from the complex, so there is one group per distinct support and
kind, in order of first appearance; groups without columns are dropped.

The constructor copies its arguments, keeping their array types, so a
quadratic owns its storage and lives on the device its arrays came from;
`adapt(CuArray, q)` moves one. Parts on different devices meet on the GPU,
copied there with a warning, and so do the arguments of every operation on q:
an argument on another device is copied to q's and the result lives there,
with a warning the first time in a session. Only `c` can be reassigned; `b`,
`D` and the factored part are overwritten in place by
[`weightedSum!`](@ref) and [`scale!`](@ref).
"""
function Quadratic(n::Integer; c::Real = 0, b = nothing, D = nothing,
                   lowRank = nothing, couplings = nothing, rules = nothing,
                   fields = nothing, kwargs...)::Quadratic
    T = float(promote_type(typeof(c), _eltype(b), _eltype(D),
                           _eltype(lowRank, LowRank, "lowRank"),
                           _eltype(couplings, PointwiseCoupling, "couplings"),
                           _eltype(rules, RuleTerm, "rules")))
    # A mixed quadratic is real, whatever the fields of its parts.
    fields === nothing || (T = real(T))
    return Quadratic{T}(n; c, b, D, lowRank, couplings, rules, fields,
                        kwargs...)
end

"""
    OffsetDiagonal(d, o; support = nothing)

A diagonal part with offsets, −(x − o)ᴴ Diagonal(d) (x − o) = −Σᵢ dᵢ|xᵢ − oᵢ|²,
to give as the `D` of a [`Quadratic`](@ref), alone or in a vector of them:
the real entries `d` and the offsets `o`, vectors over the flat x, zero
outside `support` (a list of blocks; every block by default). A pointwise term
centred away from the origin then evaluates from xᵢ − oᵢ instead of cancelling
terms of size oᵢ²: the box (xᵢ − l)(u − xᵢ) is ((u − l)/2)² − (xᵢ − (l + u)/2)²,
so the box constraints of n coordinates are

    Quadratic(n; c = n * ((u - l) / 2)^2,
              D = OffsetDiagonal(ones(n), fill((l + u) / 2, n)))

A quadratic keeps its diagonal as parts with distinct offsets: parts whose
offsets agree wherever their supports overlap merge, their entries adding (as
do parts on disjoint blocks), and parts that differ stay apart, so that
nothing is divided. `q.D` is the diagonal of A, the sum of the parts' entries,
and `q.offsets` the parts (`nothing` when every offset is zero).
"""
function OffsetDiagonal(d::AbstractVector, o::AbstractVector;
                        support = nothing)::OffsetDiagonal
    length(d) == length(o) || throw(DimensionMismatch(
        "d has length $(length(d)) and o has length $(length(o)); they must " *
        "match"))
    all(isreal, d) || throw(ArgumentError(
        "d must be real (the form is Hermitian)"))
    return OffsetDiagonal(real.(d), o, _checkSupport(support))
end

Adapt.adapt_structure(to, part::OffsetDiagonal)::OffsetDiagonal =
    OffsetDiagonal(adapt(to, part.d), adapt(to, part.o), part.support)

"""
    Quadratic{T}(q::Quadratic)

The quadratic `q` with its numbers in the element type `T`: a copy, on q's
device, of every part as q stores it, its rule terms' parameters among them
(the rules are shared). A wider type holds them exactly, as
`Quadratic{Twice64}(q)` those of a quadratic in Float64, and a narrower one
rounds each once; the diagonal of several parts with offsets, their sum, is
added again in `T`. A real quadratic can become a complex one, and a complex
one cannot become real; a mixed one keeps its blocks' fields.
"""
function Quadratic{T}(q::Quadratic)::Quadratic{T} where {T<:Number}
    eltype(q) === T && return copy(q)
    T <: Real && eltype(q) <: Complex && throw(ArgumentError(
        "a complex quadratic cannot be converted to the real type $T"))
    # A mixed quadratic keeps its fields, its parts read as they are stored
    # (src/mixed.jl).
    blockSizes, fields = isMixed(q) ?
        (_coordinateSizes(q.layout), q.layout.fields) :
        (q.layout.sizes, nothing)
    return Quadratic{T}(q.n; c = q.c, b = q.b,
                        D = q.offsets === nothing ? q.D : q.offsets,
                        lowRank = q.lowRank, blockSizes, fields,
                        couplings = q.couplings, labels = q.labels,
                        rules = q.rules, completeSquares = false)
end

# So that partially specified types, such as ComplexQuadratic{Float64},
# construct.
function Quadratic{T, RealT}(given::Union{Integer, Quadratic}; kwargs...
                             )::Quadratic{T, RealT} where {T<:Number,
                                                           RealT<:Real}
    RealT === real(T) || throw(ArgumentError(
        "the second parameter must be real($T)"))
    return Quadratic{T}(given; kwargs...)
end

"""
    ComplexQuadratic{RealT}
    ComplexQuadratic(n; c = 0, b = nothing, D = nothing, lowRank = nothing)
    ComplexQuadratic{RealT}(n; …)

A [`Quadratic`](@ref) of a complex variable x ∈ ℂⁿ: the same type with element
type `Complex{RealT}`, so every operation applies unchanged. The form is
Hermitian and q real-valued,

    q(x) = c + 2 Re(bᴴx) − xᴴ D x − (Uᴴx + β)ᴴ C (Uᴴx + β),

which is what the complex constraints of photonic design reduce to: the real
and imaginary parts of a complex quadratic expression are each such a form.
For example, `Im(sᴴx) − xᴴ diag(ρ) x`, with `Im(sᴴx) = 2 Re((i s/2)ᴴx)`, is

    ComplexQuadratic(n; b = im .* s ./ 2, D = ρ)

Without a parameter the precision is promoted from the parts, and the result
is complex even when they are all real.
"""
function ComplexQuadratic(n::Integer; c::Real = 0, b = nothing, D = nothing,
                          lowRank = nothing, couplings = nothing,
                          rules = nothing, kwargs...)::ComplexQuadratic
    T = complex(float(promote_type(
        typeof(c), _eltype(b), _eltype(D),
        _eltype(lowRank, LowRank, "lowRank"),
        _eltype(couplings, PointwiseCoupling, "couplings"),
        _eltype(rules, RuleTerm, "rules"))))
    return Quadratic{T}(n; c, b, D, lowRank, couplings, rules, kwargs...)
end

(Base.eltype(::Quadratic{T})::Type{T}) where {T} = T

# A copy of the values; the layout, labels, coupling patterns and pointwise
# structure are shared, as nothing changes them.
function Base.copy(q::Quadratic{T})::Quadratic{T} where {T}
    b = q.b === nothing ? nothing : copy(q.b)
    D = q.D === nothing ? nothing : Diagonal(copy(q.D.diag))
    groups = q.lowRank === nothing ? nothing :
             [_groupLike(eltype(group), group, group.U, group.β, group.C,
                         group.support)
              for group in q.lowRank]
    couplings = q.couplings === nothing ? nothing :
                [_coupling(x.k, x.l, x.rows, x.cols, copy(x.ξ), x.globalRows,
                           x.globalCols, x.ports) for x in q.couplings]
    offsets = q.offsets === nothing ? nothing :
              [OffsetDiagonal(copy(part.d), copy(part.o), part.support)
               for part in q.offsets]
    # The rules are shared, their parameters copied.
    rules = q.rules === nothing ? nothing :
            [RuleTerm(term.blocks, term.rule, copy(term.ϑ))
             for term in q.rules]
    return Quadratic{T}(q, q.c, b, D, groups, couplings, offsets, rules)
end

# Moving to another device keeps the element type of the adapted arrays, so
# adaptors that also convert precision (such as CUDA's `cu`) are respected:
# the quadratic's type is promoted from theirs, and the parts meet on one
# device, as the constructor's would. Each array is adapted once, and copied
# again only where it is not yet the quadratic's own: of another element
# type or device, or the array adapt was given (a quadratic owns its arrays,
# so `adapt(Array, q)` on the host is a copy). The layout, labels and
# coupling patterns are shared, as `copy` shares them, and the pointwise and
# rule structures move their index sets to the values' device instead of
# being built again (developer notes §9, "Devices").
function Adapt.adapt_structure(to, q::Quadratic)::Quadratic
    b = adapt(to, q.b)
    D = q.offsets === nothing ? adapt(to, q.D) :
        [adapt(to, part) for part in q.offsets]
    groups = q.lowRank === nothing ? nothing :
             [(adapt(to, group.U), adapt(to, group.β), adapt(to, group.C))
              for group in q.lowRank]
    ξs = q.couplings === nothing ? nothing :
         [adapt(to, x.ξ) for x in q.couplings]
    rules = q.rules === nothing ? nothing :
            [adapt(to, term) for term in q.rules]
    T = promote_type(_eltype(b), _eltype(D),
                     mapreduce(group -> float(promote_type(eltype.(group)...)),
                               promote_type, something(groups, ());
                               init = Bool),
                     mapreduce(eltype, promote_type, something(ξs, ());
                               init = Bool),
                     _eltype(rules))
    T = T === Bool ? eltype(q) : float(T)                 # nothing adapted
    # A real quadratic stays real, whatever its rules' parameters hold (a
    # realification's rules keep their complex ones); so does a mixed one,
    # with its complex parts in Complex{T}.
    T = eltype(q) <: Complex ? complex(T) : real(T)
    RealT = real(T)
    fieldOf(part)::Type = eltype(part) <: Complex ? complex(T) : T
    like = _meetingArray("Quadratic", b, D, groups, ξs, rules)
    own(S, X, given)::AbstractArray =
        (eltype(X) === S && _sameDevice(like, X) &&
         !Base.mightalias(X, given)) ? X : _copyAs(S, X, like)
    b = b === nothing ? nothing : own(T, b, q.b)
    offsets = nothing
    if q.offsets !== nothing      # checked, copied and merged as constructed
        D, offsets = _diagonalParts(T, q.layout, D, like)
    elseif D !== nothing
        D = Diagonal(own(RealT, D.diag, q.D.diag))
    end
    lowRank = groups === nothing ? nothing :
              [(S = fieldOf(group);
                LowRank{S}(_GivenParts(), own(S, U, group.U),
                           own(S, β, group.β), own(S, C, group.C),
                           group.support, group.hard))
               for ((U, β, C), group) in zip(groups, q.lowRank)]
    couplings = ξs === nothing ? nothing :
                [(ξ = own(fieldOf(x), ξ, x.ξ); indices = _adaptorOf(ξ);
                  _coupling(x.k, x.l, x.rows, x.cols, ξ,
                            adapt(indices, x.globalRows),
                            adapt(indices, x.globalCols), x.ports))
                 for (ξ, x) in zip(ξs, q.couplings)]
    rules = rules === nothing ? nothing :
            [RuleTerm(term.blocks, term.rule,
                      _parameterAs(_isComplexBlock(q.layout,
                                                   first(term.blocks)) ?
                                   complex(T) : T, term.ϑ, like))
             for term in rules]
    pointwise = q.pointwise === nothing ? nothing :
                adapt(_adaptorOf(couplings === nothing ? like :
                                 first(couplings).ξ), q.pointwise)
    ruleStructure = (q.ruleStructure === nothing || like === nothing) ?
                    q.ruleStructure : adapt(_adaptorOf(like), q.ruleStructure)
    return Quadratic{T}(q, q.c, b, D, lowRank, couplings, offsets, rules;
                        pointwise, ruleStructure)
end

function Base.show(io::IO, q::Quadratic{T})::Nothing where {T}
    parts = ["c"]
    q.b === nothing || push!(parts, "linear")
    if q.D !== nothing
        push!(parts, q.offsets === nothing ? "diagonal" :
                     "diagonal with offsets" * (length(q.offsets) > 1 ?
                     " in $(length(q.offsets)) parts" : ""))
    end
    factored = filter(group -> !group.hard, something(q.lowRank, LowRank[]))
    if !isempty(factored)
        groups = length(factored) > 1 ? " in $(length(factored)) groups" : ""
        push!(parts, "rank-$(_rank(factored)) factored$groups")
    end
    if q.couplings !== nothing
        count = length(q.couplings)
        structure = _pointwiseOf(q)
        push!(parts, "$count pointwise coupling$(count == 1 ? "" : "s")" *
                     (structure === nothing ? "" :
                      " (largest component $(structure.largest))"))
    end
    for term in something(q.rules, ())
        push!(parts, "$(nameof(typeof(term.rule))) on $(_blocksName(term))")
    end
    print(io, "Quadratic{$T}(n = $(q.n)")
    if isMixed(q)                 # coordinates by field, and the blocks'
        fields = q.layout.fields
        count(field) = sum(k -> fields[k] === field ? blockSize(q, k) : 0,
                           1:blockCount(q); init = 0)
        print(io, ", mixed: ", count(:real), " real and ", count(:complex),
              " complex coordinates")
        blockCount(q) > 1 &&
            print(io, " in ", blockCount(q), " blocks of sizes ",
                  _coordinateSizes(q.layout), " and fields ", fields)
    elseif blockCount(q) > 1
        print(io, " in ", blockCount(q), " blocks of sizes ", q.layout.sizes)
    end
    print(io, ": ", join(parts, " + "))
    _hasEqualities(q) && print(io, "; held to ", _equalitiesName(q))
    rule = q.undefinedRule
    rule === nothing || print(io, "; :rule label without a rule term at ", rule)
    print(io, ")")
end

# -----------------------------------------------------------------------------
# Construction: parts, element types, factor groups and couplings
# -----------------------------------------------------------------------------

# The parts of a new quadratic (`Quadratic{T}(n; …)`, src/types/), checked
# against each other and copied as T, on one device: that of the parts, or a
# GPU when some are there and others on the host (with a warning). With
# `fields`, those of a mixed quadratic, stored in their fields
# (src/mixed.jl): its layout, its vector and diagonal parts on the realified
# rows, its factor groups and couplings on the rows or coordinates of theirs.
# `planned` is a quadratic that holds these couplings already, the same
# objects on the same layout (`_withCouplingsOf`): the couplings' structure
# is then its own with closures for the new groups (`_regrouped`,
# src/pointwise.jl), and not planned again.
function _quadraticParts(::Type{T}, n::Integer, b, D, lowRank, blockSizes,
                         fields, couplings, labels, rules,
                         planned::Union{Nothing, Quadratic}
                         )::NamedTuple where {T}
    fields === nothing || T <: Real || throw(ArgumentError(
        "a mixed quadratic has a real element type, its vectors being " *
        "realified; got $T (give $(real(T)))"))
    n >= 0 || throw(ArgumentError("the dimension n must be nonnegative"))
    layout = fields !== nothing ? _mixedLayout(n, blockSizes, fields) :
             BlockLayout(blockSizes === nothing ? _defaultSizes(n) :
                                                  blockSizes)
    _dimension(layout) == n || throw(DimensionMismatch(
        "the block sizes $(layout.sizes) sum to $(_dimension(layout)); " *
        "expected n = $n"))
    labels = _checkLabels(labels, blockCount(layout))
    # Where the parts meet.
    like = _meetingArray("Quadratic", b, D, lowRank, couplings, rules)
    if b !== nothing && fields !== nothing
        b = _rowsVector(T, layout, b, like, "b")
    elseif b !== nothing
        length(b) == n || throw(DimensionMismatch(
            "b has length $(length(b)); expected n = $n"))
        b = _copyAs(T, b, like)
    end
    D, offsets = _resolveDiagonal(T, layout, D, like)
    lowRank = _resolveGroups(T, layout, lowRank, like)
    shared = planned !== nothing && couplings !== nothing &&
             couplings === planned.couplings && rules === nothing &&
             planned.pointwise isa PointwiseStructure &&
             layout.sizes == planned.layout.sizes && !isMixed(layout)
    couplings = _resolveCouplings(T, layout, couplings, like;
                                  place = fields === nothing ?
                                      _placeCoupling : _placeMixedCoupling)
    rules = _resolveRules(T, layout, rules, like)
    regrouped = shared && couplings !== nothing ?
        _regrouped(planned.pointwise, layout,
                   [group.support for group in something(planned.lowRank,
                                                          ())],
                   lowRank, first(couplings).ξ) : nothing
    (; pointwise, ruleStructure) = regrouped === nothing ?
        _quadraticStructures(layout, labels, lowRank, couplings, rules,
                             like) :
        (; pointwise = regrouped, ruleStructure = nothing)
    return (; layout, labels, b, D, offsets, lowRank, couplings, pointwise,
            rules, ruleStructure)
end

# A quadratic on the layout of `q` with q's couplings and other parts (a
# linear part, a diagonal, factor groups), built as `Quadratic{T}(n; …)`
# builds one but for the couplings' structure, which is q's with closures
# for the new groups (`_regrouped`, src/pointwise.jl). For the quadratics
# that a solve derives from one it holds (the stiff columns' rest and held
# quadratic, the restricted quadratic, the preconditioner's): planning the
# couplings again searches every coupled entry for the components, 50 ms
# for a million coordinates in pairs on a device and each time, where the
# products of the solve take 0.1 ms (developer notes §9, "A derived
# quadratic keeps its couplings' plan").
function _withCouplingsOf(q::Quadratic{T}; b = nothing, D = nothing,
                          lowRank = nothing)::Quadratic{T} where {T}
    build = Base.inferencebarrier(Quadratic{T})
    return build(_GivenParts(), q.n, 0, b, D, lowRank, q.layout.sizes,
                 nothing, q.couplings, nothing, nothing, true, q)
end

# A new quadratic of parts that are already checked, of its types and its own
# (a sum's, a retraction's, a realified quadratic's), taken as they are: its
# structures planned (`_quadraticStructures`, on the device of `like`), then
# built. `labels` are the quadratic's own, which the rules' blocks are
# labelled in: none given by default. Compiled for the parts that arrive
# (src/types/).
function _plannedQuadratic(::Type{T}, layout::BlockLayout, c::Real, b, D,
                           offsets, lowRank, couplings, rules, like;
                           labels::_RuleLabels =
                               _checkLabels(nothing, blockCount(layout))
                           )::Quadratic{T} where {T}
    (; pointwise, ruleStructure) = _quadraticStructures(
        layout, labels, lowRank, couplings, rules, like)
    build = Base.inferencebarrier(Quadratic{T})
    return build(_GivenParts(), layout, labels, c, b, D, offsets, lowRank,
                 couplings, pointwise, rules, ruleStructure)
end

# The structures of a new quadratic's parts (checked, of its types, on the
# device of `like`): the ports checked, the block of each rule labelled
# :rule in `labels` (which this writes), and the pointwise and rule
# structures; the package's pointwise structure leaves the couplings that
# touch rule blocks out.
function _quadraticStructures(layout::BlockLayout, labels::_RuleLabels,
                              lowRank, couplings, rules, like)::NamedTuple
    _checkPorts(layout, couplings, rules)
    # A mixed quadratic's: its realification's (src/mixed.jl), and the rule
    # structure of its coordinates, which its own products read.
    if isMixed(layout)
        rules === nothing ||
            foreach(term -> _labelRule!(labels, term.blocks), rules)
        ruleStructure = rules === nothing ? nothing :
            _ruleStructure(_coordinateLayout(layout), couplings, rules,
                           like === nothing ? Int[] : like)
        return (; pointwise = _mixedStructure(layout, lowRank, couplings,
                                              rules, like),
                ruleStructure)
    end
    if rules === nothing
        pointwise = couplings === nothing ? nothing :
                    _pointwiseStructure(layout, couplings, lowRank,
                                        first(couplings).ξ)
        return (; pointwise, ruleStructure = nothing)
    end
    foreach(term -> _labelRule!(labels, term.blocks), rules)
    ruleStructure = _ruleStructure(layout, couplings, rules,
                                   like === nothing ? Int[] : like)
    return (; pointwise = _packagePointwise(layout, couplings, lowRank,
                                            ruleStructure),
            ruleStructure)
end

# The diagonal part as a quadratic stores it, (D, offsets), from the `D` a
# constructor takes: a real vector or Diagonal, or OffsetDiagonals (merged,
# `_diagonalParts`), checked and copied as T on the device of `like`; a mixed
# quadratic's on the realified rows (`_rowsWeights`, `_rowsVector`,
# src/mixed.jl), its entries and offsets each given per coordinate or there.
function _resolveDiagonal(::Type{T}, layout::BlockLayout, D,
                          like)::Tuple where {T}
    # No parts, as no factor groups or couplings, is no diagonal.
    (D === nothing || (D isa AbstractVector{<:OffsetDiagonal} &&
                       isempty(D))) && return nothing, nothing
    if D isa OffsetDiagonal || D isa AbstractVector{<:OffsetDiagonal}
        parts = D isa OffsetDiagonal ? [D] : collect(D)
        isMixed(layout) &&
            (parts = [OffsetDiagonal(
                          _rowsWeights(T, layout, part.d, like,
                                       "an OffsetDiagonal's entries"),
                          _rowsVector(T, layout, part.o, like,
                                      "an OffsetDiagonal's offsets"),
                          part.support) for part in parts])
        return _diagonalParts(T, layout, parts, like)
    end
    d = D isa Diagonal ? D.diag : D
    d isa AbstractVector || throw(ArgumentError(
        "D must be the vector of the diagonal entries, a Diagonal, or " *
        "OffsetDiagonals; got a $(typeof(D))"))
    isMixed(layout) &&
        return Diagonal(_rowsWeights(T, layout, d, like, "D")), nothing
    n = _dimension(layout)
    length(d) == n || throw(DimensionMismatch(
        "D has $(length(d)) diagonal entries; expected n = $n"))
    all(isreal, d) || throw(ArgumentError(
        "D must be real (the form is Hermitian)"))
    return Diagonal(_copyAs(real(T), real.(d), like)), nothing
end

# The diagonal given as parts with offsets: each part checked and copied as T
# (its entries real) on the device of `like`, zero outside its support, then
# merged as `_mergedDiagonal` merges them.
function _diagonalParts(::Type{T}, layout::BlockLayout, given::AbstractVector,
                        like)::Tuple where {T}
    RealT, n = real(T), _dimension(layout)
    parts = map(given) do part
        (length(part.d) == n && length(part.o) == n) ||
            throw(DimensionMismatch(
                "an OffsetDiagonal has entries and offsets of lengths " *
                "$(length(part.d)) and $(length(part.o)); expected n = $n"))
        T <: Real && eltype(part.o) <: Complex && throw(ArgumentError(
            "an OffsetDiagonal has complex offsets, but the quadratic is " *
            "real"))
        d, o = _copyAs(RealT, real.(part.d), like), _copyAs(T, part.o, like)
        support = part.support
        support === nothing || isempty(support) ||
            last(support) <= blockCount(layout) || throw(ArgumentError(
                "an OffsetDiagonal has the support $support, but there are " *
                "only $(blockCount(layout)) blocks"))
        if support !== nothing                    # zero outside the support
            outside = setdiff(_allBlocks(layout), support)
            foreach(k -> (fill!(view(d, blockRange(layout, k)), 0);
                          fill!(view(o, blockRange(layout, k)), 0)), outside)
        end
        OffsetDiagonal(d, o, support)
    end
    return _mergedDiagonal(layout, parts)
end

# The diagonal of parts with offsets that are checked, of the quadratic's
# types, zero outside their supports and its own (the constructor's copies,
# a sum's): each merged into the parts before it where their offsets agree
# on the blocks both cover (`_mergeOffsets!`), and D, the sum of the parts'
# entries in their order. The parts are dropped when every offset is zero:
# D is then the whole diagonal part, stored as without offsets.
function _mergedDiagonal(layout::BlockLayout, parts)::Tuple
    merged = OffsetDiagonal[]
    foreach(part -> _mergeOffsets!(merged, part, layout), parts)
    D = Diagonal(_sumEntries(merged))
    (length(merged) == 1 && all(iszero, only(merged).o)) && return D, nothing
    # A concrete element type when the parts share one.
    return D, [part for part in merged]
end

# Merge `part` into the first of `parts` whose offsets agree with its own on
# every block both supports cover (on disjoint supports they always do): the
# entries add, the offsets of each block come from whichever part covers it,
# and the support is the union. Otherwise `part` joins the list. Equal
# offsets are compared entry for entry, so nothing is ever divided.
function _mergeOffsets!(parts::Vector, part::OffsetDiagonal,
                        layout::BlockLayout)::Vector
    blocks(p)::Vector{Int} =
        p.support === nothing ? collect(_allBlocks(layout)) : p.support
    for (i, existing) in enumerate(parts)
        shared = intersect(blocks(existing), blocks(part))
        all(k -> view(existing.o, blockRange(layout, k)) ==
                 view(part.o, blockRange(layout, k)), shared) || continue
        o = copy(existing.o)
        for k in setdiff(blocks(part), blocks(existing))
            copyto!(view(o, blockRange(layout, k)),
                    view(part.o, blockRange(layout, k)))
        end
        support = union(blocks(existing), blocks(part))
        parts[i] = OffsetDiagonal(existing.d .+ part.d, o,
                                  length(support) == blockCount(layout) ?
                                  nothing : sort(support))
        return parts
    end
    return push!(parts, part)
end

# The sum of the parts' entries, in their order: a new vector, or into
# `total`.
_sumEntries(parts::AbstractVector)::AbstractVector =
    _sumEntries!(similar(first(parts).d), parts)

function _sumEntries!(total::AbstractVector,
                      parts::AbstractVector)::AbstractVector
    copyto!(total, first(parts).d)
    foreach(part -> (total .+= part.d), Iterators.drop(parts, 1))
    return total
end

# The constant and the linear part of q's explicit part (all but the factored
# part), with the diagonal's offsets expanded: c − Σ_t o_tᴴD_t o_t and
# b + Σ_t D_t o_t (b itself, or nothing, without offsets). For the quantities
# that are expanded by nature: the dense lifted matrix, the explicit
# right-hand side of the solve, the polynomial's terms.
function _explicitConstant(q::Quadratic)::Real
    q.offsets === nothing && return q.c
    return q.c - sum(part -> real(sum(conj.(part.o) .* part.d .* part.o)),
                     q.offsets)
end

function _explicitLinear(q::Quadratic{T}
                         )::Union{Nothing, AbstractVector} where {T}
    q.offsets === nothing && return q.b
    return _explicitLinear!(similar(first(q.offsets).o, T, q.n), q)
end

# b + Σ_t D_t o_t into `b` (zero without either), which may be a view, the
# products in its type. `on`: what brings q's arrays to where b is, for a
# sum that is not made where they are (`_onHost`: a device's quadratic
# summed on the host, in the extended precision).
function _explicitLinear!(b::AbstractVector{S}, q::Quadratic; on = identity
                          )::AbstractVector where {S}
    q.b === nothing ? fill!(b, 0) : (b .= on(q.b))
    foreach(part -> (b .+= on(part.d) .* S.(on(part.o))),
            something(q.offsets, ()))
    return b
end

# The parts of a new factored part (`LowRank{T}(U, β, C; support)`,
# src/types/), checked and copied as T, on one device: that of the parts,
# or a GPU when some are there and others on the host (with a warning).
function _lowRankParts(::Type{T}, U::AbstractMatrix, β::AbstractVector,
                       C::AbstractMatrix, support)::NamedTuple where {T}
    r = size(U, 2)
    length(β) == r || throw(DimensionMismatch(
        "β has length $(length(β)); expected one offset per column of U " *
        "(r = $r)"))
    size(C) == (r, r) || throw(DimensionMismatch(
        "C is $(size(C, 1))×$(size(C, 2)); expected $r×$r"))
    support = _checkSupport(support)
    like = _meetingArray("LowRank", U, β, C)
    Uc, βc, Cc = _copyAs(T, U, like), _copyAs(T, β, like), _copyAs(T, C, like)
    all(Cc .== adjoint(Cc)) || throw(ArgumentError(
        "C must be Hermitian (symmetric when real); wrap it in " *
        "`Hermitian(C)` to symmetrize"))
    return (; U = Uc, β = βc, C = Cc, support)
end

# The parts of a lifted array (`Lifted(top, body)`, src/types/), checked
# and on one device: the arrays themselves, not copies, when they are on one
# already (`lift(x)` shares memory with x).
function _liftedParts(top::AbstractVector, body::AbstractMatrix)::NamedTuple
    length(top) == size(body, 2) || throw(DimensionMismatch(
        "top has length $(length(top)) but body has $(size(body, 2)) " *
        "columns"))
    _sameDevice(top, body) && return (; top, body)
    like = _meetingArray("Lifted", top, body)
    return (; top = _movedTo(like, top), body = _movedTo(like, body))
end

# A support is nothing (every block) or a strictly increasing list of blocks.
_checkSupport(::Nothing)::Nothing = nothing
function _checkSupport(support)::Vector{Int}
    blocks = collect(Int, support)
    (isempty(blocks) || first(blocks) >= 1) || throw(ArgumentError(
        "a support lists blocks 1, 2, …; got $blocks"))
    all(i -> blocks[i] < blocks[i+1], 1:length(blocks)-1) ||
        throw(ArgumentError(
            "a support must be strictly increasing (U stacks its blocks in " *
            "order); got $blocks"))
    return blocks
end

# The number of factored terms r (0 when the part is absent), summed over
# groups.
_rank(::Nothing)::Int = 0
_rank(lowRank::LowRank)::Int = size(lowRank.U, 2)
_rank(groups::AbstractVector)::Int = sum(_rank, groups; init = 0)

# The element type that a part brings to the promotion of a quadratic's: Bool,
# which is neutral, for nothing; an array's or a part's own (a diagonal part's
# with its offsets, a rule term's with its parameter); and for a vector of
# parts the promotion of theirs.
_eltype(::Nothing)::Type = Bool
_eltype(x)::Type = eltype(x)
_eltype(part::OffsetDiagonal)::Type =
    promote_type(eltype(part.d), eltype(part.o))
_eltype(term::RuleTerm)::Type = _ruleEltype(term)
_eltype(parts::AbstractVector{<:Union{LowRank, OffsetDiagonal,
                                      PointwiseCoupling, RuleTerm}})::Type =
    mapreduce(_eltype, promote_type, parts; init = Bool)

# The same for the constructor's argument `name`, checked to be nothing, one
# part of kind P or a vector of them before anything is promoted.
function _eltype(argument, ::Type{P}, name::String)::Type where {P}
    (argument === nothing || argument isa P) && return _eltype(argument)
    (argument isa AbstractVector && all(part -> part isa P, argument)) ||
        throw(ArgumentError(
            "$name must be a $(nameof(P)), a vector of them, or nothing"))
    return mapreduce(_eltype, promote_type, argument; init = Bool)
end

# The couplings placed on the layout (checked, ξ copied as T on the device of
# `like`, global indices there), with equal patterns merged in order of first
# appearance. `place` places one: `_placeCoupling`, or a mixed quadratic's
# `_placeMixedCoupling` (src/mixed.jl), on its coordinates and in its field.
function _resolveCouplings(::Type{T}, layout::BlockLayout, couplings,
                           like = nothing; place = _placeCoupling
                           )::Union{Nothing, Vector} where {T}
    couplings === nothing && return nothing
    _eltype(couplings, PointwiseCoupling, "couplings")  # checks the argument
    terms = couplings isa PointwiseCoupling ? [couplings] : couplings
    isempty(terms) && return nothing
    placed = [place(T, layout, _couplingOnDeviceOf(like, x)) for x in terms]
    return _mergeCouplings(placed)
end

# Placed couplings (the quadratic's own) with equal patterns merged into the
# first of them, their values added in order.
function _mergeCouplings(placed::Vector)::Vector
    patterns = unique(_pattern(x) for x in placed)
    length(patterns) == length(placed) && return placed
    return map(patterns) do pattern
        members = filter(x -> _pattern(x) == pattern, placed)
        lead = first(members)
        for x in members[2:end]
            lead.ξ .+= x.ξ
        end
        lead
    end
end

# The factored part as groups: supports resolved (nothing is every block) and
# checked against the layout, each group converted to T, or in a mixed
# quadratic to its field (`_groupField`, src/mixed.jl; a copy, on the device
# of `like`), groups without columns dropped, and groups with equal supports
# merged, the equality groups among themselves and so those of each field.
# Returns nothing or a vector of LowRank{T}, a mixed quadratic's typed by
# its fields (`_groupVector`).
function _resolveGroups(::Type{T}, layout::BlockLayout, lowRank,
                        like = nothing
                        )::Union{Nothing, Vector{<:LowRank}} where {T}
    lowRank === nothing && return nothing
    _eltype(lowRank, LowRank, "lowRank")           # checks the argument
    terms = lowRank isa LowRank ? [lowRank] : lowRank
    K = blockCount(layout)
    groups = map(terms) do group
        support = group.support === nothing ? collect(1:K) : group.support
        isempty(support) || last(support) <= K || throw(ArgumentError(
            "a factor group has the support $support, but there are only " *
            "$K blocks"))
        S, rows = T, _supportSize(layout, support)
        if isMixed(layout)
            S = _groupField(T, layout, group, support)
        elseif size(group.U, 1) != rows
            throw(DimensionMismatch(
                "a factor group on blocks $support has $(size(group.U, 1)) " *
                "rows; expected $rows (the sizes of its blocks, " *
                "$(layout.sizes[support]))"))
        end
        _groupLike(S, group, _movedTo(like, group.U), _movedTo(like, group.β),
                   _movedTo(like, group.C), support)
    end
    filter!(group -> _rank(group) > 0, groups)
    isempty(groups) && return nothing
    groups = _mergeGroups(
        group -> (group.support, eltype(group), group.hard), groups)
    return isMixed(layout) ? _groupVector(groups) : groups
end

# A coupling with its values on the device of `like`: itself when they are
# there already (placement recomputes the global indices from the values).
_couplingOnDeviceOf(like, x::PointwiseCoupling)::PointwiseCoupling =
    (like === nothing || _sameDevice(like, x.ξ)) ? x :
    _coupling(x.k, x.l, x.rows, x.cols, _movedTo(like, x.ξ), nothing, nothing,
              x.ports)

# Factor groups with those of one kind merged (`_concatenateGroups`), in
# order of first appearance; `groups` itself where every kind is distinct.
# `kind(group)` tells the kinds apart: the support, whether it is an equality
# group and, for a mixed quadratic, its field.
function _mergeGroups(kind, groups::Vector)::Vector
    kinds = map(kind, groups)
    distinct = unique(kinds)
    length(distinct) == length(groups) && return groups
    return [_concatenateGroups(groups[findall(==(key), kinds)])
            for key in distinct]
end

# One group from several on the same support and of one kind (equality
# groups or not): columns concatenated, offsets stacked, cores joined
# block-diagonally. Exact (copies only).
function _concatenateGroups(groups)::LowRank
    length(groups) == 1 && return only(groups)
    lead = first(groups)
    all(group -> group.hard == lead.hard, groups) || throw(ArgumentError(
        "an equality group does not merge with a factor group"))
    T, r = eltype(lead), _rank(groups)
    U = similar(lead.U, T, size(lead.U, 1), r)
    β = similar(lead.β, T, r)
    C = fill!(similar(lead.C, T, r, r), 0)
    offset = 0
    for group in groups
        cols = offset+1:offset+_rank(group)
        view(U, :, cols) .= group.U
        view(β, cols) .= group.β
        view(C, cols, cols) .= group.C
        offset += _rank(group)
    end
    return _groupLike(T, lead, U, β, C, lead.support)
end

# -----------------------------------------------------------------------------
# Checks, completed squares and prototypes
# -----------------------------------------------------------------------------

# Every operation starts here: a quadratic with a block labelled :rule but no
# rule term for it (an undefined rule, or a label between two blocks, where no
# rule can live) cannot be evaluated. Constructors, accessors, `copy`, `adapt`
# and `show` do not call it. The block is found at construction: the labels
# and the rule terms are fixed then.
function _checkRules(q::Quadratic, operation::String)::Nothing
    rule = q.undefinedRule
    rule === nothing || throw(RuleUndefinedError(rule[1], rule[2], operation))
    return nothing
end

# The first block (k, l), k ≤ l, labelled :rule without a rule term (the
# terms `rules`, or nothing), or nothing: a term defines its blocks' pairs,
# off the diagonal those of a rule over variable fields. The first by k and
# then by l, of the pairs labelled :rule alone.
function _firstUndefinedRule(labels::_RuleLabels,
                             rules)::Union{Nothing, Tuple{Int, Int}}
    isempty(labels.rule) && return nothing
    defined = Set{Tuple{Int, Int}}((k, l) for term in something(rules, ())
                                   for k in term.blocks for l in term.blocks)
    first = nothing
    for pair in labels.rule
        pair in defined && continue
        (first === nothing || pair < first) && (first = pair)
    end
    return first
end

function _checkLength(q::Quadratic, x)::Bool
    length(x) == q.n || throw(DimensionMismatch(
        "expected a vector of length n = $(q.n), got $(length(x))"))
    return _checkRealified(q, x)
end

function _checkLifted(q::Quadratic, F̂::Lifted)::Bool
    size(F̂.body, 1) == q.n || throw(DimensionMismatch(
        "expected a lifted array over n = $(q.n) variables, got " *
        "$(size(F̂.body, 1))"))
    return _checkRealified(q, F̂)
end

# The vectors of a mixed quadratic are real, its complex blocks realified.
_checkRealified(q::Quadratic, X)::Bool =
    !isMixed(q) || eltype(X) <: Real || throw(ArgumentError(
        "the vectors of a mixed quadratic are real, each complex block " *
        "realified (see realified(q, z)); got element type $(eltype(X))"))

# The constant and linear part moved into the factor groups' offsets where
# they complete a group's square (completed squares, in the docstring of
# Quadratic): group by group, each on what the earlier ones left, the shift t
# of `_squareShift` is taken when the rewritten constant
# c′ = c + tᴴCt − 2 Re(tᴴCβ) is no larger in magnitude than c. The offsets
# then hold what the constant and linear part cancelled; a weak core, whose t
# is large, keeps its terms. The identity holds for any t, so t is the shift
# as computed (in T), and what cancels is formed so that each result is
# rounded once, at its own size: c′, Ct and β − t in BigFloat, and b − UCt
# with fused multiply-adds, so that b′ keeps what the input b holds beyond
# UCt, its rounding included. The rewritten quadratic is the given one up to
# those roundings.
function _completeSquares(c::RealT, b::AbstractVector{T},
                          groups::AbstractVector, layout::BlockLayout
                          )::Tuple{RealT, AbstractVector,
                                   AbstractVector} where {RealT<:Real, T}
    groups = copy(groups)
    for (k, group) in enumerate(groups)
        # A complex group of a mixed quadratic keeps its terms: its rows are
        # coordinates, and b is on the realified rows.
        isMixed(layout) && eltype(group) <: Complex && continue
        group.hard && continue        # an equality group holds no square
        t = _squareShift(layout, group, b)
        t === nothing && continue
        tW, CW, βW = big.(t), big.(Array(group.C)), big.(Array(group.β))
        shifted = big(c) + real(dot(tW, CW * tW)) - 2 * real(dot(tW, CW * βW))
        (isfinite(shifted) && abs(shifted) <= abs(c)) || continue
        b = _subtractFactorProduct!(copy(b), layout, group,
                                    T.(CW * tW))             # b − UCt
        groups[k] = LowRank{T}(group.U,
                               copyto!(similar(group.β), T.(βW .- tW)),
                               group.C; support = group.support)
        c = RealT(shifted)
    end
    return c, b, groups
end

# B − U_g W on the rows of the flat B that the group covers (a vector, or a
# matrix of columns; W on the host, a vector, or a matrix with a row per
# column of U_g), column by column of U_g with fused multiply-adds: where U_g W
# cancels B, each entry is rounded once per column, at the size of what is
# left after it, whatever kernel a backend's products would use.
function _subtractFactorProduct!(B::AbstractVecOrMat, layout::BlockLayout,
                                 group, W::AbstractVecOrMat)::AbstractVecOrMat
    U = group.U
    coefficients = W isa AbstractVector ? W : _onDeviceOf(B, W)
    for (rowsU, rowsB) in _sharedRuns(layout, group.support,
                                      _allBlocks(layout))
        target = _rowView(B, rowsB)
        for k in axes(U, 2)
            w = W isa AbstractVector ? W[k] : view(coefficients, k:k, :)
            target .= _fusedSubtract.(target, view(U, rowsU, k), w)
        end
    end
    return B
end

# b − u·w with one rounding for real numbers, and for complex ones each part
# from two fused steps.
_fusedSubtract(b::Real, u::Real, w::Real)::Real = fma(-u, w, b)
function _fusedSubtract(b::Complex, u::Number, w::Number)::Complex
    re = fma(-real(u), real(w), fma(imag(u), imag(w), real(b)))
    im = fma(-real(u), imag(w), fma(-imag(u), real(w), imag(b)))
    return complex(re, im)
end

# B − U_g W for the energy split's g′ (W on the host, a row per column of
# U_g): with fused multiply-adds where the group has one column, a rank-one
# update then rounded once at the size of what is left, at the cost of the
# product; with the product where it has several, for a chain of fused steps
# would read B once per column and still round each step (developer notes
# §10).
function _subtractGroupProduct!(B::AbstractMatrix, layout::BlockLayout, group,
                                W::AbstractMatrix)::AbstractMatrix
    size(group.U, 2) == 1 &&
        return _subtractFactorProduct!(B, layout, group, W)
    return _addFactorProduct!(B, layout, group, _onDeviceOf(B, W), -1)
end

# The shift t = C⁻¹(UᴴU)⁻¹Uᴴb of a factor group, on the host: UCt is the
# least-squares projection of b onto the group's columns. Nothing when b has
# no component on them, or when UᴴU or C is singular.
function _squareShift(layout::BlockLayout, group,
                      b::AbstractVector)::Union{Nothing, Vector}
    y = Array(_measure(layout, group, b))
    all(iszero, y) && return nothing
    t = try
        solveLU(Array(group.C),
                solveLU(Array(_crossGram(layout, group, group)), y))
    catch err
        err isa SingularException || rethrow()
        return nothing
    end
    return all(isfinite, t) ? t : nothing
end

# An array on the quadratic's device, for allocating results (on the host
# when the quadratic holds no arrays).
function _prototype(q::Quadratic{T})::AbstractArray where {T}
    array = _deviceArray(q)
    return array === nothing ? Vector{T}() : array
end

# An empty array on the quadratic's device in its element type T (that of
# `_prototype` can be real(T)): where the operations estimate the norm of a
# rule at a parameter of its own, which need not say where it lives.
(_typedPrototype(q::Quadratic{T})::AbstractVector{T}) where {T} =
    similar(_prototype(q), T, 0)
