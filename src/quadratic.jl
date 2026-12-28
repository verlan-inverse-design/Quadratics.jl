# Quadratic functions with separately stored constant, linear, diagonal,
# pointwise-coupled and factored parts (developer notes §2). The types are in
# src/types.jl.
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
# The factored part
# -----------------------------------------------------------------------------

"""
    LowRank{T}(U, β, C; support = nothing)
    LowRank(U, β, C; support = nothing)
    LowRank(U, C; support = nothing)                 # no offsets (β = 0)
    LowRank(u::AbstractVector, β = 0, α = 1; support = nothing)  # α |uᴴx + β|²
    LowRank(pairs; weights = nothing, blockSizes = nothing)      # see below

A factored part of a quadratic, entering as `−(Uᴴx + β)ᴴ C (Uᴴx + β)`:

- `U` (n × r): the directions; the measurements `ζ = Uᴴx + β` are r affine
  functions of x.
- `β` (length r): one offset per direction, so that each term is centred along
  its own directions.
- `C` (r × r, Hermitian): the core. Scaling the term scales `C` only, so
  arithmetic never touches `U` or `β`.
- `support`: the blocks of x that the directions live on, a strictly
  increasing list, or `nothing` for every block. `U` then holds only the rows
  of those blocks, stacked in block order, and is zero elsewhere; the support
  is checked when the part is placed in a quadratic.

Give squares with their offsets: the subset-sum objective `−(sᵀx − v)²` is
`LowRank(s, -v)`, which never forms v² (developer notes §2). The constructor
copies its arguments, keeping their device (parts on different devices meet
on the GPU, with a warning), and checks that `C` is exactly Hermitian; wrap a
computed core in `Hermitian(C)`. A quadratic stores its factored part as a
vector of these, its *factor groups*, one per distinct support (developer
notes §3).
"""
LowRank(U::AbstractMatrix, β::AbstractVector, C::AbstractMatrix;
        support = nothing)::LowRank =
    LowRank{float(promote_type(eltype(U), eltype(β), eltype(C)))}(
        U, β, C; support)

function LowRank(U::AbstractMatrix, C::AbstractMatrix;
                 support = nothing)::LowRank
    β = similar(U, eltype(U), size(U, 2))
    fill!(β, 0)
    return LowRank(U, β, C; support)
end

function LowRank(u::AbstractVector{<:Number}, β::Number = 0, α::Real = 1;
                 support = nothing)::LowRank
    T = float(promote_type(eltype(u), typeof(β), typeof(α)))
    βs = similar(u, T, 1)
    fill!(βs, β)
    C = similar(u, T, 1, 1)
    fill!(C, α)
    return LowRank{T}(reshape(u, :, 1), βs, C; support)
end

"""
    LowRank(pairs; weights = nothing, blockSizes = nothing)
    LowRank{T}(pairs; weights = nothing, blockSizes = nothing)

The factored part of a weighted sum of outer products. `pairs` is a vector of
pairs `(uₖ, vₖ)` of affine forms, each side given as

- a vector `u`, for the linear form `uᴴx` over all of x;
- a tuple `(u, β)`, for `uᴴx + β`;
- `k => u`, for `uᴴxₖ` with `u` on block k only;
- a tuple `(k => u, β)`, for `uᴴxₖ + β`.

With weights αₖ (all 1 by default), the result satisfies

    (Uᴴx + β)ᴴ C (Uᴴx + β) = Σₖ αₖ Re[ conj(uₖᴴx + βᵤ) (vₖᴴx + βᵥ) ],

the Hermitian part of Σₖ αₖ ûₖv̂ₖᴴ in homogeneous coordinates. The element
type is promoted from the sides and weights, or given as `T`.

The support is the union of the blocks of the sides: every block when a side
is a full vector, and otherwise the blocks the sides name, whose sizes are
read off the vectors; `blockSizes` is needed only to split full vectors when
they are mixed with block sides. Sides that are the same array (`===`) on the
same block with the same offset share one column of `U`: a square `(u, u)`
costs one column, and K products `(rₖ, 1)` with a common factor K + 1 columns
rather than 2K. The result lives where the sides do, built with broadcasts
and copies only; sides on different devices meet on the GPU, with a warning,
and the weights are read on the host.

For example, the interval constraint `(rᵀx)(1ᵀx − l) ≥ 0` is `q(x) ≥ 0` with
(the factored part enters q with a minus sign)

    q = Quadratic(n; lowRank = LowRank([(r, (ones(n), -l))]; weights = [-1]))

and the product `(1ᵀx)(1ᵀy)` of a block x (block 1) and an auxiliary y
(block 2) is `LowRank([(1 => ones(n₁), 2 => ones(n₂))])`, on the support
`[1, 2]`.
"""
LowRank(pairs::AbstractVector; weights = nothing,
        blockSizes = nothing)::LowRank =
    _outerProducts(nothing, pairs, weights, blockSizes)

(LowRank{T}(pairs::AbstractVector; weights = nothing,
            blockSizes = nothing)::LowRank{T}) where {T<:Number} =
    _outerProducts(T, pairs, weights, blockSizes)

(Base.eltype(::LowRank{T})::Type{T}) where {T} = T

function Adapt.adapt_structure(to, lowRank::LowRank)::LowRank
    U, β, C = adapt(to, lowRank.U), adapt(to, lowRank.β), adapt(to, lowRank.C)
    T = float(promote_type(eltype(U), eltype(β), eltype(C)))
    return _groupLike(T, lowRank, U, β, C, lowRank.support)
end

"""
    Equalities(F, φ = zeros; support = nothing)
    Equalities(f::AbstractVector, φ::Number = 0; support = nothing)

Linear equalities that a quadratic is held to, `Fᴴx + φ = 0`: one per column
of `F`, with the offsets `φ` (zero by default), on the blocks of `support`
as the directions of a [`LowRank`](@ref) are (`F` then holds the rows of
those blocks). Returns an *equality group*: a factor group whose core is
infinite, stored as a `LowRank` with the mark `hard` and a zero core, so
that nothing large is stored. Give it among a quadratic's factor groups,

    Quadratic(n; D, lowRank = [LowRank(s, -v), Equalities(F, φ)])

The group adds nothing to the quadratic as a function: [`evaluate`](@ref),
the products, the norms and the homogeneous matrix are those of the
quadratic without it. What it changes is where the quadratic is maximized
and tested, the affine subspace S = {x : Fᴴx + φ = 0}: a solve gives the
maximizer over S, a definiteness check the least eigenvalue of A on the
directions of S, {v : Fᴴv = 0}, and their certificates are stated there
(developer notes §2, "Equalities"). A solve or check method holds a
quadratic's equalities or refuses the quadratic, by name; none ignores
them.

The columns of a quadratic's equality groups, all together, are linearly
independent: an identity is stated once, which is its builder's to see to.
A method that holds them refuses a set that is not, and so does a
[`Lagrangian`](@ref) whose objective states one. [`equalityErrors`](@ref)
gives `Fᴴx + φ` at a point, and [`equalityCount`](@ref) their number.
"""
function Equalities(F::AbstractMatrix,
                    φ::AbstractVector = fill!(similar(F, size(F, 2)), 0);
                    support = nothing)::LowRank
    T = float(promote_type(eltype(F), eltype(φ)))
    C = fill!(similar(F, T, size(F, 2), size(F, 2)), 0)
    (; U, β, C, support) = _lowRankParts(T, F, φ, C, support)
    return LowRank{T}(_GivenParts(), U, β, C, support, true)
end

function Equalities(f::AbstractVector{<:Number}, φ::Number = 0;
                    support = nothing)::LowRank
    T = float(promote_type(eltype(f), typeof(φ)))
    return Equalities(reshape(f, :, 1), fill!(similar(f, T, 1), φ); support)
end

"""
    isEquality(group::LowRank)

Whether a factor group is an equality group ([`Equalities`](@ref)).
"""
isEquality(group::LowRank)::Bool = group.hard

"""
    equalityCount(q)

The equalities a quadratic is held to, counted by field: `(; real,
complex)`, the columns of its equality groups ([`Equalities`](@ref)) of
real and of complex element type. A real quadratic's are real and a complex
one's complex; a mixed quadratic may hold both, and a complex equality is
two real ones there, of its real and imaginary parts, in the real
dimensions that a mixed quadratic counts in. Both are 0 without any, and
`sum(equalityCount(q))` is the number as they are stated.
"""
function equalityCount(q::Quadratic
                       )::NamedTuple{(:real, :complex), Tuple{Int, Int}}
    count(field) = sum(group -> group.hard && eltype(group) <: field ?
                                _rank(group) : 0,
                       something(q.lowRank, ()); init = 0)
    return (real = count(Real), complex = count(Complex))
end

"""
    equalityErrors(q, x)
    equalityErrors(q, F̂::Lifted)

The errors `Fᴴx + φ` of a quadratic's equalities at `x`, stacked over its
equality groups in their order (a vector with an entry per equality,
real or complex, on q's device); for a lifted array the
homogeneous forms `Fᴴbody + φ·top`, a column per column of `F̂`, so that a
field's column (top 0) reads `Fᴴy`. Zero exactly on S. A complex group of a
mixed quadratic gives complex errors.
"""
function equalityErrors(q::Quadratic, x::AbstractVector)::AbstractVector
    _checkRules(q, "equalityErrors")
    _checkLength(q, x)
    x = _matchDevice(_deviceArray(q), x, "equalityErrors", "x")
    groups = _equalityGroups(q)
    isempty(groups) &&
        return fill!(similar(_prototype(q), real(eltype(q)), 0), 0)
    return reduce(vcat, [_measure(q.layout, group, x) .+ group.β
                         for group in groups])
end

function equalityErrors(q::Quadratic, F̂::Lifted)::AbstractMatrix
    _checkRules(q, "equalityErrors")
    _checkLifted(q, F̂)
    F̂ = _matchDevice(_deviceArray(q), F̂, "equalityErrors", "F̂")
    groups = _equalityGroups(q)
    isempty(groups) &&
        return fill!(similar(_prototype(q), real(eltype(q)), 0,
                             length(F̂.top)), 0)
    return reduce(vcat, [_measurements(q.layout, group, F̂)
                         for group in groups])
end

"""
    equalityProjector(q; tolerance = 100ε)
    equalityProjector(L; tolerance = 100ε)

The projector onto the directions of S = {x : Fᴴx + φ = 0} for a quadratic
held to equalities ([`Equalities`](@ref)), P = I − F(FᴴF)⁻¹Fᴴ, as an
[`EqualityProjector`](@ref) for [`ontoEqualities!`](@ref): the Gram matrix
of the equalities' columns is formed over the groups that share blocks and
factored once, on the host, at the cost of m² inner products and an m × m
factorization for m equalities, and their offsets φ are read there once.
`nothing` for a quadratic without equalities, which `ontoEqualities!` takes
for the identity. A Lagrangian's is its objective's (the equalities of
every evaluation slot's quadratic), which it forms once and keeps.

The columns must be independent: a set whose Gram matrix, columns scaled to
unit norm, has an eigenvalue within `tolerance` of zero is refused, as the
direct methods refuse it. A mixed quadratic's projector is its
realification's, on its rows, where a complex equality is the two real
ones of its real and imaginary parts: it takes real arrays of n rows, as
the quadratic's vectors are.
"""
function equalityProjector(q::Quadratic{T};
                           tolerance::Real = 100 * eps(real(T))
                           )::Union{Nothing, EqualityProjector} where {T}
    _checkRules(q, "equalityProjector")
    _checkNonnegative(; tolerance)
    _hasEqualities(q) || return nothing
    projector = _rowsProjector(q)
    _checkIndependent(projector.gram, projector.columns, tolerance)
    return projector
end

"""
    ontoEqualities!(X, projector; offsets = false)
    ontoEqualities!(X, q; offsets = false)

Take the columns of `X` (a vector, or a matrix with n rows, on the
quadratic's device) onto the directions of S, in place: each column v
becomes Pv = v − F(FᴴF)⁻¹Fᴴv, the part of a field, a step or a residual
that the equalities leave free. With `offsets = true`, onto S itself: each
column becomes its nearest point there, v − F(FᴴF)⁻¹(Fᴴv + φ), as for a
point. `projector` is an [`EqualityProjector`](@ref)
([`equalityProjector`](@ref), to make once for many calls) or `nothing`,
for which `X` is returned as it is; with the quadratic in its place the
projector is made for the call. The element type of `X` must hold the
products (a complex `X` for complex equalities). Returns `X`.
"""
function ontoEqualities!(X::AbstractVecOrMat,
                         projector::Union{Nothing, EqualityProjector};
                         offsets::Bool = false)::AbstractVecOrMat
    projector === nothing && return X
    n = _dimension(projector.layout)
    size(X, 1) == n || throw(DimensionMismatch(
        "X has $(size(X, 1)) rows; the equalities are on n = $n"))
    T = mapreduce(eltype, promote_type, projector.groups)
    T <: Complex && !(eltype(X) <: Complex) && throw(ArgumentError(
        "ontoEqualities!: the equalities are complex and X is real " *
        "($(eltype(X))); use a complex X"))
    _sameDevice(X, first(projector.groups).U) || throw(ArgumentError(
        "ontoEqualities!: X is on $(_deviceName(X)) and the equalities " *
        "on $(_deviceName(first(projector.groups).U)); move X there"))
    _ontoEqualities!(_asMatrix(X), projector, offsets)
    return X
end
ontoEqualities!(X::AbstractVecOrMat, q::Quadratic;
                offsets::Bool = false)::AbstractVecOrMat =
    ontoEqualities!(X, equalityProjector(q); offsets)

# The dimension of S's directions, n less the equalities' own: n without
# any. A complex equality takes one of a complex quadratic's n, and two of a
# mixed one's, whose n is in real dimensions. What a set of orthonormal
# directions there holds at most (a barrier model's memory).
function _directionCount(q::Quadratic)::Int
    held = equalityCount(q)
    return q.n - held.real - (isMixed(q) ? 2 : 1) * held.complex
end

# A quadratic's equalities in words, for its printing and for errors: their
# number, and on a mixed layout the number of each field.
function _equalitiesName(q::Quadratic)::String
    held = equalityCount(q)
    counts = isMixed(q) ? ["$count $field" for (field, count) in pairs(held)
                           if count > 0] : [string(sum(held))]
    return join(counts, " and ") *
           (sum(held) == 1 ? " equality" : " equalities")
end

# A quadratic's equality groups, in their order among its factor groups, and
# whether it has any.
_equalityGroups(q::Quadratic)::Vector =
    [group for group in something(q.lowRank, ()) if group.hard]
_hasEqualities(q::Quadratic)::Bool =
    q.lowRank !== nothing && any(group -> group.hard, q.lowRank)

# A group of element type T with the parts given, checked and copied as the
# constructor does, and the mark of `group`: what makes a group from another
# keeps what kind it is.
function _groupLike(::Type{T}, group::LowRank, U::AbstractMatrix,
                    β::AbstractVector, C::AbstractMatrix,
                    support)::LowRank{T} where {T<:Number}
    parts = _lowRankParts(T, U, β, C, support)
    return LowRank{T}(_GivenParts(), parts.U, parts.β, parts.C,
                      parts.support, group.hard)
end

"""
    liftedFactor(lowRank::LowRank)

The factor `Û = [βᴴ; U]` as a [`Lifted`](@ref), so that the factored part of
`Q̂` is `−Û C Ûᴴ`.
"""
liftedFactor(lowRank::LowRank)::Lifted =
    Lifted(conj.(lowRank.β), lowRank.U)

# -----------------------------------------------------------------------------
# Lifted (homogeneous) arrays
# -----------------------------------------------------------------------------

Base.size(F̂::Lifted)::Tuple{Int, Int} =
    (size(F̂.body, 1) + 1, size(F̂.body, 2))
Base.eltype(F̂::Lifted)::Type = promote_type(eltype(F̂.top), eltype(F̂.body))
(Base.similar(F̂::Lifted, ::Type{T})::Lifted) where {T} =
    Lifted(similar(F̂.top, T), similar(F̂.body, T))
Adapt.adapt_structure(to, F̂::Lifted)::Lifted =
    Lifted(adapt(to, F̂.top), adapt(to, F̂.body))

"""
    lift(x)
    lift(x, Y)

Homogeneous lifts: `lift(x)` is x̂ = (1, x) as a one-column
[`Lifted`](@ref), sharing memory with `x`; `lift(x, Y)` is the factor F̂ of
the moment matrix `X̂ = F̂F̂ᴴ = x̂x̂ᴴ + Σₖ ŷₖŷₖᴴ`, where the fields
`ŷₖ = (0, yₖ)` of the wall sources are the columns of `Y`, with no
homogeneous component.
"""
function lift(x::AbstractVector)::Lifted
    top = similar(x, eltype(x), 1)
    fill!(top, 1)
    return Lifted(top, reshape(x, :, 1))
end

function lift(x::AbstractVector, Y::AbstractMatrix)::Lifted
    size(Y, 1) == length(x) || throw(DimensionMismatch(
        "x has length $(length(x)) but Y has $(size(Y, 1)) rows"))
    like = _meetingArray("lift", x, Y)                   # x and Y on one device
    x, Y = _movedTo(like, x), _movedTo(like, Y)
    T = promote_type(eltype(x), eltype(Y))
    top = similar(x, T, 1 + size(Y, 2))
    fill!(top, 0)
    fill!(view(top, 1:1), 1)
    return Lifted(top, hcat(x, Y))
end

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
`Quadratic{Double64}(q)` those of a quadratic in Float64, and a narrower one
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
    # A mixed quadratic stays real, with its complex parts in Complex{T}.
    T = eltype(q) <: Complex ? complex(T) : isMixed(q) ? real(T) : T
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
# Pairing with moment matrices (the primary operation)
# -----------------------------------------------------------------------------

"""
    evaluate(q, x)

The value q(x), the pairing of `q` with the rank-one moment matrix `x̂x̂ᴴ`.
Each part is evaluated on its own, the factored part as `ζᴴCζ` with
`ζ = Uᴴx + β`, which keeps squared residuals exact.
"""
function evaluate(q::Quadratic, x::AbstractVector)::Real
    _checkRules(q, "evaluate")
    _checkLength(q, x)
    x = _matchDevice(_deviceArray(q), x, "evaluate", "x")
    value = q.c
    if q.b !== nothing
        value += 2 * real(innerProduct(q.b, x))
    end
    if q.offsets !== nothing                  # −(x − o)ᴴD(x − o), part by part
        value -= sum(part -> _sumOf(_centredEnergy, part.d, x, part.o),
                     q.offsets)
    elseif q.D !== nothing
        value -= _sumOf(_diagonalEnergy, q.D.diag, x)
    end
    q.couplings === nothing || (value -= _couplingEnergy(q, x))
    if q.lowRank !== nothing
        for group in q.lowRank
            ζ = _measure(q.layout, group, x) .+ group.β
            value -= real(innerProduct(ζ, multiply(group.C, ζ)))
        end
    end
    q.rules === nothing || (value -= _ruleEnergy(q, x))
    return value
end

"""
    pair(q, x, Y)

The trace pairing `Tr(Q̂ X̂)` with the moment matrix `X̂ = x̂x̂ᴴ + Σₖ ŷₖŷₖᴴ` of
the point `x` and the fields `yₖ = A_λ⁻¹wₖ` of the wall sources `wₖ`, the
columns of `Y`:

    c + 2 Re(bᴴx) − Tr(A X),   X = xxᴴ + Σₖ yₖyₖᴴ.

For a constraint this is the point error of the developer notes, §1, a
derivative of the penalized dual; for the objective, the Shor value P̆(X).
`pair(q, x, nothing) == evaluate(q, x)`.
"""
function pair(q::Quadratic, x::AbstractVector, Y::AbstractMatrix)::Real
    _checkRules(q, "pair")
    _checkLength(q, x)
    size(Y, 1) == q.n || throw(DimensionMismatch(
        "Y has $(size(Y, 1)) rows; expected n = $(q.n)"))
    _checkRealified(q, Y)
    like = _deviceArray(q)
    x = _matchDevice(like, x, "pair", "x")
    Y = _matchDevice(like, Y, "pair", "Y")
    value = evaluate(q, x)
    # The fields ŷₖ = (0, yₖ) see only the quadratic part.
    if q.D !== nothing
        value -= _sumOf(_diagonalEnergy, q.D.diag, Y)
    end
    q.couplings === nothing || (value -= _couplingEnergy(q, Y))
    if q.lowRank !== nothing
        for group in q.lowRank
            Z = _measure(q.layout, group, Y)     # measurements Uᴴyₖ, columns
            value -= real(innerProduct(Z, multiply(group.C, Z)))
        end
    end
    q.rules === nothing || (value -= _ruleEnergy(q, Y))
    return value
end

pair(q::Quadratic, x::AbstractVector, ::Nothing)::Real = evaluate(q, x)

"""
    constantTerm(q)
    linearTerm(q)

The constant and the linear coefficient of q as a polynomial, whatever its
storage:

    q(x) = constantTerm(q) + 2 Re(linearTerm(q)ᴴx) − xᴴAx.

The constructor may move part of `c` and `b` into the offsets of the factor
groups (completed squares, see [`Quadratic`](@ref)), so `q.c` and `q.b` are
the stored parts and these the polynomial's: `constantTerm(q)` is q(0) =
c − Σ_t o_tᴴD_t o_t − Σ_g β_gᴴC_gβ_g, with the diagonal's offsets o_t, and
`linearTerm(q)` is b + Σ_t D_t o_t − Σ_g U_gC_gβ_g, a new length-n vector on
q's device.
"""
function constantTerm(q::Quadratic)::Real
    q.lowRank === nothing && return _explicitConstant(q)
    return _explicitConstant(q) -
           sum(group -> real(innerProduct(group.β, multiply(group.C, group.β))),
               q.lowRank)
end

(linearTerm(q::Quadratic{T})::AbstractVector) where {T} =
    _stationaryRightHandSide!(similar(_prototype(q), T, q.n), q)

@doc (@doc constantTerm) linearTerm

"""
    hPair(q, F̂::Lifted)

`Tr(Q̂ F̂F̂ᴴ)` for a lifted array with any top row: the general form of
[`pair`](@ref), with `pair(q, x, Y) == hPair(q, lift(x, Y))` up to rounding.
"""
function hPair(q::Quadratic, F̂::Lifted)::Real
    _checkRules(q, "hPair")
    _checkLifted(q, F̂)
    F̂ = _matchDevice(_deviceArray(q), F̂, "hPair", "F̂")
    t, B = F̂.top, F̂.body
    value = q.c * sum(abs2.(t))
    if q.b !== nothing                            # Σⱼ 2 Re(conj(tⱼ) bᴴbodyⱼ)
        value += 2 * real(sum(t .* multiply(B', q.b)))
    end
    if q.offsets !== nothing        # −(bodyⱼ − o tⱼ)ᴴD(bodyⱼ − o tⱼ), by part
        value -= sum(part -> _sumOf(_liftedEnergy, part.d, B, part.o,
                                    transpose(t)),
                     q.offsets)
    elseif q.D !== nothing
        value -= _sumOf(_diagonalEnergy, q.D.diag, B)
    end
    q.couplings === nothing || (value -= _couplingEnergy(q, B))
    if q.lowRank !== nothing
        for group in q.lowRank
            Z = _measurements(q.layout, group, F̂)
            value -= real(innerProduct(Z, multiply(group.C, Z)))
        end
    end
    q.rules === nothing || (value -= _ruleEnergy(q, B))
    return value
end

# -----------------------------------------------------------------------------
# The homogeneous matrix–vector product
# -----------------------------------------------------------------------------

"""
    hMul!(Ĝ::Lifted, q, F̂::Lifted)
    hMul(q, F̂::Lifted)

The homogeneous matrix applied column by column, `Ĝ = Q̂ F̂`, with every part
of q (the iterative methods use [`applyA!`](@ref) instead; the Lagrangian's
Hessian builds its columns with this). With `F̂ = lift(x)`, `Ĝ.body` is half
the gradient of q at x: `b − Dx − UC(Uᴴx + β)`, with `−D_t(x − o_t)` for a
diagonal part with offsets, and `−Ξx` and `−R(ϑ)x` for couplings and rules.

`Ĝ` must not alias `F̂`. To evaluate q itself, prefer [`evaluate`](@ref):
recombining `f̂ᴴ(Q̂f̂)` reintroduces the cancellation that the factored storage
avoids. The product is formed on the quadratic's device: an `F̂` elsewhere is
copied there, `hMul` returns its result there, and a `Ĝ` elsewhere receives a
copy, each with a warning (the first time in a session).
"""
function hMul!(Ĝ::Lifted, q::Quadratic, F̂::Lifted)::Lifted
    _checkRules(q, "hMul!")
    (Base.mightalias(Ĝ.top, F̂.top) || Base.mightalias(Ĝ.body, F̂.body)) &&
        throw(ArgumentError("Ĝ must not alias F̂"))
    _checkRealified(q, F̂)
    like = _deviceArray(q)
    F̂ = _matchDevice(like, F̂, "hMul!", "F̂")
    if like !== nothing && !_sameDevice(like, Ĝ.body)  # formed there, copied
        _warnDeviceCopy(
            "hMul!",
            "Ĝ is on $(_deviceName(Ĝ.body)) but the quadratic is on " *
            "$(_deviceName(like)), so the product is formed there and " *
            "copied into Ĝ")
        product = hMul!(Lifted(_similarOnDeviceOf(like, Ĝ.top),
                               _similarOnDeviceOf(like, Ĝ.body)), q, F̂)
        Ĝ.top .= _onDeviceOf(Ĝ.top, product.top)
        Ĝ.body .= _onDeviceOf(Ĝ.body, product.body)
        return Ĝ
    end
    return _hMul!(Ĝ, q, F̂)
end

function hMul(q::Quadratic, F̂::Lifted)::Lifted
    # The product lives with the quadratic.
    F̂ = _matchDevice(_deviceArray(q), F̂, "hMul", "F̂")
    return hMul!(similar(F̂, promote_type(eltype(q), eltype(F̂))), q, F̂)
end

@doc (@doc hMul!) hMul

# -----------------------------------------------------------------------------
# The operator A (the primitive of the iterative methods)
# -----------------------------------------------------------------------------

"""
    applyA!(out, q, V)
    applyA(q, V)

The product with the quadratic part,
`out = A·V = D·V + Ξ·V + U·C·(Uᴴ·V) + R(ϑ)·V`, for a vector or a matrix `V`,
column by column. The iterative methods touch A only through this function;
the factored part is applied as two thin products, never as the dense UCUᴴ,
and each rule part through its own products. `out` must not alias `V`. The
product is formed on the quadratic's device, as for [`hMul!`](@ref).
"""
function applyA!(out::AbstractVecOrMat, q::Quadratic,
                 V::AbstractVecOrMat)::AbstractVecOrMat
    _checkRules(q, "applyA!")
    size(V, 1) == q.n || throw(DimensionMismatch(
        "V has $(size(V, 1)) rows; expected n = $(q.n)"))
    size(out) == size(V) || throw(DimensionMismatch(
        "out has size $(size(out)); V has size $(size(V))"))
    Base.mightalias(out, V) && throw(ArgumentError("out must not alias V"))
    _checkRealified(q, V)
    like = _deviceArray(q)
    V = _matchDevice(like, V, "applyA!", "V")
    if like !== nothing && !_sameDevice(like, out)     # formed there, copied
        _warnDeviceCopy(
            "applyA!",
            "out is on $(_deviceName(out)) but the quadratic is on " *
            "$(_deviceName(like)), so the product is formed there and " *
            "copied into out")
        out .= _onDeviceOf(out,
                           applyA!(_similarOnDeviceOf(like, out), q, V))
        return out
    end
    _applyStored!(out, q, V)
    q.rules === nothing || _applyRules!(out, q, V)
    return out
end

function applyA(q::Quadratic, V::AbstractVecOrMat)::AbstractVecOrMat
    # The product lives with the quadratic.
    V = _matchDevice(_deviceArray(q), V, "applyA", "V")
    return applyA!(similar(V, promote_type(eltype(q), eltype(V))), q, V)
end

@doc (@doc applyA!) applyA

"""
    normBound(q)

An upper bound on the spectral norm of A from its structure,
`‖D + Ξ‖ + ‖U|C|Uᴴ‖`, plus the rule parts' bounds: the pointwise part by
row sums, maxᵢ (|dᵢ| + Σ |ξ| over the couplings at i), which is max|dᵢ|
without couplings; the factor groups by ‖U|C|Uᴴ‖ = λ_max(S UᴴU Sᴴ), with U
the stacked columns and S the block-diagonal |C_g|^½, from the Gram matrix
UᴴU and the cores on the host (equal to ‖UCUᴴ‖ for definite cores; a core
with eigenvalues of both signs is taken on its columns scaled to unit norm,
so that the bound is the same however a group's columns are scaled against
its core); and for
each rule part [`ruleNormBound`](@ref), plus max|ξ|·‖Lⱼ‖ for each coupling
on its port j. The solvers use it as the scale ‖A‖ of their tolerances and
residuals.

Where the block plan splits q into chunks ([`blockPlan`](@ref)), the factor
groups' term is the plan's, as the direct methods take it there: the
largest chunk's ‖U|C|Uᴴ‖ plus the border groups', from Gram matrices of
the chunks' columns alone. It equals the whole's up to rounding without a
border, since groups in different chunks share no block, and is at most
twice it with one; a quadratic the plan keeps whole, small ones among
them, has the whole's.
"""
normBound(q::Quadratic)::Real =
    isMixed(q) ? normBound(_realification(q)) :
                 _normBound(q, _pointwiseNorm(q))

# normBound(q) from the bound on its pointwise part, `_pointwiseNorm(q)`, for
# the callers that need that bound too; and from its rule terms' norms
# (`_ruleNorms(q)`) for those that need these as well: for a rule that gives
# no bounds each is an estimate from fifteen Lanczos steps, to form once.
# `norms`, each rule term's norms that no parameter changes (`_RuleNorms`),
# spare those products to a caller that holds them (a Lagrangian,
# `_keptNormBound`; `_rulesNormBound`). `plan`, a caller's block plan of q
# (`_factoredNorm`), or nothing for q's own.
function _normBound(q::Quadratic{T}, pointwiseNorm::Real,
                    ruleNorms = nothing; norms = nothing,
                    plan::Union{Nothing, BlockPlan} = nothing
                    )::real(T) where {T}
    _checkRules(q, "normBound")
    bound = pointwiseNorm + _factoredNorm(q, plan)
    q.rules === nothing && return bound
    return bound + _rulesNormBound(q, ruleNorms; norms)
end

"""
    spectrumBounds(q)

Bounds (lower, upper) on the spectrum of A from its structure,
lower·I ⪯ A ⪯ upper·I: the pointwise part by the Gershgorin intervals of
its rows, minᵢ (dᵢ − Σ |ξ|) and maxᵢ (dᵢ + Σ |ξ|) over the couplings at i;
the factored part by its extreme eigenvalues with zero between them, from
the eigendecompositions on the host of the stacked U's Gram matrix balanced
by the cores and of the cores' signs in its basis, widened by their
rounding, 8·max(r, min(r², 16))·ε‖U|C|Uᴴ‖ for r columns; and the rule parts
by their bounds, as in [`normBound`](@ref), on both sides (for a rule that
gives no norm bound they are an estimate's, as there, and bound nothing).

They are sharper than ∓`normBound(q)`, which adds each group's |C_g| on its
directions, where the cores' signs cancel or the spectrum is far from
symmetric about zero; where the parts are semidefinite `normBound(q)` is
the norm itself, and they can exceed it by their widening. For the change
of an operator, such as a Lagrangian's `directionQuadratic!`, `-lower`
bounds its largest decrease and `upper` its largest increase (developer
notes §7, "The carried split").
"""
function spectrumBounds(q::Quadratic{T})::Tuple{real(T), real(T)} where {T}
    _checkRules(q, "spectrumBounds")
    isMixed(q) && return spectrumBounds(_realification(q))
    lower, upper = _pointwiseBounds(q)
    factorLower, factorUpper = _factorBounds(q)
    rules = q.rules === nothing ? zero(real(T)) : _rulesNormBound(q)
    return lower + factorLower - rules, upper + factorUpper + rules
end

"""
    hasNormBound(q)

Whether [`normBound`](@ref) and [`spectrumBounds`](@ref) bound A: true
without rule parts, and with them when every rule gives its bounds
([`operatorNormBound`](@ref), [`portNormBound`](@ref) for each of its
ports, or a [`ruleNormBound`](@ref) of its own). The norm of a rule that
gives none is estimated from products, and the two are then scales: what
must hold as a bound, such as the change a carried certificate allows for
([`CarriedSplit`](@ref)), cannot be taken from them.
"""
hasNormBound(q::Quadratic)::Bool = q.rules === nothing || _rulesBounded(q)

# Gershgorin bounds of the pointwise part D + Ξ: the least of dᵢ − Σ |ξ| and
# the most of dᵢ + Σ |ξ| over the rows, the sums over the couplings at i
# (those on a rule's port count with the rule); zeros for no rows.
function _pointwiseBounds(q::Quadratic{T})::Tuple{real(T), real(T)} where {T}
    RealT = real(T)
    (q.n == 0 || (q.D === nothing && q.couplings === nothing)) &&
        return zero(RealT), zero(RealT)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) :
        real.(q.D.diag)
    q.couplings === nothing && return RealT(minimum(d)), RealT(maximum(d))
    radii = _couplingRadii(q)
    return RealT(minimum(d .- radii)), RealT(maximum(d .+ radii))
end

# Σⱼ|Ξᵢⱼ| for every row i, over the couplings not on a rule's port (those
# count with the rule): the Gershgorin radii of the pointwise part.
function _couplingRadii(q::Quadratic{T})::AbstractVector{real(T)} where {T}
    radii = _zerosLike(_prototype(q), real(T), q.n)
    for x in something(q.couplings, ())
        _isPlain(x) || continue
        view(radii, x.globalRows) .+= abs.(x.ξ)
        view(radii, x.globalCols) .+= abs.(x.ξ)
    end
    return radii
end

# The extreme eigenvalues of the factored part Σ_g U_gC_gU_gᴴ = (USᴴ)J(USᴴ)ᴴ,
# with zero between them: those of K = XᴴJX for the balanced Gram matrix
# S UᴴU Sᴴ = XXᴴ (`_balancedGram`; X = WΛ^{1/2} from its eigendecomposition
# on the host), which has the part's nonzero eigenvalues, widened by the
# rounding of the two decompositions, of order rε‖U|C|Uᴴ‖ (‖J‖ ≤ 1; the
# unbalanced Gram matrix's took rε‖C‖₂‖U‖₂² until 2026-12-12, developer
# notes §2, "The norm bound"), and for a few columns more than that: up to
# 86ε with LAPACK and 40ε with faer at any r from 3 to 8, 23ε at two. Zeros
# when the part is absent, and the whole line for a core that is not finite.
function _factorBounds(q::Quadratic{T})::Tuple{real(T), real(T)} where {T}
    RealT = real(T)
    (q.lowRank === nothing || _rank(q.lowRank) == 0) &&
        return zero(RealT), zero(RealT)
    balanced = _balancedGram(q.lowRank, _stackedGram(q.layout, q.lowRank))
    balanced === nothing && return RealT(-Inf), RealT(Inf)
    M, signs = balanced
    Λ, W = hermitianEigen(M)
    Λ = max.(Λ, zero(RealT))
    X = W .* transpose(sqrt.(Λ))
    K = zeros(eltype(X), size(X, 2), size(X, 2))
    for (J, columns) in zip(signs, _groupColumns(q.lowRank))
        isempty(columns) && continue
        K .+= X[columns, :]' * J * X[columns, :]
    end
    δ = hermitianEigen((K + K') / 2)[1]
    r = length(Λ)
    rounding = 8 * max(r, min(r^2, 16)) * eps(RealT) * RealT(last(Λ))
    return min(RealT(first(δ)), zero(RealT)) - rounding,
           max(RealT(last(δ)), zero(RealT)) + rounding
end

# -----------------------------------------------------------------------------
# Trace inner product
# -----------------------------------------------------------------------------

"""
    traceInner(q1, q2)

The trace inner product `Tr(Q̂₁Q̂₂)` of the homogeneous matrices, for
quadratics on the same layout. With `Q̂ = H − ÛCÛᴴ`, `H = [c bᴴ; b −D − Ξ]`:

- `Tr(H₁H₂) = c₁c₂ + 2 Re(b₁ᴴb₂) + Tr(D₁D₂) + 2 Re Σ conj(ξ¹)ξ²`, in closed
  form, the last sum over the coupled entries present in both (matched on the
  host; Ξ has no diagonal, so Tr(DΞ) = 0);
- a term with a factored side reduces to pairings, `Tr(Q̂ ÛCÛᴴ) = Tr(C ÛᴴQ̂Û)`,
  one factor group at a time, through the product [`hMul!`](@ref) with its
  lifted factor on every block (zero outside the group's support).

Unlike the pairing with a moment matrix, it depends on the coordinates: a
change of variables `x̂ = Tẑ` preserves it only for unitary `T` (developer
notes §2). A quadratic with rule parts throws [`RuleUnsupportedError`](@ref):
the products would need entries of the rules' operators, which a rule does
not provide, and the inner product is not estimated.
"""
function traceInner(q1::Quadratic, q2::Quadratic)::Real
    _checkRules(q1, "traceInner")
    _checkRules(q2, "traceInner")
    (q1.rules === nothing && q2.rules === nothing) || throw(
        RuleUnsupportedError("traceInner",
            "the trace inner product of a quadratic with rule parts needs " *
            "entries of the rules' operators, which rules do not provide"))
    # Mixed quadratics: that of their homogeneous matrices on the rows, for
    # two of the same fields (a pure complex quadratic pairs with a mixed one
    # as realified(q)).
    if isMixed(q1) || isMixed(q2)
        (isMixed(q1) && isMixed(q2) && q1.layout == q2.layout) ||
            throw(DimensionMismatch(
                "the quadratics have the layouts $(_fieldLayout(q1)) and " *
                "$(_fieldLayout(q2)); the trace inner product of a mixed " *
                "quadratic is with one of the same blocks and fields (a " *
                "pure complex one as realified(q))"))
        return traceInner(_realification(q1), _realification(q2))
    end
    q1.n == q2.n || throw(DimensionMismatch(
        "the quadratics have dimensions $(q1.n) and $(q2.n)"))
    q1.layout == q2.layout || throw(DimensionMismatch(
        "the quadratics have block sizes $(q1.layout.sizes) and " *
        "$(q2.layout.sizes)"))
    q2 = _matchDevice(_deviceArray(q1), q2, "traceInner", "q2", "q1")
    # Tr(H₁H₂), with the offsets in the border.
    value = _explicitConstant(q1) * _explicitConstant(q2)
    b1, b2 = _explicitLinear(q1), _explicitLinear(q2)
    if b1 !== nothing && b2 !== nothing
        value += 2 * real(innerProduct(b1, b2))
    end
    if q1.D !== nothing && q2.D !== nothing
        value += sum(q1.D.diag .* q2.D.diag)
    end
    # Tr(Ξ₁Ξ₂) over the entries present in both.
    if q1.couplings !== nothing && q2.couplings !== nothing
        onBlocks = Dict{Tuple{Int, Int}, Vector{Int}}()   # q2's, by blocks
        for (j, x2) in enumerate(q2.couplings)
            push!(get!(onBlocks, (x2.k, x2.l), Int[]), j)
        end
        for x1 in q1.couplings, j in get(onBlocks, (x1.k, x1.l), ())
            x2 = q2.couplings[j]
            i1, i2 = _matchingPairs(x1, x2)
            isempty(i1) && continue
            value += 2 * real(sum(conj.(x1.ξ[_onDeviceOf(x1.ξ, i1)]) .*
                                  x2.ξ[_onDeviceOf(x2.ξ, i2)]))
        end
    end
    if q1.lowRank !== nothing          # Tr(L₁H₂) = −Σ_g Tr(C_g Û_gᴴH₂Û_g)
        explicit = _explicitPart(q2)
        for group in q1.lowRank
            G = _gram(explicit, _flatFactor(q1.layout, group))
            value -= real(_traceProduct(group.C, G))
        end
    end
    if q2.lowRank !== nothing          # Tr(Q̂₁L₂) = −Σ_h Tr(C_h Û_hᴴQ̂₁Û_h)
        for group in q2.lowRank
            G = _gram(q1, _flatFactor(q2.layout, group))
            value -= real(_traceProduct(group.C, G))
        end
    end
    return value
end

"""
    homogeneousMatrix(q)

The dense (n+1) × (n+1) matrix `Q̂`, on the quadratic's device. For tests and
small examples only: forming it expands the factored part, which loses the
precision that the factored storage keeps.
"""
function homogeneousMatrix(q::Quadratic{T})::AbstractMatrix{T} where {T}
    _checkRules(q, "homogeneousMatrix")
    isMixed(q) && return homogeneousMatrix(_realification(q))   # on the rows
    n = q.n
    Q = similar(_prototype(q), T, n + 1, n + 1)
    fill!(Q, 0)
    # The explicit part expanded: c − Σ_t o_tᴴD_t o_t, and b + Σ_t D_t o_t in
    # the border.
    fill!(view(Q, 1:1, 1:1), _explicitConstant(q))
    if q.b !== nothing || q.offsets !== nothing
        border = _explicitLinear!(view(Q, 2:n+1, 1), q)
        view(Q, 1, 2:n+1) .= conj.(border)
    end
    if q.D !== nothing
        view(Q, (n+3):(n+2):(n+1)^2) .-= q.D.diag      # entries (i+1, i+1)
    end
    if q.couplings !== nothing           # entries (r+1, c+1) and (c+1, r+1)
        for x in q.couplings
            _isPlain(x) || continue          # on a rule's port: with the rule
            view(Q, 1 .+ x.globalRows .+ (n + 1) .* x.globalCols) .-= x.ξ
            view(Q, 1 .+ x.globalCols .+ (n + 1) .* x.globalRows) .-=
                conj.(x.ξ)
        end
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            rows = size(group.U, 1)
            Û = similar(group.U, T, rows + 1, _rank(group))
            view(Û, 1, :) .= conj.(group.β)
            view(Û, 2:rows+1, :) .= group.U
            M = multiply(multiply(Û, group.C), Û')
            if rows == n                  # every block: the whole matrix
                Q .-= M
            else                          # the top row and the support's rows
                indices = vcat(1, 1 .+ _globalRows(q.layout, group.support))
                view(Q, indices, indices) .-= M
            end
        end
    end
    q.rules === nothing || _subtractDenseRules!(Q, q)
    return Q
end

# =============================================================================
# Helpers
# =============================================================================

# -----------------------------------------------------------------------------
# Small helpers (all GPU safe)
# -----------------------------------------------------------------------------

# Tr(AB) for square matrices of matching size.
_traceProduct(A, B)::Number = sum(transpose(A) .* B)

# The summands of the pairings: the diagonal's dᵢ|xᵢ|², centred
# dᵢ|xᵢ − oᵢ|², and on a lifted array's body dᵢ|bᵢⱼ − oᵢtⱼ|²; a coupling's
# conj(f[r]) ξ f[c].
_diagonalEnergy(d::Real, x::Number)::Real = d * abs2(x)
_centredEnergy(d::Real, x::Number, o::Number)::Real = d * abs2(x - o)
_liftedEnergy(d::Real, b::Number, o::Number, t::Number)::Real =
    d * abs2(b - o * t)
_couplingTerm(a::Number, ξ::Number, b::Number)::Number = conj(a) * ξ * b

# |U|ᴴ|x| for a factor group, on the host: column by column over the rows the
# group shares with x, by lazy sums that form neither |U| nor |x| (the scale
# of the rounding of the measurement Uᴴx, for `_evaluationScale`).
function _absMeasure(layout::BlockLayout, group,
                     x::AbstractVector)::Vector{<:Real}
    U = group.U
    RealT = real(promote_type(eltype(U), eltype(x)))
    z = zeros(RealT, size(U, 2))
    for (rowsU, rowsX) in _sharedRuns(layout, group.support,
                                      _allBlocks(layout)), j in axes(U, 2)
        z[j] += RealT(_sumOf(_absTerm, view(U, rowsU, j),
                             _rowView(x, rowsX)))
    end
    return z
end

# An upper bound on ‖linearTerm(q)‖ = ‖b + Σ_t D_t o_t − Σ_g U_gC_gβ_g‖ that
# forms no vector of length n, by the triangle inequality: ‖b‖ +
# Σ_t ‖d_t ∘ o_t‖ + Σ_g ‖U_g‖_F‖C_gβ_g‖ (for the gradient's error bound in
# the certificates, src/qcqp/evalSlots.jl).
function _linearTermBound(q::Quadratic)::Real
    RealT = real(eltype(q))
    bound = q.b === nothing ? zero(RealT) : RealT(norm(q.b))
    q.offsets === nothing ||
        (bound += sum(part -> sqrt(RealT(_sumOf(_productSquare, part.d,
                                                part.o))), q.offsets))
    q.lowRank === nothing ||
        (bound += sum(group -> RealT(norm(group.U)) *
                               RealT(norm(multiply(group.C, group.β))),
                      q.lowRank))
    return bound
end
_productSquare(d::Real, o::Number)::Real = abs2(d * o)

# Their magnitudes, the summands of `_evaluationScale`.
_absDiagonalEnergy(d::Real, x::Number)::Real = abs(d) * abs2(x)
_absCentredEnergy(d::Real, x::Number, o::Number)::Real = abs(d) * abs2(x - o)
_absCouplingTerm(a::Number, ξ::Number, b::Number)::Real =
    abs(a) * abs(ξ) * abs(b)

# The scale of evaluate(q, x): the sum of the magnitudes of the terms it
# adds, |c| + 2Σ|bᵢ||xᵢ| + Σ|dᵢ||xᵢ − oᵢ|² + 2Σ|ξ||x_r||x_c| over the
# couplings, for each factor group 2zᵀ|Cζ| + |ζ|ᵀ|C||ζ| with ζ = Uᴴx + β and
# z = |U|ᴴ|x| + |β| (the scale of ζ's rounding), and ‖R‖Σ‖x_b‖² for the rule
# parts, with ‖R‖ their norm bound (`rulesBound`, by default
# `_rulesNormBound(q)`). To first order evaluate's rounding is a small
# multiple of ε times it, and so is the effect on q(x) of rounding the parts
# themselves (developer notes §1, "Rounding and residuals").
function _evaluationScale(q::Quadratic{T}, x::AbstractVector,
                          rulesBound = nothing)::real(T) where {T}
    # A mixed quadratic's terms read on its realification, whose magnitudes
    # bound those of its own (|Re z| + |Im z| ≥ |z|).
    isMixed(q) && return _evaluationScale(_realification(q), x, rulesBound)
    RealT = real(T)
    scale = RealT(abs(q.c))
    q.b === nothing || (scale += 2 * RealT(_sumOf(_absTerm, q.b, x)))
    if q.offsets !== nothing
        scale += sum(part -> RealT(_sumOf(_absCentredEnergy, part.d, x,
                                          part.o)), q.offsets)
    elseif q.D !== nothing
        scale += RealT(_sumOf(_absDiagonalEnergy, q.D.diag, x))
    end
    if q.couplings !== nothing
        for (ξ, rows, cols) in _couplingsOn(q)
            scale += 2 * RealT(_sumOf(_absCouplingTerm, _rowView(x, rows), ξ,
                                      _rowView(x, cols)))
        end
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            ζ = _measure(q.layout, group, x) .+ group.β
            # On the host: r numbers each.
            z = _absMeasure(q.layout, group, x) .+ abs.(Array(group.β))
            scale += 2 * RealT(sum(z .* abs.(Array(multiply(group.C, ζ))))) +
                     RealT(_sumOf(_absTerm, ζ,
                                  multiply(abs.(group.C), abs.(ζ))))
        end
    end
    if q.rules !== nothing
        squares = sum(term -> RealT(sum(abs2, _ruleRows(x, _termRows(
                          q.layout, term)))), q.rules)
        scale += (rulesBound === nothing ? _rulesNormBound(q) : rulesBound) *
                 squares
    end
    return scale
end

# -----------------------------------------------------------------------------
# Construction: parts, element types, factor groups and couplings
# -----------------------------------------------------------------------------

# The parts of a new quadratic (`Quadratic{T}(n; …)`, src/types.jl), checked
# against each other and copied as T, on one device: that of the parts, or a
# GPU when some are there and others on the host (with a warning).
# `planned` is a quadratic that holds these couplings already, the same
# objects on the same layout (`_withCouplingsOf`): the couplings' structure
# is then its own with closures for the new groups (`_regrouped`,
# src/pointwise.jl), and not planned again.
function _quadraticParts(::Type{T}, n::Integer, b, D, lowRank, blockSizes,
                         couplings, labels, rules = nothing,
                         planned::Union{Nothing, Quadratic} = nothing
                         )::NamedTuple where {T}
    RealT = real(T)
    n >= 0 || throw(ArgumentError("the dimension n must be nonnegative"))
    layout = BlockLayout(blockSizes === nothing ? _defaultSizes(n) :
                                                  blockSizes)
    _dimension(layout) == n || throw(DimensionMismatch(
        "the block sizes $(layout.sizes) sum to $(_dimension(layout)); " *
        "expected n = $n"))
    labels = _checkLabels(labels, blockCount(layout))
    # Where the parts meet.
    like = _meetingArray("Quadratic", b, D, lowRank, couplings, rules)
    if b !== nothing
        length(b) == n || throw(DimensionMismatch(
            "b has length $(length(b)); expected n = $n"))
        b = _copyAs(T, b, like)
    end
    offsets = nothing
    # No parts, as no factor groups or couplings, is no diagonal.
    D isa AbstractVector{<:OffsetDiagonal} && isempty(D) && (D = nothing)
    if D isa OffsetDiagonal || D isa AbstractVector{<:OffsetDiagonal}
        D, offsets = _diagonalParts(T, layout,
                                    D isa OffsetDiagonal ? [D] : collect(D),
                                    like)
    elseif D !== nothing
        d = D isa Diagonal ? D.diag : D
        d isa AbstractVector || throw(ArgumentError(
            "D must be the vector of the diagonal entries, a Diagonal, or " *
            "OffsetDiagonals; got a $(typeof(D))"))
        length(d) == n || throw(DimensionMismatch(
            "D has $(length(d)) diagonal entries; expected n = $n"))
        all(isreal, d) || throw(ArgumentError(
            "D must be real (the form is Hermitian)"))
        D = Diagonal(_copyAs(RealT, real.(d), like))
    end
    lowRank = _resolveGroups(T, layout, lowRank, like)
    shared = planned !== nothing && couplings !== nothing &&
             couplings === planned.couplings && rules === nothing &&
             planned.pointwise isa PointwiseStructure &&
             layout.sizes == planned.layout.sizes && !isMixed(layout)
    couplings = _resolveCouplings(T, layout, couplings, like)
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

# The structures of a new quadratic's parts (checked, of its types, on the
# device of `like`): the ports checked, the block of each rule labelled
# :rule in `labels` (which this writes), and the pointwise and rule
# structures; the package's pointwise structure leaves the couplings that
# touch rule blocks out.
function _quadraticStructures(layout::BlockLayout, labels::Matrix{Symbol},
                              lowRank, couplings, rules, like)::NamedTuple
    _checkPorts(layout, couplings, rules)
    # A mixed quadratic's: its realification's (src/mixed.jl), and the rule
    # structure of its coordinates, which its own products read.
    if isMixed(layout)
        rules === nothing ||
            foreach(term -> (labels[term.blocks, term.blocks] .= :rule),
                    rules)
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
    foreach(term -> (labels[term.blocks, term.blocks] .= :rule), rules)
    ruleStructure = _ruleStructure(layout, couplings, rules,
                                   like === nothing ? Int[] : like)
    return (; pointwise = _packagePointwise(layout, couplings, lowRank,
                                            ruleStructure),
            ruleStructure)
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
# products in its type.
function _explicitLinear!(b::AbstractVector{S}, q::Quadratic
                          )::AbstractVector where {S}
    q.b === nothing ? fill!(b, 0) : (b .= q.b)
    foreach(part -> (b .+= part.d .* S.(part.o)), something(q.offsets, ()))
    return b
end

# The parts of a new factored part (`LowRank{T}(U, β, C; support)`,
# src/types.jl), checked and copied as T, on one device: that of the parts,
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

# The parts of a lifted array (`Lifted(top, body)`, src/types.jl), checked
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
# checked against the layout, each group converted to T (a copy, on the
# device of `like`), groups without columns dropped, and groups with equal
# supports merged, the equality groups among themselves. Returns nothing or
# a vector of LowRank{T}.
function _resolveGroups(::Type{T}, layout::BlockLayout, lowRank,
                        like = nothing
                        )::Union{Nothing, Vector{<:LowRank{T}}} where {T}
    lowRank === nothing && return nothing
    _eltype(lowRank, LowRank, "lowRank")           # checks the argument
    terms = lowRank isa LowRank ? [lowRank] : lowRank
    K = blockCount(layout)
    groups = map(terms) do group
        support = group.support === nothing ? collect(1:K) : group.support
        isempty(support) || last(support) <= K || throw(ArgumentError(
            "a factor group has the support $support, but there are only " *
            "$K blocks"))
        rows = _supportSize(layout, support)
        size(group.U, 1) == rows || throw(DimensionMismatch(
            "a factor group on blocks $support has $(size(group.U, 1)) " *
            "rows; expected $rows (the sizes of its blocks, " *
            "$(layout.sizes[support]))"))
        _groupLike(T, group, _movedTo(like, group.U), _movedTo(like, group.β),
                   _movedTo(like, group.C), support)
    end
    filter!(group -> _rank(group) > 0, groups)
    isempty(groups) && return nothing
    kinds = unique((group.support, group.hard) for group in groups)
    length(kinds) == length(groups) && return groups
    return [_concatenateGroups(filter(group -> (group.support, group.hard) ==
                                               kind, groups))
            for kind in kinds]
end

# A coupling with its values on the device of `like`: itself when they are
# there already (placement recomputes the global indices from the values).
_couplingOnDeviceOf(like, x::PointwiseCoupling)::PointwiseCoupling =
    (like === nothing || _sameDevice(like, x.ξ)) ? x :
    _coupling(x.k, x.l, x.rows, x.cols, _movedTo(like, x.ξ), nothing, nothing,
              x.ports)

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
# Outer products
# -----------------------------------------------------------------------------

# The factored part of Σₖ αₖ Re[conj(uₖᴴx + βᵤ)(vₖᴴx + βᵥ)]
# (`LowRank(pairs; …)`), of element type T, or promoted from the sides and
# weights when T is nothing. Distinct sides become the columns of U, each pair
# adds to two entries of C, and U is filled on the device where the sides
# meet.
function _outerProducts(T::Union{Nothing, Type}, pairs::AbstractVector,
                        weights, blockSizes)::LowRank
    isempty(pairs) && throw(ArgumentError("need at least one pair"))
    # The weights, on the host (read one by one).
    αs = weights === nothing ? ones(Int, length(pairs)) : collect(weights)
    length(αs) == length(pairs) || throw(DimensionMismatch(
        "$(length(pairs)) pairs but $(length(αs)) weights"))
    all(isreal, αs) || throw(ArgumentError(
        "the weights must be real (the form is Hermitian)"))

    columns = _AffineForm[]          # the distinct sides: the columns of U
    entries = Tuple{Int, Int, Real}[] # what each pair adds to C
    for (pair, α) in zip(pairs, αs)
        (pair isa Tuple && length(pair) == 2) || throw(ArgumentError(
            "each pair must be a tuple (u, v) of two sides; got " *
            "$(typeof(pair))"))
        i = _columnIndex!(columns, _affineForm(pair[1]))
        j = _columnIndex!(columns, _affineForm(pair[2]))
        push!(entries, (i, j, real(α)))
    end

    blocks = [column[1] for column in columns]
    vectors = [column[2] for column in columns]
    T = something(T, float(promote_type(map(eltype, vectors)...,
                                        map(typeof ∘ last, columns)...,
                                        eltype(αs))))
    r = length(columns)
    support, rowsOf, rows = _outerProductRows(blocks, vectors, blockSizes)
    like = _meetingArray("LowRank", vectors...)   # where the sides meet
    U = similar(like, T, rows, r)
    support === nothing || fill!(U, 0)
    for (j, (block, u)) in enumerate(zip(blocks, vectors))
        view(U, rowsOf(block), j) .= _movedTo(like, u)
    end
    CHost = zeros(T, r, r)           # small: built on the host, then copied
    for (i, j, α) in entries
        if i == j
            CHost[i, i] += α
        else
            CHost[i, j] += α / 2
            CHost[j, i] += α / 2
        end
    end
    β = _onDeviceOf(U, T[last(column) for column in columns])
    return LowRank{T}(U, β, _onDeviceOf(U, CHost); support)
end

# The support of an outer-product factored part, the rows of U that each
# side's vector fills (`rowsOf(block)`, with block === nothing for a full
# vector), and the number of rows of U.
function _outerProductRows(blocks, vectors, blockSizes)::Tuple
    if all(isnothing, blocks)                # full vectors only: every block
        n = length(first(vectors))
        all(length(u) == n for u in vectors) || throw(DimensionMismatch(
            "all vectors must have the same length"))
        blockSizes === nothing || sum(blockSizes; init = 0) == n ||
            throw(DimensionMismatch(
                "the vectors have length $n, but the block sizes " *
                "$(collect(blockSizes)) sum to $(sum(blockSizes))"))
        return nothing, block -> Colon(), n
    end
    # The size of every block named by a side, read off its vectors.
    sizes = Dict{Int, Int}()
    for (block, u) in zip(blocks, vectors)
        block === nothing && continue
        size = get!(sizes, block, length(u))
        size == length(u) || throw(DimensionMismatch(
            "the vectors on block $block have different lengths, $size and " *
            "$(length(u))"))
    end
    if blockSizes !== nothing
        layout = BlockLayout(blockSizes)
        for (block, size) in sizes
            block <= blockCount(layout) || throw(ArgumentError(
                "a side is on block $block, but there are " *
                "$(blockCount(layout)) blocks"))
            layout.sizes[block] == size || throw(DimensionMismatch(
                "block $block has size $(layout.sizes[block]), but a vector " *
                "on it has length $size"))
        end
    end
    if any(isnothing, blocks)                # full vectors too: every block
        blockSizes === nothing && throw(ArgumentError(
            "full vectors and block sides (k => u) are mixed; pass " *
            "blockSizes to split the full vectors"))
        support = collect(1:blockCount(layout))
        sizeOf = layout.sizes
        n = _dimension(layout)
        all(length(u) == n for (block, u) in zip(blocks, vectors)
            if block === nothing) || throw(DimensionMismatch(
            "the full vectors must have length n = $n"))
    else
        support = sort(collect(keys(sizes)))
        sizeOf = sizes
    end
    # Block k of the support fills rows start[k]+1 : start[k]+nₖ of U.
    start, rows = _stackingStarts(sizeOf, support)
    rowsOf(block)::Union{Colon, UnitRange{Int}} =
        block === nothing ? Colon() :
                            (start[block]+1:start[block]+sizeOf[block])
    return support, rowsOf, rows
end

_affineForm(side::AbstractVector)::_AffineForm = (nothing, side, 0)
_affineForm(side::Tuple{AbstractVector, Number})::_AffineForm =
    (nothing, side[1], side[2])
_affineForm(side::Pair{<:Integer, <:AbstractVector})::_AffineForm =
    (Int(side.first), side.second, 0)
_affineForm(side::Tuple{Pair{<:Integer, <:AbstractVector}, Number}
            )::_AffineForm =
    (Int(side[1].first), side[1].second, side[2])
_affineForm(side)::_AffineForm = throw(ArgumentError(
    "each side of a pair must be a vector u, a tuple (u, β), k => u or " *
    "(k => u, β); got $(typeof(side))"))

function _columnIndex!(columns, (block, u, β))::Int
    block === nothing || block >= 1 || throw(ArgumentError(
        "blocks are numbered from 1; got $block"))
    for (j, (other, w, γ)) in enumerate(columns)
        (other == block && w === u && γ == β) && return j
    end
    push!(columns, (block, u, β))
    return length(columns)
end

# -----------------------------------------------------------------------------
# Checks, completed squares and prototypes
# -----------------------------------------------------------------------------

# Every operation starts here: a quadratic with a block labelled :rule but no
# rule term for it (an undefined rule, or a label between two blocks, where no
# rule can live) cannot be evaluated. Constructors, accessors, `copy`, `adapt`
# and `show` do not call it. The block is found at construction: the labels
# and the rule terms are fixed then, and the K² labels are not read again.
function _checkRules(q::Quadratic, operation::String)::Nothing
    rule = q.undefinedRule
    rule === nothing || throw(RuleUndefinedError(rule[1], rule[2], operation))
    return nothing
end

# The first block (k, l), k ≤ l, labelled :rule without a rule term (the
# terms `rules`, or nothing), or nothing: a term defines its blocks' pairs,
# off the diagonal those of a rule over variable fields.
function _firstUndefinedRule(labels::AbstractMatrix{Symbol},
                             rules)::Union{Nothing, Tuple{Int, Int}}
    defined = Set{Tuple{Int, Int}}((k, l) for term in something(rules, ())
                                   for k in term.blocks for l in term.blocks)
    for k in axes(labels, 1), l in k:size(labels, 2)
        labels[k, l] === :rule && !((k, l) in defined) && return (k, l)
    end
    return nothing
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

# An array of the quadratic's, which says where it lives, or nothing when it
# holds none (it then works with arrays on any device): a rule parameter's
# only when it declares its arrays (parameterArrays).
function _deviceArray(q::Quadratic)::Union{Nothing, AbstractArray}
    q.b !== nothing && return q.b
    q.D !== nothing && return q.D.diag
    q.lowRank !== nothing && return first(q.lowRank).U
    q.couplings !== nothing && return first(q.couplings).ξ
    for term in something(q.rules, ())
        array = _parameterArray(term.ϑ)
        array === nothing || return array
    end
    return nothing
end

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

# -----------------------------------------------------------------------------
# Factor groups: products by block
# -----------------------------------------------------------------------------
#
# Group g stores U_g on the rows of its support only. Every product with it
# runs over the rows it shares with the other operand, the flat x (every
# block) or another group (`_crossGram`): one product per run of shared
# blocks (`_sharedRuns`). A group on every block against the flat x is a
# single product with the whole arrays, which is the code of a quadratic
# with one block, rounding included.

# How many rows of a group one product of its measurement takes on the host
# (`_measure`). A backend's inner product keeps a few partial sums over all
# of its rows, whose roundings grow with their length, and a measurement that
# an offset cancels is needed to its last places: in pieces of this length,
# their sums added in pairs, it is right to them however many the rows
# (developer notes §6, "A measurement in pieces").
const _MEASURED_ROWS = 4096

# U_gᴴX: the measurements of the columns of X (a vector or a matrix over the
# flat x), r × m, or r for a vector. On the host a group of more than
# `_MEASURED_ROWS` rows is measured in pieces of that many, whose sums are
# added in pairs (`_measuredPieces`, `_addedInPairs`); a shorter one, and on
# a device any, whose reductions sum in short runs of their own, by one
# product a run of shared blocks.
function _measure(layout::BlockLayout, group,
                  X::AbstractVecOrMat)::AbstractVecOrMat
    # A complex group of a mixed quadratic, on coordinates (src/mixed.jl).
    _onCoordinates(layout, group) &&
        return _measureCoordinates(layout, group, X)
    U = group.U
    runs = _sharedRuns(layout, group.support, _allBlocks(layout))
    pieces = _measuredPieces(U, runs)
    length(pieces) > 1 &&
        return _addedInPairs(piece -> _measuredRuns(U, X, piece), pieces)
    _coversAll(runs, axes(U, 1), axes(X, 1)) && return multiply(U', X)
    return _measuredRuns(U, X, runs)
end

# Σ U[rows, :]ᴴX[rows′] over the runs (rows of U, rows′ of X), summed run
# after run into one array: r × m, or r for a vector X.
function _measuredRuns(U::AbstractMatrix, X::AbstractVecOrMat,
                       runs::_RangePairs)::AbstractVecOrMat
    T = promote_type(eltype(U), eltype(X))
    Z = fill!(X isa AbstractVector ? similar(X, T, size(U, 2)) :
                                     similar(X, T, size(U, 2), size(X, 2)), 0)
    for (rowsU, rowsX) in runs
        multiply!(Z, view(U, rowsU, :)', _rowView(X, rowsX), true, true)
    end
    return Z
end

# The runs of a group's measurement as pieces of at most `_MEASURED_ROWS`
# rows, in their order, a run cut where a piece is full: one piece of them
# all for a group of no more rows, and on a device.
function _measuredPieces(U::AbstractMatrix,
                         runs::_RangePairs)::Vector{_RangePairs}
    rows = sum(run -> length(first(run)), runs; init = 0)
    (rows <= _MEASURED_ROWS || _isOnDevice(U)) && return [runs]
    pieces, room = [empty(runs)], _MEASURED_ROWS
    for (rowsU, rowsX) in runs
        taken = 0
        while taken < length(rowsU)
            if room == 0
                push!(pieces, empty(runs))
                room = _MEASURED_ROWS
            end
            more = min(room, length(rowsU) - taken)
            push!(last(pieces), (rowsU[taken+1:taken+more],
                                 rowsX[taken+1:taken+more]))
            taken += more
            room -= more
        end
    end
    return pieces
end

# Σᵢ f(itemsᵢ) with the sums added in pairs: that of the first half of the
# items and that of the rest, each made the same way, so that the rounding
# of the whole grows with the logarithm of their number and not with it.
function _addedInPairs(f, items::AbstractVector,
                       range::UnitRange{Int} = 1:length(items)
                       )::AbstractVecOrMat
    length(range) == 1 && return f(items[first(range)])
    middle = first(range) + (length(range) - 1) ÷ 2
    return _addedInPairs(f, items, first(range):middle) .+
           _addedInPairs(f, items, middle+1:last(range))
end

# The measurements Ûᴴf̂ⱼ = β tⱼ + Uᴴbodyⱼ of every column of a lifted array
# (r × m).
_measurements(layout::BlockLayout, group, F̂::Lifted)::AbstractMatrix =
    _measure(layout, group, F̂.body) .+ group.β .* transpose(F̂.top)

# out += α U_g W on the rows of out (over the flat x) that the group's
# support holds.
function _addFactorProduct!(out::AbstractVecOrMat, layout::BlockLayout, group,
                            W::AbstractVecOrMat, α::Real)::AbstractVecOrMat
    _onCoordinates(layout, group) &&                       # (src/mixed.jl)
        return _addCoordinateProduct!(out, layout, group, W, α)
    U = group.U
    runs = _sharedRuns(layout, group.support, _allBlocks(layout))
    _coversAll(runs, axes(U, 1), axes(out, 1)) &&
        return multiply!(out, U, W, α, true)
    for (rowsU, rowsOut) in runs
        multiply!(_rowView(out, rowsOut), view(U, rowsU, :), W, α, true)
    end
    return out
end

# U_aᴴU_b over the rows two groups share (r_a × r_b, on the device), zero
# when their supports are disjoint.
function _crossGram(layout::BlockLayout, a, b)::AbstractMatrix
    # A mixed quadratic's structure is its realification's.
    (_onCoordinates(layout, a) || _onCoordinates(layout, b)) &&
        _restrictedMixed("_crossGram")
    runs = _sharedRuns(layout, a.support, b.support)
    _coversAll(runs, axes(a.U, 1), axes(b.U, 1)) && return multiply(a.U', b.U)
    G = fill!(similar(a.U, promote_type(eltype(a.U), eltype(b.U)),
                      size(a.U, 2), size(b.U, 2)), 0)
    for (rowsA, rowsB) in runs
        multiply!(G, view(a.U, rowsA, :)', view(b.U, rowsB, :), true, true)
    end
    return G
end

# The Gram matrix UᴴU of the stacked U = [E₁U₁ E₂U₂ …] on the host, built from
# the blocks U_gᴴU_h over shared supports (zero otherwise), for the pairs
# (g, h), g ≤ h, that `pairs` lists: every pair of groups that share a
# block, and possibly others (a block plan's pairs, which share blocks of
# their closures). The columns of group g are the range
# `_groupColumns(groups)[g]`. The blocks are assembled on the groups' device
# and brought to the host in one transfer, where one per pair of groups
# would make O(G²) synchronizations.
_stackedGram(layout::BlockLayout, groups,
             pairs = _groupPairs(layout, [group.support for group in groups])
             )::Matrix = Array(_deviceGram(layout, groups, pairs))
function _deviceGram(layout::BlockLayout, groups,
                     pairs = _groupPairs(layout, [group.support
                                                  for group in groups])
                     )::AbstractMatrix
    length(groups) == 1 &&
        return _crossGram(layout, only(groups), only(groups))
    columns = _groupColumns(groups)
    T = mapreduce(group -> eltype(group.U), promote_type, groups)
    p = last(last(columns))
    G = fill!(similar(first(groups).U, T, p, p), 0)
    for (g, h) in pairs
        isempty(_sharedRuns(layout, groups[g].support, groups[h].support)) &&
            continue
        block = _crossGram(layout, groups[g], groups[h])
        view(G, columns[g], columns[h]) .= block
        g == h || (view(G, columns[h], columns[g]) .= block')
    end
    return G
end

# The columns of each group in the stacked U.
function _groupColumns(groups)::Vector{UnitRange{Int}}
    ends = cumsum([size(group.U, 2) for group in groups])
    return [end_-size(group.U, 2)+1:end_
            for (group, end_) in zip(groups, ends)]
end

# ‖U‖₂² from the Gram matrix UᴴU of a stacked U (its lower triangle read):
# its largest eigenvalue, from the eigenvalues alone, and at least zero; zero
# for no columns. Past the order `_PROVEN_ORDER` it is a bound on that
# eigenvalue, within a few thousand ε of it and proven by a factorization
# (`_provenLargest`, src/linalg/largestEigenvalue.jl), where one is proven:
# all the eigenvalues of a long chain's Gram matrix were most of its solve.
# `_factoredScale` takes it of S UᴴU S, which normBound(q) and the direct
# methods' ‖A‖ share, so they agree bit for bit.
function _gramNorm²(gram::AbstractMatrix)::Real
    RealT = real(eltype(gram))
    isempty(gram) && return zero(RealT)
    if size(gram, 1) > _PROVEN_ORDER
        proven = _provenLargest(gram)
        proven === nothing || return RealT(proven)
    end
    return max(RealT(last(hermitianEigenvalues(gram))), zero(RealT))
end

# -----------------------------------------------------------------------------
# Pointwise couplings: gathers and scatters
# -----------------------------------------------------------------------------
#
# A coupling is applied as two broadcasts over gathered rows,
# out[r] += ξ V[c] and out[c] += conj(ξ) V[r], with the global indices r, c on
# the device. Indices do not repeat within one coupling, so each scatter is
# collision-free, and couplings are applied one after another, so a target
# shared by two couplings is safe.

# The couplings between blocks without rules, as (ξ, rows, cols) with the
# stored global indices of their rows and columns (index sets).
function _couplingsOn(q::Quadratic)::Union{Tuple{}, Base.Generator}
    q.couplings === nothing && return ()
    return ((x.ξ, x.globalRows, x.globalCols) for x in q.couplings
            if _isPlain(x))
end

# out += α Ξ V for a vector or matrix V, through the given couplings.
function _applyCouplings!(out::AbstractVecOrMat, couplings,
                          V::AbstractVecOrMat,
                          α::Real = true)::AbstractVecOrMat
    for (ξ, rows, cols) in couplings
        _rowView(out, rows) .+= α .* ξ .* _rowView(V, cols)
        _rowView(out, cols) .+= α .* conj.(ξ) .* _rowView(V, rows)
    end
    return out
end

_applyCouplings!(out::AbstractVecOrMat, q::Quadratic, V::AbstractVecOrMat,
                 α::Real = true)::AbstractVecOrMat =
    isMixed(q) ? _applyMixedCouplings!(out, q, V, α) :   # (src/mixed.jl)
                 _applyCouplings!(out, _couplingsOn(q), V, α)

# Σⱼ fⱼᴴΞfⱼ = 2 Re Σⱼ Σ conj(fⱼ[r]) ξ fⱼ[c] over the columns fⱼ of F (or a
# vector).
function _couplingEnergy(q::Quadratic, F::AbstractVecOrMat,
                         couplings = _couplingsOn(q))::Real
    # A mixed quadratic's couplings join coordinates, gathered from F's rows.
    isMixed(q) && (F = _gatherCoordinates(F, q.layout, nothing))
    energy = zero(real(promote_type(eltype(q), eltype(F))))
    for (ξ, rows, cols) in couplings
        energy += 2 * real(_sumOf(_couplingTerm, _rowView(F, rows), ξ,
                                  _rowView(F, cols)))
    end
    return energy
end

# A bound on ‖D + Ξ‖₂ by row sums (`_pointwiseRows`), which is max|dᵢ|
# without couplings.
_pointwiseNorm(q::Quadratic{T}) where {T} =
    (q.couplings !== nothing ? _maxAbs(_pointwiseRows(q)) :
     q.D === nothing ? zero(real(T)) : _maxAbs(q.D.diag))::real(T)

# |dᵢ| + Σ |ξ| over the couplings at i, for every row i, on q's device.
function _pointwiseRows(q::Quadratic{T})::AbstractVector{real(T)} where {T}
    # A mixed quadratic's couplings join coordinates: its realification's
    # join rows.
    isMixed(q) && return _pointwiseRows(_realification(q))
    rowSums = q.D === nothing ?
              fill!(similar(_prototype(q), real(T), q.n), 0) : abs.(q.D.diag)
    for x in something(q.couplings, ())
        _isPlain(x) || continue          # on a rule's port: with the rule
        view(rowSums, x.globalRows) .+= abs.(x.ξ)
        view(rowSums, x.globalCols) .+= abs.(x.ξ)
    end
    return rowSums
end

# The pairs of two couplings on the same blocks that hit the same entry, as
# index vectors into their values (on the host).
function _matchingPairs(x1::PointwiseCoupling,
                        x2::PointwiseCoupling)::Tuple{Vector{Int}, Vector{Int}}
    (x1.k, x1.l) == (x2.k, x2.l) || return Int[], Int[]
    position = Dict(zip(zip(x1.rows, x1.cols), eachindex(x1.rows)))
    i1, i2 = Int[], Int[]
    for (j, pair) in enumerate(zip(x2.rows, x2.cols))
        i = get(position, pair, 0)
        i == 0 && continue
        push!(i1, i)
        push!(i2, j)
    end
    return i1, i2
end

# -----------------------------------------------------------------------------
# Products and norms behind the operations
# -----------------------------------------------------------------------------

# out = (D + Ξ + UCUᴴ)·V, the product with the stored parts: the diagonal,
# the plain couplings and the factor groups, without the rule parts (whose
# terms and port couplings `_applyRules!` adds). applyA!'s body, and with the
# port couplings the coupling blocks C and Cᴴ of the Davidson methods
# (`_productWithoutRules!`, src/rules/davidson.jl).
function _applyStored!(out::AbstractVecOrMat, q::Quadratic,
                       V::AbstractVecOrMat)::AbstractVecOrMat
    if q.D !== nothing
        out .= q.D.diag .* V
    else
        fill!(out, 0)
    end
    q.couplings === nothing || _applyCouplings!(out, q, V)
    if q.lowRank !== nothing
        for group in q.lowRank
            Z = multiply(group.C, _measure(q.layout, group, V))   # C Uᴴ V
            _addFactorProduct!(out, q.layout, group, Z, true)
        end
    end
    return out
end

# Ĝ = Q̂F̂ on q's device: hMul!, once its arguments are there.
function _hMul!(Ĝ::Lifted, q::Quadratic, F̂::Lifted)::Lifted
    (size(F̂.body, 1) == q.n && size(Ĝ.body, 1) == q.n) ||
        throw(DimensionMismatch(
            "expected lifted arrays over $(q.n) variables, got " *
            "$(size(F̂.body, 1)) and $(size(Ĝ.body, 1))"))
    size(Ĝ.body, 2) == size(F̂.body, 2) || throw(DimensionMismatch(
        "Ĝ has $(size(Ĝ.body, 2)) columns; F̂ has $(size(F̂.body, 2))"))
    (Base.mightalias(Ĝ.top, F̂.top) || Base.mightalias(Ĝ.body, F̂.body)) &&
        throw(ArgumentError("Ĝ must not alias F̂"))
    t, B = F̂.top, F̂.body
    Ĝ.top .= q.c .* t
    fill!(Ĝ.body, 0)
    if q.b !== nothing
        Ĝ.top .+= conj.(multiply(B', q.b))          # bᴴbodyⱼ
        Ĝ.body .+= q.b .* transpose(t)              # b tⱼ
    end
    if q.offsets !== nothing       # [oᴴD(f − oτ); −D(f − oτ)] for f̂ = (τ, f)
        # One n × m array per part, f − oτ, weighted in place (the same
        # expression, entry by entry) for the top row's sums once the body
        # has read it.
        for part in q.offsets
            centred = B .- part.o .* transpose(t)
            Ĝ.body .-= part.d .* centred
            centred .= conj.(part.o) .* part.d .* centred
            Ĝ.top .+= vec(sum(centred; dims = 1))
        end
    elseif q.D !== nothing
        Ĝ.body .-= q.D.diag .* B
    end
    q.couplings === nothing || _applyCouplings!(Ĝ.body, q, B, -1)
    if q.lowRank !== nothing
        for group in q.lowRank
            # C Ûᴴf̂ⱼ, then βᴴ C Ûᴴf̂ⱼ into the top row and U C Ûᴴf̂ⱼ into
            # the body.
            W = multiply(group.C, _measurements(q.layout, group, F̂))
            if _onCoordinates(q.layout, group)    # Π: the real part on top
                Ĝ.top .-= real.(multiply(W', group.β))
            else
                Ĝ.top .-= conj.(multiply(W', group.β))
            end
            _addFactorProduct!(Ĝ.body, q.layout, group, W, -1)
        end
    end
    q.rules === nothing || _applyRules!(Ĝ.body, q, B, -1)
    return Ĝ
end

# F̂ᴴQ̂F̂ through the product, for a lifted array over the flat x.
function _gram(q::Quadratic, F̂::Lifted)::AbstractMatrix
    Ĝ = _hMul!(similar(F̂, promote_type(eltype(q), eltype(F̂))), q, F̂)
    return conj.(F̂.top) .* transpose(Ĝ.top) .+ multiply(F̂.body', Ĝ.body)
end

# The explicit part H = [c bᴴ; b −D − Ξ] of q as a quadratic: q without its
# factored part, on q's arrays (the trace inner product's).
(_explicitPart(q::Quadratic{T})::Quadratic{T}) where {T} =
    Quadratic{T}(q, q.c, q.b, q.D, nothing, q.couplings, q.offsets, q.rules)

# The lifted factor Û = [βᴴ; U] of a group over the flat x, zero on the
# blocks outside its support (the group's own arrays where it is on every
# block).
function _flatFactor(layout::BlockLayout, group::LowRank)::Lifted
    Û = liftedFactor(group)
    n = _dimension(layout)
    runs = _sharedRuns(layout, group.support, _allBlocks(layout))
    _coversAll(runs, axes(group.U, 1), 1:n) && return Û
    body = fill!(similar(group.U, n, size(group.U, 2)), 0)
    for (rowsU, rowsX) in runs
        view(body, rowsX, :) .= view(group.U, rowsU, :)
    end
    return Lifted(Û.top, body)
end

# The factored part's term of normBound(q): where the block plan keeps q
# whole, ‖U|C|Uᴴ‖ of its stacked groups (`_wholeFactoredNorm`); where it
# splits q into chunks, the plan's bound, the largest chunk's term plus the
# border's (`_plannedFactoredNorm`), as the direct methods take it on the
# block path, without the dense Gram matrix of every group's columns that
# costs O(p²) memory and O(p³) time in their total rank p (developer notes
# §6, "Block plans"). `plan` is a caller's plan of q (a whole one takes the
# whole's term), or nothing for q's own, `blockPlan(q)`. Zero when the part
# is absent.
function _factoredNorm(q::Quadratic{T},
                       plan::Union{Nothing, BlockPlan} = nothing
                       )::real(T) where {T}
    # A mixed quadratic's groups on its realification, where Π acts.
    if isMixed(q)
        realified = _realification(q)
        return plan !== nothing && !_isChunked(plan) ?
               _wholeFactoredNorm(realified) : _factoredNorm(realified)
    end
    RealT = real(T)
    (q.lowRank === nothing || _rank(q.lowRank) == 0) && return zero(RealT)
    plan === nothing && (plan = blockPlan(q))
    _isChunked(plan) && return RealT(_plannedFactoredNorm(q, plan))
    return _wholeFactoredNorm(q)
end

# ‖U|C|Uᴴ‖ of q's stacked groups (`_factoredScale`), from the Gram matrix of
# all their columns: the factored part's term of a quadratic kept whole, and
# of each chunk of a plan.
function _wholeFactoredNorm(q::Quadratic{T})::real(T) where {T}
    isMixed(q) && return _wholeFactoredNorm(_realification(q))
    RealT = real(T)
    (q.lowRank === nothing || _rank(q.lowRank) == 0) && return zero(RealT)
    return RealT(_factoredScale(q.lowRank,
                                _stackedGram(q.layout, q.lowRank)))
end

# ‖U|C|Uᴴ‖ = λ_max(S UᴴU Sᴴ) of factor groups (anything with fields U and
# C), from the Gram matrix of their stacked U, S the block-diagonal |C_g|^½,
# an indefinite core's on columns of unit norm (`_balancedGram`; developer
# notes §2, "The norm bound"): a bound on ‖UCUᴴ‖ (−|C| ⪯ C ⪯ |C|) that
# equals it for a definite core and exceeds it only by what the core's signs
# cancel between columns of unit norm, where ‖C‖‖U‖² paired the largest core
# value with the longest column whatever their own product. Zero for no
# columns,
# and infinite for a core that is not finite (which the direct methods then
# refuse, on every backend, where the backends' eigensolvers fail each its
# own way). normBound(q), the compression's ‖A‖ and its d_max without a
# diagonal all take it, through a kept Gram matrix where there is one, whose
# groups' it is (`_factoredTerm!`).
function _factoredTerm!(kept::_KeptGram)::Real
    kept.factored[] === nothing &&
        (kept.factored[] = _factoredScale(
             [(; U, C) for (U, C) in zip(kept.U, kept.C)], kept.gram))
    return kept.factored[]
end
function _factoredScale(groups, gram::AbstractMatrix)::Real
    RealT = real(eltype(gram))
    isempty(gram) && return zero(RealT)
    balanced = _balancedGram(groups, gram)
    balanced === nothing && return RealT(Inf)
    M = first(balanced)
    isdiag(M) && return max(RealT(maximum(real, diag(M))), zero(RealT))
    return RealT(_gramNorm²(M))
end

# The stacked groups' Gram matrix balanced by their cores, S UᴴU Sᴴ with S
# block diagonal, S_g = |C_g|^½, and each core as S_gᴴ J_g S_g: J_g the signs
# of a diagonal core, and otherwise V sign(Λ) Vᴴ from C_g = VΛVᴴ, Hermitian
# and of norm at most one, so that UCUᴴ = (USᴴ) J (USᴴ)ᴴ. A diagonal core
# scales its rows and columns by |cᵢ|^½, the diagonal itself being |cᵢ|·gᵢᵢ,
# so that orthonormal columns under a diagonal core (an objective stored by
# its eigendecomposition) give its |cᵢ| exactly; any other core by its
# eigendecomposition. A core with eigenvalues of both signs is taken on
# columns of unit norm, U_gC_gU_gᴴ = (U_gN⁻¹)(NC_gN)(U_gN⁻¹)ᴴ with N the
# columns' norms: S_g = |NC_gN|^½N⁻¹ and J_g the signs of NC_gN, so that
# the bound does not change when a column is scaled against the core
# (developer notes §2, "The norm bound"); a diagonal core's term does not
# either, and a definite core's is the norm itself. Returns (M, [J_g]), or
# nothing for a core that is not finite.
function _balancedGram(groups,
                       gram::AbstractMatrix)::Union{Nothing, Tuple}
    M = copy(gram)
    signs = Matrix[]
    # The cores on the host, read from a device in one transfer, each
    # balanced by a function compiled for its type (`_allOnHost` returns
    # `Array`s of no declared type, so the loop itself is not).
    cores = _allOnHost([group.C for group in groups])
    for (C, columns) in zip(cores, _groupColumns(groups))
        _balanceByCore!(M, signs, gram, C, columns) || return nothing
    end
    return M, signs
end

# One group's part of `_balancedGram`: M's rows and columns of the group
# balanced by its core C (on the host), and the core's signs pushed; false
# where C is not finite.
function _balanceByCore!(M::AbstractMatrix, signs::Vector{Matrix},
                         gram::AbstractMatrix, C::AbstractMatrix,
                         columns)::Bool
    all(isfinite, C) || return false
    if isdiag(C)
        c = real.(diag(C))
        s = sqrt.(abs.(c))
        M[columns, :] .*= s
        M[:, columns] .*= transpose(s)
        for (j, column) in enumerate(columns)
            M[column, column] = real(gram[column, column]) * abs(c[j])
        end
        push!(signs, Matrix{eltype(C)}(Diagonal(sign.(c))))
    else
        λ, V = hermitianEigen(C)
        if first(λ) < 0 < last(λ)
            # Eigenvalues of both signs: |C| changes with the scaling of
            # the columns against the core, which leaves U C Uᴴ as it is,
            # so the columns are scaled to unit norm first, by N.
            ν = _columnNorms(gram, columns)
            NCN = ν .* C .* transpose(ν)
            all(isfinite, NCN) || return false
            λ, V = hermitianEigen((NCN + NCN') / 2)
            S = (V * Diagonal(sqrt.(abs.(λ))) * V') ./ transpose(ν)
            M[columns, :] .= S * M[columns, :]
            M[:, columns] .= M[:, columns] * S'
        else
            S = V * Diagonal(sqrt.(abs.(λ))) * V'
            M[columns, :] .= S * M[columns, :]
            M[:, columns] .= M[:, columns] * S
        end
        push!(signs, V * Diagonal(sign.(λ)) * V')
    end
    return true
end

# The norms of the columns `columns` of a stacked U, from the diagonal of its
# Gram matrix on the host; one for a zero column, which stays as it is.
function _columnNorms(gram::AbstractMatrix, columns)::Vector
    RealT = real(eltype(gram))
    function columnNorm(ν²)::RealT
        ν = sqrt(max(RealT(real(ν²)), zero(RealT)))
        return ν > 0 ? ν : one(RealT)
    end
    return [columnNorm(gram[column, column]) for column in columns]
end

# ‖C‖₂ = max_g ‖C_g‖₂ of factor groups (anything with a field C), on the
# host: max |C_ii| for a diagonal core, exactly, and otherwise from the
# eigenvalues of C_g alone; zero for no columns, and infinite for a core that
# is not finite. The split certificate's lift takes its core from it
# (normBound's factored term is `_factoredScale`).
function _coreNorm(groups, ::Type{RealT})::RealT where {RealT}
    normC = zero(RealT)
    # The cores on the host, read from a device in one transfer, each one's
    # norm by a function compiled for its type (as in `_balancedGram`).
    for C in _allOnHost([group.C for group in groups])
        normCore = _hostCoreNorm(C, RealT)
        normCore === nothing && continue
        normCore === missing && return RealT(Inf)
        normC = max(normC, normCore)
    end
    return normC
end

# ‖C‖₂ of one core on the host, for `_coreNorm`: nothing for an empty core
# and missing for one that is not finite.
function _hostCoreNorm(C::AbstractMatrix,
                       ::Type{RealT})::Union{Nothing, Missing,
                                             RealT} where {RealT}
    isempty(C) && return nothing
    all(isfinite, C) || return missing
    return RealT(isdiag(C) ? maximum(abs ∘ real, diag(C)) :
                 maximum(abs, hermitianEigenvalues(C)))
end
