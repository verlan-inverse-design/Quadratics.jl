# The lifted family (developer notes §10, "Lifted copies"): a base
# family's constraints multiplied by a direction's form, real or complex,
# with the representative's making and the pairings and norms behind its
# point errors.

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
