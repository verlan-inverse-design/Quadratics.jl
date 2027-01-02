# The merged solve (developer notes §6, "The merged solve"): the direct
# solve of a quadratic by the factor of its columns, which is read off the
# columns' basis, so that the basis and the factor are one construction.
# This file has the point that a solve is made at; the others of this
# folder the groups on the basis (form.jl), the columns' factor
# (factor.jl), the point at a diagonal with its small system and its guard
# (point.jl), the solve at a point and its rounds (apply.jl), the count's
# certificate (count.jl), the dense solve (dense.jl), the solve's setup,
# which is how a direct method reaches all of it (setup.jl), and the
# definite check by the counts (check.jl); the wall's span is in span.jl,
# rule parts in src/rules/merged.jl, and the arrays over the rows in
# src/linalg/rows.jl.
#
# The basis of the columns (developer notes §6, "The columns' basis") takes
# its columns by a Cholesky factorization of their unit Gram matrix with
# the pivots chosen (`_takeFarthest`, `_takeApart`), the equalities'
# columns first, and keeps the factor, `_ColumnBasis.L`, with the `order`.
# So the orthonormal factor of the columns is the basis's own, at one
# triangular solve over the rows and no Gram matrix beyond the basis's,
#
#     [F′ U′] = Q_E T_E,   T_E = Lᴴ (times the columns' norms),   U = U′R̃,
#
# and it is held with the basis, by the package's own `_HeldBasis`, while
# the columns stay. A point has a diagonal and cores, and costs one Gram
# matrix over the rows:
#
#     N = Q_EᴴD̂⁻¹Q_E = T_DᴴT_D,   T̂ = T_D T_E,   Ŝ = T̂₂₂WT̂₂₂ᴴ,   W = R̃CR̃ᴴ,
#     z₁ = −T̂₁₁⁻ᴴ(φ′ + F′ᴴD̂⁻¹b),
#     (I + Ŝ)z₂ = −T̂₂₂(W(U′ᴴD̂⁻¹b + T̂₁₂ᴴz₁) + f),   f = R̃Cβ̃,
#     x = D̂⁻¹(b + Q_E T_D⁻¹z),
#
# the factorization X̂ = D̂^(-1/2)[F′ U′] = Q̂T̂ with Q̂ = D̂^(-1/2)Q_E T_D⁻¹
# never formed. The equalities F′ᴴx + φ′ = 0 prescribe the leading
# coordinates z₁, and the small system is that of the columns' block.
# Q_E T_E = [F′ U′] holds for any T_E, so the basis's factor decides only
# how well N is conditioned, not whether the solve is right.
#
# The guard is the comparison of the two pieces. A row is divided by its
# dᵢ, and what that amplifies of a rounding is
#
#     ρᵢ = 1/(dᵢ(A⁻¹)ᵢᵢ) = 1/(1 − λᵢ),   λᵢ = vᵢᴴPvᵢ,   vᵢ = T_D⁻ᴴq_Eᵢ/√dᵢ,
#     P = diag(I, (I + Ŝ)⁻¹Ŝ)
#
# (A⁻¹ the inverse on the equalities' subspace): the row of the held factor,
# brought into the point's factor, against what the point's small system
# holds stiffly. It is read as 1 − λᵢ = (1 − ‖vᵢ‖²) + vᵢ,loᴴ(I + Ŝ)⁻¹vᵢ,lo,
# what the other rows leave of the row and what the cores leave soft
# (`_leftOf`), which is right to a few roundings however small the entry is
# beside what holds its row. Where |ρᵢ| exceeds `amplification` (16) the
# row's dᵢ is raised (`_raisedBy`), D̂ = D + E_SΔE_Sᵀ, and A = Â − E_SΔE_Sᵀ
# is solved by the small system of the rows raised,
#
#     Ky = x⁰_S,   K = diag(dᵢ/(d̂ᵢδᵢ)) − G_SᴴM_S,   x_S = Δ⁻¹y,
#     x = x⁰ + D̂⁻¹(E_S y + Q_E M_S y),
#
# with G_S = Q_E,SᴴD̂_S⁻¹ and Q_E M_S what the point's solve makes of unit
# loads on the rows. Which rows, and to what, is settled from the first
# factorization's small matrices (`_sweptRaise`: the raise is a change of
# low rank), so that a point takes two Gram matrices as a rule and four at
# the most. No row is removed: there is no small set. An entry that is not
# positive starts at the largest entry, and so does one that is not told
# from zero beside what holds its row (`_drowningRows`, before anything is
# factored; `_unread`, where the reading is within its own rounding of
# zero), so D̂ ≻ 0 always and the small system is I + Ŝ always.
#
# The hold has two parts, and the raise is for one. The cores hold a row
# by a stiffness, which a raised entry shares the row's response with. The
# equalities hold it by prescription: z₁ is given, and the rows that they
# tie have one response among them whatever their entries. So the bound is
# on what the cores amplify of what the equalities leave of a row,
# ρᵢ(1 − ‖vᵢ,hi‖²), and a row is raised against the equalities only to
# bring it level with the others (`_guardReading`, `_raisedDiagonal`).
#
# Where nearly every row would be raised (as many columns as rows) the
# factored form has nothing to gain: there the quadratic is solved on the
# equalities' subspace as a dense matrix in the wide type (`_densePoint`),
# where that matrix's condition number leaves the working precision's
# digits, and by the factored form otherwise. A dozen rows with as many
# columns go there before anything else, and so does a small quadratic
# whose solve names a wall's span, whatever its columns (`_DENSE_FIRST`).
#
# The wall's span is eliminated as the bordered systems' solve eliminates
# it (developer notes §6, "The wall's span eliminated"), by the same
# parts: the span's columns as equalities of the held quadratic, whose
# solve is the one above, and A⁻¹ = B⁺ + VΘ⁻¹Vᴴ with the span's Schur
# complement formed and diagonalized in the extended precision.
#
# A round of refinement takes the errors of a solution in factored form,
# b − Ax = ρ₀ + U′σ: ρ₀ over the rows, small, and σ the stiff columns'
# forces, which enter the small system in the wide type and are never
# multiplied out over the rows, where they would round the rest away. It
# takes them of the form on the basis first, and then of the quadratic as
# stored, which is what the form represents to its columns' rounding: near
# a wall that rounding shows in the solution.
#
# The parts beyond a diagonal and factor groups each go by what the
# package has for them: the centres of the diagonal's parts into the
# right-hand side; pointwise couplings by the factorization of the
# pointwise part, in whose basis the point is made (`_pointwiseAt`); a
# mixed quadratic on its realification (`_workingQuadratic`); and rule
# parts as a border of the direct method's own solve of the quadratic
# without its factor groups, from one setup that is kept (`_rulePoint`).

# The subspaces up to which a quadratic with as many stored columns as free
# rows is solved densely before anything else (`_DENSE_FIRST`), and up to
# which the dense solve takes one more than half of whose rows would be
# raised (`_DENSE_ROWS`). The dense point forms its matrix in the wide
# type, of the order of the cube of the subspace's dimension, and solves
# by its factorization there up to `_DENSE_WIDE` rows and by refinement on
# its factorization in the working precision beyond. On one
# block of n rows under n columns with a positive core, the merged solve
# with one right-hand side took 0.15 ms by the dense point against 0.22 by
# the factored one at 12 rows, 0.96 against 1.35 at 32, 2.5 against 2.5 at
# 48 and 5.3 against 5.1 at 64; with 8 or 40 right-hand sides the dense
# point was the faster up to 96 rows (16 ms against 33 with 8, 20 against
# 123 with 40), and with half or a quarter as many columns as rows the
# factored point was the faster with one (experimental/mergedScaling, the
# study `dense`; efficiency cores at work, indications). It is the faster
# where the columns' basis is most of a solve (a dual solve's slots), and
# it is the solve where nearly every row is raised.
#
# With a wall's span named the dense solve is first up to those rows
# whatever the stored columns. The other way there is the span's point,
# which holds the quadratic to the span's complement, solves the span's
# fields there, forms and diagonalizes their Schur complement in the
# extended precision and solves each right-hand side on the complement
# with its rounds; the dense solve takes the quadratic whole, the span
# unread, at one factorization in the wide type and two substitutions a
# right-hand side. On the playground's dual solve of 21 rows, whose slots
# name a span of 13 columns and bring 13 right-hand sides, a slot's solve
# took 0.61 ms by the span's point and 0.10 by the dense one (the bordered
# systems' 0.24). Near a wall the matrix's condition number is what the
# wall's distance makes it: beyond the dense solve's limit on it the
# span's point is the solve, as above those rows.
# (The defaults of the direct methods' `denseFirst` and `denseRows`.)
const _DENSE_FIRST = 48
const _DENSE_ROWS = 256

# The point of q: with rule parts, the rule's (`_rulePoint`); the dense one
# in the wide type where it suits (a small subspace with as many stored
# columns as rows or beside a wall, or more than half the rows raised) and
# its matrix is well enough conditioned (`_densePoint`); with a wall, the
# wall's (`_spanPoint`); else the form on the package's basis, the factor
# (held or made), the core, and the point at q's diagonal; or why there is
# none (:parts for equalities over parts that would be apart without them,
# `_heldApart`, and what each point's making says).
# `method`: the caller's direct method, whose options the package's own
# parts take here, the factorization of a pointwise part with couplings
# (`pointwise`) and, with rule parts, the solve of the quadratic without
# its factor groups (`_rulePoint`); the defaults without one. (A definite
# check by the merged counts gives its own, and makes no point beside rule
# parts: `_mergedCheck`.)
#   held: what the caller keeps from point to point (`_HeldFactor`);
#     nothing for a basis and a factor made of all the columns at this
#     call.
#   wall: the wall's span, a vector or an n × K matrix, to eliminate.
#   amplification: the bound τ on what dividing a row by its diagonal entry
#     may amplify before the row is raised (Inf: none is raised but those
#     with dᵢ ≤ 0); with rule parts, on what the step through the rule
#     block's solves may amplify before a round is taken unasked.
#
# The constructors of the points call each other (a quadratic in parts has
# a point for each, a wall's span the point of the quadratic held to its
# complement, a device's the host's), each time for another quadratic. A
# caller that does not know its arguments' types would have the compiler
# follow those calls without an end to them, so each such call is made
# behind `Base.inferencebarrier`, as this function's callers make theirs:
# compiled for the quadratic that arrives.
function _mergedPoint(q::Quadratic{T};
                      held::Union{Nothing, _HeldFactor} = nothing,
                      wall::Union{Nothing, AbstractVecOrMat} = nothing,
                      amplification::Real = 16,
                      method::Union{Nothing, DirectSolve, InertiaCount} =
                          nothing
                      )::Union{Symbol, _FactoredPoint, _DensePoint, _SpanPoint,
                          _RulePoint, _SplitPoint, _HostPoint} where {T}
    # (On a device: a wall's span and rule parts on the host, whole, the
    # quadratic as it was given. A mixed one is realified there: its
    # realification's rule parts keep their parameters in the complex
    # type, and moved by `adapt` it would come out a complex quadratic.)
    _isOnDevice(q) && (wall !== nothing || q.rules !== nothing) &&
        return _hostPoint(q, _mergedPoint; held, wall, amplification, method)
    held === nothing || _heldOn!(held, q)
    # (Blocks that nothing joins are quadratics of their own, a span beside
    # them each one's own part of it.)
    parts = _solveComponents(q)
    length(parts) > 1 &&
        return _splitPoint(q, parts; held, wall, amplification, method)
    q = _workingQuadratic(q)
    if q.rules !== nothing
        # (With a wall's span, the rule's own span point: `_ruleSpanPoint`.)
        wall === nothing ||
            return _ruleSpanPoint(q, wall; amplification, method)
        return _rulePoint(q; held, amplification, method)
    end
    limits = _mergedLimits(method)
    _heldApart(q, limits) && return :parts
    free = _directionCount(q)
    stored = _storedColumns(q)
    if 0 < free <= limits.denseFirst && (free <= stored || wall !== nothing)
        # (A quadratic on a device with a wall's span is on the host here.)
        point = _isOnDevice(q) ? _hostPoint(q, _densePoint) :
                _densePoint(q; wall, amplification, method)
        point === nothing || return point
    end
    wall === nothing || return _spanPoint(q, wall; amplification, method)
    form, one = _basisForm(q, held)
    setup = _columnFactor(held, form, one)
    setup isa Symbol && return setup
    W, f = _factorCore(form, setup, T)
    from = held === nothing ? nothing : held.point
    # With couplings the pointwise part is P = D + Ξ = T D_T Tᴴ, and the
    # point is that of D_T with the columns in T's basis.
    pointwise = _pointwiseAt(q, _pointwiseOptions(method))
    d = pointwise === nothing ? _rowsDiagonal(q) :
        _overRows(q, pointwise.factor.d)
    pointwise === nothing || (setup = _inFactorBasis(setup, pointwise))
    point = _factoredPoint(setup, d, W, f; amplification, from, form,
                           pointwise,
                           most = min(length(d) ÷ 2, limits.raisedRows))
    densely()::Union{Nothing, Symbol, _DensePoint, _HostPoint} =
        _isOnDevice(q) ? _hostPoint(q, _densePoint) : _densePoint(q)
    if point === :dense
        point = free <= limits.denseRows ? densely() : nothing
        # (Where the dense solve does not take it: the factored form with
        # as many rows raised as it takes, while the rows are few enough
        # for that to cost little, twice the limit on the raised rows; and
        # beyond them the merged solve declines, :raised, since the raised
        # rows' systems grow with the cube of their number.)
        point === nothing &&
            (point = q.n <= 2 * limits.raisedRows ?
                     _factoredPoint(setup, d, W, f; amplification, from,
                                    form, pointwise, most = q.n) : :raised)
    elseif point === :unsupported && 0 < free <= limits.denseRows
        # (No entry of the diagonal is positive: nothing to factor about.)
        point = something(densely(), :unsupported)
    end
    point isa _FactoredPoint && held !== nothing && (held.point = point)
    return point
end

# The point of a quadratic on a device made on the host by `make` (and
# what it declines, as it is; nothing where it makes none): the quadratic
# and a wall's span brought over, the caller's held bases with it.
function _hostPoint(q::Quadratic{T}, make; wall = nothing, o...
                    )::Union{Nothing, Symbol, _HostPoint} where {T}
    quadratic = _movedTo(T[], q)
    made = Base.inferencebarrier(make)
    point = wall === nothing ? made(quadratic; o...) :
            made(quadratic; wall = _onHost(wall), o...)
    point isa Union{Nothing, Symbol} && return point
    return _HostPoint(point, quadratic, _prototype(q), point.done)
end
function _pointSolve(point::_HostPoint, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing; o...)::Tuple
    x, taken = _pointSolve(point.point, point.quadratic,
                           w === nothing ? nothing : _onHost(w); o...)
    return _movedTo(point.like, x), taken
end
_pointCount(point::_HostPoint)::Union{Nothing, Int} = _pointCount(point.point)
_pointCounter(point::_HostPoint, q::Quadratic; o...)::Function =
    _pointCounter(point.point, point.quadratic; o...)

# The sets of q's blocks that nothing joins: a factor group or an equality
# joins the blocks of its support, a coupling its two blocks, a rule term
# its fields. Blocks that nothing touches (a diagonal alone) are one set,
# the last. A is these sets' own matrices side by side, so a solve, a count
# and a span's elimination are each set's own. (The block plan's components,
# `_blockComponents`, of the groups' supports and the rule terms' fields.)
function _solveComponents(q::Quadratic)::Vector{Vector{Int}}
    joins = Vector{Int}[
        [_supportBlocks(q.layout, g.support) for g in something(q.lowRank, ())];
        [collect(Int, term.blocks) for term in something(q.rules, ())]]
    sets, loose = _blockComponents(q, joins; loose = false)
    isempty(loose) || push!(sets, loose)
    return sets
end

# The size beyond which a quadratic held to equalities over parts that
# would be apart without them is the bordered systems' (`_heldApart`).
# `terms`: the terms of the one factor that such a quadratic is here, its
# rows by the square of all its columns; `entries`: how many times the
# entries of the parts' own factors (each part's rows by its columns and
# those of the equalities that reach it) that factor's entries are, its
# rows by all its columns. By measurement (`_heldApart`): the largest
# power of two under the shapes measured at 12 and 13 times the bordered
# systems' time, and the ratio that two parts alike do not reach.
# (The defaults of the direct methods' `heldTerms` and `heldEntries`.)
const _HELD_LIMITS = (; terms = 2^24, entries = 2)

# Whether q, whose blocks are one set (`_solveComponents`), is held to
# equalities over parts that would be apart without them, beyond the size
# at which that costs. An equality joins the blocks of its support as a
# factor group does, and all the columns of what is joined are one factor
# over all its rows here: the rows by the square of all the columns, where
# the parts' own factors are each of its rows by the square of its
# columns. The bordered systems form their matrix block by block whatever
# joins the blocks, so that the gap to them grows with the parts. On one
# block the merged solve takes 4 to 7 times their time; on 2, 4 and 8
# blocks of 10 000 rows and 6 columns under one equality 8, 12 and 28
# times, on 16 blocks of 256 rows and 4 columns 13, and on 64, 128, 256
# and 512 blocks of 16 rows and 2 columns 7, 11, 22 and 29
# (experimental/mergedScaling, the study `tied`). Sean, 2027-01-01: "the
# one equality isn't the right move", "the performance gap is too large".
#
# Such a quadratic is declined where its one factor is of more than
# `_HELD_LIMITS.terms` terms and holds more than `_HELD_LIMITS.entries`
# times the entries of the parts' own factors, each with the columns of
# the equalities that reach it beside its own. The parts are the sets of
# blocks that the other groups and the couplings join, the blocks that
# they leave alone one part more. Two parts alike are never declined
# (their one factor holds less than twice their entries), nor is a large
# part with small ones tied to it, nor a quadratic whose factor costs
# little whatever its structure, a dual solve's small slots among them.
# The form that would take what is declined is a plan's chunks on the
# merged logic with the equalities in their border (developer notes §9,
# "The merged solve by its sizes", *What is open*). The structure alone is
# read, so that the answer is the same wherever q's arrays are.
function _heldApart(q::Quadratic,
                    limits::NamedTuple = _mergedLimits(nothing))::Bool
    _hasEqualities(q) || return false
    groups = q.lowRank
    ranks = [size(group.U, 2) for group in groups]
    entries = Float64(q.n) * sum(ranks)
    entries * sum(ranks) > limits.heldTerms || return false
    supports = _groupSupports(q)
    sets, loose = _blockComponents(
        q, [group.hard ? Int[] : support
            for (group, support) in zip(groups, supports)]; loose = false)
    isempty(loose) || push!(sets, loose)
    length(sets) > 1 || return false
    # Each part's rows, and its columns: its own groups' and those of the
    # equalities that reach it.
    partOf = zeros(Int, blockCount(q.layout))
    for (c, blocks) in enumerate(sets)
        partOf[blocks] .= c
    end
    rows = [sum(k -> q.layout.sizes[k], blocks) for blocks in sets]
    columns = zeros(Int, length(sets))
    for (group, support, rank) in zip(groups, supports, ranks)
        isempty(support) && continue
        if group.hard
            for c in unique!(partOf[support])
                columns[c] += rank
            end
        else
            columns[partOf[first(support)]] += rank
        end
    end
    apart = sum(Float64(rows[c]) * columns[c] for c in eachindex(sets))
    return entries > limits.heldEntries * apart
end

# The merged solve's limits as a method gives them, its options
# `raisedRows`, `denseFirst`, `denseRows`, `heldTerms` and `heldEntries`
# (`DirectEigen`'s `raisedRows` is its search's own, of the points on one
# factor of the columns: `_eigenPoints`); and their defaults where a caller
# names no method.
_mergedLimits(method::Union{DirectSolve, InertiaCount})::NamedTuple =
    (; method.raisedRows, method.denseFirst, method.denseRows,
     method.heldTerms, method.heldEntries)
_mergedLimits(::Nothing)::NamedTuple =
    (; raisedRows = _GUARD_LIMITS.raised, denseFirst = _DENSE_FIRST,
     denseRows = _DENSE_ROWS, heldTerms = Float64(_HELD_LIMITS.terms),
     heldEntries = Float64(_HELD_LIMITS.entries))

# The point of a quadratic whose blocks fall into the sets `parts`: each
# set's own quadratic (the other blocks at zero, which they are for it)
# with its own point, held part by part. A wall's span beside them is each
# part's own (`_spanWithin`): A⁻¹ = B⁺ + VΘ⁻¹Vᴴ holds for any span, and
# that of the columns' rows in each part has the columns' own span in it,
# so what the caller named is eliminated, at each part's cost and with
# nothing over all the rows. Or why a part has no point.
#
# A part's quadratic is made in the order of the part, from the block
# plan's chunk of its blocks (`_blockChunks`, `_partQuadratic`), where q
# is of one field, without rule parts, and with one factor group of each
# support and kind (`_splitsByChunks`): the quadratic that `retract` makes,
# value for value, but for the constant, which no point reads. Any other
# quadratic, a mixed one or one with rule parts, takes `retract`, which
# reads all of q for each part.
function _splitPoint(q::Quadratic, parts::Vector{Vector{Int}};
                     held::Union{Nothing, _HeldFactor} = nothing,
                     wall::Union{Nothing, AbstractVecOrMat} = nothing, o...
                     )::Union{Symbol, _SplitPoint}
    keys = (:components, parts)
    if held !== nothing && held.keys != keys
        _forget!(held, keys)
        held.parts = [_HeldFactor() for _ in parts]
    end
    before = held === nothing ? 0 : sum(part -> part.made, held.parts)
    columns = wall === nothing ? nothing :
              Matrix(reshape(wall, size(wall, 1), :))
    norms = columns === nothing ? nothing : _columnLengths(columns)
    chunks = _splitsByChunks(q) ?
             _blockChunks(q, parts, _groupSupports(q)) : nothing
    covered = chunks === nothing ? nothing : _offsetBlocks(q)
    made = NamedTuple[]
    for (c, blocks) in enumerate(parts)
        rows = _globalRows(q.layout, blocks)
        quadratic = chunks === nothing ? retract(q, blocks) :
                    _partQuadratic(q, chunks[c], covered)
        point = Base.inferencebarrier(_mergedPoint)(
            quadratic; o...,
            held = held === nothing ? nothing : held.parts[c],
            wall = columns === nothing ? nothing :
                   _spanWithin(columns, rows, quadratic; norms))
        point isa Symbol && return point
        push!(made, (; blocks, rows,
                     quadratic = _workingQuadratic(quadratic), point))
    end
    if held !== nothing
        sum(part -> part.made, held.parts) > before ? (held.made += 1) :
                                                      (held.served += 1)
    end
    dones = [part.point.done for part in made]
    most(key::Symbol, none::Real)::Real =
        maximum(get(done, key, none) for done in dones)
    total(key::Symbol)::Int = sum(get(done, key, 0) for done in dones)
    return _SplitPoint(q.n, made,
                       (; grams = most(:grams, 0), sweeps = most(:sweeps, 0),
                        raised = total(:raised), left = most(:left, 1.0),
                        tied = most(:tied, 1.0),
                        factor = :apart, setup = :apart, span = total(:span),
                        coupling = most(:coupling, 0.0), parts = dones))
end

# The share of a span's column under which its piece in one part of a
# quadratic is left out, √ε: a piece that small names no direction that the
# column's own rounding does not, and a span's basis made of it would be of
# that rounding (`_spanWithin`).
(_spanPiece(::Type{RealT})::RealT) where {RealT<:Real} = sqrt(eps(RealT))

# A span's part in the rows of one part of a quadratic: the columns' rows
# there, those left out that hold less than `_spanPiece` of their column,
# moved onto the directions of the part's equalities (those left out that
# the equalities' columns span, to the same measure), and of what is left
# an orthonormal basis of the independent ones (the package's
# `_orthonormalColumns`, as its own span's basis is made), at most one
# fewer than the part has directions; nothing where none is left. `norms`:
# the columns' lengths (`_columnLengths`), which the caller takes once for
# all the parts.
function _spanWithin(columns::Matrix, rows::Vector{Int}, quadratic::Quadratic;
                     norms::Vector = _columnLengths(columns)
                     )::Union{Nothing, Matrix}
    q = _workingQuadratic(quadratic)
    T = eltype(q)
    least = _spanPiece(real(T))
    keep = findall(norm.(eachcol(view(columns, rows, :))) .> least .* norms)
    isempty(keep) && return nothing
    Z = Matrix{T}(columns[rows, keep])
    projector = _equalityProjector(q)
    if projector !== nothing
        given = _columnLengths(Z)
        _ontoEqualities!(Z, projector, false)
        Z = Z[:, findall(_columnLengths(Z) .> least .* given)]
    end
    basis = _orthonormalColumns(Z)
    basis === nothing && return nothing
    most = min(size(basis, 2), _directionCount(q) - 1)
    return most > 0 ? Matrix(basis[:, 1:most]) : nothing
end

# x of a quadratic in parts: each part's own, on its rows; what the solves
# took, the least of the rounds kept, the most of the estimate, of the
# cancellation and of what the rounds leave open, and the sums of the rest.
function _pointSolve(point::_SplitPoint, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing;
                     rounds::Integer = 0, complement::Bool = false,
                     workspace::Workspace = Workspace())::Tuple
    solved = map(point.parts) do part
        there = w === nothing ? nothing : _indexSet(w, part.rows)
        _pointSolve(part.point, part.quadratic,
                    w === nothing ? nothing :
                    w isa AbstractVector ? w[there] : w[there, :];
                    rounds, complement, workspace)
    end
    one = first(first(solved))
    x = fill!(w isa AbstractMatrix ?
              similar(one, eltype(one), point.n, size(w, 2)) :
              similar(one, eltype(one), point.n), 0)
    for (part, (y, _)) in zip(point.parts, solved)
        there = _indexSet(x, part.rows)
        x isa AbstractMatrix ? (x[there, :] = y) : (x[there] = y)
    end
    takens = last.(solved)
    return x, (; rounds = minimum(t -> t.rounds, takens),
               stored = minimum(t -> t.stored, takens),
               estimate = maximum(t -> t.estimate, takens),
               cancellation = maximum(t -> t.cancellation, takens),
               open = maximum(t -> t.open, takens),
               products = sum(t -> t.products, takens),
               steps = sum(t -> t.steps, takens),
               widened = sum(t -> t.widened, takens))
end

# The counts of a quadratic in parts: the parts' own, summed (nothing where
# a part has none); certified where every part's is, below any shift
# (`_pointCounter`: the parts' eigenvalues are the quadratic's).
function _pointCount(point::_SplitPoint)::Union{Nothing, Int}
    counts = [_pointCount(part.point) for part in point.parts]
    return any(isnothing, counts) ? nothing : sum(counts)
end
function _pointCounter(point::_SplitPoint, q::Quadratic; o...)::Function
    counters = [_pointCounter(part.point, part.quadratic; o...)
                for part in point.parts]
    return (σ::Real; escalate::Bool = true) ->
        sum(counted -> counted(σ; escalate), counters)
end

# =============================================================================
# Helpers
# =============================================================================

# Whether the parts of q's split take their quadratics from the block
# plan's chunks (`_splitPoint`): q of one field, without rule parts, and
# with no two factor groups of one support and kind, which `retract` would
# merge and a chunk's template would refuse.
_splitsByChunks(q::Quadratic)::Bool =
    !isMixed(q) && q.rules === nothing && q.undefinedRule === nothing &&
    allunique((group.support, group.hard)
              for group in something(q.lowRank, ()))

# Each factor group's support as a list of blocks, as the block plan takes
# them.
_groupSupports(q::Quadratic)::Vector{Vector{Int}} =
    Vector{Int}[_supportBlocks(q.layout, group.support)
                for group in something(q.lowRank, ())]

# The quadratic of one part of a split, the chunk `chunk` of q's blocks
# (`_blockChunks`), as `retract` makes it but for the constant: the chunk's
# quadratic (the package's `_chunkQuadratic`, q's groups and couplings
# shared), with b on its rows and the diagonal's parts on its blocks
# (`_partOffsets`), which the point's right-hand side reads. A part with no
# other part holds a zero b, as a retraction does. Its constant is zero: no
# point reads one. `covered`: the blocks of q's diagonal parts
# (`_offsetBlocks`).
function _partQuadratic(q::Quadratic{T}, chunk::_PlanChunk,
                        covered)::Quadratic{T} where {T}
    part = _chunkQuadratic(q, chunk)
    b = q.b === nothing ? nothing : q.b[chunk.rows]
    offsets = _partOffsets(q, chunk, part.layout, covered)
    like = _deviceArray(q)
    like === nothing || b !== nothing ||
        !all(isnothing, (part.D, offsets, part.lowRank, part.couplings)) ||
        (b = fill!(similar(like, T, part.n), 0))
    return Quadratic{T}(part, zero(real(T)), b, part.D, part.lowRank,
                        part.couplings, offsets, nothing)
end

# The blocks of each of q's diagonal parts with centres, as flags over the
# blocks (nothing for a part on every block); nothing without such parts.
function _offsetBlocks(q::Quadratic)::Union{Nothing, Vector}
    q.offsets === nothing && return nothing
    K = blockCount(q.layout)
    flags(support)::Union{Nothing, BitVector} =
        support === nothing ? nothing : (on = falses(K); on[support] .= true;
                                         on)
    return [flags(part.support) for part in q.offsets]
end

# The diagonal's parts on a chunk's blocks, as `retract` keeps them: each
# part's rows there, its support among the chunk's blocks (nothing where it
# covers them all), those with none of them dropped, those whose offsets
# come to agree merged (`_mergeOffsets!`); nothing where none is left or
# the one left has no offset. In the order of the chunk, by the flags
# `covered` (`_offsetBlocks`).
function _partOffsets(q::Quadratic, chunk::_PlanChunk, layout::BlockLayout,
                      covered)::Union{Nothing, Vector}
    q.offsets === nothing && return nothing
    blocks = chunk.blocks
    parts = OffsetDiagonal[]
    for (part, on) in zip(q.offsets, covered)
        kept = on === nothing ? collect(eachindex(blocks)) :
               findall(k -> on[k], blocks)
        isempty(kept) && continue
        _mergeOffsets!(parts,
                       OffsetDiagonal(part.d[chunk.rows], part.o[chunk.rows],
                                      length(kept) == length(blocks) ?
                                      nothing : kept),
                       layout)
    end
    (isempty(parts) || (length(parts) == 1 && all(iszero, only(parts).o))) &&
        return nothing
    return _vectorLike(q.offsets, parts)
end

# The lengths of a host matrix's columns, by `norm`, as a span's part in
# the rows of a part is measured against its column's (`_spanWithin`).
_columnLengths(X::Matrix)::Vector = [norm(view(X, :, j)) for j in axes(X, 2)]

# Nothing held yet.
_HeldFactor()::_HeldFactor =
    _HeldFactor(Dict{Int, _HeldBasis}(), nothing, nothing, nothing, 0, 0,
                nothing, _HeldFactor[], false)

# What a caller holds is of the side that it was made on, the host or a
# device, and q's point is made where q is: on the other side it is
# dropped, the parts' with it. One caller's quadratic comes on both: on a
# device it is solved there, and on the host beside a wall's span or rule
# parts (`_hostPoint`, which hands the caller's held on). A slot of a
# Lagrangian on a device solved without the span and then with it, from
# one `SolveSetup`, compared the host's columns with the device's held
# ones, entry by entry; in the other order the device's point was made of
# the host's bases, and its rounds' errors were a broadcast over arrays of
# both sides (the restructuring session's finding of 2026-12-31).
function _heldOn!(held::_HeldFactor, q::Quadratic)::Nothing
    there = _isOnDevice(q)
    held.device == there && return nothing
    _forget!(held, nothing)
    held.device = there
    return nothing
end

# The number of q's stored columns that are not equalities' (the dimension
# of the equalities' subspace beside it is the package's `_directionCount`).
_storedColumns(q::Quadratic)::Int =
    sum(g -> g.hard ? 0 : size(g.U, 2), something(q.lowRank, ()); init = 0)

# Whether q's arrays are on a device.
_isOnDevice(q::Quadratic)::Bool = _isOnDevice(_prototype(q))

# q's diagonal on the host (zeros where it has none), and where q's arrays
# are; a real vector over q's rows as a point takes it (a host Vector of
# its own on the host, the device's array where it has the real type).
(_hostDiagonal(q::Quadratic{T})::Vector{real(T)}) where {T} =
    q.D === nothing ? zeros(real(T), q.n) :
    q.D.diag isa Vector{real(T)} ? copy(q.D.diag) :
    Vector{real(T)}(Array(q.D.diag))
(_rowsDiagonal(q::Quadratic{T})::AbstractVector{real(T)}) where {T} =
    !_isOnDevice(q) ? _hostDiagonal(q) :
    q.D === nothing ? fill!(similar(_prototype(q), real(T), q.n), 0) :
    _overRows(q, q.D.diag)
function _overRows(q::Quadratic{T}, v::AbstractVector
                   )::AbstractVector where {T}
    _isOnDevice(q) || return Vector{real(T)}(Array(v))
    there = _movedTo(_prototype(q), v)
    return eltype(there) === real(T) ? there : real(T).(there)
end

# The quadratic that is solved: a mixed one's realification, the real
# quadratic of the same form on its rows (`_realification`, as the
# package's solvers take it), and any other itself.
_workingQuadratic(q::Quadratic)::Quadratic = isMixed(q) ? _realification(q) : q

# q's own right-hand side for its pointwise part: b with the centres of the
# diagonal's parts, b + Σ_t D_t o_t, summed in the wide type and rounded
# once. (The groups' offsets go by the force f, in the wide type.)
function _ownSide(q::Quadratic{T})::AbstractVector{T} where {T}
    like = _prototype(q)
    # (Without centres: b where it is, which the sum in the wide type would
    # return to the bit.)
    q.offsets === nothing &&
        return _explicitLinear!(similar(like, T, q.n), q)
    return _movedTo(like, T.(_explicitLinear!(zeros(extendedType(T), q.n), q;
                                              on = _onHost)))
end

# The pointwise part of a quadratic with couplings, P = D + Ξ = T D_T Tᴴ, by
# the package's factorization (`_factorPointwise`: the pairs diagonalized in
# closed form, T unitary on them; larger components by its sparse
# factorization), or nothing without couplings. In T's basis the quadratic
# is D_T with the columns T⁻¹U: `_toFactorBasis` is T⁻¹ on rows and
# `_fromFactorBasis` T⁻ᴴ, the package's `_transform`. `options`: the
# factorization's, a direct method's `pointwise` (`_pointwiseOptions`),
# kept with the factor for the point's twin on the host.
_pointwiseAt(q::Quadratic, options::PointwiseFactorization
             )::Union{Nothing, NamedTuple} =
    q.couplings === nothing ? nothing :
    (; factor = _factorPointwise(q, 0, options), structure = q.pointwise,
     options)
_pointwiseOptions(::Nothing)::PointwiseFactorization =
    PointwiseFactorization()
_pointwiseOptions(method::Union{DirectSolve, InertiaCount}
                  )::PointwiseFactorization = method.pointwise
_toFactorBasis(pointwise, X::AbstractVecOrMat)::AbstractVecOrMat =
    pointwise === nothing ? X :
    _inKind(X, _transform(pointwise.factor, pointwise.structure, X,
                          :inverse))
_fromFactorBasis(pointwise, X::AbstractVecOrMat)::AbstractVecOrMat =
    pointwise === nothing ? X :
    _inKind(X, _transform(pointwise.factor, pointwise.structure, X,
                          :inverseAdjoint))
# (A host array as an Array, whatever the transformation returns; a
# device's as it is.)
_inKind(X::AbstractArray, Y::AbstractArray)::AbstractArray =
    _isOnDevice(X) ? Y : Array(Y)

# A setup in the basis of a point's pointwise factorization: Q̃_E = T⁻¹Q_E
# and Ũ = T⁻¹[F′ U′] over the rows, with T_E as it is (Q̃_E T_E = Ũ still).
# On pairs T is unitary and Q̃_E is as orthonormal as Q_E.
function _inFactorBasis(setup::_ColumnFactor{T, RealT, TW},
                        pointwise::NamedTuple
                        )::_ColumnFactor{T, RealT, TW} where {T, RealT, TW}
    inT(X::AbstractMatrix)::AbstractMatrix =
        _isOnDevice(X) ? X : Matrix{T}(X)
    QE = inT(_toFactorBasis(pointwise, setup.QE))
    U = inT(_toFactorBasis(pointwise, setup.U))
    return _ColumnFactor{T, RealT, TW}(
        setup.n, setup.p, setup.order, U, QE, setup.TE, setup.TEw, setup.φ,
        vec(sum(abs2, QE; dims = 2)), setup.columns, setup.given, setup.rung,
        setup, setup.sets, _partsWithin(QE, setup.parts))
end

# The parts of columns that still share no row in Q (a pointwise
# factorization joins the rows of the blocks that it couples): those whose
# rows meet are one part, and none is left where all are one.
function _partsWithin(Q::AbstractMatrix,
                      parts::Vector{Tuple{Vector{Int}, Vector{Int}}}
                      )::Vector{Tuple{Vector{Int}, Vector{Int}}}
    isempty(parts) && return parts
    link = collect(eachindex(parts))
    root(c::Int)::Int = _findRoot!(link, c)
    owner = zeros(Int, size(Q, 1))
    rows = Vector{Int}[]
    for (c, (_, columns)) in enumerate(parts)
        touched = _onHost(vec(any(
            !iszero, Q[:, _indexSet(Q, columns)]; dims = 2)))
        push!(rows, findall(touched))
        for i in rows[c]
            if owner[i] == 0
                owner[i] = c
            else
                a, b = root(c), root(owner[i])
                a == b || (link[max(a, b)] = min(a, b))
            end
        end
    end
    roots = unique(root.(eachindex(parts)))
    length(roots) == 1 && return _NO_PARTS
    return [(sort!(unique!(reduce(vcat, [rows[c] for c in eachindex(parts)
                                         if root(c) == r]))),
             sort!(reduce(vcat, [parts[c][2] for c in eachindex(parts)
                                 if root(c) == r]))) for r in roots]
end
