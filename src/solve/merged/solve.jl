# The merged solve (developer notes §6, "The merged solve"): the direct
# solve of a quadratic by the factor of its columns, which is read off the
# columns' basis, so that the basis and the factor are one construction.
# This file has the solve and the point that it is made at; the others of
# this folder the groups on the basis (form.jl), the columns' factor
# (factor.jl), the point at a diagonal with its small system and its guard
# (point.jl), the solve at a point and its rounds (apply.jl), the count's
# certificate (count.jl), the dense solve (dense.jl) and the solve's setup
# (setup.jl); the wall's span is in span.jl, rule parts in
# src/rules/merged.jl, and the arrays over the rows in src/linalg/rows.jl.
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
# Where nearly every row would be raised (as many columns as rows) the
# factored form has nothing to gain: there the quadratic is solved on the
# equalities' subspace as a dense matrix in the wide type (`_densePoint`),
# where that matrix's condition number leaves the working precision's
# digits, and by the factored form otherwise. A dozen rows with as many
# columns go there before anything else.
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

# The solve of q: (; x, status, negativeCount, done). `status`: :solved;
# :converged or :notConcave where the count is certified
# (`count = :certified`); or :unsupported (x nothing; `done.declined` says
# why: :rules for a wall's span with rule parts and for what the package's
# direct method refuses of them, :unsupported for no positive entry of the
# diagonal beyond the dense solve's size, :singular). `negativeCount`: the
# count of A's negative eigenvalues (on the equalities' subspace) by the
# small systems' inertias; nothing without `count`, for
# `count = :certified` where the certificate does not hold, and with a rule
# that gives products alone (the package counts nothing there). A solve by
# the direct method goes through the setup instead (setup.jl,
# `_mergedSetup`), which takes the same point.
#   held: what the caller keeps from point to point (`_HeldFactor`);
#     nothing for a basis and a factor made of all the columns at this
#     call.
#   wall: the wall's span, a vector or an n × K matrix, to eliminate.
#   amplification: the bound τ on what dividing a row by its diagonal entry
#     may amplify before the row is raised (Inf: none is raised but those
#     with dᵢ ≤ 0); with rule parts, on what the step through the rule
#     block's solves may amplify before a round is taken unasked.
#   rounds: rounds of refinement; `residual`: on the errors in factored
#     form (:factored), or multiplied out by the package (:given, without
#     equalities).
#   passes: 2 for a second Gram matrix over the rows when the factor is
#     made, after which Q_E is orthonormal to its rounding.
#   dense: whether the dense solve in the wide type takes the quadratics
#     that it suits (`_mergedPoint`); false for the factored form always.
#   apart: whether groups in sets that share no row have a basis each
#     (`_columnSets`); false for one basis of all the columns on every row.
#   diagnose: whether N's and K's condition numbers are taken, for the
#     record (two small eigenvalue problems a point).
function _mergedSolve(q::Quadratic{T};
                      held::Union{Nothing, _HeldFactor} = nothing,
                      wall::Union{Nothing, AbstractVecOrMat} = nothing,
                      amplification::Real = 16, rounds::Integer = 0,
                      residual::Symbol = :factored, passes::Integer = 1,
                      count::Union{Bool, Symbol} = true,
                      dense::Bool = true,
                      apart::Bool = true,
                      diagnose::Bool = false)::NamedTuple where {T}
    point = Base.inferencebarrier(_mergedPoint)(
        q; held, wall, amplification, passes, dense, apart, diagnose)
    point isa Symbol &&
        return (; x = nothing, status = :unsupported, negativeCount = nothing,
                done = (; declined = point))
    q = _workingQuadratic(q)
    x, taken = _pointSolve(point, q; rounds, residual)
    counted, status = nothing, :solved
    if count === :certified
        counted, τ = _certifiedPointCount(point, q)
        status = counted === nothing ? :uncertified :
                 counted == 0 ? :converged : :notConcave
        taken = merge(taken, (; τ))
    elseif count === true
        counted = _pointCount(point)
    end
    all(isfinite, x) ||
        return (; x = nothing, status = :unsupported, negativeCount = nothing,
                done = (; declined = :singular))
    return (; x, status, negativeCount = counted,
            done = merge(point.done, taken))
end

# The subspaces up to which a quadratic with as many stored columns as free
# rows is solved densely before anything else (`_DENSE_FIRST`), and up to
# which the dense solve takes one more than half of whose rows would be
# raised (`_DENSE_ROWS`). A dense solve in the wide type is of the order of
# the cube of the subspace's dimension, in an arithmetic some twenty times
# the working precision's: on seven columns it is 1.6 times the bordered
# systems' solve at 12 rows, 12 times at 32 and 61 times at 64, where the
# factored form stays at one (developer notes §6, "The merged solve"). It
# is the faster where the columns' basis is most of a solve, as many
# columns as rows on a dozen rows or so (a dual solve's slots), and it is
# the solve where nearly every row is raised.
const _DENSE_FIRST = 16
const _DENSE_ROWS = 256

# The point of q: with rule parts, the rule's (`_rulePoint`); the dense one
# in the wide type where it suits (a small subspace with as many stored
# columns as rows, or more than half the rows raised) and its matrix is
# well enough conditioned (`_densePoint`); with a wall, the wall's
# (`_spanPoint`); else the form on the package's basis, the factor (held or
# made), the core, and the point at q's diagonal; or why there is none.
# `method`: the caller's direct method, whose options the package's own
# parts take here, the factorization of a pointwise part with couplings
# (`pointwise`) and, with rule parts, the solve of the quadratic without
# its factor groups (`_rulePoint`); the defaults without one. (A definite
# check by the merged counts gives its own, and makes no point beside rule
# parts: `_mergedCheck`.)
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
                      amplification::Real = 16, passes::Integer = 1,
                      dense::Bool = true,
                      apart::Bool = true, diagnose::Bool = false,
                      method::Union{Nothing, DirectSolve, InertiaCount} =
                          nothing
                      )::Union{Symbol, _FactoredPoint, _DensePoint, _SpanPoint,
                          _RulePoint, _SplitPoint, _HostPoint} where {T}
    # (On a device: a wall's span on the host, whole.)
    _isOnDevice(q) && wall !== nothing &&
        return _hostPoint(q, _mergedPoint; held, wall, amplification, passes,
                          dense, apart, diagnose, method)
    if apart
        # (Blocks that nothing joins are quadratics of their own, a span
        # beside them each one's own part of it.)
        parts = _solveComponents(q)
        length(parts) > 1 &&
            return _splitPoint(q, parts; held, wall, amplification, passes,
                               dense, diagnose, method)
    end
    q = _workingQuadratic(q)
    # (On a device: rule parts on the host, whole.)
    _isOnDevice(q) && q.rules !== nothing &&
        return _hostPoint(q, _mergedPoint; held, amplification, passes,
                          dense, apart, diagnose, method)
    if q.rules !== nothing
        # (With a wall's span, the rule's own span point: `_ruleSpanPoint`.)
        wall === nothing ||
            return _ruleSpanPoint(q, wall; amplification, passes,
                                  apart, method)
        return _rulePoint(q; held, amplification, passes, apart, method)
    end
    free = _freeRows(q)
    stored = _storedColumns(q)
    if dense && free <= _DENSE_FIRST && 0 < free <= stored
        point = _isOnDevice(q) ? _hostPoint(q, _densePoint) : _densePoint(q)
        point === nothing || return point
    end
    wall === nothing ||
        return _spanPoint(q, wall; amplification, passes, dense,
                          diagnose, method)
    form, one = _basisForm(q, held; apart)
    setup = _columnFactor(held, form, one; passes)
    setup isa Symbol && return setup
    W, f = _factorCore(form, setup, T)
    from = held === nothing ? nothing : held.point
    # With couplings the pointwise part is P = D + Ξ = T D_T Tᴴ, and the
    # point is that of D_T with the columns in T's basis.
    pointwise = _pointwiseAt(q, _pointwiseOptions(method))
    d = pointwise === nothing ? _rowsDiagonal(q) :
        _overRows(q, pointwise.factor.d)
    pointwise === nothing || (setup = _inFactorBasis(setup, pointwise))
    point = _factoredPoint(setup, d, W, f; amplification, from, diagnose, form,
                           pointwise)
    densely() = _isOnDevice(q) ? _hostPoint(q, _densePoint) : _densePoint(q)
    if point === :dense
        point = dense && free <= _DENSE_ROWS ? densely() : nothing
        point === nothing &&
            (point = _factoredPoint(setup, d, W, f; amplification, from,
                                    diagnose, form, pointwise, most = q.n))
    elseif point === :unsupported && dense && 0 < free <= _DENSE_ROWS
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
_certifiedPointCount(point::_HostPoint, q::Quadratic)::Tuple =
    _certifiedPointCount(point.point, point.quadratic)

# The sets of q's blocks that nothing joins: a factor group or an equality
# joins the blocks of its support, a coupling its two blocks, a rule term
# its fields. Blocks that nothing touches (a diagonal alone) are one set,
# the last. A is these sets' own matrices side by side, so a solve, a count
# and a span's elimination are each set's own.
function _solveComponents(q::Quadratic)::Vector{Vector{Int}}
    B = length(q.layout.sizes)
    link, touched = collect(1:B), falses(B)
    root(b::Int)::Int = (while link[b] != b; b = link[b]; end; b)
    function join!(blocks)::Nothing
        for b in blocks
            touched[b] = true
            a, c = root(first(blocks)), root(b)
            a == c || (link[max(a, c)] = min(a, c))
        end
        return nothing
    end
    foreach(g -> join!(collect(something(g.support, 1:B))),
            something(q.lowRank, ()))
    foreach(x -> join!([x.k, x.l]), something(q.couplings, ()))
    foreach(term -> join!(collect(term.blocks)), something(q.rules, ()))
    sets = [[b for b in 1:B if touched[b] && root(b) == r]
            for r in unique(root.(findall(touched)))]
    all(touched) || push!(sets, findall(.!touched))
    return sets
end

# The point of a quadratic whose blocks fall into the sets `parts`: each
# set's own quadratic (the package's `retract`, the other blocks at zero,
# which they are for it) with its own point, held part by part. A wall's
# span beside them is each part's own (`_spanWithin`): A⁻¹ = B⁺ + VΘ⁻¹Vᴴ
# holds for any span, and that of the columns' rows in each part has the
# columns' own span in it, so what the caller named is eliminated, at each
# part's cost and with nothing over all the rows. Or why a part has no
# point.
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
    made = NamedTuple[]
    for (c, blocks) in enumerate(parts)
        rows = reduce(vcat, [q.layout.offsets[b] .+ (1:q.layout.sizes[b])
                             for b in blocks])
        quadratic = retract(q, blocks)
        point = Base.inferencebarrier(_mergedPoint)(
            quadratic; o...,
            held = held === nothing ? nothing : held.parts[c],
            wall = columns === nothing ? nothing :
                   _spanWithin(columns, rows, quadratic))
        point isa Symbol && return point
        push!(made, (; blocks, rows,
                     quadratic = _workingQuadratic(quadratic), point))
    end
    if held !== nothing
        sum(part -> part.made, held.parts) > before ? (held.made += 1) :
                                                      (held.served += 1)
    end
    dones = [part.point.done for part in made]
    most(key, none) = maximum(get(done, key, none) for done in dones)
    total(key) = sum(get(done, key, 0) for done in dones)
    return _SplitPoint(q.n, made,
                       (; grams = most(:grams, 0), sweeps = most(:sweeps, 0),
                        raised = total(:raised), left = most(:left, 1.0),
                        κN = most(:κN, NaN), κK = most(:κK, NaN),
                        factor = :apart, setup = :apart, span = total(:span),
                        coupling = most(:coupling, 0.0), parts = dones))
end

# A span's part in the rows of one part of a quadratic: the columns' rows
# there, those left out that hold less than √ε of their column (a piece
# that small names no direction that the column's own rounding does not),
# moved onto the directions of the part's equalities (those left out that
# the equalities' columns span, to the same measure), and of what is left
# an orthonormal basis of the independent ones (the package's
# `_orthonormalColumns`, as its own span's basis is made), at most one
# fewer than the part has directions; nothing where none is left.
function _spanWithin(columns::Matrix, rows::Vector{Int}, quadratic::Quadratic
                     )::Union{Nothing, Matrix}
    q = _workingQuadratic(quadratic)
    T = eltype(q)
    least = sqrt(eps(real(T)))
    lengths(X::Matrix)::Vector = [norm(view(X, :, j)) for j in axes(X, 2)]
    keep = findall(norm.(eachcol(view(columns, rows, :))) .>
                   least .* lengths(columns))
    isempty(keep) && return nothing
    Z = Matrix{T}(columns[rows, keep])
    projector = _equalityProjector(q)
    if projector !== nothing
        given = lengths(Z)
        _ontoEqualities!(Z, projector, false)
        Z = Z[:, findall(lengths(Z) .> least .* given)]
    end
    basis = _orthonormalColumns(Z)
    basis === nothing && return nothing
    most = min(size(basis, 2), _freeRows(q) - 1)
    return most > 0 ? Matrix(basis[:, 1:most]) : nothing
end

# x of a quadratic in parts: each part's own, on its rows; what the solves
# took, the least of the rounds kept and the most of the rest.
function _pointSolve(point::_SplitPoint, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing;
                     rounds::Integer = 0, residual::Symbol = :factored,
                     complement::Bool = false)::Tuple
    solved = map(point.parts) do part
        there = w === nothing ? nothing : _indexSet(w, part.rows)
        _pointSolve(part.point, part.quadratic,
                    w === nothing ? nothing :
                    w isa AbstractVector ? w[there] : w[there, :];
                    rounds, residual, complement)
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
function _certifiedPointCount(point::_SplitPoint, q::Quadratic)::Tuple
    found = [_certifiedPointCount(part.point, part.quadratic)
             for part in point.parts]
    τ = maximum(last, found)
    return any(isnothing, first.(found)) ? nothing : sum(first.(found)), τ
end

# =============================================================================
# Helpers
# =============================================================================

# Nothing held yet.
_HeldFactor()::_HeldFactor =
    _HeldFactor(Dict{Int, _HeldBasis}(), nothing, nothing, nothing, 0, 0,
                nothing, _HeldFactor[])

# The dimension of q's equalities' subspace, and the number of its stored
# columns that are not equalities'.
_freeRows(q::Quadratic)::Int =
    q.n - sum(g -> g.hard ? size(g.U, 2) : 0, something(q.lowRank, ());
              init = 0)
_storedColumns(q::Quadratic)::Int =
    sum(g -> g.hard ? 0 : size(g.U, 2), something(q.lowRank, ()); init = 0)

# Whether q's arrays are on a device.
_isOnDevice(q::Quadratic)::Bool = _isOnDevice(_prototype(q))

# q's diagonal on the host (zeros where it has none), and where q's arrays
# are; a real vector over q's rows as a point takes it (a host Vector of
# its own on the host, the device's array where it has the real type).
(_hostDiagonal(q::Quadratic{T})::Vector{real(T)}) where {T} =
    q.D === nothing ? zeros(real(T), q.n) : Vector{real(T)}(Array(q.D.diag))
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
    TW = extendedType(T)
    # (On a device without centres: b as it is, where it is.)
    if _isOnDevice(q) && q.offsets === nothing
        return q.b === nothing ? fill!(similar(_prototype(q), T, q.n), 0) :
               eltype(q.b) === T ? q.b : T.(q.b)
    end
    h = q.b === nothing ? zeros(TW, q.n) : TW.(Array(q.b))
    if q.offsets !== nothing
        for part in q.offsets
            h .+= TW.(Array(part.d)) .* TW.(Array(part.o))
        end
    end
    return _movedTo(_prototype(q), T.(h))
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
# (A host array as an Array, as the records were made; a device's as it is.)
_inKind(X::AbstractArray, Y::AbstractArray)::AbstractArray =
    _isOnDevice(X) ? Y : Array(Y)

# A setup in the basis of a point's pointwise factorization: Q̃_E = T⁻¹Q_E
# and Ũ = T⁻¹[F′ U′] over the rows, with T_E as it is (Q̃_E T_E = Ũ still).
# On pairs T is unitary and Q̃_E is as orthonormal as Q_E.
function _inFactorBasis(setup::_ColumnFactor{T, RealT, TW},
                        pointwise::NamedTuple
                        )::_ColumnFactor{T, RealT, TW} where {T, RealT, TW}
    inT(X) = _isOnDevice(X) ? X : Matrix{T}(X)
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
    root(c::Int)::Int = (while link[c] != c; c = link[c]; end; c)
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
