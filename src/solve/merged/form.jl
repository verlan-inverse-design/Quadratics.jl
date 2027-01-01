# The merged solve: a quadratic's groups on the package's basis.

# q's groups on the package's basis (`_reducedForm`). Groups that a block
# joins are one group, beside their equalities as one, their basis made of
# all their columns or kept up from the caller's held one; with the
# quadratic of the one group. Where the groups fall into sets that share no
# row (`_columnSets`) each set has its form on its own rows, and the form is
# the sets' (`sets`), with the blocks of R̃ and C that the count's
# certificate reads. A held basis is for the equalities that it was made
# beside: with others, the caller's bases are dropped.
function _basisForm(q::Quadratic{T},
                    held::Union{Nothing, _HeldFactor} = nothing
                    )::Tuple{NamedTuple, Quadratic{T}} where {T}
    _storedColumns(q) == 0 && return _bareForm(q), q
    sets = _columnSets(q)
    if length(sets) == 1
        held === nothing || held.keys === nothing || _forget!(held, nothing)
        one = _asOneGroup(q)
        return _oneForm(one, held), one
    end
    if held !== nothing && held.keys != sets
        _forget!(held, sets)
        held.parts = [_HeldFactor() for _ in sets]
    end
    made = map(enumerate(sets)) do (c, set)
        one, rows = _setQuadratic(q, set)
        (; form = _oneForm(one, held === nothing ? nothing : held.parts[c]),
         one, rows)
    end
    TW = extendedType(T)
    R̃ = _blockDiagonal(TW, [s.form.R̃ for s in made])
    C = _blockDiagonal(T, [s.form.C for s in made])
    return (; sets = made, R̃, C), q
end

# The form of one group beside its equalities (`one`, as `_asOneGroup` or
# `_setQuadratic` makes it), on the package's basis, held or made.
function _oneForm(one::Quadratic, held::Union{Nothing, _HeldFactor})::NamedTuple
    if held !== nothing
        at = findfirst(g -> g.hard, one.lowRank)
        hard = at === nothing ? nothing :
               (Array(one.lowRank[at].U), Array(one.lowRank[at].β))
        if !isequal(hard, held.beside)
            empty!(held.bases)
            held.beside, held.setup, held.point = hard, nothing, nothing
        end
    end
    _storedColumns(one) == 0 && return _bareForm(one)
    return _reducedForm(one, 1, held === nothing ? nothing : held.bases;
                        host = !_isOnDevice(one))
end

# What a caller holds, dropped for other sets of groups (`keys`).
function _forget!(held::_HeldFactor, keys)::Nothing
    empty!(held.bases)
    held.beside, held.setup, held.point = nothing, nothing, nothing
    held.keys, held.parts = keys, _HeldFactor[]
    return nothing
end

# The direct methods' refusal of a part of A that is not finite
# (`_checkFinite`) for the columns and the cores of a form, where their
# Gram matrix and core are read on the host (`arrays`): the merged solve
# forms no bound of ‖A‖ before its point, and this costs no pass over the
# rows. (The pointwise part's is `_mergedSetup`'s, before a point is made.)
function _checkFiniteForm(arrays...)::Nothing
    all(A -> all(isfinite, A), arrays) || _checkFinite(NaN)
    return nothing
end

# The matrices as the diagonal blocks of one, in the element type S.
function _blockDiagonal(::Type{S}, parts::Vector)::Matrix{S} where {S}
    M = zeros(S, sum(A -> size(A, 1), parts; init = 0),
              sum(A -> size(A, 2), parts; init = 0))
    i, j = 0, 0
    for A in parts
        M[i+1:i+size(A, 1), j+1:j+size(A, 2)] .= A
        i, j = i + size(A, 1), j + size(A, 2)
    end
    return M
end

# The groups `of` as one: their columns side by side on `total` rows, each
# group's on the rows `at(g)` and zero elsewhere, where q's arrays are, with
# the offsets and the cores block by block (U, β, C). (The cores are read
# on the host here: finite, or refused, `_checkFiniteForm`.)
function _stackedGroups(q::Quadratic{T}, of::Vector, total::Int, at::Function
                        )::Tuple where {T}
    like = _prototype(q)
    r = sum(g -> size(g.U, 2), of; init = 0)
    U = fill!(similar(like, T, total, r), 0)
    C, β = zeros(T, r, r), zeros(T, r)
    last = 0
    for g in of
        columns = last+1:last+size(g.U, 2)
        U[_indexSet(U, at(g)), columns] = g.U
        C[columns, columns] .= _onHost(g.C)
        β[columns] .= _onHost(g.β)
        last += size(g.U, 2)
    end
    _checkFiniteForm(C)
    return U, _movedTo(like, β), _movedTo(like, C)
end

# The sets of q's groups (their numbers) that share no row: groups that a
# block joins are in one set, equalities with the groups that they meet. A
# basis of all the columns over all the rows costs the rows times the
# square of all the columns; the sets' own cost each its rows times the
# square of its columns, which is what the package's solve pays, each
# group's basis on its support.
function _columnSets(q::Quadratic)::Vector{Vector{Int}}
    groups = q.lowRank
    link = collect(eachindex(groups))
    root(g::Int)::Int = _findRoot!(link, g)
    first = Dict{Int, Int}()
    for (g, group) in enumerate(groups),
        block in _supportBlocks(q.layout, group.support)

        a, b = root(g), root(get!(first, block, g))
        a == b || (link[max(a, b)] = min(a, b))
    end
    return [[g for g in eachindex(groups) if root(g) == r]
            for r in unique(root.(eachindex(groups)))]
end

# The groups of one set as one group, and its equalities as one after it,
# on the set's rows as one block (as `_asOneGroup` has all the groups on
# every row); with those rows.
function _setQuadratic(q::Quadratic{T}, set::Vector{Int}
                       )::Tuple{Quadratic{T}, Vector{Int}} where {T}
    groups = [q.lowRank[g] for g in set]
    rowsOf(g)::Vector{Int} =
        _supportRows(collect(1:q.n), q.layout, g.support)
    rows = sort!(unique!(reduce(vcat, rowsOf.(groups))))
    at = zeros(Int, q.n)
    at[rows] .= eachindex(rows)
    stacked(of)::Tuple =
        _stackedGroups(q, of, length(rows), g -> at[rowsOf(g)])
    lowRank = LowRank{T}[]
    any(g -> !g.hard, groups) &&
        push!(lowRank, LowRank{T}(stacked([g for g in groups if !g.hard])...))
    if any(g -> g.hard, groups)
        F, φ, _ = stacked([g for g in groups if g.hard])
        push!(lowRank, Equalities(F, φ))
    end
    within(v::AbstractVector)::AbstractVector = v[_indexSet(v, rows)]
    return Quadratic{T}(length(rows);
                        b = q.b === nothing ? nothing : within(q.b),
                        D = within(_rowsDiagonal(q)), lowRank,
                        completeSquares = false), rows
end

# The form of a quadratic without a column that is not an equality's: no
# columns and no core, beside its equalities' columns as stored (none: a
# pointwise part alone), in the shape of `_reducedForm`'s.
function _bareForm(q::Quadratic{T})::NamedTuple where {T}
    TW = extendedType(T)
    n = q.n
    hard = [g for g in something(q.lowRank, ()) if g.hard]
    p = sum(g -> size(g.U, 2), hard; init = 0)
    F, φ, _ = _stackedGroups(
        q, hard, n, g -> _supportRows(collect(1:n), q.layout, g.support))
    gram = Matrix(_onHost(multiply(F', F)))
    _checkFiniteForm(gram)
    return (; U′ = similar(F, T, n, 0), R̃ = zeros(TW, 0, 0),
            β̃ = zeros(TW, 0), C = zeros(T, 0, 0), rows = collect(1:n),
            left = falses(0), rounding = 0, basis = nothing,
            columns = nothing, gram,
            full = nothing, fullColumns = () -> nothing,
            F = p == 0 ? nothing : F, φ = Vector{T}(_onHost(φ)),
            stored = nothing)
end

# q with all its factor groups as one, and all its equalities as one after
# it, on every row of one block: the columns stacked (zero outside each
# group's rows), the cores block by block, so that the package's basis is
# one across the groups, beside all the equalities. q itself where it has
# one group on all its rows and no equalities.
function _asOneGroup(q::Quadratic{T})::Quadratic{T} where {T}
    groups = q.lowRank
    length(groups) == 1 && length(q.layout.sizes) == 1 &&
        size(only(groups).U, 1) == q.n && q.rules === nothing && return q
    stacked(of)::Tuple = _stackedGroups(
        q, of, q.n,
        g -> _supportRows(collect(1:q.n), q.layout, g.support))
    lowRank = LowRank{T}[LowRank{T}(stacked([g for g in groups
                                             if !g.hard])...)]
    if any(g -> g.hard, groups)
        F, φ, _ = stacked([g for g in groups if g.hard])
        push!(lowRank, Equalities(F, φ))
    end
    return Quadratic{T}(q.n; b = q.b === nothing ? nothing :
                                 _isOnDevice(q) ? q.b : Array(q.b),
                        D = _rowsDiagonal(q), lowRank,
                        completeSquares = false)
end

# Group g of q on its basis (`_groupBasis!`, as `_onColumnBasis` makes it),
# its unit columns U′ on the group's rows, the coefficients R̃ and offsets β̃
# in the wide type, the stored core C; a group with nothing folded is its
# own columns at unit norms (the zero ones left out).
#
# `holds`: the package's held bases by the group's number, kept up here as
# `_onColumnBasis` keeps them up for a caller that assembles its quadratic
# again and again (`SolveSetup`); nothing for a basis made of all the
# columns. With the form: the `basis` itself (nothing where nothing is
# folded), its unit columns as the package handed them (`columns`: the same
# array from point to point while a held basis serves) and the group's Gram
# matrix on the host (the columns' factor is read off them, `_basisFactor`);
# and for a group with equalities beside it, their columns F and offsets φ
# and the basis that has them, `full`, of whose columns the group's are
# those that are not the equalities' (`fullColumns()`: its unit columns);
# and the group's columns as the basis was made of them (`stored`: the
# count's certificate measures what the basis leaves of them,
# `_basisErrors`). `host` = false leaves the arrays over the rows (U′, F,
# the full columns) where the quadratic's are, for a solve that works there
# (on a device).
function _reducedForm(q::Quadratic{T}, g::Integer,
                      holds::Union{Nothing, Dict} = nothing;
                      host::Bool = true)::NamedTuple where {T}
    TW = extendedType(T)
    qe = _evenColumns(q)
    group = qe.lowRank[g]
    beside = _equalitiesBeside(qe)[g]
    hold = _heldFor(holds, g, group)
    # (The Gram matrix, core and offsets on the host, as the package's
    # callers hand them to `_groupBasis!`; of a held basis, the products of
    # the columns known to change and which of the others did.)
    part = Tuple(a isa AbstractArray ? _onHost(a) : a
                 for a in _basisParts(qe, g, beside, hold, nothing))
    C = Matrix(part[end-1])
    # (The Gram matrix, or of a held basis the products of the columns that
    # changed, and the core: finite, or refused.)
    _checkFiniteForm(part[1], C)
    β = Vector(part[end][axes(C, 1)])
    # (As `_onColumnBasis` chooses the groups it reads: one column alone is
    # read where equalities stand beside it.)
    found = size(group.U, 2) + length(beside) > 1 ?
            _groupBasis!(holds, g, hold, qe, beside, part) : nothing
    gram = hold === nothing ? Matrix(part[1]) : hold.gram
    rows = _supportRows(collect(1:q.n), q.layout, group.support)
    # The equalities beside the group, for a solve on S: their columns on
    # the group's rows and their offsets (nothing for none), and the basis
    # that has them (`full`, with its unit columns where asked for).
    rowsArray(X::AbstractMatrix)::AbstractMatrix = host ? _onHost(X) : X
    F = isempty(beside) ? nothing :
        rowsArray(_equalityColumns(qe, group, beside))
    φ = Vector(part[end][size(C, 1)+1:end])
    if found === nothing
        keep = [j for j in axes(group.U, 2) if !iszero(gram[j, j])]
        units = _unitScales(gram)[keep]
        U′ = !host ? group.U[:, _indexSet(group.U, keep)] .*
                     _deviceRow(group.U, units) :
             group.U isa Matrix ? _scaledColumns(group.U, keep, units) :
             Matrix(group.U[:, keep]) .* transpose(units)
        R̃ = zeros(TW, length(keep), size(group.U, 2))
        for (a, j) in enumerate(keep)
            R̃[a, j] = inv(TW(units[a]))
        end
        return (; U′, R̃, β̃ = TW.(β), C, rows, left = falses(size(C, 1)),
                rounding = 0, basis = nothing, columns = nothing, gram,
                full = nothing, fullColumns = () -> nothing, F, φ,
                stored = group.U)
    end
    alone, U′, basis = found
    R̃, β̃ = _onUnitColumns(TW, alone, basis, β)
    # What `_foldedGroup` passes `_decomposedForm`: the columns that left the
    # basis, and the rounding of their coefficients.
    left = .!insorted.(axes(C, 1), Ref(sort(alone.own)))
    rounding = _leftRounding(T, length(basis.own))
    # (On the host the columns are the package's own array, which nothing
    # writes: no copy.)
    fullColumns()::AbstractMatrix = rowsArray(_unitColumns(group.U, basis))
    return (; U′ = !host || U′ isa Matrix ? U′ : Matrix(U′), R̃, β̃, C, rows,
            left, rounding, basis = alone, columns = U′, gram, full = basis,
            fullColumns, F, φ, stored = group.U)
end

# The columns `keep` of a host matrix, each times its scale: one array over
# the rows (the columns taken first and scaled then are two more).
_scaledColumns(U::Matrix, keep::Vector{Int}, scales::Vector)::Matrix =
    (keep == axes(U, 2) ? U : view(U, :, keep)) .* transpose(scales)
