# The merged solve: the columns' factor, read off their basis.

# The factor for a form: the caller's held one where it is of the same
# columns, else made (and held); or why there is none. The same columns:
# the package's own array of the held basis's unit columns, or, where the
# package folds nothing, stored columns that differ in no bit
# (`_changedColumns`), unless the package brought them to one by powers of
# two first (`_evenColumns`, which reads the cores too).
function _columnFactor(held::Union{Nothing, _HeldFactor}, form::NamedTuple,
                       one::Quadratic{T}; passes::Integer = 1
                       )::Union{Symbol, _ColumnFactor} where {T}
    hasproperty(form, :sets) && return _setsFactor(held, form, one.n, T; passes)
    size(form.U′, 2) == 0 && return _madeFactor(form, one.n, T; passes)
    U = first(one.lowRank).U
    plain = form.columns === nothing && eltype(U) === T &&
            (U isa Matrix || _isOnDevice(U)) && _evenColumns(one) === one
    if held !== nothing && held.setup !== nothing
        setup = held.setup
        same = form.columns !== nothing ? form.columns === setup.columns :
               plain && setup.given !== nothing &&
               size(setup.given) == size(U) &&
               !any(_changedColumns(U, setup.given))
        same && (held.served += 1; return setup)
    end
    setup = _madeFactor(form, one.n, T; passes,
                        given = held !== nothing && plain ? copy(U) : nothing)
    setup isa Symbol ||
        held === nothing || (held.setup = setup; held.made += 1)
    return setup
end

# The factor for the form of groups in sets that share no row: each set's
# own, held with the set or made, placed on its rows, the equalities'
# columns of all the sets first. Q_E's columns of different sets share no
# row, T_E is each set's on its columns, and the whole is the factor of all
# the columns as `_madeFactor` would make it, at the sets' cost. The
# caller's holds it while every set's own serves.
function _setsFactor(held::Union{Nothing, _HeldFactor}, form::NamedTuple,
                     n::Int, ::Type{T}; passes::Integer = 1
                     )::Union{Symbol, _ColumnFactor} where {T}
    TW, RealT = extendedType(T), real(T)
    made = NamedTuple[]
    for (c, set) in enumerate(form.sets)
        own = held === nothing ? nothing : held.parts[c]
        if own !== nothing && size(set.form.U′, 2) == 0
            # (A set of equalities alone: its factor held while they stay,
            # `_oneForm`.)
            if own.setup === nothing
                own.setup = _madeFactor(set.form, set.one.n, T; passes)
                own.made += 1
            else
                own.served += 1
            end
            setup = own.setup
        else
            setup = _columnFactor(own, set.form, set.one; passes)
        end
        setup isa Symbol && return setup
        push!(made, (; setup, set.rows))
    end
    if held !== nothing && held.setup !== nothing &&
       held.setup.sets !== nothing && length(held.setup.sets) == length(made) &&
       all(c -> held.setup.sets[c].setup === made[c].setup, eachindex(made))
        held.served += 1
        return held.setup
    end
    p = sum(set -> set.setup.p, made)
    k = sum(set -> size(set.setup.QE, 2), made)
    like = first(made).setup.QE
    QE = fill!(similar(like, T, n, k), 0)
    U, TE = fill!(similar(like, T, n, k), 0), zeros(T, k, k)
    TEw, φ = zeros(TW, k, k), zeros(TW, p)
    leverage = fill!(similar(like, RealT, n), 0)
    order, placed = Int[], NamedTuple[]
    hard, soft = 0, p
    for (; setup, rows) in made
        own = setup.p
        more = size(setup.QE, 2) - own
        columns = [hard .+ (1:own); soft .+ (1:more)]
        there = (_indexSet(QE, rows), _indexSet(QE, columns))
        QE[there...] = setup.QE
        U[there...] = setup.U
        TE[columns, columns] .= setup.TE
        TEw[columns, columns] .= setup.TEw
        φ[hard .+ (1:own)] .= setup.φ
        _writeEntries!(leverage, rows, setup.leverage)
        append!(order, (soft - p) .+ setup.order)
        push!(placed, (; setup, rows, columns))
        hard, soft = hard + own, soft + more
    end
    rungs = unique(set.setup.rung for set in made)
    setup = _ColumnFactor{T, RealT, TW}(
        n, p, order, U, QE, TE, TEw, φ, leverage, nothing, nothing,
        length(rungs) == 1 ? only(rungs) : :mixed, nothing, placed,
        [(set.rows, set.columns) for set in placed])
    held === nothing || (held.setup = setup; held.made += 1)
    return setup
end

# The factor of a form's unit columns, the equalities' first:
# Q_E = [F′ U′]T_E⁻¹ with the basis's own order and factor (`_basisFactor`),
# by one triangular solve over the rows (`_rightSolve`); with `passes` = 2, a
# Gram matrix of Q_E and its Cholesky factor after it. Where the basis has
# no factor: without equalities, Cholesky QR twice of the columns as they
# stand, or Householder's reflections; with them, none (:equalities).
function _madeFactor(form::NamedTuple, n::Int, ::Type{T};
                     passes::Integer = 1, given = nothing
                     )::Union{Symbol, _ColumnFactor} where {T}
    TW = extendedType(T)
    m = size(form.U′, 2)
    p = form.F === nothing ? 0 : size(form.F, 2)
    # (No column at all: a pointwise part alone.)
    p + m == 0 && return _ColumnFactor{T, real(T), TW}(
        n, 0, Int[], similar(form.U′, T, n, 0), similar(form.U′, T, n, 0),
        zeros(T, 0, 0), zeros(TW, 0, 0), zeros(TW, 0),
        fill!(similar(form.U′, real(T), n), 0), nothing, given, :basis,
        nothing, nothing, _NO_PARTS)
    found = _basisFactor(form, T)
    if found === nothing
        p == 0 || return :equalities
        order, φ = collect(1:m), zeros(TW, 0)
        U = _onAllRows(form.U′, form.rows, n)
        made = _choleskyQR(U, 2)
        QE, TE = made === nothing ? _householderQR(U) : made
        rung = made === nothing ? :householder : :cholQR2
        size(TE, 1) == size(TE, 2) ||
            error("the basis has more columns than rows")
    else
        columns, TE, order, φ = found
        U = _onAllRows(columns, form.rows, n)
        QE, rung = _rightSolve(U, TE), :basis
        for _ in 2:passes
            R, definite = _upperCholesky(_onHost(multiply(QE', QE)))
            definite || break
            QE, TE = _rightSolve(QE, R), multiply(R, TE)
        end
    end
    return _ColumnFactor{T, real(T), TW}(
        n, p, order, U, QE, TE, TW.(TE), φ, vec(sum(abs2, QE; dims = 2)),
        form.columns, given, rung, nothing, nothing, _NO_PARTS)
end

# What the package's basis has of a form's unit columns, the equalities'
# first: the columns in the basis's order, the factor T_E with
# [F′ U′] = Q T_E and Q orthonormal to the rounding of the Gram matrix's
# Cholesky factorization (T_E = Lᴴ times the columns' norms, L the factor
# of the unit Gram matrix that the basis took its columns by,
# `_ColumnBasis.L` and `order`), the form's columns in that order, and the
# equalities' offsets on their unit columns. A group that the package folds
# nothing of has no basis: its columns are all apart, from the equalities'
# too, and the same factorization of their Gram matrix, the equalities'
# first and then the stiffest, takes them all (`_takeApart`, as `_allApart`
# runs it). Nothing where the factor does not cover the columns, or an
# equality's column has left the basis.
function _basisFactor(form::NamedTuple, ::Type{T}
                      )::Union{Nothing, Tuple} where {T}
    TW = extendedType(T)
    m, r = size(form.U′, 2), size(form.C, 1)
    p = form.F === nothing ? 0 : size(form.F, 2)
    if form.full !== nothing
        full = form.full
        order, L = full.order, full.L
        hard = full.own .> r
        (length(order) == p + m && count(hard) == p &&
         all(hard[order[1:p]])) || return nothing
        scales = _unitScales(full)
        norms = _gramNorms(full.gram) .* scales
        stacked = p == 0 ? form.U′ : form.fullColumns()
        mine = findall(!, hard)
        soft = [findfirst(==(a), mine) for a in order[p+1:end]]
        φ = TW.(scales[order[1:p]]) .* TW.(full.β[order[1:p]])
    else
        keep = [j for j in 1:r if !iszero(form.gram[j, j])]
        index = [r+1:r+p; keep]
        G = form.gram[index, index]
        lengths = _gramNorms(G)
        all(>(0), lengths) || return nothing
        own = G[p+1:end, p+1:end]
        stiffest = isempty(keep) ? Int[] :
                   sortperm(_stiffnesses(
                       _columnWeights(own, form.C[keep, keep]), own);
                            rev = true)
        taken = _takeApart(G, lengths, Int[], zeros(T, 0, 0),
                                [1:p; p .+ stiffest])
        order, L = taken.order, taken.L
        (isempty(taken.folded) && length(order) == p + m &&
         all(<=(p), order[1:p])) || return nothing
        scales = inv.(2 .* _columnScales(G))
        norms = lengths .* scales
        stacked = p == 0 ? form.U′ :
                  hcat(_scaledColumns(form.F, scales[1:p]), form.U′)
        soft = order[p+1:end] .- p
        φ = TW.(scales[order[1:p]]) .* TW.(form.φ[order[1:p]])
    end
    (size(L) == (p + m, p + m) && all(isfinite, L)) || return nothing
    inOrder = stacked isa Array ? stacked[:, order] :
              stacked[:, _indexSet(stacked, order)]
    return inOrder, Matrix(L') .* transpose(norms[order]), soft, φ
end

# W = R̃CR̃ᴴ and f = R̃Cβ̃ in the wide type, in the factor's order, summed
# over the entries of R̃ and C that are not zero (the package's `_wideCore`,
# the first half of `_decomposedForm`: the sizes of the terms go with them,
# and an entry is zero where it is so to the rounding of its sum or of the
# coefficients of the columns that left the basis).
function _factorCore(form::NamedTuple, setup::_ColumnFactor, ::Type{T}
                     )::Tuple where {T}
    TW = extendedType(T)
    isempty(setup.order) && return zeros(TW, 0, 0), zeros(TW, 0)
    if hasproperty(form, :sets)
        # (Each set's core on its own columns: W is their blocks.)
        cores = [_factorCore(set.form, setup.sets[c].setup, T)
                 for (c, set) in enumerate(form.sets)]
        return _blockDiagonal(TW, first.(cores)), reduce(vcat, last.(cores))
    end
    W, f, _ = _extended(real(T)) do
        _wideCore(T, form.R̃, form.β̃, form.C, form.left, form.rounding)
    end
    o = setup.order
    return W[o, o], f[o]
end

# =============================================================================
# Helpers
# =============================================================================

# A factor of its arrays' types, without its host copies yet.
function _ColumnFactor{T, RealT, TW}(
        n, p, order, U::AbstractMatrix{T}, QE::AbstractMatrix{T}, TE, TEw,
        φ, leverage::AbstractVector{RealT}, columns, given, rung, base, sets,
        parts)::_ColumnFactor{T, RealT, TW} where {T, RealT, TW}
    return _ColumnFactor{T, RealT, TW, typeof(U), typeof(QE),
                         typeof(leverage)}(
        n, p, order, U, QE, TE, TEw, φ, leverage, columns, given, rung,
        base, sets, parts, Ref{Any}(nothing), Ref{Any}(nothing))
end

const _NO_PARTS = Tuple{Vector{Int}, Vector{Int}}[]

# A host setup's columns [F′ U′] with their adjoint laid out, for the
# products in the wide type (the package's kernel of which is the host's).
function _hostColumns(setup::_ColumnFactor{T})::NamedTuple where {T}
    if setup.wide[] === nothing
        U = setup.U isa Matrix{T} ? setup.U :
            Matrix{T}(_onHost(setup.U))
        setup.wide[] = (; U, Ut = Matrix(U'))
    end
    return setup.wide[]::@NamedTuple{U::Matrix{T}, Ut::Matrix{T}}
end

# A setup on the host: itself there, and for one on a device its columns
# and its factor brought over, once.
function _hostTwin(setup::_ColumnFactor{T, RealT, TW}
                   )::_ColumnFactor{T, RealT, TW} where {T, RealT, TW}
    _isOnDevice(setup.QE) || return setup
    if setup.twin[] === nothing
        setup.twin[] = _ColumnFactor{T, RealT, TW}(
            setup.n, setup.p, setup.order, Matrix{T}(_onHost(setup.U)),
            Matrix{T}(_onHost(setup.QE)), setup.TE, setup.TEw, setup.φ,
            _onHost(setup.leverage), setup.columns, nothing, setup.rung,
            setup.base,
            setup.sets, setup.parts)
    end
    return setup.twin[]::_ColumnFactor{T, RealT, TW}
end

# A setup's columns for those products: on the host with their adjoint laid
# out (`_hostColumns`), on a device as they are.
_wideColumns(setup::_ColumnFactor)::NamedTuple =
    _isOnDevice(setup.QE) ? (; U = setup.U, Ut = nothing) : _hostColumns(setup)

# Cholesky QR: `passes` Gram matrices, after one with the shift
# s = 11(nm + m(m+1))u‖X‖² where `shifted` (Fukaya et al. 2020, Theorem 3.2's
# shift, with ‖X‖_F² ≥ ‖X‖₂² for ‖X‖₂²: a larger shift only costs the passes
# after it more work, never the factor's accuracy). On the columns at unit
# norms. Returns (Q, T̂), or nothing where a Gram matrix is not positive
# definite in the working precision.
function _choleskyQR(X::AbstractMatrix{T}, passes::Integer;
                     shifted::Bool = false)::Union{Nothing, Tuple} where {T}
    n, m = size(X)
    units = _columnUnits(X)
    Q = X .* transpose(_onDeviceOf(X, units))
    T̂ = Matrix{T}(I, m, m)
    u = _unitRoundoff(T)
    for pass in (shifted ? 0 : 1):passes
        G = _onHost(multiply(Q', Q))
        if pass == 0
            s = 11 * (n * m + m * (m + 1)) * u * real(tr(G))
            G = G + real(T)(s) * I
        end
        R, definite = _upperCholesky(G)
        definite || return nothing
        Q = _rightSolve(Q, R)
        T̂ = multiply(R, T̂)
    end
    return Q, T̂ ./ transpose(units)
end

# Householder's reflections, on the host (LAPACK's, or the generic ones):
# the last rung, which does not fail. Q has min(n, m) columns, T̂ is upper
# trapezoidal. (On a device, CUSOLVER's geqrf would take its place.)
function _householderQR(X::AbstractMatrix{T})::Tuple where {T}
    units = _columnUnits(X)
    Q, R = columnQR(_onHost(X) .* transpose(units))
    return _onDeviceOf(X, Q), R ./ transpose(units)
end

# The rungs in order: (Q, T̂, the rung's name). `from`: the rung to start
# at (:cholQR2, :shiftedCholQR3, :householder), to force one.
function _factorOf(X::AbstractMatrix; from::Symbol = :cholQR2)::Tuple
    if from === :cholQR2
        found = _choleskyQR(X, 2)
        found === nothing || return (found..., :cholQR2)
    end
    if from in (:cholQR2, :shiftedCholQR3)
        found = _choleskyQR(X, 2; shifted = true)
        found === nothing || return (found..., :shiftedCholQR3)
    end
    return (_householderQR(X)..., :householder)
end
