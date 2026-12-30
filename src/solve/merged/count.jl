# The merged solve: the counts at a point and their certificates.

# The count of A's negative eigenvalues at the point (on the equalities'
# subspace): those of I + Ŝ and of the raised rows' K, each by the
# package's inertia in the wide type (`hermitianInertia`); none of I + Ŝ
# where its Cholesky factorization in the working precision went through.
# Not certified (`_pointCounter`'s counts are).
function _pointCount(point::_FactoredPoint)::Int
    small = point.small
    count = small.definite ? 0 : hermitianInertia(_wideSystem(small))[2]
    point.correction === nothing && return count
    return count + hermitianInertia(point.correction.K)[2]
end

# The certified counts of a point, for a solve's status: σ ↦ the count of
# A's eigenvalues below σ on the equalities' directions (`_Count`: its
# value with the bounds that are certified), for the quadratic as given.
# `escalate` = false at a call: by what the point at hand has alone.
#
# In turn: what the quadratic's parts say by themselves (`_definiteFloor`:
# a positive diagonal beside cores that are not indefinite has no eigenvalue
# below its least entry, and nothing is computed); the point's own
# certificate (`_countModel`, `_modelCount`); and where that leaves the
# count open, the quadratic formed densely in the wide type where its
# subspace is small enough (`_DENSE_ROWS`), or for a shift the point at the
# shifted diagonal (`_shiftedCount`). `amplification`: the bound of a point
# made for a shift; `interval`: where given, it takes what the certificate
# kept clear of eigenvalues about zero, in the factor's scaled coordinates
# (zero where the parts say it, and as it was where there is none).
function _pointCounter(point::_FactoredPoint, q::Quadratic;
                       amplification::Real = 16,
                       interval::Union{Nothing, Base.RefValue{Float64}} =
                           nothing)::Function
    q = _workingQuadratic(q)
    free = _directionCount(q)
    floor = _definiteFloor(point, q)
    floor === nothing || interval === nothing || (interval[] = 0.0)
    model, dense = Ref{Any}(missing), Ref{Any}(missing)
    function densely(σ::Real)::Union{Nothing, _Count}
        free <= _DENSE_ROWS || return nothing
        if dense[] === missing
            host = _isOnDevice(q) ? _movedTo(eltype(q)[], q) : q
            made = _densePoint(host; conditioned = false)
            dense[] = made === nothing ? nothing : _pointCounter(made, host)
        end
        return dense[] === nothing ? nothing : dense[](σ)
    end
    function counted(σ::Real; escalate::Bool = true)::_Count
        floor !== nothing && σ <= floor && return _Count(0)
        if model[] === missing
            model[] = _countModel(point)
            model[] === nothing || interval === nothing ||
                (interval[] = model[].c)
        end
        found = model[] === nothing ? nothing : _modelCount(model[], σ)
        open = _Count(0, 0, free)
        found === nothing || !_decides(found, σ) || return found
        escalate || return something(found, open)
        # (Taken again by the dense solve in the wide type: a count formed
        # again, as the bordered systems name theirs.)
        further = densely(σ)
        further === nothing ||
            (further = _Count(further.value, further.low, further.high, 1))
        further === nothing && !iszero(σ) &&
            (further = _shiftedCount(point, σ; amplification))
        return something(further, found, open)
    end
    return counted
end

# Whether a count below σ says what a status asks of it: at zero the count
# itself, and at a shift whether any eigenvalue lies below it.
_decides(count::_Count, σ::Real)::Bool =
    iszero(σ) ? _isCertain(count) : _noneBelow(count) || _someBelow(count)

# The certified count of A's negative eigenvalues at a point of q, or
# nothing where no certificate holds (`_pointCounter`'s count at zero), with
# the interval that the point's own certificate kept clear of eigenvalues
# about zero (Inf where it has none); and for a point in factored form, by
# that certificate alone.
function _certifiedPointCount(point::_FactoredPoint, q::Quadratic)::Tuple
    interval = Ref(Inf)
    counted = _pointCounter(point, q; interval)(0)
    return _certainValue(counted), interval[]
end
function _certifiedPointCount(point::_FactoredPoint)::Tuple
    model = _countModel(point)
    model === nothing && return nothing, Inf
    counted = _modelCount(model, 0)
    return counted === nothing ? nothing : _certainValue(counted), model.c
end
_certifiedPointCount(point, q::Quadratic)::Tuple =
    (_certainValue(_pointCounter(point, q)(0)), 0.0)

# The least entry of the diagonal where the quadratic's parts say that A has
# no eigenvalue below it: a diagonal alone (no couplings) whose entries are
# all positive, beside cores none of which has a negative eigenvalue
# (`_isSemidefinite`): then A ⪰ D on every subspace, as given, whatever the
# columns. Nothing otherwise.
function _definiteFloor(point::_FactoredPoint{T, RealT},
                        q::Quadratic)::Union{Nothing, RealT} where {T, RealT}
    (point.pointwise === nothing && q.couplings === nothing &&
     q.rules === nothing) || return nothing
    least = minimum(point.d)
    least > 0 || return nothing
    all(g -> g.hard || _isSemidefinite(Matrix(_onHost(g.C))),
        something(q.lowRank, ())) || return nothing
    return least
end

# Whether a core certainly has no negative eigenvalue: a diagonal one by its
# entries, and any other where its factorization certifies it positive
# definite as it is stored (`_certified`).
function _isSemidefinite(C::Matrix)::Bool
    isempty(C) && return true
    all(isfinite, C) || return false
    if all(iszero(C[i, j]) for j in axes(C, 2), i in axes(C, 1) if i != j)
        return all(c -> iszero(imag(c)) && real(c) >= 0, diag(C))
    end
    ishermitian(C) || return false
    F = _factorLBLt(C)
    return F.inertia[2] == 0 && F.inertia[3] == 0 && _certified(C, F)
end

# =============================================================================
# The point's certificate
# =============================================================================

# What the certificate of a point's counts stands on, or nothing where it
# has none. With D̂ ≻ 0 and the rows raised as columns of their own, the
# quadratic that the point holds is
#
#     A_h = D̂ + [U′ E_S] diag(W, −Δ) [U′ E_S]ᴴ,
#
# and its count on the equalities' directions is the inertia of
# I + T₂₂ diag(W, −Δ) T₂₂ᴴ for D̂^(-1/2)[F′ U′ E_S] = QT with Q orthonormal
# (Sylvester; the block of the columns that are not the equalities'). The
# factor at hand is T = R diag(T_E, I), R the Cholesky factor of the Gram
# matrix of D̂^(-1/2)[Q_E E_S] in the working precision, whose leading block
# is the point's own T_D (no Gram matrix is taken again: the raised rows'
# block is completed from their rows of Q_E), and for it
# Q = D̂^(-1/2)[F′ U′ E_S]T⁻¹ has QᴴQ = I + Ψ, Ψ = R⁻ᴴ(G − RᴴR)R⁻¹ with G
# that Gram matrix of the exact Q_⋆ = [F′ U′]T_E⁻¹: the count is then that
# of the matrix above plus one within τ = ψ/(1 − ψ) of zero, ψ ≥ ‖Ψ‖
# (Ostrowski's theorem and Weyl's).
#
# G − RᴴR is bounded by its roundings entry by entry: the triangular solve
# that made Q_E (row by row within γ_k|q||T_E||T_E⁻¹|: Higham, Theorem 8.5),
# the Gram matrix's sums and scalings (γ_{n+4}P, P = |X̃|ᴴ|X̃| for
# X̃ = D̂^(-1/2)[Q_E E_S]), and the factorization's backward error (the
# package's `_eliminationConstant` times |Rᴴ||R|); and Ψ by |Z|ᴴ(that
# bound)|Z| with Z an approximate inverse of R in the wide type (Neumann
# for what it lacks). Entry by entry, so that a diagonal graded over many
# decades costs the bound nothing. P is taken from the columns' lengths in
# the factor, P_ab ≤ ‖x̃_a‖‖x̃_b‖ (Cauchy and Schwarz; zero between columns
# that share no row), which costs nothing over the rows, and with `exact`
# as the product itself, one pass over them, where the first does not reach.
#
# The quadratic as given differs from A_h by what the basis left of its
# columns and by what the core's formation rounded or took for zero. The
# core's part is entry by entry in the bound of the matrix's formation
# (`_coreBound`). The basis's is a change of A_h whose norm in the scaled
# coordinates is at most η (`_basisInterval`). So the count of the
# quadratic as given lies between those of the matrix less c and plus c,
# c = η + (1 + η)τ, each certified for every matrix within the bounds of
# its formation (`_modelCount`: the counts at the two ends, and none where
# they differ). `extra`: a further change of that norm, the rounding of a
# shifted diagonal.
#
# For a factor read off the basis in one pass, with the point's factor
# Cholesky's own, without couplings, and with every equality's column in
# the basis as it is given (a folded one would tilt the subspace). The
# norms are computed in floating point, with a margin of 1e-6.
function _countModel(point::_FactoredPoint{T, RealT, TW};
                     exact::Bool = false, extra::Float64 = 0.0
                     )::Union{Nothing, NamedTuple} where {T, RealT, TW}
    (; setup, d, d̂, raised, small, form) = point
    (setup.rung === :basis && form !== nothing &&
     point.pointwise === nothing && point.done.factor === :held) ||
        return nothing
    u, uw = _boundRoundoff(T), _wideRoundoff(TW)
    n, p, k, s = setup.n, setup.p, size(setup.QE, 2), length(raised)
    m = k - p
    margin = 1 + 1e-6
    sums = _γ(n + 4, u)
    sums < 1 / 4 || return nothing
    factoring = Float64(_eliminationConstant(RealT, k + s))
    # R, from the point's own factor.
    dS, d̂S = _entriesAt(d, raised), _entriesAt(d̂, raised)
    G = zeros(T, k, s)
    s > 0 && k > 0 &&
        (G .= Matrix(_gatheredRows(setup.QE, raised)') ./ transpose(d̂S))
    R = Matrix{T}(I, k + s, k + s)
    R[1:k, 1:k] .= small.TD
    if s > 0
        across = k == 0 ? G :
                 solveTriangular(small.TD, G; upper = true, adjoint = true)
        rest = Matrix{T}(Diagonal(inv.(d̂S)))
        k == 0 || (rest .-= multiply(across', across))
        corner, definite = _upperCholesky(hermitianPart(rest))
        definite || return nothing
        R[1:k, k+1:end] .= across
        R[k+1:end, k+1:end] .= corner
    end
    # |G − RᴴR| entry by entry, G the Gram matrix of the exact Q_⋆: with
    # M = |T_E||T_E⁻¹| on the columns of Q_E,
    # γ_k(MᴴP + PM) + γ_k²MᴴPM + γ_{n+4}P + (the factorization's)|Rᴴ||R|.
    P = zeros(k + s, k + s)
    if exact
        absX = abs.(setup.QE ./ sqrt.(d̂))
        P[1:k, 1:k] .= Float64.(_onHost(multiply(absX', absX)))
    else
        lengths = [Float64(norm(view(small.TD, :, a))) for a in 1:k] .*
                  sqrt((1 + factoring) / (1 - sums))
        P[1:k, 1:k] .= lengths .* transpose(lengths)
        if sum(part -> length(last(part)), setup.parts; init = 0) == k
            together = falses(k, k)
            for (_, columns) in setup.parts
                together[columns, columns] .= true
            end
            P[1:k, 1:k] .*= together
        end
    end
    P[1:k, k+1:end] .= Float64.(abs.(G))
    P[k+1:end, 1:k] .= Float64.(abs.(G))'
    for j in 1:s
        P[k+j, k+j] = Float64(inv(d̂S[j]))
    end
    P .*= margin * (1 + _γ(n + 2, u))
    M = zeros(k + s, k + s)
    if k > 0
        # (|T_E⁻¹| from the inverse as computed, X̂, and what it lacks:
        # T_E⁻¹ = X̂(T_E X̂)⁻¹, so that |T_E||T_E⁻¹| is within the largest
        # row sum of |T_E||X̂| times ρ/(1 − ρ) of it in every entry, ρ the
        # largest row sum of |I − T_E X̂|.)
        inverse = solveTriangular(setup.TE, Matrix{T}(I, k, k); upper = true)
        held = multiply(Float64.(abs.(setup.TE)), Float64.(abs.(inverse)))
        size_ = opnorm(held, Inf)
        ρ = opnorm(Float64.(abs.(I - multiply(setup.TE, inverse))), Inf) +
            _γ(k + 1, u) * (size_ + 1)
        ρ < 1 / 2 || return nothing
        M[1:k, 1:k] .= margin .* (held .+ size_ * ρ / (1 - ρ))
    end
    γk = _γ(k, u)
    sizeR = margin .* Float64.(abs.(R))
    MP = multiply(M', P)
    B = γk .* (MP .+ MP') .+ γk^2 .* multiply(MP, M) .+ sums .* P .+
        factoring .* multiply(sizeR', sizeR)
    Rw = TW.(R)
    Z = solveTriangular(Rw, Matrix{TW}(I, k + s, k + s); upper = true)
    left = _normAbove(Matrix{TW}(I, k + s, k + s) - multiply(Rw, Z), uw) +
           _γ(k + s + 1, uw) * _normAbove(R, u) * _normAbove(Z, uw)
    left < 1 || return nothing
    absZ = margin .* Float64.(abs.(Z))
    ψ = margin * opnorm(multiply(multiply(absZ', B), absZ), Inf) /
        (1 - left)^2
    ψ < 1 / 2 || return nothing
    τ = ψ / (1 - ψ)
    η = _basisInterval(point, ψ)
    η === nothing && return nothing
    # The matrix in the wide type, and the bounds of its formation.
    lo = p+1:k+s
    Rlo, TE22 = R[lo, lo], setup.TE[p+1:k, p+1:k]
    core = zeros(TW, m + s, m + s)
    core[1:m, 1:m] .= _wideCongruence(TE22, small.W)
    δ = TW.(d̂S) .- TW.(dS)
    for j in 1:s
        core[m+j, m+j] = -δ[j]
    end
    Hm = Matrix{TW}(I, m + s, m + s) .+ _wideCongruence(Rlo, core)
    absR, absT = _magnitudes(Rlo), _magnitudes(TE22)
    formed = zeros(m + s, m + s)
    sized(A::Matrix, B::Matrix)::Matrix = multiply(multiply(A, B), A')
    formed[1:m, 1:m] .= _γ(2m + 2, uw) .* sized(absT, _magnitudes(small.W)) .+
                        sized(absT, _coreBound(form, setup.order, small.W, T))
    E = (_γ(2 * (m + s) + 2, uw) .* sized(absR, _magnitudes(core)) .+
         sized(absR, formed)) .* (1 + _γ(2 * (m + s) + 2, u))
    return (; Hm, E, c = η + extra + (1 + η + extra) * τ, τ,
            least = Float64(minimum(d̂)), uw, ends = Ref{Any}(nothing))
end

# The count of A's eigenvalues below σ from a point's certificate, or
# nothing where it says none. Every matrix that the quadratic as given may
# be in the scaled coordinates is the model's, within the bounds of its
# formation, plus a change of norm c at the most; and a shift is one more,
# of its size over the least entry of D̂, in its own direction only. So the
# count below zero lies between those of the model plus c and less c; below
# a positive shift, between that below zero and the model's less
# c + σ/min d̂; and below a negative one, between the model's plus as much
# and that below zero. Each end is the package's certified count of the
# model so moved, for every matrix within its formation's bounds
# (`_countWithin`), with what the move rounds on the diagonal. The columns'
# span has directions beside it wherever the rows outnumber the columns, on
# which the scaled quadratic is one: an end at one or beyond says nothing.
function _modelCount(model::NamedTuple, σ::Real)::Union{Nothing, _Count}
    (; Hm, E, c, τ, least, uw, ends) = model
    TW = eltype(Hm)
    function moved(by::Float64)::_Count
        H = copy(Hm)
        rounding = zeros(size(H, 1))
        for i in axes(H, 1)
            H[i, i] += real(TW)(by)
            rounding[i] = 2uw * (abs(Float64(real(H[i, i]))) + abs(by))
        end
        within(z::AbstractVector)::AbstractVector =
            multiply(E, z) .+ rounding .* z
        return _countWithin(H, within)
    end
    c < 1 || return nothing
    ends[] === nothing && (ends[] = (moved(c).low, moved(-c).high))
    low, high = ends[]
    if !iszero(σ)
        shifted = c + (1 + 1e-6) * (1 + τ) * abs(Float64(σ)) / least
        shifted < 1 || return nothing
        σ > 0 ? (high = moved(-shifted).high) : (low = moved(shifted).low)
    end
    low <= high || return nothing
    return _Count(low, low, high)
end

# The count below a shift by the point at the shifted diagonal, on the same
# factor: the point's own certificate there, with the rounding of the
# shifted entries as a change of the scaled quadratic (each is within one
# rounding of its own size, over its entry of D̂). Nothing where no point is
# made there or its certificate says none.
function _shiftedCount(point::_FactoredPoint{T, RealT}, σ::Real;
                       amplification::Real = 16
                       )::Union{Nothing, _Count} where {T, RealT}
    point.pointwise === nothing || return nothing
    shifted = point.d .- RealT(σ)
    at = _factoredPoint(point.setup, shifted, point.small.W, point.f;
                        amplification, form = point.form)
    at isa Symbol && return nothing
    rounding = _unitRoundoff(RealT) * (1 + 1e-6) *
               Float64(maximum(abs.(shifted) ./ at.d̂))
    model = _countModel(at; extra = rounding)
    return model === nothing ? nothing : _modelCount(model, 0)
end

# What the core's formation may have changed of W = R̃CR̃ᴴ, entry by entry,
# in the factor's order: the rounding of its sums in the wide type, and for
# an entry that the package took for zero (`_wideCore`: one within the
# rounding of its sum, or of the coefficients of the columns that left the
# basis) what it may have been, by the sizes of its terms as `_wideCore`
# has them.
function _coreBound(form::NamedTuple, order::Vector{Int}, W::Matrix{TW},
                    ::Type{T})::Matrix{Float64} where {T, TW}
    terms, cleared = _coreSizes(form, T)
    uw = _wideRoundoff(TW)
    r = size(form.C, 1)
    return (1 + 1e-6) .* (_γ(2r + 2, uw) .* terms[order, order] .+
                          iszero.(W) .* cleared[order, order])
end

# The sizes of the terms of each entry of a form's core, |R̃||C||R̃|ᵀ, and
# the size under which `_wideCore` takes an entry for zero, in the form's
# own order; of sets of groups, block by block.
function _coreSizes(form::NamedTuple, ::Type{T}
                    )::NTuple{2, Matrix{Float64}} where {T}
    if hasproperty(form, :sets)
        sizes = [_coreSizes(set.form, T) for set in form.sets]
        return _blockDiagonal(Float64, first.(sizes)),
               _blockDiagonal(Float64, last.(sizes))
    end
    absR, absC = _magnitudes(form.R̃), _magnitudes(form.C)
    terms = multiply(multiply(absR, absC), absR')
    through = form.left .| transpose(form.left)
    lost = multiply(multiply(absR, absC .* through), absR')
    ofSum = _WIDE_SUM * Float64(eps(real(_extendedType(T))))
    ofLeft = _LEFT_TO * Float64(eps(real(T))) * Float64(form.rounding)
    return terms, ofLeft .* lost .+ ofSum .* terms
end

# A bound η of what the basis left of the groups' columns, as a change of
# the scaled quadratic on the equalities' directions; nothing where an
# equality's column is not in the basis as it is given. The columns as
# given are U = F′A + U′R̃ + E, E what the basis left of them
# (`_basisErrors`), and on the equalities' directions
#
#     UCUᴴ − U′WU′ᴴ = EC(U′R̃)ᴴ + (U′R̃)CEᴴ + ECEᴴ,
#
# whose norm in the scaled coordinates, where D̂^(-1/2)U′ = QT on the
# columns, is at most 2√(1 + ψ) Σ_j ε_j‖(T₂₂R̃C)_j‖ + Σ ε_jε_l|C_jl| with
# ε_j ≥ ‖D̂^(-1/2)e_j‖. T₂₂R̃C by its magnitudes.
function _basisInterval(point::_FactoredPoint{T, RealT, TW}, ψ::Float64
                        )::Union{Nothing, Float64} where {T, RealT, TW}
    (; setup, d̂, small, form) = point
    errors = _basisErrors(form, d̂, TW)
    errors === nothing && return nothing
    any(!iszero, errors) || return 0.0
    all(isfinite, errors) || return nothing
    lo = setup.p+1:size(setup.QE, 2)
    onColumns = multiply(_magnitudes(small.TD[lo, lo]),
                         _magnitudes(setup.TE[lo, lo]))
    absC = _magnitudes(form.C)
    reach = multiply(multiply(onColumns,
                              _magnitudes(form.R̃)[setup.order, :]), absC)
    lengths = [norm(view(reach, :, j)) for j in axes(reach, 2)]
    return (1 + 1e-6) * (2 * sqrt(1 + ψ) * dot(errors, lengths) +
                         dot(errors, multiply(absC, errors)))
end

# For each column of a form's groups, a bound of the length in the scaled
# coordinates of what the basis left of it, ‖D̂^(-1/2)(u_j − F′a_j −
# U′R̃_j)‖: zero for a column that the basis has as it is (its coefficient
# a power of two), and for the others, the folded ones and those that left,
# measured over the rows in the wide type, with the rounding of the
# measure. Any coefficients a_j serve on the equalities' columns, whose
# arguments are zero on their directions: the basis's own are taken.
# Nothing where an equality's column is not in the basis as it is given (a
# remainder of it). `d̂`: the point's diagonal on the form's rows.
function _basisErrors(form::NamedTuple, d̂::AbstractVector, ::Type{TW}
                      )::Union{Nothing, Vector{Float64}} where {TW}
    if hasproperty(form, :sets)
        parts = [_basisErrors(set.form, d̂[_indexSet(d̂, set.rows)], TW)
                 for set in form.sets]
        any(isnothing, parts) && return nothing
        return reduce(vcat, parts; init = Float64[])
    end
    r = size(form.C, 1)
    errors = zeros(r)
    full = form.full
    full === nothing && return errors
    equalities = form.F === nothing ? 0 : size(form.F, 2)
    hard = full.own .> r
    all(a -> 0 < full.rest[a] <= equalities, findall(hard)) || return nothing
    copies = full.own[.!hard .& iszero.(full.rest)]
    others = setdiff(1:r, copies)
    isempty(others) && return errors
    V = form.fullColumns()
    mine = findall(!, hard)
    scales = TW.(_unitScales(full))
    uw = _wideRoundoff(TW)
    least, most = Float64(minimum(d̂)), Float64(maximum(d̂))
    coefficients = zeros(TW, length(full.own))
    for j in others
        coefficients[mine] .= form.R̃[:, j]
        coefficients[hard] .= (TW.(full.R[hard, j]) .+
                               TW.(full.lowR[hard, j])) ./ scales[hard]
        left = TW.(form.stored[:, j]) .- _timesWide(V, coefficients)
        measured = sqrt(sum(_scaledSquare.(left, d̂)))
        # (The measure's own rounding: a row's sum of products in the wide
        # type, each term within γ of its size, the columns of V no longer
        # than one and the column itself no longer than its terms.)
        reach = 2 * sum(c -> Float64(abs(c)), coefficients) +
                measured * sqrt(most)
        errors[j] = (1 + 1e-6) * (measured * (1 + _γ(size(V, 1) + 4, uw)) +
                                  _γ(length(coefficients) + 2, uw) * reach /
                                  sqrt(least))
    end
    return errors
end
# (An entry's square over the diagonal's, in Float64: what the basis left
# of a column may be far below the working precision's least number.)
@inline _scaledSquare(e::Number, d::Real)::Float64 =
    Float64(abs2(e)) / Float64(d)

# =============================================================================
# Roundings
# =============================================================================

# The working precision's unit roundoff (IEEE: half its eps); and for a
# bound of an operation's rounding, three times it for a complex type, a
# product of whose rounds each part twice (as the package's
# `_formationUnits` count a complex term).
(_unitRoundoff(::Type{T})::Float64) where {T} = Float64(eps(real(T))) / 2
(_boundRoundoff(::Type{T})::Float64) where {T} =
    (T <: Complex ? 3 : 1) * _unitRoundoff(T)

# One operation's relative error in the wide type: IEEE's half eps where the
# wide type is an IEEE type (Float64 for Float32); for double words of
# Float64, sums round by 3u², products by 7u², quotients by about 20u² with
# u = 2^-53 (Joldes, Muller and Popescu 2017; developer notes §6 at 6279936,
# "The elimination's constant"): 20u² covers each. Three times it for a
# complex type, as `_boundRoundoff`: every use is a bound's.
function _wideRoundoff(::Type{TW})::Float64 where {TW}
    parts = TW <: Complex ? 3 : 1
    real(TW) <: Base.IEEEFloat && return parts * Float64(eps(real(TW))) / 2
    return parts * 20 * (eps(Float64) / 2)^2
end

# γₖ = ku/(1 − ku) (Higham, Accuracy and Stability, Lemma 3.1): the bound
# on k roundings of unit roundoff u compounded.
_γ(k::Integer, u::Float64)::Float64 = k * u < 1 ? k * u / (1 - k * u) : Inf

# A Frobenius norm as an upper bound: the computed sum of squares of k
# terms is within γₖ₊₁ (Higham §3.1, inner products), the square root
# within u more.
function _normAbove(A::AbstractArray, u::Float64)::Float64
    ν = Float64(norm(A))
    return ν * (1 + _γ(length(A) + 2, u))
end

# |re| + |im| of each entry in Float64, an upper bound of its modulus to
# within one rounding (the callers multiply by 1 + γ to cover it).
_magnitudes(A::AbstractArray)::Matrix{Float64} =
    abs.(Float64.(real.(A))) .+ abs.(Float64.(imag.(A)))
