# The proposal "The columns' basis after PR 45" on the package's own basis:
# the reduced form as src/solve/columnBasis.jl makes it, an orthonormal
# factor of its columns under D⁻¹ in the working precision, and the small
# system in the wide type. A prototype for measurement; nothing in the
# package loads it. README.md beside it has what it found.
#
# Notation (developer notes §6, "The columns' basis"): a group's columns
# U = U′R̃ on the basis's unit columns U′, with R̃ = R + lowR in two words,
# and its offsets β̃ as given, so that the group is
#
#     (R̃ᴴy + β̃)ᴴC(R̃ᴴy + β̃),  y = U′ᴴx,
#
# and the stationary point solves (D + U′WU′ᴴ)x = b − U′f with
# W = R̃CR̃ᴴ and f = R̃Cβ̃, formed in the wide type. With D^(-1/2)U′ = QT̂,
# S = T̂WT̂ᴴ and g = U′ᴴD⁻¹b,
#
#     (I + S)z = −T̂(Wg + f),   x = D⁻¹b + D^(-1/2)Qz.
module ColumnFactor

using LinearAlgebra
using Quadratics: Quadratics, Quadratic, LowRank, Double64

const Quad = Quadratics

# =============================================================================
# The reduced form, from the package's basis
# =============================================================================

# Group g of q on the basis that `_onColumnBasis` makes for it (after
# `_evenColumns`, as `_solvedForm` does), without a held basis: the unit
# columns U′ (rows of the group's support), the coefficients R̃ (m × r) and
# offsets β̃ in the type TW, the stored core C, and what the basis is made
# of (`kept`: columns as given, `remainders`: formed ones; `folded`: whether
# anything was folded). A group with nothing folded is its own columns at
# unit norms, the zero ones left out.
function reducedForm(q::Quadratic{T}, g::Integer = 1;
                     TW::Type = Quad._extendedType(T))::NamedTuple where {T}
    qe = Quad._evenColumns(q)
    group = qe.lowRank[g]
    beside = Quad._equalitiesBeside(qe)[g]
    isempty(beside) || error("a group beside equalities: not covered here")
    part = Quad._basisParts(qe, g, beside, nothing, nothing)
    gram, C = Matrix(part[1]), Matrix(part[end-1])
    β = Vector(part[end][axes(C, 1)])
    U = group.U
    found = size(U, 2) > 1 && !group.hard ?
            Quad._groupBasis!(nothing, g, nothing, qe, beside, part) :
            nothing
    rows = Quad._supportRows(collect(1:q.n), q.layout, group.support)
    if found === nothing
        keep = [j for j in axes(U, 2) if !iszero(gram[j, j])]
        units = inv.(2 .* Quad._columnScales(gram))[keep]
        U′ = U[:, keep] .* transpose(units)
        R̃ = zeros(TW, length(keep), size(U, 2))
        R₁ = zeros(T, length(keep), size(U, 2))
        for (a, j) in enumerate(keep)
            R̃[a, j] = inv(TW(units[a]))
            R₁[a, j] = inv(units[a])
        end
        return (; U′ = Matrix(U′), R̃, R₁, β̃ = TW.(β), C, rows,
                folded = false, kept = length(keep), remainders = 0,
                r = size(U, 2), qe)
    end
    alone, U′, basis = found
    R̃, β̃ = Quad._onUnitColumns(TW, alone, basis, β)
    R₁ = alone.R ./ Quad._unitScales(alone)        # R alone, no low words
    remainders = count(!iszero, alone.rest)
    return (; U′ = Matrix(U′), R̃, R₁, β̃, C, rows, folded = true,
            kept = length(alone.own) - remainders, remainders,
            r = size(U, 2), qe)
end

# The groups of q stacked on all n rows, each group on its basis: what the
# proposal would take for several groups if it took each group's form as
# it is (no basis across groups).
function stackedForm(q::Quadratic{T};
                     TW::Type = Quad._extendedType(T))::NamedTuple where {T}
    forms = [reducedForm(q, g; TW) for g in eachindex(q.lowRank)]
    m = sum(f -> size(f.U′, 2), forms)
    r = sum(f -> f.r, forms)
    U′ = zeros(T, q.n, m)
    R̃ = zeros(TW, m, r)
    R₁ = zeros(T, m, r)
    β̃ = zeros(TW, r)
    C = zeros(T, r, r)
    at, atr = 0, 0
    for f in forms
        cols, colr = at+1:at+size(f.U′, 2), atr+1:atr+f.r
        U′[f.rows, cols] .= f.U′
        R̃[cols, colr] .= f.R̃
        R₁[cols, colr] .= f.R₁
        β̃[colr] .= f.β̃
        C[colr, colr] .= f.C
        at, atr = last(cols), last(colr)
    end
    return (; U′, R̃, R₁, β̃, C, rows = collect(1:q.n),
            folded = any(f -> f.folded, forms),
            kept = sum(f -> f.kept, forms),
            remainders = sum(f -> f.remainders, forms), r, qe = forms[1].qe)
end

# The stored columns themselves at unit norms, no basis (the note's third
# column, "the same QR on the stored columns"): one group, all rows.
function storedForm(q::Quadratic{T};
                    TW::Type = Quad._extendedType(T))::NamedTuple where {T}
    length(q.lowRank) == 1 || error("one group only")
    group = only(q.lowRank)
    gram = group.U' * group.U
    keep = [j for j in axes(group.U, 2) if !iszero(gram[j, j])]
    units = inv.(2 .* Quad._columnScales(gram))[keep]
    U′ = group.U[:, keep] .* transpose(units)
    R̃ = zeros(TW, length(keep), size(group.U, 2))
    for (a, j) in enumerate(keep)
        R̃[a, j] = inv(TW(units[a]))
    end
    rows = Quad._supportRows(collect(1:q.n), q.layout, group.support)
    return (; U′ = Matrix(U′), R̃, R₁ = T.(R̃), β̃ = TW.(group.β),
            C = Matrix(group.C), rows, folded = false, kept = length(keep),
            remainders = 0, r = size(group.U, 2), qe = q)
end

# W = R̃CR̃ᴴ and f = R̃Cβ̃ in the type TW (R̃ and β̃ converted to it exactly
# where it is wider than theirs). `low = false`: from R alone, as the
# package's working precision has it.
function wideCore(form::NamedTuple, ::Type{TW}; low::Bool = true
                  )::Tuple{Matrix{TW}, Vector{TW}} where {TW}
    R̃ = low ? _widened(TW, form.R̃) : _widened(TW, form.R₁)
    β̃ = _widened(TW, form.β̃)
    RC = R̃ * _widened(TW, form.C)
    W = RC * R̃'
    return (W .+ W') ./ 2, RC * β̃
end

# A Double64 in BigFloat exactly (its two words summed at the precision in
# force, which is far above their 106 bits); otherwise a conversion.
function _widened(::Type{TW}, A::AbstractArray)::AbstractArray where {TW}
    return TW.(A)
end
_widened(::Type{BigFloat}, A::AbstractArray{Double64})::AbstractArray =
    big.(getfield.(A, :hi)) .+ big.(getfield.(A, :lo))
_widened(::Type{Complex{BigFloat}},
         A::AbstractArray{Complex{Double64}})::AbstractArray =
    complex.(_widened(BigFloat, real.(A)), _widened(BigFloat, imag.(A)))
_widened(::Type{BigFloat}, A::AbstractArray{<:Complex})::AbstractArray =
    _widened(Complex{BigFloat}, A)
_widened(::Type{Complex{BigFloat}}, A::AbstractArray)::AbstractArray =
    Complex{BigFloat}.(A)

# The type in which a form's exact solution is taken: BigFloat, or its
# complex numbers for a complex form.
bigType(form::NamedTuple)::Type =
    eltype(form.U′) <: Complex ? Complex{BigFloat} : BigFloat

# =============================================================================
# The factor X = QT̂ in the working precision
# =============================================================================

# The powers of two that bring the columns of X to norms in [1/2, 1).
columnUnits(X::AbstractMatrix)::Vector =
    [iszero(ν) ? one(ν) : ldexp(one(ν), -exponent(ν) - 1)
     for ν in (norm(c) for c in eachcol(X))]

# Cholesky QR with `passes` Gram matrices, on the columns at unit norms:
# X = QT̂ with T̂ = T s⁻¹; nothing where a Gram matrix is not positive
# definite in the working precision.
function cholQR(X::AbstractMatrix{T}; passes::Integer = 2
                )::Union{Nothing, Tuple} where {T}
    s = columnUnits(X)
    Q = X .* transpose(s)
    Tt = Matrix{T}(I, size(X, 2), size(X, 2))
    for _ in 1:passes
        F = cholesky(Hermitian(Q' * Q); check = false)
        issuccess(F) || return nothing
        Q = Q / F.U
        Tt = F.U * Tt
    end
    return Q, Tt ./ transpose(s)
end

# Householder's reflections (LAPACK), on the columns at unit norms: X = QT̂,
# Q of n × min(n, m) columns and T̂ upper trapezoidal.
function householderQR(X::AbstractMatrix{T})::Tuple where {T}
    s = columnUnits(X)
    F = qr(X .* transpose(s))
    k = min(size(X)...)
    return Matrix(F.Q)[:, 1:k], Matrix(F.R)[1:k, :] ./ transpose(s)
end

# The QR factorization of X taken in BigFloat (Householder's reflections
# there) and rounded once: a factor whose only error is that rounding.
function exactQR(X::AbstractMatrix{T})::Tuple where {T}
    s = columnUnits(X)
    Q, R = setprecision(BigFloat, 256) do
        F = qr(big.(X .* transpose(s)))
        k = min(size(X)...)
        Matrix(F.Q)[:, 1:k], Matrix(F.R)[1:k, :]
    end
    return T.(Q), T.(R) ./ transpose(s)
end

# =============================================================================
# The small system and the solution
# =============================================================================

# The proposal's solution of the form (its columns on the rows `rows` of
# x), with the factor `factor` (`cholQR2`, `cholQR1`, `householder`) of
# D^(-1/2)U′ in the working precision and W, f in the wide type TW:
# `small` = `:wide` solves (I + S)z = −T̂(Wg + f) in TW; `:rounded` forms S
# and the right-hand side in TW, rounds them once and solves in the working
# precision (the note's "one product in two words"); `:refined` factors
# I + S in the working precision and refines with residuals in TW, formed
# from S in TW (`formed = true`) or by products with T̂ and W alone
# (`formed = false`), at most `rounds` times. `xWide`: x = D⁻¹b + D^(-1/2)Qz
# formed in TW and rounded once. `order`: the columns by their stiffness
# (W's diagonal), the stiffest first, before the factor. Returns x and what
# was done.
function proposalSolve(form::NamedTuple, d::AbstractVector{<:Real},
                       b::AbstractVector{T}, W::Matrix{TW}, f::Vector{TW};
                       factor::Symbol = :householder, small::Symbol = :wide,
                       xWide::Bool = false, order::Bool = true,
                       formed::Bool = true, rounds::Integer = 10,
                       gFrom::Symbol = :columns
                       )::NamedTuple where {T, TW}
    rows = form.rows
    n, m = length(d), size(form.U′, 2)
    p = order ? sortperm(real.(diag(W)); rev = true) : collect(1:m)
    Ug = zeros(T, n, m)
    Ug[rows, :] .= form.U′[:, p]
    Wp, fp = W[p, p], f[p]
    # A diagonal of both signs: D = |D|^(1/2) J |D|^(1/2), the factor of
    # |D|^(-1/2)U′, and K = QᴴJQ in the small system (I + SK)z; with J = I
    # it is the identity and is left out.
    J = real(T).(sign.(d))
    indefinite = any(<(0), J)
    sd = real(T).(sqrt.(abs.(d)))
    X = Ug ./ sd
    # The held factor (the note's "made once of the columns alone"): the
    # columns' own Euclidean factor Ug = Q_E T_E by two Gram matrices,
    # and at the point B = D^(-1/2)Q_E with BᴴB = LLᴴ, T̂ = LᴴT_E; with
    # `:held1` the point's orthonormal factor B L⁻ᴴ is never formed (x
    # from D⁻¹Q_E L⁻ᴴz), with `:held2` it is, and a second Gram matrix of
    # it is taken at the point.
    held = nothing
    if factor in (:held1, :held2)
        euclid = cholQR(Ug; passes = 2)
        euclid === nothing && return (; x = fill(T(NaN), n),
                                      done = :noFactor, iterations = 0)
        QE, TE = euclid
        B = QE ./ sd
        F₁ = cholesky(Hermitian(B' * B); check = false)
        issuccess(F₁) || return (; x = fill(T(NaN), n), done = :noFactor,
                                 iterations = 0)
        if factor === :held1
            found = (nothing, F₁.U * TE)
            held = (QE, F₁)
        else
            Q₁ = B / F₁.U
            F₂ = cholesky(Hermitian(Q₁' * Q₁); check = false)
            issuccess(F₂) || return (; x = fill(T(NaN), n),
                                     done = :noFactor, iterations = 0)
            found = (Q₁ / F₂.U, F₂.U * F₁.U * TE)
        end
    else
        found = factor === :householder ? householderQR(X) :
                factor === :cholQR2 ? cholQR(X; passes = 2) :
                factor === :cholQR1 ? cholQR(X; passes = 1) :
                factor === :exactQR ? exactQR(X) :
                error("factor $factor")
    end
    found === nothing && return (; x = fill(T(NaN), n), done = :noFactor,
                                 iterations = 0)
    Qf, T̂ = found
    # The measurements at D⁻¹b, from the columns, or (`gFrom = :factor`)
    # from the factor, T̂ᴴQᴴD^(-1/2)b, consistent with it.
    g = gFrom === :factor && held === nothing ? T̂' * (Qf' * (b ./ sd)) :
        Ug' * (b ./ d)
    T̂w = TW.(T̂)
    # S in the wide type only where the small system takes it (the
    # refinement by products and GMRES do not).
    S = nothing
    if small in (:wide, :rounded) || (small === :refined && formed)
        S = T̂w * Wp * T̂w'
        S = (S .+ S') ./ 2
    end
    v = -(T̂w * (Wp * TW.(g) .+ fp))
    k = size(T̂, 1)
    held === nothing || !indefinite ||
        error("a held factor with a diagonal of both signs: not covered")
    K = indefinite ? Qf' * (J .* Qf) : nothing
    Kw = indefinite ? TW.(K) : nothing
    iterations = 0
    if small === :wide
        z = indefinite ? lu(Matrix{TW}(I, k, k) .+ S * Kw) \ v :
                         _wideSolve(Matrix{TW}(I, k, k) .+ S, v)
    elseif small === :rounded
        M = Matrix{T}(I, k, k) .+ T.(S) * (indefinite ? K : I)
        z = (indefinite ? lu(M) : _workingFactor(M)) \ T.(v)
    elseif small === :refined
        Kz = indefinite ? (y -> Kw * y) : identity
        if formed
            M = Matrix{T}(I, k, k) .+ T.(S) * (indefinite ? K : I)
            apply = y -> y .+ S * Kz(y)
        else
            Sw = T.(T̂) * T.(Wp) * T.(T̂)'
            M = Matrix{T}(I, k, k) .+ (Sw .+ Sw') ./ 2 * (indefinite ? K : I)
            apply = y -> y .+ T̂w * (Wp * (T̂w' * Kz(y)))
        end
        F = indefinite ? lu(M) : _workingFactor(M)
        z = TW.(F \ T.(v))
        for round in 1:rounds
            residual = v .- apply(z)
            step = F \ T.(residual)
            iterations = round
            z .+= step
            norm(step) <= eps(real(T)) / 4 * norm(T.(z)) && break
        end
    elseif small === :gmres
        # GMRES in the wide type on (I + SK)z = v, preconditioned on the
        # right by the working precision's factorization of fl(I + S)K
        # (S rounded once from its products), at most `rounds` steps.
        Kz = indefinite ? (y -> Kw * y) : identity
        Sw = T.(T̂) * T.(Wp) * T.(T̂)'
        M = Matrix{T}(I, k, k) .+ (Sw .+ Sw') ./ 2 * (indefinite ? K : I)
        F = indefinite ? lu(M) : _workingFactor(M)
        apply = y -> y .+ T̂w * (Wp * (T̂w' * Kz(y)))
        precondition = y -> TW.(F \ T.(y))
        z, iterations = _gmres(apply, precondition, v, rounds)
    else
        error("small $small")
    end
    if held !== nothing
        QE, F₁ = held
        x = b ./ d .+ (QE * (F₁.U \ T.(z))) ./ d
    elseif xWide
        x = T.(TW.(b ./ d) .+ TW.(J) .* (TW.(Qf) * TW.(z)) ./ TW.(sd))
    else
        x = b ./ d .+ J .* (Qf * T.(z)) ./ sd
    end
    return (; x, done = :solved, iterations, T̂, m, k, Q = Qf, S, K,
            indefinite, p)
end

# GMRES for Az = v in the type of v, A and the right preconditioner P given
# as functions, from zero, Arnoldi by modified Gram–Schmidt, at most
# `steps` steps or until the residual is ε(v)'s times ‖v‖. Returns z and
# the steps taken.
function _gmres(A::Function, P::Function, v::Vector{TW},
                steps::Integer)::Tuple{Vector{TW}, Int} where {TW}
    β = norm(v)
    iszero(β) && return zero(v), 0
    V = [v ./ β]
    Z = Vector{TW}[]
    H = zeros(TW, steps + 1, steps)
    for j in 1:steps
        push!(Z, P(V[j]))
        w = A(Z[j])
        for i in 1:j
            H[i, j] = dot(V[i], w)
            w = w .- H[i, j] .* V[i]
        end
        H[j+1, j] = norm(w)
        y = H[1:j+1, 1:j] \ [β; zeros(TW, j)]
        residual = norm(H[1:j+1, 1:j] * y .- [β; zeros(TW, j)])
        if residual <= 4 * eps(real(TW)) * β || iszero(H[j+1, j]) ||
           j == steps
            return sum(y[i] .* Z[i] for i in 1:j), j
        end
        push!(V, w ./ H[j+1, j])
    end
    return zero(v), steps
end

# The working precision's factorization of a Hermitian M: Cholesky where it
# is positive definite, Bunch and Kaufman's otherwise.
function _workingFactor(M::Matrix)::Factorization
    H = Hermitian((M .+ M') ./ 2)
    F = cholesky(H; check = false)
    issuccess(F) && return F
    return bunchkaufman(H)
end

# (I + S)z = v in the wide type: Cholesky where it is positive definite,
# LU with partial pivoting otherwise.
function _wideSolve(M::Matrix{TW}, v::Vector{TW})::Vector{TW} where {TW}
    F = cholesky(Hermitian(M); check = false)
    issuccess(F) && return F \ v
    return lu(M) \ v
end

end
