# A reference implementation of the column factor ("The columns' basis after
# PR 45", checked in README.md beside this file), in the package's shape: a
# quadratic in, x out with what a SolveResult needs (a status, the count or
# nothing, what was done). It takes every decision itself, with the
# fallbacks in the order the measurements support. Nothing in the package
# loads it; it is what an implementation would lift.
#
# The method, for one group on the package's basis (developer notes §6,
# "The columns' basis"): the unit columns U′, the core W = R̃CR̃ᴴ and the
# force f = R̃Cβ̃ in the wide type; J = sign(D), X = |D|^(-1/2)U′ = QT̂ in the
# working precision, K = QᴴJQ (the identity where D ≻ 0), S = T̂WT̂ᴴ and
# g = U′ᴴD⁻¹b; then
#
#     (I + SK)z = −T̂(Wg + f),   x = D⁻¹b + |D|^(-1/2)JQz,
#
# and for D ≻ 0 the count of A's negative eigenvalues is the inertia of
# I + S (Sylvester's law), certified by a bound on the factor's error.
#
# The rungs, each tried only where the one before cannot go on:
#   small set: coordinates with |dᵢ| ≤ √ε·d_max (the package's own
#            threshold): declined (:smallDiagonal), for the package's
#            bordered solve; IMPLEMENTATION.md has the composition.
#   factor:  Cholesky QR twice; shifted Cholesky QR three times (Fukaya,
#            Kannan, Nakatsukasa, Yamamoto and Yanagisawa 2020); Householder's
#            reflections on the host (the last: it does not fail).
#   system:  fl(I + SK) factored in the working precision, the residuals in
#            the wide type by products with T̂ and W: plain refinement where
#            that factorization is Cholesky's (K = I and positive definite),
#            GMRES otherwise or where refinement stops contracting; the system
#            in the wide type (S formed, LU there) the last, and :singular
#            where that fails.
#   rounds:  rounds of refinement whose errors are those of the quadratic
#            as given, in the wide type (the package's), each kept where the
#            correction after it is at most half of it, at most `rounds` (4;
#            0 turns them off).
#   count:   for D̃ ≻ 0 and one group only: the inertia of I + S in the wide
#            type, certified by the package's `_countWithin` with the factor's
#            τ and the formation's bounds as the perturbation it covers;
#            nothing where it does not certify or τ cannot be bounded.
#
# What is the package's own, called as it is: the basis (`_evenColumns`,
# `_basisParts`, `_groupBasis!`, `_onUnitColumns`, `_leftRounding`), the
# products in twice the precision (`_addTwiceTimes!`), the errors of q in
# the wide type (`_refinedErrors`), the certified inertia (`_countWithin`,
# `_isCertain`), the device helpers (`_onDeviceOf`, `_indexSet`); copied
# with a change, to be split out rather than duplicated: the first half of
# `_decomposedForm` (`wideCore`). IMPLEMENTATION.md labels each piece.
#
# Over the rows every operation is a broadcast, a reduction or a thin
# product (X ./ s, XᴴX, a triangular solve by columns, Q z), so device arrays
# work; the m × m work is on the host. No BigFloat on any path here.
module ColumnSolve

using LinearAlgebra
using Quadratics: Quadratics, Quadratic

const Quad = Quadratics

# =============================================================================
# Types and roundings
# =============================================================================

# The wide type: the package's twice the working precision, `extendedType`
# where the package has it public (PR 47: its Twice64 for Float64), and
# `_extendedType` until then (double words for Float64, Float64 for
# Float32).
function wideType(::Type{T})::Type where {T}
    isdefined(Quad, :extendedType) && return Quad.extendedType(T)
    return Quad._extendedType(T)
end

# The working precision's unit roundoff (IEEE: half its eps).
(unitOf(::Type{T})::Float64) where {T} = Float64(eps(real(T))) / 2

# One operation's relative error in the wide type: IEEE's half eps where the
# wide type is an IEEE type (Float64 for Float32); for double words of
# Float64, sums round by 3u², products by 7u², quotients by about 20u² with
# u = 2^-53 (Joldes, Muller and Popescu 2017; developer notes §6 at 6279936,
# "The elimination's constant"): 20u² covers each. (PR 47's plan has the kernel
# round a term by 21u²: the supplier's bound is to be taken there.)
function wideUnitOf(::Type{TW})::Float64 where {TW}
    real(TW) <: Base.IEEEFloat && return Float64(eps(real(TW))) / 2
    return 20 * (eps(Float64) / 2)^2
end

# γₖ = ku/(1 − ku) (Higham, Accuracy and Stability, Lemma 3.1): the bound
# on k roundings of unit roundoff u compounded.
γ(k::Integer, u::Float64)::Float64 = k * u < 1 ? k * u / (1 - k * u) : Inf

# A Frobenius norm as an upper bound: the computed sum of squares of k
# terms is within γₖ₊₁ (Higham §3.1, inner products), the square root
# within u more.
function normAbove(A::AbstractArray, u::Float64)::Float64
    ν = Float64(norm(A))
    return ν * (1 + γ(length(A) + 2, u))
end

# =============================================================================
# Over the rows (device-friendly)
# =============================================================================

# M (host) on the device of `like`.
onDeviceOf(like::AbstractArray, M::AbstractArray)::AbstractArray =
    like isa Array ? Array(M) : Quad._onDeviceOf(like, M)

onHost(X::AbstractArray)::Array = X isa Array ? X : Array(X)

# X R⁻¹ for R upper triangular m × m (host): LAPACK's triangular solve on
# the host; elsewhere the same substitution by blocks of columns: a block
# less the multiples of the columns before it, one product of the device's,
# then column by column within it, each a thin product with the block's
# columns before it. Each entry of the result is still its column's entry
# less a sum of products, divided by the diagonal's, so that a row is
# backward stable as by any order of the substitution (Higham, Lemma 8.4
# and Theorem 8.5: the bound that `certifiedCount` of
# experimental/mergedFactor reads); a block's own part by its inverse, or
# the whole by R's, would be faster still and has no such bound. On an RTX
# 3090 Ti, against a column at a time over all the columns before it: 32 ms
# for 47 at 10⁶ rows of 100 columns in Float64, and 8.8 ms for 24 in
# Float32, where the device's products are fast and the thin ones are not
# (experimental/mergedFactor/results/device-kernels.txt). The blocks are of
# 32 columns in double precision and 16 in single, by those timings.
function rightSolve(X::AbstractMatrix, R::AbstractMatrix)::AbstractMatrix
    X isa Array && return X / UpperTriangular(R)
    Q = copy(X)
    Rd = onDeviceOf(X, R)
    m = size(X, 2)
    block = sizeof(real(eltype(X))) >= 8 ? 32 : 16
    for start in 1:block:m
        J = start:min(start + block - 1, m)
        start > 1 && Quad.multiply!(view(Q, :, J), view(Q, :, 1:start-1),
                                    view(Rd, 1:start-1, J), -1, true)
        for j in J
            column = view(Q, :, j)
            j > start && Quad.multiply!(column, view(Q, :, start:j-1),
                                        view(Rd, start:j-1, j), -1, true)
            column ./= R[j, j]
        end
    end
    return Q
end

# The powers of two that bring X's columns to norms in [1/2, 1) (exact
# scalings: they change no rounding), on the host.
function columnUnits(X::AbstractMatrix)::Vector
    ν = onHost(sqrt.(vec(sum(abs2, X; dims = 1))))
    return [iszero(v) ? one(v) : ldexp(one(v), -exponent(v) - 1) for v in ν]
end

# =============================================================================
# The factor X = QT̂
# =============================================================================

# Cholesky QR: `passes` Gram matrices, after one with the shift
# s = 11(nm + m(m+1))u‖X‖² where `shifted` (Fukaya et al. 2020, Theorem 3.2's
# shift, with ‖X‖_F² ≥ ‖X‖₂² for ‖X‖₂²: a larger shift only costs the passes
# after it more work, never the factor's accuracy). On the columns at unit
# norms. Returns (Q, T̂), or nothing where a Gram matrix is not positive
# definite in the working precision.
function cholQR(X::AbstractMatrix{T}, passes::Integer;
                shifted::Bool = false)::Union{Nothing, Tuple} where {T}
    n, m = size(X)
    units = columnUnits(X)
    Q = X .* transpose(onDeviceOf(X, units))
    T̂ = Matrix{T}(I, m, m)
    u = unitOf(T)
    for pass in (shifted ? 0 : 1):passes
        G = Hermitian(onHost(Q' * Q))
        if pass == 0
            s = 11 * (n * m + m * (m + 1)) * u * real(tr(G))
            G = Hermitian(G + real(T)(s) * I)
        end
        F = cholesky(G; check = false)
        issuccess(F) && all(isfinite, F.U) || return nothing
        Q = rightSolve(Q, F.U)
        T̂ = F.U * T̂
    end
    return Q, T̂ ./ transpose(units)
end

# Householder's reflections, on the host (LAPACK's, or the generic ones):
# the last rung, which does not fail. Q has min(n, m) columns, T̂ is upper
# trapezoidal. (On a device, CUSOLVER's geqrf would take its place.)
function householderQR(X::AbstractMatrix{T})::Tuple where {T}
    units = columnUnits(X)
    F = qr(onHost(X) .* transpose(units))
    k = min(size(X)...)
    Q = Matrix(F.Q)[:, 1:k]
    return onDeviceOf(X, Q), Matrix(F.R)[1:k, :] ./ transpose(units)
end

# The rungs in order: (Q, T̂, the rung's name). `from`: the rung to start
# at (:cholQR2, :shiftedCholQR3, :householder), to force one.
function factorOf(X::AbstractMatrix; from::Symbol = :cholQR2)::Tuple
    if from === :cholQR2
        found = cholQR(X, 2)
        found === nothing || return (found..., :cholQR2)
    end
    if from in (:cholQR2, :shiftedCholQR3)
        found = cholQR(X, 2; shifted = true)
        found === nothing || return (found..., :shiftedCholQR3)
    end
    return (householderQR(X)..., :householder)
end

# =============================================================================
# The reduced form, from the package's basis
# =============================================================================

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
# matrix on the host (experimental/mergedFactor reads the factor off them);
# and for a group with equalities beside it, their columns F and offsets φ
# and the basis that has them, `full`, of whose columns the group's are
# those that are not the equalities' (`fullColumns()`: its unit columns).
# `host` = false leaves the arrays over the rows (U′, F, the full columns)
# where the quadratic's are, for a caller that works there
# (experimental/mergedFactor on a device).
function reducedForm(q::Quadratic{T}, g::Integer,
                     holds::Union{Nothing, Dict} = nothing;
                     host::Bool = true)::NamedTuple where {T}
    TW = wideType(T)
    qe = Quad._evenColumns(q)
    group = qe.lowRank[g]
    beside = Quad._equalitiesBeside(qe)[g]
    hold = Quad._heldFor(holds, g, group)
    # (The Gram matrix, core and offsets on the host, as the package's
    # callers hand them to `_groupBasis!`; of a held basis, the products of
    # the columns known to change and which of the others did.)
    part = Tuple(a isa AbstractArray ? onHost(a) : a
                 for a in Quad._basisParts(qe, g, beside, hold, nothing))
    C = Matrix(part[end-1])
    β = Vector(part[end][axes(C, 1)])
    # (As `_onColumnBasis` chooses the groups it reads: one column alone is
    # read where equalities stand beside it.)
    found = size(group.U, 2) + length(beside) > 1 ?
            Quad._groupBasis!(holds, g, hold, qe, beside, part) : nothing
    gram = hold === nothing ? Matrix(part[1]) : hold.gram
    rows = Quad._supportRows(collect(1:q.n), q.layout, group.support)
    # The equalities beside the group, for a solve on S: their columns on
    # the group's rows and their offsets (nothing for none), and the basis
    # that has them (`full`, with its unit columns where asked for).
    rowsArray(X) = host ? onHost(X) : X
    F = isempty(beside) ? nothing :
        rowsArray(Quad._equalityColumns(qe, group, beside))
    φ = Vector(part[end][size(C, 1)+1:end])
    if found === nothing
        keep = [j for j in axes(group.U, 2) if !iszero(gram[j, j])]
        units = inv.(2 .* Quad._columnScales(gram))[keep]
        U′ = host ? Matrix(group.U[:, keep]) .* transpose(units) :
             group.U[:, Quad._indexSet(group.U, keep)] .*
             Quad._deviceRow(group.U, units)
        R̃ = zeros(TW, length(keep), size(group.U, 2))
        for (a, j) in enumerate(keep)
            R̃[a, j] = inv(TW(units[a]))
        end
        return (; U′, R̃, β̃ = TW.(β), C, rows, left = falses(size(C, 1)),
                rounding = 0, basis = nothing, columns = nothing, gram,
                full = nothing, fullColumns = () -> nothing, F, φ)
    end
    alone, U′, basis = found
    R̃, β̃ = Quad._onUnitColumns(TW, alone, basis, β)
    # What `_foldedGroup` passes `_decomposedForm`: the columns that left the
    # basis, and the rounding of their coefficients.
    left = .!insorted.(axes(C, 1), Ref(sort(alone.own)))
    rounding = Quad._leftRounding(T, length(basis.own))
    # (On the host the columns are the package's own array, which nothing
    # writes: no copy.)
    fullColumns() = rowsArray(Quad._unitColumns(group.U, basis))
    return (; U′ = !host || U′ isa Matrix ? U′ : Matrix(U′), R̃, β̃, C, rows,
            left, rounding, basis = alone, columns = U′, gram, full = basis,
            fullColumns, F, φ)
end

# W = R̃CR̃ᴴ and f = R̃Cβ̃ in the wide type, an entry zero where it is so to
# the rounding of its sum or of the coefficients of the columns that left:
# the first half of the package's `_decomposedForm`
# (src/solve/columnBasis.jl at 6279936, its lines 1488 to 1504), copied here
# so that the column factor takes W and f before `_completedSquare` rounds
# them; in the package it is to be split out of `_decomposedForm`, which
# would call it, not duplicated.
function wideCore(form::NamedTuple, ::Type{T})::Tuple where {T}
    X = wideType(T)
    R̃, β̃, C, left = form.R̃, form.β̃, form.C, form.left
    return Quad._extended(real(T)) do
        wide = X.(C)
        onto = R̃ * wide
        W, f = onto * R̃', onto * β̃
        W = (W .+ W') ./ 2
        A, kept = abs.(R̃), .!left
        sums = A * abs.(wide)
        stayed = view(A, :, kept) * abs.(view(wide, kept, kept))
        terms, along = sums * A', sums * abs.(β̃)
        lost = max.(terms .- stayed * view(A, :, kept)', 0)
        lostAlong = max.(along .- stayed * abs.(view(β̃, kept)), 0)
        ofSum = 100 * eps(real(X))
        ofLeft = Quad._LEFT_TO * eps(real(T)) * form.rounding
        W[abs.(W) .<= ofLeft .* lost .+ ofSum .* terms] .= 0
        f[abs.(f) .<= ofLeft .* lostAlong .+ ofSum .* along] .= 0
        W, f
    end
end

# The groups' forms stacked on all n rows: unit columns U′ (n × m), and the
# core and force W, f in the wide type, block by block (no basis across
# groups), with R̃ and C stacked for the count's bounds.
function stackedForm(q::Quadratic{T})::NamedTuple where {T}
    TW = wideType(T)
    forms = [reducedForm(q, g) for g in eachindex(q.lowRank)]
    m = sum(f -> size(f.U′, 2), forms)
    r = sum(f -> size(f.R̃, 2), forms)
    U′ = zeros(T, q.n, m)
    R̃ = zeros(TW, m, r)
    C = zeros(T, r, r)
    W = zeros(TW, m, m)
    f = zeros(TW, m)
    at, atr = 0, 0
    for form in forms
        cols = at+1:at+size(form.U′, 2)
        colr = atr+1:atr+size(form.R̃, 2)
        U′[form.rows, cols] .= form.U′
        R̃[cols, colr] .= form.R̃
        C[colr, colr] .= form.C
        W[cols, cols], f[cols] = wideCore(form, T)
        at, atr = last(cols), last(colr)
    end
    return (; U′, W, f, R̃, C, groups = length(forms))
end

# =============================================================================
# The small system (I + SK)z = v
# =============================================================================

# The limits of the small system's iterations, and where their numbers come
# from.
#   refinementSteps: plain refinement took one or two steps on every positive
#     definite system measured (3954 programs, README); ten leaves room and
#     bounds the work.
#   contraction: a step that is not at most half the one before it is not
#     converging (refinement's errors fall by a constant factor a step where
#     it converges; half allows for rounding near the end).
#   gmresSteps: GMRES took at most 39 steps on the indefinite systems measured
#     (486 programs); 60 leaves room.
const LIMITS = (; refinementSteps = 10, contraction = 0.5, gmresSteps = 60)

# z with (I + SK)z = v, S = T̂WT̂ᴴ, K = QᴴJQ or nothing for the identity, in
# the wide type TW; the working precision T factors fl(I + SK). Returns
# (z, path, steps).
function smallSolve(T̂::Matrix{T}, W::Matrix{TW}, v::Vector{TW},
                    K::Union{Nothing, Matrix{T}};
                    from::Symbol = :refined)::Tuple where {T, TW}
    k = size(T̂, 1)
    T̂w = TW.(T̂)
    Kw = K === nothing ? nothing : TW.(K)
    times(y::Vector{TW})::Vector{TW} =
        y .+ T̂w * (W * (T̂w' * (K === nothing ? y : Kw * y)))
    Sf = T̂ * T.(W) * T̂'
    M = Matrix{T}(I, k, k) .+ (Sf .+ Sf') ./ 2 * (K === nothing ? I : K)
    u = unitOf(T)
    if K === nothing && from === :refined
        F = cholesky(Hermitian((M .+ M') ./ 2); check = false)
        if issuccess(F)
            z, steps, converged = refine(times, F, v, T)
            converged && return z, :refined, steps
        end
    end
    F = lu(M; check = false)
    if issuccess(F) && from in (:refined, :gmres)
        z, steps, converged = gmres(times, y -> TW.(F \ T.(y)), v,
                                    LIMITS.gmresSteps)
        converged && return z, :gmres, steps
    end
    Mw = Matrix{TW}(I, k, k) .+ congruence(T̂, W) * (K === nothing ? I : Kw)
    F = lu(Mw; check = false)
    issuccess(F) || return nothing, :singular, 0
    return F \ v, :wide, 0
end

# Plain refinement z ← z + F⁻¹(v − (I + SK)z), the residuals in the wide
# type: converged when a step is at most a quarter of the working
# precision's ulp of ‖z‖ (u/2 relative: the step no longer changes z rounded
# to the working precision); abandoned where a step is not at most
# `contraction` times the one before it, or after `refinementSteps`. `to`:
# the size of a step relative to ‖z‖ at which it has converged, for a z
# wanted to more than the working precision (experimental/mergedFactor: the
# small matrices of its raised rows).
function refine(times::Function, F::Factorization, v::Vector{TW},
                ::Type{T}; to::Float64 = unitOf(T) / 2)::Tuple where {T, TW}
    z = TW.(F \ T.(v))
    previous = Inf
    for step in 1:LIMITS.refinementSteps
        δ = F \ T.(v .- times(z))
        z .+= TW.(δ)
        ν = Float64(norm(δ))
        ν <= to * Float64(norm(z)) && return z, step, true
        ν <= LIMITS.contraction * previous || return z, step, false
        previous = ν
    end
    return z, LIMITS.refinementSteps, false
end

# GMRES on Az = v from zero, in the type of v, preconditioned on the right by
# P, Arnoldi by modified Gram–Schmidt: converged when the least-squares
# residual is at most 4 eps of the wide type times ‖v‖ (the wide solve's own
# level: four roundings), at most `steps` steps. Returns (z, steps,
# converged).
function gmres(A::Function, P::Function, v::Vector{TW},
               steps::Integer)::Tuple where {TW}
    β = norm(v)
    iszero(β) && return zero(v), 0, true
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
        e = [β; zeros(TW, j)]
        y = H[1:j+1, 1:j] \ e
        residual = norm(H[1:j+1, 1:j] * y .- e)
        if residual <= 4 * eps(real(TW)) * β || iszero(H[j+1, j])
            return sum(y[i] .* Z[i] for i in 1:j), j, true
        end
        j == steps && return sum(y[i] .* Z[i] for i in 1:j), j, false
        push!(V, w ./ H[j+1, j])
    end
    return zero(v), steps, false
end

# =============================================================================
# The count and its certificate (D ≻ 0)
# =============================================================================

# S = T̂WT̂ᴴ in the wide type: by the package's kernel for products of the
# working precision with twice it (`_addTwiceTimes!`, three-word sums) where
# it has one for these types, Y = T̂W and S = (T̂Yᴴ)ᴴ, and generic
# arithmetic otherwise.
function congruence(T̂::Matrix{T}, W::Matrix{TW})::Matrix{TW} where {T, TW}
    k, m = size(T̂)
    if hasmethod(Quad._addTwiceTimes!, Tuple{Matrix{TW}, Matrix{T},
                                             Matrix{TW}})
        Y = zeros(TW, k, m)
        Quad._addTwiceTimes!(Y, T̂, W)
        Z = zeros(TW, k, k)
        Quad._addTwiceTimes!(Z, T̂, Matrix(Y'))
        S = Matrix(Z')
    else
        S = TW.(T̂) * W * TW.(T̂)'
    end
    return (S .+ S') ./ 2
end

# |re| + |im| of each entry in Float64, an upper bound of its modulus to
# within one rounding (the callers multiply by 1 + γ to cover it).
magnitude(A::AbstractArray)::Matrix{Float64} =
    abs.(Float64.(real.(A))) .+ abs.(Float64.(imag.(A)))

# The certified count of A's negative eigenvalues, for D ≻ 0: the inertia of
# I + S in the wide type, where no eigenvalue of it lies within τ of zero.
# With X = Q̃T̃ exact and G = T̂T̃⁻¹, I + S = G(I + S̃ + Φ)Gᴴ with
# ‖Φ‖ = ‖Ψ‖, I + Ψ = T̂⁻ᴴXᴴXT̂⁻¹, and
#
#     ‖Ψ‖ ≤ ψ = ‖QᴴQ − I‖ + 2‖Q‖‖X − QT̂‖‖T̂⁻¹‖ + (‖X − QT̂‖‖T̂⁻¹‖)²;
#
# by Ostrowski's theorem I + S's eigenvalues are I + S̃ + Φ's times factors
# in [1/(1 + ψ), 1/(1 − ψ)], and by Weyl's those move from I + S̃'s by ψ at
# most, so an eigenvalue of I + S beyond ψ/(1 − ψ) has the sign of I + S̃'s,
# whose inertia is A's (Sylvester). The norms are computed in the wide type
# over the rows and bounded with their rounding (γ, `normAbove`); to τ are
# added X's own rounding (|D|^(-1/2) rounded: a row scaling within 2u and an
# entry's rounding within u more), S's formation in the wide type, and the
# backward error of the factorization that counts. Returns (count or
# nothing, τ).
function certifiedCount(X::AbstractMatrix{T}, Q::AbstractMatrix{T},
                        T̂::Matrix{T}, form::NamedTuple
                        )::Tuple{Union{Nothing, Int}, Float64} where {T}
    TW = wideType(T)
    u, uw = unitOf(T), wideUnitOf(TW)
    n, k = size(Q)
    size(T̂, 1) == size(T̂, 2) == k || return nothing, Inf
    Qw = TW.(Q)
    QF = normAbove(Q, u)
    # ‖QᴴQ − I‖: the Gram matrix in the wide type (each entry a sum of n
    # products: γₙ times |Q|ᴴ|Q|, whose norm is at most ‖Q‖_F²).
    G = onHost(Qw' * Qw)
    F = normAbove(G - I, uw) + γ(n + 1, uw) * QF^2
    # ‖X − QT̂‖, the product in the wide type (k terms an entry), and X's own
    # rounding (one rounding an entry, u|X|).
    E = normAbove(TW.(X) .- Qw * onDeviceOf(Qw, TW.(T̂)), uw) +
        γ(k + 1, uw) * QF * normAbove(T̂, u) + 2 * u * normAbove(X, u)
    # ‖T̂⁻¹‖ ≤ ‖Z‖/(1 − ‖I − T̂Z‖) for an approximate inverse Z (Neumann).
    T̂w = TW.(T̂)
    Z = inv(UpperTriangular(T̂w))
    ρ = normAbove(Matrix{TW}(I, k, k) - T̂w * Z, uw) +
        γ(k + 1, uw) * normAbove(T̂, u) * normAbove(Z, uw)
    ρ < 1 || return nothing, Inf
    inverse = normAbove(Z, uw) / (1 - ρ)
    ψ = F + 2 * sqrt(1 + F) * E * inverse + (E * inverse)^2
    ψ < 1 / 2 || return nothing, Inf
    τ = ψ / (1 - ψ) + 3 * u        # (the row scaling's 2u, rounded up)
    # S in the wide type, its formation bounded entrywise: the k-term
    # products of T̂WT̂ᴴ (γ₂ₖ of |T̂||W||T̂ᴴ|) and W's own of R̃CR̃ᴴ carried
    # through T̂; with τ on the diagonal, the bound E (z ↦ Ez) under which the
    # package's certificate holds the count for every matrix within it of
    # H = I + S, so for H ± tI, |t| ≤ τ: no eigenvalue of H within τ of zero.
    S = congruence(T̂, form.W)
    absT̂, absW = magnitude(T̂), magnitude(form.W)
    absR, absC = magnitude(form.R̃), magnitude(form.C)
    r = size(form.R̃, 2)
    E = (γ(2k + 2, uw) .* (absT̂ * absW * absT̂') .+
         absT̂ * (γ(2r + 2, uw) .* (absR * absC * absR')) * absT̂') .*
        (1 + γ(2k + 2, u))
    within(z::AbstractVector)::AbstractVector = τ .* z .+ E * z
    H = Matrix{TW}(I, k, k) .+ S
    counted = Quad._countWithin(H, within)
    Quad._isCertain(counted) || return nothing, τ
    return counted.value, τ
end

# =============================================================================
# The solve
# =============================================================================

# The errors b − Ax of q as given at x, in the wide type, rounded once: the
# package's own (`_refinedErrors`, which the refinement of src/solve/
# refinement.jl forms them by), on the host.
function packageErrors(q::Quadratic{T}, x::AbstractVector{T},
                       w::Union{Nothing, AbstractVector} = nothing
                       )::AbstractVector{T} where {T}
    TW = wideType(T)
    wide(v::AbstractVector)::Matrix = reshape(TW.(onHost(v)), :, 1)
    E, _ = Quad._refinedErrors(q, nothing, wide(x),
                               w === nothing ? nothing : wide(w))
    return onDeviceOf(x, T.(vec(E)))
end

# The same by broadcasts and thin products on x's device: b − Dx −
# Σ U C(Uᴴx + β), each part converted exactly (w − Ax for a column w of W).
function wideErrors(q::Quadratic{T}, x::AbstractVector{T},
                    w::Union{Nothing, AbstractVector} = nothing
                    )::AbstractVector{T} where {T}
    TW = wideType(T)
    b = w !== nothing ? w : q.b === nothing ? zero(x) : q.b
    e = TW.(b) .- TW.(q.D.diag) .* TW.(x)
    for g in q.lowRank
        rows = Quad._indexSet(x, Quad._supportRows(collect(1:q.n), q.layout,
                                                    g.support))
        U = TW.(g.U)
        y = U' * TW.(view(x, rows))
        w === nothing && (y = y .+ TW.(onDeviceOf(x, g.β)))
        view(e, rows) .-= U * (TW.(onDeviceOf(x, g.C)) * y)
    end
    return T.(e)
end

# x for the form (U′ on all rows, W, f in the wide type) with right-hand
# side b and force f, through the factor (Q, T̂) of X = |D|^(-1/2)U′ (J and K
# where D has negative entries). Returns (x, small-system path, steps).
function formSolve(d::AbstractVector, b::AbstractVector{T}, U′, W, f,
                   Q, T̂::Matrix{T}, J, K; small::Symbol = :refined
                   )::Tuple where {T}
    TW = wideType(T)
    s = sqrt.(abs.(d))
    g = onHost(U′' * (b ./ d))
    v = -(TW.(T̂) * (W * TW.(g) .+ f))
    z, path, steps = smallSolve(T̂, W, v, K; from = small)
    z === nothing && return nothing, path, steps
    Qz = Q * onDeviceOf(Q, T.(z))
    x = b ./ d .+ (J === nothing ? Qz : J .* Qz) ./ s
    return x, path, steps
end

# The small set: coordinates with |dᵢ| ≤ √ε·d_max, the package's own
# threshold (`DirectSolve`'s `smallDiagonal`, src/solve/methods.jl), where
# the package keeps them in the bordered system instead of dividing by them.
# Divided by, an entry within rounding of zero gave errors of 1e12 to 1e15 ε
# (README, "The cases the study left out"). By default the solve declines
# them (status :smallDiagonal, x nothing: the package's bordered solve
# takes the quadratic). `smallSet = :columns` takes them in as unit columns
# instead, dᵢ replaced by d_max in the diagonal the factor scales by and
# dᵢ − d_max their core (the same A): measured, not to be lifted, since the
# cancellation moves into I + S, where T̂'s rounding limits it (up to 5.4e6 ε
# on the subset-sum shape with families, where the package's solve has 2.9).
# The threshold misses entries small against their couplings above it (a
# diagonal 10^(−8·rand) under the families: up to 4860 ε): IMPLEMENTATION.md,
# decision 8.
(smallDiagonalOf(::Type{T})::Float64) where {T} = sqrt(Float64(eps(real(T))))

# The form with the small set's unit columns appended (on the host).
function withSmallSet(form::NamedTuple, d::AbstractVector, small::Vector{Int},
                      dmax::Real, ::Type{T})::NamedTuple where {T}
    isempty(small) && return form
    TW = wideType(T)
    n, s = size(form.U′, 1), length(small)
    E = zeros(T, n, s)
    for (j, i) in enumerate(small)
        E[i, j] = one(T)
    end
    dS = onHost(d)[small]
    block = Matrix(Diagonal(TW.(dS) .- TW(dmax)))
    blocks(A::Matrix, B::Matrix)::Matrix = cat(A, B; dims = (1, 2))
    return (; U′ = [form.U′ E], W = blocks(form.W, block),
            f = [form.f; zeros(TW, s)],
            R̃ = blocks(form.R̃, Matrix{TW}(I, s, s)),
            C = blocks(form.C, Matrix(Diagonal(T.(dS .- dmax)))),
            groups = form.groups)
end

# What the solves of q share: the form on the package's basis with the
# small set (`smallSet = :columns`), the order, the factor, J and K; or
# (; declined = reason) for what this does not cover: :unsupported (no D or
# D zero, no groups, equality groups, all coordinates small), :couplings,
# :offsets, :rules, :mixed, :smallDiagonal (a small set, declined).
function columnFactorOf(q::Quadratic{T}; factor::Symbol = :cholQR2,
                        smallDiagonal::Real = smallDiagonalOf(T),
                        smallSet::Symbol = :decline)::NamedTuple where {T}
    declined(reason::Symbol)::NamedTuple = (; declined = reason)
    (q.D === nothing || q.lowRank === nothing || isempty(q.lowRank)) &&
        return declined(:unsupported)
    q.couplings === nothing || return declined(:couplings)
    q.offsets === nothing || return declined(:offsets)
    q.rules === nothing || return declined(:rules)
    Quad.isMixed(q) && return declined(:mixed)
    any(g -> g.hard, q.lowRank) && return declined(:unsupported)
    d = q.D.diag
    dmax = Float64(maximum(abs, d))
    iszero(dmax) && return declined(:unsupported)
    isSmall = abs.(d) .<= smallDiagonal * dmax
    set = findall(onHost(isSmall))
    isempty(set) || smallSet === :columns || return declined(:smallDiagonal)
    # Every coordinate small: no diagonal to factor by (the package's dense
    # bordered solve).
    length(set) == length(d) && return declined(:unsupported)
    form = withSmallSet(stackedForm(q), d, set, dmax, T)
    d̃ = ifelse.(isSmall, eltype(d)(dmax), d)
    # The stiffest columns first (W's diagonal): the order the factor and
    # the small system's factorization take them in (README: the basis's
    # own order costs up to twice the error).
    p = sortperm(real.(diag(form.W)); rev = true)
    U′ = onDeviceOf(d, T.(form.U′[:, p]))
    W, f = form.W[p, p], form.f[p]
    X = U′ ./ sqrt.(abs.(d̃))
    Q, T̂, taken = factorOf(X; from = factor)
    negative = any(<(0), d̃)
    J = negative ? real(T).(sign.(d̃)) : nothing
    K = negative ? onHost(Q' * (J .* Q)) : nothing
    return (; declined = nothing, d̃, U′, W, f, X, Q, T̂, taken, negative, J,
            K, form, p, set)
end

# The solve for one right-hand side through the factor `fac`: q's own
# (b with the force f) where `w` is nothing, A x = w otherwise (no force),
# with the rounds. Returns (x or nothing where the small system is
# singular, the small system's path, its steps, the rounds kept, and the
# rounds' own estimate of x's error relative to ‖x‖: the last correction
# formed at the x returned, or the one applied where they stopped at u/2;
# Inf where no correction could be formed or no rounds were asked for).
function columnSolveWith(fac::NamedTuple, q::Quadratic{T},
                         w::Union{Nothing, AbstractVector} = nothing;
                         rounds::Integer = 4, small::Symbol = :refined
                         )::Tuple where {T}
    (; d̃, U′, W, f, Q, T̂, J, K) = fac
    rhs = w !== nothing ? w : q.b === nothing ? zero(d̃) .* zero(T) : q.b
    x, path, steps = formSolve(d̃, rhs, U′, W, w === nothing ? f : zero(f),
                               Q, T̂, J, K; small)
    x === nothing && return nothing, path, steps, 0, Inf
    roundsTaken, remaining = 0, Inf
    if rounds > 0
        # Rounds of refinement on the errors of q as given, in the wide type,
        # on every path (as the package's `refinementSteps = 1`): where
        # groups share rows (the stacked columns depend on each other), D has
        # negative entries or is spread over decades, x is formed from terms
        # that cancel, and Householder's factor of graded rows is not
        # accurate row by row (README: up to 1e5 ε before rounds on the lines
        # whose diagonal spreads over 8 to 16 decades; 47 ε to 0.2 on one
        # spread over 4 decades; 268 ε to 0.2 at shifted dual points). A
        # round is kept only where the correction after it is at most
        # `contraction` times it: the corrections contract, as plain
        # refinement's do where it converges. A correction through the same
        # elimination can be wrong along stiff columns (as many stacked
        # columns as rows: 4.4 to 757 ε in four rounds), and the residual is
        # no test of a round: along stiff columns it stays at its rounding
        # while the error falls (dual solves' own points: kept only where the
        # residual fell, 15 of 153 kept none and the worst error went from
        # 0.49 ε to 64). They stop where a correction is at most u/2 of x (it
        # no longer changes x rounded) or after `rounds`.
        zeroForce = zero(f)
        correction(y::AbstractVector)::Union{Nothing, AbstractVector} =
            first(formSolve(d̃, y isa Array ? packageErrors(q, y, w) :
                                   wideErrors(q, y, w),
                            U′, W, zeroForce, Q, T̂, J, K; small))
        x, roundsTaken, remaining = refinedRounds(correction, x, unitOf(T),
                                                  rounds)
    end
    return x, path, steps, roundsTaken, remaining
end

# The rounds of `columnSolveWith` on x: `correction(y)` is the solve of the
# errors of the quadratic as given at y through the same elimination
# (nothing where it cannot be formed), u the working precision's unit
# roundoff. Returns x, the rounds kept and the estimate (the last correction
# formed relative to ‖x‖; Inf where none could be).
function refinedRounds(correction::Function, x::AbstractVector, u::Float64,
                       rounds::Integer)::Tuple
    roundsTaken, remaining = 0, Inf
    relative(ν::Float64, y::AbstractVector)::Float64 =
        ν / max(Float64(norm(y)), floatmin(Float64))
    δ = correction(x)
    for round in 1:rounds
        δ === nothing && break
        ν = Float64(norm(δ))
        isfinite(ν) || break
        remaining = relative(ν, x)
        moved = x .+ δ
        if ν <= u / 2 * Float64(norm(moved))
            x, roundsTaken = moved, round
            remaining = relative(ν, x)
            break
        end
        next = correction(moved)
        (next !== nothing &&
         Float64(norm(next)) <= LIMITS.contraction * ν) || break
        x, roundsTaken, δ = moved, round, next
        remaining = relative(Float64(norm(next)), x)
    end
    return x, roundsTaken, remaining
end

# The solve of q (D diagonal, groups of columns without equalities or rule
# parts): (; x, status, negativeCount, done). `status`: :converged
# (certified count 0), :notConcave (certified count above 0), :uncertified
# (x solved, the count not certified or not asked for), :singular (x NaN:
# the small system singular in the wide type, the package's status for a
# breakdown), :smallDiagonal (x nothing: a small set, above), :unsupported
# (x nothing: outside what this covers; `done.declined` says why). `count`:
# whether to take the count (the wide congruence and a wide factorization,
# O(m³) wide work, which the solve itself does not need). `smallDiagonal`:
# the small set's threshold relative to d_max; `smallSet`: what to do with
# it (above).
function columnSolve(q::Quadratic{T}; count::Bool = true,
                     rounds::Integer = 4, factor::Symbol = :cholQR2,
                     small::Symbol = :refined,
                     smallDiagonal::Real = smallDiagonalOf(T),
                     smallSet::Symbol = :decline)::NamedTuple where {T}
    fac = columnFactorOf(q; factor, smallDiagonal, smallSet)
    if fac.declined !== nothing
        status = fac.declined === :smallDiagonal ? :smallDiagonal :
                 :unsupported
        return (; x = nothing, status, negativeCount = nothing,
                done = (; factor = :none, small = :none, steps = 0,
                        rounds = 0, τ = Inf, smallSet = 0,
                        declined = fac.declined))
    end
    x, path, steps, roundsTaken = columnSolveWith(fac, q; rounds, small)
    done(τ::Float64)::NamedTuple =
        (; factor = fac.taken, small = path, steps, rounds = roundsTaken, τ,
         smallSet = length(fac.set), declined = nothing)
    if x === nothing || !all(isfinite, x)
        b = q.b === nothing ? zero(fac.d̃) : q.b
        return (; x = x === nothing ? fill!(similar(b), NaN) : x,
                status = :singular, negativeCount = nothing, done = done(Inf))
    end
    counted, τ = nothing, Inf
    if count && !fac.negative && fac.form.groups == 1
        counted, τ = certifiedCount(fac.X, fac.Q, fac.T̂,
                                    (; fac.W, R̃ = fac.form.R̃[fac.p, :],
                                     C = fac.form.C))
    end
    status = counted === nothing ? :uncertified :
             counted == 0 ? :converged : :notConcave
    return (; x, status, negativeCount = counted, done = done(τ))
end

end # module
