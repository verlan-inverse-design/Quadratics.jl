# The families' basis and the column factor as one construction (README.md
# beside this file): a quadratic with a diagonal and factor groups in, x out.
# Nothing in the package loads it.
#
# experimental/columnFactor makes the factor in a second step at every
# point: the package's basis of the columns, U = U′R̃ (developer notes §6,
# "The columns' basis"), then X = |D|^(-1/2)U′ = QT̂ by two Gram matrices and
# two recombinations over the rows. But the basis is a factorization
# already: it takes its columns by a Cholesky factorization of their unit
# Gram matrix with the pivots chosen (`_takeFarthest`, `_takeApart`), and
# keeps the factor, `_ColumnBasis.L`, with the `order`. So the orthonormal
# factor is the basis's own, at one triangular solve over the rows and no
# Gram matrix beyond the basis's,
#
#     U = Q_E T_E R̃,   Q_E = U′T_E⁻¹,   T_E = Lᴴ (times the columns' norms),
#
# and it is held with the basis, by the package's own `_HeldBasis`, while
# the columns stay. A point has a diagonal and cores, and costs one Gram
# matrix over the rows:
#
#     N = Q_EᴴD̂⁻¹Q_E = T_DᴴT_D,   T̂ = T_D T_E,   Ŝ = T̂WT̂ᴴ,   W = R̃CR̃ᴴ,
#     (I + Ŝ)z = −T̂(Wg + f),   g = U′ᴴD̂⁻¹b,   f = R̃Cβ̃,
#     x = D̂⁻¹(b + Q_E T_D⁻¹z),
#
# which is the column factor's X̂ = D̂^(-1/2)U′ = Q̂T̂ with
# Q̂ = D̂^(-1/2)Q_E T_D⁻¹ never formed. Q_E T_E = U′ holds for any T_E, so
# the basis's factor decides only how well N is conditioned, not whether
# the solve is right: N is the identity over d where the diagonal is flat
# and Q_E orthonormal, and its Cholesky factorization is the second pass of
# a Cholesky QR whose first pass the basis made.
#
# The guard is the comparison of the two pieces. A row is divided by its
# dᵢ, and what that amplifies of a rounding is
#
#     1/|dᵢ(A⁻¹)ᵢᵢ| = 1/|1 − λᵢ|,   λᵢ = q_EᵢᴴHq_Eᵢ/dᵢ,
#     H = T_D⁻¹(I + Ŝ)⁻¹ŜT_D⁻ᴴ:
#
# the row of the held factor against what the point's small system holds
# stiffly. Where it exceeds `amplification` (16) the row's dᵢ is raised to
# about what the columns hold the row by (half of it where that is
# negative: `raise`), D̂ = D + E_SΔE_Sᵀ, and A = Â − E_SΔE_Sᵀ is solved by
# the small system of the rows raised,
#
#     Ky = x⁰_S,   K = diag(dᵢ/(d̂ᵢδᵢ)) − G_SᴴM_S,   x_S = Δ⁻¹y,
#     x = x⁰ + D̂⁻¹(E_S y + Q_E M_S y),   x⁰ = Â⁻¹(b − U′f),
#
# with G_S = Q_E,SᴴD̂_S⁻¹ and M_S = −T_D⁻¹(I + Ŝ)⁻¹T̂WT_EᴴG_S: K is
# Δ⁻¹ − (Â⁻¹)_SS with the two terms that cancel taken together by hand. No
# row is removed, so the factor keeps its rank; an entry dᵢ ≤ 0 is raised as
# any other, so D̂ ≻ 0 always, the small system is I + Ŝ always, and the
# count is i₋(A) = i₋(I + Ŝ) + i₋(K) (Haynsworth; not certified here).
#
# What is new here is the factor read off the basis, the guard and the rows
# raised. The rest is the package's and experimental/columnFactor's, called
# as it is: the basis, held or made, and the form on it (`reducedForm`,
# which calls `_groupBasis!`); W and f in the wide type (`wideCore`); the
# small system's refinement, its GMRES and its congruence in twice the
# precision (`refine`, `gmres`, `congruence`); the rungs of a factor made at
# the point (`factorOf`); the rounds on the errors of the quadratic as given
# (`refinedRounds`, `packageErrors`), which are off unless asked for.
isdefined(@__MODULE__, :ColumnSolve) ||
    include(joinpath(@__DIR__, "..", "columnFactor", "columnSolve.jl"))

module MergedFactor

using LinearAlgebra
using Quadratics: Quadratics, Quadratic, LowRank
using ..ColumnSolve: ColumnSolve

const Quad = Quadratics
const CS = ColumnSolve

# =============================================================================
# Types
# =============================================================================

# What is of the columns alone: the basis's unit columns in its own `order`
# as Q_E T_E (`TEw`: T_E in the wide type), and the squared length of each
# row of Q_E, its leverage. `columns`: the package's array of the unit
# columns that it was made of, which is the same array from point to point
# while the package's held basis serves; `given`: where the package folds
# nothing and so holds nothing, the stored columns themselves, to compare.
# `rung`: :basis (T_E read off the basis), :cholQR2 or :householder (the
# basis had no factor: made of U′).
struct ColumnSetup{T<:Number, RealT<:Real, TW<:Number}
    n::Int
    order::Vector{Int}
    QE::Matrix{T}
    TE::Matrix{T}
    TEw::Matrix{TW}
    leverage::Vector{RealT}
    columns::Any
    given::Union{Nothing, Matrix{T}}
    rung::Symbol
end

# What a caller keeps from point to point: the package's held bases (of the
# groups as one, by the group's number, as a `SolveSetup` keeps them), the
# factor made of the basis's columns, and the last point, whose raised rows
# the next starts from. `made`, `served`: how often the factor was made and
# how often it served as it was.
mutable struct Held
    const bases::Dict{Int, Quad._HeldBasis}
    setup::Union{Nothing, ColumnSetup}
    point::Any
    made::Int
    served::Int
end
Held() = Held(Dict{Int, Quad._HeldBasis}(), nothing, nothing, 0, 0)

# The small system I + Ŝ of a point, Ŝ = T_D T_E W T_Eᴴ T_Dᴴ: the factors
# and W in the wide type, the factorization of fl(I + Ŝ) in the working
# precision (Cholesky's where it is positive definite, else LU), and
# I + Ŝ's LU factorization in the wide type, formed only where the
# iterations do not settle. `steps`, `widened`: the steps of refinement and
# of GMRES taken, and the solves taken in the wide type.
mutable struct SmallSystem{T<:Number, TW<:Number}
    const TD::Matrix{T}
    const TDw::Matrix{TW}
    const TEw::Matrix{TW}
    const W::Matrix{TW}
    const F::Factorization
    const definite::Bool
    wide::Union{Nothing, Factorization}
    steps::Int
    widened::Int
end

# A point: the setup at a diagonal d, raised to d̂ on the rows `raised`,
# with its small system, the force f, and for the rows raised the small
# matrices of their correction (δ, Q_E's rows, M_S and K with its
# factorization, in the wide type; nothing where no row is raised).
# `done`: what it took.
struct PointFactor{T<:Number, RealT<:Real, TW<:Number}
    setup::ColumnSetup{T, RealT, TW}
    d::Vector{RealT}
    d̂::Vector{RealT}
    raised::Vector{Int}
    small::SmallSystem{T, TW}
    f::Vector{TW}
    correction::Union{Nothing, NamedTuple}
    done::NamedTuple
end

# =============================================================================
# The solve
# =============================================================================

# The solve of q (a diagonal and factor groups, without equalities,
# couplings, offset parts or rule parts): (; x, status, negativeCount,
# done). `status`: :solved, or :unsupported (x nothing; `done.declined` says
# why). `negativeCount`: the count of A's negative eigenvalues by the small
# systems' inertias, not certified (nothing without `count`).
#   held: what the caller keeps from point to point (`Held`); nothing for a
#     basis and a factor made of all the columns at this call.
#   amplification: the bound τ on what dividing a row by its diagonal entry
#     may amplify before the row is raised (Inf: none is raised but those
#     with dᵢ ≤ 0).
#   rounds: rounds of refinement on the errors of q as given.
#   passes: 2 for a second Gram matrix over the rows when the factor is
#     made, after which Q_E is orthonormal to its rounding.
#   byEntries: W and f by the entries that are not zero (`coreByEntries`).
#   diagnose: whether N's and K's condition numbers are taken, for the
#     record (two small eigenvalue problems a point).
function mergedSolve(q::Quadratic{T}; held::Union{Nothing, Held} = nothing,
                     amplification::Real = 16, rounds::Integer = 0,
                     passes::Integer = 1, count::Bool = true,
                     byEntries::Bool = false,
                     diagnose::Bool = false)::NamedTuple where {T}
    declined(why::Symbol)::NamedTuple =
        (; x = nothing, status = :unsupported, negativeCount = nothing,
         done = (; declined = why))
    why = unsupported(q)
    why === nothing || return declined(why)
    form, one = formOf(q, held)
    size(form.U′, 2) == 0 && return declined(:unsupported)
    setup = setupOf(held, form, one; passes)
    W, f = coreOf(form, setup, T; byEntries)
    from = held === nothing ? nothing : held.point
    point = pointFactor(setup, Vector{real(T)}(q.D.diag), W, f;
                        amplification, from, diagnose)
    point isa Symbol && return declined(point)
    held === nothing || (held.point = point)
    x, taken = solveAt(point, q; rounds)
    return (; x, status = :solved,
            negativeCount = count ? negativeCount(point) : nothing,
            done = merge(point.done, taken))
end

# Why q is outside what this covers (as `columnFactorOf` declines), or
# nothing.
function unsupported(q::Quadratic)::Union{Nothing, Symbol}
    (q.D === nothing || q.lowRank === nothing || isempty(q.lowRank)) &&
        return :unsupported
    q.couplings === nothing || return :couplings
    q.offsets === nothing || return :offsets
    q.rules === nothing || return :rules
    Quad.isMixed(q) && return :mixed
    any(g -> g.hard, q.lowRank) && return :unsupported
    return nothing
end

# q's groups as one on the package's basis (`reducedForm`), the basis made
# of all the columns or kept up from the caller's held one; with the
# quadratic of the one group.
function formOf(q::Quadratic{T}, held::Union{Nothing, Held} = nothing
                )::Tuple{NamedTuple, Quadratic{T}} where {T}
    one = asOneGroup(q)
    return CS.reducedForm(one, 1, held === nothing ? nothing : held.bases),
           one
end

# The factor for a form: the caller's held one where it is of the same
# columns, else made (and held). The same columns: the package's own array
# of the held basis's unit columns, or, where the package folds nothing,
# stored columns that differ in no bit (`_changedColumns`), unless the
# package brought them to one by powers of two first (`_evenColumns`,
# which reads the cores too).
function setupOf(held::Union{Nothing, Held}, form::NamedTuple,
                 one::Quadratic{T}; passes::Integer = 1
                 )::ColumnSetup where {T}
    U = only(one.lowRank).U
    plain = form.columns === nothing && U isa Matrix{T} &&
            Quad._evenColumns(one) === one
    if held !== nothing && held.setup !== nothing
        setup = held.setup
        same = form.columns !== nothing ? form.columns === setup.columns :
               plain && setup.given !== nothing &&
               size(setup.given) == size(U) &&
               !any(Quad._changedColumns(U, setup.given))
        same && (held.served += 1; return setup)
    end
    setup = columnSetup(form, one.n, T; passes,
                        given = held !== nothing && plain ? copy(U) : nothing)
    held === nothing || (held.setup = setup; held.made += 1)
    return setup
end

# The factor of a form's unit columns: Q_E = U′[:, order]T_E⁻¹ with the
# basis's own order and factor (`basisFactor`), by one triangular solve
# over the rows (`rightSolve`); with `passes` = 2, a Gram matrix of Q_E and
# its Cholesky factor after it. Where the basis has no factor, Cholesky QR
# twice of the columns as they stand, or Householder's reflections.
function columnSetup(form::NamedTuple, n::Int, ::Type{T};
                     passes::Integer = 1,
                     given::Union{Nothing, Matrix} = nothing
                     )::ColumnSetup where {T}
    TW = CS.wideType(T)
    m = size(form.U′, 2)
    U′ = zeros(T, n, m)
    U′[form.rows, :] .= form.U′
    found = basisFactor(form, T)
    if found === nothing
        order = collect(1:m)
        made = CS.cholQR(U′, 2)
        QE, TE = made === nothing ? CS.householderQR(U′) : made
        rung = made === nothing ? :householder : :cholQR2
        size(TE, 1) == size(TE, 2) ||
            error("the basis has more columns than rows")
    else
        order, TE = found
        QE, rung = CS.rightSolve(U′[:, order], TE), :basis
        for _ in 2:passes
            F = cholesky(Hermitian(QE' * QE); check = false)
            issuccess(F) && all(isfinite, F.U) || break
            QE, TE = CS.rightSolve(QE, Matrix(F.U)), F.U * TE
        end
    end
    return ColumnSetup{T, real(T), TW}(
        n, order, QE, TE, TW.(TE), vec(sum(abs2, QE; dims = 2)),
        form.columns, given, rung)
end

# The order and the factor that the package's basis has of a form's unit
# columns, U′[:, order] = Q T_E with Q orthonormal to the rounding of the
# Gram matrix's Cholesky factorization: T_E = Lᴴ times the columns' norms,
# L the factor of the unit Gram matrix that the basis took its columns by
# (`_ColumnBasis.L`, `order`). A group that the package folds nothing of
# has no basis: its columns are all apart, and the same factorization of
# their Gram matrix, the stiffest first, takes them all (`_takeApart`, as
# `_allApart` runs it). Nothing where the factor does not cover the
# columns.
function basisFactor(form::NamedTuple, ::Type{T}
                     )::Union{Nothing, Tuple} where {T}
    m = size(form.U′, 2)
    if form.basis !== nothing
        (; order, L, gram) = form.basis
        norms = Quad._gramNorms(gram) .* Quad._unitScales(form.basis)
    else
        keep = [j for j in axes(form.gram, 1) if !iszero(form.gram[j, j])]
        G = form.gram[keep, keep]
        lengths = Quad._gramNorms(G)
        weights = Quad._columnWeights(G, form.C[keep, keep])
        stiffest = sortperm(Quad._stiffnesses(weights, G); rev = true)
        taken = Quad._takeApart(G, lengths, Int[], zeros(T, 0, 0), stiffest)
        order, L = taken.order, taken.L
        norms = lengths .* inv.(2 .* Quad._columnScales(G))
    end
    (length(order) == m && size(L) == (m, m) && all(isfinite, L)) ||
        return nothing
    return order, Matrix(L') .* transpose(norms[order])
end

# W = R̃CR̃ᴴ and f = R̃Cβ̃ in the wide type (`wideCore`), in the setup's
# order; `byEntries`: by the entries of R̃ and C that are not zero
# (`coreByEntries`).
function coreOf(form::NamedTuple, setup::ColumnSetup, ::Type{T};
                byEntries::Bool = false)::Tuple where {T}
    W, f = byEntries ? coreByEntries(form, T) : CS.wideCore(form, T)
    p = setup.order
    return W[p, p], f[p]
end

# `wideCore`'s W and f summed over the entries of R̃ and C that are not
# zero, the sizes of the terms in the working precision: the same sums
# (to the wide type's rounding: their order differs) and the same rule for
# an entry that is zero, at a cost that follows what the core couples
# and not the square of the columns' number. A lever on the point's cost,
# measured in cost.jl; in the package it is the first half of
# `_decomposedForm`, which `wideCore` copies.
function coreByEntries(form::NamedTuple, ::Type{T})::Tuple where {T}
    TW, RealT = CS.wideType(T), real(T)
    (; R̃, β̃, C, left) = form
    m = size(R̃, 1)
    rows = [findall(!iszero, view(R̃, :, j)) for j in axes(R̃, 2)]
    W, f = zeros(TW, m, m), zeros(TW, m)
    terms, along = zeros(RealT, m, m), zeros(RealT, m)
    kept, keptAlong = zeros(RealT, m, m), zeros(RealT, m)
    for k in axes(C, 2), j in axes(C, 1)
        c = C[j, k]
        iszero(c) && continue
        both = !left[j] && !left[k]
        for a in rows[j]
            vc = R̃[a, j] * TW(c)
            sizeA = RealT(abs(R̃[a, j])) * abs(c)
            f[a] += vc * β̃[k]
            along[a] += sizeA * RealT(abs(β̃[k]))
            both && (keptAlong[a] += sizeA * RealT(abs(β̃[k])))
            for b in rows[k]
                W[a, b] += vc * conj(R̃[b, k])
                term = sizeA * RealT(abs(R̃[b, k]))
                terms[a, b] += term
                both && (kept[a, b] += term)
            end
        end
    end
    W = (W .+ W') ./ 2
    ofSum = 100 * RealT(eps(real(TW)))
    ofLeft = Quad._LEFT_TO * eps(RealT) * form.rounding
    for b in 1:m, a in 1:m
        lost = max(terms[a, b] - kept[a, b], 0)
        abs(W[a, b]) <= ofLeft * lost + ofSum * terms[a, b] &&
            (W[a, b] = zero(TW))
    end
    for a in 1:m
        lost = max(along[a] - keptAlong[a], 0)
        abs(f[a]) <= ofLeft * lost + ofSum * along[a] && (f[a] = zero(TW))
    end
    return W, f
end

# The point of a setup at the diagonal d and the core and force W, f on the
# setup's columns (`coreOf`), or why there is none (:unsupported: no
# positive entry in the diagonal). `amplification`: the bound τ; `sweeps`:
# the most times rows are raised; `from`: the point before it on the same
# setup, whose raised rows start raised here where they still are far above
# their entries.
function pointFactor(setup::ColumnSetup{T, RealT, TW}, d::Vector{RealT},
                     W::Matrix{TW}, f::Vector{TW};
                     amplification::Real = 16, sweeps::Integer = 6,
                     from = nothing, diagnose::Bool = false
                     )::Union{Symbol, PointFactor} where {T, RealT, TW}
    any(>(0), d) || return :unsupported
    d̂ = copy(d)
    # An entry that is not positive starts at the largest: the sweeps raise
    # it further where the columns hold its row by more.
    d̂[d .<= 0] .= maximum(d)
    if from isa PointFactor && from.setup === setup
        for i in from.raised
            (d[i] <= 0 || from.d̂[i] > 4 * d[i]) && (d̂[i] = from.d̂[i])
        end
    end
    grams, swept, κN, rung = 0, 0, RealT(NaN), :held
    small, ρ = nothing, RealT[]
    while true
        TD, κN, rung = pointGram(setup, d̂; diagnose)
        grams += 1
        small = smallSystem(TD, setup, W)
        ρ = amplified(setup, d̂, small)
        over = findall(>(amplification), abs.(ρ))
        (isempty(over) || swept == sweeps) && break
        d̂[over] .*= clamp.(raise.(ρ[over]), RealT(2), RealT(2)^40)
        swept += 1
    end
    raised = findall(d̂ .!= d)
    correction = isempty(raised) ? nothing :
                 raisedCorrection(setup, d, d̂, raised, small)
    done = (; grams, sweeps = swept, raised = length(raised),
            left = isempty(ρ) ? one(RealT) : maximum(abs, ρ), κN,
            κK = correction === nothing || !diagnose ? one(RealT) :
                 RealT(cond(RealT.(real.(correction.K)))),
            factor = rung, setup = setup.rung)
    return PointFactor{T, RealT, TW}(setup, d, d̂, raised, small, f,
                                     correction, done)
end

# x for q's own right-hand side, b with the force of the groups' offsets,
# at the point; or A⁻¹w for a column w, or the columns of a matrix (no
# force). With `rounds`, the rounds of experimental/columnFactor on the
# errors of q as given in the wide type (`refinedRounds`).
# Returns x and (; rounds, estimate, cancellation, steps, widened): the
# rounds kept, their estimate of x's error (Inf without rounds),
# max|rhsᵢ/d̂ᵢ| / max|xᵢ|, what the sum that forms x cancels, and the small
# system's steps and solves in the wide type so far.
function solveAt(point::PointFactor{T, RealT, TW}, q::Quadratic{T},
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0)::Tuple where {T, RealT, TW}
    b = w !== nothing ? Array{T}(w) :
        q.b === nothing ? zeros(T, point.setup.n) : Vector{T}(q.b)
    x = applyInverse(point, b, w === nothing ? point.f : nothing)
    largest = maximum(abs, x)
    cancellation = iszero(largest) ? zero(RealT) :
                   maximum(abs, b ./ point.d̂) / largest
    kept, estimate = 0, Inf
    if rounds > 0 && x isa Vector
        correction(y::AbstractVector)::AbstractVector =
            applyInverse(point, CS.packageErrors(q, y, w), nothing)
        x, kept, estimate = CS.refinedRounds(correction, x, CS.unitOf(T),
                                             rounds)
    elseif rounds > 0
        # (Column by column; the fewest rounds kept and the largest estimate.)
        kept, estimate = rounds, 0.0
        for j in axes(x, 2)
            column(y::AbstractVector)::AbstractVector =
                applyInverse(point, CS.packageErrors(q, y, b[:, j]), nothing)
            y, k, e = CS.refinedRounds(column, x[:, j], CS.unitOf(T), rounds)
            x[:, j] .= y
            kept, estimate = min(kept, k), max(estimate, e)
        end
    end
    return x, (; rounds = kept, estimate, cancellation,
               steps = point.small.steps, widened = point.small.widened)
end

# The count of A's negative eigenvalues at the point: those of I + Ŝ and of
# the raised rows' K, each by the package's inertia in the wide type
# (`hermitianInertia`); none of I + Ŝ where its Cholesky factorization in
# the working precision went through. Not certified: nothing bounds the
# factor's rounding here.
function negativeCount(point::PointFactor)::Int
    small = point.small
    count = small.definite ? 0 : Quad.hermitianInertia(wideSystem(small))[2]
    point.correction === nothing && return count
    return count + Quad.hermitianInertia(point.correction.K)[2]
end

# =============================================================================
# The setup's helpers
# =============================================================================

# q with all its groups as one, on every row of one block: the columns
# stacked (zero outside each group's rows), the cores block by block, so
# that the package's basis is one across the groups. q itself where it has
# one group on all its rows.
function asOneGroup(q::Quadratic{T})::Quadratic{T} where {T}
    groups = q.lowRank
    length(groups) == 1 && length(q.layout.sizes) == 1 &&
        size(only(groups).U, 1) == q.n && return q
    r = sum(g -> size(g.U, 2), groups)
    U, C, β = zeros(T, q.n, r), zeros(T, r, r), zeros(T, r)
    at = 0
    for g in groups
        rows = Quad._supportRows(collect(1:q.n), q.layout, g.support)
        columns = at+1:at+size(g.U, 2)
        U[rows, columns] .= Array(g.U)
        C[columns, columns] .= Array(g.C)
        β[columns] .= Array(g.β)
        at = last(columns)
    end
    return Quadratic{T}(q.n; b = q.b === nothing ? nothing : Array(q.b),
                        D = Array(q.D.diag),
                        lowRank = [LowRank{T}(U, β, C)],
                        completeSquares = false)
end

# =============================================================================
# The point's helpers
# =============================================================================

# N = Q_EᴴD̂⁻¹Q_E, one Gram matrix over the rows, and its Cholesky factor
# T_D (N = T_DᴴT_D), with N's condition number where asked. Where N is not
# positive definite in the working precision the factor is made at the
# point, of D̂^(-1/2)Q_E, by the column factor's rungs (`factorOf`).
function pointGram(setup::ColumnSetup{T, RealT}, d̂::Vector{RealT};
                   diagnose::Bool = false)::Tuple where {T, RealT}
    scaled = setup.QE ./ sqrt.(d̂)
    N = Hermitian(scaled' * scaled)
    κN = RealT(NaN)
    if diagnose
        values = eigvals(N)
        κN = values[1] > 0 ? values[end] / values[1] : RealT(Inf)
    end
    F = cholesky(N; check = false)
    issuccess(F) && all(isfinite, F.U) && return Matrix(F.U), κN, :held
    _, TD, rung = CS.factorOf(scaled)
    size(TD, 1) == size(TD, 2) ||
        error("the factor at the point has fewer rows than columns")
    return TD, κN, rung
end

# The small system of a point: fl(I + Ŝ) factored in the working precision,
# by Cholesky where it is positive definite and by LU otherwise (as
# `smallSolve` of experimental/columnFactor, the factorization kept for
# the point's solves).
function smallSystem(TD::Matrix{T}, setup::ColumnSetup{T, RealT, TW},
                     W::Matrix{TW})::SmallSystem{T, TW} where {T, RealT, TW}
    k = size(TD, 1)
    T̂ = UpperTriangular(TD) * UpperTriangular(setup.TE)
    Ŝ = T̂ * T.(W) * T̂'
    M = Matrix{T}(I, k, k) .+ (Ŝ .+ Ŝ') ./ 2
    F = cholesky(Hermitian(M); check = false)
    definite = issuccess(F)
    return SmallSystem{T, TW}(TD, TW.(TD), setup.TEw, W,
                              definite ? F : lu(M; check = false), definite,
                              nothing, 0, 0)
end

# T̂y = T_D(T_E y) and T̂ᴴy for y in the wide type: the two factors one
# after the other, so that their product is not rounded.
(onto(small::SmallSystem{T, TW}, y::AbstractVecOrMat{TW}
      )::AbstractVecOrMat{TW}) where {T, TW} =
    UpperTriangular(small.TDw) * (UpperTriangular(small.TEw) * y)
(back(small::SmallSystem{T, TW}, y::AbstractVecOrMat{TW}
      )::AbstractVecOrMat{TW}) where {T, TW} =
    UpperTriangular(small.TEw)' * (UpperTriangular(small.TDw)' * y)

# (I + Ŝ)y for y in the wide type, by products: Ŝ is not formed.
(timesSmall(small::SmallSystem{T, TW}, y::AbstractVector{TW}
            )::Vector{TW}) where {T, TW} =
    y .+ onto(small, small.W * back(small, y))

# I + Ŝ in the wide type, formed by the congruences of
# experimental/columnFactor (the package's kernel for products in twice the
# precision).
function wideSystem(small::SmallSystem{T, TW})::Matrix{TW} where {T, TW}
    k = size(small.TD, 1)
    onE = CS.congruence(T.(small.TEw), small.W)
    return Matrix{TW}(I, k, k) .+ CS.congruence(small.TD, onE)
end

# z with (I + Ŝ)z = v in the wide type, by the rungs of
# experimental/columnFactor's `smallSolve` on the point's factorization:
# refinement on Cholesky's factors, the residuals by products in the wide
# type (`refine`), until a step no longer changes z rounded to the working
# precision, or, `tight`, to 2^10 roundings of the wide type (what the
# raised rows' small matrices are formed from); GMRES with the factorization
# as its preconditioner (`gmres`) where the refinement does not settle or
# the system is indefinite; and I + Ŝ formed and factored in the wide type,
# once a point, where neither settles, and for a `tight` solve that the
# refinement does not reach. For a matrix of right-hand sides, column by
# column.
function solveSmall!(small::SmallSystem{T, TW}, v::AbstractVector{TW};
                     tight::Bool = false)::Vector{TW} where {T, TW}
    times(y::Vector{TW})::Vector{TW} = timesSmall(small, y)
    if small.definite
        to = tight ? 2.0^10 * Float64(eps(real(TW))) : CS.unitOf(T) / 2
        z, steps, converged = CS.refine(times, small.F, Vector(v), T; to)
        small.steps += steps
        converged && return z
    end
    if !tight && issuccess(small.F)
        z, steps, converged = CS.gmres(times, y -> TW.(small.F \ T.(y)),
                                       Vector(v), CS.LIMITS.gmresSteps)
        small.steps += steps
        converged && return z
    end
    small.wide === nothing &&
        (small.wide = lu(wideSystem(small); check = false))
    small.widened += 1
    return small.wide \ v
end
function solveSmall!(small::SmallSystem{T, TW}, V::AbstractMatrix{TW};
                     tight::Bool = false)::Matrix{TW} where {T, TW}
    Z = Matrix{TW}(undef, size(V)...)
    for j in axes(V, 2)
        Z[:, j] .= solveSmall!(small, V[:, j]; tight)
    end
    return Z
end

# What dividing each row by its d̂ᵢ amplifies, with its sign:
# ρᵢ = 1/(d̂ᵢ(Â⁻¹)ᵢᵢ) = 1/(1 − λᵢ), λᵢ = q_EᵢᴴHq_Eᵢ/d̂ᵢ with
# H = T_D⁻¹(I + Ŝ)⁻¹ŜT_D⁻ᴴ, in the working precision: (Â⁻¹)ᵢᵢ = 1/(d̂ᵢ + sᵢ)
# with sᵢ what the columns hold the row by beside its entry, so that
# ρᵢ = 1 + sᵢ/d̂ᵢ, negative where cores of negative sign hold it by more
# than the entry. A row with ‖q_Eᵢ‖²‖H‖/d̂ᵢ ≤ 1/2 is amplified by two at the
# most and has that bound for its reading: its leverage in the held factor
# against the point's small matrix, one comparison a row (‖H‖ by its
# largest column sum). The others are few.
function amplified(setup::ColumnSetup{T, RealT}, d̂::Vector{RealT},
                   small::SmallSystem{T})::Vector{RealT} where {T, RealT}
    P = I - inv(small.F)                 # (I + Ŝ)⁻¹Ŝ
    X = UpperTriangular(small.TD) \ Matrix{T}(P)
    H = Matrix(X / UpperTriangular(small.TD)')
    H = (H .+ H') ./ 2
    bound = opnorm(H, 1)
    share = setup.leverage .* bound ./ d̂
    ρ = 1 ./ (1 .- min.(share, RealT(1) / 2))
    for i in findall(>(RealT(1) / 2), share)
        row = view(setup.QE, i, :)
        ρ[i] = 1 / (1 - real(dot(row, H, row)) / d̂[i])
    end
    return ρ
end

# By how much the entry of a row amplified by ρ is raised: to what the
# columns hold the row by, sᵢ = d̂ᵢ(ρ − 1), where that is positive, at which
# the row is amplified by two; to half of it where it is negative, at which
# the entry and the hold leave half the hold between them, amplified by one.
# (Raised to all of a negative hold the entry would cancel it, and the
# raised system be singular along the row.)
raise(ρ::Real)::Real = ρ > 0 ? ρ - 1 : (1 - ρ) / 2

# The small matrices of the rows raised: δ = d̂_S − d_S, the rows Q_E,S,
# G_S = Q_E,SᴴD̂_S⁻¹, M_S = −T_D⁻¹(I + Ŝ)⁻¹T̂WT_EᴴG_S and
# K = diag(dᵢ/(d̂ᵢδᵢ)) − G_SᴴM_S with its LU factorization, in the wide
# type: the small system's solutions for them to that type's rounding
# (`tight`), since K may be far worse conditioned than the rows it corrects.
function raisedCorrection(setup::ColumnSetup{T, RealT, TW},
                          d::Vector{RealT}, d̂::Vector{RealT},
                          raised::Vector{Int}, small::SmallSystem{T, TW}
                          )::NamedTuple where {T, RealT, TW}
    δ = TW.(d̂[raised]) .- TW.(d[raised])
    QS = TW.(setup.QE[raised, :])                        # s × m
    G = Matrix(QS') ./ transpose(TW.(d̂[raised]))        # m × s
    forces = small.W * (UpperTriangular(small.TEw)' * G)
    Z = solveSmall!(small, -onto(small, forces); tight = true)
    M = UpperTriangular(small.TDw) \ Z
    K = Matrix(Diagonal(TW.(d[raised]) ./ (TW.(d̂[raised]) .* δ))) .-
        G' * M
    K = (K .+ K') ./ 2
    return (; δ, QS, M, K, F = lu(K; check = false))
end

# Â⁻¹(rhs − U′force) through the point, then the raised rows' correction:
# A⁻¹(rhs − U′force), for a vector or the columns of a matrix (`force`: f,
# or nothing for a plain right-hand side). With rows raised, their own part
# of the solution is taken in the wide type throughout and rounded once.
function applyInverse(point::PointFactor{T, RealT, TW}, rhs::VecOrMat{T},
                      force::Union{Nothing, Vector{TW}}
                      )::VecOrMat{T} where {T, RealT, TW}
    (; setup, d̂, raised, small, correction) = point
    g = TW.(setup.QE' * (rhs ./ d̂))
    forces = small.W * (UpperTriangular(small.TEw)' * g)
    force === nothing || (forces .+= force)
    z = solveSmall!(small, -onto(small, forces);
                    tight = correction !== nothing)
    x = (rhs .+ setup.QE * (UpperTriangular(small.TD) \ T.(z))) ./ d̂
    correction === nothing && return x
    # The raised rows of x⁰ in the wide type, as K's right-hand side.
    lift = UpperTriangular(small.TDw) \ z
    x⁰ = (TW.(selectdim(rhs, 1, raised)) .+ correction.QS * lift) ./
         TW.(d̂[raised])
    y = correction.F \ x⁰
    more = setup.QE * T.(correction.M * y)
    selectdim(more, 1, raised) .+= T.(y)
    x .+= more ./ d̂
    selectdim(x, 1, raised) .= T.(y ./ correction.δ)
    return x
end

end # module
