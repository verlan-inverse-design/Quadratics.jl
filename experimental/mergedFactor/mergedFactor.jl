# The columns' basis and the column factor as one construction (README.md
# beside this file): a quadratic in (its diagonal, in parts with centres or
# not, pointwise couplings, factor groups, equalities, rule parts; on one
# field or mixed), x out, with the wall's span eliminated where one is
# named. Nothing in the package loads it.
#
# experimental/columnFactor makes the factor in a second step at every
# point: the package's basis of the columns, U = U′R̃ (developer notes §6,
# "The columns' basis"), then X = |D|^(-1/2)U′ = QT̂ by two Gram matrices and
# two recombinations over the rows. But the basis is a factorization
# already: it takes its columns by a Cholesky factorization of their unit
# Gram matrix with the pivots chosen (`_takeFarthest`, `_takeApart`), the
# equalities' columns first, and keeps the factor, `_ColumnBasis.L`, with
# the `order`. So the orthonormal factor is the basis's own, at one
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
# which is the column factor's X̂ = D̂^(-1/2)[F′ U′] = Q̂T̂ with
# Q̂ = D̂^(-1/2)Q_E T_D⁻¹ never formed. The equalities F′ᴴx + φ′ = 0 prescribe
# the leading coordinates z₁, and the small system is that of the columns'
# block. Q_E T_E = [F′ U′] holds for any T_E, so the basis's factor decides
# only how well N is conditioned, not whether the solve is right.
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
# (`leftOf`), which is right to a few roundings however small the entry is
# beside what holds its row. Where |ρᵢ| exceeds `amplification` (16) the
# row's dᵢ is raised (`raise`), D̂ = D + E_SΔE_Sᵀ, and A = Â − E_SΔE_Sᵀ is
# solved by the small system of the rows raised,
#
#     Ky = x⁰_S,   K = diag(dᵢ/(d̂ᵢδᵢ)) − G_SᴴM_S,   x_S = Δ⁻¹y,
#     x = x⁰ + D̂⁻¹(E_S y + Q_E M_S y),
#
# with G_S = Q_E,SᴴD̂_S⁻¹ and Q_E M_S what the point's solve makes of unit
# loads on the rows. Which rows, and to what, is settled from the first
# factorization's small matrices (`sweptRaise`: the raise is a change of low
# rank), so that a point takes two Gram matrices as a rule (three at the
# most on the programs measured; four is the limit). No row is removed. An
# entry that is not positive starts at the
# largest entry, and so does one that is not told from zero beside what
# holds its row (`drowning`, before anything is factored; `unread`, where
# the reading is within its own rounding of zero), so D̂ ≻ 0 always and the
# small system is I + Ŝ always.
#
# Where nearly every row would be raised (as many columns as rows) the
# factored form has nothing to gain: there the quadratic is solved on the
# equalities' subspace as a dense matrix in the wide type (`reducedPoint`),
# where that matrix's condition number leaves the working precision's
# digits, and by the factored form otherwise. A dozen rows with as many
# columns go there before anything else.
#
# The wall's span is eliminated as the package eliminates it (developer
# notes §6, "The wall's span eliminated"), by the package's own parts: the
# span's columns as equalities of the held quadratic, whose solve is the one
# above, and A⁻¹ = B⁺ + VΘ⁻¹Vᴴ with the span's Schur complement formed and
# diagonalized in the extended precision.
#
# A round of refinement takes the errors of a solution in factored form,
# b − Ax = ρ₀ + U′σ: ρ₀ over the rows, small, and σ the stiff columns'
# forces, which enter the small system in the wide type and are never
# multiplied out over the rows, where they would round the rest away. It
# takes them of the form on the basis first, and then of the quadratic as
# stored, which is what the form represents to its columns' rounding: near
# a wall that rounding shows in the solution.
#
# What is new here is the factor read off the basis, the equalities by
# their coordinates, the guard, the rows raised, the factored errors and
# the dense solve on the equalities' subspace.
# The rest is the package's and experimental/columnFactor's, called as it
# is: the basis, held or made, and the form on it (`reducedForm`, which
# calls `_groupBasis!`); W and f in the wide type (`wideCore`); the small
# system's refinement, its GMRES and its congruence in twice the precision
# (`refine`, `gmres`, `congruence`); the rungs of a factor made at the point
# (`factorOf`); the rounds' rule (`refinedRounds`); the span's parts
# (`_wallSpan`, `_heldToSpan`, `_wallSchur`, `_wallRefined`,
# `_wallDiagonalized`); and the count's certificate (`_countWithin`).
#
# The parts beyond a diagonal and factor groups each go by what the
# package has for them: the centres of the diagonal's parts into the
# right-hand side; pointwise couplings by the package's factorization of
# the pointwise part, in whose basis the point is made (`pointwiseAt`); a
# mixed quadratic on its realification (`working`); and rule parts as a
# border of the package's own solve of the quadratic without its factor
# groups, from one setup that is kept (`rulePoint`).
isdefined(@__MODULE__, :ColumnSolve) ||
    include(joinpath(@__DIR__, "..", "columnFactor", "columnSolve.jl"))

module MergedFactor

using LinearAlgebra
using Quadratics: Quadratics, Quadratic, LowRank
using ..ColumnSolve: ColumnSolve

const Quad = Quadratics
const CS = ColumnSolve

# =============================================================================
# Over the rows
# =============================================================================

# The arrays over the rows are the quadratic's own kind, a host Array or a
# device's: the columns and their factor Q_E, the right-hand sides and the
# solutions, and the guard's vectors (the diagonal as given and as raised,
# the leverages, what each row is amplified by). Everything of the columns'
# order is on the host, in the wide type where the solve needs it, and so
# are the few rows that the guard reads or raises, which are gathered
# (`entries`, `gathered`) and written back (`setEntries!`). The package's
# helpers carry between the two: `_movedTo` (an array where another is,
# itself where it is there already), `_onHost`, `_indexSet` (host indices
# for a gather or a scatter there), `_deviceRow`.

# An array that says where q's arrays are (an empty host one for a
# quadratic that holds none).
arraysOf(q::Quadratic{T}) where {T} = something(Quad._deviceArray(q), T[])
onDevice(X::AbstractArray)::Bool = Quad._isOnDevice(X)
onDevice(q::Quadratic)::Bool = onDevice(arraysOf(q))

# X where `like` is: itself if it is there.
onRows(like::AbstractArray, X::AbstractArray)::AbstractArray =
    Quad._movedTo(like, X)

# AB for arrays over the rows. On the host it is LinearAlgebra's product,
# by which every record of this folder was made; on a device the package's
# (`multiply`: the device's product, and column by column where cuBLAS
# takes a thin right factor slowly, with the two factors of a Gram matrix
# kept apart from cuBLAS's slow symmetric update).
times(A::AbstractVecOrMat, B::AbstractVecOrMat)::AbstractVecOrMat =
    onDevice(A) || onDevice(B) ? Quad.multiply(A, B) : A * B

# The rows `rows` of a matrix over the rows, on the host.
gathered(X::AbstractMatrix, rows::AbstractVector{Int})::Matrix =
    Quad._onHost(X[Quad._indexSet(X, rows), :])

# The entries `rows` of a vector over the rows, on the host; values written
# at them; and the rows at which a mask over the rows holds, on the host.
entries(v::AbstractVector, rows::AbstractVector{Int})::Vector =
    onDevice(v) ? Quad._onHost(v[Quad._indexSet(v, rows)]) : v[rows]
function setEntries!(v::AbstractVector, rows::AbstractVector{Int},
                     values)::AbstractVector
    isempty(rows) && return v
    if onDevice(v)
        v[Quad._indexSet(v, rows)] =
            values isa AbstractVector ? onRows(v, values) :
            onRows(v, fill(convert(eltype(v), values), length(rows)))
    else
        v[rows] .= values
    end
    return v
end
hostIndices(mask::AbstractVector{Bool})::Vector{Int} =
    onDevice(mask) ? Vector{Int}(Quad._onHost(findall(mask))) : findall(mask)

# M with its columns scaled by the host vector v.
byColumns(M::AbstractMatrix, v::AbstractVector)::AbstractMatrix =
    M isa Array ? M .* transpose(v) : M .* Quad._deviceRow(M, v)

# Columns on the rows `rows` of n as columns on every row, zeros elsewhere;
# the columns themselves where their rows are all of them.
function onAllRows(columns::AbstractMatrix{T}, rows::Vector{Int}, n::Int
                   )::AbstractMatrix{T} where {T}
    rows == 1:n && return columns
    U = fill!(similar(columns, T, n, size(columns, 2)), 0)
    U[Quad._indexSet(U, rows), :] = columns
    return U
end

# =============================================================================
# Types
# =============================================================================

# What is of the columns alone: the unit columns of the equalities (`p` of
# them, first) and of the basis in the factor's order, U = Q_E T_E (`Ut`:
# Uᴴ, for the products in the wide type; `TEw`: T_E in that type), the
# equalities' offsets on their unit columns, φ′, and the squared length of
# each row of Q_E, its leverage. `order`: the form's columns in the
# factor's order. `columns`: the package's array of the unit columns that
# the factor was made of, which is the same array from point to point while
# the package's held basis serves; `given`: where the package folds nothing
# and so holds nothing, the stored columns themselves, to compare. `rung`:
# :basis (T_E read off the basis), :cholQR2 or :householder (the basis had
# no factor: made of U). `base`: nothing, or for a setup in the basis of a
# point's pointwise factorization (`inFactorBasis`) the setup of the columns
# that it was brought from. `sets`: nothing, or for the setup of groups in
# sets that share no row (`columnSets`) each set's own setup with its rows
# and its columns here; `parts`: the rows and columns of the sets of
# columns that share no row as the columns stand (none: all as one), by
# which the point's Gram matrix is formed. U, Q_E and the leverages are over
# the rows, where the quadratic's arrays are. `wide`:
# the columns on the host with their adjoint laid out, for the products in
# the wide type, made when a round first asks (`hostColumns`); `twin`: for a
# setup on a device, the same on the host, made when a round or a
# certificate first asks (`hostTwin`).
struct ColumnSetup{T<:Number, RealT<:Real, TW<:Number}
    n::Int
    p::Int
    order::Vector{Int}
    U::AbstractMatrix{T}
    QE::AbstractMatrix{T}
    TE::Matrix{T}
    TEw::Matrix{TW}
    φ::Vector{TW}
    leverage::AbstractVector{RealT}
    columns::Any
    given::Any
    rung::Symbol
    base::Any
    sets::Any
    parts::Vector{Tuple{Vector{Int}, Vector{Int}}}
    wide::Base.RefValue{Any}
    twin::Base.RefValue{Any}
end
(ColumnSetup{T, RealT, TW}(n, p, order, U, QE, TE, TEw, φ, leverage, columns,
                           given, rung, base, sets, parts
                           )::ColumnSetup{T, RealT, TW}) where {T, RealT, TW} =
    ColumnSetup{T, RealT, TW}(n, p, order, U, QE, TE, TEw, φ, leverage,
                              columns, given, rung, base, sets, parts,
                              Ref{Any}(nothing), Ref{Any}(nothing))

const _NO_PARTS = Tuple{Vector{Int}, Vector{Int}}[]

# A host setup's columns [F′ U′] with their adjoint laid out, for the
# products in the wide type (the package's kernel of which is the host's).
function hostColumns(setup::ColumnSetup{T})::NamedTuple where {T}
    if setup.wide[] === nothing
        U = setup.U isa Matrix{T} ? setup.U :
            Matrix{T}(Quad._onHost(setup.U))
        setup.wide[] = (; U, Ut = Matrix(U'))
    end
    return setup.wide[]::@NamedTuple{U::Matrix{T}, Ut::Matrix{T}}
end

# A setup on the host: itself there, and for one on a device its columns
# and its factor brought over, once.
function hostTwin(setup::ColumnSetup{T, RealT, TW}
                  )::ColumnSetup{T, RealT, TW} where {T, RealT, TW}
    onDevice(setup.QE) || return setup
    if setup.twin[] === nothing
        setup.twin[] = ColumnSetup{T, RealT, TW}(
            setup.n, setup.p, setup.order, Matrix{T}(Quad._onHost(setup.U)),
            Matrix{T}(Quad._onHost(setup.QE)), setup.TE, setup.TEw, setup.φ,
            Quad._onHost(setup.leverage), setup.columns, nothing, setup.rung,
            setup.base,
            setup.sets, setup.parts)
    end
    return setup.twin[]::ColumnSetup{T, RealT, TW}
end

# What a caller keeps from point to point: the package's held bases (of the
# groups as one, by the group's number, as a `SolveSetup` keeps them), the
# equalities that they were made beside, the factor made of the basis's
# columns, and the last point, whose raised rows the next starts from.
# `made`, `served`: how often the factor was made and how often it served as
# it was. `keys`, `parts`: for groups in sets that share no row, the sets
# and what is held of each.
mutable struct Held
    const bases::Dict{Int, Quad._HeldBasis}
    beside::Any
    setup::Union{Nothing, ColumnSetup}
    point::Any
    made::Int
    served::Int
    keys::Any
    parts::Vector{Held}
end
Held() = Held(Dict{Int, Quad._HeldBasis}(), nothing, nothing, nothing, 0, 0,
              nothing, Held[])

# The small system I + Ŝ of a point, Ŝ = T̂₂₂WT̂₂₂ᴴ with T̂ = T_D T_E and its
# block of the columns that are not the `p` equalities': the factors and W
# in the wide type, the factorization of fl(I + Ŝ) in the working precision
# (Cholesky's where it is positive definite, else LU), and I + Ŝ's LU
# factorization in the wide type, formed only where the iterations do not
# settle. `steps`, `widened`: the steps of refinement and of GMRES taken,
# and the solves taken in the wide type.
mutable struct SmallSystem{T<:Number, TW<:Number}
    const p::Int
    const TD::Matrix{T}
    const TDw::Matrix{TW}
    const TEw::Matrix{TW}
    const TD22w::Matrix{TW}
    const TE22w::Matrix{TW}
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
# factorization, in the wide type; nothing where no row is raised). `form`:
# the form on the basis that the core was taken from (the count's
# certificate reads its coefficients). `pointwise`: nothing, or for a
# quadratic with couplings the factorization of its pointwise part, in
# whose basis the setup, d and the solves are (`pointwiseAt`). `done`: what
# it took. d and d̂ are over the rows, where the setup's arrays are.
struct PointFactor{T<:Number, RealT<:Real, TW<:Number}
    setup::ColumnSetup{T, RealT, TW}
    d::AbstractVector{RealT}
    d̂::AbstractVector{RealT}
    raised::Vector{Int}
    small::SmallSystem{T, TW}
    f::Vector{TW}
    correction::Union{Nothing, NamedTuple}
    form::Any
    pointwise::Any
    done::NamedTuple
end

# A point solved densely on the equalities' subspace, in the wide type: an
# orthonormal basis N of the subspace's directions (nothing without
# equalities: every direction), a point of the subspace (`origin`), NᴴAN
# with its LU factorization, and q's own right-hand side on N.
struct ReducedPoint{T<:Number, TW<:Number}
    n::Int
    N::Union{Nothing, Matrix{TW}}
    origin::Union{Nothing, Vector{TW}}
    A::Matrix{TW}
    F::Factorization
    force::Vector{TW}
    bound::Matrix{Float64}
    done::NamedTuple
end

# A point of a quadratic with rule parts, 𝒫 = D + Ξ + R the pointwise and
# rule parts: the package's setup of the quadratic without its factor
# groups (`bare`, with the method and the workspace of its solves), kept
# for every right-hand side; the columns' factor [F′ U′] = Q_E T_E, as the
# other points have it; Y = 𝒫⁻¹Q_E and N = Q_EᴴY; the core W and the force
# f; the small system of the columns' forces with its LU factorization, in
# the wide type; and x₀, the package's solve of the bare quadratic's own
# right-hand side. `count`: the package's count for 𝒫 (nothing where it has
# none); `lengths`: the lengths of Y's columns; `bound`: what a solve may
# cancel before it takes a round by itself.
struct RulePoint{T<:Number, RealT<:Real, TW<:Number}
    bare::Quadratic
    package::Any
    method::Any
    workspace::Any
    setup::ColumnSetup{T, RealT, TW}
    Qt::Matrix{T}
    Y::Matrix{T}
    lengths::Vector{Float64}
    N::Matrix{TW}
    W::Matrix{TW}
    f::Vector{TW}
    F::Factorization
    x₀::Vector{T}
    count::Union{Nothing, Int}
    bound::Float64
    done::NamedTuple
end

# A point with the wall's span eliminated: the point of the quadratic held
# to the span's complement (`held`, the span's columns its equalities), the
# package's span, and the span's part of A⁻¹ = B⁺ + VΘ⁻¹Vᴴ with the span's
# coefficients at the quadratic's own right-hand side (`stationary`; with
# rule parts they are read at each solve, `ruleWallSolve`).
struct WallPoint
    inner::Union{PointFactor, ReducedPoint, RulePoint}
    held::Quadratic
    span::Any
    V::Matrix
    θ::Vector
    stationary::Vector
    done::NamedTuple
end

# A quadratic whose blocks fall into sets that nothing joins
# (`components`), as the points of its parts: each part's blocks and rows,
# its quadratic (`retract`, the one that is solved) and that quadratic's
# point.
struct SplitPoint
    n::Int
    parts::Vector{NamedTuple}
    done::NamedTuple
end

# A point made on the host for a quadratic whose arrays are on a device:
# the point, the quadratic brought to the host (the package's `_movedTo`),
# and an array of the device, where the solutions go back. The factored
# form's point is made on the device; the others' work in the wide type is
# the host's (a wall's span, rule parts, the dense solve), and they are
# made there whole.
struct OnHost
    point::Any
    quadratic::Quadratic
    like::AbstractArray
    done::NamedTuple
end

# =============================================================================
# The solve
# =============================================================================

# The solve of q: (; x, status, negativeCount, done). `status`: :solved;
# :converged or :notConcave where the count is certified
# (`count = :certified`); or :unsupported (x nothing; `done.declined` says
# why: :rules for a wall's span with rule parts and for what the package's
# direct method refuses of them, :unsupported for no positive entry of the
# diagonal beyond the dense solve's size, :singular). `negativeCount`: the
# count of A's negative eigenvalues (on the equalities' subspace) by the
# small systems' inertias; nothing without `count`, for
# `count = :certified` where the certificate does not hold, and with a rule
# that gives products alone (the package counts nothing there).
#   held: what the caller keeps from point to point (`Held`); nothing for a
#     basis and a factor made of all the columns at this call.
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
#   byEntries: W and f summed over the entries that are not zero
#     (`coreByEntries`); false for the whole products in the wide type
#     (`wideCore`), which on a complex field are generic products of
#     double words (1665 ms of a solve of 2329 at 303 columns, where the
#     entries take 34).
#   dense: whether the dense solve in the wide type takes the quadratics
#     that it suits (`pointOf`); false for the factored form always.
#   apart: whether groups in sets that share no row have a basis each
#     (`columnSets`); false for one basis of all the columns on every row.
#   diagnose: whether N's and K's condition numbers are taken, for the
#     record (two small eigenvalue problems a point).
function mergedSolve(q::Quadratic{T}; held::Union{Nothing, Held} = nothing,
                     wall::Union{Nothing, AbstractVecOrMat} = nothing,
                     amplification::Real = 16, rounds::Integer = 0,
                     residual::Symbol = :factored, passes::Integer = 1,
                     count::Union{Bool, Symbol} = true,
                     byEntries::Bool = true, dense::Bool = true,
                     apart::Bool = true,
                     diagnose::Bool = false)::NamedTuple where {T}
    point = pointOf(q; held, wall, amplification, passes, byEntries, dense,
                    apart, diagnose)
    point isa Symbol &&
        return (; x = nothing, status = :unsupported, negativeCount = nothing,
                done = (; declined = point))
    q = working(q)
    x, taken = solveAt(point, q; rounds, residual)
    counted, status = nothing, :solved
    if count === :certified
        counted, τ = certifiedCount(point, q)
        status = counted === nothing ? :uncertified :
                 counted == 0 ? :converged : :notConcave
        taken = merge(taken, (; τ))
    elseif count === true
        counted = negativeCount(point)
    end
    all(isfinite, x) ||
        return (; x = nothing, status = :unsupported, negativeCount = nothing,
                done = (; declined = :singular))
    return (; x, status, negativeCount = counted,
            done = merge(point.done, taken))
end

# The subspaces up to which a quadratic with as many stored columns as free
# rows is solved densely before anything else (`_SMALL`), and up to which
# the dense solve takes one more than half of whose rows would be raised
# (`_DENSE`). A dense solve in the wide type is of the order of the cube of
# the subspace's dimension, in an arithmetic some twenty times the working
# precision's: on seven columns it is 1.6 times `solve(q)` at 12 rows, 12
# times at 32 and 61 times at 64, where the factored form stays at one
# (README, "What it costs"). It is the faster where the columns' basis is
# most of a solve, as many columns as rows on a dozen rows or so (the dual
# solves' slots), and it is the solve where nearly every row is raised.
const _SMALL = 16
const _DENSE = 256

# The point of q: with rule parts, the rule's (`rulePoint`); the dense one
# in the wide type where it suits (a small subspace with as many stored
# columns as rows, or more than half the rows raised) and its matrix is
# well enough conditioned (`reducedPoint`); with a wall, the wall's
# (`wallPoint`); else the form on the package's basis, the factor (held or
# made), the core, and the point at q's diagonal; or why there is none.
function pointOf(q::Quadratic{T}; held::Union{Nothing, Held} = nothing,
                 wall::Union{Nothing, AbstractVecOrMat} = nothing,
                 amplification::Real = 16, passes::Integer = 1,
                 byEntries::Bool = true, dense::Bool = true,
                 apart::Bool = true, diagnose::Bool = false
                 )::Union{Symbol, PointFactor, ReducedPoint, WallPoint,
                          RulePoint, SplitPoint, OnHost} where {T}
    # (On a device: a wall's span on the host, whole.)
    onDevice(q) && wall !== nothing &&
        return onHost(q, pointOf; held, wall, amplification, passes,
                      byEntries, dense, apart, diagnose)
    if apart
        # (Blocks that nothing joins are quadratics of their own, a span
        # beside them each one's own part of it.)
        parts = components(q)
        length(parts) > 1 &&
            return splitPoint(q, parts; held, wall, amplification, passes,
                              byEntries, dense, diagnose)
    end
    q = working(q)
    # (On a device: rule parts on the host, whole.)
    onDevice(q) && q.rules !== nothing &&
        return onHost(q, pointOf; held, amplification, passes, byEntries,
                      dense, apart, diagnose)
    if q.rules !== nothing
        # (With a wall's span, the rule's own span point: `ruleWallPoint`.)
        wall === nothing ||
            return ruleWallPoint(q, wall; amplification, passes, byEntries,
                                 apart)
        return rulePoint(q; held, amplification, passes, byEntries, apart)
    end
    free = freedom(q)
    stored = storedColumns(q)
    if dense && free <= _SMALL && 0 < free <= stored
        point = onDevice(q) ? onHost(q, reducedPoint) : reducedPoint(q)
        point === nothing || return point
    end
    wall === nothing ||
        return wallPoint(q, wall; amplification, passes, byEntries, dense,
                         diagnose)
    form, one = formOf(q, held; apart)
    setup = setupOf(held, form, one; passes)
    setup isa Symbol && return setup
    W, f = coreOf(form, setup, T; byEntries)
    from = held === nothing ? nothing : held.point
    # With couplings the pointwise part is P = D + Ξ = T D_T Tᴴ, and the
    # point is that of D_T with the columns in T's basis.
    pointwise = pointwiseAt(q)
    d = pointwise === nothing ? diagonalOver(q) :
        overRows(q, pointwise.factor.d)
    pointwise === nothing || (setup = inFactorBasis(setup, pointwise))
    point = pointFactor(setup, d, W, f; amplification, from, diagnose, form,
                        pointwise)
    densely() = onDevice(q) ? onHost(q, reducedPoint) : reducedPoint(q)
    if point === :dense
        point = dense && free <= _DENSE ? densely() : nothing
        point === nothing &&
            (point = pointFactor(setup, d, W, f; amplification, from,
                                 diagnose, form, pointwise, most = q.n))
    elseif point === :unsupported && dense && 0 < free <= _DENSE
        # (No entry of the diagonal is positive: nothing to factor about.)
        point = something(densely(), :unsupported)
    end
    point isa PointFactor && held !== nothing && (held.point = point)
    return point
end

# The point of a quadratic on a device made on the host by `make` (and
# what it declines, as it is; nothing where it makes none): the quadratic
# and a wall's span brought over, the caller's held bases with it.
function onHost(q::Quadratic{T}, make; wall = nothing, o...
                )::Union{Nothing, Symbol, OnHost} where {T}
    quadratic = Quad._movedTo(T[], q)
    point = wall === nothing ? make(quadratic; o...) :
            make(quadratic; wall = Quad._onHost(wall), o...)
    point isa Union{Nothing, Symbol} && return point
    return OnHost(point, quadratic, arraysOf(q), point.done)
end
function solveAt(point::OnHost, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing; o...)::Tuple
    x, taken = solveAt(point.point, point.quadratic,
                       w === nothing ? nothing : Quad._onHost(w); o...)
    return onRows(point.like, x), taken
end
negativeCount(point::OnHost)::Union{Nothing, Int} = negativeCount(point.point)
certifiedCount(point::OnHost, q::Quadratic)::Tuple =
    certifiedCount(point.point, point.quadratic)

# The sets of q's blocks that nothing joins: a factor group or an equality
# joins the blocks of its support, a coupling its two blocks, a rule term
# its fields. Blocks that nothing touches (a diagonal alone) are one set,
# the last. A is these sets' own matrices side by side, so a solve, a count
# and a span's elimination are each set's own.
function components(q::Quadratic)::Vector{Vector{Int}}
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
# span beside them is each part's own (`spanWithin`): A⁻¹ = B⁺ + VΘ⁻¹Vᴴ
# holds for any span, and that of the columns' rows in each part has the
# columns' own span in it, so what the caller named is eliminated, at each
# part's cost and with nothing over all the rows. Or why a part has no
# point.
function splitPoint(q::Quadratic, parts::Vector{Vector{Int}};
                    held::Union{Nothing, Held} = nothing,
                    wall::Union{Nothing, AbstractVecOrMat} = nothing, o...
                    )::Union{Symbol, SplitPoint}
    keys = (:components, parts)
    if held !== nothing && held.keys != keys
        forget!(held, keys)
        held.parts = [Held() for _ in parts]
    end
    before = held === nothing ? 0 : sum(part -> part.made, held.parts)
    columns = wall === nothing ? nothing :
              Matrix(reshape(wall, size(wall, 1), :))
    made = NamedTuple[]
    for (c, blocks) in enumerate(parts)
        rows = reduce(vcat, [q.layout.offsets[b] .+ (1:q.layout.sizes[b])
                             for b in blocks])
        quadratic = Quad.retract(q, blocks)
        point = pointOf(quadratic; o...,
                        held = held === nothing ? nothing : held.parts[c],
                        wall = columns === nothing ? nothing :
                               spanWithin(columns, rows, quadratic))
        point isa Symbol && return point
        push!(made, (; blocks, rows, quadratic = working(quadratic), point))
    end
    if held !== nothing
        sum(part -> part.made, held.parts) > before ? (held.made += 1) :
                                                      (held.served += 1)
    end
    dones = [part.point.done for part in made]
    most(key, none) = maximum(get(done, key, none) for done in dones)
    total(key) = sum(get(done, key, 0) for done in dones)
    return SplitPoint(q.n, made,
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
function spanWithin(columns::Matrix, rows::Vector{Int}, quadratic::Quadratic
                    )::Union{Nothing, Matrix}
    q = working(quadratic)
    T = eltype(q)
    least = sqrt(eps(real(T)))
    lengths(X::Matrix)::Vector = [norm(view(X, :, j)) for j in axes(X, 2)]
    keep = findall(norm.(eachcol(view(columns, rows, :))) .>
                   least .* lengths(columns))
    isempty(keep) && return nothing
    Z = Matrix{T}(columns[rows, keep])
    projector = Quad._equalityProjector(q)
    if projector !== nothing
        given = lengths(Z)
        Quad._ontoEqualities!(Z, projector, false)
        Z = Z[:, findall(lengths(Z) .> least .* given)]
    end
    basis = Quad._orthonormalColumns(Z)
    basis === nothing && return nothing
    most = min(size(basis, 2), freedom(q) - 1)
    return most > 0 ? Matrix(basis[:, 1:most]) : nothing
end

# x of a quadratic in parts: each part's own, on its rows; what the solves
# took, the least of the rounds kept and the most of the rest.
function solveAt(point::SplitPoint, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0, residual::Symbol = :factored)::Tuple
    solved = map(point.parts) do part
        there = w === nothing ? nothing : Quad._indexSet(w, part.rows)
        solveAt(part.point, part.quadratic,
                w === nothing ? nothing :
                w isa AbstractVector ? w[there] : w[there, :];
                rounds, residual)
    end
    one = first(first(solved))
    x = fill!(w isa AbstractMatrix ?
              similar(one, eltype(one), point.n, size(w, 2)) :
              similar(one, eltype(one), point.n), 0)
    for (part, (y, _)) in zip(point.parts, solved)
        there = Quad._indexSet(x, part.rows)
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
# a part has none); certified where every part's is.
function negativeCount(point::SplitPoint)::Union{Nothing, Int}
    counts = [negativeCount(part.point) for part in point.parts]
    return any(isnothing, counts) ? nothing : sum(counts)
end
function certifiedCount(point::SplitPoint, q::Quadratic)::Tuple
    found = [certifiedCount(part.point, part.quadratic)
             for part in point.parts]
    τ = maximum(last, found)
    return any(isnothing, first.(found)) ? nothing : sum(first.(found)), τ
end

# The dimension of q's equalities' subspace, and the number of its stored
# columns that are not equalities'.
freedom(q::Quadratic)::Int =
    q.n - sum(g -> g.hard ? size(g.U, 2) : 0, something(q.lowRank, ());
              init = 0)
storedColumns(q::Quadratic)::Int =
    sum(g -> g.hard ? 0 : size(g.U, 2), something(q.lowRank, ()); init = 0)

# q's diagonal on the host (zeros where it has none), and where q's arrays
# are; a real vector over q's rows as a point takes it (a host Vector of
# its own on the host, the device's array where it has the real type).
diagonalOf(q::Quadratic{T}) where {T} =
    q.D === nothing ? zeros(real(T), q.n) : Vector{real(T)}(Array(q.D.diag))
diagonalOver(q::Quadratic{T}) where {T} =
    !onDevice(q) ? diagonalOf(q) :
    q.D === nothing ? fill!(similar(arraysOf(q), real(T), q.n), 0) :
    overRows(q, q.D.diag)
function overRows(q::Quadratic{T}, v::AbstractVector
                  )::AbstractVector where {T}
    onDevice(q) || return Vector{real(T)}(Array(v))
    there = onRows(arraysOf(q), v)
    return eltype(there) === real(T) ? there : real(T).(there)
end

# The quadratic that is solved: a mixed one's realification, the real
# quadratic of the same form on its rows (`_realification`, as the
# package's solvers take it), and any other itself.
working(q::Quadratic)::Quadratic = Quad.isMixed(q) ? Quad._realification(q) : q

# q's own right-hand side for its pointwise part: b with the centres of the
# diagonal's parts, b + Σ_t D_t o_t, summed in the wide type and rounded
# once. (The groups' offsets go by the force f, in the wide type.)
function ownSide(q::Quadratic{T})::AbstractVector{T} where {T}
    TW = CS.wideType(T)
    # (On a device without centres: b as it is, where it is.)
    if onDevice(q) && q.offsets === nothing
        return q.b === nothing ? fill!(similar(arraysOf(q), T, q.n), 0) :
               eltype(q.b) === T ? q.b : T.(q.b)
    end
    h = q.b === nothing ? zeros(TW, q.n) : TW.(Array(q.b))
    if q.offsets !== nothing
        for part in q.offsets
            h .+= TW.(Array(part.d)) .* TW.(Array(part.o))
        end
    end
    return onRows(arraysOf(q), T.(h))
end

# The pointwise part of a quadratic with couplings, P = D + Ξ = T D_T Tᴴ, by
# the package's factorization (`_factorPointwise`: the pairs diagonalized in
# closed form, T unitary on them; larger components by its sparse
# factorization), or nothing without couplings. In T's basis the quadratic
# is D_T with the columns T⁻¹U: `toFactor` is T⁻¹ on rows and `fromFactor`
# T⁻ᴴ, the package's `_transform`.
pointwiseAt(q::Quadratic)::Union{Nothing, NamedTuple} =
    q.couplings === nothing ? nothing :
    (; factor = Quad._factorPointwise(q, 0, Quad.PointwiseFactorization()),
     structure = q.pointwise)
toFactor(pointwise, X::AbstractVecOrMat)::AbstractVecOrMat =
    pointwise === nothing ? X :
    inKind(X, Quad._transform(pointwise.factor, pointwise.structure, X,
                              :inverse))
fromFactor(pointwise, X::AbstractVecOrMat)::AbstractVecOrMat =
    pointwise === nothing ? X :
    inKind(X, Quad._transform(pointwise.factor, pointwise.structure, X,
                              :inverseAdjoint))
# (A host array as an Array, as the records were made; a device's as it is.)
inKind(X::AbstractArray, Y::AbstractArray)::AbstractArray =
    onDevice(X) ? Y : Array(Y)

# A setup in the basis of a point's pointwise factorization: Q̃_E = T⁻¹Q_E
# and Ũ = T⁻¹[F′ U′] over the rows, with T_E as it is (Q̃_E T_E = Ũ still).
# On pairs T is unitary and Q̃_E is as orthonormal as Q_E.
function inFactorBasis(setup::ColumnSetup{T, RealT, TW}, pointwise::NamedTuple
                       )::ColumnSetup{T, RealT, TW} where {T, RealT, TW}
    inT(X) = onDevice(X) ? X : Matrix{T}(X)
    QE = inT(toFactor(pointwise, setup.QE))
    U = inT(toFactor(pointwise, setup.U))
    return ColumnSetup{T, RealT, TW}(
        setup.n, setup.p, setup.order, U, QE, setup.TE, setup.TEw, setup.φ,
        vec(sum(abs2, QE; dims = 2)), setup.columns, setup.given, setup.rung,
        setup, setup.sets, partsWithin(QE, setup.parts))
end

# The parts of columns that still share no row in Q (a pointwise
# factorization joins the rows of the blocks that it couples): those whose
# rows meet are one part, and none is left where all are one.
function partsWithin(Q::AbstractMatrix,
                     parts::Vector{Tuple{Vector{Int}, Vector{Int}}}
                     )::Vector{Tuple{Vector{Int}, Vector{Int}}}
    isempty(parts) && return parts
    link = collect(eachindex(parts))
    root(c::Int)::Int = (while link[c] != c; c = link[c]; end; c)
    owner = zeros(Int, size(Q, 1))
    rows = Vector{Int}[]
    for (c, (_, columns)) in enumerate(parts)
        touched = Quad._onHost(vec(any(
            !iszero, Q[:, Quad._indexSet(Q, columns)]; dims = 2)))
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

# q's groups on the package's basis (`reducedForm`). Groups that a block
# joins are one group, beside their equalities as one, their basis made of
# all their columns or kept up from the caller's held one; with the
# quadratic of the one group. Where the groups fall into sets that share no
# row (`columnSets`) each set has its form on its own rows, and the form is
# the sets' (`sets`), with the blocks of R̃ and C that the count's
# certificate reads. A held basis is for the equalities that it was made
# beside: with others, the caller's bases are dropped. `apart` = false: all
# the groups as one, on every row.
function formOf(q::Quadratic{T}, held::Union{Nothing, Held} = nothing;
                apart::Bool = true
                )::Tuple{NamedTuple, Quadratic{T}} where {T}
    storedColumns(q) == 0 && return bareForm(q), q
    sets = apart ? columnSets(q) : [collect(eachindex(q.lowRank))]
    if length(sets) == 1
        held === nothing || held.keys === nothing || forget!(held, nothing)
        one = asOneGroup(q)
        return oneForm(one, held), one
    end
    if held !== nothing && held.keys != sets
        forget!(held, sets)
        held.parts = [Held() for _ in sets]
    end
    made = map(enumerate(sets)) do (c, set)
        one, rows = setQuadratic(q, set)
        (; form = oneForm(one, held === nothing ? nothing : held.parts[c]),
         one, rows)
    end
    TW = CS.wideType(T)
    R̃ = blocks(TW, [s.form.R̃ for s in made])
    C = blocks(T, [s.form.C for s in made])
    return (; sets = made, R̃, C), q
end

# The form of one group beside its equalities (`one`, as `asOneGroup` or
# `setQuadratic` makes it), on the package's basis, held or made.
function oneForm(one::Quadratic, held::Union{Nothing, Held})::NamedTuple
    if held !== nothing
        at = findfirst(g -> g.hard, one.lowRank)
        hard = at === nothing ? nothing :
               (Array(one.lowRank[at].U), Array(one.lowRank[at].β))
        if !isequal(hard, held.beside)
            empty!(held.bases)
            held.beside, held.setup, held.point = hard, nothing, nothing
        end
    end
    storedColumns(one) == 0 && return bareForm(one)
    return CS.reducedForm(one, 1, held === nothing ? nothing : held.bases;
                          host = !onDevice(one))
end

# What a caller holds, dropped for other sets of groups (`keys`).
function forget!(held::Held, keys)::Nothing
    empty!(held.bases)
    held.beside, held.setup, held.point = nothing, nothing, nothing
    held.keys, held.parts = keys, Held[]
    return nothing
end

# The matrices as the diagonal blocks of one, in the element type S.
function blocks(::Type{S}, parts::Vector)::Matrix{S} where {S}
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
# the offsets and the cores block by block (U, β, C).
function stackedGroups(q::Quadratic{T}, of::Vector, total::Int, at::Function
                       )::Tuple where {T}
    like = arraysOf(q)
    r = sum(g -> size(g.U, 2), of; init = 0)
    U = fill!(similar(like, T, total, r), 0)
    C, β = zeros(T, r, r), zeros(T, r)
    last = 0
    for g in of
        columns = last+1:last+size(g.U, 2)
        U[Quad._indexSet(U, at(g)), columns] = g.U
        C[columns, columns] .= Quad._onHost(g.C)
        β[columns] .= Quad._onHost(g.β)
        last += size(g.U, 2)
    end
    return U, onRows(like, β), onRows(like, C)
end

# The sets of q's groups (their numbers) that share no row: groups that a
# block joins are in one set, equalities with the groups that they meet. A
# basis of all the columns over all the rows costs the rows times the
# square of all the columns; the sets' own cost each its rows times the
# square of its columns, which is what the package's solve pays, each
# group's basis on its support.
function columnSets(q::Quadratic)::Vector{Vector{Int}}
    groups = q.lowRank
    link = collect(eachindex(groups))
    root(g::Int)::Int = (while link[g] != g; g = link[g]; end; g)
    first = Dict{Int, Int}()
    every = 1:length(q.layout.sizes)
    for (g, group) in enumerate(groups), block in something(group.support, every)
        a, b = root(g), root(get!(first, block, g))
        a == b || (link[max(a, b)] = min(a, b))
    end
    return [[g for g in eachindex(groups) if root(g) == r]
            for r in unique(root.(eachindex(groups)))]
end

# The groups of one set as one group, and its equalities as one after it,
# on the set's rows as one block (as `asOneGroup` has all the groups on
# every row); with those rows.
function setQuadratic(q::Quadratic{T}, set::Vector{Int}
                      )::Tuple{Quadratic{T}, Vector{Int}} where {T}
    groups = [q.lowRank[g] for g in set]
    rowsOf(g)::Vector{Int} =
        Quad._supportRows(collect(1:q.n), q.layout, g.support)
    rows = sort!(unique!(reduce(vcat, rowsOf.(groups))))
    at = zeros(Int, q.n)
    at[rows] .= eachindex(rows)
    stacked(of)::Tuple =
        stackedGroups(q, of, length(rows), g -> at[rowsOf(g)])
    lowRank = LowRank{T}[]
    any(g -> !g.hard, groups) &&
        push!(lowRank, LowRank{T}(stacked([g for g in groups if !g.hard])...))
    if any(g -> g.hard, groups)
        F, φ, _ = stacked([g for g in groups if g.hard])
        push!(lowRank, Quad.Equalities(F, φ))
    end
    within(v::AbstractVector) = v[Quad._indexSet(v, rows)]
    return Quadratic{T}(length(rows);
                        b = q.b === nothing ? nothing : within(q.b),
                        D = within(diagonalOver(q)), lowRank,
                        completeSquares = false), rows
end

# The form of a quadratic without a column that is not an equality's: no
# columns and no core, beside its equalities' columns as stored (none: a
# pointwise part alone), in the shape of `reducedForm`'s.
function bareForm(q::Quadratic{T})::NamedTuple where {T}
    TW = CS.wideType(T)
    n = q.n
    hard = [g for g in something(q.lowRank, ()) if g.hard]
    p = sum(g -> size(g.U, 2), hard; init = 0)
    F, φ, _ = stackedGroups(
        q, hard, n, g -> Quad._supportRows(collect(1:n), q.layout, g.support))
    return (; U′ = similar(F, T, n, 0), R̃ = zeros(TW, 0, 0),
            β̃ = zeros(TW, 0), C = zeros(T, 0, 0), rows = collect(1:n),
            left = falses(0), rounding = 0, basis = nothing,
            columns = nothing, gram = Matrix(Quad._onHost(times(F', F))),
            full = nothing, fullColumns = () -> nothing,
            F = p == 0 ? nothing : F, φ = Vector{T}(Quad._onHost(φ)))
end

# The factor for a form: the caller's held one where it is of the same
# columns, else made (and held); or why there is none. The same columns:
# the package's own array of the held basis's unit columns, or, where the
# package folds nothing, stored columns that differ in no bit
# (`_changedColumns`), unless the package brought them to one by powers of
# two first (`_evenColumns`, which reads the cores too).
function setupOf(held::Union{Nothing, Held}, form::NamedTuple,
                 one::Quadratic{T}; passes::Integer = 1
                 )::Union{Symbol, ColumnSetup} where {T}
    hasproperty(form, :sets) && return setsSetup(held, form, one.n, T; passes)
    size(form.U′, 2) == 0 && return columnSetup(form, one.n, T; passes)
    U = first(one.lowRank).U
    plain = form.columns === nothing && eltype(U) === T &&
            (U isa Matrix || onDevice(U)) && Quad._evenColumns(one) === one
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
    setup isa Symbol ||
        held === nothing || (held.setup = setup; held.made += 1)
    return setup
end

# The factor for the form of groups in sets that share no row: each set's
# own, held with the set or made, placed on its rows, the equalities'
# columns of all the sets first. Q_E's columns of different sets share no
# row, T_E is each set's on its columns, and the whole is the factor of all
# the columns as `columnSetup` would make it, at the sets' cost. The
# caller's holds it while every set's own serves.
function setsSetup(held::Union{Nothing, Held}, form::NamedTuple, n::Int,
                   ::Type{T}; passes::Integer = 1
                   )::Union{Symbol, ColumnSetup} where {T}
    TW, RealT = CS.wideType(T), real(T)
    made = NamedTuple[]
    for (c, set) in enumerate(form.sets)
        own = held === nothing ? nothing : held.parts[c]
        if own !== nothing && size(set.form.U′, 2) == 0
            # (A set of equalities alone: its factor held while they stay,
            # `oneForm`.)
            if own.setup === nothing
                own.setup = columnSetup(set.form, set.one.n, T; passes)
                own.made += 1
            else
                own.served += 1
            end
            setup = own.setup
        else
            setup = setupOf(own, set.form, set.one; passes)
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
        there = (Quad._indexSet(QE, rows), Quad._indexSet(QE, columns))
        QE[there...] = setup.QE
        U[there...] = setup.U
        TE[columns, columns] .= setup.TE
        TEw[columns, columns] .= setup.TEw
        φ[hard .+ (1:own)] .= setup.φ
        setEntries!(leverage, rows, setup.leverage)
        append!(order, (soft - p) .+ setup.order)
        push!(placed, (; setup, rows, columns))
        hard, soft = hard + own, soft + more
    end
    rungs = unique(set.setup.rung for set in made)
    setup = ColumnSetup{T, RealT, TW}(
        n, p, order, U, QE, TE, TEw, φ, leverage, nothing, nothing,
        length(rungs) == 1 ? only(rungs) : :mixed, nothing, placed,
        [(set.rows, set.columns) for set in placed])
    held === nothing || (held.setup = setup; held.made += 1)
    return setup
end

# The factor of a form's unit columns, the equalities' first:
# Q_E = [F′ U′]T_E⁻¹ with the basis's own order and factor (`basisFactor`),
# by one triangular solve over the rows (`rightSolve`); with `passes` = 2, a
# Gram matrix of Q_E and its Cholesky factor after it. Where the basis has
# no factor: without equalities, Cholesky QR twice of the columns as they
# stand, or Householder's reflections; with them, none (:equalities).
function columnSetup(form::NamedTuple, n::Int, ::Type{T};
                     passes::Integer = 1, given = nothing
                     )::Union{Symbol, ColumnSetup} where {T}
    TW = CS.wideType(T)
    m = size(form.U′, 2)
    p = form.F === nothing ? 0 : size(form.F, 2)
    # (No column at all: a pointwise part alone.)
    p + m == 0 && return ColumnSetup{T, real(T), TW}(
        n, 0, Int[], similar(form.U′, T, n, 0), similar(form.U′, T, n, 0),
        zeros(T, 0, 0), zeros(TW, 0, 0), zeros(TW, 0),
        fill!(similar(form.U′, real(T), n), 0), nothing, given, :basis,
        nothing, nothing, _NO_PARTS)
    found = basisFactor(form, T)
    if found === nothing
        p == 0 || return :equalities
        order, φ = collect(1:m), zeros(TW, 0)
        U = onAllRows(form.U′, form.rows, n)
        made = CS.cholQR(U, 2)
        QE, TE = made === nothing ? CS.householderQR(U) : made
        rung = made === nothing ? :householder : :cholQR2
        size(TE, 1) == size(TE, 2) ||
            error("the basis has more columns than rows")
    else
        columns, TE, order, φ = found
        U = onAllRows(columns, form.rows, n)
        QE, rung = CS.rightSolve(U, TE), :basis
        for _ in 2:passes
            F = cholesky(Hermitian(Quad._onHost(times(QE', QE)));
                         check = false)
            issuccess(F) && all(isfinite, F.U) || break
            QE, TE = CS.rightSolve(QE, Matrix(F.U)), F.U * TE
        end
    end
    return ColumnSetup{T, real(T), TW}(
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
function basisFactor(form::NamedTuple, ::Type{T}
                     )::Union{Nothing, Tuple} where {T}
    TW = CS.wideType(T)
    m, r = size(form.U′, 2), size(form.C, 1)
    p = form.F === nothing ? 0 : size(form.F, 2)
    if form.full !== nothing
        full = form.full
        order, L = full.order, full.L
        hard = full.own .> r
        (length(order) == p + m && count(hard) == p &&
         all(hard[order[1:p]])) || return nothing
        scales = Quad._unitScales(full)
        norms = Quad._gramNorms(full.gram) .* scales
        stacked = p == 0 ? form.U′ : form.fullColumns()
        mine = findall(!, hard)
        soft = [findfirst(==(a), mine) for a in order[p+1:end]]
        φ = TW.(scales[order[1:p]]) .* TW.(full.β[order[1:p]])
    else
        keep = [j for j in 1:r if !iszero(form.gram[j, j])]
        index = [r+1:r+p; keep]
        G = form.gram[index, index]
        lengths = Quad._gramNorms(G)
        all(>(0), lengths) || return nothing
        own = G[p+1:end, p+1:end]
        stiffest = isempty(keep) ? Int[] :
                   sortperm(Quad._stiffnesses(
                       Quad._columnWeights(own, form.C[keep, keep]), own);
                            rev = true)
        taken = Quad._takeApart(G, lengths, Int[], zeros(T, 0, 0),
                                [1:p; p .+ stiffest])
        order, L = taken.order, taken.L
        (isempty(taken.folded) && length(order) == p + m &&
         all(<=(p), order[1:p])) || return nothing
        scales = inv.(2 .* Quad._columnScales(G))
        norms = lengths .* scales
        stacked = p == 0 ? form.U′ :
                  hcat(byColumns(form.F, scales[1:p]), form.U′)
        soft = order[p+1:end] .- p
        φ = TW.(scales[order[1:p]]) .* TW.(form.φ[order[1:p]])
    end
    (size(L) == (p + m, p + m) && all(isfinite, L)) || return nothing
    inOrder = stacked isa Array ? stacked[:, order] :
              stacked[:, Quad._indexSet(stacked, order)]
    return inOrder, Matrix(L') .* transpose(norms[order]), soft, φ
end

# W = R̃CR̃ᴴ and f = R̃Cβ̃ in the wide type, in the setup's order: summed
# over the entries of R̃ and C that are not zero (`coreByEntries`), or with
# `byEntries` false by whole products there (`wideCore`).
function coreOf(form::NamedTuple, setup::ColumnSetup, ::Type{T};
                byEntries::Bool = true)::Tuple where {T}
    TW = CS.wideType(T)
    isempty(setup.order) && return zeros(TW, 0, 0), zeros(TW, 0)
    if hasproperty(form, :sets)
        # (Each set's core on its own columns: W is their blocks.)
        cores = [coreOf(set.form, setup.sets[c].setup, T; byEntries)
                 for (c, set) in enumerate(form.sets)]
        return blocks(TW, first.(cores)), reduce(vcat, last.(cores))
    end
    W, f = byEntries ? coreByEntries(form, T) : CS.wideCore(form, T)
    o = setup.order
    return W[o, o], f[o]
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
# setup's columns (`coreOf`); or :unsupported (no positive entry in the
# diagonal), or :dense (more than `most` rows would be raised: half of
# them unless the caller says otherwise).
# `amplification`: the bound τ; `sweeps`: the most times rows are raised and
# the factor made again; `from`: the point before it on the same setup,
# whose raised rows start raised here where they still are far above their
# entries. The diagonal and what is made of it stay over the rows, where the
# setup's arrays are: each step of the guard is a pass or a sum there, and
# only the rows that it reads or raises come to the host.
function pointFactor(setup::ColumnSetup{T, RealT, TW},
                     d::AbstractVector{RealT}, W::Matrix{TW}, f::Vector{TW};
                     amplification::Real = 16, sweeps::Integer = 3,
                     from = nothing, diagnose::Bool = false, form = nothing,
                     pointwise = nothing, most::Integer = length(d) ÷ 2
                     )::Union{Symbol, PointFactor} where {T, RealT, TW}
    d = onRows(setup.QE, d)
    any(>(0), d) || return :unsupported
    # An entry that is not positive starts at the largest, and so does one
    # that is not told from zero before anything is factored (`drowning`):
    # the sweeps raise it further where the columns hold its row by more.
    largest = maximum(d)
    d̂ = ifelse.(d .<= 0, largest, d)
    setEntries!(d̂, drowning(setup, d), largest)
    if from isa PointFactor && (from.setup === setup ||
                                (setup.base !== nothing &&
                                 from.setup.base === setup.base))
        rows = from.raised
        own, before = entries(d, rows), entries(from.d̂, rows)
        still = [own[a] <= 0 || before[a] > 4 * own[a]
                 for a in eachindex(rows)]
        setEntries!(d̂, rows[still], before[still])
    end
    grams, swept, κN, rung = 0, 0, RealT(NaN), :held
    small, ρ = nothing, RealT[]
    while true
        TD, κN, rung = pointGram(setup, d̂; diagnose)
        grams += 1
        small = smallSystem(TD, setup, W)
        H, soft = heldAgainst(small)
        ρ, read, left = amplified(setup, small, soft, d̂, H)
        lost = unread(setup, read, left)
        ((!any(lost) && all(<=(amplification), abs.(ρ))) || swept == sweeps) &&
            break
        d̂ = sweptRaise(setup, small, soft, d̂, ρ, read, left, lost;
                       amplification, final = swept == sweeps - 1)
        count(d̂ .!= d) > most && return :dense
        swept += 1
    end
    raised = hostIndices(d̂ .!= d)
    length(raised) > most && return :dense
    correction = isempty(raised) ? nothing :
                 raisedCorrection(setup, d, d̂, raised, small)
    done = (; grams, sweeps = swept, raised = length(raised),
            left = isempty(ρ) ? one(RealT) : maximum(abs, ρ), κN,
            κK = correction === nothing || !diagnose ? one(RealT) :
                 RealT(cond(RealT.(real.(correction.K)))),
            factor = rung, setup = setup.rung)
    return PointFactor{T, RealT, TW}(setup, d, d̂, raised, small, f,
                                     correction, form, pointwise, done)
end

# x for q's own right-hand side, b with the force of the groups' offsets
# and the equalities' own, at the point; or A⁻¹w on the equalities'
# directions for a column w, or the columns of a matrix. With `rounds`, the
# rounds of experimental/columnFactor (`refinedRounds`, column by column):
# on the errors of the form on the basis, in factored form
# (`factoredErrors`), and then as many on those of the quadratic as stored
# (`storedErrors`); or, `residual = :given` and no equalities, on the stored
# quadratic's multiplied out and rounded by the package (`packageErrors`).
# Returns x and (; rounds, stored, estimate, cancellation, steps, widened):
# the rounds kept of each kind (the fewest of the columns), their estimate
# of x's error (Inf without rounds), max|rhsᵢ/d̂ᵢ| / max|xᵢ|, what the sum
# that forms x cancels, and the small system's steps and solves in the wide
# type so far.
function solveAt(point::PointFactor{T, RealT, TW}, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0, residual::Symbol = :factored
                 )::Tuple where {T, RealT, TW}
    q = working(q)
    own = w === nothing
    (; pointwise, setup) = point
    given = own ? ownSide(q) :
            onDevice(setup.QE) ? onRows(setup.QE, eltype(w) === T ? w : T.(w)) :
            Array{T}(w)
    # (In the basis of the pointwise factorization where there is one: the
    # right-hand sides brought in by T⁻¹, the solutions out by T⁻ᴴ.)
    b = toFactor(pointwise, given)
    x = applyInverse(point, b, own ? point.f : nothing,
                     own ? point.setup.φ : nothing)
    largest = maximum(abs, x)
    cancellation = iszero(largest) ? zero(RealT) :
                   maximum(abs, b ./ point.d̂) / largest
    kept, stored, estimate = 0, 0, Inf
    if rounds > 0 && (!onDevice(setup.QE) ||
                      (pointwise === nothing && residual === :factored))
        # (On a device too: the rounds' products in the wide type are
        # passes over the rows there, `timesWide` and `adjointWide`.)
        x, kept, stored, estimate = roundsAt(point, q, given, b, x, own;
                                             rounds, residual)
    elseif rounds > 0
        # With couplings, and for the errors multiplied out by the package,
        # the rounds are the host's (the package's own refinement brings a
        # device's quadratic there too): the point's twin on the host, the
        # solution refined there and brought back.
        there = hostPoint(point, q)
        refined, kept, stored, estimate = roundsAt(
            there.point, there.quadratic, Quad._onHost(given),
            Quad._onHost(b), Quad._onHost(x), own; rounds, residual)
        x = onRows(setup.QE, refined)
    end
    return fromFactor(pointwise, x),
           (; rounds = kept, stored, estimate, cancellation,
            steps = point.small.steps, widened = point.small.widened)
end

# The rounds of a solve at a point, where its arrays are: x, in the basis of
# the pointwise factorization where there is one, for the right-hand sides
# `given` (b in that basis); with the rounds kept of each kind (the fewest
# of the columns) and their estimate.
function roundsAt(point::PointFactor{T, RealT, TW}, q::Quadratic,
                  given::AbstractVecOrMat{T}, b::AbstractVecOrMat{T},
                  x::AbstractVecOrMat{T}, own::Bool;
                  rounds::Integer, residual::Symbol = :factored
                  )::Tuple where {T, RealT, TW}
    (; pointwise) = point
    multiplied = residual === :given && point.setup.p == 0 &&
                 pointwise === nothing
    kept, stored, estimate = rounds, rounds, 0.0
    through(errors)::AbstractVector = applyInverse(point, errors...)
    held = equalitiesOf(point.setup)
    # (The stored quadratic's errors at the solution on the equalities' set
    # in the wide type: `ontoSet`.)
    function onStored(z::AbstractVector, side::AbstractVector{T}
                      )::AbstractVector
        back = ontoSet(held, TW.(z), own)
        return T.((back .- TW.(z)) .+
                  through(storedErrors(point, q, side, back, own)))
    end
    for j in axes(x, 2)
        rhs = b isa AbstractVector ? b : b[:, j]
        side = given isa AbstractVector ? given : given[:, j]
        y = x isa AbstractVector ? x : x[:, j]
        if multiplied
            y, k, e = CS.refinedRounds(
                z -> applyInverse(point, CS.packageErrors(
                         q, z, own ? nothing : side), nothing, nothing),
                y, CS.unitOf(T), rounds)
            k₂ = 0
        else
            y, k, e = CS.refinedRounds(
                z -> through(factoredErrors(point, rhs, z, own)), y,
                CS.unitOf(T), rounds)
            y, k₂, e₂ = CS.refinedRounds(z -> onStored(z, side), y,
                                         CS.unitOf(T), rounds)
            k₂ > 0 && (e = e₂)
        end
        x isa AbstractVector ? (x = y) : (x[:, j] .= y)
        kept, stored = min(kept, k), min(stored, k₂)
        estimate = max(estimate, e)
    end
    return x, kept, stored, estimate
end

# A point on a device as the same point on the host, with the quadratic
# there (the package's `_movedTo`): the setup's twin, the same small
# system, and the pointwise factorization made again on the host where
# there is one.
function hostPoint(point::PointFactor{T, RealT, TW}, q::Quadratic
                   )::NamedTuple where {T, RealT, TW}
    quadratic = Quad._movedTo(T[], q)
    twin = PointFactor{T, RealT, TW}(
        hostTwin(point.setup), Quad._onHost(point.d), Quad._onHost(point.d̂),
        point.raised, point.small, point.f, point.correction, point.form,
        point.pointwise === nothing ? nothing : pointwiseAt(quadratic),
        point.done)
    return (; point = twin, quadratic)
end

# The count of A's negative eigenvalues at the point (on the equalities'
# subspace): those of I + Ŝ and of the raised rows' K, each by the
# package's inertia in the wide type (`hermitianInertia`); none of I + Ŝ
# where its Cholesky factorization in the working precision went through.
# Not certified (`certifiedCount` is).
function negativeCount(point::PointFactor)::Int
    small = point.small
    count = small.definite ? 0 : Quad.hermitianInertia(wideSystem(small))[2]
    point.correction === nothing && return count
    return count + Quad.hermitianInertia(point.correction.K)[2]
end

# =============================================================================
# The setup's helpers
# =============================================================================

# q with all its factor groups as one, and all its equalities as one after
# it, on every row of one block: the columns stacked (zero outside each
# group's rows), the cores block by block, so that the package's basis is
# one across the groups, beside all the equalities. q itself where it has
# one group on all its rows and no equalities.
function asOneGroup(q::Quadratic{T})::Quadratic{T} where {T}
    groups = q.lowRank
    length(groups) == 1 && length(q.layout.sizes) == 1 &&
        size(only(groups).U, 1) == q.n && q.rules === nothing && return q
    stacked(of)::Tuple = stackedGroups(
        q, of, q.n,
        g -> Quad._supportRows(collect(1:q.n), q.layout, g.support))
    lowRank = LowRank{T}[LowRank{T}(stacked([g for g in groups
                                             if !g.hard])...)]
    if any(g -> g.hard, groups)
        F, φ, _ = stacked([g for g in groups if g.hard])
        push!(lowRank, Quad.Equalities(F, φ))
    end
    return Quadratic{T}(q.n; b = q.b === nothing ? nothing :
                                 onDevice(q) ? q.b : Array(q.b),
                        D = diagonalOver(q), lowRank,
                        completeSquares = false)
end

# =============================================================================
# The point's helpers
# =============================================================================

# N = Q_EᴴD̂⁻¹Q_E, one Gram matrix over the rows, and its Cholesky factor
# T_D (N = T_DᴴT_D), with N's condition number where asked. Where N is not
# positive definite in the working precision the factor is made at the
# point, of D̂^(-1/2)Q_E, by the column factor's rungs (`factorOf`).
function pointGram(setup::ColumnSetup{T, RealT}, d̂::AbstractVector{RealT};
                   diagnose::Bool = false)::Tuple where {T, RealT}
    QE = setup.QE
    roots = sqrt.(d̂)
    if isempty(setup.parts)
        N = Hermitian(weightedGram(QE, d̂, roots))
    else
        # (Columns in parts that share no row: the Gram matrix part by
        # part, each over its own rows.)
        G = zeros(T, size(QE, 2), size(QE, 2))
        for (rows, columns) in setup.parts
            there = Quad._indexSet(QE, rows)
            G[columns, columns] .= weightedGram(
                QE[there, Quad._indexSet(QE, columns)], d̂[there],
                roots[there])
        end
        N = Hermitian(G)
    end
    κN = RealT(NaN)
    if diagnose
        values = eigvals(N)
        κN = values[1] > 0 ? values[end] / values[1] : RealT(Inf)
    end
    F = cholesky(N; check = false)
    issuccess(F) && all(isfinite, F.U) && return Matrix(F.U), κN, :held
    _, TD, rung = CS.factorOf(QE ./ roots)
    size(TD, 1) == size(TD, 2) ||
        error("the factor at the point has fewer rows than columns")
    return TD, κN, rung
end

# QᴴD⁻¹Q on the host, for Q and the diagonal d over the rows (`roots`: its
# square roots). On the host the Gram matrix of D^(-1/2)Q, by which every
# record of this folder was made. On a device Qᴴ(D⁻¹Q), a product of two
# arrays: the Gram matrix of one array is a slow symmetric update there, or
# a product with a copy of it (the package's `_apartFrom`); on an RTX 3090
# Ti the product without the copy is 4 % to 22 % the shorter (4.2 to 3.2 ms
# at 10⁶ rows of 100 columns in Float32; results/device-kernels.txt).
(weightedGram(Q::AbstractMatrix{T}, d::AbstractVector, roots::AbstractVector
              )::Matrix{T}) where {T} =
    onDevice(Q) ? Quad._onHost(times(Q', Q ./ d)) :
                  (scaled = Q ./ roots; scaled' * scaled)

# The small system of a point: fl(I + Ŝ) of the columns' block, factored in
# the working precision, by Cholesky where it is positive definite and by
# LU otherwise (as `smallSolve` of experimental/columnFactor, the
# factorization kept for the point's solves).
function smallSystem(TD::Matrix{T}, setup::ColumnSetup{T, RealT, TW},
                     W::Matrix{TW})::SmallSystem{T, TW} where {T, RealT, TW}
    p, k = setup.p, size(TD, 1)
    lo = p+1:k
    TD22, TE22 = TD[lo, lo], setup.TE[lo, lo]
    T̂ = UpperTriangular(TD22) * UpperTriangular(TE22)
    Ŝ = T̂ * T.(W) * T̂'
    M = Matrix{T}(I, k - p, k - p) .+ (Ŝ .+ Ŝ') ./ 2
    F = cholesky(Hermitian(M); check = false)
    definite = issuccess(F)
    return SmallSystem{T, TW}(p, TD, TW.(TD), setup.TEw, TW.(TD22),
                              setup.TEw[lo, lo], W,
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

# T̂₂₂y for y on the columns' block, and (I + Ŝ)y there, by products in the
# wide type: Ŝ is not formed.
(onto22(small::SmallSystem{T, TW}, y::AbstractVector{TW}
        )::Vector{TW}) where {T, TW} =
    UpperTriangular(small.TD22w) * (UpperTriangular(small.TE22w) * y)
(timesSmall(small::SmallSystem{T, TW}, y::AbstractVector{TW}
            )::Vector{TW}) where {T, TW} =
    y .+ onto22(small, small.W * (UpperTriangular(small.TE22w)' *
                                  (UpperTriangular(small.TD22w)' * y)))

# I + Ŝ in the wide type, formed by the congruences of
# experimental/columnFactor (the package's kernel for products in twice the
# precision).
function wideSystem(small::SmallSystem{T, TW})::Matrix{TW} where {T, TW}
    k = size(small.TD22w, 1)
    onE = CS.congruence(T.(small.TE22w), small.W)
    return Matrix{TW}(I, k, k) .+ CS.congruence(T.(small.TD22w), onE)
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
# refinement does not reach.
function solveSmall!(small::SmallSystem{T, TW}, v::AbstractVector{TW};
                     tight::Bool = false)::Vector{TW} where {T, TW}
    isempty(v) && return Vector(v)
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

# The coordinates z of a solve, x = D̂⁻¹(rhs + Q_E T_D⁻¹z), from
# γ = Q_EᴴD̂⁻¹rhs in the wide type: the equalities' are prescribed,
# z₁ = −T̂₁₁⁻ᴴ(c + g_F) with g = T_Eᴴγ the columns' arguments at D̂⁻¹rhs and
# c the equalities' offsets (nothing for none: a direction of their
# subspace), and the columns' from the small system,
# (I + Ŝ)z₂ = −T̂₂₂(W(g_U + T̂₁₂ᴴz₁) + force).
function coordinates(small::SmallSystem{T, TW}, γ::AbstractVector{TW},
                     force::Union{Nothing, AbstractVector{TW}},
                     offsets::Union{Nothing, AbstractVector{TW}};
                     tight::Bool = false)::Vector{TW} where {T, TW}
    p, k = small.p, length(γ)
    lo = p+1:k
    g = UpperTriangular(small.TEw)' * γ
    z = zeros(TW, k)
    along = g[lo]
    if p > 0
        c = offsets === nothing ? g[1:p] : g[1:p] .+ offsets
        z[1:p] .= .-(UpperTriangular(small.TDw[1:p, 1:p])' \
                     (UpperTriangular(small.TEw[1:p, 1:p])' \ c))
        along .+= back(small, z)[lo]
    end
    forces = small.W * along
    force === nothing || (forces .+= force)
    z[lo] .= solveSmall!(small, .-onto22(small, forces); tight)
    return z
end

# The rows whose terms in the Gram matrix would leave the other rows' below
# their rounding: with wᵢ = ‖q_Eᵢ‖²/dᵢ the size of row i's term, the row of
# the largest wᵢ where 8kε wᵢ is the sum of all the others or more, and
# then the largest of those left, as long as that holds. What N would keep
# of the other rows is then rounding, whatever holds the row: its entry is
# not told from zero, and no reading at that entry can say otherwise.
# (Two passes over the weights where no row is found, which is the rule.)
function drowning(setup::ColumnSetup{T, RealT}, d::AbstractVector{RealT}
                  )::Vector{Int} where {T, RealT}
    w = ifelse.(d .> 0, setup.leverage ./ d, zero(RealT))
    found = Int[]
    while true
        wᵢ, i = findmax(w)
        setEntries!(w, [i], zero(RealT))
        rest = sum(w)
        (wᵢ > 0 && (!isfinite(wᵢ) ||
                    (rest > 0 && 8 * size(setup.QE, 2) * eps(RealT) * wᵢ >=
                                 rest))) || break
        push!(found, i)
    end
    return found
end

# What the point's small system holds of the held factor's coordinates:
# H = T_D⁻¹ P T_D⁻ᴴ, P = diag(I, (I + Ŝ)⁻¹Ŝ), in the working precision, with
# which the inverse on the equalities' subspace is D̂⁻¹ − D̂⁻¹Q_E H Q_EᴴD̂⁻¹;
# and (I + Ŝ)⁻¹, the part of the columns' coordinates that the cores leave
# soft. H is for its norm alone (`amplified`): its entries are right to
# ε‖T_D⁻¹‖² and no better, which a row's 1/d̂ᵢ multiplies.
function heldAgainst(small::SmallSystem{T})::Tuple where {T}
    p, k = small.p, size(small.TD, 1)
    soft = inv(small.F)
    P = Matrix{T}(I, k, k)
    P[p+1:k, p+1:k] .= I - soft                   # (I + Ŝ)⁻¹Ŝ
    X = UpperTriangular(small.TD) \ P
    H = Matrix(X / UpperTriangular(small.TD)')
    return (H .+ H') ./ 2, soft
end

# The rows `rows` in the point's factor, and what the point leaves of each:
# with x̃ᵢ = q_Eᵢ/√d̂ᵢ and vᵢ = T_D⁻ᴴx̃ᵢ, the row of Q̂ = D̂^(-1/2)Q_E T_D⁻¹
# (‖vᵢ‖² ≤ 1: its leverage at the point),
#
#     d̂ᵢ(Â⁻¹)ᵢᵢ = 1 − vᵢᴴPvᵢ = (1 − ‖vᵢ‖²) + vᵢ,loᴴ(I + Ŝ)⁻¹vᵢ,lo,
#
# the reciprocal of the row's amplification as two parts: what the other
# rows leave of it, and what the cores leave soft. A triangular solve of a
# vector no longer than one, where x̃ᵢᴴHx̃ᵢ with H formed loses ε‖T_D⁻¹‖²/d̂ᵢ
# of a difference from one: the reading is right to a few k of ε, however
# small the row's entry is beside what holds it. Returns V (k × the rows)
# and the readings.
function leftOf(setup::ColumnSetup{T, RealT}, small::SmallSystem{T},
                soft::Matrix{T}, d̂::AbstractVector{RealT}, rows::Vector{Int}
                )::Tuple where {T, RealT}
    X = Matrix(gathered(setup.QE, rows)') ./
        transpose(sqrt.(entries(d̂, rows)))
    V = UpperTriangular(small.TD)' \ X
    lo = small.p+1:size(V, 1)
    Vlo = V[lo, :]
    left = (1 .- vec(sum(abs2, V; dims = 1))) .+
           real.(vec(sum(conj.(Vlo) .* (soft * Vlo); dims = 1)))
    return V, left
end

# What dividing each row by its d̂ᵢ amplifies, with its sign:
# ρᵢ = 1/(d̂ᵢ(Â⁻¹)ᵢᵢ) = 1/(1 − λᵢ), λᵢ = x̃ᵢᴴHx̃ᵢ, in the working precision:
# (Â⁻¹)ᵢᵢ = 1/(d̂ᵢ + sᵢ) with sᵢ what the columns hold the row by beside its
# entry, so that ρᵢ = 1 + sᵢ/d̂ᵢ, negative where cores of negative sign hold
# it by more than the entry. A row with ‖q_Eᵢ‖²‖H‖/d̂ᵢ ≤ 1/2 is amplified by
# two at the most and has that bound for its reading: its leverage in the
# held factor against the point's small matrix, one comparison a row (‖H‖
# by its largest column sum). The others are few, and are read (`leftOf`).
# Returns ρ, which rows were read, and their readings 1 − λᵢ (one for the
# others).
function amplified(setup::ColumnSetup{T, RealT}, small::SmallSystem{T},
                   soft::Matrix{T}, d̂::AbstractVector{RealT}, H::Matrix{T}
                   )::Tuple where {T, RealT}
    share = setup.leverage .* opnorm(H, 1) ./ d̂
    ρ = 1 ./ (1 .- min.(share, RealT(1) / 2))
    read = share .> RealT(1) / 2
    left = fill!(similar(d̂), 1)
    rows = hostIndices(read)
    if !isempty(rows)
        readings = last(leftOf(setup, small, soft, d̂, rows))
        setEntries!(left, rows, readings)
        setEntries!(ρ, rows, inv.(readings))
    end
    return ρ, read, left
end

# The rows whose reading does not tell the entry from zero: 1 − λᵢ within
# 8k roundings of zero, which is what the reading's difference from one is
# right to (three bits of it at the least otherwise), the row held by more
# than about 1/(8kε) times its entry. What such a row is amplified by is
# not read, only that it is beyond every bound.
unread(setup::ColumnSetup{T, RealT}, read::AbstractVector{Bool},
       left::AbstractVector{RealT}) where {T, RealT} =
    read .& (abs.(left) .<= 8 * size(setup.QE, 2) * eps(RealT))

# By how much the entry of a row amplified by ρ is raised: to what the
# columns hold the row by, sᵢ = d̂ᵢ(ρ − 1), where that is positive, at which
# the row is amplified by two; to half of it where it is negative, at which
# the entry and the hold leave half the hold between them, amplified by one.
# (Raised to all of a negative hold the entry would cancel it, and the
# raised system be singular along the row.) At least twofold, and at most
# 2^40 at a time.
raise(ρ::RealT) where {RealT<:Real} =
    clamp(ρ > 0 ? ρ - 1 : (1 - ρ) / 2, RealT(2), RealT(2)^40)

# The diagonal raised until no row is amplified beyond the bound, settled
# from the factorization at d̂₀ and no Gram matrix. In the rows' own scale,
# Ĝ = D̂₀^(1/2)Â₀⁻¹D̂₀^(1/2) = I − X̃HX̃ᴴ (its diagonal the readings 1 − λᵢ),
# and with the rows S raised by the factors 1 + γᵢ since, the scaled
# inverse's diagonal is
#
#     Ĝᵢᵢ − Ĝᵢ,S(Γ⁻¹ + Ĝ_SS)⁻¹Ĝ_S,ᵢ,
#
# a product of the order of the rows by the raised rows by the columns at
# each round, where a Gram matrix has the columns squared. Ĝ's columns of
# the raised rows are taken through their rows of the point's factor,
# Ĝ_SS = (I − V_SᴴV_S) + V_S,loᴴ(I + Ŝ)⁻¹V_S,lo and X̃T_D⁻¹(PV_S) for the
# other rows (`leftOf`), so that a row far below its hold is modelled as
# well as it is read. The rows raised and those whose term is a quarter are
# read; the others stay within the bound. In the working precision: these
# readings choose the rows and their entries, and the factorization made at
# the diagonal they give is what the solve reads.
#
# A row that is not read (`lost`: `unread`) starts again at the largest
# entry, as an entry that is not positive does: at the largest entry the
# columns hold a row by ℓ/(1 − ℓ) of it at the most, ℓ its leverage in the
# held factor (cores of one sign: the hold is at most q_EᵢᴴN₋ᵢ⁻¹q_Eᵢ, N₋ᵢ
# the Gram matrix without the row, which is at least (I − q_Eᵢq_Eᵢᴴ) over
# the largest entry), so that it is within the bound there where
# ℓ ≤ 1 − 1/τ, and the next factorization reads it. A row of more leverage
# than that, or at the largest entry already, is raised by the most a
# reading raises (`raise`). The model leaves these rows out. `final`: the
# last time the diagonal may be raised, when every row beyond the bound
# goes to the largest entry at the least.
function sweptRaise(setup::ColumnSetup{T, RealT}, small::SmallSystem{T},
                    soft::Matrix{T}, d̂₀::AbstractVector{RealT},
                    ρ₀::AbstractVector{RealT}, read₀::AbstractVector{Bool},
                    left₀::AbstractVector{RealT}, lost::AbstractVector{Bool};
                    amplification::Real = 16, rounds::Integer = 12,
                    final::Bool = false
                    )::AbstractVector{RealT} where {T, RealT}
    n, k, p, QE = setup.n, size(setup.QE, 2), small.p, setup.QE
    largest = maximum(d̂₀)
    d̂ = restarted.(lost, setup.leverage, d̂₀, ρ₀, largest,
                   1 - 1 / amplification)
    ρ = ifelse.(lost, one(RealT), ρ₀)
    known, left = copy(read₀), copy(left₀)
    # (B: Ĝ's columns of the raised rows, over the rows; `own`: its rows of
    # them, Ĝ_SS, on the host.)
    S, V = Int[], zeros(T, k, 0)
    B, own = similar(QE, T, n, 0), zeros(T, 0, 0)
    for _ in 1:rounds
        over = hostIndices(abs.(ρ) .> amplification)
        isempty(over) && break
        higher = entries(d̂, over) .* raise.(entries(ρ, over))
        final && (higher .= max.(higher, largest))
        setEntries!(d̂, over, higher)
        new = setdiff(over, S)
        if !isempty(new)
            Vn = first(leftOf(setup, small, soft, d̂₀, new))
            PV = copy(Vn)
            PV[p+1:k, :] .-= soft * Vn[p+1:k, :]
            columns = .-times(QE, onRows(QE, UpperTriangular(small.TD) \ PV)) ./
                      sqrt.(d̂₀)
            B, S, V = hcat(B, columns), [S; new], hcat(V, Vn)
            Vlo = V[p+1:k, :]
            own = (I - V' * V) .+ Vlo' * (soft * Vlo)
            setRows!(B, S, own)
        end
        inner = Hermitian(Matrix(Diagonal(
            entries(d̂₀, S) ./ (entries(d̂, S) .- entries(d̂₀, S)))) .+ own)
        drop = real.(vec(sum(rightDivided(B, inner) .* conj.(B); dims = 2)))
        fresh = hostIndices(.!known .& .!lost .&
                            (abs.(drop) .> RealT(1) / 4))
        if !isempty(fresh)
            setEntries!(left, fresh,
                        last(leftOf(setup, small, soft, d̂₀, fresh)))
            setEntries!(known, fresh, true)
        end
        ρ .= reading.(known, lost, d̂, d̂₀, left, drop, ρ)
    end
    return d̂
end

# A row's entry where the sweep starts from: its own; and for a row that is
# not read (`lost`) the largest entry where its leverage ℓ is within `held`
# and it is below that, else raised by the most a reading raises.
restarted(lost::Bool, ℓ::Real, d₀::RealT, ρ₀::RealT, largest::RealT,
          held::Real) where {RealT<:Real} =
    !lost ? d₀ : ℓ <= held && d₀ < largest ? largest : d₀ * raise(ρ₀)

# What a row is amplified by once the rows of the sweep are raised: for a
# row that is read, from its reading less what the raised rows take of it.
reading(known::Bool, lost::Bool, d̂::RealT, d̂₀::RealT, left::RealT,
        drop::RealT, ρ::RealT) where {RealT<:Real} =
    known && !lost ? inv(d̂ / d̂₀ * (left - drop)) : ρ

# The rows `rows` of a matrix over the rows set to the host matrix M.
function setRows!(B::AbstractMatrix, rows::Vector{Int},
                  M::Matrix)::AbstractMatrix
    if onDevice(B)
        B[Quad._indexSet(B, rows), :] = onRows(B, M)
    else
        B[rows, :] .= M
    end
    return B
end

# B M⁻¹ for B over the rows and a small Hermitian M on the host: the
# host's solve there, and on a device the product with M's inverse.
rightDivided(B::AbstractMatrix, M::Hermitian)::AbstractMatrix =
    onDevice(B) ? times(B, onRows(B, Matrix(inv(M)))) : B / M

# The small matrices of the rows raised: δ = d̂_S − d_S, the rows Q_E,S,
# G_S = Q_E,SᴴD̂_S⁻¹, M_S with D̂⁻¹(E_S + Q_E M_S) the point's solve of unit
# loads on the rows (`coordinates`, on the equalities' directions),
# K = diag(dᵢ/(d̂ᵢδᵢ)) − G_SᴴM_S with its LU factorization, and d̂_S, in the
# wide type: the small system's solutions for them to that type's rounding
# (`tight`), since K may be far worse conditioned than the rows it corrects.
function raisedCorrection(setup::ColumnSetup{T, RealT, TW},
                          d::AbstractVector{RealT},
                          d̂::AbstractVector{RealT}, raised::Vector{Int},
                          small::SmallSystem{T, TW}
                          )::NamedTuple where {T, RealT, TW}
    dS, d̂S = TW.(entries(d, raised)), TW.(entries(d̂, raised))
    δ = d̂S .- dS
    QS = TW.(gathered(setup.QE, raised))                   # s × k
    G = Matrix(QS') ./ transpose(d̂S)                      # k × s
    Z = reduce(hcat, [coordinates(small, G[:, j], nothing, nothing;
                                  tight = true) for j in axes(G, 2)])
    M = UpperTriangular(small.TDw) \ Z
    K = Matrix(Diagonal(dS ./ (d̂S .* δ))) .- G' * M
    K = (K .+ K') ./ 2
    return (; δ, QS, M, K, F = lu(K; check = false), d̂S)
end

# A⁻¹(rhs − U′force) on the equalities' subspace (`offsets`: theirs, or
# nothing for its directions), through the point and then the raised rows'
# correction, for a vector or the columns of a matrix. With rows raised,
# their own part of the solution is taken in the wide type throughout and
# rounded once.
# rhs, x and Q_E are over the rows, where the setup's arrays are; γ, z and
# the raised rows' small vectors are on the host.
function applyInverse(point::PointFactor{T, RealT, TW},
                      rhs::AbstractVector{T},
                      force::Union{Nothing, AbstractVector{TW}},
                      offsets::Union{Nothing, AbstractVector{TW}}
                      )::AbstractVector{T} where {T, RealT, TW}
    (; setup, raised, small, correction, d̂) = point
    QE = setup.QE
    γ = TW.(Quad._onHost(times(QE', rhs ./ d̂)))
    z = coordinates(small, γ, force, offsets; tight = correction !== nothing)
    x = (rhs .+ times(QE, onRows(QE, UpperTriangular(small.TD) \ T.(z)))) ./ d̂
    correction === nothing && return x
    # The raised rows of x⁰ in the wide type, as K's right-hand side.
    there = Quad._indexSet(x, raised)
    lift = UpperTriangular(small.TDw) \ z
    x⁰ = (TW.(Quad._onHost(rhs[there])) .+ correction.QS * lift) ./
         correction.d̂S
    y = correction.F \ x⁰
    more = times(QE, onRows(QE, T.(correction.M * y)))
    more[there] = more[there] .+ onRows(QE, T.(y))
    x .+= more ./ d̂
    x[there] = onRows(QE, T.(y ./ correction.δ))
    return x
end
function applyInverse(point::PointFactor{T}, rhs::AbstractMatrix{T},
                      force::Nothing, offsets::Nothing
                      )::AbstractMatrix{T} where {T}
    X = similar(rhs)
    for j in axes(rhs, 2)
        X[:, j] = applyInverse(point, rhs[:, j], nothing, nothing)
    end
    return X
end

# MX in the wide type for M in the working precision, by the package's
# products of the two (`_addTimes!`: for Float64 its kernel of three-word
# sums).
function wideTimes(M::Matrix{T}, X::AbstractVecOrMat{TW}
                   )::Matrix{TW} where {T, TW}
    Y = zeros(TW, size(M, 1), size(X, 2))
    isempty(M) && return Y
    Quad._addTimes!(Y, M, Matrix(reshape(X, size(X, 1), :)))
    return Y
end

# The two products of a round over the rows in the wide type, for a matrix
# M over the rows in the working precision. On the host the package's
# kernel (`wideTimes`), with M's adjoint laid out for the second (`Mt`). On
# a device each is a pass in that type's own arithmetic, which runs in a
# device's kernels as it does on the host (the package's double words for
# Float64, Float64 for Float32, their complex numbers). A row's sum of
# products is one kernel, a row a thread. The columns' sums are, for a
# wide type that the device has (Float64), one reduction of their terms'
# broadcast (the package's `_columnSums`, which forms no array of the
# terms); for double words, sums over runs of `_RUN` rows, a thread a run
# and a column, and the runs' sums the same way, level after level, since
# a device's own reduction takes each of those sums far slower than a
# kernel's thread does (129 ms for 15 at 4 × 10⁶ rows of 34 columns on an
# RTX 3090 Ti, where the rows' kernel takes 15; results/device-kernels.txt).
const _RUN = 16

# Mc over the rows, for c on the host.
function timesWide(M::AbstractMatrix{T}, c::AbstractVector{TW}
                   )::AbstractVector{TW} where {T, TW}
    onDevice(M) || return vec(wideTimes(M, c))
    rows = similar(M, TW, size(M, 1))
    isempty(c) && return fill!(rows, 0)
    rows .= rowTimes.(Ref(M), Ref(onRows(M, c)), axes(M, 1))
    return rows
end
@inline function rowTimes(M, c, i::Integer)
    total = zero(eltype(c))
    @inbounds for j in eachindex(c)
        total += M[i, j] * c[j]
    end
    return total
end

# Mᴴx on the host, for x over the rows in the working precision or the wide
# type.
function adjointWide(M::AbstractMatrix{T}, Mt::Union{Nothing, Matrix{T}},
                     x::AbstractVector, ::Type{TW})::Vector{TW} where {T, TW}
    onDevice(M) || return vec(wideTimes(Mt, TW.(x)))
    isempty(M) && return zeros(TW, size(M, 2))
    term = WideTerm{TW}()
    real(TW) <: Base.IEEEFloat &&
        return vec(Quad._onHost(Quad._columnSums(term, M, x)))
    sums = similar(M, TW, cld(size(M, 1), _RUN), size(M, 2))
    sums .= runSum.(Ref(term), Ref(M), Ref(x), axes(sums, 1),
                    transpose(axes(sums, 2)))
    while size(sums, 1) > 1
        next = similar(M, TW, cld(size(sums, 1), _RUN), size(M, 2))
        next .= runSum.(Ref(sums), axes(next, 1), transpose(axes(next, 2)))
        sums = next
    end
    return vec(Quad._onHost(sums))
end
struct WideTerm{TW} end
@inline (::WideTerm{TW})(u, x) where {TW} = TW(conj(u)) * x

# The sum of term(M[i, j], x[i]) over the rows i of a run, and of M[i, j]
# itself.
@inline function runSum(term, M, x, run::Integer, j::Integer)
    first = (run - 1) * _RUN + 1
    @inbounds total = term(M[first, j], x[first])
    @inbounds for i in first+1:min(run * _RUN, size(M, 1))
        total += term(M[i, j], x[i])
    end
    return total
end
@inline function runSum(M, run::Integer, j::Integer)
    first = (run - 1) * _RUN + 1
    @inbounds total = M[first, j]
    @inbounds for i in first+1:min(run * _RUN, size(M, 1))
        total += M[i, j]
    end
    return total
end

# A setup's columns for those products: on the host with their adjoint laid
# out (`hostColumns`), on a device as they are.
wideColumns(setup::ColumnSetup)::NamedTuple =
    onDevice(setup.QE) ? (; U = setup.U, Ut = nothing) : hostColumns(setup)

# The errors of a solution x of the form on the basis, for the right-hand
# side rhs, in factored form: with a = Uᴴx the columns' arguments in the
# wide type and any ψ̄ on the columns,
#
#     rhs − Dx − U′(W a_U + f) = ρ₀ + F′ψ̄_F + U′σ,
#     ρ₀ = rhs − Dx − Uψ̄,   σ = ψ̄_U − (W a_U + f),
#
# exactly. ψ̄ = T_E⁻¹Q_Eᴴ(rhs − Dx) leaves ρ₀ small, the part of rhs − Dx
# off the columns and what x's own rounding left: it is formed in the wide
# type and rounded once, at its own size. σ stays in the wide type, for the
# small system: multiplied out over the rows, the stiff columns' part would
# round the rest of the errors away. (F′ψ̄_F is the equalities' to take.)
# Returns ρ₀, the force −σ and the equalities' errors F′ᴴx + φ′ (`own`: for
# the quadratic's own right-hand side, with f and φ′; else without).
function factoredErrors(point::PointFactor{T, RealT, TW},
                        rhs::AbstractVector{T}, x::AbstractVector{T},
                        own::Bool)::Tuple where {T, RealT, TW}
    (; setup, small, d) = point
    return splitErrors(setup, small.W, point.f, rhs .- d .* x,
                       TW.(rhs) .- TW.(d) .* TW.(x), x, own)
end

# The split above for the errors r of the part that is not the columns'
# (rhs − Dx, or with rule parts rhs − 𝒫x), in the wide type, with `coarse`
# the same in the working precision, which ψ̄ is taken from.
function splitErrors(setup::ColumnSetup{T, RealT, TW}, W::Matrix{TW},
                     f::Vector{TW}, coarse::AbstractVector{T},
                     r::AbstractVector{TW}, x::AbstractVector{T}, own::Bool
                     )::Tuple where {T, RealT, TW}
    p, k = setup.p, size(setup.QE, 2)
    (; U, Ut) = wideColumns(setup)
    ψ̄ = UpperTriangular(setup.TEw) \
        TW.(Quad._onHost(times(setup.QE', coarse)))
    ρ₀ = r .- timesWide(U, ψ̄)
    a = adjointWide(U, Ut, x, TW)
    forces = W * a[p+1:k]
    own && (forces .+= f)
    errors = own ? a[1:p] .+ setup.φ : a[1:p]
    return T.(ρ₀), forces .- ψ̄[p+1:k], errors
end

# The equalities of a setup in the wide type: their unit columns F′ with
# the factorization of their Gram matrix there, and their offsets φ′;
# nothing without equalities.
function equalitiesOf(setup::ColumnSetup{T, RealT, TW}
                      )::Union{Nothing, NamedTuple} where {T, RealT, TW}
    p = setup.p
    p == 0 && return nothing
    (; U, Ut) = wideColumns(setup)
    F = U[:, 1:p]
    Ft = Ut === nothing ? nothing : Ut[1:p, :]
    G = Ft === nothing ?
        reduce(hcat, [adjointWide(F, nothing, F[:, j], TW) for j in 1:p]) :
        wideTimes(Ft, TW.(F))
    return (; F, Ft, gram = lu((G .+ G') ./ 2; check = false), φ = setup.φ)
end

# x, in the wide type, moved onto the set that the equalities `held` hold,
# x − F′G⁻¹(F′ᴴx + φ′), or without `offsets` onto their directions; x
# itself without equalities. A solution rounded to the working precision
# leaves that set by ε of its length. Its errors for the quadratic as
# stored then hold what the equalities' multipliers and the stiff cores
# make of that, and near a wall, where the solution is long, the
# corrections stop at it (stiff columns and two equalities with the least
# eigenvalues at 1e-8 and 1e-7: 8.5e4 to 3.3e6 ε left by rounds on the
# stored errors that kept none). So those errors are taken at the solution
# moved onto the set, and the correction is the move with the solve.
function ontoSet(held, x::AbstractVector{TW}, offsets::Bool
                 )::AbstractVector{TW} where {TW}
    held === nothing && return x
    measured = adjointWide(held.F, held.Ft, x, TW)
    offsets && (measured .+= held.φ)
    return x .- timesWide(held.F, held.gram \ measured)
end

# The errors of x for q as stored, split the same way. The form on the
# basis is the stored quadratic to the rounding of its columns'
# representation, which a quadratic near a wall multiplies: there the two
# solutions differ by more than a rounding, and the stored one is the
# reference. The errors themselves, r = rhs − Dx − Σ U_gC_g(U_gᴴx + β_g), are
# the package's, in the wide type (`_refinedErrors`, as its own refinement
# forms them); σ = T_E⁻¹Q_Eᴴr and ρ₀ = r − [F′ U′]σ, rounded once. Their
# stiff terms are multiplied out over the rows, in the wide type: under a
# diagonal spread over many decades beside stiff cores that type's own
# rounding of them covers the weak rows' errors, the round does not
# contract and is not kept (`refinedRounds`), which is why these come
# second, after the form's own.
function storedErrors(point::PointFactor{T, RealT, TW}, q::Quadratic,
                      rhs::AbstractVector{T}, x::AbstractVector, own::Bool
                      )::Tuple where {T, RealT, TW}
    (; setup, pointwise) = point
    p, k = setup.p, size(setup.QE, 2)
    if onDevice(setup.QE)
        r = errorsOver(q, x, own ? nothing : rhs, TW)
    else
        wide(v::AbstractVector)::Matrix{TW} = reshape(TW.(v), :, 1)
        # (x, and the errors' part off the columns, are in the basis of the
        # pointwise factorization where there is one; the errors themselves
        # are of q's own rows, and brought in by T⁻¹ in the wide type.)
        r = first(Quad._refinedErrors(
            q, nothing, wide(fromFactor(pointwise, x)),
            own ? nothing : wide(rhs)))
        r = vec(Matrix{TW}(toFactor(pointwise, r)))
    end
    (; U, Ut) = wideColumns(setup)
    σ = UpperTriangular(setup.TEw) \
        TW.(Quad._onHost(times(setup.QE', T.(r))))
    ρ₀ = r .- timesWide(U, σ)
    errors = adjointWide(onDevice(U) ? U[:, 1:p] : U,
                         Ut === nothing ? nothing : Ut[1:p, :], x, TW)
    own && (errors .+= setup.φ)
    return T.(ρ₀), .-σ[p+1:k], errors
end

# The errors of x for q as stored over the rows of a device, in the wide
# type: rhs − Ax, or for rhs = nothing q's own, b − Dx − Σ U_gC_g(U_gᴴx + β_g)
# with the diagonal's offsets as −D_t(x − o_t), what the package's
# `_solveErrors!` forms on the host; for a quadratic without couplings or
# rule parts (with them the rounds are the host's, `solveAt`).
function errorsOver(q::Quadratic{T}, x::AbstractVector{TW},
                    rhs::Union{Nothing, AbstractVector{T}}, ::Type{TW}
                    )::AbstractVector{TW} where {T, TW}
    own = rhs === nothing
    if own && q.offsets !== nothing
        r = fill!(similar(x), 0)
        for part in q.offsets
            r .-= part.d .* (x .- part.o)
        end
    else
        r = q.D === nothing ? fill!(similar(x), 0) : .-(q.D.diag .* x)
    end
    for g in something(q.lowRank, ())
        g.hard && continue
        rows = Quad._supportRows(collect(1:q.n), q.layout, g.support)
        whole = rows == 1:q.n
        there = whole ? (:) : Quad._indexSet(x, rows)
        ζ = adjointWide(g.U, nothing, whole ? x : x[there], TW)
        own && (ζ .+= TW.(Quad._onHost(g.β)))
        term = timesWide(g.U, TW.(Quad._onHost(g.C)) * ζ)
        whole ? (r .-= term) : (r[there] = r[there] .- term)
    end
    own ? (q.b === nothing || (r .+= q.b)) : (r .+= rhs)
    return r
end

# =============================================================================
# The count's certificate
# =============================================================================

# The certified count of A's negative eigenvalues at the point (on the
# equalities' subspace), or nothing where the certificate does not hold,
# with its threshold τ. With D̂ ≻ 0 and the rows raised as columns of their
# own,
#
#     A = D̂ + [U′ E_S] diag(W, −Δ) [U′ E_S]ᴴ,
#
# the count is the inertia of I + T₂₂ diag(W, −Δ) T₂₂ᴴ for D̂^(-1/2)[F′ U′ E_S]
# = QT with Q orthonormal (Sylvester; the block of the columns that are not
# the equalities'). The factor at hand is T = R diag(T_E, I), R the Cholesky
# factor of the Gram matrix of D̂^(-1/2)[Q_E E_S] in the working precision,
# for which Q = D̂^(-1/2)[F′ U′ E_S]T⁻¹ has QᴴQ = I + Ψ,
# Ψ = R⁻ᴴ(G − RᴴR)R⁻¹ with G that Gram matrix of the exact
# Q_⋆ = [F′ U′]T_E⁻¹: then the inertia wanted is that of the matrix above
# plus one within ψ/(1 − ψ) of zero, ψ ≥ ‖Ψ‖ (Ostrowski and Weyl, as
# experimental/columnFactor's `certifiedCount`). G − RᴴR is bounded by its
# roundings entry by entry, without a product over the rows in the wide
# type: the triangular solve that made Q_E (row by row within
# γ_k|q||T_E||T_E⁻¹|: Higham, Theorem 8.5), the Gram matrix's sums and
# scalings (γ_{n+4}|X̃|ᴴ|X̃|, one more product over the rows in the working
# precision), Cholesky's backward error (γ_{k+s+1}|Rᴴ||R|: Theorem 10.3);
# and Ψ by |Z|ᴴ(that bound)|Z| with Z an approximate inverse of R in the
# wide type (Neumann for what it lacks). Entry by entry, so that a diagonal
# graded over many decades costs the bound nothing: by norms it grew with
# the condition number of the Gram matrix and gave up there. The matrix is
# formed in the wide type by the congruences, with the bounds of its
# formation entry by entry, and the package certifies its inertia for
# every matrix within them (`_countWithin`). For a factor read off the
# basis in one pass alone; the norms are computed in floating point, with
# a margin of 1e-6.
function certifiedCount(point::PointFactor{T, RealT, TW}
                        )::Tuple{Union{Nothing, Int}, Float64
                                 } where {T, RealT, TW}
    (; setup, d, d̂, raised, small, form) = point
    # (Not in the basis of a pointwise factorization: the rounding of the
    # columns brought into it is not in the bound.)
    (setup.rung === :basis && form !== nothing &&
     point.pointwise === nothing) || return nothing, Inf
    u, uw = CS.unitOf(T), CS.wideUnitOf(TW)
    n, p, k, s = setup.n, setup.p, size(setup.QE, 2), length(raised)
    m = k - p
    scaled = setup.QE ./ sqrt.(d̂)
    N = Quad._onHost(times(scaled', scaled))
    dS, d̂S = entries(d, raised), entries(d̂, raised)
    G = Matrix(gathered(setup.QE, raised)') ./ transpose(d̂S)
    gram = [N G; G' Matrix(Diagonal(inv.(d̂S)))]
    F = cholesky(Hermitian(gram); check = false)
    issuccess(F) || return nothing, Inf
    R = Matrix(F.U)
    margin = 1 + 1e-6
    # |G − RᴴR| entry by entry, G the Gram matrix of the exact Q_⋆: with
    # P = |X̃|ᴴ|X̃|, X̃ = D̂^(-1/2)[Q_E E_S], and M = |T_E||T_E⁻¹| on the
    # columns of Q_E (a row of Q_E is within γ_k|q||T_E||T_E⁻¹| of Q_⋆'s),
    # γ_k(MᴴP + PM) + γ_k²MᴴPM + γ_{n+4}P + γ_{k+s+1}|Rᴴ||R|.
    absX = abs.(scaled)
    P = [Quad._onHost(times(absX', absX)) abs.(G);
         abs.(G)' Matrix(Diagonal(inv.(d̂S)))]
    P = margin * (1 + CS.γ(n + 2, u)) .* Float64.(P)
    M = zeros(k + s, k + s)
    M[1:k, 1:k] .= margin .* Float64.(abs.(setup.TE)) *
                   Float64.(abs.(inv(UpperTriangular(setup.TE))))
    γk = CS.γ(k, u)
    sizeR = margin .* Float64.(abs.(R))
    B = γk .* (M' * P .+ P * M) .+ γk^2 .* (M' * P * M) .+
        CS.γ(n + 4, u) .* P .+ CS.γ(k + s + 1, u) .* (sizeR' * sizeR)
    Rw = TW.(R)
    Z = inv(UpperTriangular(Rw))
    left = CS.normAbove(Matrix{TW}(I, k + s, k + s) - Rw * Z, uw) +
           CS.γ(k + s + 1, uw) * CS.normAbove(R, u) * CS.normAbove(Z, uw)
    left < 1 || return nothing, Inf
    absZ = margin .* Float64.(abs.(Z))
    ψ = margin * opnorm(absZ' * B * absZ, Inf) / (1 - left)^2
    ψ < 1 / 2 || return nothing, Inf
    τ = ψ / (1 - ψ)
    # The matrix in the wide type, and the bounds of its formation.
    lo = p+1:k+s
    R22, TE22 = R[lo, lo], setup.TE[p+1:k, p+1:k]
    core = zeros(TW, m + s, m + s)
    core[1:m, 1:m] .= CS.congruence(TE22, small.W)
    δ = TW.(d̂S) .- TW.(dS)
    for j in 1:s
        core[m+j, m+j] = -δ[j]
    end
    Hm = Matrix{TW}(I, m + s, m + s) .+ CS.congruence(R22, core)
    absR, absT = CS.magnitude(R22), CS.magnitude(TE22)
    o = setup.order
    absC = CS.magnitude(form.R̃)[o, :]
    r = size(form.R̃, 2)
    formed = zeros(m + s, m + s)
    formed[1:m, 1:m] .= CS.γ(2m + 2, uw) .*
                        (absT * CS.magnitude(small.W) * absT') .+
                        absT * (CS.γ(2r + 2, uw) .*
                                (absC * CS.magnitude(form.C) * absC')) * absT'
    E = (CS.γ(2 * (m + s) + 2, uw) .* (absR * CS.magnitude(core) * absR') .+
         absR * formed * absR') .* (1 + CS.γ(2 * (m + s) + 2, u))
    within(z::AbstractVector)::AbstractVector = τ .* z .+ E * z
    counted = Quad._countWithin(Hm, within)
    Quad._isCertain(counted) || return nothing, τ
    return counted.value, τ
end

# The certified count for a solve of q: the point's own certificate, and
# where that does not hold and the subspace is small enough (`_DENSE`), that
# of q formed densely in the wide type, whatever its condition number. The
# factored form's certificate takes the rows raised as columns of their
# own, and has none once they and the columns outnumber the rows.
function certifiedCount(point::PointFactor, q::Quadratic)::Tuple
    q = working(q)
    counted, τ = certifiedCount(point)
    (counted === nothing && freedom(q) <= _DENSE) || return counted, τ
    onDevice(q) && (q = Quad._movedTo(eltype(q)[], q))
    dense = reducedPoint(q; conditioned = false)
    return dense === nothing ? (nothing, τ) : certifiedCount(dense)
end

# =============================================================================
# The dense solve on the equalities' subspace, in the wide type
# =============================================================================

# q solved densely: with F its equalities' columns, N an orthonormal basis
# of their complement and x₀ a point of the subspace (Householder's
# reflections in the wide type: a basis right only to the working
# precision tilts the subspace by that much, which a stiff column near an
# equality's multiplies), x = x₀ + Ny with
#
#     (NᴴAN)y = Nᴴ(b − Σ U_gC_gβ_g − Ax₀),
#
# NᴴAN = NᴴDN + Σ (U_gᴴN)ᴴC_g(U_gᴴN) formed from the quadratic as stored, in
# the wide type throughout (the products of the working precision's
# matrices with the wide ones by the package's kernel), factored there by
# LU, and x rounded once. Nothing where its condition number, by the one
# norm, exceeds ε/(64 ε_w): beyond that the wide type's own rounding shows
# in the working precision's digits (stiff families and a wall at once),
# and the factored form, which rounds each at its own size, is the solve.
# Nothing too where the equalities' columns are dependent. `conditioned`:
# false for the matrix whatever its condition number, which the count's
# certificate reads where the factored form's does not hold: the signs of
# the eigenvalues ask less of the matrix than the solution does.
function reducedPoint(q::Quadratic; conditioned::Bool = true
                      )::Union{Nothing, ReducedPoint}
    q = working(q)
    T = eltype(q)
    TW, RealT = CS.wideType(T), real(T)
    n = q.n
    rowsOf(g)::Vector{Int} =
        Quad._supportRows(collect(1:n), q.layout, g.support)
    groups = something(q.lowRank, ())
    hard = [g for g in groups if g.hard]
    soft = [(rowsOf(g), Matrix{T}(Array(g.U)), TW.(Array(g.C)),
             TW.(Array(g.β))) for g in groups if !g.hard]
    p = sum(g -> size(g.U, 2), hard; init = 0)
    p < n || return nothing
    d = TW.(diagonalOf(q))
    N, origin = nothing, nothing
    if p > 0
        F, φ = zeros(T, n, p), zeros(T, p)
        at = 0
        for g in hard
            columns = at+1:at+size(g.U, 2)
            F[rowsOf(g), columns] .= Array(g.U)
            φ[columns] .= Array(g.β)
            at = last(columns)
        end
        factored = qr(TW.(F))
        R = Matrix(factored.R)
        sizeR = Float64.(abs.(diag(R)))
        all(>(sqrt(eps(RealT)) * maximum(sizeR)), sizeR) || return nothing
        Q = factored.Q * Matrix{TW}(I, n, n)
        N = Q[:, p+1:n]
        origin = .-(Q[:, 1:p] * (UpperTriangular(R)' \ TW.(φ)))
    end
    k = n - p
    onN(X::AbstractVecOrMat)::Matrix =
        N === nothing ? Matrix(reshape(X, size(X, 1), :)) :
                        N' * reshape(X, size(X, 1), :)
    # The pointwise part on a wide matrix or vector, P = D + Ξ (the
    # couplings by the package's `_applyCouplings!`), and its magnitudes.
    couplings = collect(Quad._couplingsOn(q))
    pointwise(X::AbstractVecOrMat)::AbstractVecOrMat =
        Quad._applyCouplings!(d .* X, couplings, X)
    magnitudes(X::AbstractVecOrMat)::AbstractVecOrMat =
        Quad._applyCouplings!(Float64.(abs.(d)) .* X,
                              [(abs.(ξ), rows, cols)
                               for (ξ, rows, cols) in couplings], X)
    basis = N === nothing ? Matrix{TW}(I, n, n) : N
    A = onN(pointwise(basis))
    sizes = Float64.(abs.(basis))' * magnitudes(Float64.(abs.(basis)))
    for (rows, U, C, _) in soft
        Y = zeros(TW, size(U, 2), k)
        if N === nothing
            Y[:, rows] .= TW.(U')
        else
            Y .= wideTimes(Matrix(U'), N[rows, :])
        end
        A .+= Y' * (C * Y)
        absY = Float64.(abs.(Y))
        sizes .+= absY' * (Float64.(abs.(C)) * absY)
    end
    A = (A .+ A') ./ 2
    F = lu(A; check = false)
    issuccess(F) || return nothing
    κ = Float64(opnorm(A, 1)) * Float64(opnorm(inv(F), 1))
    (!conditioned || κ <= eps(RealT) / (64 * eps(real(TW)))) || return nothing
    h = q.b === nothing ? zeros(TW, n) : TW.(Array(q.b))
    if q.offsets !== nothing
        for part in q.offsets
            h .+= TW.(Array(part.d)) .* TW.(Array(part.o))
        end
    end
    for (rows, U, C, β) in soft
        along = C * β
        origin === nothing ||
            (along .+= C * vec(wideTimes(Matrix(U'), origin[rows])))
        h[rows] .-= vec(wideTimes(U, along))
    end
    origin === nothing || (h .-= pointwise(origin))
    r = sum(part -> size(part[2], 2), soft; init = 0)
    bound = CS.γ(n + r + 4, CS.wideUnitOf(TW)) .* sizes
    return ReducedPoint{T, TW}(
        n, N, origin, A, F, vec(onN(h)), bound,
        (; grams = 0, sweeps = 0, raised = 0, left = 1.0, κN = NaN,
         κK = κ, factor = :dense, setup = :dense))
end

function solveAt(point::ReducedPoint{T, TW}, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0, residual::Symbol = :factored
                 )::Tuple where {T, TW}
    (; N, origin, F) = point
    lifted(Y::AbstractVecOrMat{TW})::Matrix{TW} =
        N === nothing ? Matrix(reshape(Y, size(Y, 1), :)) :
                        N * reshape(Y, size(Y, 1), :)
    taken = (; rounds = 0, stored = 0, estimate = Inf, cancellation = NaN,
             steps = 0, widened = 1)
    if w === nothing
        x = vec(lifted(F \ point.force))
        origin === nothing || (x .+= origin)
        return T.(x), taken
    end
    W = TW.(reshape(w, size(w, 1), :))
    X = T.(lifted(F \ (N === nothing ? W : N' * W)))
    return w isa AbstractMatrix ? X : vec(X), taken
end

# The dense point's counts: the inertia of NᴴAN in the wide type; certified
# for every matrix within the rounding of its formation, entry by entry
# (`_countWithin`), which is A on the subspace of the computed N.
negativeCount(point::ReducedPoint)::Int = Quad.hermitianInertia(point.A)[2]
function certifiedCount(point::ReducedPoint)::Tuple
    within(z::AbstractVector)::AbstractVector = point.bound * z
    counted = Quad._countWithin(point.A, within)
    return Quad._isCertain(counted) ? counted.value : nothing, 0.0
end
certifiedCount(point::ReducedPoint, q::Quadratic)::Tuple =
    certifiedCount(point)

# =============================================================================
# Rule parts
# =============================================================================

# The point of a quadratic with rule parts, A = 𝒫 + Σ U_gC_gU_gᴴ with
# 𝒫 = D + Ξ + R(ϑ) its pointwise part and its rule blocks, held to its
# equalities where it has any. The package's direct method solves 𝒫 (it
# eliminates the other blocks into the rule's parameter and takes the rule
# block by the rule's own factorization, or by MINRES where the rule gives
# products alone: developer notes §11), here for the quadratic without its
# factor groups (`_explicitPart`), from one setup that is kept for every
# right-hand side (`_solveKeepingSetup!`, `_directSolve!`, as a
# Lagrangian's slot keeps its solve's). The columns are what the other
# points have, [F′ U′] = Q_E T_E on the package's basis with W = R̃CR̃ᴴ and
# f = R̃Cβ̃ in the wide type, and they are a border of 𝒫:
#
#     Y = 𝒫⁻¹Q_E,   N = Q_EᴴY,   x = x₀ − Yν,   x₀ = 𝒫⁻¹(b + Σ_t D_t o_t),
#     a = T_Eᴴ(Q_Eᴴx₀ − Nν)                     (the columns' arguments),
#     a_F + φ′ = 0,   ν_U − T₂₂(W a_U + f) = 0   (ν = T_E[μ; ψ]),
#
# a system of the columns' order for ν, which is the other points'
# (I + Ŝ)z₂ where N is the identity: formed and factored (LU) in the wide
# type, with x summed there and rounded once. A realification's rule is the
# package's realified one, so a mixed quadratic takes the same path. The
# package's own direct methods refuse rule parts beside equalities (its
# default there is conjugate gradients on the restricted quadratic); here
# the equalities' columns are part of the border.
#
# 𝒫 is neither diagonal nor definite, so there is no row to raise and no
# Cholesky factor of N to take. What the guard reads in its place is the
# step itself. The package's solves leave residuals of ε‖𝒫‖ times the
# lengths of what they return, so x = x₀ − Yν has a residual, in A's own
# system, of ε‖𝒫‖(‖x₀‖ + Σⱼ‖yⱼ‖|νⱼ|), where a solve that rounded nothing
# but x would leave ε‖𝒫‖‖x‖: the ratio (‖x₀‖ + Σⱼ‖yⱼ‖|νⱼ|)/‖x‖ is what the
# step amplifies of a rounding, the rows' ρ of the other points. Where it
# exceeds the bound (`amplification`) the solve takes a round on its errors
# in factored form (`ruleErrors`), asked for or not.
# :rules where the package's direct method refuses the bare quadratic (a
# rule over variable fields, couplings that do not compose) or does not
# solve it for the columns; :singular where the small system is.
function rulePoint(q::Quadratic{T}; held::Union{Nothing, Held} = nothing,
                   amplification::Real = 16, passes::Integer = 1,
                   byEntries::Bool = true, apart::Bool = true
                   )::Union{Symbol, RulePoint} where {T}
    TW, RealT = CS.wideType(T), real(T)
    n = q.n
    form, one = formOf(q, held; apart)
    setup = setupOf(held, form, one; passes)
    setup isa Symbol && return setup
    W, f = coreOf(form, setup, T; byEntries)
    p, k = setup.p, size(setup.QE, 2)
    bare = Quad._explicitPart(q)
    method = Quad.DirectSolve(T)
    workspace = Quad.Workspace()
    x₀, Y = zeros(T, n), zeros(T, n, k)
    package = try
        last(Quad._solveKeepingSetup!(x₀, k == 0 ? nothing : Y, bare,
                                      k == 0 ? nothing : setup.QE, method,
                                      workspace, Quad.Workspace()))
    catch err
        err isa Union{Quad.RuleUnsupportedError, Quad.RuleCouplingError,
                      ArgumentError} || rethrow()
        return :rules
    end
    (all(isfinite, x₀) && all(isfinite, Y)) || return :rules
    Qt = Matrix(setup.QE')
    N = wideTimes(Qt, TW.(Y))
    N = (N .+ N') ./ 2
    # The small system: the equalities' rows of T_EᴴN, and the columns'
    # rows [0 I] + T₂₂W(T_EᴴN).
    B = setup.TEw' * N
    M = zeros(TW, k, k)
    M[1:p, :] .= B[1:p, :]
    M[p+1:k, :] .= setup.TEw[p+1:k, p+1:k] * (W * B[p+1:k, :])
    for j in p+1:k
        M[j, j] += 1
    end
    F = lu(M; check = false)
    issuccess(F) || return :singular
    return RulePoint{T, RealT, TW}(
        bare, package, method, workspace, setup, Qt, Y,
        Float64[norm(view(Y, :, j)) for j in 1:k], N, W, f, F, x₀,
        package.negativeCount, Float64(amplification),
        (; grams = 0, sweeps = 0, raised = 0, left = NaN, κN = NaN,
         κK = NaN, factor = :rules, setup = setup.rung))
end

# 𝒫⁻¹rhs by the point's kept setup, the package's solve with its own
# refinement (not finite where it breaks down).
function throughPackage(point::RulePoint{T}, rhs::Vector{T}
                        )::Vector{T} where {T}
    X = zeros(T, length(rhs), 1)
    Quad._directSolve!(X, point.package, point.method, point.bare,
                       reshape(rhs, :, 1), point.workspace)
    return vec(X)
end

# The solution of 𝒫x + U′(W U′ᴴx + force) + F′μ = 𝒫x₀ with F′ᴴx + offsets
# = 0, from x₀ (nothing for no force, no offsets): x, and what the step
# amplifies of the package's roundings, (‖x₀‖ + Σⱼ‖yⱼ‖|νⱼ|)/‖x‖.
function throughRules(point::RulePoint{T, RealT, TW}, x₀::Vector{T},
                      force::Union{Nothing, AbstractVector{TW}},
                      offsets::Union{Nothing, AbstractVector{TW}}
                      )::Tuple{Vector{T}, Float64} where {T, RealT, TW}
    (; setup, W) = point
    p, k = setup.p, size(setup.QE, 2)
    (k == 0 || !all(isfinite, x₀)) && return x₀, 1.0
    a = setup.TEw' * vec(wideTimes(point.Qt, TW.(x₀)))
    rhs = zeros(TW, k)
    rhs[1:p] .= a[1:p]
    offsets === nothing || (rhs[1:p] .+= offsets)
    along = W * a[p+1:k]
    force === nothing || (along .+= force)
    rhs[p+1:k] .= setup.TEw[p+1:k, p+1:k] * along
    ν = point.F \ rhs
    x = T.(TW.(x₀) .- vec(wideTimes(point.Y, ν)))
    length = Float64(norm(x))
    cancelled = iszero(length) ? 1.0 :
                (Float64(norm(x₀)) +
                 sum(point.lengths .* Float64.(abs.(ν)))) / length
    return x, cancelled
end

# Whether a rule's products can be had in the wide type: the package's
# dense reference rules multiply in any type (a realified one as its rule
# does); any other rule gives the working precision's, which is all that a
# rule's products promise (developer notes §6, "The span's part in the
# working precision").
wideProducts(rule)::Bool =
    rule isa Union{Quad.DenseRule, Quad.DensePortRule} ||
    (rule isa Quad._RealifiedRule && wideProducts(rule.rule))

# rhs − 𝒫x for the bare quadratic (nothing: its own right-hand side, with
# the centres of the diagonal's parts) at x in the working precision or in
# the wide type, in the wide type: by the package's
# errors there where every rule's products can be had in it
# (`_refinedErrors`); else the pointwise part in the wide type
# (`_pointwiseErrors!`, `_applyCouplings!`) and the rule terms, with the
# couplings on their ports, in the working precision (`_applyRules!`).
function explicitErrors(bare::Quadratic{T}, x::AbstractVector,
                        rhs::Union{Nothing, Vector{T}}
                        )::Vector where {T}
    TW = CS.wideType(T)
    X = reshape(TW.(x), :, 1)
    all(term -> wideProducts(term.rule), bare.rules) &&
        return vec(first(Quad._refinedErrors(
            bare, nothing, X, rhs === nothing ? nothing :
                              reshape(TW.(rhs), :, 1))))
    E = zeros(TW, bare.n, 1)
    if rhs === nothing
        Quad._pointwiseErrors!(E, bare, X)
        bare.b === nothing || (E .+= Array(bare.b))
    else
        E .= rhs
        bare.D === nothing || (E .-= Array(bare.D.diag) .* X)
        Quad._applyCouplings!(E, bare, X, -1)
    end
    R = zeros(T, bare.n, 1)
    Quad._applyRules!(R, bare, reshape(Vector{T}(x), :, 1), -1)
    return vec(E .+ R)
end

# The errors of a solution x at a rule point in factored form, as
# `factoredErrors` has them with rhs − 𝒫x in the place of rhs − Dx: ρ₀ over
# the rows, small, the columns' forces in the wide type, and the
# equalities' errors.
function ruleErrors(point::RulePoint{T, RealT, TW},
                    rhs::Union{Nothing, Vector{T}}, x::AbstractVector{T}
                    )::Tuple where {T, RealT, TW}
    r = Vector{TW}(explicitErrors(point.bare, x, rhs))
    return splitErrors(point.setup, point.W, point.f, T.(r), r, x,
                       rhs === nothing)
end

# The errors of x (in the working precision or the wide type) at a rule
# point for q as stored, split as `storedErrors` splits the other points':
# r = rhs − Ax of the quadratic as stored (`ruleStoredErrors`),
# σ = T_E⁻¹Q_Eᴴr and ρ₀ = r − [F′ U′]σ, rounded once, with the force −σ and
# the equalities' errors.
function ruleStoredSplit(point::RulePoint{T, RealT, TW}, q::Quadratic,
                         rhs::Union{Nothing, Vector{T}}, x::AbstractVector
                         )::Tuple where {T, RealT, TW}
    (; setup) = point
    p, k = setup.p, size(setup.QE, 2)
    (; U, Ut) = hostColumns(setup)
    r = Vector{TW}(ruleStoredErrors(q, x, rhs; bare = point.bare))
    σ = UpperTriangular(setup.TEw) \ TW.(setup.QE' * T.(r))
    ρ₀ = r .- vec(wideTimes(U, σ))
    errors = vec(wideTimes(Ut[1:p, :], TW.(x)))
    rhs === nothing && (errors .+= setup.φ)
    return T.(ρ₀), .-σ[p+1:k], errors
end

# One right-hand side at a rule point (nothing: q's own, with the force and
# the equalities' offsets): x; the rounds kept on its errors in factored
# form, of the rounds asked for and one where the step cancels more than
# the point's bound; those kept after them, of the rounds asked for, on the
# errors of the quadratic as stored (`ruleStoredSplit`), which near a wall
# is not the form on the basis to a rounding of the solution, as at the
# other points; the last estimate; and what the step cancelled.
#
# The stored quadratic's errors are taken at x moved onto the equalities'
# set in the wide type (`ontoSet`; `held`: the setup's equalities there),
# and the correction is the move with the solve (a complex port rule held
# to two equalities at a wall of 1e-8: 3.1e5 ε left by rounds that kept
# none, 0.19 ε after two with the move).
function ruleSolve(point::RulePoint{T, RealT, TW}, q::Quadratic,
                   rhs::Union{Nothing, Vector{T}}, rounds::Integer, held
                   )::Tuple where {T, RealT, TW}
    own = rhs === nothing
    start, cancelled = throughRules(
        point, own ? point.x₀ : throughPackage(point, rhs),
        own ? point.f : nothing, own ? point.setup.φ : nothing)
    take = cancelled > point.bound ? max(rounds, 1) : rounds
    (take > 0 && all(isfinite, start)) ||
        return start, 0, 0, Inf, cancelled
    through(ρ₀, force, errors)::AbstractVector =
        first(throughRules(point, throughPackage(point, ρ₀), force, errors))
    x, kept, estimate = CS.refinedRounds(
        z -> through(ruleErrors(point, rhs, z)...), start, CS.unitOf(T),
        take)
    rounds > 0 || return x, kept, 0, estimate, cancelled
    function onStored(z::AbstractVector)::AbstractVector
        back = ontoSet(held, TW.(z), own)
        return T.((back .- TW.(z)) .+
                  through(ruleStoredSplit(point, q, rhs, back)...))
    end
    y, stored, later = CS.refinedRounds(onStored, x, CS.unitOf(T), rounds)
    return y, kept, stored, stored > 0 ? later : estimate, cancelled
end

# x at a rule point (or A⁻¹w on the equalities' directions for a column, or
# a matrix's columns), with the rounds (`ruleSolve`). `rounds`, `stored`:
# the rounds kept of each kind (the fewest of the columns);
# `cancellation`: the most that a column's step cancelled.
function solveAt(point::RulePoint{T, RealT, TW}, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0, residual::Symbol = :factored
                 )::Tuple where {T, RealT, TW}
    stored = working(q)
    held = rounds > 0 ? equalitiesOf(point.setup) : nothing
    if w === nothing
        x, kept, later, estimate, cancellation =
            ruleSolve(point, stored, nothing, rounds, held)
    else
        columns = Matrix{T}(reshape(w, size(w, 1), :))
        X = similar(columns)
        kept, later = typemax(Int), typemax(Int)
        estimate, cancellation = 0.0, 0.0
        for j in axes(columns, 2)
            y, k, k₂, e, c = ruleSolve(point, stored, columns[:, j], rounds,
                                       held)
            X[:, j] .= y
            kept, later = min(kept, k), min(later, k₂)
            estimate, cancellation = max(estimate, e), max(cancellation, c)
        end
        x = w isa AbstractMatrix ? X : vec(X)
    end
    return x, (; rounds = kept, stored = later, estimate, cancellation,
               steps = 0, widened = 1)
end

# The count at a rule point (on the equalities' subspace), from the
# package's count for 𝒫 (exact where the rule has a factorization; none
# where it gives products alone, and then none here): by Haynsworth on
# [𝒫 U′ F′; U′ᴴ −W⁻¹ 0; F′ᴴ 0 0], whose Schur complements are A bordered by
# its p equalities and −Γ with Γ = [W⁻¹ + G_UU, G_UF; G_FU, G_FF],
# G = [F′ U′]ᴴ𝒫⁻¹[F′ U′] = T_EᴴNT_E,
#
#     i₋(A on the subspace) = i₋(𝒫) + i₊(Γ) − i₊(W) − p,
#
# with Γ's inertia read after the congruence by diag(W, I), for a core W
# that is not singular (nothing otherwise). Not certified.
function negativeCount(point::RulePoint{T, RealT, TW}
                       )::Union{Nothing, Int} where {T, RealT, TW}
    point.count === nothing && return nothing
    (; setup, W) = point
    p, k = setup.p, size(setup.QE, 2)
    k == 0 && return point.count
    core = Quad.hermitianInertia(W)
    core[3] == 0 || return nothing
    G = setup.TEw' * point.N * setup.TEw
    hard, soft = 1:p, p+1:k
    Γ = [W .+ W * G[soft, soft] * W   W * G[soft, hard];
         G[hard, soft] * W            G[hard, hard]]
    return point.count + Quad.hermitianInertia((Γ .+ Γ') ./ 2)[1] -
           core[1] - p
end
certifiedCount(point::RulePoint, q::Quadratic)::Tuple = (nothing, Inf)

# =============================================================================
# The wall's span eliminated
# =============================================================================

# The point of q with the span of `wall`'s columns eliminated, by the
# package's parts (src/solve/wall.jl): the span (`_wallSpan`: its
# orthonormal basis Z, on the equalities' directions where q has any, and
# what the extended precision reads of it); q held to its complement
# (`_heldToSpan`: Z's columns as equalities), whose point is the one above;
# the span's fields on the complement, corrected by their residual in the
# extended precision until the span is uncoupled from it (`_wallRefined`,
# `_wallSchur`); and the Schur complement diagonalized there
# (`_wallDiagonalized`): A⁻¹ = B⁺ + VΘ⁻¹Vᴴ. :singular where the held
# quadratic's solves are not finite. (A quadratic that the dense solve
# takes whole does not come here: `pointOf`.)
function wallPoint(q::Quadratic{T}, wall::AbstractVecOrMat;
                   amplification::Real = 16, passes::Integer = 1,
                   byEntries::Bool = true, dense::Bool = true,
                   diagnose::Bool = false
                   )::Union{Symbol, WallPoint} where {T}
    q = working(q)
    RealT = real(T)
    columns = Matrix{T}(reshape(wall, size(wall, 1), :))
    span = Quad._wallSpan(q, columns, nothing; normA = Quad.normBound(q))
    held = Quad._heldToSpan(q, span.Z)
    inner = pointOf(held; amplification, passes, byEntries, dense, diagnose)
    inner isa Symbol && return inner
    function solve(rhs::AbstractMatrix, again::Bool = false
                   )::Union{Nothing, Matrix}
        X = first(solveAt(inner, held, Matrix{T}(rhs)))
        return all(isfinite, X) ? X : nothing
    end
    XW = solve(span.ΠW)
    XW === nothing && return :singular
    settled(schur::NamedTuple)::Bool =
        schur.ρ² * sum(abs2, schur.V) <=
        (eps(RealT) * minimum(abs, schur.λ))^2
    schur = Quad._wallRefined(span, solve, XW,
                              Quad._wallSchur(span, XW, zero(RealT)),
                              zero(RealT), settled)
    schur === nothing && return :singular
    # (As `_wallDiagonalized`, the span's vectors, values and coefficients
    # left in the extended precision: a caller's columns are measured
    # along the vectors there too.)
    θ, V, stationary = Quad._extended(RealT) do
        values, vectors = Quad._wallVectors(schur)
        VQ = schur.V * vectors
        values, VQ, Quad._stationaryMeasure(span, VQ)
    end
    all(x -> isfinite(x) && !iszero(x), θ) || return :singular
    done = merge(inner.done, (; span = size(span.Z, 2),
                              coupling = sqrt(Float64(schur.ρ²))))
    return WallPoint(inner, held, span, Matrix(V), Vector(θ),
                     vec(Array(stationary)), done)
end

# The errors of x for a quadratic with rule parts as stored, rhs − Ax
# (nothing: its own right-hand side, the groups' offsets with it), in the
# wide type: the pointwise part and the rule terms as `explicitErrors` has
# them (the rule's in the working precision where its products are), and
# the factor groups' terms multiplied out in the wide type. `bare`: q
# without its factor groups, where the caller has it.
function ruleStoredErrors(q::Quadratic{T}, x::AbstractVector,
                          rhs::Union{Nothing, Vector{T}};
                          bare::Quadratic = Quad._explicitPart(q)
                          )::Vector where {T}
    TW = CS.wideType(T)
    r = Vector{TW}(explicitErrors(bare, x, rhs))
    X = TW.(x)
    for g in something(q.lowRank, ())
        g.hard && continue
        rows = Quad._supportRows(collect(1:q.n), q.layout, g.support)
        U = Matrix{T}(Array(g.U))
        ζ = vec(wideTimes(Matrix(U'), X[rows]))
        rhs === nothing && (ζ .+= TW.(Array(g.β)))
        r[rows] .-= vec(wideTimes(U, TW.(Array(g.C)) * ζ))
    end
    return r
end

# q's own equalities in the wide type: the package's projector with its
# Gram matrix formed and factored there (`_projectorIn`, as the package's
# refinement takes it for errors in that type), or nothing without
# equalities.
function ownEqualities(q::Quadratic{T}) where {T}
    projector = Quad._equalityProjector(q)
    projector === nothing && return nothing
    return Quad._extended(() -> Quad._projectorIn(CS.wideType(T), projector),
                          T)
end

# X, in the wide type, moved onto the directions of the equalities `own`,
# X − FG⁻¹FᴴX, or with `offsets` onto the set that they hold,
# x − FG⁻¹(Fᴴx + φ) (the package's `_ontoEqualities!`): a new array, X
# itself without equalities.
function onOwn(own, X::AbstractVecOrMat, offsets::Bool = false
               )::AbstractVecOrMat
    own === nothing && return X
    moved = copy(reshape(X, size(X, 1), :))
    Quad._ontoEqualities!(moved, own, offsets)
    return reshape(moved, size(X))
end

# The point of a quadratic with rule parts with the span of `wall`'s
# columns eliminated. The package's direct methods refuse this, and its
# span parts take A's products in the working precision beside rule parts
# (`_spanArithmetic`), where a stiff core's terms round at ε times the
# core: around a rule point they left the span coupled to its complement at
# that size, and x wrong to 1e-7 of its length with a core of 1e10. So the
# span's part is formed here, from products that take only the rule's term
# in the working precision (`ruleStoredErrors`):
#
#     V = Z − B⁺(AZ),   AV = Fμ + ZH,   Θ = VᴴAV,
#     A⁻¹ = B⁺ + VΘ⁻¹Vᴴ,   x = x_B + VΘ⁻¹Vᴴ(h − Ax_B),
#
# with Z the span's basis on the equalities' directions (the package's
# `_wallBasis`), B⁺ the solves of the quadratic held to the span's
# complement (`_heldToSpan`, whose point is the rule's, the span's columns
# in its border), V in the wide type, corrected by B⁺(AV), what is left of
# its coupling to the complement, while that contracts, and Θ diagonalized
# in the extended precision (`_wallVectors`). The span's coefficients at
# the quadratic's own right-hand side are the fluxes Vᴴ(h − Ax_B) at the
# complement's part of the solution, read at each solve. Both AV and
# h − Ax_B hold the equalities' multipliers, Fμ, which V must not see: V is
# moved onto the directions of q's own equalities in the wide type
# (`ownEqualities`), where a V orthogonal to F in the working precision
# alone left ε‖μ‖ in the fluxes, for Θ⁻¹ to multiply. What the rule's
# term rounds, ε|R||x|, is what is left: through Θ⁻¹ near a wall.
function ruleWallPoint(q::Quadratic{T}, wall::AbstractVecOrMat;
                       amplification::Real = 16, passes::Integer = 1,
                       byEntries::Bool = true, apart::Bool = true
                       )::Union{Symbol, WallPoint} where {T}
    TW, RealT = CS.wideType(T), real(T)
    n = q.n
    columns = Matrix{T}(reshape(wall, size(wall, 1), :))
    Z = Matrix{T}(Array(Quad._wallBasis(q, columns,
                                        Quad._equalityProjector(q))))
    K = size(Z, 2)
    held = Quad._heldToSpan(q, Z)
    inner = rulePoint(held; amplification, passes, byEntries, apart)
    inner isa Symbol && return inner
    none = zeros(T, n)
    times(X::Matrix)::Matrix{TW} =
        reduce(hcat, [.-ruleStoredErrors(q, X[:, j], none; bare = inner.bare)
                      for j in 1:K])
    function onComplement(R::Matrix)::Union{Nothing, Matrix{T}}
        Y = first(solveAt(inner, held, T.(R); rounds = 1))
        return all(isfinite, Y) ? Matrix{T}(reshape(Y, n, K)) : nothing
    end
    own = ownEqualities(q)
    V = onOwn(own, TW.(Z))
    left = Inf
    for round in 1:5
        Δ = onComplement(times(V))
        Δ === nothing && return :singular
        moved = Float64(norm(Δ))
        round > 1 && moved >= left / 4 && break
        V = onOwn(own, V .- TW.(Δ))
        left = moved
        moved <= eps(RealT)^2 * Float64(norm(V)) && break
    end
    Θ = V' * times(V)
    θ, VQ = Quad._extended(RealT) do
        values, vectors = Quad._wallVectors((; λ = nothing,
                                             S = (Θ .+ Θ') ./ 2))
        values, V * vectors
    end
    all(x -> isfinite(x) && !iszero(x), θ) || return :singular
    done = merge(inner.done,
                 (; span = K, coupling = left / Float64(norm(V))))
    return WallPoint(inner, held, (; Z, own), Matrix(VQ), Vector(θ), TW[],
                     done)
end

# B⁺r taken off the span with the span's part of it, VΘ⁻¹Vᴴr, in the wide
# type, for a column r in that type or in the working precision; with what
# the held quadratic's solve cancelled.
function ruleWallColumn(point::WallPoint, r::AbstractVector, ::Type{T}
                        )::Tuple where {T}
    (; inner, held, span, V, θ) = point
    TW = eltype(V)
    C = Quad._offSpan!(reshape(Vector{T}(r), :, 1), span.Z)
    Y, taken = solveAt(inner, held, C)
    Quad._offSpan!(Y, span.Z)
    return TW.(vec(Y)) .+ V * ((V' * TW.(r)) ./ θ), taken.cancellation
end

# One right-hand side at a rule's span point (nothing: q's own): x, the
# rounds kept, their estimate and what the held quadratic's solve
# cancelled. The first pass is the complement's part from the held
# quadratic's point with the span's from its fluxes there, Vᴴ(h − Ax_B)/θ;
# a column's is B⁺w + VΘ⁻¹Vᴴw. The rounds are on the whole of it. A
# solution rounded to the working precision leaves the equalities' set by
# ε of its length, and AV = Fμ + ZΘ holds multipliers μ of the stiff
# cores' size, which turn that into a flux along the span, for Θ⁻¹ to
# multiply (near a wall x is long besides): so the fluxes, and the errors
# of the quadratic as stored (`ruleStoredErrors`), are taken at x moved
# back onto that set in the wide type; the errors are taken off the
# equalities' columns there (their multipliers are most of them) and
# solved as a column, and the correction is that solve with the move. (The package's span points refine the complement's part alone,
# their span's part being the extended precision's; here what the caller
# names of a wall may leave the held quadratic near it still, and V then
# has the held solves' errors.)
function ruleWallOne(point::WallPoint, q::Quadratic{T},
                     rhs::Union{Nothing, Vector{T}}, rounds::Integer
                     )::Tuple where {T}
    (; inner, held, span, V, θ) = point
    TW = eltype(V)
    if rhs === nothing
        complement, taken = solveAt(inner, held)
        cancelled = taken.cancellation
        Y = Quad._offSpan!(reshape(complement, :, 1), span.Z)
        # (The fluxes at the complement's part on the equalities' set in
        # the wide type: AV = Fμ + ZΘ holds multipliers of the core's size,
        # which what a rounding leaves of Fᴴx + φ would meet.)
        back = onOwn(span.own, TW.(vec(Y)), true)
        fluxes = V' * ruleStoredErrors(q, back, nothing; bare = inner.bare)
        start = T.(back .+ V * (fluxes ./ θ))
    else
        wide, cancelled = ruleWallColumn(point, rhs, T)
        start = T.(wide)
    end
    (rounds > 0 && all(isfinite, start)) || return start, 0, Inf, cancelled
    function correction(z::AbstractVector)::Union{Nothing, AbstractVector}
        back = onOwn(span.own, TW.(z), rhs === nothing)
        errors = onOwn(span.own, ruleStoredErrors(q, back, rhs;
                                                  bare = inner.bare))
        δ = T.((back .- TW.(z)) .+ first(ruleWallColumn(point, errors, T)))
        return all(isfinite, δ) ? δ : nothing
    end
    x, kept, estimate = CS.refinedRounds(correction, start, CS.unitOf(T),
                                         rounds)
    return x, kept, estimate, cancelled
end

# x at a rule's span point (or A⁻¹w on the equalities' directions for a
# column, or a matrix's columns): `ruleWallOne` for each right-hand side.
function ruleWallSolve(point::WallPoint, q::Quadratic{T},
                       w::Union{Nothing, AbstractVecOrMat};
                       rounds::Integer = 0)::Tuple where {T}
    if w === nothing
        x, kept, estimate, cancellation = ruleWallOne(point, q, nothing,
                                                      rounds)
    else
        columns = Matrix{T}(reshape(w, size(w, 1), :))
        X = similar(columns)
        kept, estimate, cancellation = typemax(Int), 0.0, 0.0
        for j in axes(columns, 2)
            y, k, e, c = ruleWallOne(point, q, columns[:, j], rounds)
            X[:, j] .= y
            kept, estimate = min(kept, k), max(estimate, e)
            cancellation = max(cancellation, c)
        end
        x = w isa AbstractMatrix ? X : vec(X)
    end
    return x, (; rounds = kept, stored = kept, estimate, cancellation,
               steps = 0, widened = 1)
end

# x = X_R + VΘ⁻¹VᴴR: the complement's part from the held quadratic's point
# (its rounds correct that part alone, as the package's do: developer notes
# §6, "Refinement leaves the span alone"), taken off the span, and the
# span's from its coefficients, for q's own right-hand side those that the
# extended precision read (`stationary`), and for a caller's columns their
# measures along V taken there as well: in the working precision a column
# nearly orthogonal to the wall's vectors has its measure to ε of its own
# length, which Θ⁻¹ multiplies. The sum is rounded once.
function solveAt(point::WallPoint, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0, residual::Symbol = :factored
                 )::Tuple
    q = working(q)
    T = eltype(q)
    (; inner, held, span, V, θ) = point
    inner isa RulePoint && return ruleWallSolve(point, q, w; rounds)
    TW = eltype(V)
    if w === nothing
        x, taken = solveAt(inner, held; rounds, residual)
        X = reshape(x, :, 1)
        Quad._offSpan!(X, span.Z)
        return T.(TW.(vec(X)) .+ V * (point.stationary ./ θ)), taken
    end
    C = Matrix{T}(reshape(w, size(w, 1), :))
    y = (V' * TW.(C)) ./ θ
    X, taken = solveAt(inner, held, Quad._offSpan!(copy(C), span.Z);
                       rounds, residual)
    Quad._offSpan!(X, span.Z)
    X = T.(TW.(X) .+ V * y)
    return w isa AbstractMatrix ? X : vec(X), taken
end

# The count with the span: the complement's and the span's negative values
# of Θ (Haynsworth). The complement's certificate is the point's; the
# span's values are the extended precision's, and are not certified here
# beyond their signs (the package's `_wallCount` is).
function negativeCount(point::WallPoint)::Union{Nothing, Int}
    inner = negativeCount(point.inner)
    return inner === nothing ? nothing : inner + count(<(0), point.θ)
end
function certifiedCount(point::WallPoint, q::Quadratic)::Tuple
    counted, τ = certifiedCount(point.inner, point.held)
    return counted === nothing ? nothing : counted + count(<(0), point.θ), τ
end

end # module
