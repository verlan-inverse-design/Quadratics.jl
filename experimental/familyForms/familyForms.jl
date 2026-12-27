# Independent factors for families that depend on each other: the prototype
# that the session on them starts from (docs/plans/plan.md, §5.10, "A basis
# of the families' factored forms"). Nothing in the package loads this file;
# the README beside it says how to run it, what it shows and what is open.
#
# A factor group of a quadratic holds the families that meet on its blocks,
#
#     Σ_f (U_fᴴx + β_f)ᴴ C_f (U_fᴴx + β_f),
#
# each as accurate as its data. Where two of them are heavy beside D and
# depend on each other, what they bring to a solution is large and cancels,
# and its rounding is the solution's error. Such families are combined here,
# before anything is solved, into factors that do not depend on each other:
#
# 1. *Covered parts and residuals* (`formBasis`). The columns are taken one
#    after another, the heaviest first. One with more than an eighth of its
#    length outside those before it joins them as it was given. Of any other
#    only the residual joins, and then what the residual's rounding leaves,
#    so that U_f = R N_f to twice the precision.
# 2. *The core and the force* W = Σ_f N_f C_f N_fᴴ and F = Σ_f N_f C_f β_f,
#    in twice the precision.
# 3. *Independent factors* (`independentFactors`). W = LΔLᴴ, the largest
#    pivot first, and F = Lη. The columns RL, the values Δ and the offsets
#    Δ⁻¹η are rounded once. A factor that holds nothing beside D leaves, and
#    gives its force to the linear part.
#
# The result is the same function of x, the constant included, which any
# method of the package solves. The families stay as they were given, for
# the evaluations and the derivatives, and to check a solution against.
module FamilyForms

using LinearAlgebra
using Random: Xoshiro
using SparseArrays: SparseMatrixCSC, sparse
using Quadratics: Quadratics, LowRank, Quadratic, isMixed

# How near to the span of the columns before it, relative to its length, a
# column gives only its residual.
const NEAR = 1 / 8

# What is zero to the rounding of twice the precision, in units of that.
const NOTHING = 64

"""
    FormBasis

The columns `U` of a factor group on columns `R` that are apart from each
other, U = R N: `R` in the working precision, of norms in [1/2, 1), and the
coefficients `N` in twice that; `apart`, where `R` are the columns `U`
themselves. It is of the columns alone, so that it can be held while the
multipliers move.
"""
struct FormBasis{T, TE}
    U::Matrix{T}
    R::Matrix{T}
    N::Matrix{TE}
    apart::Bool
end

"""
    formBasis(U, weights; near = NEAR) -> FormBasis

The basis of the columns `U`, those of the largest `weights` taken first.
"""
function formBasis(U::AbstractMatrix{T}, weights::AbstractVector;
                   near::Real = NEAR)::FormBasis{T} where {T}
    TE = Quadratics._extendedType(T)
    n, r = size(U)
    kept = (R = zeros(T, n, 0), Q = zeros(T, n, 0), S = zeros(T, 0, 0))
    coefficients = [TE[] for _ in 1:r]
    apart = true
    for j in sortperm(weights; rev = true)
        u = TE.(view(U, :, j))
        long = norm(u)
        iszero(long) && continue
        a, left = _covered(kept, u)
        if norm(left) > near * long
            kept, scale = _joined(kept, U[:, j])
            a = [zeros(TE, length(a)); scale]
        else
            apart = false
            zeroTo = NOTHING * eps(real(TE)) * long
            while norm(left) > zeroTo && size(kept.R, 2) < n
                kept, scale = _joined(kept, T.(left))
                more, left = _covered(kept, left .- scale .* kept.R[:, end])
                a = [a; scale] .+ more
            end
        end
        coefficients[j] = a
    end
    N = zeros(TE, size(kept.R, 2), r)
    for (j, a) in enumerate(coefficients)
        N[1:length(a), j] .= a
    end
    return FormBasis{T, TE}(U, kept.R, N, apart)
end

"""
    independentFactors(basis, C, β, d) -> (; U, Δ, β, force, constant)

The families on the columns of `basis`, with the core `C` and the offsets
`β`, as factors that do not depend on each other, beside the diagonal `d`:

    (Uᴴx + β)ᴴC(Uᴴx + β) = Σ_k Δ_k |U′_kᴴx + β′_k|² + 2 Re(xᴴf) + constant

with the force `f` that no factor takes, all in twice the working precision.
"""
function independentFactors(basis::FormBasis{T, TE}, C::AbstractMatrix,
                            β::AbstractVector, d::AbstractVector
                            )::NamedTuple where {T, TE}
    (; R, N) = basis
    NC = N * TE.(C)
    W, F = NC * N', NC * TE.(β)
    terms = abs.(N) * abs.(C) * abs.(N')
    L, Δ, η = _factored!((W + W') / 2, F, terms)
    U = R * L
    holds = [any(100 * abs(Δ[k]) .* abs2.(view(U, :, k)) .>
                 eps(real(T)) .* d) for k in eachindex(Δ)]
    force = R * F + U[:, .!holds] * η[.!holds]
    U, Δ, η = U[:, holds], Δ[holds], η[holds]
    constant = real(dot(TE.(β), TE.(C) * TE.(β))) -
               sum(abs2.(η) ./ Δ; init = zero(real(TE)))
    return (; U, Δ, β = η ./ Δ, force, constant)
end

"""
    independentForms(q; bases = Dict()) -> Quadratic

`q` with the families of each factor group whose columns depend on each other
combined into independent factors, rounded once: the same function of x to
rounding, and `q` itself where no group has such columns. The equality groups
are as they were. `bases`, by the groups' supports, is kept up for a caller
that comes again with the same columns.

It is for families that meet on the same blocks. Where those of different
supports depend on each other a solution answers to the last bit of their
columns, times their weight, and `solveForms` is what keeps it.
"""
function independentForms(q::Quadratic{T}; near::Real = NEAR,
                          bases::Dict = Dict{Vector{Int}, FormBasis}()
                          )::Quadratic{T} where {T}
    isMixed(q) && throw(ArgumentError("not for real and complex blocks"))
    q.lowRank === nothing && return q
    q = Quadratics._evenColumns(q)              # (none beyond T's range)
    TE = Quadratics._extendedType(T)
    c, b, d = real(TE)(q.c), _linear(q), _diagonal(q)
    groups = copy(q.lowRank)
    for (g, group) in enumerate(q.lowRank)
        group.hard && continue
        (; U, β, C, support) = group
        basis = get(bases, support, nothing)
        if basis === nothing || basis.U != U
            basis = bases[support] = formBasis(copy(U), _weights(U, C); near)
        end
        basis.apart && continue
        rows = Quadratics._globalRows(q.layout, support)
        form = independentFactors(basis, C, β, view(d, rows))
        b[rows] .-= form.force
        scales = [_powerAbove(norm(column)) for column in eachcol(form.U)]
        values = real(T).(form.Δ .* scales .^ 2)
        offsets = T.(form.β ./ scales)
        # (The value at zero goes by the factors as they are rounded.)
        c -= form.constant + sum(form.Δ .* abs2.(form.β); init = zero(c)) -
             sum(values .* abs2.(TE.(offsets)); init = zero(c))
        groups[g] = isempty(values) ?
            LowRank{T}(zero(U[:, 1:1]), zeros(T, 1), zeros(T, 1, 1); support) :
            LowRank{T}(T.(form.U ./ transpose(scales)), offsets,
                       Matrix{T}(Diagonal(values)); support)
    end
    all(groups .=== q.lowRank) && return q
    return Quadratic{T}(q, real(T)(c), T.(b), q.D, groups, q.couplings,
                        q.offsets, q.rules)
end

"""
    solveForms(q) -> (; x, negativeCount, status, uncertainty)
    solveForms(q, W)

The stationary point of `q`, or the fields A⁻¹W, by one small system on the
independent factors of the families of each support: x = P⁻¹(b − U′f′) with

    ( P    U′ ) (x )   ( b )
    ( U′ᴴ −Γ  ) (f′) = (−β′),

where a heavy column that depends on heavier ones, on whatever supports, has
given its force to them (`_forcesCombined`), so that nothing large cancels
in x. The rows of the diagonal that no coupling meets are eliminated first,
but for those under a hundredth of its largest entry, beside which the others
would be lost, and where the rows are not many times the columns, which can
then take most of x. All in the working precision, but for what is rounded
once in the forming of U′, Γ and β′.

`uncertainty` is an estimate of the error of x relative to its size, and
beyond 1/1000 the status is `:unsettled`. It is `:singular`, without a count,
where the small system is that to its rounding.
"""
function solveForms(q::Quadratic{T}, W = nothing)::NamedTuple where {T}
    isMixed(q) && throw(ArgumentError("not for real and complex blocks"))
    q = Quadratics._evenColumns(q)              # (none beyond T's range)
    (; columns, b) = _allColumns(q)
    (; U, Γ, β, positive, held) = _forcesCombined(q.n, T, columns)
    b = W === nothing ? reshape(T.(b), :, 1) : W
    β = W === nothing ? reshape(β, :, 1) : zeros(T, length(β), size(W, 2))
    P, coupled = _pointwise(q)
    d = _diagonal(q)
    small = coupled .| (100 .* abs.(d) .<= maximum(abs, d)) .|
            (q.n <= 8 * size(U, 2))
    S, R = findall(small), findall(!, small)
    lifted = U[R, :] ./ d[R]
    K = [Matrix(P[S, S]) U[S, :]; U[S, :]' -(Γ .+ U[R, :]' * lifted)]
    s = _equilibrating(K)
    M = Hermitian(s .* K .* s')
    factors = bunchkaufman(M, true; check = false)
    function solved(b, β)
        both = s .* (factors \ (s .* [b[S, :]; -β - lifted' * b[R, :]]))
        y, g = similar(b), both[length(S)+1:end, :]
        y[S, :] .= both[1:length(S), :]
        y[R, :] .= b[R, :] ./ d[R] .- lifted * g
        return y, g
    end
    if !issuccess(factors) || _isSingular(M, factors)
        return (; x = fill(T(NaN), W === nothing ? (q.n,) : size(W)),
                negativeCount = nothing, status = :singular,
                uncertainty = real(T)(Inf))
    end
    x, f = solved(b, β)
    move = Inf
    for _ in 1:6
        Δx, Δf = solved(b .- P * x .- U * f, β .+ U' * x .- Γ * f)
        x .+= Δx
        f .+= Δf
        move = _relative(Δx, x)
        move <= 4 * eps(real(T)) && break
    end
    uncertainty = max(move, _uncertainty(solved, P, U, Γ, b, β, x, f))
    negatives = count(<(0), eigvals(Hermitian(Matrix(factors.D)))) +
                count(<(0), d[R]) - positive - held
    return (; x = W === nothing ? vec(x) : x, negativeCount = negatives,
            status = !(uncertainty <= 1 / 1000) ? :unsettled :
                     negatives == 0 ? :converged : :notConcave, uncertainty)
end

# =============================================================================
# The forces across supports
# =============================================================================

# The `columns` of all groups as the columns U′ over all rows, the matrix Γ
# and the offsets β′ of `solveForms`: with U = U′A for a triangular A,
#
#     U f = U′f′,   f′ = Af,   Γ = A⁻ᴴΔ⁻¹A⁻¹,   β′ = A⁻ᴴβ,
#
# formed in twice the precision and rounded once. The columns are taken by
# the weight that they have beside those taken before (`_byWeight`), so that
# an entry of Γ holds the inverse weights of the columns up to the heavier of
# its two, and none is hidden by a lighter one's.
function _forcesCombined(n::Int, ::Type{T}, columns::Vector;
                         near::Real = NEAR)::NamedTuple where {T}
    TE = Quadratics._extendedType(T)
    p = length(columns)
    (; U, A, order) = _byWeight(n, T, columns, near)
    columns, A, U = columns[order], A[order, order], T.(U[:, order])
    inverse = real(TE)[column.inverse for column in columns]
    M = UpperTriangular(A) \ Matrix{TE}(I, p, p)
    Γ = M' * (inverse .* M)
    β = M' * TE[column.β for column in columns]
    # An equality that others say already has no row of its own.
    own = [!(columns[j].hard && iszero(view(U, :, j))) for j in 1:p]
    return (; U = U[:, own], Γ = T.((Γ .+ Γ') ./ 2)[own, own],
            β = T.(β)[own], positive = count(>(0), inverse),
            held = count(j -> own[j] && columns[j].hard, 1:p))
end

# The equalities' columns and the independent factors of the other groups,
# over all rows, and the linear part with the forces that no factor takes,
# in twice the precision: rounded already, a column would be another one to
# those of other supports that depend on it. Each has its offset, its weight
# δ and the inverse of it (none of an equality's), and whether it is heavy
# beside the diagonal.
function _allColumns(q::Quadratic{T})::NamedTuple where {T}
    TE = Quadratics._extendedType(T)
    b, d = _linear(q), _diagonal(q)
    columns = NamedTuple[]
    for group in something(q.lowRank, ())
        (; U, C, β, support, hard) = group
        rows = Quadratics._globalRows(q.layout, support)
        inverses = zeros(real(TE), size(U, 2))
        if !hard
            form = independentFactors(formBasis(U, _weights(U, C)), C, β,
                                      view(d, rows))
            b[rows] .-= form.force
            (; U, β) = form
            inverses = 1 ./ form.Δ
        end
        for (j, inverse) in enumerate(inverses)
            u = zeros(TE, q.n)
            u[rows] .= view(U, :, j)
            iszero(u) && continue
            δ = real(T)(hard ? Inf : 1 / abs(inverse))
            stiff = sum(abs2(u[i]) / abs(d[i]) for i in rows if u[i] != 0)
            push!(columns, (; u, β = TE(β[j]), δ, inverse, hard,
                            heavy = δ * stiff > 1))
        end
    end
    return (; columns, b)
end

# The `columns`, U, as U = U′A, the equalities first and then always the
# heaviest beside those taken before it, δ|u′|² for its part u′ outside their
# span. A column near that span has only this part for its own, on their
# supports as well as its own, and waits its turn by it; its force goes to
# theirs. (Were it a cover at once, a later one that nothing else covers
# would be as many times it as it is short, and hidden in Γ.) One that is
# light beside D has no force to lose, and stays as it is. A is triangular in
# the `order` they are taken.
function _byWeight(n::Int, ::Type{T}, columns::Vector, near::Real
                   )::NamedTuple where {T}
    TE = Quadratics._extendedType(T)
    p = length(columns)
    U, A = zeros(TE, n, p), Matrix{TE}(I, p, p)
    kept = (R = zeros(TE, n, 0), Q = zeros(T, n, 0), S = zeros(T, 0, 0))
    members, scales = Int[], real(T)[]
    weights = real(T)[column.δ * norm(column.u)^2 for column in columns]
    waiting, order = collect(1:p), Int[]
    while !isempty(waiting)
        j = waiting[argmax(view(weights, waiting))]
        (; u, δ, heavy) = columns[j]
        if heavy
            a, left = _covered(kept, u)
            covered = norm(left) <= near * norm(u)
            covered && norm(left) <= NOTHING * eps(real(TE)) * norm(u) &&
                (left .= 0)
            weight = !covered ? weights[j] :
                     iszero(left) ? zero(δ) : real(T)(δ * norm(left)^2)
            if weight < weights[j] / 2
                weights[j] = weight
                iszero(weight) || continue
            end
            if covered
                u = left
                A[members, j] .= a ./ scales
            end
            if !iszero(u)
                kept, scale = _joined(kept, u)
                push!(members, j)
                push!(scales, scale)
            end
        end
        U[:, j] .= u
        push!(order, j)
        setdiff!(waiting, j)
    end
    return (; U, A, order)
end

# The diagonal and the couplings of a quadratic, as a sparse matrix, and the
# rows that a coupling meets.
function _pointwise(q::Quadratic{T})::Tuple{SparseMatrixCSC{T, Int},
                                            BitVector} where {T}
    rows, columns, values = collect(1:q.n), collect(1:q.n), T.(_diagonal(q))
    coupled = falses(q.n)
    for (; ξ, globalRows, globalCols) in something(q.couplings, ())
        append!(rows, globalRows, globalCols)
        append!(columns, globalCols, globalRows)
        append!(values, ξ, conj.(ξ))
        coupled[globalRows] .= coupled[globalCols] .= true
    end
    return sparse(rows, columns, values, q.n, q.n), coupled
end

# Whether M is singular to its rounding, by what its factorization makes of
# random vectors. (Of a singular system x is any of many, and neither the
# refinement nor random errors of its terms need tell.)
function _isSingular(M::Hermitian{T}, factors)::Bool where {T}
    rng, most = Xoshiro(1), 10 * eps(real(T)) * opnorm(M, 1)
    return any(1:3) do _
        r = randn(rng, T, size(M, 1))
        !(most * norm(factors \ r) <= norm(r))
    end
end

# How far random errors as large as the rounding of the terms of the
# system's rows move x, relative to its size.
function _uncertainty(solved, P, U, Γ, b, β, x, f)::Real
    rng, T = Xoshiro(2), eltype(x)
    eb = abs.(b) .+ abs.(P) * abs.(x) .+ abs.(U) * abs.(f)
    eβ = abs.(β) .+ abs.(U') * abs.(x) .+ abs.(Γ) * abs.(f)
    return maximum(1:3) do _
        Δx, _ = solved(eb .* randn(rng, T, size(eb)),
                       eβ .* randn(rng, T, size(eβ)))
        eps(real(T)) * _relative(Δx, x)
    end
end

# The largest of the columns' norms of Δx beside those of x.
_relative(Δx::Matrix, x::Matrix) =
    maximum(norm.(eachcol(Δx)) ./
            max.(norm.(eachcol(x)), floatmin(real(eltype(x)))))

# Powers of two s that bring the rows of |s_i K_ij s_j| to sums near one. (By
# their largest entries the scaling would not be unique: where one row of D is
# light, all the forces could be scaled to that row alone, which cannot tell
# them apart.)
function _equilibrating(K::Matrix{T})::Vector where {T}
    A = Float64.(abs.(K))
    s = ones(size(K, 1))
    for _ in 1:1000
        sums = s .* (A * s)
        all(sum -> sum == 0 || 9 / 10 <= sum <= 11 / 10, sums) && break
        s ./= sqrt.(ifelse.(sums .== 0, 1.0, sums))
    end
    return ldexp.(one(real(T)), exponent.(s))
end

# =============================================================================
# Helpers
# =============================================================================

# The linear part in twice the precision, and the diagonal's entries.
_linear(q::Quadratic{T}) where {T} =
    q.b === nothing ? zeros(Quadratics._extendedType(T), q.n) :
    Quadratics._extendedType(T).(q.b)
_diagonal(q::Quadratic{T}) where {T} =
    q.D === nothing ? zeros(real(T), q.n) : q.D.diag

# How heavy each column is: what the core puts on a unit vector along it.
function _weights(U::AbstractMatrix, C::AbstractMatrix)::Vector
    lengths = norm.(eachcol(U))
    return lengths .* (abs.(C) * lengths)
end

# The power of two next above ν, which brings a column of that norm to one
# in [1/2, 1).
_powerAbove(ν::Real) = ldexp(one(ν), exponent(ν) + 1)

# u = Ra + left in twice the precision, by least squares in the working one,
# where R = QS to its rounding, repeated on what they leave until that
# settles.
function _covered((; R, Q, S)::NamedTuple, u::Vector{TE})::Tuple where {TE}
    a, left = zeros(TE, size(R, 2)), u
    isempty(a) && return a, left
    for _ in 1:8
        more = UpperTriangular(S) \ (Q' * eltype(Q).(left))
        a = a .+ more
        left = u .- R * a
        norm(more) <= eps(real(TE)) * norm(a) && break
    end
    return a, left
end

# The columns kept with v behind them, at a norm in [1/2, 1), and the power
# of two that v was divided by.
function _joined((; R, Q, S)::NamedTuple, v::Vector)::Tuple
    scale = _powerAbove(norm(v))
    v = v ./ scale
    w = eltype(Q).(v)
    s = Q' * w
    q = w .- Q * s
    more = Q' * q                                   # (once more, for Q'Q = I)
    q .-= Q * more
    ν = norm(q)
    S = [S s.+more; zeros(eltype(S), 1, size(S, 2)) ν]
    return (R = [R v], Q = [Q q ./ ν], S = S), scale
end

# W = LΔLᴴ and F = Lη + F′ for a Hermitian W, the largest pivot first: of one
# column, or of two, which are rotated so that Δ is diagonal, where the
# largest entry stands off the diagonal (Bunch and Parlett). An entry that is
# zero to the rounding of its `terms`, those of the elimination with them,
# ends its column. F is left with F′, what W does not reach.
function _factored!(W::Matrix{TE}, F::Vector{TE}, terms::Matrix
                    )::Tuple where {TE}
    L, Δ, η = zeros(TE, length(F), 0), real(TE)[], TE[]
    left = collect(eachindex(F))
    while !isempty(left)
        K = _pivot(W, left)
        setdiff!(left, K)
        B = (W[K, K] + W[K, K]') / 2
        if any(abs.(B) .> NOTHING * eps(real(TE)) .* terms[K, K])
            λ, V = _diagonal(B)
            l, y = W[:, K] * V ./ transpose(λ), V' * F[K]
            l[K, :] .= V                    # (to the last bit, for F = Lη + F′)
            W .-= l .* transpose(λ) * l'
            terms .+= abs.(l) .* abs.(transpose(λ)) * abs.(l')
            F .-= l * y
            F[K] .= 0
            L = [L l]
            append!(Δ, λ)
            append!(η, y)
        end
        W[K, :] .= 0
        W[:, K] .= 0
    end
    return L, Δ, η
end

# The columns of the next pivot among those left.
function _pivot(W::Matrix, left::Vector{Int})::Vector{Int}
    i = left[argmax([abs(W[k, k]) for k in left])]
    most, K = zero(real(eltype(W))), [i]
    for l in left, k in left
        k < l && abs(W[k, l]) > most && ((most, K) = (abs(W[k, l]), [k, l]))
    end
    return abs(W[i, i]) >= (1 + sqrt(17)) / 8 * most ? [i] : K
end

# B = V Λ Vᴴ for a Hermitian B of order one or two, by a rotation.
function _diagonal(B::Matrix{TE})::Tuple where {TE}
    size(B, 1) == 1 && return [real(B[1, 1])], ones(TE, 1, 1)
    a, b, c = real(B[1, 1]), B[1, 2], real(B[2, 2])
    size_ = abs(b)
    phase = conj(b / size_)
    τ = (c - a) / (2 * size_)
    t = (τ < 0 ? -1 : 1) / (abs(τ) + sqrt(1 + τ^2))
    cosine = 1 / sqrt(1 + t^2)
    sine = t * cosine
    return [a - t * size_, c + t * size_],
           TE[cosine sine; -sine*phase cosine*phase]
end

end
