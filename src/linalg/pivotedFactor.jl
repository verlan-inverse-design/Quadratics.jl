# The factorization of a group's core, H = QΛQᴴ on the host, accurate to the
# sizes of its entries (developer notes §6, and §9, "The core's
# factorization"): Bunch and Parlett's elimination with complete pivoting
# and the magnitudes of the terms carried along, LAPACK's by blocks where
# every pivot is resolved, and the measure of how far the terms of a pivot
# cancel (§6, "The core where its terms cancel").

# A factorization H = QΛQᴴ of a Hermitian matrix on the host, accurate to
# the sizes of its entries rather than to ε‖H‖, with only the values it
# resolves: Bunch and Parlett's symmetric elimination with complete pivoting,
# H = Σₛ ℓₛδₛℓₛᴴ + S. Each step takes a 1 × 1 pivot, the largest diagonal
# entry of the Schur complement S, when it is at least α times S's largest
# off-diagonal entry, and otherwise the 2 × 2 pivot at that entry,
# diagonalized (`_accurateEigen2`); the last two rows are diagonalized as one
# 2 × 2 block. Every entry of S carries the magnitude of the terms it was
# formed from (the entries of H their own), and an entry at or below
# `tolerance` times its magnitude is zero to its rounding and set to zero:
# the elimination stops where S is zero, and the last block's smaller value
# is kept only when its determinant, formed to relative accuracy
# (`_determinant2`), is resolved the same way. Returns (Λ, Q), the values in
# nondecreasing order and Q m × p (developer notes §6).
#
# S and its magnitudes M are lower triangles. A step's pivots are swapped to
# their first rows and columns, which it then leaves, so that its one pass
# runs down contiguous columns: O(m³/3) in all (developer notes §9, "The
# core's factorization"). An entry's size is |re| + |im| wherever only its
# order matters (`_size1`): the modulus does not vectorize.
function _pivotedFactor(H::AbstractMatrix{T},
                        tolerance::Real)::Tuple{Vector, Matrix{T}} where {T}
    values, Q, _ = _pivotedElimination(H, tolerance)
    kept = _keptValues(values)
    return values[kept], Q[:, kept]
end

# The values that a factorization keeps, in nondecreasing order.
function _keptValues(values::Vector)::Vector{Int}
    kept = findall(_invertible, values)
    return kept[sortperm(values[kept])]
end

# That factorization with a vector along: c = Qz + ρ, as (Λ, Q, z, ρ), by
# forward substitution in the order of the pivots, Q being block lower
# triangular on their rows with the pivots' rotations on its diagonal. ρ is
# what the kept columns do not reach, an entry at or below `tolerance`
# times the magnitude of its terms being zero.
function _pivotedFactor(H::AbstractMatrix{T}, c::AbstractVector{T},
                        tolerance::Real)::Tuple where {T}
    values, Q, rows = _pivotedElimination(H, tolerance)
    m = length(values)
    z, ρ, magnitudes = zeros(T, m), Vector{T}(c), abs.(c)
    function without!(j::Integer)::Nothing            # ρ ← ρ − Q_j z_j
        iszero(z[j]) && return nothing
        ρ .-= view(Q, :, j) .* z[j]
        magnitudes .+= abs.(view(Q, :, j)) .* abs(z[j])
        return nothing
    end
    s = 1
    while s <= m
        # (A pivot pair's columns meet on its first row; a column of zeros
        # is one the elimination did not reach.)
        pivots = s < m && !iszero(Q[rows[s], s+1]) ? (s:s+1) : (s:s)
        at = rows[pivots]
        z[pivots] .= Q[at, pivots]' * ρ[at]
        foreach(without!, pivots)
        s = last(pivots) + 1
    end
    kept = _keptValues(values)
    for j in setdiff(1:m, kept)                       # (the others go back)
        ρ .+= view(Q, :, j) .* z[j]
    end
    ρ[abs.(ρ) .<= tolerance .* magnitudes] .= 0
    return values[kept], Q[:, kept], z[kept], ρ
end

# The elimination of `_pivotedFactor`: every pivot's value, zero for one
# that is not resolved, the columns of Q that belong to them (zero from
# where S is) and the rows of H in the order they were taken. By blocks where
# H is large and every pivot is resolved (`_blockedElimination`).
#
# With them, how far the terms that a pivot was summed from exceed what is
# left of it, the largest such ratio over the pivots and over the rows that
# the elimination does not reach; of a pivot pair, the larger value against
# the terms of its three entries and the smaller, the determinant over the
# larger, against the determinant's terms over it (`_termsOver`). An entry
# of H that is stored is no sum and has no rounding, so that it counts with
# no terms until a pivot brings it some. `magnitudes`: the sizes of the terms
# that H's entries were formed from, where H is itself a sum, with `stored`
# true for the entries that are one term all the same; `beside`: for each
# row of H what stands beside a pivot on it, added to what is left (nothing
# for nothing). Times ε, the ratio is what the working precision may have
# lost of what H holds there (a core on its columns' basis, `_cancels`,
# src/solve/columnBasis.jl).
function _pivotedElimination(H::AbstractMatrix{T}, tolerance::Real;
                             magnitudes::Union{Nothing,
                                               AbstractMatrix} = nothing,
                             stored::Union{Nothing, AbstractMatrix} = nothing,
                             beside::Union{Nothing, AbstractVector} = nothing
                             )::Tuple{Vector, Matrix{T}, Vector{Int},
                                      Real} where {T}
    RealT = real(T)
    tolerance = RealT(tolerance)
    m = size(H, 1)
    if T <: LinearAlgebra.BlasFloat && m >= _BLOCKED_ORDER
        blocked = _blockedElimination(H, tolerance, magnitudes, stored,
                                      beside)
        blocked === nothing || return blocked
    end
    S = Matrix{T}(H)
    # The magnitudes of S's terms, and what of them is a stored entry's, by
    # H's rows: the rest was summed.
    M = Matrix{RealT}(magnitudes === nothing ? abs.(S) : magnitudes)
    whole = _storedTerms(M, magnitudes, stored)
    α = _bunchKaufmanα(RealT)
    values, Q = zeros(RealT, m), zeros(T, m, m)
    rows = collect(1:m)                  # the rows of H that S's stand for
    largest = [_largestBelow(S, y) for y in 1:m]
    L = zeros(T, m, 2)
    cancelled = zero(RealT)
    summed(x, y) = M[x, y] - whole[rows[x], rows[y]]
    s = 1                                # S's first row left
    while s <= m - 2
        d = _argmax(x -> abs(real(S[x, x])), s:m)
        j = _argmax(y -> largest[y], s:m-1)   # S's largest off-diagonal entry
        iszero(S[d, d]) && iszero(largest[j]) && break           # S is zero
        if abs(real(S[d, d])) >= α * largest[j]
            _swapRows!(S, M, rows, s, s, d)
            values[s], Q[rows[s], s] = real(S[s, s]), one(T)
            G = S[:, s:s]
            pivots = s:s
            cancelled = max(cancelled,
                            _termsOver(summed(s, s), abs(values[s]), beside,
                                       rows[s]))
        else
            i = _argmax(x -> _size1(S[x, j]), j+1:m)
            _swapRows!(S, M, rows, s, s, j)
            _swapRows!(S, M, rows, s, s + 1, i)
            pair = (real(S[s, s]), real(S[s+1, s+1]), S[s+1, s])
            W = _pivotPair!(values, Q, S, rows, s)
            G = S[:, s:s+1] * W
            pivots = s:s+1
            cancelled = max(cancelled,
                            _termsOver((summed(s, s), summed(s + 1, s + 1),
                                        summed(s + 1, s)), pair, values,
                                       beside, rows, s))
        end
        # S = [W; G μ⁻¹] μ [W; G μ⁻¹]ᴴ + S′ on the pivots and the rest, with
        # G = S_rest,pivots W and S′ = S_rest,rest − G μ⁻¹ Gᴴ.
        s = last(pivots) + 1
        for (t, pivot) in enumerate(pivots), x in s:m
            Q[rows[x], pivot] = L[x, t] = G[x, t] / values[pivot]
        end
        _schurStep!(S, M, largest, G, L, abs.(L), s, tolerance)
    end
    if s == m - 1
        a, c, ξ = real(S[s, s]), real(S[m, m]), conj(S[m, s])
        _pivotPair!(values, Q, S, rows, s)
        # The determinant against its error to first order in the entries'
        # errors, at the scale `_accurateEigen2` forms it at.
        e = iszero(ξ) ? 0 : _scaleExponent(a, c, ξ)
        a′, c′, ξ′ = _atScale(a, e), _atScale(c, e), _atScale(ξ, e)
        if !iszero(ξ) && abs(_determinant2(a′, c′, ξ′)) <=
           tolerance * (abs(c′) * _atScale(M[s, s], e) +
                        abs(a′) * _atScale(M[m, m], e) +
                        2 * abs(ξ′) * _atScale(M[m, s], e))
            values[abs(values[s]) < abs(values[m]) ? s : m] = zero(RealT)
        end
        cancelled = max(cancelled,
                        _termsOver((summed(s, s), summed(m, m), summed(m, s)),
                                   (a, c, ξ), values, beside, rows, s))
    elseif s == m
        values[m], Q[rows[m], m] = real(S[m, m]), one(T)
        cancelled = max(cancelled, _termsOver(summed(m, m), abs(values[m]),
                                              beside, rows[m]))
    else                                 # (the rows that S is zero on)
        for x in s:m
            cancelled = max(cancelled, _termsOver(summed(x, x), zero(RealT),
                                                  beside, rows[x]))
        end
    end
    return values, Q, rows, cancelled
end

# What of the magnitudes M of H's entries is a stored entry's, and so no
# sum's (`_pivotedElimination`): all of them where H is given as it is
# stored (no `magnitudes`), and otherwise those of the entries marked
# `stored`.
function _storedTerms(M::Matrix, magnitudes, stored)::Matrix
    magnitudes === nothing && return copy(M)
    stored === nothing && return zero(M)
    return M .* stored
end

# How far the terms that a pivot on `row` of H was summed from exceed what is
# `left` of it and what stands beside it there (`_pivotedElimination`); zero
# for no terms.
function _termsOver(terms::Real, left::Real, beside, row::Integer)::Real
    iszero(terms) && return zero(terms)
    return terms / (left + (beside === nothing ? zero(left) : beside[row]))
end
# The same for the pivot pair [a ξ; conj(ξ) c] on S's rows s and s + 1, of
# the given values and with the `terms` of a, c and ξ: the larger value
# against the terms of the three entries, and the smaller, which is the
# determinant ac − |ξ|² over the larger (`_accurateEigen2`), against the
# determinant's terms over it, to first order in the entries'. What stands
# beside is the lesser of the two rows'.
function _termsOver(terms::NTuple{3, Real}, (a, c, ξ)::Tuple,
                    values::Vector, beside, rows::Vector{Int},
                    s::Integer)::Real
    of_a, of_c, of_ξ = terms
    all(iszero, terms) && return zero(of_a)
    stands = beside === nothing ? zero(of_a) :
             min(beside[rows[s]], beside[rows[s+1]])
    small, large = minmax(abs(values[s]), abs(values[s+1]))
    entries = (of_a + of_c + 2 * of_ξ) / (large + stands)
    iszero(large) && return entries
    determinant = (abs(c) / large) * of_a + (abs(a) / large) * of_c +
                  2 * (abs(ξ) / large) * of_ξ
    return max(entries, determinant / (small + stands))
end

# The order from which the elimination is LAPACK's, in the types it has: about
# where that takes half the time (developer notes §9, "The core's
# factorization").
const _BLOCKED_ORDER = 48

# The same elimination by LAPACK's, which works by blocks of columns. Its rook
# pivoting bounds the factor's entries as complete pivoting does (Ashcraft,
# Grimes and Lewis 1998), so that it too is accurate to the sizes of H's
# entries; but it goes on with whatever a cancellation leaves. So this
# returns nothing where a pivot is within `tolerance` of the terms that it
# was formed from, |h_kk| + Σₛ|q_ks|²|λₛ| over the pivots before it, and what
# is zero is decided by the elimination above.
function _blockedElimination(H::AbstractMatrix{T}, tolerance::Real,
                             magnitudes = nothing, stored = nothing,
                             beside = nothing
                             )::Union{Nothing, Tuple} where {T}
    F = _factorLBLt(LapackBackend(), H; rook = true)
    (; L, d, s, p) = F
    sizes = magnitudes === nothing ? H : magnitudes
    values, terms = copy(d), abs.(real.(diag(sizes)))[p]
    # The terms that an entry was summed from: its own unless it is stored,
    # and what the pivots before it brought (for one off the diagonal at
    # most the geometric mean of what they brought its two rows).
    given = copy(terms)
    own(i, j) = magnitudes === nothing ||
                (stored !== nothing && stored[i, j]) ? zero(real(T)) :
                abs(sizes[i, j])
    summed(j) = own(p[j], p[j]) + (terms[j] - given[j])
    cancelled = zero(real(T))
    for (k, order) in _lbltBlocks(F)
        block = k:k+order-1
        across = order == 1 ? zero(real(T)) : abs(sizes[p[k+1], p[k]])
        resolved = order == 1 ? abs(d[k]) > tolerance * terms[k] :
                   abs(s[k]) > tolerance * (max(terms[k], terms[k+1]) +
                                            across)
        resolved || return nothing
        if order == 2
            values[block], W = _pivotPair(d[k], d[k+1], conj(s[k]))
            L[:, block] = L[:, block] * W
            between = own(p[k+1], p[k]) +
                      sqrt((terms[k] - given[k]) * (terms[k+1] - given[k+1]))
            cancelled = max(cancelled,
                            _termsOver((summed(k), summed(k + 1), between),
                                       (d[k], d[k+1], s[k]), values, beside,
                                       p, k))
        else
            cancelled = max(cancelled, _termsOver(summed(k), abs(values[k]),
                                                  beside, p[k]))
        end
        for j in block
            weight = abs(values[j])
            @inbounds @simd for x in k+order:length(d)
                terms[x] += abs2(L[x, j]) * weight
            end
        end
    end
    return values, L[invperm(p), :], p, cancelled
end

# The pivot pair on S's rows s and s + 1 (`_pivotedFactor`): its values and
# its rotation W into the factorization's, on the rows of H that S's stand
# for. Returns W.
function _pivotPair!(values::Vector, Q::Matrix{T}, S::Matrix{T},
                     rows::Vector{Int}, s::Integer)::Matrix{T} where {T}
    values[s:s+1], W = _pivotPair(real(S[s, s]), real(S[s+1, s+1]),
                                  conj(S[s+1, s]))
    Q[rows[s:s+1], s:s+1] .= W
    return W
end

# An entry's size up to a factor of √2, by operations that vectorize.
_size1(x::Real)::Real = abs(x)
_size1(z::Complex)::Real = abs(real(z)) + abs(imag(z))

# Where f is largest over a range, the first such place; an f that is not a
# number is never chosen before one that is.
function _argmax(f, range::AbstractUnitRange)::Int
    at, largest = first(range), f(first(range))
    for i in range
        value = f(i)
        (value > largest || (isnan(largest) && !isnan(value))) &&
            ((at, largest) = (i, value))
    end
    return at
end

# The largest size below the diagonal of S's column y (`_pivotedFactor`).
function _largestBelow(S::Matrix{T}, y::Integer)::real(T) where {T}
    largest = zero(real(T))
    @inbounds @simd for x in y+1:size(S, 1)
        value = _size1(S[x, y])
        largest = @fastmath max(largest, value)
    end
    return largest
end

# Swap the rows and columns p ≤ q of the Hermitian S, whose lower triangle
# from row s on is stored, of its magnitudes M, and what they stand for.
function _swapRows!(S::Matrix, M::Matrix, rows::Vector{Int}, s::Integer,
                    p::Integer, q::Integer)::Nothing
    p == q && return nothing
    rows[p], rows[q] = rows[q], rows[p]
    for A in (S, M)
        for y in s:p-1
            A[p, y], A[q, y] = A[q, y], A[p, y]
        end
        A[p, p], A[q, q] = A[q, q], A[p, p]
        for x in p+1:q-1
            A[x, p], A[q, x] = conj(A[q, x]), conj(A[x, p])
        end
        A[q, p] = conj(A[q, p])
        for x in q+1:size(A, 1)
            A[x, p], A[x, q] = A[x, q], A[x, p]
        end
    end
    return nothing
end

# One elimination step of `_pivotedFactor` on the rows from s on: the lower
# triangle of the Schur complement S − LGᴴ, L = Gμ⁻¹, over S's, its
# magnitudes, M plus those of the terms, over M's (`B` holds the |Lₓₜ|), its
# unresolved entries zero, and each column's largest size below the diagonal.
function _schurStep!(S::Matrix{T}, M::Matrix, largest::Vector, G::Matrix{T},
                     L::Matrix{T}, B::Matrix, s::Integer,
                     tolerance::Real)::Nothing where {T}
    m = size(S, 1)
    resolved(value, magnitude) =
        ifelse(_size1(value) <= tolerance * magnitude, zero(T), value)
    for y in s:m
        if size(G, 2) == 1
            g, a = conj(G[y, 1]), abs(G[y, 1])
            @inbounds @simd ivdep for x in y:m
                M[x, y] += B[x, 1] * a
                S[x, y] = resolved(S[x, y] - L[x, 1] * g, M[x, y])
            end
        else
            g₁, g₂ = conj(G[y, 1]), conj(G[y, 2])
            a₁, a₂ = abs(g₁), abs(g₂)
            @inbounds @simd ivdep for x in y:m
                M[x, y] += B[x, 1] * a₁ + B[x, 2] * a₂
                S[x, y] = resolved(S[x, y] - (L[x, 1] * g₁ + L[x, 2] * g₂),
                                   M[x, y])
            end
        end
        S[y, y] = real(S[y, y])
        largest[y] = _largestBelow(S, y)
    end
    return nothing
end

# Whether a core value can be kept: nonzero, with a finite reciprocal, its
# entry −1/Λᵢ in the bordered systems.
_invertible(value::Real)::Bool = !iszero(value) && isfinite(inv(value))
