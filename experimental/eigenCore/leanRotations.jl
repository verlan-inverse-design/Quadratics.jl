# The package's rotations with less arithmetic and the same bits, and the
# eigenvectors of a few eigenvalues from recorded rotations: two of the
# changes that the review of a definite check's path proposes (this
# folder's README), written to be measured beside `_jacobi!`
# (src/linalg/julia.jl) and `_accumulatedVectors`, whose signatures they
# have.
#
# `jacobi!` is `_jacobi!` line for line but for two things, neither of
# which changes a bit of H, of V or of the rotations recorded:
#
# - The rows p and q of H after a rotation are the mirror of its columns p
#   and q outside the 2 × 2 block of the pair. `_jacobi!` forms them again
#   by the same products: for k outside the pair, the new H[p, k] is
#   conj(J₁₁)H[p, k] + conj(J₂₁)H[q, k], which with H Hermitian to the bit
#   is the conjugate of the new H[k, p] = H[k, p]J₁₁ + H[k, q]J₂₁, product
#   by product (a product and a sum of two do not depend on their terms'
#   order, in a double word either, and conjugation is exact). So the rows
#   are copied, and the block alone, k = p and k = q, is formed as it was.
#   That is a quarter to a third of a rotation's arithmetic without the
#   vectors, 4n of its 8n products.
# - Whether a pair is skipped, |a_pq| ≤ ε√(|a_pp||a_qq|), is decided in
#   Float64 wherever it is not within a factor of two of the threshold, by
#   the entries' leading words: the test as it is takes a square root in
#   the extended type for every pair of every sweep, the last sweep's too,
#   which only tests. Within the factor of two, and where the leading
#   words' product is not a normal number, the test is `_jacobi!`'s own.
#
# `vectorsOf` gives the eigenvectors of chosen eigenvalues from recorded
# rotations (the restructuring's stage 2): the rotations' product applied
# to a unit vector, from the last rotation back, four products a rotation
# for each vector where `_accumulatedVectors` takes 4n for all n of them.
# A count's readings take two (`_wallReadings`: the least eigenvalue's and
# that of the eigenvalue nearest zero). They are the accumulated vectors'
# columns to rounding, not to the bit: the products are taken in another
# order.
module LeanRotations

using LinearAlgebra
import Quadratics
using Quadratics: _unitPhase

# Whether the pair of magnitude `magnitude` between diagonal entries of
# magnitudes a and b is skipped, where Float64 decides it: true, false, or
# nothing for the test in the entries' own type. `tiny` is the magnitude
# below which a rotation is noise.
function skippedInDouble(magnitude::Real, a::Real, b::Real, ε::Float64,
                         tiny::Float64)::Union{Nothing, Bool}
    m, d = Float64(magnitude), Float64(a) * Float64(b)
    (1e-200 < d < 1e200 && isfinite(m)) || return nothing
    threshold = ε * sqrt(d)
    threshold > 1e-290 || return nothing
    m > 2 * threshold && m > 2 * tiny && return false
    m < threshold / 2 && return true
    return nothing
end

"""
    jacobi!(H, V, maxSweeps[, rotations])

`Quadratics._jacobi!` with the rows mirrored and the skip test decided in
Float64 where it can be: the same H, V and recorded rotations, bit for bit.
"""
function jacobi!(H::AbstractMatrix, V::Union{Nothing, AbstractMatrix},
                 maxSweeps::Integer, rotations = nothing)::Nothing
    n = size(H, 1)
    T = eltype(H)
    RealT = real(T)
    tiny = floatmin(RealT) / eps(RealT)       # below this, a rotation is noise
    ε, tinyInDouble = Float64(eps(RealT)), Float64(tiny)
    converged = false
    for sweep in 1:maxSweeps
        rotated = false
        for p in 1:n-1, q in p+1:n
            magnitude = abs(H[p, q])
            app, aqq = abs(real(H[p, p])), abs(real(H[q, q]))
            quick = skippedInDouble(magnitude, app, aqq, ε, tinyInDouble)
            if quick === nothing
                diagonals = app * aqq
                scale = isfinite(diagonals) ? sqrt(diagonals) :
                        sqrt(app) * sqrt(aqq)
                (magnitude <= eps(RealT) * scale || magnitude < tiny) &&
                    continue
            elseif quick
                continue
            end
            rotated = true
            e = _unitPhase(H[p, q])                  # ±1 when real
            τ = (real(H[q, q]) - real(H[p, p])) / (2 * magnitude)
            t = abs(τ) > inv(sqrt(eps(RealT))) ? inv(2τ) :
                (τ >= 0 ? one(RealT) : -one(RealT)) /
                (abs(τ) + sqrt(1 + τ^2))
            c = inv(sqrt(1 + t^2))
            s = t * c
            J11, J12, J21, J22 = T(c), T(s), -s * conj(e), c * conj(e)
            if rotations !== nothing
                push!(rotations.pairs, (p, q))
                push!(rotations.entries, (J11, J12, J21, J22))
            end
            for k in 1:n                             # columns p, q of H and V
                hp, hq = H[k, p], H[k, q]
                H[k, p], H[k, q] = hp * J11 + hq * J21, hp * J12 + hq * J22
                V === nothing && continue
                vp, vq = V[k, p], V[k, q]
                V[k, p], V[k, q] = vp * J11 + vq * J21, vp * J12 + vq * J22
            end
            for k in (p, q)                          # the pair's block
                hp, hq = H[p, k], H[q, k]
                H[p, k], H[q, k] = conj(J11) * hp + conj(J21) * hq,
                                   conj(J12) * hp + conj(J22) * hq
            end
            for k in 1:n                             # rows p, q: the mirror
                (k == p || k == q) && continue
                H[p, k], H[q, k] = conj(H[k, p]), conj(H[k, q])
            end
            H[p, q] = H[q, p] = zero(T)
            H[p, p], H[q, q] = real(H[p, p]), real(H[q, q])
        end
        if !rotated
            converged = true
            break
        end
    end
    converged || error(
        "the Jacobi eigenvalue method did not converge in $maxSweeps sweeps")
    return nothing
end

"""
    vectorsOf(rotations, wanted) -> Matrix

The eigenvectors of the eigenvalues at the places `wanted` of the sorted
order, as columns, from recorded rotations (`Quadratics._JacobiRotations`):
`_accumulatedVectors(rotations)[:, wanted]` to rounding.
"""
function vectorsOf(rotations, wanted)::Matrix
    T = eltype(eltype(rotations.entries))
    n = length(rotations.values)
    order = sortperm(rotations.values)
    X = zeros(T, n, length(wanted))
    for (c, k) in enumerate(wanted)
        X[order[k], c] = one(T)
    end
    for r in length(rotations.pairs):-1:1
        p, q = rotations.pairs[r]
        J11, J12, J21, J22 = rotations.entries[r]
        for c in axes(X, 2)
            xp, xq = X[p, c], X[q, c]
            X[p, c], X[q, c] = J11 * xp + J12 * xq, J21 * xp + J22 * xq
        end
    end
    return X
end

# VᴴW for V and W in twice double precision, real: by the package's kernel
# of a factor in double precision and columns in twice it
# (`_addTwiceTimes!`), for V's leading words, whose sums are of three
# words, and one product in double precision for V's trailing words,
# whose own rounding is ε² of the terms. A count forms S̃ = ṼᴴAṼ by
# LinearAlgebra's generic product (`_wallParts`), the dearest line of a
# check after the rotations.
function spanProduct(V::Matrix{T}, W::Matrix{T})::Matrix{T} where {T}
    T === Quadratics._extendedType(Float64) || return V' * W
    S = zeros(T, size(V, 2), size(W, 2))
    Quadratics._addTwiceTimes!(S, [V[k, i].hi for i in axes(V, 2),
                                   k in axes(V, 1)], W)
    S .+= [V[k, i].lo for i in axes(V, 2), k in axes(V, 1)] *
          [w.hi for w in W]
    return S
end

end # module
