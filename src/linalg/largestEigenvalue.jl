# The largest eigenvalue of a Hermitian matrix as a bound that is proven
# (developer notes §2, "The norm bound", and §9, "The scale of a long
# chain"): Lanczos until its Ritz value θ stalls, then the Cholesky
# factorization of μ − G with μ a little above θ, whose success says that no
# eigenvalue of G lies above μ. All of a matrix's eigenvalues cost the cube
# of its order; this costs a few products and one factorization, and on a
# matrix that is a band (the Gram matrix of a chain of blocks' columns, each
# of which meets those of its neighbours only) both are linear in the order.
# On the host, in any element type: the band's factorization is plain Julia
# (no backend factors a band), a matrix without a band goes through the
# backend.

# The order from which a Gram matrix's norm is the proven bound
# (`_gramNorm²`): below it the largest of all the eigenvalues, as before.
const _PROVEN_ORDER = 512

# How far above θ the bound is tried, μ = θ(1 + c p ε) for a matrix of order
# p: the factors c in turn, until a factorization succeeds.
const _PROVEN_MARGINS = (1, 4, 16, 64)

# The steps of Lanczos at most; it has stalled when two steps in a row have
# each moved θ by no more than `_PROVEN_STALL` ε of itself.
const _PROVEN_STEPS = 500
const _PROVEN_STALL = 4

# A bound μ on the largest eigenvalue of the Hermitian G (its lower triangle
# read), at most 64 p ε of it above Lanczos' Ritz value, proven by the
# factorization of μ − G; or nothing where none is proven: a Ritz value that
# is not finite and positive, or a factorization that fails at every margin
# (Lanczos stalled under the eigenvalue). The caller then takes the
# eigenvalues. The matrix is taken as a band where its half-band is under an
# eighth of its order.
function _provenLargest(G::AbstractMatrix)::Union{Nothing, Real}
    RealT = real(eltype(G))
    p = _checkSquare(G)
    band = _halfBand(G)
    onBand = 8 * (band + 1) <= p
    H = onBand ? G : _hermitianFromLower(G)
    times! = onBand ? (w, v) -> _bandProduct!(w, G, band, v) :
                      (w, v) -> multiply!(w, H, v)
    θ = _lanczosLargest(times!, p, eltype(G))
    isfinite(θ) && θ > 0 || return nothing
    onBand || (H .= .-H)                  # μ − G, but for its diagonal
    for c in _PROVEN_MARGINS
        μ = θ * (1 + c * p * eps(RealT))
        if !onBand
            for j in 1:p
                H[j, j] = μ - real(G[j, j])
            end
        end
        proven = onBand ? _definiteOnBand(G, band, μ) : isPositiveDefinite(H)
        proven && return μ
    end
    return nothing
end

# The half-band of G: the largest i − j of a nonzero entry of its lower
# triangle.
function _halfBand(G::AbstractMatrix)::Int
    p, band = size(G, 1), 0
    @inbounds for j in 1:p, i in p:-1:j+band+1
        if !iszero(G[i, j])
            band = i - j
            break
        end
    end
    return band
end

# w = Gv for the Hermitian G of half-band `band`, from its lower triangle.
function _bandProduct!(w::AbstractVector, G::AbstractMatrix, band::Int,
                       v::AbstractVector)::AbstractVector
    p = size(G, 1)
    fill!(w, 0)
    @inbounds for j in 1:p
        w[j] += real(G[j, j]) * v[j]
        for i in j+1:min(p, j + band)
            g = G[i, j]
            w[i] += g * v[j]
            w[j] += conj(g) * v[i]
        end
    end
    return w
end

# The largest Ritz value of Lanczos on a Hermitian operator of order p
# (`times!(w, v)` writes its product with v into w), from a fixed start and
# without reorthogonalization: at most the largest eigenvalue, but for
# rounding. It stops when it has stalled (`_PROVEN_STALL`), when the
# recurrence ends, or after `_PROVEN_STEPS` steps.
function _lanczosLargest(times!, p::Int, ::Type{T})::Real where {T}
    RealT = real(T)
    v = T.(randn(Xoshiro(2), p))
    v ./= norm(v)
    before, w = zero(v), similar(v)
    α, β = RealT[], RealT[]
    θ, still = RealT(-Inf), 0
    for step in 1:min(p, _PROVEN_STEPS)
        times!(w, v)
        push!(α, real(innerProduct(v, w)))
        w .-= α[end] .* v
        isempty(β) || (w .-= β[end] .* before)
        now = _tridiagonalLargest(α, β)
        still = abs(now - θ) <= _PROVEN_STALL * eps(RealT) * abs(now) ?
                still + 1 : 0
        θ = now
        still == 2 && break
        left = norm(w)
        (iszero(left) || !isfinite(left)) && break
        push!(β, RealT(left))
        before, v, w = v, w ./ left, before
    end
    return θ
end

# The largest eigenvalue of the symmetric tridiagonal matrix of diagonal α
# and off-diagonal β (its first length(α) − 1 entries), by bisection between
# the largest diagonal entry and Gershgorin's bound: every eigenvalue is
# under x where the pivots of the LDLᵀ factorization of the matrix less x
# are all negative.
function _tridiagonalLargest(α::Vector{RealT},
                             β::Vector{RealT})::RealT where {RealT<:Real}
    k = length(α)
    k == 1 && return α[1]
    off(i) = 1 <= i < k ? abs(β[i]) : zero(RealT)
    low = maximum(α)
    high = maximum(α[i] + off(i - 1) + off(i) for i in 1:k)
    function allUnder(x)::Bool
        d = α[1] - x
        for i in 2:k
            d < 0 || return false
            d = (α[i] - x) - β[i-1] * (β[i-1] / d)
        end
        return d < 0
    end
    while true
        middle = low + (high - low) / 2
        (middle <= low || middle >= high) && return high
        allUnder(middle) ? (high = middle) : (low = middle)
    end
end

# Whether μ − G is positive definite, for the Hermitian G of half-band
# `band` (its lower triangle read): by its Cholesky factorization on the
# band, L[i − j + 1, j] holding the factor's entry (i, j).
function _definiteOnBand(G::AbstractMatrix{T}, band::Int,
                         μ::Real)::Bool where {T}
    p = size(G, 1)
    L = zeros(T, band + 1, p)
    @inbounds for j in 1:p
        d = μ - real(G[j, j])
        for k in max(1, j - band):j-1
            d -= abs2(L[j-k+1, k])
        end
        isfinite(d) && d > 0 || return false
        root = sqrt(d)
        L[1, j] = root
        for i in j+1:min(p, j + band)
            s = -G[i, j]
            for k in max(1, i - band):j-1
                s -= L[i-k+1, k] * conj(L[j-k+1, k])
            end
            L[i-j+1, j] = s / root
        end
    end
    return true
end
