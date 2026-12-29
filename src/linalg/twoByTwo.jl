# Kernels on a Hermitian 2 × 2 block [a ξ; conj(ξ) c]: its eigendecomposition
# as a Jacobi rotation, the same with both values to relative accuracy, the
# determinant without cancellation, and the pivoting constant by which a
# 2 × 2 pivot is chosen over a 1 × 1.

# The eigendecomposition of the Hermitian [a ξ; conj(ξ) c] (a, c real), as a
# 2 × 2 Jacobi rotation: with ξ = |ξ|φ (|φ| = 1) and τ = (c − a)/(2|ξ|), t the
# smaller root of t² + 2τt − 1 = 0 gives the eigenvalues a − t|ξ| and c + t|ξ|
# (Rutishauser's formulas), and the eigenvectors
# Q = [cs sn; −conj(φ)sn conj(φ)cs], cs = 1/√(1 + t²), sn = t·cs.
# Returns (μ₁, μ₂, cs, sn, φ).
function _eigen2(a::RealT, c::RealT,
                 ξ::T)::Tuple{RealT, RealT, RealT, RealT, T} where {RealT<:Real,
                                                                   T<:Number}
    h = abs(ξ)
    iszero(h) && return (a, c, one(RealT), zero(RealT), one(T))
    # ξ/h is a unit phase to rounding unless ξ is subnormal, where its few
    # significant bits would leave |φ| ≠ 1 and Q not unitary.
    φ = h >= floatmin(RealT) ? ξ / h : _unitPhase(ξ)
    τ = (c - a) / (2h)
    t = (τ >= 0 ? one(RealT) : -one(RealT)) / (abs(τ) + sqrt(1 + τ^2))
    cs = 1 / sqrt(1 + t^2)
    return (a - t * h, c + t * h, cs, t * cs, φ)
end

# The eigendecomposition of the Hermitian [a ξ; conj(ξ) c] as `_eigen2`'s,
# with both values to relative accuracy: the larger in magnitude from the
# rotation, and the other as det/λ, the determinant ac − |ξ|² formed by
# Kahan's fused multiply–adds (`_determinant2`) at a power-of-two scale where
# it neither overflows nor underflows. The rotation's c + t|ξ| is accurate
# only to ε|c| where it cancels; det/λ, to a few ε of itself.
function _accurateEigen2(a::RealT, c::RealT,
                         ξ::T)::Tuple{RealT, RealT, RealT, RealT,
                                      T} where {RealT<:Real, T<:Number}
    μ₁, μ₂, cs, sn, φ = _eigen2(a, c, ξ)
    iszero(ξ) && return (μ₁, μ₂, cs, sn, φ)            # exact
    e = _scaleExponent(a, c, ξ)
    det = _determinant2(_atScale(a, e), _atScale(c, e), _atScale(ξ, e))
    if abs(μ₁) >= abs(μ₂)
        μ₂ = ldexp(det / _atScale(μ₁, e), e)
    else
        μ₁ = ldexp(det / _atScale(μ₂, e), e)
    end
    return μ₁, μ₂, cs, sn, φ
end

# The pivot pair [a ξ; conj(ξ) c] = W μ Wᴴ: its values μ and its rotation W.
function _pivotPair(a::RealT, c::RealT, ξ::T
                    )::Tuple{Vector{RealT}, Matrix{T}} where {RealT<:Real,
                                                              T<:Number}
    μ₁, μ₂, cs, sn, φ = _accurateEigen2(a, c, ξ)
    return [μ₁, μ₂], T[cs sn; -conj(φ)*sn conj(φ)*cs]
end

# Bunch and Kaufman's pivoting constant, (1 + √17)/8: it minimizes the bound
# on element growth per step.
(_bunchKaufmanα(::Type{RealT})::RealT) where {RealT} = (1 + sqrt(RealT(17))) / 8

# x/|x|, a complex phase loses orthogonality there (developer notes §8).
_unitPhase(x::Real)::Real = sign(x)
_unitPhase(z::Complex)::Complex = cis(angle(z))
# In Float64's extended type, whose arctangent goes through BigFloat: the
# quotient, of z brought to the scale of one by a power of two, where its
# modulus is not subnormal.
function _unitPhase(z::Complex{Twice64})::Complex{Twice64}
    largest = max(abs(real(z)), abs(imag(z)))
    (iszero(largest) || !isfinite(largest)) &&
        return iszero(largest) ? one(z) : complex(Twice64(NaN))
    w = _atScale(z, exponent(largest))
    return w / abs(w)
end

# The exponent of the largest entry of [a ξ; conj(ξ) c] (ξ ≠ 0), and x·2⁻ᵉ,
# exact unless it underflows.
_scaleExponent(a::Real, c::Real, ξ::Number)::Int =
    exponent(max(abs(a), abs(c), abs(ξ)))
_atScale(x::Real, e::Integer)::Real = ldexp(x, -e)
_atScale(z::Complex, e::Integer)::Complex =
    complex(ldexp(real(z), -e), ldexp(imag(z), -e))

# The determinant ac − |ξ|² of the Hermitian [a ξ; conj(ξ) c] by Kahan's
# fused multiply–adds: the rounding error of each square, exact by an fma, is
# added back after ac − |ξ|² is formed with one rounding, so the result is
# accurate to a few ε of itself however much ac and |ξ|² cancel.
function _determinant2(a::RealT, c::RealT, ξ::Real)::RealT where {RealT<:Real}
    w = ξ * ξ
    e = fma(-ξ, ξ, w)                                  # w − ξ², exactly
    return fma(a, c, -w) + e
end

function _determinant2(a::RealT, c::RealT,
                       ξ::Complex)::RealT where {RealT<:Real}
    x, y = real(ξ), imag(ξ)
    wx, wy = x * x, y * y
    ex, ey = fma(-x, x, wx), fma(-y, y, wy)            # wx − x², wy − y²
    large, small = max(wx, wy), min(wx, wy)
    w = large + small
    ew = small - (w - large)                           # wx + wy − w, exactly
    return fma(a, c, -w) + ((ex + ey) - ew)
end
