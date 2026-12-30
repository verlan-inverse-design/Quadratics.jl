# The merged solve: the count at a point and its certificate.

# The count of A's negative eigenvalues at the point (on the equalities'
# subspace): those of I + Ŝ and of the raised rows' K, each by the
# package's inertia in the wide type (`hermitianInertia`); none of I + Ŝ
# where its Cholesky factorization in the working precision went through.
# Not certified (`_certifiedPointCount` is).
function _pointCount(point::_FactoredPoint)::Int
    small = point.small
    count = small.definite ? 0 : hermitianInertia(_wideSystem(small))[2]
    point.correction === nothing && return count
    return count + hermitianInertia(point.correction.K)[2]
end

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
# experimental/columnFactor's `_certifiedPointCount`). G − RᴴR is bounded by its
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
function _certifiedPointCount(point::_FactoredPoint{T, RealT, TW}
                        )::Tuple{Union{Nothing, Int}, Float64
                                 } where {T, RealT, TW}
    (; setup, d, d̂, raised, small, form) = point
    # (Not in the basis of a pointwise factorization: the rounding of the
    # columns brought into it is not in the bound.)
    (setup.rung === :basis && form !== nothing &&
     point.pointwise === nothing) || return nothing, Inf
    u, uw = _unitRoundoff(T), _wideRoundoff(TW)
    n, p, k, s = setup.n, setup.p, size(setup.QE, 2), length(raised)
    m = k - p
    scaled = setup.QE ./ sqrt.(d̂)
    N = _onHost(multiply(scaled', scaled))
    dS, d̂S = _entriesAt(d, raised), _entriesAt(d̂, raised)
    G = Matrix(_gatheredRows(setup.QE, raised)') ./ transpose(d̂S)
    gram = [N G; G' Matrix(Diagonal(inv.(d̂S)))]
    R, definite = _upperCholesky(gram)
    definite || return nothing, Inf
    margin = 1 + 1e-6
    # |G − RᴴR| entry by entry, G the Gram matrix of the exact Q_⋆: with
    # P = |X̃|ᴴ|X̃|, X̃ = D̂^(-1/2)[Q_E E_S], and M = |T_E||T_E⁻¹| on the
    # columns of Q_E (a row of Q_E is within γ_k|q||T_E||T_E⁻¹| of Q_⋆'s),
    # γ_k(MᴴP + PM) + γ_k²MᴴPM + γ_{n+4}P + γ_{k+s+1}|Rᴴ||R|.
    absX = abs.(scaled)
    P = [_onHost(multiply(absX', absX)) abs.(G);
         abs.(G)' Matrix(Diagonal(inv.(d̂S)))]
    P = margin * (1 + _γ(n + 2, u)) .* Float64.(P)
    M = zeros(k + s, k + s)
    if k > 0
        inverse = solveTriangular(setup.TE, Matrix{T}(I, k, k); upper = true)
        M[1:k, 1:k] .= margin .* multiply(Float64.(abs.(setup.TE)),
                                          Float64.(abs.(inverse)))
    end
    γk = _γ(k, u)
    sizeR = margin .* Float64.(abs.(R))
    MP = multiply(M', P)
    B = γk .* (MP .+ MP') .+ γk^2 .* multiply(MP, M) .+
        _γ(n + 4, u) .* P .+ _γ(k + s + 1, u) .* multiply(sizeR', sizeR)
    Rw = TW.(R)
    Z = solveTriangular(Rw, Matrix{TW}(I, k + s, k + s); upper = true)
    left = _normAbove(Matrix{TW}(I, k + s, k + s) - multiply(Rw, Z), uw) +
           _γ(k + s + 1, uw) * _normAbove(R, u) * _normAbove(Z, uw)
    left < 1 || return nothing, Inf
    absZ = margin .* Float64.(abs.(Z))
    ψ = margin * opnorm(multiply(multiply(absZ', B), absZ), Inf) /
        (1 - left)^2
    ψ < 1 / 2 || return nothing, Inf
    τ = ψ / (1 - ψ)
    # The matrix in the wide type, and the bounds of its formation.
    lo = p+1:k+s
    R22, TE22 = R[lo, lo], setup.TE[p+1:k, p+1:k]
    core = zeros(TW, m + s, m + s)
    core[1:m, 1:m] .= _wideCongruence(TE22, small.W)
    δ = TW.(d̂S) .- TW.(dS)
    for j in 1:s
        core[m+j, m+j] = -δ[j]
    end
    Hm = Matrix{TW}(I, m + s, m + s) .+ _wideCongruence(R22, core)
    absR, absT = _magnitudes(R22), _magnitudes(TE22)
    o = setup.order
    absC = _magnitudes(form.R̃)[o, :]
    r = size(form.R̃, 2)
    formed = zeros(m + s, m + s)
    sized(A::Matrix, B::Matrix)::Matrix = multiply(multiply(A, B), A')
    formed[1:m, 1:m] .= _γ(2m + 2, uw) .* sized(absT, _magnitudes(small.W)) .+
                        sized(absT, _γ(2r + 2, uw) .*
                                    sized(absC, _magnitudes(form.C)))
    E = (_γ(2 * (m + s) + 2, uw) .* sized(absR, _magnitudes(core)) .+
         sized(absR, formed)) .* (1 + _γ(2 * (m + s) + 2, u))
    within(z::AbstractVector)::AbstractVector = τ .* z .+ multiply(E, z)
    counted = _countWithin(Hm, within)
    _isCertain(counted) || return nothing, τ
    return counted.value, τ
end

# The certified count for a solve of q: the point's own certificate, and
# where that does not hold and the subspace is small enough (`_DENSE_ROWS`), that
# of q formed densely in the wide type, whatever its condition number. The
# factored form's certificate takes the rows raised as columns of their
# own, and has none once they and the columns outnumber the rows.
function _certifiedPointCount(point::_FactoredPoint, q::Quadratic)::Tuple
    q = _workingQuadratic(q)
    counted, τ = _certifiedPointCount(point)
    (counted === nothing && _freeRows(q) <= _DENSE_ROWS) || return counted, τ
    _isOnDevice(q) && (q = _movedTo(eltype(q)[], q))
    dense = _densePoint(q; conditioned = false)
    return dense === nothing ? (nothing, τ) : _certifiedPointCount(dense)
end

# =============================================================================
# Roundings
# =============================================================================

# The working precision's unit roundoff (IEEE: half its eps).
(_unitRoundoff(::Type{T})::Float64) where {T} = Float64(eps(real(T))) / 2

# One operation's relative error in the wide type: IEEE's half eps where the
# wide type is an IEEE type (Float64 for Float32); for double words of
# Float64, sums round by 3u², products by 7u², quotients by about 20u² with
# u = 2^-53 (Joldes, Muller and Popescu 2017; developer notes §6 at 6279936,
# "The elimination's constant"): 20u² covers each. (PR 47's plan has the kernel
# round a term by 21u²: the supplier's bound is to be taken there.)
function _wideRoundoff(::Type{TW})::Float64 where {TW}
    real(TW) <: Base.IEEEFloat && return Float64(eps(real(TW))) / 2
    return 20 * (eps(Float64) / 2)^2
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
