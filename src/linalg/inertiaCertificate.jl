# The certificate of an LBLᴴ factorization's inertia, and the certified
# inverse beside it (developer notes §6, "Certified counts"): the inertia of
# the block diagonal, the bound κ under which the factorization's rounding,
# and the formation's, cannot have moved an eigenvalue across zero, and the
# products and substitutions with the factors' magnitudes that it is made
# of. On the host, in any element type.

# The inertia of a block diagonal Hermitian B with real diagonal `d` and
# subdiagonal `s`, a nonzero s[i] marking the 2 × 2 block at (i, i + 1).
# The signs are added one by one rather than counted over a tuple of the
# block's values: `count` on a tuple goes through Base's `mapfoldl`, which
# the compiler took for a recursion of a caller's own `foldl` over a value
# it did not know (developer notes §9, "The script that did not finish
# compiling").
function _blockInertia(d::AbstractVector{<:Real},
                       s::AbstractVector)::NTuple{3, Int}
    positive = negative = 0
    i = 1
    while i <= length(d)
        if i < length(d) && !iszero(s[i])
            μ₁, μ₂ = _eigen2(d[i], d[i+1], conj(s[i]))
            positive += (μ₁ > 0) + (μ₂ > 0)
            negative += (μ₁ < 0) + (μ₂ < 0)
            i += 2
        else
            positive += d[i] > 0
            negative += d[i] < 0
            i += 1
        end
    end
    return positive, negative, length(d) - positive - negative
end

# The certificate of an LBLᴴ factorization's inertia (developer notes §6,
# "Certified counts"). The computed factors are those of PAPᵀ + ΔA, with
# |ΔA| ≤ Γ = γ(|PAPᵀ| + |L||B||Lᴴ|) (Higham, Accuracy and Stability of
# Numerical Algorithms, Theorem 11.3, whose constant is a linear polynomial
# in the order N; `_eliminationConstant`), so B has A's inertia when no
# eigenvalue of LBLᴴ − tΔA = L(B − tL⁻¹ΔAL⁻ᴴ)Lᴴ crosses zero for t in
# [0, 1], which holds when the spectral radius of B⁻¹L⁻¹ΔAL⁻ᴴ is below one.
# With `formation`, a bound E on A's distance to the matrix A* it was formed
# to be (z ↦ Ez, z ≥ 0; developer notes §6, "The bordered matrix's
# formation"), Γ + PEPᵀ takes Γ's place, and the inertia certified is A*'s.
# With |L⁻¹| ≤ M(L)⁻¹ for L's comparison matrix M(L) (unit diagonal, −|lᵢⱼ|
# below it) and the similarity by S, block by block the square root of the
# block's smallest eigenvalue in magnitude (so that a small pivot is weighed
# against what it was formed from, and a large one against its own size),
# that radius is at most
#
#     κ = ‖ |B⁻¹| S M(L)⁻¹ Γ M(L)⁻ᴴ S⁻¹ ‖_∞,
#
# formed from right to left on the ones vector by two triangular
# substitutions and the products with |A|, |L| and |B|, every term
# nonnegative, in O(N²) beside the factorization's N³/3. M(L)⁻¹ can exceed
# |L⁻¹| by orders where L is dense (its products compound along every path
# of the elimination: 10²⁰ at N = 100 for a random Hermitian matrix), so
# with `inverse` the bound takes |L⁻¹| itself, L⁻¹ formed (N³/3 more) or
# given, its rounding of order Nε|L⁻¹||L||L⁻¹| relative, which the half
# covers too.
# Returns κ (Inf where B has a zero eigenvalue or κ is not finite): κ ≤ 1/2
# certifies the inertia, the half covering the rounding of κ itself.
function _inertiaCertificate(A::AbstractMatrix, F::_LBLtFactors;
                             inverse::Union{Bool, AbstractMatrix} = false,
                             formation = nothing)::Real
    (; L, d, p) = F
    N = length(d)
    RealT = eltype(d)
    N == 0 && return zero(RealT)
    blocks = _lbltBlocks(F)
    scale = _blockScale(F, blocks)
    all(>(0), scale) || return RealT(Inf)
    # |L⁻¹| or M(L)⁻¹, and its adjoint, on a nonnegative vector.
    X = inverse === false ? nothing :
        abs.(inverse === true ? _unitLowerInverse(L) : inverse)
    inverseTimes(x)::Vector =
        X === nothing ? _comparisonSolve!(x, L) : X * x
    inverseAdjointTimes(x)::Vector =
        X === nothing ? _comparisonAdjointSolve!(x, L) : transpose(X) * x
    z = inverseAdjointTimes(inv.(scale))                   # |L⁻ᴴ|S⁻¹1
    LBLz = _absLowerTimes(L, _absBlockTimes(F, blocks,
                                            _absLowerAdjointTimes(L, z),
                                            false))
    x = _eliminationConstant(RealT, N) .*
        (_absPermutedTimes(A, p, z) .+ LBLz)
    formation === nothing || (x .+= _permutedBound(formation, p, z))
    y = _absBlockTimes(F, blocks, scale .* inverseTimes(x), true)
    κ = maximum(y)
    return isfinite(κ) ? κ : RealT(Inf)
end

# The scaling S of the certificate: for each row of an LBLᴴ factorization's
# B the square root of its block's smallest eigenvalue in magnitude.
function _blockScale(F::_LBLtFactors, blocks::Vector{Tuple{Int, Int}})::Vector
    (; d, s) = F
    scale = similar(d)
    for (k, order) in blocks
        if order == 1
            scale[k] = sqrt(abs(d[k]))
        else
            μ₁, μ₂ = _eigen2(d[k], d[k+1], conj(s[k]))
            scale[k] = scale[k+1] = sqrt(min(abs(μ₁), abs(μ₂)))
        end
    end
    return scale
end

# The inverse of a Hermitian A by its LBLᴴ factorization, and a bound on that
# of the A* its certificate holds for (`_inertiaCertificate` with |L⁻¹| and
# the `formation`): `times`, Y ↦ PᵀL⁻ᴴB⁻¹L⁻¹PY, and `bound`, for z ≥ 0 no
# less than |A*⁻¹|z. With Δ what lies between them, PA*Pᵀ =
# L(B − L⁻¹ΔL⁻ᴴ)Lᴴ, and the certificate says that in S's scaling
# B⁻¹L⁻¹ΔL⁻ᴴ is at most κ in the maximum norm, so that
#
#     |A*⁻¹|z ≤ Pᵀ|L⁻ᴴ|S⁻¹1 · ‖S|B⁻¹||L⁻¹|Pz‖_∞/(1 − κ),
#
# where 2 is taken for 1/(1 − κ) at κ ≤ 1/4: what is left of it covers the
# rounding of κ and of L⁻¹. Nothing where κ is above that.
function _certifiedInverse(A::AbstractMatrix, F::_LBLtFactors,
                           formation)::Union{Nothing, NamedTuple}
    X = _unitLowerInverse(F.L)
    _inertiaCertificate(A, F; inverse = X, formation) <= 1 / 4 ||
        return nothing
    (; p) = F
    blocks = _lbltBlocks(F)
    scale, absX = _blockScale(F, blocks), abs.(X)
    reach = transpose(absX) * inv.(scale)
    function times(Y::AbstractMatrix)::Matrix
        Z = similar(Y)
        Z[p, :] .= X' * _blockDivide(F, blocks, X * Y[p, :])
        return Z
    end
    function bound(z::AbstractVector)::Vector
        largest = maximum(scale .* _absBlockTimes(F, blocks, absX * z[p],
                                                  true))
        y = similar(z)
        y[p] .= 2 * largest .* reach
        return y
    end
    return (; times, bound)
end

# Bounds on i₋(A) from an LBLᴴ factorization whose inertia is not certified
# (`_inertiaCertificate`): by Weyl's inequality each eigenvalue of A lies
# within ‖ΔA‖₂ ≤ η = ‖Γ‖_∞ of LBLᴴ's, and by Ostrowski's theorem the j-th
# eigenvalue of LBLᴴ is the j-th of B times a factor between σ_min(L)² and
# σ_max(L)², σ_min(L)⁻² = ‖L⁻¹‖₂² ≤ ‖M(L)⁻¹‖₁‖M(L)⁻¹‖_∞. So with
# t = η‖M(L)⁻¹‖₁‖M(L)⁻¹‖_∞, the eigenvalues of B below −t are A's negative
# ones and those above t positive: (#{μ < −t}, #{μ ≤ t}) over B's
# eigenvalues μ. With `formation` (as for `_inertiaCertificate`),
# η = ‖Γ + E‖_∞ and the bounds are those of A*.
function _inertiaBounds(A::AbstractMatrix, F::_LBLtFactors;
                        formation = nothing)::Tuple{Int, Int}
    (; L, d, s, p) = F
    N = length(d)
    RealT = eltype(d)
    N == 0 && return 0, 0
    blocks = _lbltBlocks(F)
    ones₁ = ones(RealT, N)
    LBL1 = _absLowerTimes(L, _absBlockTimes(F, blocks,
                                            _absLowerAdjointTimes(L, ones₁),
                                            false))
    x = _eliminationConstant(RealT, N) .*
        (_absPermutedTimes(A, p, ones₁) .+ LBL1)
    formation === nothing || (x .+= _permutedBound(formation, p, ones₁))
    η = maximum(x)
    t = η * maximum(_comparisonSolve!(ones(RealT, N), L)) *
        maximum(_comparisonAdjointSolve!(ones(RealT, N), L))
    isfinite(t) || return 0, N
    low = high = 0
    for (k, order) in blocks
        μ₁, μ₂ = order == 1 ? (d[k], zero(RealT)) :
                              _eigen2(d[k], d[k+1], conj(s[k]))
        low += (μ₁ < -t) + (order == 2 && μ₂ < -t)
        high += (μ₁ <= t) + (order == 2 && μ₂ <= t)
    end
    return low, high
end

# The constant γ of an LBLᴴ factorization's componentwise backward error,
# |PAPᵀ − LBLᴴ| ≤ γ(|PAPᵀ| + |L||B||Lᴴ|), at order N in the arithmetic of
# RealT: (2N + 40)ε, which covers the three factorizations as they run,
# faer's, LAPACK's sytrf/hetrf (blocked beyond order 64) and the Julia
# reference, in Float64's extended type too (developer notes §6, "The
# elimination's constant"). To first order an entry's sums round it once
# per pivot in real arithmetic and twice per part in complex (a complex
# product's fused multiply–adds), ≈ 1.41Nε, and a 2 × 2 pivot's
# multipliers, which Higham's analysis asks to be solved backward stably
# componentwise, add up to 25ε (faer's complex) given the pivots'
# |ac| < α²|b|²; in Float64's extended type, whose sums round by 2u² and
# ε = 4u², 0.5Nε and 39ε.
_eliminationConstant(::Type{RealT}, N::Integer) where {RealT} =
    ((2N + 40) * eps(RealT))::RealT

# (PEPᵀ)z for a bound E on A's entries (z ↦ Ez) and an LBLᴴ factorization's
# permutation p, (PAPᵀ)ᵢⱼ = A[p[i], p[j]].
function _permutedBound(formation, p::Vector{Int},
                        z::AbstractVector)::Vector
    y = similar(z)
    y[p] .= z
    return formation(y)[p]
end

# The blocks of an LBLᴴ factorization's B, (first row, order).
function _lbltBlocks(F::_LBLtFactors)::Vector{Tuple{Int, Int}}
    N = length(F.d)
    blocks = Tuple{Int, Int}[]
    k = 1
    while k <= N
        order = k < N && !iszero(F.s[k]) ? 2 : 1
        push!(blocks, (k, order))
        k += order
    end
    return blocks
end

# |B|x, or |B⁻¹|x where `inverse`, block by block, for the blocks of an
# LBLᴴ factorization's B (a 2 × 2 block [a conj(b); b c] has
# |B⁻¹| = [|c| |b|; |b| |a|]/|ac − |b|²|, the determinant as the product of
# its eigenvalues).
function _absBlockTimes(F::_LBLtFactors, blocks::Vector{Tuple{Int, Int}},
                        x::AbstractVector, inverse::Bool)::Vector
    (; d, s) = F
    y = similar(x)
    for (k, order) in blocks
        if order == 1
            y[k] = (inverse ? inv(abs(d[k])) : abs(d[k])) * x[k]
            continue
        end
        a, c, b = abs(d[k]), abs(d[k+1]), abs(s[k])
        if inverse
            μ₁, μ₂ = _eigen2(d[k], d[k+1], conj(s[k]))
            δ = abs(μ₁) * abs(μ₂)
            y[k], y[k+1] = (c * x[k] + b * x[k+1]) / δ,
                           (b * x[k] + a * x[k+1]) / δ
        else
            y[k], y[k+1] = a * x[k] + b * x[k+1], b * x[k] + c * x[k+1]
        end
    end
    return y
end

# B⁻¹Y, block by block, for an LBLᴴ factorization's B.
function _blockDivide(F::_LBLtFactors, blocks::Vector{Tuple{Int, Int}},
                      Y::AbstractMatrix)::Matrix
    (; d, s) = F
    X = similar(Y)
    for (k, order) in blocks
        if order == 1
            X[k, :] .= view(Y, k, :) ./ d[k]
            continue
        end
        μ₁, μ₂ = _eigen2(d[k], d[k+1], conj(s[k]))
        for j in axes(Y, 2)
            X[k, j], X[k+1, j] =
                (d[k+1] * Y[k, j] - conj(s[k]) * Y[k+1, j]) / (μ₁ * μ₂),
                (d[k] * Y[k+1, j] - s[k] * Y[k, j]) / (μ₁ * μ₂)
        end
    end
    return X
end

# |L|x and |Lᴴ|x for a unit lower triangular L, into new vectors.
function _absLowerTimes(L::AbstractMatrix, x::AbstractVector)::Vector
    y = copy(x)
    for j in axes(L, 2), i in j+1:size(L, 1)
        y[i] += abs(L[i, j]) * x[j]
    end
    return y
end
function _absLowerAdjointTimes(L::AbstractMatrix, x::AbstractVector)::Vector
    y = copy(x)
    for j in axes(L, 2), i in j+1:size(L, 1)
        y[j] += abs(L[i, j]) * x[i]
    end
    return y
end

# M(L)⁻¹x and M(L)⁻ᴴx in place, for L's comparison matrix M(L) (unit
# diagonal, −|lᵢⱼ| below it): substitutions whose terms are all nonnegative
# for a nonnegative x.
function _comparisonSolve!(x::AbstractVector, L::AbstractMatrix)::Vector
    for j in axes(L, 2), i in j+1:size(L, 1)
        x[i] += abs(L[i, j]) * x[j]
    end
    return x
end
function _comparisonAdjointSolve!(x::AbstractVector,
                                  L::AbstractMatrix)::Vector
    for j in size(L, 2)-1:-1:1, i in j+1:size(L, 1)
        x[j] += abs(L[i, j]) * x[i]
    end
    return x
end

# L⁻¹ for a unit lower triangular L (zero above the diagonal, as
# `_LBLtFactors` holds it): LAPACK's trtri for its types, blocked, and
# otherwise forward substitution column by column.
_unitLowerInverse(L::Matrix{<:LinearAlgebra.BlasFloat})::Matrix =
    LinearAlgebra.LAPACK.trtri!('L', 'U', copy(L))
function _unitLowerInverse(L::AbstractMatrix)::Matrix
    N = size(L, 1)
    X = zeros(eltype(L), N, N)
    @inbounds for j in 1:N
        X[j, j] = 1
        for k in j:N-1
            xk = X[k, j]
            iszero(xk) && continue
            for i in k+1:N
                X[i, j] -= L[i, k] * xk
            end
        end
    end
    return X
end

# |PAPᵀ|z for the Hermitian A that its lower triangle describes, with
# (PAPᵀ)ᵢⱼ = A[p[i], p[j]].
function _absPermutedTimes(A::AbstractMatrix, p::AbstractVector{Int},
                           z::AbstractVector)::Vector
    N = length(z)
    zA = similar(z)
    zA[p] .= z
    t = zeros(eltype(z), N)
    for j in 1:N
        t[j] += abs(A[j, j]) * zA[j]
        for i in j+1:N
            a = abs(A[i, j])
            t[i] += a * zA[j]
            t[j] += a * zA[i]
        end
    end
    return t[p]
end
