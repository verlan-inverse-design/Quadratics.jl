# Subspaces of columns: orthonormalization with the dependent directions
# dropped, a block made orthogonal to another, a span taken off columns,
# Rayleigh–Ritz on a block, the numerical range of a Gram matrix with
# the Hermitian pencil on it, and a host block's columns made orthogonal by
# rotations. All but the last safe on a GPU, the small matrices on the host
# through the backend.

# The rank-dropping threshold of the orthonormalizations: a precision
# constant (the level at which directions are numerically dependent), not a
# tolerance.
(_dependenceThreshold(::Type{RealT})::RealT) where {RealT} = 100 * eps(RealT)

# Orthonormalize the columns of X by SVQB (Stathopoulos and Wu 2002): scale
# the columns to unit length, then with XᴴX = QΣQᴴ set X ← XQΣ^(−1/2), twice,
# for orthogonality to working precision. Directions with
# Σᵢ ≤ threshold·max Σ are numerically dependent and dropped, so the result
# may have fewer columns.
function _orthonormalize(X::AbstractMatrix)::AbstractMatrix
    RealT = real(eltype(X))
    threshold = _dependenceThreshold(RealT)
    for pass in 1:2
        size(X, 2) == 0 && break
        norms = _columnNorms(X)
        maximum(norms) > 0 || return X[:, 1:0]
        scaling = [ν > 0 ? inv(ν) : zero(ν) for ν in norms]
        σ, Q = hermitianEigen(_onHost(multiply(X', X)) .* scaling .*
                              transpose(scaling))
        keep = findall(>(threshold * maximum(σ)), σ)
        X = multiply(X, _onDeviceOf(X, scaling .* Q[:, keep] ./
                                       transpose(sqrt.(σ[keep]))))
    end
    return X
end

# The directions X orthonormalized against a basis V with orthonormal
# columns, for the Davidson methods' expansions: fewer columns than X has,
# or none, where they depend on V numerically (`_reprojected`). `onto`: an
# orthogonal projection, in place, whose range holds V's columns (that onto
# the directions of a quadratic's equalities, for a basis kept on them),
# applied after every projection off V and before the columns are scaled:
# the result is then orthonormal in that range. What a projection off V
# leaves of a direction that depends on V is its rounding, which lies
# outside the range as much as inside it, and where V spans the range
# nothing inside it is left: scaled up without `onto`, such a remainder
# becomes a unit column outside the range, orthogonal to V, and is kept.
function _orthonormalAgainst(V::AbstractMatrix, X::AbstractMatrix,
                             onto::Function = identity)::AbstractMatrix
    return _reprojected(V, _orthonormalize(onto(_projectOut(
        _copyAs(eltype(V), X), V))), onto)
end

# The block `new`, projected off the orthonormal columns V and then
# orthonormalized, made orthogonal to V to the type's resolution. The
# normalization scales up what the projection left: of two nearly parallel
# directions it keeps their small difference, with the projection's rounding
# ε relative to the block and so ε/δ relative to a difference of relative
# size δ; and against a basis that spans the whole space nothing but
# rounding is left at all. So the block is projected and orthonormalized
# again while its overlap with V, the largest |entry| of Vᴴ·new, is above
# the type's resolution, twice at most, and a column that stays there is
# dropped (it has nothing new). Without this the basis drifts from
# orthonormal, and a Ritz value from VᴴAV is then no Rayleigh quotient
# (developer notes §11, and §7, "The run's blocks, against the basis"). A
# block that was orthogonal already costs the one product Vᴴ·new and is
# returned as it is. `onto`, as for `_orthonormalAgainst`: within its
# range, where a column left in V's span is one that V's span takes whole,
# so that the rule above drops it.
function _reprojected(V::AbstractMatrix, new::AbstractMatrix,
                      onto::Function = identity)::AbstractMatrix
    threshold = _dependenceThreshold(real(eltype(V)))
    for pass in 1:3
        size(new, 2) == 0 && break
        overlaps = _onHost(multiply(V', new))
        maximum(abs, overlaps; init = zero(threshold)) <= threshold && break
        pass == 3 && return new[:, findall(<=(threshold), vec(maximum(
            abs, overlaps; dims = 1)))]
        new = _orthonormalize(onto(_projectOut(new, V)))
    end
    return new
end

# C less its part along the span of the orthonormal columns Z,
# C ← C − Z(ZᴴC), in place: off the wall's span (src/solve/wall.jl), and a
# Lanczos vector off its basis.
function _offSpan!(C::AbstractMatrix, Z::AbstractMatrix)::AbstractMatrix
    C .-= multiply(Z, multiply(Z', C))
    return C
end

# Rayleigh–Ritz on a block V with orthonormal columns: the eigenpairs of the
# projected matrix Vᴴ(AV), on the host.
function _rayleighRitz(V::AbstractMatrix,
                       AV::AbstractMatrix)::Tuple{Vector, Matrix}
    H = _onHost(multiply(V', AV))
    return hermitianEigen(hermitianPart(H))
end

"""
    gramRange(M; tolerance)

The numerical range of a Gram matrix M = XᴴX, as `(scale, B)`: the columns
of X·diag(`scale`)·B are orthonormal and span it. M is scaled to a unit
diagonal first, D⁻¹MD⁻¹ = VΛVᴴ with `scale` the diagonal of D⁻¹ (zero for
a column that is zero), so that columns of lengths far apart do not count
as dependent; the eigenvalues at most `tolerance` times the largest are
dropped, and B = VΛ^(−1/2) on the rest. On the host.
"""
function gramRange(M::AbstractMatrix{T}; tolerance::Real)::Tuple where {T}
    RealT = real(T)
    norms = sqrt.(max.(real.([M[i, i] for i in axes(M, 1)]), zero(RealT)))
    scale = [d > 0 ? inv(d) : zero(RealT) for d in norms]
    Ms = scale .* M .* transpose(scale)
    λ, V = hermitianEigen(Ms)
    largest = maximum(λ)
    keep = largest > 0 ? findall(>(tolerance * largest), λ) : Int[]
    return scale, V[:, keep] ./ transpose(sqrt.(λ[keep]))
end

"""
    hermitianPencil(G, M; tolerance)

The Hermitian pencil G c = θ M c on the numerical range of the Gram matrix
M ([`gramRange`](@ref), which takes `tolerance`), as `(θ, C, dropped)`: θ
ascending, the columns of C with CᴴMC = I and CᴴGC = diag(θ), and the
number of M's directions that were dropped. On the host. Throws an
`ArgumentError` for matrices that are not finite.
"""
function hermitianPencil(G::AbstractMatrix{T}, M::AbstractMatrix{T};
                         tolerance::Real)::Tuple where {T}
    RealT = real(T)
    K = size(M, 1)
    K == 0 && return RealT[], zeros(T, 0, 0), 0
    (all(isfinite, G) && all(isfinite, M)) || throw(ArgumentError(
        "the pencil's matrices are not finite"))
    scale, B = gramRange(M; tolerance)
    Gs = scale .* G .* transpose(scale)
    H = multiply(B', multiply(Gs, B))
    θ, Z = hermitianEigen(hermitianPart(H))
    return collect(RealT, θ), scale .* multiply(B, Z), K - size(B, 2)
end

# Project the columns of V out of the span of the orthonormal block X
# (twice).
function _projectOut(V, X)::AbstractMatrix
    for pass in 1:2
        V = V .- multiply(X, multiply(X', V))
    end
    return V
end

# An orthonormal basis of the span of the columns of Q, on its device: unit
# columns (zero and non-finite ones dropped), then the Gram matrix's
# eigenvectors twice, as in Cholesky QR's second step (developer notes §10),
# dropping the directions dependent to `_dependenceThreshold`. Nothing for an
# empty span.
function _orthonormalColumns(Q::AbstractMatrix
                             )::Union{Nothing, AbstractMatrix}
    RealT = real(eltype(Q))
    norms = _columnNorms(Q)
    nonzero = findall(x -> isfinite(x) && x > 0, norms)
    isempty(nonzero) && return nothing
    Q = Q[:, _indexSet(Q, nonzero)] ./ _deviceRow(Q, norms[nonzero])
    for pass in 1:2
        G = _onHost(multiply(Q', Q))
        values, vectors = hermitianEigen(hermitianPart(G))
        keep = findall(>(_dependenceThreshold(RealT) *
                         maximum(values; init = zero(RealT))), values)
        isempty(keep) && return nothing
        Q = multiply(Q, _onDeviceOf(
            Q, vectors[:, keep] ./ transpose(sqrt.(values[keep]))))
    end
    return Q
end

# One-sided J-orthogonal Jacobi on the columns of the host matrix B with the
# signs J (Veselić 1993; Slapničar 1998): each pair whose columns are not
# orthogonal to the type's resolution, relative to their norms, is rotated,
# trigonometrically where the signs agree and hyperbolically where they
# differ, by a transformation T with TJTᴴ = J, so that BJBᴴ stays; in place.
# A pair of opposite signs on equal columns (isotropic: it adds nothing to
# BJBᴴ, and its hyperbolic rotation would be infinite) becomes two zero
# columns. The columns of V, where one is given, are combined as B's are,
# so that B is what it was times V; a pair made zero leaves V as it is.
# Returns the number of sweeps, at most `sweeps`.
function _hyperbolicJacobi!(B::Matrix, J::AbstractVector;
                            sweeps::Integer = 30,
                            V::Union{Nothing, Matrix} = nothing)::Int
    p = size(B, 2)
    RealT = real(eltype(B))
    tolerance = p * eps(RealT)
    for sweep in 1:sweeps
        rotated = false
        for i in 1:p-1, j in i+1:p
            bi, bj = view(B, :, i), view(B, :, j)
            a, b = real(dot(bi, bi)), real(dot(bj, bj))
            c = dot(bi, bj)
            κ = abs(c)
            (a > 0 && b > 0 && κ > tolerance * sqrt(a) * sqrt(b)) || continue
            rotated = true
            # With bj's phase taken out, the pair's inner product is κ > 0.
            phase = conj(c / κ)
            if J[i] == J[j]
                ζ = (b - a) / (2κ)
                t = (ζ < 0 ? -one(RealT) : one(RealT)) /
                    (abs(ζ) + sqrt(1 + ζ^2))
                cs = inv(sqrt(1 + t^2))
                rotation = (cs, -(cs * t), cs * t, cs)
                _combineColumns!(B, i, j, phase, rotation)
                V === nothing || _combineColumns!(V, i, j, phase, rotation)
            else
                # ζ = (a + b)/2κ ≥ 1, with ζ − 1 = ‖x − y‖²/2κ from the
                # difference itself, which a + b − 2κ would lose to
                # cancellation; the rotation's tanh is −1/(ζ + √(ζ² − 1)).
                d² = real(sum(abs2, B[:, i] .- B[:, j] .* phase))
                if iszero(d²)
                    fill!(bi, 0)
                    fill!(bj, 0)
                    continue
                end
                ζ₋ = d² / (2κ)
                ζ = 1 + ζ₋
                s = sqrt(ζ₋ * (ζ + 1))
                ch = sqrt((ζ + s) / (2s))
                sh = -ch / (ζ + s)
                rotation = (ch, sh, sh, ch)
                _combineColumns!(B, i, j, phase, rotation)
                V === nothing || _combineColumns!(V, i, j, phase, rotation)
            end
        end
        rotated || return sweep
    end
    return sweeps
end

# The columns i and j of X, the second with a phase taken out, combined by
# a rotation's coefficients (a, b, c, d): x ← ax + by and y ← cx + dy.
function _combineColumns!(X::Matrix, i::Int, j::Int, phase::Number,
                          rotation::NTuple{4, Real})::Nothing
    a, b, c, d = rotation
    x, y = X[:, i], X[:, j] .* phase
    view(X, :, i) .= a .* x .+ b .* y
    view(X, :, j) .= c .* x .+ d .* y
    return nothing
end
