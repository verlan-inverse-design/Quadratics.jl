# Subspaces of columns: orthonormalization with the dependent directions
# dropped, a block made orthogonal to another, a span taken off columns, and
# Rayleigh–Ritz on a block. All of them safe on a GPU, the small matrices on
# the host through the backend.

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
# or none, where they depend on V numerically (`_reprojected`).
function _orthonormalAgainst(V::AbstractMatrix,
                             X::AbstractMatrix)::AbstractMatrix
    return _reprojected(V, _orthonormalize(_projectOut(_copyAs(eltype(V), X),
                                                       V)))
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
# returned as it is.
function _reprojected(V::AbstractMatrix,
                      new::AbstractMatrix)::AbstractMatrix
    threshold = _dependenceThreshold(real(eltype(V)))
    for pass in 1:3
        size(new, 2) == 0 && break
        overlaps = _onHost(multiply(V', new))
        maximum(abs, overlaps; init = zero(threshold)) <= threshold && break
        pass == 3 && return new[:, findall(<=(threshold), vec(maximum(
            abs, overlaps; dims = 1)))]
        new = _orthonormalize(_projectOut(new, V))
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
