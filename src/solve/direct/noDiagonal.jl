# λ_min of a quadratic without a diagonal (developer notes §6, "Without a
# diagonal"): A = UΛUᴴ of rank at most p, by a QR of its columns and, where
# that does not resolve λ_min relative to itself, a one-sided hyperbolic
# Jacobi.

# No diagonal: A = UΛUᴴ has rank at most p (developer notes §6, "Without a
# diagonal"). With G = U|Λ|^½ and J = sign Λ, A = GJGᴴ; U = QR by classical
# Gram–Schmidt twice (`_columnQR`), each column of R to the rounding of its
# own norm, and A = Q(BJBᴴ)Qᴴ with B = R|Λ|^½, G's own R. A column that
# depends on those before it to the type's resolution gives Q a zero column
# and B a zero row, and A = Q̂M̂Q̂ᴴ on the r columns of Q that remain, M̂ =
# B̂JB̂ᴴ from B's other rows: its eigenvalues are A's nonzero ones, to λ ∓
# 100ε‖B‖₂² (`_dependenceThreshold`; ‖B‖₂² = ‖U|Λ|Uᴴ‖ ≥ ‖A‖, the scale of what
# the cores' signs cancel), or λ ∓ 300ε‖B‖²_F where columns were dropped (200ε
# of it for what the test drops, a residual of up to 100ε of its column).
# Where that does not resolve λ_min relative to itself, as for a small
# eigenvalue beside a large one of the other sign, one-sided hyperbolic Jacobi
# (Veselić; Slapničar; `_hyperbolicJacobi!`) on B with independent columns
# rotates them, keeping BJBᴴ, until they are orthogonal: the eigenvalues are
# J_i‖b_i‖² with eigenvectors Qb_i/‖b_i‖, each to about ε times the condition
# κ_s of B with its columns scaled to one, relative to itself, and the bracket
# is λ ∓ 2κ_s(n + 30p)ε|λ|, taken where it is the narrower. If r < n, zero is
# an eigenvalue too, with eigenvectors orthogonal to the range of U. The count
# of negative eigenvalues is exact for independent columns: by Sylvester's law
# A has the inertia of Λ.
function _factoredEigen(q::Quadratic{T}, compressed::_Compressed{RealT},
                        method::DirectEigen,
                        rng)::EigenResult where {T, RealT}
    (; Λhost, normA) = compressed
    p = length(Λhost)
    TU = eltype(compressed.prototype)
    U = _factorTimes!(similar(compressed.prototype, q.n, p), compressed,
                      Matrix{TU}(I, p, p))
    # U = ÛN with Û's columns at unit size by powers of two and Λ̃ = NΛN,
    # exactly, so that no square overflows or underflows and a short column
    # with a large value counts for what it adds to A.
    N = _powerOfTwo.(RealT.(vec(Array(_columnMaxima(abs, U)))))
    Q, R = _columnQR(U ./ _deviceRow(U, N))
    B = R .* transpose(sqrt.(abs.(N .* Λhost .* N)))
    if all(iszero, B)                      # A = 0, to the type's range
        w = _zerosLike(_prototype(q), T, q.n)
        fill!(view(w, 1:1), 1)
        return EigenResult(zero(RealT), w, _eigenResidual(q, w, 0, normA),
                           :converged, 0, 1, 0, 0.0, p,
                           (zero(RealT), zero(RealT)))
    end
    J = sign.(Λhost)
    rows = findall(!iszero, diag(R))       # Q's nonzero columns
    independent = length(rows) == p
    B̂ = independent ? B : B[rows, :]
    M = multiply(B̂, J .* B̂')
    values, vectors = hermitianEigen(hermitianPart(M))
    basis = independent ? Q : Q[:, rows]
    if independent
        G = multiply(B', B)
        normwise = _dependenceThreshold(RealT) *
                   RealT(_gramNorm²(hermitianPart(G)))
        negativeCount = count(<(0), Λhost)
    else
        normwise = 3 * _dependenceThreshold(RealT) * RealT(sum(abs2, B))
        negativeCount = count(<(-normwise), values)
    end
    rounding = fill(normwise, length(values))
    nullSpace = length(rows) < q.n && negativeCount == 0
    sweeps = 0
    # Relative accuracy where it is the narrower bracket (κ_s ≥ 1).
    scale = 2 * (q.n + 30p) * eps(RealT)
    if independent && !nullSpace && normwise > scale * abs(minimum(values))
        relative = scale * _scaledCondition(B)
        if relative < RealT(1e-2) &&
           relative * abs(minimum(values)) < normwise
            sweeps = _hyperbolicJacobi!(B, J)
            values = J .* vec(real.(sum(abs2, B; dims = 1)))
            vectors = B
            rounding = relative .* abs.(values)
        end
    end
    if nullSpace
        # A ⪰ 0 with a null space: λ_min = 0, exactly so for independent
        # columns.
        λ = zero(RealT)
        w = _projectOut(_randomBlock(rng, _prototype(q), T, q.n, 1), basis)
        bracket = (independent ? λ : -normwise, λ)
    else
        λ, i = findmin(values)
        w = multiply(basis, _onDeviceOf(basis, vectors[:, i:i]))
        bracket = (λ - rounding[i], λ + rounding[i])
    end
    w = vec(w ./ norm(w))
    return EigenResult(λ, w, _eigenResidual(q, w, λ, normA), :converged,
                       sweeps, 1, negativeCount, 0.0, p, bracket)
end

# G = QR by classical Gram–Schmidt with a second pass: Q with orthonormal
# columns on G's device, R upper triangular on the host, each column of R
# exact for G's column perturbed by about ε of its own norm (where an
# orthonormalization through the Gram matrix GᴴG is accurate only to ε‖G‖,
# which loses a short column beside a long one). A column within the type's
# resolution (`_dependenceThreshold`) of the span of those before it gives Q
# a zero column and R a zero diagonal entry, its coefficients kept above it.
function _columnQR(G::AbstractMatrix)::Tuple{AbstractMatrix, Matrix}
    n, p = size(G)
    RealT = real(eltype(G))
    Q = fill!(similar(G), 0)
    R = zeros(eltype(G), p, p)
    threshold = _dependenceThreshold(RealT)
    for j in 1:p
        v = G[:, j:j]
        original = only(_columnNorms(v))
        for pass in 1:(j > 1 ? 2 : 0)
            basis = view(Q, :, 1:j-1)
            r = _onHost(multiply(basis', v))
            v = v .- multiply(basis, _onDeviceOf(v, r))
            R[1:j-1, j] .+= vec(r)
        end
        ν = only(_columnNorms(v))
        if ν > threshold * original
            R[j, j] = ν
            view(Q, :, j:j) .= v ./ ν
        end
    end
    return Q, R
end

# One-sided J-orthogonal Jacobi on the columns of the host matrix B with the
# signs J (Veselić 1993; Slapničar 1998): each pair whose columns are not
# orthogonal to the type's resolution, relative to their norms, is rotated,
# trigonometrically where the signs agree and hyperbolically where they
# differ, by a transformation T with TJTᴴ = J, so that BJBᴴ stays; in place.
# A pair of opposite signs on equal columns (isotropic: it adds nothing to
# BJBᴴ, and its hyperbolic rotation would be infinite) becomes two zero
# columns. Returns the number of sweeps, at most `sweeps`.
function _hyperbolicJacobi!(B::Matrix, J::AbstractVector;
                            sweeps::Integer = 30)::Int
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
            x, y = B[:, i], B[:, j] .* conj(c / κ)
            if J[i] == J[j]
                ζ = (b - a) / (2κ)
                t = (ζ < 0 ? -one(RealT) : one(RealT)) /
                    (abs(ζ) + sqrt(1 + ζ^2))
                cs = inv(sqrt(1 + t^2))
                bi .= cs .* x .- (cs * t) .* y
                bj .= (cs * t) .* x .+ cs .* y
            else
                # ζ = (a + b)/2κ ≥ 1, with ζ − 1 = ‖x − y‖²/2κ from the
                # difference itself, which a + b − 2κ would lose to
                # cancellation; the rotation's tanh is −1/(ζ + √(ζ² − 1)).
                d² = real(sum(abs2, x .- y))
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
                bi .= ch .* x .+ sh .* y
                bj .= sh .* x .+ ch .* y
            end
        end
        rotated || return sweep
    end
    return sweeps
end

# The condition number of the upper triangular B with its columns scaled to
# unit norm, σ_max/σ_min, from the largest eigenvalues of the Gram matrices
# of it and of its inverse (by substitution, accurate for any condition
# short of 1/ε, where the smallest eigenvalue of the Gram matrix itself,
# which squares the condition, would stop at 1/√ε); infinite for a zero
# column or an inverse that is not finite.
function _scaledCondition(B::Matrix)::Real
    RealT = real(eltype(B))
    norms = vec(sqrt.(real.(sum(abs2, B; dims = 1))))
    all(>(0), norms) || return RealT(Inf)
    scaled = B ./ transpose(norms)
    inverse = solveTriangular(scaled, Matrix{eltype(B)}(I, size(B)...);
                              upper = true)
    all(isfinite, inverse) || return RealT(Inf)
    G, H = multiply(scaled', scaled), multiply(inverse', inverse)
    return RealT(sqrt(_gramNorm²(hermitianPart(G)) *
                      _gramNorm²(hermitianPart(H))))
end
