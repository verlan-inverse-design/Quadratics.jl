# The merged solve: the dense solve on the equalities' subspace, in the wide
# type.

# q solved densely: with F its equalities' columns, N an orthonormal basis
# of their complement and x₀ a point of the subspace (Householder's
# reflections in the wide type: a basis right only to the working
# precision tilts the subspace by that much, which a stiff column near an
# equality's multiplies), x = x₀ + Ny with
#
#     (NᴴAN)y = Nᴴ(b − Σ U_gC_gβ_g − Ax₀),
#
# NᴴAN = NᴴDN + Σ (U_gᴴN)ᴴC_g(U_gᴴN) formed from the quadratic as stored, in
# the wide type throughout (the products of the working precision's
# matrices with the wide ones by the package's kernel), factored there by
# LU, and x rounded once. Nothing where its condition number, by the one
# norm, exceeds ε/(64 ε_w): beyond that the wide type's own rounding shows
# in the working precision's digits (stiff families and a wall at once),
# and the factored form, which rounds each at its own size, is the solve.
# Nothing too where the equalities' columns are dependent to the type's
# resolution, as the package measures it of a Gram matrix (`gramRange`,
# `_dependenceThreshold`): the bordered systems refuse those, by name.
# `conditioned`:
# false for the matrix whatever its condition number, which the count's
# certificate reads where the factored form's does not hold: the signs of
# the eigenvalues ask less of the matrix than the solution does.
#
# For the counts (`_pointCounter`) the point keeps what its matrix may
# differ by from the quadratic as given on its equalities' directions: the
# bounds of its formation, entry by entry, and for the basis a change of
# norm `interval` times ‖A‖. The reflections give N within ν = √n γ of
# orthonormal columns N_⋆ that span the complement of F + ΔF exactly, each
# column of ΔF within γ of F's (Higham, Theorem 19.4, its constant taken as
# 32); NᴴAN is within (2ν + ν²)‖A‖ of N_⋆ᴴAN_⋆, and the quadratic on the
# complement of F is congruent to one within (2ζ + ζ²)‖A‖ of that on the
# complement of F + ΔF, ζ = ‖ΔF‖/σ_min(F) (x ↦ x − F(FᴴF)⁻¹ΔFᴴx maps the one
# onto the other).
function _densePoint(q::Quadratic; conditioned::Bool = true
                     )::Union{Nothing, _DensePoint}
    q = _workingQuadratic(q)
    T = eltype(q)
    TW, RealT = extendedType(T), real(T)
    n = q.n
    rowsOf(g)::Vector{Int} =
        _supportRows(collect(1:n), q.layout, g.support)
    groups = something(q.lowRank, ())
    hard = [g for g in groups if g.hard]
    soft = [(rowsOf(g), Matrix{T}(Array(g.U)), TW.(Array(g.C)),
             TW.(Array(g.β))) for g in groups if !g.hard]
    p = sum(g -> size(g.U, 2), hard; init = 0)
    p < n || return nothing
    d = TW.(_hostDiagonal(q))
    N, origin, interval = nothing, nothing, 0.0
    if p > 0
        F, φ = zeros(T, n, p), zeros(T, p)
        at = 0
        for g in hard
            columns = at+1:at+size(g.U, 2)
            F[rowsOf(g), columns] .= Array(g.U)
            φ[columns] .= Array(g.β)
            at = last(columns)
        end
        independent = last(gramRange(
            multiply(F', F); tolerance = _dependenceThreshold(RealT)))
        size(independent, 2) == p || return nothing
        Q, R = columnQR(TW.(F); full = true)
        R = R[1:p, :]
        interval = _basisTilt(F, R, n)
        interval === nothing && return nothing
        N = Q[:, p+1:n]
        origin = .-multiply(Q[:, 1:p],
                            solveTriangular(R, TW.(φ); upper = true,
                                            adjoint = true))
    end
    k = n - p
    onN(X::AbstractVecOrMat)::Matrix =
        N === nothing ? Matrix(reshape(X, size(X, 1), :)) :
                        multiply(N', reshape(X, size(X, 1), :))
    # The pointwise part on a wide matrix or vector, P = D + Ξ (the
    # couplings by the package's `_applyCouplings!`), and its magnitudes.
    couplings = collect(_couplingsOn(q))
    pointwise(X::AbstractVecOrMat)::AbstractVecOrMat =
        _applyCouplings!(d .* X, couplings, X)
    magnitudes(X::AbstractVecOrMat)::AbstractVecOrMat =
        _applyCouplings!(Float64.(abs.(d)) .* X,
                         [(abs.(ξ), rows, cols)
                               for (ξ, rows, cols) in couplings], X)
    basis = N === nothing ? Matrix{TW}(I, n, n) : N
    A = onN(pointwise(basis))
    sizes = multiply(Float64.(abs.(basis))',
                     magnitudes(Float64.(abs.(basis))))
    # (‖A‖ by the largest row sum of its parts' magnitudes.)
    scale = fill!(similar(sizes, n), 0)
    scale .= vec(magnitudes(ones(n, 1)))
    for (rows, U, C, _) in soft
        absU = Float64.(abs.(U))
        scale[rows] .+= multiply(absU, multiply(
            Float64.(abs.(C)), multiply(absU', ones(length(rows)))))
    end
    for (rows, U, C, _) in soft
        Y = zeros(TW, size(U, 2), k)
        if N === nothing
            Y[:, rows] .= TW.(U')
        else
            Y .= _wideTimes(Matrix(U'), N[rows, :])
        end
        A .+= multiply(Y', multiply(C, Y))
        absY = Float64.(abs.(Y))
        sizes .+= multiply(absY', multiply(Float64.(abs.(C)), absY))
    end
    A = (A .+ A') ./ 2
    all(isfinite, A) || return nothing
    F = factorLU(A)
    F.info == 0 || return nothing
    inverse = _luSolution(F, Matrix{TW}(I, k, k))
    κ = Float64(opnorm(A, 1)) * Float64(opnorm(inverse, 1))
    (!conditioned || κ <= eps(RealT) / (_DENSE_GROWTH * eps(real(TW)))) ||
        return nothing
    h = _explicitLinear!(zeros(TW, n), q; on = _onHost)
    for (rows, U, C, β) in soft
        along = multiply(C, β)
        origin === nothing ||
            (along .+= multiply(C, vec(_wideTimes(Matrix(U'),
                                                  origin[rows]))))
        h[rows] .-= vec(_wideTimes(U, along))
    end
    origin === nothing || (h .-= pointwise(origin))
    r = sum(part -> size(part[2], 2), soft; init = 0)
    bound = _γ(n + r + 4, _wideRoundoff(TW)) .* sizes
    return _DensePoint{T, TW}(
        n, N, origin, A, F, vec(onN(h)), bound, interval,
        (1 + 1e-6) * maximum(scale; init = 0.0),
        (; grams = 0, sweeps = 0, raised = 0, left = 1.0, κ,
         factor = :dense, setup = :dense))
end

# What a dense solve in the wide type may lose beside the condition number
# of its matrix, in that type's roundings: the solve is taken where
# κ·`_DENSE_GROWTH`·ε_w ≤ ε, so that the working precision's digits are
# its own (`_densePoint`).
const _DENSE_GROWTH = 64

# What the reflections' rounding may change of the quadratic on the
# equalities' directions, as a part of ‖A‖ (`_densePoint`): 2ν + ν² + 2ζ +
# ζ², from F's columns, the factor R of them in the wide type and the rows
# n; nothing where R is not told from singular.
function _basisTilt(F::Matrix, R::Matrix{TW}, n::Integer
                    )::Union{Nothing, Float64} where {TW}
    p = size(R, 1)
    uw = _wideRoundoff(TW)
    γ = _γ(32 * n * p, uw)
    Z = solveTriangular(R, Matrix{TW}(I, p, p); upper = true)
    lacking = _normAbove(Matrix{TW}(I, p, p) - multiply(R, Z), uw) +
              _γ(p + 1, uw) * _normAbove(R, uw) * _normAbove(Z, uw)
    lacking < 1 / 2 || return nothing
    turned = γ * _normAbove(F, _boundRoundoff(eltype(F))) *
             _normAbove(Z, uw) / (1 - lacking)
    turned < 1 / 2 || return nothing
    ζ, ν = turned / (1 - turned), sqrt(n) * γ
    return (1 + 1e-6) * (2ν + ν^2 + 2ζ + ζ^2)
end

function _pointSolve(point::_DensePoint{T, TW}, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing;
                     rounds::Integer = 0, complement::Bool = false,
                     workspace::Workspace = Workspace()
                     )::Tuple where {T, TW}
    (; N, origin, F) = point
    lifted(Y::AbstractVecOrMat{TW})::Matrix{TW} =
        N === nothing ? Matrix(reshape(Y, size(Y, 1), :)) :
                        multiply(N, reshape(Y, size(Y, 1), :))
    taken = (; rounds = 0, stored = 0, estimate = Inf, cancellation = NaN,
             open = 0.0, products = 0, steps = 0, widened = 1)
    if w === nothing
        x = vec(lifted(_luSolution(F, point.force)))
        origin === nothing || (x .+= origin)
        return T.(x), taken
    end
    W = TW.(reshape(w, size(w, 1), :))
    X = T.(lifted(_luSolution(F, N === nothing ? W : multiply(N', W))))
    return w isa AbstractMatrix ? X : vec(X), taken
end

# The dense point's counts: the inertia of NᴴAN in the wide type, and
# certified, below any shift, for the quadratic as given: the count of the
# matrix less the shift lies between those of it moved by what the basis's
# rounding may change (`interval` of ‖A‖ and of the shift) either way, each
# certified for every matrix within the rounding of its formation, entry by
# entry (`_countWithin`).
_pointCount(point::_DensePoint)::Int = hermitianInertia(point.A)[2]
function _pointCounter(point::_DensePoint{T, TW},
                       q::Union{Nothing, Quadratic} = nothing; o...
                       )::Function where {T, TW}
    uw = _wideRoundoff(TW)
    function below(shift::Float64)::_Count
        A = copy(point.A)
        rounding = zeros(size(A, 1))
        for i in axes(A, 1)
            A[i, i] -= real(TW)(shift)
            rounding[i] = 2uw * (abs(Float64(real(A[i, i]))) + abs(shift))
        end
        within(z::AbstractVector)::AbstractVector =
            multiply(point.bound, z) .+ rounding .* z
        return _countWithin(A, within)
    end
    function counted(σ::Real; escalate::Bool = true)::_Count
        at = Float64(σ)
        by = (1 + 1e-6) * point.interval * (point.scale + abs(at)) +
             eps(Float64) * abs(at)
        iszero(by) && return below(at)
        low, high = below(at - by).low, below(at + by).high
        return _Count(clamp(low, low, high), low, max(low, high))
    end
    return counted
end
