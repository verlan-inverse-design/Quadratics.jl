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
# Nothing too where the equalities' columns are dependent. `conditioned`:
# false for the matrix whatever its condition number, which the count's
# certificate reads where the factored form's does not hold: the signs of
# the eigenvalues ask less of the matrix than the solution does.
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
    N, origin = nothing, nothing
    if p > 0
        F, φ = zeros(T, n, p), zeros(T, p)
        at = 0
        for g in hard
            columns = at+1:at+size(g.U, 2)
            F[rowsOf(g), columns] .= Array(g.U)
            φ[columns] .= Array(g.β)
            at = last(columns)
        end
        Q, R = columnQR(TW.(F); full = true)
        R = R[1:p, :]
        sizeR = Float64.(abs.(diag(R)))
        all(>(sqrt(eps(RealT)) * maximum(sizeR)), sizeR) || return nothing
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
    F = factorLU(A)
    F.info == 0 || return nothing
    inverse = _luSolution(F, Matrix{TW}(I, k, k))
    κ = Float64(opnorm(A, 1)) * Float64(opnorm(inverse, 1))
    (!conditioned || κ <= eps(RealT) / (64 * eps(real(TW)))) || return nothing
    h = q.b === nothing ? zeros(TW, n) : TW.(Array(q.b))
    if q.offsets !== nothing
        for part in q.offsets
            h .+= TW.(Array(part.d)) .* TW.(Array(part.o))
        end
    end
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
        n, N, origin, A, F, vec(onN(h)), bound,
        (; grams = 0, sweeps = 0, raised = 0, left = 1.0, κN = NaN,
         κK = κ, factor = :dense, setup = :dense))
end

function _pointSolve(point::_DensePoint{T, TW}, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0, residual::Symbol = :factored
                 )::Tuple where {T, TW}
    (; N, origin, F) = point
    lifted(Y::AbstractVecOrMat{TW})::Matrix{TW} =
        N === nothing ? Matrix(reshape(Y, size(Y, 1), :)) :
                        multiply(N, reshape(Y, size(Y, 1), :))
    taken = (; rounds = 0, stored = 0, estimate = Inf, cancellation = NaN,
             steps = 0, widened = 1)
    if w === nothing
        x = vec(lifted(_luSolution(F, point.force)))
        origin === nothing || (x .+= origin)
        return T.(x), taken
    end
    W = TW.(reshape(w, size(w, 1), :))
    X = T.(lifted(_luSolution(F, N === nothing ? W : multiply(N', W))))
    return w isa AbstractMatrix ? X : vec(X), taken
end

# The dense point's counts: the inertia of NᴴAN in the wide type; certified
# for every matrix within the rounding of its formation, entry by entry
# (`_countWithin`), which is A on the subspace of the computed N.
_pointCount(point::_DensePoint)::Int = hermitianInertia(point.A)[2]
function _certifiedPointCount(point::_DensePoint)::Tuple
    within(z::AbstractVector)::AbstractVector = multiply(point.bound, z)
    counted = _countWithin(point.A, within)
    return _isCertain(counted) ? counted.value : nothing, 0.0
end
_certifiedPointCount(point::_DensePoint, q::Quadratic)::Tuple =
    _certifiedPointCount(point)
