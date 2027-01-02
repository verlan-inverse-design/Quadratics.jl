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
# the wide type throughout (the products by the package's kernel, of the
# working precision's matrices or of a wide one's words, `_wordsOf`, with
# the wide ones), and y solved in that type: by NᴴAN's LU factorization
# there where it is of at most `_DENSE_WIDE` rows, and else by refinement
# on the factorization of NᴴAN rounded to the working precision, as a
# point's small system is (`_solveSmall!`): the residuals by products in
# the wide type, then GMRES, then the LU factorization in the wide type
# where neither settles; x rounded once. Nothing where its condition number, by
# the one norm, exceeds ε/(64 ε_w): beyond that the wide type's own
# rounding shows in the working precision's digits (stiff families and a
# wall at once), and the factored form, which rounds each at its own size,
# is the solve.
# Nothing too where the equalities' columns are dependent to the type's
# resolution, as the package measures it of a Gram matrix (`gramRange`,
# `_dependenceThreshold`): the bordered systems refuse those, by name.
# `conditioned`:
# false for the matrix whatever its condition number, which the count's
# certificate reads where the factored form's does not hold: the signs of
# the eigenvalues ask less of the matrix than the solution does.
# `wall`: the columns of a wall's span that the solve names, which the
# point keeps and does not read, with the `amplification` and the `method`
# that a span's point would have made the held quadratic's point with: a
# refinement's correction makes it so (`_heldCorrection`).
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
function _densePoint(q::Quadratic; conditioned::Bool = true,
                     wall::Union{Nothing, AbstractVecOrMat} = nothing,
                     amplification::Real = 16, method = nothing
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
    # (Products with N and Nᴴ by the kernel, on their words: `_wordsOf`.)
    Nwords = N === nothing ? nothing : _wordsOf(N)
    Ntwords = N === nothing ? nothing : _wordsOf(Matrix(N'))
    onN(X::AbstractVecOrMat)::Matrix =
        N === nothing ? Matrix(reshape(X, size(X, 1), :)) :
                        _timesWords(Ntwords, reshape(X, size(X, 1), :))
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
        # (YᴴCY by the kernel: C and, without equalities, Y are of the
        # working precision.)
        CY = _wideTimes(T.(C), Y)
        A .+= N === nothing ? _wideTimes(T.(Matrix(Y')), CY) :
                              _timesWords(_wordsOf(Matrix(Y')), CY)
        absY = Float64.(abs.(Y))
        sizes .+= multiply(absY', multiply(Float64.(abs.(C)), absY))
    end
    A = (A .+ A') ./ 2
    all(isfinite, A) || return nothing
    system = _denseSystem(A, T)
    κ = _denseCondition(system; conditioned)
    κ === nothing && return nothing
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
    bound = _γ(n + r + 4, _boundRoundoff(TW)) .* sizes
    return _DensePoint{T, TW}(
        n, N, Nwords, Ntwords, origin, A, system, vec(onN(h)), bound,
        interval,
        (1 + 1e-6) * maximum(scale; init = 0.0),
        wall === nothing ? nothing :
        (; columns = Matrix{T}(reshape(wall, size(wall, 1), :)),
         options = (; amplification, method)),
        (; grams = 0, sweeps = 0, raised = 0, left = 1.0, κ,
         factor = :dense, setup = :dense))
end

# The dense point's system: NᴴAN in the wide type, with its words for the
# products (`_wordsOf`), and fl(NᴴAN) factored in the working precision,
# by Cholesky where it is positive definite and by LU otherwise, as a
# point's small system is (`_smallSystem`).
function _denseSystem(A::Matrix{TW}, ::Type{T}
                      )::_DenseSystem{T, TW} where {T, TW}
    M = T.(A)
    R, definite = _upperCholesky(M)
    return _DenseSystem{T, TW}(A, _wordsOf(A), definite ? R : factorLU(M),
                               definite, nothing, 0, 0)
end

# κ = ‖A‖₁‖A⁻¹‖₁ of the dense point's matrix A, or nothing where it exceeds
# ε/(`_DENSE_GROWTH` ε_w), or, `conditioned` false, where A is singular
# alone. Read off the inverse of fl(A) in the working precision where that
# decides: where A's κ is within the limit, far below 1/ε, that inverse is
# A⁻¹ to a few per cent, and where it is beyond, that inverse's norm is of
# the order of 1/(kε‖A‖) or more (it is the inverse of a matrix within
# about kε‖A‖ of A, whose least singular value is at most that much more
# than A's), so that a κ read more than 2^10 from the limit either way is
# on the side of it where A's own is. Nearer the limit, and where the working
# precision's factorization broke down, by A's LU factorization in the
# wide type, which its solves keep.
function _denseCondition(system::_DenseSystem{T, TW}; conditioned::Bool
                         )::Union{Nothing, Float64} where {T, TW}
    A = system.A
    k = size(A, 1)
    limit = eps(real(T)) / (_DENSE_GROWTH * eps(real(TW)))
    normA = Float64(opnorm(A, 1))
    if system.definite || system.F.info == 0
        inverse = _smallFactorSolve(system, Matrix{T}(I, k, k))
        κ = normA * Float64(opnorm(inverse, 1))
        if isfinite(κ)
            conditioned || return κ
            κ <= limit / _DENSE_MARGIN && return κ
            κ >= limit * _DENSE_MARGIN && return nothing
        end
    end
    system.wide = factorLU(A)
    system.wide.info == 0 || return nothing
    κ = normA * Float64(opnorm(_luSolution(system.wide,
                                           Matrix{TW}(I, k, k)), 1))
    return !conditioned || κ <= limit ? κ : nothing
end

# How far from the dense point's limit on κ the working precision's
# reading of it decides (`_denseCondition`).
const _DENSE_MARGIN = 2.0^10

# The product of NᴴAN with y in the wide type, and that system formed
# there, for `_solveSmall!`.
(_timesSmall(system::_DenseSystem{T, TW}, y::AbstractVector{TW}
             )::Vector{TW}) where {T, TW} = vec(_timesWords(system.words, y))
_wideSystem(system::_DenseSystem)::Matrix = system.A

# A matrix M of the wide type as its words' matrices side by side,
# [M_hi M_lo] in the working precision, so that MX in the wide type is one
# product of the package's kernel, [M_hi M_lo][X; X] (`_timesWords`: the
# words' sum is M exactly, and the kernel's sums round once); where the
# wide type is the hardware's, M itself, and MX its product.
_wordsOf(M::Matrix{<:LinearAlgebra.BlasFloat})::Matrix = M
_wordsOf(M::Matrix{Twice64})::Matrix{Float64} =
    [first.(_words.(M)) last.(_words.(M))]
function _wordsOf(M::Matrix{Complex{Twice64}})::Matrix{ComplexF64}
    re, im = _words.(real.(M)), _words.(imag.(M))
    return [complex.(first.(re), first.(im)) complex.(last.(re), last.(im))]
end
(_timesWords(words::Matrix{TW}, X::AbstractVecOrMat{TW}
             )::AbstractVecOrMat{TW}) where {TW} = multiply(words, X)
(_timesWords(words::Matrix, X::AbstractVecOrMat{TW}
             )::Matrix{TW}) where {TW} = _wideTimes(words, [X; X])

# The rows up to which a dense point's system is solved by its LU
# factorization in the wide type, made at the first solve and kept, and
# beyond which by refinement on the working precision's (`_solveSmall!`).
# Refinement spares a solve that factorization, of the order of the cube
# of the rows in the wide type's arithmetic, and takes two products in the
# wide type and three solves in the working precision a right-hand side,
# where the factorization takes two substitutions. On one block of n rows
# under n columns (an efficiency core): at 12 rows the factorization is 5
# µs, 3 % of a merged solve, and a right-hand side 1.2 µs by it against
# 3.7 by refinement; at 32 rows 79 µs, 8 %, and 8.2 against 15.7; at 48
# rows 0.26 ms, 11 %, and 18 against 31, so that it pays from twenty
# right-hand sides there and from two at 12 rows; at 96 rows 2.1 ms, 18 %,
# and 72 against 110. A dual solve asks a few hundred right-hand sides of
# a point: with refinement at every size its solves on quadratics of 12 to
# 30 rows took a quarter to a half more than with the factorization
# (experimental/mergedScaling). The rule is the system's size alone, so
# that which of the two a column takes does not depend on what is solved
# with it: they round the same solution in the wide type, and agree but
# for a tie in the last place.
const _DENSE_WIDE = 48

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
    uw = _boundRoundoff(TW)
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
    # (A refinement's correction beside the wall's span: the complement's
    # part alone, which is the held quadratic's to solve.)
    complement && w !== nothing && point.wall !== nothing &&
        return _heldCorrection(q, point.wall, w, workspace)
    (; N, origin, system) = point
    lifted(Y::Matrix{TW})::Matrix{TW} =
        N === nothing ? Y : _timesWords(point.Nwords, Y)
    # (A system of at most `_DENSE_WIDE` rows by its factorization in the
    # wide type, every column of every solve; a larger one each column by
    # `_solveSmall!`. The steps and the solves in the wide type are counted
    # on the point's system. The package's own substitutions take a column
    # as they take it alone, but answer a block with a column that is not
    # finite by none that is: each column alone then. A library's, of the
    # hardware's wide type, are given one column at a time. So this
    # system's solution of a column is the same whatever is solved with
    # it; the products with the basis N around it are the library's of all
    # the columns at once where the wide type is the hardware's, which may
    # round another way in the last place.)
    function solved(V::AbstractVecOrMat{TW})::Matrix{TW}
        V = reshape(V, size(V, 1), :)
        direct = size(V, 1) <= _DENSE_WIDE
        if direct
            system.wide === nothing && (system.wide = factorLU(system.A))
            system.widened += size(V, 2)
            if system.wide.backend isa JuliaBackend
                block = _luSolution(system.wide, V)
                (size(V, 2) == 1 || all(isfinite, block)) && return block
            end
        end
        Y = similar(V, TW, size(V))
        for j in axes(V, 2)
            Y[:, j] .= direct ? _luSolution(system.wide, V[:, j]) :
                                _solveSmall!(system, V[:, j])
        end
        return Y
    end
    if w === nothing
        x = vec(lifted(solved(point.force)))
        origin === nothing || (x .+= origin)
        X = T.(x)
    else
        W = TW.(reshape(w, size(w, 1), :))
        X = T.(lifted(solved(N === nothing ? W :
                                 _timesWords(point.Ntwords, W))))
        w isa AbstractMatrix || (X = vec(X))
    end
    return X, (; rounds = 0, stored = 0, estimate = Inf, cancellation = NaN,
               open = 0.0, products = 0, steps = system.steps,
               widened = system.widened)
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
    uw = _boundRoundoff(TW)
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
