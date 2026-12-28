# What a solve and a check report of their result, for every method: the
# right-hand sides as columns, the errors of a solution and their norms, the
# residuals as normwise backward errors, and the eigenpair's residual.

# The wall sources W as a dense matrix of the solve's element type (nothing
# for solve(q)): W itself when it is one, since it is only read, a converted
# copy otherwise.
function _columns(q::Quadratic, W)::Union{Nothing, AbstractMatrix}
    W === nothing && return nothing
    T = promote_type(eltype(q), eltype(W))
    return (W isa DenseArray && eltype(W) === T) ? _asMatrix(W) :
           _copyAs(T, _asMatrix(W))
end

# The eigenpair certificate ‖Aw − λw‖/‖A‖ of a unit vector w; with the
# projector of q's equalities, of a unit direction of S, the residual
# projected onto S's directions.
_eigenResidual(q::Quadratic, w, λ, normA)::Float64 =
    normA > 0 ? Float64(norm(applyA(q, w) .- λ .* w) / normA) : 0.0
_eigenResidual(q::Quadratic, w, λ, normA, ::Nothing)::Float64 =
    _eigenResidual(q, w, λ, normA)
function _eigenResidual(q::Quadratic, w, λ, normA,
                        projector::EqualityProjector)::Float64
    normA > 0 || return 0.0
    e = _asMatrix(applyA(q, w) .- λ .* w)
    return Float64(norm(_ontoEqualities!(e, projector, false)) / normA)
end

# The Rayleigh quotient xᴴ(Ax) of a unit column x, from x and the product Ax.
_rayleighQuotient(x::AbstractMatrix, Ax::AbstractMatrix)::Real =
    real(only(_columnDots(x, Ax)))

# The residual of each column, its normwise backward error
# ‖eⱼ‖/(‖A‖‖xⱼ‖ + ‖rhsⱼ‖).
function _residuals(E, X, normA, rhsNorms)::Vector{<:Real}
    errorNorms = _columnNorms(E)
    scales = normA .* _columnNorms(X) .+ rhsNorms
    # A zero error is exact even when the scale is zero too (a zero column);
    # non-finite solutions stay non-finite and are reported as singular.
    return [iszero(e) ? zero(e) : e / scale
            for (e, scale) in zip(errorNorms, scales)]
end

# The largest of the columns' residuals, zero where there is no column.
_largest(residuals::Vector{<:Real})::Real =
    maximum(residuals; init = zero(eltype(residuals)))

# The norms of a solve's right-hand sides, the scale of its residuals: the
# columns' for fields (`Wmatrix`), and for solve(q) (`Wmatrix === nothing`)
# ‖b − UCβ‖, formed explicitly for this alone (`explicit`: b + Σₜ Dₜoₜ where
# the caller has formed it, as `_stationaryRightHandSide!` takes it).
function _rhsNorms(q::Quadratic{T}, Wmatrix, workspace::Workspace,
                   explicit = missing)::Vector{<:Real} where {T}
    Wmatrix === nothing || return _columnNorms(Wmatrix)
    return [norm(_stationaryRightHandSide!(
        _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q,
        explicit))]
end

# The true errors of solutions X, from which a solve's certificates come:
# E = rhs − A·X by q's parts (`_solveErrors!`: solve(q)'s for
# `Wmatrix === nothing`), projected onto S's directions with the projector
# of q's equalities (as they are with nothing), in the workspace's array
# `role`, of the shape of `like` and the promotion of its element type
# with q's.
function _trueErrors(q::Quadratic{T}, X::AbstractMatrix, Wmatrix, projector,
                     workspace::Workspace, role::Symbol = :errors;
                     like::AbstractMatrix = X)::AbstractMatrix where {T}
    E = _scratch(workspace, role, like, promote_type(T, eltype(like)),
                 size(like)...)
    return _ontoEqualities!(_solveErrors!(E, q, X, Wmatrix), projector, false)
end

# q's certificates of solutions X that a solve left on S, as a result
# states them: each column's residual, of its true error on S's directions
# (`_trueErrors`, in the workspace's array `role`) relative to
# ‖A‖‖x‖ + ‖rhs‖ with `normA` for ‖A‖; their largest; and the equalities'
# own error at X (`_equalityError`). Where a residual is not finite the
# last two are Inf (the error 0 without equalities).
function _solutionCertificates(q::Quadratic, X::AbstractMatrix, Wmatrix,
                               projector, normA::Real, workspace::Workspace,
                               role::Symbol
                               )::Tuple{Vector{<:Real}, Float64, Float64}
    rhsNorms = _rhsNorms(q, Wmatrix, workspace)
    E = _trueErrors(q, X, Wmatrix, projector, workspace, role)
    residuals = _residuals(E, X, normA, rhsNorms)
    all(isfinite, residuals) ||
        return residuals, Inf, projector === nothing ? 0.0 : Inf
    return residuals, Float64(_largest(residuals)),
           _equalityError(X, projector, Wmatrix === nothing)
end

# The errors E = rhs − A·X, computed from the parts of q into E (which must
# not alias X), of element type promote_type(eltype(q), eltype(X)). For
# `solve(q)` (W = nothing) this is b − Dx − UC(Uᴴx + β), half the gradient of
# q, in the factored form that keeps squared residuals exact, with the
# diagonal's offsets as −D_t(x − o_t); for `solve(q, W)` it is W − AX.
function _solveErrors!(E::AbstractMatrix, q::Quadratic, X::AbstractMatrix,
                       W)::AbstractMatrix
    W === nothing || return (applyA!(E, q, X); E .= W .- E)
    _pointwiseErrors!(E, q, X)
    if q.lowRank !== nothing
        for group in q.lowRank
            ζ = _measure(q.layout, group, X) .+ group.β
            _addFactorProduct!(E, q.layout, group, multiply(group.C, ζ), -1)
        end
    end
    q.rules === nothing || _applyRules!(E, q, X, -1)
    q.b === nothing || (E .+= q.b)
    return E
end

# −(D + Ξ)X into E, with the diagonal's offsets as −D_t(x − o_t), so that
# they stay with x (`_solveErrors!`).
function _pointwiseErrors!(E::AbstractMatrix, q::Quadratic,
                           X::AbstractMatrix)::AbstractMatrix
    if q.offsets !== nothing          # −D_t(x − o_t): the offsets kept with x
        fill!(E, 0)
        foreach(part -> (E .-= part.d .* (X .- part.o)), q.offsets)
    else
        q.D === nothing ? fill!(E, 0) : (E .= .-q.D.diag .* X)
    end
    q.couplings === nothing || _applyCouplings!(E, q, X, -1)
    return E
end

# The right-hand side b − UCβ of solve(q), formed explicitly (for the
# iterative methods and the scale of the residual only), into `rhs`; from
# `explicit`, b + Σₜ Dₜoₜ as `_explicitLinear(q)` gives it, when the caller
# has formed that already.
function _stationaryRightHandSide!(rhs::AbstractVector, q::Quadratic,
                                   explicit = missing)::AbstractVector
    if explicit === missing                   # b + Σₜ Dₜoₜ
        _explicitLinear!(rhs, q)
    else                       # the same, already formed by _explicitLinear
        explicit === nothing ? fill!(rhs, 0) : copyto!(rhs, explicit)
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            _addFactorProduct!(rhs, q.layout, group,
                               multiply(group.C, group.β), -1)
        end
    end
    return rhs
end
