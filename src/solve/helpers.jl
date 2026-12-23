# The helpers that the direct and iterative methods share: arrays like
# others, column reductions, residuals and errors, orthonormalization
# and Rayleigh–Ritz, all of them safe on a GPU.

# =============================================================================
# Shared helpers (GPU safe)
# =============================================================================

(_zerosLike(proto, ::Type{T}, dims...)::AbstractArray{T}) where {T} =
    fill!(similar(proto, T, dims...), 0)

_asMatrix(V::AbstractVector)::AbstractMatrix = reshape(V, :, 1)
_asMatrix(V::AbstractMatrix)::AbstractMatrix = V

# The wall sources W as a dense matrix of the solve's element type (nothing
# for solve(q)): W itself when it is one, since it is only read, a converted
# copy otherwise.
function _columns(q::Quadratic, W)::Union{Nothing, AbstractMatrix}
    W === nothing && return nothing
    T = promote_type(eltype(q), eltype(W))
    return (W isa DenseArray && eltype(W) === T) ? _asMatrix(W) :
           _copyAs(T, _asMatrix(W))
end

# -----------------------------------------------------------------------------
# Equalities: the projector onto S's directions
# -----------------------------------------------------------------------------

# The projector of q's equalities (`Equalities`), nothing without any:
# their Gram matrix G = FᴴF, formed over the groups that share blocks and
# factored once, on the host, with their offsets φ, read there once. The
# columns are taken as independent: the direct methods check it where they
# take them (`_checkIndependent`), the public `equalityProjector` checks
# it, and the methods by products, which hold the equalities through the
# projector alone, take `_independentProjector`.
function _equalityProjector(q::Quadratic
                            )::Union{Nothing, EqualityProjector}
    groups = _equalityGroups(q)
    isempty(groups) && return nothing
    return _groupsProjector(q.layout, groups)
end

# The projector of q's equalities for a method by products: their columns
# checked, to the type's resolution (`_dependenceThreshold`), to be
# independent. An identity stated twice leaves the Gram matrix singular:
# exactly, and its solves throw, or to rounding, and a method would hold
# the quadratic to directions that rounding made (a check by Lanczos
# converged on a large negative eigenvalue there). A Lagrangian checks its
# objective's once, where it is built.
function _independentProjector(q::Quadratic{T}
                               )::Union{Nothing, EqualityProjector} where {T}
    projector = _equalityProjector(q)
    projector === nothing ||
        _checkIndependent(projector.gram, projector.columns,
                          _dependenceThreshold(real(T)))
    return projector
end

# The projector of q's equalities on its rows: q's own, and for a mixed
# quadratic its realification's, whose rows are q's (a complex equality
# there is the two real ones of its real and imaginary parts): what an
# operation that holds q's vectors as rows projects with, a Lagrangian's
# and a refinement's among them.
_rowsProjector(q::Quadratic)::Union{Nothing, EqualityProjector} =
    _equalityProjector(isMixed(q) ? _realification(q) : q)

# The projector of the equality groups `groups` on `layout`: q's own
# (`_equalityProjector`), or those a method adds (the wall's span,
# src/solve/wall.jl).
function _groupsProjector(layout::BlockLayout, groups)::EqualityProjector
    G = _stackedGram(layout, groups)
    G = (G .+ G') ./ 2
    return EqualityProjector(layout, groups, _groupColumns(groups), G,
                              factorLU(G), _stackedOffsets(groups))
end

# The offsets of groups stacked in their order, a new vector on the host
# (one transfer from a device).
_stackedOffsets(groups)::Vector =
    reduce(vcat, map(vec, _allOnHost([group.β for group in groups])))

# G⁻¹·rhs: through the factorization for a right-hand side of G's element
# type, and with the promotion of both for another (a complex field of a
# real quadratic). A right-hand side that is not finite (the measurements
# of a singular solve's solution) gives NaN, as a product with it would:
# the factorization is not asked.
function _gramSolve(projector::EqualityProjector,
                    rhs::AbstractMatrix)::Matrix
    all(isfinite, rhs) ||
        return fill(convert(float(eltype(rhs)), NaN), size(rhs))
    return eltype(rhs) === eltype(projector.gram) ?
           solveLU(projector.factorization, rhs) :
           solveLU(projector.gram, rhs)
end

# FᴴX, a row per equality (m × k, on the host), for the columns of X: each
# group's rows measured on X's device, and brought over at once. With
# `support`, a list of blocks outside which X is zero, the rows of the
# groups that share none of them are zeros, not measured (`_restricted`
# says when that is exact).
function _equalityMeasure(projector::EqualityProjector, X::AbstractMatrix,
                          support = nothing)::Matrix
    (; layout, groups, columns) = projector
    m = last(last(columns))
    T = promote_type(eltype(X), mapreduce(eltype, promote_type, groups))
    if support === nothing
        measured = similar(_dataArray(X), T, m, size(X, 2))
        for (group, range) in zip(groups, columns)
            view(measured, range, :) .= _measure(layout, group, X)
        end
        return _onHost(measured)
    end
    measured = zeros(T, m, size(X, 2))
    sharing = [g for (g, group) in enumerate(groups)
               if _sharesBlock(layout, group.support, support)]
    isempty(sharing) && return measured
    ranges = _consecutiveRanges([length(columns[g]) for g in sharing])
    gathered = similar(_dataArray(X), T, last(last(ranges)), size(X, 2))
    for (g, range) in zip(sharing, ranges)
        view(gathered, range, :) .= _measure(layout, groups[g], X)
    end
    host = _onHost(gathered)
    for (g, range) in zip(sharing, ranges)
        measured[columns[g], :] .= view(host, range, :)
    end
    return measured
end

# Whether two supports (nothing for every block) share a block.
_sharesBlock(layout::BlockLayout, a, b)::Bool =
    !isdisjoint(something(a, _allBlocks(layout)),
                something(b, _allBlocks(layout)))

# The equalities' offsets φ, stacked (on the host, read when the projector
# was formed).
_equalityOffsets(projector::EqualityProjector)::Vector = projector.offsets

# X − F·coefficients, in place (coefficients m × k, on the host, copied to
# X's device at once). With `skipZeros`, a group whose coefficients are all
# zero is left out (`_restricted` says when that is exact).
function _subtractEqualities!(X::AbstractMatrix,
                              projector::EqualityProjector,
                              coefficients::AbstractMatrix;
                              skipZeros::Bool = false)::AbstractMatrix
    (; layout, groups, columns) = projector
    onDevice = _onDeviceOf(X, coefficients)
    for (group, range) in zip(groups, columns)
        skipZeros && all(iszero, view(coefficients, range, :)) && continue
        _addFactorProduct!(X, layout, group, onDevice[range, :], -1)
    end
    return X
end

# X onto S or onto its directions, in place: each column x becomes
# x − F G⁻¹(Fᴴx + φ), the nearest point of S, with `offsets` (a solution),
# and Px = x − F G⁻¹Fᴴx without (a field, a residual, an eigenvector).
# Nothing to do without a projector.
_ontoEqualities!(X::AbstractMatrix, ::Nothing, offsets::Bool)::AbstractMatrix =
    X
function _ontoEqualities!(X::AbstractMatrix, projector::EqualityProjector,
                          offsets::Bool)::AbstractMatrix
    errors = _equalityMeasure(projector, X)
    offsets && (errors .+= _equalityOffsets(projector))
    return _subtractEqualities!(X, projector, _gramSolve(projector, errors))
end

# The projector with its Gram matrix formed and factored in T, for errors
# computed in another precision than the quadratic's (a refinement's
# residuals in twice the working precision): F's columns in T, then FᴴF.
# The offsets stay as they are stored.
function _projectorIn(::Type{T}, projector::EqualityProjector
                      )::EqualityProjector where {T}
    m = last(last(projector.columns))
    F = _subtractEqualities!(zeros(T, _dimension(projector.layout), m),
                             projector, -Matrix{T}(I, m, m))
    G = _equalityMeasure(projector, F)
    G = (G .+ G') ./ 2
    return EqualityProjector(projector.layout, projector.groups,
                              projector.columns, G, factorLU(G),
                              projector.offsets)
end

# What a point and fields off S leave uncertain (the columns of X: a point
# x̃ with `offsets`, fields without): for each column its nearest point on
# S, x̃ − Ne with e = Fᴴx̃ + φ and N = F G⁻¹, as the step −Ne (n × k, in X's
# precision, on its device) and the errors e (m × k, on the host).
function _stepsOntoEqualities(X::AbstractMatrix,
                              projector::EqualityProjector,
                              offsets::Bool)::Tuple{AbstractMatrix, Matrix}
    errors = _equalityMeasure(projector, X)
    offsets && (errors .+= _equalityOffsets(projector))
    steps = fill!(similar(X, promote_type(eltype(X), eltype(errors)),
                          size(X)...), 0)
    _subtractEqualities!(steps, projector, _gramSolve(projector, errors))
    return steps, errors
end

# ‖Fᴴx + φ‖∞ over the columns of X (‖FᴴX‖∞ without `offsets`): the
# equalities' own error, zero without a projector.
_equalityError(X::AbstractMatrix, ::Nothing, offsets::Bool)::Float64 = 0.0
function _equalityError(X::AbstractMatrix, projector::EqualityProjector,
                        offsets::Bool)::Float64
    errors = _equalityMeasure(projector, X)
    offsets && (errors .+= _equalityOffsets(projector))
    return Float64(maximum(abs, errors; init = zero(real(eltype(errors)))))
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

# A unit vector on the directions of S, in place: projected and normalized
# again; as it is without a projector.
_onDirections(w::AbstractVector, ::Nothing)::AbstractVector = w
function _onDirections(w::AbstractVector,
                       projector::EqualityProjector)::AbstractVector
    _ontoEqualities!(_asMatrix(w), projector, false)
    w ./= norm(w)
    return w
end

# Conjugate residuals on M·y = r from zero, column by column, in r's element
# type on the host: `times(X)` is M·X for a Hermitian M, and for the columns
# of a subspace that M keeps where the caller projects inside it. The steps
# go on while each brings ‖r‖_F to half or less, at most `steps` of them,
# one product apiece and one more. Returns y, or nothing where the steps do
# not bring ‖r‖_F to half of what it was.
#
# What it is for: a solve through the structure in the working precision
# leaves ε‖A‖ of its solution's length as residual along a direction that
# is stiff against the rest of A (a column's weight ‖u‖²|c| far above the
# other parts': the solution's component there is small, and rounds at ε of
# its length), and a refinement through the same structure gains nothing
# there, its right-hand side cancelling along that direction. In a Krylov
# space of r each such direction is an isolated eigenvalue, which one step
# removes (developer notes §6, "A stiff direction beside the span"). The
# caller sets the precision of an extended type (`_extended`).
function _conjugateResiduals(times, r::Matrix,
                             steps::Integer)::Union{Nothing, Matrix}
    RE = real(eltype(r))
    columnDots(X, V)::Vector = [real(dot(view(X, :, k), view(V, :, k)))
                                for k in axes(X, 2)]
    ratio(a, b)::Real = iszero(b) || !isfinite(a / b) ? zero(RE) : a / b
    y = zeros(eltype(r), size(r))
    ρ, p = copy(r), copy(r)
    Bρ = times(ρ)
    Bp = copy(Bρ)
    ρBρ = columnDots(ρ, Bρ)
    initial = previous = sum(abs2, ρ)
    for step in 1:steps
        α = ratio.(ρBρ, columnDots(Bp, Bp))
        y .+= p .* transpose(α)
        ρ .-= Bp .* transpose(α)
        current = sum(abs2, ρ)
        progress = 4 * current <= previous
        previous = current
        (progress && step < steps) || break
        Bρ = times(ρ)
        next = columnDots(ρ, Bρ)
        β = ratio.(next, ρBρ)
        ρBρ = next
        p .= ρ .+ p .* transpose(β)
        Bp .= Bρ .+ Bp .* transpose(β)
    end
    return 4 * previous <= initial ? y : nothing
end

# The most steps of conjugate residuals that a polish takes
# (`_conjugateResiduals`): one for each level of stiffness in A, of which a
# quadratic has few (an objective's column above its constraints'
# multipliers).
const _STIFF_POLISH_STEPS = 6

# Column norms and column inner products, one scalar per column on the host.
_columnNorms(X::AbstractMatrix)::Vector{<:Real} =
    vec(Array(sqrt.(sum(abs2, _reducible(X); dims = 1))))
_columnDots(X::AbstractMatrix, Y::AbstractMatrix)::Vector =
    vec(Array(_columnSums(_innerTerm, X, Y)))

# The Rayleigh quotient xᴴ(Ax) of a unit column x, from x and the product Ax.
_rayleighQuotient(x::AbstractMatrix, Ax::AbstractMatrix)::Real =
    real(only(_columnDots(x, Ax)))

# A host vector as a 1 × m row on the device of `like`, for scaling columns.
_deviceRow(like, v::AbstractVector)::AbstractMatrix =
    _onDeviceOf(like, reshape(collect(v), 1, :))

# Random starting vectors: drawn on the host (in Float64, then converted, so
# that every precision sees the same numbers) and copied to the device.
(_randomBlock(rng, proto, ::Type{T}, n, k)::AbstractMatrix{T}) where {T} =
    _onDeviceOf(proto, T.(randn(rng, T <: Complex ? ComplexF64 : Float64,
                                n, k)))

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
    return residuals, Float64(maximum(residuals; init = 0.0)),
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

# The |D| preconditioner as the vector of its inverse entries, or nothing.
# With couplings these are the inverse entries of |D_T| from the
# factorization P = T D_T Tᴴ at σ = 0, the preconditioner being
# T⁻ᴴ|D_T|⁻¹T⁻¹.
function _diagonalPreconditioner(q::Quadratic, kind::Symbol, normA,
                                 factor = nothing
                                 )::Union{Nothing, AbstractVector}
    (kind === :none || iszero(normA)) && return nothing
    if factor === nothing
        q.D === nothing && return nothing
        magnitudes = abs.(q.D.diag)
    else
        magnitudes = abs.(factor.d)
    end
    return ifelse.(iszero.(magnitudes), inv(normA), inv.(magnitudes))
end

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
        σ, Q = hermitianEigen(Array(multiply(X', X)) .* scaling .*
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
        overlaps = Array(multiply(V', new))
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
    H = Array(multiply(V', AV))
    return hermitianEigen((H + H') / 2)
end
