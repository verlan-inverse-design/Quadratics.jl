# Equalities by products (developer notes §7, "Equalities by products"): how
# the iterative methods hold a quadratic to Fᴴx + φ = 0 (`Equalities`).
#
# Write G = FᴴF, P = I − F G⁻¹Fᴴ for the projector onto S's directions,
# Π = I − P for the one onto the equalities' span, and x₀ = −F G⁻¹φ for the
# point of least norm on S. The restricted quadratic of q is
#
#     q_S(z) = q(x₀ + Pz) − σ‖Πz‖²   (less a constant),
#
# an ordinary quadratic of z, with no equalities. Its operator
# A_S = PAP + σΠ is A on S's directions and σ on the equalities' span, two
# invariant subspaces, so that with σ ≥ ‖A‖
#
# - its maximizer z⋆ lies on the directions, and x₀ + z⋆ maximizes q over S;
# - A_S⁻¹(PW) are the fields of W on S, the columns of the constrained
#   inverse Z(ZᴴAZ)⁻¹ZᴴW for a basis Z of the directions;
# - its least eigenvalue and its vector are those of A on the directions.
#
# So an iterative method holds the equalities by running, as it is, on the
# restricted quadratic, and nothing inside it knows of them. The parts of
# q_S are q's own where the equalities leave them alone:
#
# - a factor group keeps its core and takes the columns PU_g with the
#   offsets β_g + U_gᴴx₀, exactly (U_gᴴ(x₀ + Pz) + β_g), so that a stiff
#   core stays the core of its own columns; a group that the equalities do
#   not meet (FᴴU_g = 0) stays as it is;
# - the pointwise part B = D + Ξ stays as it is, its offsets moved by x₀,
#   and the difference PBP − B + σΠ is one more factor group, on the
#   columns [F  BF/σ] with the core
#
#       ⎡ G⁻¹(FᴴBF)G⁻¹ + σG⁻¹   −σG⁻¹ ⎤
#       ⎣ −σG⁻¹                   0    ⎦ ;
#
# - the linear part is Pb − Πg − Ξx₀, with g = Σₜ Dₜ(oₜ − x₀) − Ξx₀ half
#   the gradient of the pointwise part at x₀ (the stored parts give
#   g + Ξx₀ along z, the restriction Pg).
#
# The constant is not kept: values are q's, at the point taken back to S.
#
# A preconditioner M of the iteration is held as A is (developer notes §7,
# "The preconditioner held to the directions"; `_heldPreconditioner` below):
# M_S = PMP + σΠ, whose inverse is that of M on the directions and 1/σ on
# the equalities' span, so that the preconditioned operator is the identity
# on the span and σ is in no iterate. It is formed from applications of M⁻¹
# alone, whatever M is.

# The restricted quadratic of q, held to equalities (see above), with its
# projector, σ = normBound(q) (1 for a zero operator), normBound(q), and
# the equalities' columns F on every row with G⁻¹, for a preconditioner
# held to the directions.
#
# Per factor group it takes one transfer each way (FᴴU_g to the host, the
# coefficients G⁻¹FᴴU_g back), and skips what is exactly zero: the rows of
# FᴴU_g of the equality groups that share no block with the group, and the
# subtraction of an equality group whose coefficients are zero. Neither
# changes a bit where the equalities' columns are finite: a product with a
# zero is then a zero, the measurements accumulate into +0, and adding ±0
# to the group's columns, which hold no −0 (they too are accumulated into
# +0), leaves them as they are. Except on the host in complex arithmetic:
# there faer's products turn +0 into −0 when they subtract a zero product
# (measured on 2026-12-16), so every subtraction is made.
#
# `σ` gives the operator's value on the equalities' span in normBound's
# place, for the tests: any σ ≥ ‖A‖ gives the same solutions, and a
# preconditioner held to the directions the same iterations.
function _restricted(q::Quadratic{T},
                     projector::EqualityProjector = _equalityProjector(q);
                     σ::Union{Nothing, Real} = nothing
                     )::_Restricted where {T}
    RealT = real(T)
    n, layout = q.n, q.layout
    like = _prototype(q)
    m = last(last(projector.columns))
    onDevice(A) = _onDeviceOf(like, A)
    # F on every row, G⁻¹ on the host, and the shift x₀ (n × 1).
    F = _subtractEqualities!(_zerosLike(like, T, n, m), projector,
                             -Matrix{T}(I, m, m))
    Ginv = _gramSolve(projector, Matrix{T}(I, m, m))
    Ginv = (Ginv .+ Ginv') ./ 2
    φ = _equalityOffsets(projector)
    shifted = any(!iszero, φ)
    x₀ = _subtractEqualities!(_zerosLike(like, T, n, 1), projector,
                              reshape(Ginv * φ, :, 1))
    normA = RealT(normBound(q))
    σ = σ === nothing ? normA : RealT(σ)
    (isfinite(σ) && σ > 0) || (σ = one(RealT))

    # The factor groups: the columns onto the directions, the offsets
    # moved; a group the equalities do not meet as it is.
    groups = _groupsOnDirections(q, projector, x₀, shifted)

    # The pointwise part's difference and σΠ, as one group; with rule
    # parts, the difference of the pointwise part and the rule terms
    # together, which the restricted quadratic keeps as they are too.
    BF = _zerosLike(like, T, n, m)
    q.D === nothing || (BF .= q.D.diag .* F)
    q.couplings === nothing || _applyCouplings!(BF, q, F)
    q.rules === nothing || _applyRules!(BF, q, F)
    FBF = Array(multiply(F', BF))
    top = Ginv * ((FBF .+ FBF') ./ 2) * Ginv .+ σ .* Ginv
    core = [top (-σ) .* Ginv; (-σ) .* Ginv zeros(T, m, m)]
    columns = _zerosLike(like, T, n, 2m)
    view(columns, :, 1:m) .= F
    view(columns, :, m+1:2m) .= BF ./ σ
    push!(groups, LowRank(columns, onDevice((core .+ core') ./ 2)))

    # The linear part, Pb − Πg − Ξx₀ (with rule parts R, g less Rx₀ and
    # the last term (Ξ + R)x₀: a rule term has no offsets, as a coupling
    # has none).
    b = _zerosLike(like, T, n, 1)
    q.b === nothing || (view(b, :, 1) .= q.b)
    _ontoEqualities!(b, projector, false)
    ruled = shifted && q.rules !== nothing
    if q.offsets !== nothing || shifted
        g = _pointwiseErrors!(_zerosLike(like, T, n, 1), q, x₀)
        ruled && _applyRules!(g, q, x₀, -1)
        _subtractEqualities!(
            b, projector, _gramSolve(projector, _equalityMeasure(projector,
                                                                 g)))
        shifted && q.couplings !== nothing &&
            _applyCouplings!(b, q, x₀, -1)
        ruled && _applyRules!(b, q, x₀, -1)
    end

    # (Without rule parts the couplings' structure is q's, with closures
    # for these groups: `_withCouplingsOf`.)
    restricted = q.rules === nothing ?
        _withCouplingsOf(
            q; b = iszero(norm(b)) ? nothing : vec(b),
            D = _shiftedDiagonal(q, shifted ? vec(x₀) : nothing),
            lowRank = groups) :
        Quadratic{T}(
            n; b = iszero(norm(b)) ? nothing : vec(b),
            D = _shiftedDiagonal(q, shifted ? vec(x₀) : nothing),
            lowRank = groups, couplings = q.couplings,
            blockSizes = layout.sizes, labels = q.labels, rules = q.rules)
    return _Restricted(restricted, projector, σ, normA, m, F, Ginv, q)
end

# q's factor groups on S's directions, as the restricted quadratic holds
# them (`_restricted`): each with the columns PU_g and, where the
# equalities' offsets shift the origin (`shifted`), the offsets
# β_g + U_gᴴx₀; a group the equalities do not meet (FᴴU_g = 0) as it is.
# The equality groups themselves are left out.
function _groupsOnDirections(q::Quadratic{T}, projector::EqualityProjector,
                             x₀::AbstractMatrix,
                             shifted::Bool)::Vector{LowRank} where {T}
    n, layout = q.n, q.layout
    like = _prototype(q)
    onDevice(A) = _onDeviceOf(like, A)
    exact = all(isfinite, projector.gram)
    skipZeros = exact && (T <: Real || _isOnDevice(like))
    identities = Dict{Int, AbstractMatrix}()          # I_r on the device
    groups = LowRank[]
    for group in something(q.lowRank, ())
        group.hard && continue
        r = size(group.U, 2)
        β = shifted ? group.β .+ vec(_measure(layout, group, x₀)) : group.β
        identity = get!(() -> onDevice(Matrix{T}(I, r, r)), identities, r)
        U = _addFactorProduct!(_zerosLike(like, T, n, r), layout, group,
                               identity, true)
        met = _equalityMeasure(projector, U, exact ? group.support : nothing)
        if all(iszero, met)                                   # FᴴU_g = 0
            push!(groups, shifted ? LowRank(group.U, β, group.C;
                                            support = group.support) : group)
        else
            _subtractEqualities!(U, projector, _gramSolve(projector, met);
                                 skipZeros)
            push!(groups, LowRank{T}(_GivenParts(), U, β, group.C, nothing,
                                     false))
        end
    end
    return groups
end

# The diagonal of q as a function of z = x − x₀, to give a new quadratic:
# its parts with their offsets less x₀ (as they are for `x₀ === nothing`,
# no shift), an offset counting only where a part has an entry.
function _shiftedDiagonal(q::Quadratic, x₀)
    if q.offsets !== nothing
        x₀ === nothing && return q.offsets
        return [OffsetDiagonal(part.d,
                               ifelse.(iszero.(part.d), zero.(part.o),
                                       part.o .- x₀);
                               support = part.support)
                for part in q.offsets]
    end
    q.D === nothing && return nothing
    x₀ === nothing && return q.D.diag
    d = q.D.diag
    return OffsetDiagonal(d, ifelse.(iszero.(d), zero.(x₀), .-x₀))
end

# solve(q) (`W === nothing`) or solve(q, W) by an iterative method on a
# quadratic held to equalities: the same solve on the restricted quadratic,
# with the right-hand sides and the caller's directions taken onto S's
# directions, and the result taken back (`_heldResult`). `restricted`, q's
# restricted quadratic where the caller keeps it (a Lagrangian's evaluation
# slot), is formed here when nothing; the results are the same either way,
# its products with the pointwise part counted as when it is formed.
# `kept`: what a caller keeps of conjugate gradients' set-up from one call
# to the next (`_CGKept`, src/solve/iterative.jl), or nothing.
function _heldSolve!(method::SolveMethod, q::Quadratic, X::AbstractVecOrMat,
                     W, workspace::Workspace; deflation = nothing,
                     restricted::Union{Nothing, _Restricted} = nothing,
                     kept::Union{Nothing, _CGKept} = nothing)::SolveResult
    # The stiff columns are held with the equalities (`_stiffHeld`,
    # src/solve/iterative.jl).
    stiff, made = method isa ConjugateGradient ?
                  _keptStiff!(kept, method, q, nothing) : (nothing, false)
    stiff === nothing ||
        return _stiffHeldSolve!(X, stiff, method, q, W, workspace;
                                deflation, countSetup = made,
                                kept = _innerKept!(kept))
    restricted === nothing && (restricted = _keptRestricted!(kept, q))
    Wmatrix = _columns(q, W)
    inner = _solve!(method, restricted.quadratic, X,
                    _onDirections(restricted, Wmatrix), workspace;
                    deflation = _onDirections(restricted, deflation),
                    _heldKeyword(method, restricted)...,
                    _keptKeyword(method, _innerKept!(kept))...)
    return _heldResult(inner, q, restricted, X, Wmatrix, workspace,
                       restricted.products)
end

# The two solves of solve!(x, Y, q, W), as `_heldSolve!`.
function _heldSolveBoth!(method::SolveMethod, q::Quadratic,
                         x::AbstractVecOrMat, Y::AbstractVecOrMat, W,
                         workspace::Workspace; deflation = nothing,
                         restricted::Union{Nothing, _Restricted} = nothing,
                         kept::Union{Nothing, _CGKept} = nothing
                         )::Tuple{SolveResult, SolveResult}
    stiff, made = method isa ConjugateGradient ?
                  _keptStiff!(kept, method, q, nothing) : (nothing, false)
    if stiff !== nothing
        inner = _innerKept!(kept)
        return _stiffHeldSolve!(x, stiff, method, q, nothing, workspace;
                                deflation, countSetup = made, kept = inner),
               _stiffHeldSolve!(Y, stiff, method, q, W, workspace; deflation,
                                kept = inner)
    end
    restricted === nothing && (restricted = _keptRestricted!(kept, q))
    Wmatrix = _columns(q, W)
    point, fields = _solveBoth!(
        method, restricted.quadratic, x, Y,
        _onDirections(restricted, Wmatrix), workspace;
        deflation = _onDirections(restricted, deflation),
        _heldKeyword(method, restricted)...,
        _keptKeyword(method, _innerKept!(kept))...)
    return _heldResult(point, q, restricted, x, nothing, workspace,
                       restricted.products),
           _heldResult(fields, q, restricted, Y, Wmatrix, workspace, 0)
end

# A definite check by an iterative method on a quadratic held to
# equalities: the same check on the restricted quadratic, from the warm
# start's part on S's directions. The eigenvalue, the bracket and the
# counts are those of A on the directions (σ ≥ ‖A‖ lies above them); the
# vector is taken onto the directions, a unit direction of S, with its
# residual ‖P(Aw) − λw‖/‖A‖ there and ‖Fᴴw‖∞ in `details.equalityError`,
# as the direct check gives them. `restricted` as for `_heldSolve!`.
function _heldCheck(method::EigenMethod, q::Quadratic{T}, warmStart,
                    rng::AbstractRNG, workspace::Workspace,
                    restricted::Union{Nothing, _Restricted} = nothing
                    )::EigenResult where {T}
    restricted === nothing && (restricted = _restricted(q))
    (; projector) = restricted
    start = warmStart === nothing ? nothing :
            _onDirections(restricted, _copyAs(T, _asMatrix(warmStart)))
    inner = _definiteCheck(method, restricted.quadratic, start, rng,
                           workspace; _heldKeyword(method, restricted)...)
    inner.w === nothing && return _withCounts(inner, 0, restricted.products)
    w = _ontoEqualities!(reshape(copy(inner.w), :, 1), projector, false)
    ρ = norm(w)
    if !(2ρ > 1)
        # The restricted operator's least eigenvalue is σ's, on the
        # equalities' span: A is σ on every direction of S, to the check's
        # resolution, and any of them is its vector.
        w = _ontoEqualities!(_randomBlock(rng, w, T, q.n, 1), projector,
                             false)
        ρ = norm(w)
    end
    w ./= ρ
    normA = restricted.normA
    Aw = _ontoEqualities!(applyA(q, w), projector, false)
    residual = normA > 0 ? Float64(norm(Aw .- inner.λ .* w) / normA) : 0.0
    details = merge(inner.details,
                    (; equalityError = _equalityError(w, projector, false)))
    return _withFields(inner; w = vec(w), residual, details,
                       products = inner.products + 1 + restricted.products)
end

# The columns of X (right-hand sides, a caller's directions, a warm start)
# on S's directions, in a copy; nothing for nothing. Columns on the host in
# a wider type than the quadratic's (a refinement's residuals in twice the
# working precision) are projected in their own.
_onDirections(::_Restricted, ::Nothing)::Nothing = nothing
_onDirections(restricted::_Restricted, X::AbstractVecOrMat)::AbstractMatrix =
    _ontoEqualities!(copy(_asMatrix(X)),
                     _projectorLike(restricted.projector, X), false)

# The projector for the columns of X: itself, or, for columns on the host
# in a wider type than its own (a refinement's residuals in twice the
# working precision), the one formed in theirs (`_projectorIn`), so that
# what it leaves along F is their rounding and not the working type's.
function _projectorLike(projector::EqualityProjector,
                        X::AbstractVecOrMat)::EqualityProjector
    TX, TG = eltype(X), eltype(projector.gram)
    wider = X isa Array && real(TX) !== real(TG) &&
            promote_type(TX, TG) === TX
    return wider ? _projectorIn(TX, projector) : projector
end

# The result of a solve of the restricted quadratic, taken back to q on S:
# the caller's array from z to x₀ + Pz (a field: Pz), and q's own
# certificates there as the direct solve states them
# (`_solutionCertificates`): the residual of the error on S's directions,
# relative to ‖A‖‖x‖ + ‖rhs‖ with q's norms, and the equalities' own error
# (both Inf where a residual is not finite). The status, the counts and a
# direction of negative curvature (taken onto the directions, where it is
# one of A's) are the inner solve's, with `setupProducts` more products.
function _heldResult(inner::SolveResult, q::Quadratic, restricted,
                     Xout::AbstractVecOrMat, Wmatrix, workspace::Workspace,
                     setupProducts::Integer)::SolveResult
    offsets = Wmatrix === nothing
    X = _asMatrix(Xout)
    projector = _projectorLike(restricted.projector, X)
    _ontoEqualities!(X, projector, offsets)
    residuals, residual, equalityError = _solutionCertificates(
        q, X, Wmatrix, projector, restricted.normA, workspace, :heldErrors)
    status = inner.status
    status === :converged && any(!isfinite, residuals) && (status = :singular)
    direction = inner.direction
    if direction !== nothing
        direction = vec(_ontoEqualities!(reshape(copy(direction), :, 1),
                                         projector, false))
        direction ./= norm(direction)
    end
    return SolveResult(Xout, status, residual, inner.iterations,
                       inner.products + size(X, 2) + setupProducts,
                       direction, inner.negativeCount,
                       inner.factorizationError, inner.coreRank,
                       equalityError, inner.reformations, inner.details)
end

# =============================================================================
# The preconditioner held to the directions
# =============================================================================

# The restricted quadratic as the keyword of a method that reads it: none
# for a method that applies its preconditioner as it is, or has none.
# Conjugate gradients always take it. Their set-up holds the
# preconditioner to the directions as the method says
# (`heldPreconditioner`, `preconditionerColumns`; as it is, the set-up is
# the one made without the keyword), and their solve does not search the
# restricted quadratic for stiff columns: the held quadratic's own search
# came first (`_heldSolve!`), and the search would compress the group of
# the equalities' columns, 2m columns on every row, to find none.
_heldKeyword(method, restricted::_Restricted)::NamedTuple = (;)
_heldKeyword(method::ConjugateGradient, restricted::_Restricted)::NamedTuple =
    (; held = restricted)
# (Lanczos's congruence held to the directions, `_heldCongruence`,
# src/solve/iterative.jl; the split's first run is Lanczos's.)
_heldKeyword(method::PreconditionedLanczos,
             restricted::_Restricted)::NamedTuple =
    method.heldPreconditioner === :asIs ? (;) : (; held = restricted)
_heldKeyword(method::SplitLanczos, restricted::_Restricted)::NamedTuple =
    _heldKeyword(method.lanczos, restricted)

# The preconditioner M of `bare!` held to the directions of the equalities
# of `restricted` (`_HeldPreconditioner`; developer notes §7): the form
# asked for (`:restricted` or `:projected`), or `:projected` where the
# set-up of `:restricted` fails. `bare!(Z, E)` writes M⁻¹E into Z for a
# block E of columns on the quadratic's device and returns Z, of element
# type TZ for E of the quadratic's: it is all that is asked of M, a
# Hermitian positive definite preconditioner made for the quadratic without
# its equalities.
#
# For `:restricted`, V = M⁻¹F (FᴴM⁻¹F)⁻¹: m applications of M⁻¹ and the
# m × m Gram matrix G̃ = FᴴM⁻¹F, inverted on the host through the
# eigenvalues of its scaling to a unit diagonal (so that the equalities'
# own scales are in no test). A G̃ that is not positive definite to
# rounding (an M that is not, or columns dependent to rounding once M⁻¹
# has scaled them) gives no such V, and the projected form is taken. Since
# P_M = I − VFᴴ projects onto the directions exactly when FᴴV = I, V is
# corrected once by the FᴴV it has, so that what the inverse of a G̃ of
# large condition leaves in P_M is the rounding of two thin products.
#
# `negativeCount` is M's certified count of negative eigenvalues, for an M
# that need not be positive definite (one that keeps columns of the
# factored part beside a pointwise part of both signs,
# `_columnsPreconditioner`). An invertible M is positive definite on the
# directions exactly where G̃ is invertible with as many negative
# eigenvalues as M has (Haynsworth: the saddle-point matrix of M and F has
# i₋(M) + i₊(G̃) of them, and i₋ of M on the directions plus m), which the
# m eigenvalues decide. Then (PMP)⁺ is the preconditioner, as for a
# definite M. Where the count fails, or the projected form is asked of such
# an M, whose inverse is definite on nothing in particular, there is
# nothing to hold: nothing is returned, and the caller takes another M.
function _heldPreconditioner(form::Symbol, restricted::_Restricted, bare!,
                             ::Type{TZ}; negativeCount::Integer = 0
                             )::Union{Nothing, _HeldPreconditioner} where {TZ}
    (; F, gramInverse, σ) = restricted
    T, m = eltype(F), size(F, 2)
    RealT = real(T)
    onDevice(A)::AbstractMatrix = _onDeviceOf(F, A)
    spanCore = onDevice(gramInverse ./ σ)
    projected()::Union{Nothing, _HeldPreconditioner} =
        negativeCount > 0 ? nothing :
        _HeldPreconditioner(:projected, F,
                            multiply(F, onDevice(gramInverse)), spanCore)
    form === :projected && return projected()
    MF = bare!(similar(F, TZ), F)
    gram = Array(multiply(F', MF))
    gram = (gram .+ gram') ./ 2
    lengths = abs.(real.(diag(gram)))
    (all(isfinite, gram) && all(>(0), lengths)) || return projected()
    scaling = inv.(sqrt.(lengths))
    values, vectors = hermitianEigen(gram .* scaling .* scaling')
    least, largest = extrema(abs, values)
    (least > _dependenceThreshold(RealT) * largest &&
     count(<(0), values) == negativeCount) || return projected()
    inverse = vectors * Diagonal(inv.(values)) * vectors'
    V = multiply(MF, onDevice(inverse .* scaling .* scaling'))
    FV = Array(multiply(F', V))
    # FᴴV = I but for the rounding of G̃'s inverse: where it is far from
    # that, the inverse resolved nothing.
    (all(isfinite, FV) && opnorm(FV - I, 1) < 1 / 2) || return projected()
    V = multiply(V, onDevice(solveLU(FV, Matrix{eltype(FV)}(I, m, m))))
    return _HeldPreconditioner(:restricted, F, V, spanCore)
end

# Z = M_S⁻¹E for the held preconditioner (`_HeldPreconditioner`), with
# `bare!` applying M⁻¹ as in `_heldPreconditioner`:
#
#     Z = P_M M⁻¹ P_Mᴴ E + F (G⁻¹/σ) FᴴE,    P_M = I − V Fᴴ,
#
# Hermitian and positive definite for a positive definite M⁻¹ whatever the
# rounding of V (which enters it squared: developer notes §7), six thin
# products with n × m matrices beside M⁻¹'s own work, all on the device.
# The block P_MᴴE lives in the workspace, which keeps `capacity` columns of
# it (as `_precondition!`).
function _preconditionHeld!(Z::AbstractMatrix, E::AbstractMatrix,
                            held::_HeldPreconditioner, bare!,
                            workspace::Workspace;
                            capacity::Integer = size(E, 2))::AbstractMatrix
    (; F, V, spanCore) = held
    inner = _scratch(workspace, :heldPreconditionerInner, E,
                     promote_type(eltype(F), eltype(E)), size(E, 1),
                     max(capacity, size(E, 2)))
    size(inner, 2) == size(E, 2) || (inner = view(inner, :, axes(E, 2)))
    onSpan = multiply(spanCore, multiply(F', E))          # (G⁻¹/σ) FᴴE
    inner .= E
    multiply!(inner, F, multiply(V', E), -1, true)        # P_MᴴE
    bare!(Z, inner)
    multiply!(Z, V, multiply(F', Z), -1, true)            # P_M M⁻¹ P_MᴴE
    return multiply!(Z, F, onSpan, true, true)
end
