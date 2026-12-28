# The wall's span eliminated by products (developer notes §7, "The wall's
# span by products"): conjugate gradients' setup and solves on the span's
# complement, beside the elimination through the structure in wall.jl.

# Conjugate gradients with the wall's span named (`wall`; developer notes
# §7, "The wall's span by products"): the elimination of wall.jl, the
# complement's part by products. The quadratic held to the span's
# complement (`_wallQuadratic`) is solved through its restricted quadratic
# (src/solve/restricted.jl), so that the iteration runs on B, whose
# spectrum lies above the wall's whatever the span's accuracy, with the
# method's preconditioner held to the complement. The span's part is the
# direct methods': Ṽ = Z − X_W from one solve of the span's fields on the
# complement, X_W = B⁺ΠAZ, and S̃ = ṼᴴAṼ formed and diagonalized in the
# extended precision on the host (`_wallSchur`), which keeps the wall's
# eigenvalues at their own precision whatever basis of the span the caller
# named.
#
# Nothing is refined. X_W is solved to the method's tolerance, and what its
# residual r = P⊥AṼ leaves is of that order: S(0) = S̃ − rᴴB⁺r, so Θ is off
# by the second order, and a solution is off by B⁺r times its coefficients
# on the span, the relative error of any solve on the complement at that
# tolerance. The tolerance is the caller's lever, and ‖r‖_F is reported
# (`details.wall.coupling`).
#
# Stiff columns first. The wall's vectors are orthogonal to a stiff column
# u by cancellation, and in the working precision a column of V keeps
# ε‖u‖ along it: V's measure of a right-hand side that holds the column's
# offset, u·cβ, is then off by ε‖u‖c|β|, which Θ⁻¹ multiplies, and S̃ and
# every product AṼ round at the column's scale (the direct methods take V
# in the extended precision for this: developer notes §6, "A stiff
# direction beside the span"). So where A has stiff columns to hold
# (`_stiffHeld`, src/solve/iterative/stiff.jl), they are held first, as the
# solve without a span holds them, and the span is eliminated on the
# quadratic that holds them, on their directions: the wall's vectors,
# which have nothing along the stiff columns to rounding, lose nothing by
# it, and no product of an iteration passes through a stiff column. The
# setup is then that of the held quadratic (`inner.stiff` the stiff
# columns' structure), and a solve is the stiff columns' own
# (`_stiffHeldSolve!`) with the span's elimination for its inner solve.
#
# The stiff columns follow the span into its arithmetic (`_stiffInSpan`).
# The held quadratic is stored in the working precision, so that its wall
# is A's to ε·d_max, and so is a right-hand side formed there: read from
# them, the span's part is right to ε·d_max/λ_min alone. It is read from A
# itself instead, in the extended precision: Ṽ lifted off the stiff
# columns, to be A-orthogonal to them, Θ its Schur complement, and the
# stationary point's coefficients its measure of the stationarity error
# where the columns' arguments vanish; a caller's right-hand sides are
# measured as they are given (developer notes §7, "The wall's span by
# products").

# The setup of conjugate gradients with the span of `wall`'s columns
# eliminated: a `_WallSetup` whose complement is solved by products
# (`_ComplementProducts`). ‖A‖ is the bound the method takes without a span
# (`_cgNorm`, by `plan` where a caller holds q's); `projector` is that of
# q's own equalities, from a caller that holds it; and `deflation`, the
# caller's directions, checked, is deflated by the solves on the
# complement. Where the span's own solve is not finite, Θ is not a number,
# which the solves read as a singular A. The span's own solve makes what
# the complement's solves share (`_CGKept`, in a workspace of its own
# within `workspace`), and the setup keeps it for those after.
#
# The stiff columns are looked for here, once: with a structure to hold
# them, the setup is the held quadratic's ("Stiff columns first", above),
# whose solves look for none; without any, the complement's solves look
# for none either (no column is stiff on the span's complement that is
# not stiff as given); and where the search ends on a direction of
# negative curvature, or on columns that single precision cannot hold, the
# complement's solves find it again on the span's complement, and are made in
# double for the latter. `gram`: the Gram matrix of q's factor groups,
# from a caller that keeps it (`_keptGram!`); `given`: the quadratic whose
# solved form q is (`_wallSpan`).
function _wallSetup(method::ConjugateGradient, q::Quadratic{T},
                    wall::AbstractMatrix, workspace::Workspace,
                    plan::Union{Nothing, BlockPlan};
                    projector = _independentProjector(q),
                    deflation = nothing,
                    gram::Union{Nothing, _KeptGram} = nothing,
                    given::Quadratic = q)::_WallSetup where {T}
    stiff = _stiffHeld(method, q, plan; projector, gram)
    if stiff !== nothing && haskey(stiff, :restricted)
        within = _withFields(method; stiffness = Inf)
        return _spanSetup(method, within, stiff.quadratic, given, wall,
                          workspace, stiff.normA, stiff.restricted.projector,
                          deflation, _cgKept(within, workspace), stiff)
    end
    kept = _cgKept(method, workspace)
    stiff === nothing && (kept.asked = true)
    return _spanSetup(method, method, q, given, wall, workspace,
                      _cgNorm(q, plan, gram), projector, deflation, kept,
                      nothing)
end

# The setup of `_wallSetup` for the quadratic q that the span is eliminated
# on (the caller's, or the one that holds its stiff columns, `stiff` their
# structure), by `method` (the caller's, `asked`, or that method without a
# search for stiff columns), with `kept` for what its solves share.
# `given` is the quadratic that the span's part is read from, and `normA`
# the bound on the norm of the caller's, which the setup's readers take for
# ‖A‖ (`_setupNormA`).
function _spanSetup(asked::ConjugateGradient, method::ConjugateGradient,
                    q::Quadratic{T}, given::Quadratic, wall::AbstractMatrix,
                    workspace::Workspace, normA::Real, projector, deflation,
                    kept::_CGKept, stiff)::_WallSetup where {T}
    RealT = real(T)
    span = _wallSpan(q, wall, nothing, projector; given, gram = false, normA,
                     held = stiff)
    quadratic = _wallQuadratic(q, span)
    restricted = _restricted(quadratic, _equalityProjector(quadratic))
    (; Z, ΠW) = span
    K = size(Z, 2)
    XW = similar(ΠW)
    solved = _heldSolve!(method, quadratic, XW, ΠW, workspace; deflation,
                         restricted, kept)
    schur = all(isfinite, _columnNorms(XW)) ?
            _wallSchur(span, XW, zero(RealT)) : nothing
    V, θ, stationary = schur === nothing ?
                       (Z, fill(RealT(NaN), K), zeros(T, K)) :
                       _wallDiagonalized(span, schur, T)
    # Its products with A: AZ, the span's solve, and AṼ on the host, where
    # stiff columns take one each and their errors one.
    inner = _ComplementProducts(
        asked, restricted, deflation,
        (; solved.status, solved.residual, solved.iterations,
         solved.products), solved.direction,
        schur === nothing ? Inf : Float64(sqrt(schur.ρ²)),
        schur === nothing ? 0.0 : Float64(schur.allowance),
        K + solved.products + (schur === nothing ? 0 : K) +
        (stiff === nothing ? 0 : size(stiff.Ztilde, 2) + 1), kept, stiff)
    return _WallSetup(inner, quadratic, span, V, θ, stationary, nothing,
                      nothing, solved.status)
end

# solve(q; wall) (`W === nothing`) or solve(q, W; wall) by conjugate
# gradients through a setup with the span (`_wallSetup`), into Xout:
#
#     x = X_R + VΘ⁻¹VᴴR,        X_R = B⁺ΠR,
#
# X_R by `method` on the held quadratic (`_heldSolve!`; the setup's own
# method unless a caller solves to another tolerance), the span's
# coefficients read from R as the direct solve reads them (`_spanMeasure`,
# and for solve(q) those that the setup keeps), and q's own certificates of
# x from its true errors, on S where q is held to equalities of its own. The
# status is the first of: `:singular` for a Θ with a zero or an entry that
# is not a number (x is then NaN); what the complement's solve says where it
# did not converge, and then the span's own solve, with their directions;
# `:negativeCurvature` where Θ has an entry below the rounding of its
# extended precision, with that column of V for the direction
# (vᴴAv = θ < 0, whatever the solves left); and `:unresolvedCurvature` for
# an entry within that rounding. With `countSetup`, the set-up's products
# are counted: for the first solve through a setup. For a refinement's
# `correction`, W the errors of solutions, the complement's part alone, as
# the direct setup's (`_setupCorrection!`): the held quadratic's own solve
# and result. The complement's solves share what the setup keeps of their
# set-up (`_CGKept`), where the method's options are those it was made for
# (`_servesCG`).
#
# Where the setup holds q's stiff columns (`inner.stiff`; "Stiff columns
# first", above), the solve is theirs, `_stiffHeldSolve!`, whose inner
# solve is the elimination on the quadratic that holds them (`_spanSolve!`
# of that quadratic, by the method without a search for stiff columns).
function _wallSolve!(Xout::AbstractVecOrMat,
                     setup::_WallSetup{<:_ComplementProducts},
                     q::Quadratic, W, workspace::Workspace;
                     method::ConjugateGradient = setup.inner.method,
                     deflation = setup.inner.deflation,
                     countSetup::Bool = false,
                     correction::Bool = false,
                     given::Quadratic = q)::SolveResult
    stiff = setup.inner.stiff
    stiff === nothing &&
        return _spanSolve!(Xout, setup, q, W, workspace; method, deflation,
                           countSetup, correction)
    return _stiffHeldSolve!(Xout, stiff, method, q, W, workspace; deflation,
                            countSetup, wall = setup, correction, given)
end

# `_wallSolve!` for the quadratic q that the setup's span is eliminated on.
# `measured`: the span's coefficients VᴴR, where the caller reads them
# itself (`_stiffHeldSolve!`, whose R is not the right-hand side that V
# measures).
function _spanSolve!(Xout::AbstractVecOrMat,
                     setup::_WallSetup{<:_ComplementProducts},
                     q::Quadratic{T}, W, workspace::Workspace;
                     method::ConjugateGradient = setup.inner.method,
                     deflation = setup.inner.deflation,
                     countSetup::Bool = false, correction::Bool = false,
                     measured::Union{Nothing, AbstractMatrix} = nothing
                     )::SolveResult where {T}
    (; inner, quadratic, span, V, θ) = setup
    (; restricted) = inner
    kept = _servesCG(inner.kept, method) ? inner.kept : nothing
    correction &&
        return _heldSolve!(method, quadratic, Xout, W, workspace; deflation,
                           restricted, kept)
    X = _asMatrix(Xout)
    Wmatrix = _columns(q, W)
    offsets = W === nothing
    products = countSetup ? inner.products : 0
    found = (; rank = length(θ), θ = copy(θ), inner.coupling,
             inner.spanSolve)
    if !all(x -> isfinite(x) && !iszero(x), θ)
        fill!(X, NaN)
        return SolveResult(Xout, :singular, Inf, 0, products, nothing,
                           nothing, 0.0, nothing,
                           span.equalities === nothing ? 0.0 : Inf, 0,
                           (; wall = found))
    end
    complement = _heldSolve!(method, quadratic, Xout, W, workspace;
                             deflation, restricted, kept)
    # The span's part, its coefficients from the right-hand side.
    c = measured !== nothing ? measured :
        offsets ? _asMatrix(setup.stationary) : _spanMeasure(setup, Wmatrix)
    X .+= multiply(V, _onDeviceOf(X, c ./ θ))
    projector = span.equalities
    _ontoEqualities!(X, projector, offsets)
    # q's certificates at x, as the solves without a span state them.
    residuals, residual, equalityError = _solutionCertificates(
        q, X, Wmatrix, projector, span.normA, workspace, :wallErrors)
    status, direction = _wallVerdict(setup, complement)
    status === :converged && any(!isfinite, residuals) &&
        (status = :singular)
    return SolveResult(Xout, status, residual, complement.iterations,
                       complement.products + size(X, 2) + products,
                       direction, nothing, complement.factorizationError,
                       nothing, equalityError, 0,
                       merge(complement.details, (; wall = found)))
end

# The status of a solve by products through a setup with the span, and its
# direction of negative curvature or nothing (`_wallSolve!`), from the
# result of its solve on the complement.
function _wallVerdict(setup::_WallSetup{<:_ComplementProducts},
                      complement::SolveResult)::Tuple
    (; inner, V, θ) = setup
    complement.status === :converged ||
        return complement.status, complement.direction
    inner.spanSolve.status === :converged ||
        return inner.spanSolve.status, inner.direction
    least, k = findmin(θ)
    least > inner.allowance && return :converged, nothing
    least >= -inner.allowance && return :unresolvedCurvature, nothing
    v = V[:, k]
    return :negativeCurvature, v ./ norm(v)
end

# What a Lagrangian's evaluation slot reads of a setup by products, as of
# a direct one: the method of the complement's solves; no backward error of
# a factorization at 0 (conjugate gradients keep none); and nothing for a
# direct check to start from (`_setupCheckStart`).
_setupMethod(inner::_ComplementProducts)::SolveMethod = inner.method
_setupZeroShiftError(::_WallSetup{<:_ComplementProducts})::Float64 = 0.0
_setupCheckStart(::_WallSetup{<:_ComplementProducts}, method,
                 workspace::Workspace)::Nothing = nothing
