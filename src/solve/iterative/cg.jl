# Conjugate gradients (developer notes §7): the solve's entry points, the
# iteration on the block of active columns, the iteration with a deflation
# space of a caller's directions, and their stops and certificates. The
# set-up and its preconditioners are in preconditioners.jl, what a caller
# keeps of a set-up in kept.jl, the stiff columns held as equalities in
# stiff.jl, and the solves that hold columns chunk by chunk in chunked.jl.

# (A block plan is the direct methods', which conjugate gradients take for
# ‖A‖, normBound's factored term by its chunks, `_cgSetup`, and where they
# hold columns, the stiff ones or with `complement` every one: then the
# solve goes by the chunks of the plan given, or of the structure's own
# without one, where nothing joins them, `split` (chunked.jl). A quadratic
# held to equalities is solved through its restricted quadratic,
# src/solve/restricted.jl, which comes back here as `held` with that
# quadratic for q where the method holds its preconditioner to the
# equalities' directions. With the wall's span, `wall`, checked: the span
# eliminated and its complement solved by products,
# src/solve/wallProducts.jl.
# `kept`: what a caller keeps of these solves' set-up from one call to the
# next, `_CGKept`, made for this method, or nothing (kept.jl). `given`: the
# quadratic whose solved form q is.
# With the method's `complement` the solve is tried first on the complement
# of all the columns, of the quadratic as given (complement.jl); what that
# form declines goes on here by the method without the option.)
function _solve!(method::ConjugateGradient, q::Quadratic, X, W,
                 workspace::Workspace; deflation = nothing,
                 plan = nothing,
                 held::Union{Nothing, _Restricted} = nothing,
                 wall = nothing,
                 kept::Union{Nothing, _CGKept} = nothing,
                 given::Quadratic = q)::SolveResult
    split = all(isnothing, (deflation, held, wall, kept))
    if method.complement
        x, Y = W === nothing ? (X, nothing) : (nothing, X)
        chunks = split ? _productChunks(q, given, plan) : nothing
        if chunks !== nothing
            solved = _chunkedSolves!(x, Y, chunks, method, q, W, workspace)
            return something(solved[1], solved[2])
        end
        split = false                      # asked, and there are none
        through = held !== nothing ? :held :
                  _complementSolves!(x, Y, given, W, method, workspace;
                                     wall, deflation)
        through isa Symbol ||
            return something(through[1], through[2])
        method = _withoutComplement(method)
    end
    wall === nothing ||
        return _wallSolve!(X, _wallSetup(method, q, wall, workspace, plan;
                                         deflation, given),
                           q, W, workspace; countSetup = true, given)
    _hasEqualities(q) &&
        return _heldSolve!(method, q, X, W, workspace; deflation, kept, given)
    # The stiff columns are held as equalities (`_stiffHeld`).
    stiff, made = held === nothing ?
                  _keptStiff!(kept, method, q, plan; split, given) :
                  (nothing, false)
    if stiff !== nothing && haskey(stiff, :chunks)
        x, Y = W === nothing ? (X, nothing) : (nothing, X)
        solved = _chunkedSolves!(x, Y, stiff.chunks, method, q, W, workspace;
                                 stiff.normA)
        return something(solved[1], solved[2])
    end
    stiff === nothing ||
        return _stiffHeldSolve!(X, stiff, method, q, W, workspace;
                                deflation, countSetup = made,
                                kept = _innerKept!(kept), given)
    return _cgSolve!(X, _keptCGSetup!(kept, method, q, workspace; deflation,
                                      plan, held),
                     method, q, W, workspace)
end

# The two solves of solve!(x, Y, q, W) share the preconditioner (and its
# factorization, with couplings) and the deflation space, and run one after
# the other.
function _solveBoth!(method::ConjugateGradient, q::Quadratic, x, Y, W,
                     workspace::Workspace; deflation = nothing, plan = nothing,
                     held::Union{Nothing, _Restricted} = nothing,
                     wall = nothing,
                     kept::Union{Nothing, _CGKept} = nothing,
                     given::Quadratic = q
                     )::Tuple{SolveResult, SolveResult}
    split = all(isnothing, (deflation, held, wall, kept))
    if method.complement
        chunks = split ? _productChunks(q, given, plan) : nothing
        chunks === nothing ||
            return _chunkedSolves!(x, Y, chunks, method, q, W, workspace)
        split = false                      # asked, and there are none
        through = held !== nothing ? :held :
                  _complementSolves!(x, Y, given, W, method, workspace;
                                     wall, deflation)
        through isa Symbol || return through[1], through[2]
        method = _withoutComplement(method)
    end
    if wall !== nothing
        # One setup with the span for both (src/solve/wallProducts.jl).
        setup = _wallSetup(method, q, wall, workspace, plan; deflation,
                           given)
        return _wallSolve!(x, setup, q, nothing, workspace;
                           countSetup = true, given),
               _wallSolve!(Y, setup, q, W, workspace; given)
    end
    _hasEqualities(q) &&
        return _heldSolveBoth!(method, q, x, Y, W, workspace; deflation,
                               kept, given)
    stiff, made = held === nothing ?
                  _keptStiff!(kept, method, q, plan; split, given) :
                  (nothing, false)
    stiff !== nothing && haskey(stiff, :chunks) &&
        return _chunkedSolves!(x, Y, stiff.chunks, method, q, W, workspace;
                               stiff.normA)
    if stiff !== nothing
        inner = _innerKept!(kept)
        return _stiffHeldSolve!(x, stiff, method, q, nothing, workspace;
                                deflation, countSetup = made, kept = inner,
                                given),
               _stiffHeldSolve!(Y, stiff, method, q, W, workspace; deflation,
                                kept = inner, given)
    end
    setup = _keptCGSetup!(kept, method, q, workspace; deflation, plan, held)
    return _cgSolve!(x, setup, method, q, nothing, workspace),
           _cgSolve!(Y, setup, method, q, W, workspace)
end

# Conjugate gradients without a deflation space: the iteration on the
# block of active columns (`_cgIteration!`), every column stopping at its
# own tolerance and only the active ones multiplied (developer notes §7),
# with the certificates of `_cgResult`.
function _cgSolve!(Xout::AbstractVecOrMat, setup::_CGSetup,
                   method::ConjugateGradient, q::Quadratic{T}, W,
                   workspace::Workspace)::SolveResult where {T}
    setup.deflation === nothing ||
        return _deflatedCGSolve!(Xout, setup, method, q, W, workspace)
    Wmatrix = _columns(q, W)
    rhs = W === nothing ?
          _asMatrix(_stationaryRightHandSide!(
              _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q)) :
          Wmatrix
    rhsNorms = _columnNorms(rhs)
    _finiteRightHandSide(rhsNorms, rhs) ||
        return _nonFiniteSolve(Xout, setup.factor)
    # X, the caller's array, is the result; the rest is workspace storage.
    X = _asMatrix(Xout)
    run = _cgIteration!(X, setup, method, q, rhs, workspace)
    # Certificates from the true errors, not the recurrence.
    return _cgResult(Xout, X, q, Wmatrix, setup.normA, rhsNorms, run.status,
                     run.iterations, setup.setupProducts + run.products,
                     run.direction, setup.factor, workspace,
                     _cgDetails(setup))
end

# Conjugate gradients on A Z = G from Z = 0, column by column. A column
# stops when its recurrence residual reaches method.tolerance relative to
# its right-hand side (or is not a number), and every column where rᴴM⁻¹r
# vanishes; a curvature pᴴAp ≤ curvatureTolerance·‖A‖·‖p‖² stops the
# iteration (`_curvatureStop`).
#
# Only the active columns are multiplied and preconditioned (a last one
# beside a stale one). They form a block, the first a columns of the
# workspace's arrays (E, W, P and AP), and a column that stops leaves it for
# good, the block's last column taking its place (`_leaveBlock!`; developer
# notes §10, "Only the active columns are multiplied"). Z, the caller's
# array, holds each column's iterate in its own place. Returns the status,
# the iterations and products, and the unit direction of a negative
# curvature (of the first such column of G) or nothing.
function _cgIteration!(Z::AbstractMatrix, setup::_CGSetup,
                       method::ConjugateGradient, q::Quadratic{T},
                       G::AbstractMatrix,
                       workspace::Workspace)::NamedTuple where {T}
    RealT = real(T)
    c = size(G, 2)
    TZ = _preconditionedEltype(setup, G)
    fill!(Z, 0)
    E = copyto!(_scratch(workspace, :recurrenceErrors, G, eltype(G),
                         size(G)...), G)
    W = _precondition!(_scratch(workspace, :preconditioned, G, TZ, size(G)...),
                       E, setup, q, workspace)
    P = copyto!(_scratch(workspace, :directions, G, TZ, size(G)...), W)
    AP = _scratch(workspace, :directionProducts, G, TZ, size(G)...)
    # Each column's state, by its index j.
    ez = real.(_columnDots(E, W))                # rᴴM⁻¹r
    rhsNorms = _columnNorms(G)
    # The block: column order[p] at position p ≤ a, without the columns that
    # have nothing to solve.
    order = collect(1:c)
    idle = findall(j -> !(rhsNorms[j] > 0 && ez[j] > 0), 1:c)
    # A column with a right-hand side whose rᴴM⁻¹r is not positive has
    # nothing that the preconditioner resolves (M⁻¹r lost to its rounding,
    # or an M that is not positive definite on it): it stays as it is, and
    # the solve is not converged whatever the other columns do.
    unresolved = any(j -> rhsNorms[j] > 0 && !(ez[j] > 0), 1:c)
    a = _leaveBlock!(order, c, idle, E, P)
    Zblock = _blockColumns(Z, order, a)
    status = a > 0 ? :maxIterations : :converged
    direction = nothing
    iterations = products = 0
    flat = RealT(method.curvatureTolerance * setup.normA)
    while a > 0 && iterations < method.maxIterations
        iterations += 1
        columns = order[1:a]
        Pb, APb = view(P, :, 1:a), view(AP, :, 1:a)
        Eb, Wb = view(E, :, 1:a), view(W, :, 1:a)
        # A single column is multiplied beside a stale one: faer takes one
        # column through its matrix–vector kernel, which rounds differently
        # from its products of several, and the iterates would leave the
        # path they follow in a block (developer notes §10).
        width = a == 1 && c > 1 ? 2 : a
        applyA!(view(AP, :, 1:width), q, view(P, :, 1:width))
        products += width
        curvature = real.(_columnDots(Pb, APb))
        # Without a tolerance (flat = 0) the test is the sign alone, and
        # the lengths cost a reduction and a transfer for nothing.
        lengths² = iszero(flat) ? nothing : _columnNorms(Pb) .^ 2
        breakdown = iszero(flat) ? any(curvature .<= 0) :
                    any(curvature .<= flat .* lengths²)
        if breakdown
            # A negative curvature proves A indefinite, one within rounding
            # of zero proves nothing (`_curvatureStop`).
            stopLengths² = something(lengths², _columnNorms(Pb) .^ 2)
            status, direction = _curvatureStop(curvature, stopLengths²,
                                               trues(a), Pb, flat;
                                               rank = columns)
            break
        end
        α = ez[columns] ./ curvature
        stepLength = _deviceRow(Z, α)
        Zblock .+= Pb .* stepLength
        Eb .-= APb .* stepLength
        # As the product: a rule's preconditioner may round one column
        # apart from several.
        _precondition!(view(W, :, 1:width), view(E, :, 1:width), setup, q,
                       workspace; capacity = c)
        ezNext = real.(_columnDots(Eb, Wb))
        residualNorms = _columnNorms(Eb)
        # A column whose rᴴM⁻¹r came to zero stops below; it is resolved
        # only where its residual is at its tolerance.
        if any(iszero, ezNext)
            unresolved |= any(p -> iszero(ezNext[p]) &&
                                   residualNorms[p] > method.tolerance *
                                                      rhsNorms[columns[p]],
                              1:a)
        end
        # The positions of the columns that have met their tolerance.
        stops = Int[]
        for (p, j) in enumerate(columns)
            done = iszero(ezNext[p]) ||
                   !(residualNorms[p] > method.tolerance * rhsNorms[j])
            done && push!(stops, p)
        end
        if length(stops) == a
            status = :converged
            break
        end
        Pb .= Wb .+ Pb .* _deviceRow(Z, ezNext ./ ez[columns])
        ez[columns] .= ezNext
        if !isempty(stops)
            a = _leaveBlock!(order, a, stops, E, P)
            Zblock = _blockColumns(Z, order, a)
        end
    end
    status === :converged && unresolved && (status = :unresolvedCurvature)
    return (; status, iterations, products, direction)
end

# The block of `_cgIteration!` without the positions `stops` (ascending)
# among its first a: from the last of them down, each takes the column at
# the block's last position, with its error and direction (its own are no
# longer read; W and AP are recomputed before they are), and the block
# shrinks by one. Returns the new a.
function _leaveBlock!(order::Vector{Int}, a::Integer,
                      stops::AbstractVector{<:Integer}, E::AbstractMatrix,
                      P::AbstractMatrix)::Int
    for p in Iterators.reverse(stops)
        if p < a
            view(E, :, p) .= view(E, :, a)
            view(P, :, p) .= view(P, :, a)
            order[p], order[a] = order[a], order[p]
        end
        a -= 1
    end
    return a
end

# The columns of Z in the block of `_cgIteration!`, in its order: a strided
# view while they are contiguous, through device indices otherwise.
_blockColumns(Z::AbstractMatrix, order::Vector{Int}, a::Integer
              )::AbstractMatrix =
    view(Z, :, _indexSet(Z, view(order, 1:a)))

# The result of a conjugate-gradient solve (`_cgSolve!`,
# `_deflatedCGSolve!`) with its certificates from the true errors of X,
# not the recurrence's, which cost a product per column; a converged
# solution that is not finite (an overflow on the way) solves nothing.
function _cgResult(Xout::AbstractVecOrMat, X::AbstractMatrix,
                   q::Quadratic, Wmatrix, normA::Real, rhsNorms,
                   status::Symbol, iterations::Integer, products::Integer,
                   direction, factor, workspace::Workspace,
                   details::NamedTuple = (;))::SolveResult
    errors = _trueErrors(q, X, Wmatrix, nothing, workspace)
    residuals = _residuals(errors, X, normA, rhsNorms)
    products += size(X, 2)
    status === :converged && any(!isfinite, residuals) && (status = :singular)
    return SolveResult(Xout, status, Float64(_largest(residuals)), iterations,
                       products, direction, nothing,
                       factor === nothing ? 0.0 : factor.backwardError,
                       nothing, 0.0, 0, details)
end

# What a conjugate-gradient solve reports beside its fields (`details` of
# its result): that its preconditioner could not be held to the directions
# of a quadratic's equalities (`preconditioner = :refused`), and it ran
# without one; where the method asks for columns of the factored part in
# it, how many it keeps with its count of negative eigenvalues, or
# `:refused` where it was not taken; nothing otherwise.
_cgDetails(setup::_CGSetup)::NamedTuple =
    merge(setup.held === :refused ? (; preconditioner = :refused) : (;),
          _columnsDetails(setup.columns))
_columnsDetails(::Nothing)::NamedTuple = (;)
_columnsDetails(columns::Symbol)::NamedTuple =
    (; preconditionerColumns = columns)
_columnsDetails(columns::_ColumnsPreconditioner)::NamedTuple =
    (; preconditionerColumns = (; columns.kept, columns.negativeCount))

# Whether a right-hand side is finite, from its columns' norms: where a norm
# is not, the entries decide (a finite right-hand side whose squares overflow
# goes on, and the iteration's own tests then find nothing resolved).
_finiteRightHandSide(rhsNorms, rhs::AbstractVecOrMat)::Bool =
    all(isfinite, rhsNorms) || all(isfinite, rhs)

# Conjugate gradients on a right-hand side that is not finite: there is
# nothing to solve, and a column the iteration never enters (its norm
# compares false with everything) must not come back as a converged zero.
# The solution is NaN and the status `:singular`, as for the direct solve's
# breakdown.
function _nonFiniteSolve(Xout::AbstractVecOrMat, factor)::SolveResult
    fill!(Xout, NaN)
    return SolveResult(Xout, :singular, Inf, 0, 0, nothing, nothing,
                       factor === nothing ? 0.0 : factor.backwardError,
                       nothing, 0.0)
end

# A deflated solve whose caller's directions hold one of negative curvature
# (`_deflationSpace`): A is not positive definite, and the solve ends before
# the iteration, as at the iteration's own test, with that direction and the
# solution zero, whose residual is the right-hand side's.
function _negativeCurvatureSolve!(Xout::AbstractVecOrMat, setup::_CGSetup,
                                  q::Quadratic, Wmatrix, products::Integer,
                                  workspace::Workspace)::SolveResult
    X = fill!(_asMatrix(Xout), 0)
    errors = _trueErrors(q, X, Wmatrix, nothing, workspace)
    rhsNorms = _columnNorms(errors)          # the errors of 0: rhs itself
    residuals = _residuals(errors, X, setup.normA, rhsNorms)
    return SolveResult(Xout, :negativeCurvature,
                       Float64(_largest(residuals)), 0,
                       products + size(X, 2), setup.deflation.negative,
                       nothing,
                       setup.factor === nothing ? 0.0 :
                                                  setup.factor.backwardError,
                       nothing, 0.0)
end

# Conjugate gradients deflated by the coarse basis Z of `_deflationSpace`
# (developer notes §7), the Ritz vectors of a caller's directions. After
# Saad, Yeung, Erhel and Guyomarc'h (2000): the part of the solution along
# Z comes from the coarse matrix E = ZᴴAZ, and every search direction is
# made A-orthogonal to Z, so the iteration runs on the complement. The
# recurrence's inner products are those of the preconditioned residual
# after that projection, the line search's along the direction. The
# coarse correction is applied at every step: rounding in the products AP
# leaves components of the errors along AZ, of size ε‖A‖, that the recursion
# alone never removes. The first coarse solve is refined once where the
# error it leaves is its own, and a column is done, besides at its
# tolerance, where its error is at the rounding of the coarse solve's
# subtraction, and where its direction is spent. A caller's direction of
# negative curvature ends the solve before the iteration, with that
# direction. (Stiff factored columns are not deflated: they are held as
# equalities, `_stiffHeld`, and reach no iteration.) Returns what
# `_cgSolve!` returns.
function _deflatedCGSolve!(Xout::AbstractVecOrMat, setup::_CGSetup,
                           method::ConjugateGradient, q::Quadratic{T}, W,
                           workspace::Workspace)::SolveResult where {T}
    RealT = real(T)
    (; normA, factor, deflation) = setup
    (; Z, AZ, E) = deflation
    Wmatrix = _columns(q, W)
    X = fill!(_asMatrix(Xout), 0)            # the caller's array
    products = setup.setupProducts           # AZ, formed with the setup
    deflation.negative === nothing ||
        return _negativeCurvatureSolve!(Xout, setup, q, Wmatrix, products,
                                        workspace)
    if W === nothing
        given = _stationaryRightHandSide!(
            _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q)
        rhs, rhsNorms = _asMatrix(given), [norm(given)]
    else
        rhs, rhsNorms = Wmatrix, _columnNorms(Wmatrix)
        given = Wmatrix
    end
    _finiteRightHandSide(rhsNorms, given) ||
        return _nonFiniteSolve(Xout, factor)
    m = size(rhs, 2)
    TZ = _preconditionedEltype(setup, rhs)
    # E⁻¹B on the host, and the coarse solution E⁻¹Zᴴ·R of residuals R
    # (k × m). A B that is not finite (an overflow on the way) gives NaN, so
    # that the iteration ends by its own tests rather than by an exception.
    coarseSolve(B)::Matrix = all(isfinite, B) ? solveLU(E, B) :
                             fill!(similar(B, float(eltype(B))), NaN)
    coarse(R)::Matrix = coarseSolve(_onHost(multiply(Z', R)))
    # The preconditioned residual V made A-orthogonal to Z, in place: V̂ = ΠV,
    # Π = I − Z E⁻¹(AZ)ᴴ (E is Hermitian: the Ritz values' diagonal), so
    # that (AZ)ᴴP = 0 after it. The recurrence's inner products are eᴴV̂, which
    # is eᴴV in exact arithmetic (Zᴴe = 0 after the coarse correction) and
    # the step that minimizes along the direction in floating point: e
    # keeps parts along Z at the products' rounding, which a
    # preconditioner that is large there (|D|⁻¹ on the near-null
    # coordinates of a wall's face, 10⁸ against 1) makes most of eᴴV, a
    # step hundreds of times too long (developer notes §7).
    project!(V)::AbstractMatrix =
        multiply!(V, Z,
                  _onDeviceOf(Z, coarseSolve(_onHost(multiply(AZ', V)))),
                  -1, true)
    # Where the coarse solve has left nothing outside Z, V and its part
    # along Z cancel to rounding, a direction that is no direction (its
    # step would be the residual's rounding divided by its own): the
    # column is spent. So is one whose eᴴV̂ is not positive: what is left
    # of its error lies along Z, to rounding.
    spent(P, vNorms, ez)::Vector{Bool} =
        (_columnNorms(P) .<= _dependenceThreshold(RealT) .* vNorms) .|
        .!(ez .> 0)

    R = copyto!(_scratch(workspace, :recurrenceErrors, rhs, eltype(rhs),
                         size(rhs)...), rhs)
    γhost = coarse(R)
    γ = _onDeviceOf(Z, γhost)                # y₀ = Z E⁻¹ Zᴴ rhs
    multiply!(X, Z, γ, true, true)
    # The error the coarse solve leaves, rhs − AZγ, is resolved only above
    # the rounding of its own formation, k + 1 terms that cancel; at or
    # below it there is nothing left to iterate on (a size that is not
    # finite sets no such level). The columns count one by one, their
    # coefficients being of the solution's size.
    terms = vec(transpose(_columnNorms(AZ)) * abs.(γhost))
    rounding = map(r -> isfinite(r) ? r : zero(r),
                   (size(Z, 2) + 1) * eps(RealT) .*
                   (_columnNorms(R) .+ terms))
    multiply!(R, AZ, γ, -1, true)
    # The coarse solve is as accurate as E allows. Where the error it
    # leaves holds AZ times the error of γ, far above the rounding of the
    # subtraction, where it should be orthogonal to Z, a second coarse
    # solve finds that part, and where it is most of what is left it is
    # applied: one step of iterative refinement, which the iteration's own
    # corrections would take only after a step along a direction made of
    # that error.
    AP = _scratch(workspace, :directionProducts, rhs, TZ, size(rhs)...)
    δγ = coarse(R)
    multiply!(AP, AZ, _onDeviceOf(Z, δγ))
    refined = _columnNorms(AP) .> _columnNorms(R) ./ 2
    if any(refined)
        δγ = _onDeviceOf(Z, δγ .* transpose(refined))
        multiply!(X, Z, δγ, true, true)
        multiply!(R, AZ, δγ, -1, true)
    end
    V = _precondition!(_scratch(workspace, :preconditioned, rhs, TZ,
                                size(rhs)...), R, setup, q, workspace)
    vNorms = _columnNorms(V)
    P = copyto!(_scratch(workspace, :directions, rhs, TZ, size(rhs)...),
                project!(V))
    ez = real.(_columnDots(R, V))
    # Relative to the errors left after the coarse solve, which the
    # iteration works on.
    targetNorms = _columnNorms(R)
    active = (targetNorms .> rounding) .& .!spent(P, vNorms, ez)
    status = any(active) ? :maxIterations : :converged
    direction = nothing
    iterations = 0
    while any(active) && iterations < method.maxIterations
        iterations += 1
        applyA!(AP, q, P)
        products += m
        curvature = real.(_columnDots(P, AP))
        lengths² = _columnNorms(P) .^ 2
        stop, direction = _curvatureStop(curvature, lengths², active, P,
                                         method.curvatureTolerance *
                                         RealT(normA))
        stop === nothing || ((status = stop); break)
        stepLength = _deviceRow(X, [active[k] ? ez[k] / curvature[k] :
                                                zero(RealT) for k in 1:m])
        X .+= P .* stepLength
        R .-= AP .* stepLength
        γ = _onDeviceOf(Z, coarse(R) .* transpose(active))
        multiply!(X, Z, γ, true, true)
        multiply!(R, AZ, γ, -1, true)
        active .&= _columnNorms(R) .> max.(method.tolerance .* targetNorms,
                                           rounding)
        if !any(active)
            status = :converged
            break
        end
        _precondition!(V, R, setup, q, workspace)
        vNorms = _columnNorms(V)
        project!(V)
        ezNext = real.(_columnDots(R, V))
        conjugation = [active[k] ? ezNext[k] / ez[k] : zero(RealT)
                       for k in 1:m]
        P .= V .+ P .* _deviceRow(X, conjugation)
        ez = ezNext
        active .&= .!spent(P, vNorms, ez)
        if !any(active)
            status = :converged
            break
        end
    end

    # Certificates from the true errors, not the recurrence.
    return _cgResult(Xout, X, q, Wmatrix, normA, rhsNorms, status,
                     iterations, products, direction, factor, workspace,
                     _cgDetails(setup))
end

# The space conjugate gradients deflate (`_deflatedCGSolve!`; developer
# notes §7): a caller's directions (`deflation`, or nothing), which
# `_callerDirections` turns into Ritz vectors Q̃ of A. The coarse basis is
# Z = Q̃ with AZ, the coarse matrix E = ZᴴAZ the diagonal of their Ritz
# values θ, and `negative` a caller's unit direction of negative curvature,
# which ends the solve, or nothing. Nothing when there is nothing to
# deflate. Returns the pair (space, the products the setup took).
function _deflationSpace(method::ConjugateGradient, q::Quadratic{T},
                         normA::Real, directions)::Tuple where {T}
    directions === nothing && return nothing, 0
    caller = _callerDirections(method, q, directions, real(T)(normA))
    caller === nothing && return nothing, 0
    (isempty(caller.θ) && caller.negative === nothing) &&
        return nothing, caller.products
    E = Matrix(Diagonal(eltype(caller.Q).(caller.θ)))
    return (; Z = caller.Q, AZ = caller.AQ, E, negative = caller.negative),
           caller.products
end

# The caller's directions Q for `_deflationSpace` (developer notes §7):
# given an orthonormal basis of their span (unit columns, then the Gram
# matrix's eigenvectors twice, dropping directions dependent to
# `_dependenceThreshold`), and replaced by the Ritz vectors of A in it, with
# their Ritz values θ. Those with θ > flat = curvatureTolerance·scale are
# kept, as Q̃ and AQ̃ with θ; a θ < −flat proves A indefinite to the products'
# rounding, and its unit Ritz vector is `negative`; those between, unresolved,
# are dropped. Also the products taken. Nothing for an empty space.
function _callerDirections(method::ConjugateGradient, q::Quadratic{T},
                           directions::AbstractVecOrMat,
                           scale::Real)::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    TQ = promote_type(T, eltype(directions))
    Q = copyto!(similar(directions, TQ, q.n, size(directions, 2)),
                directions)
    size(Q, 2) == 0 && return nothing
    Q = _orthonormalColumns(Q)
    Q === nothing && return nothing
    AQ = applyA!(similar(Q), q, Q)
    products = size(Q, 2)
    θ, V = _rayleighRitz(Q, AQ)
    flat = RealT(method.curvatureTolerance) * RealT(scale)
    negative = nothing
    if θ[1] < -flat                         # ascending: the most negative
        w = multiply(Q, _onDeviceOf(Q, V[:, 1:1]))
        negative = vec(w ./ sqrt(sum(abs2, w)))
    end
    kept = findall(>(flat), θ)
    Vkept = _onDeviceOf(Q, V[:, kept])
    return (; Q = multiply(Q, Vkept), AQ = multiply(AQ, Vkept),
            θ = θ[kept], negative, products)
end

# Where a conjugate gradient iteration stops on a direction's curvature
# pᴴAp, among the active columns: (:negativeCurvature, the unit direction)
# where pᴴAp < −flat·‖p‖², which proves A indefinite to the products'
# rounding; (:unresolvedCurvature, nothing) where |pᴴAp| ≤ flat·‖p‖², a
# curvature the products cannot resolve; (nothing, nothing) otherwise. Of
# several negative ones, the direction of the column first by `rank` (the
# right-hand sides' order, for a block that keeps its columns in another).
function _curvatureStop(curvature::AbstractVector, lengths²::AbstractVector,
                        active::AbstractVector, P::AbstractMatrix,
                        flat::Real; rank = eachindex(curvature))::Tuple
    negative = filter(k -> active[k] && curvature[k] < -flat * lengths²[k],
                      eachindex(curvature))
    if !isempty(negative)
        j = negative[argmin(rank[negative])]
        return :negativeCurvature, vec(P[:, j:j]) ./ sqrt(lengths²[j])
    end
    any(k -> active[k] && curvature[k] <= flat * lengths²[k],
        eachindex(curvature)) && return :unresolvedCurvature, nothing
    return nothing, nothing
end
