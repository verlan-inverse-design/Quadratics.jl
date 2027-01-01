# Conjugate gradients on the complement of a quadratic's columns (developer
# notes §7, "The columns' complement"): the option `complement` of
# `ConjugateGradient`. The set-up, the solves from it, and what it answers
# of a setup's questions.
#
# With [F′ U′] = Q_E T_E the merged solve's factor of the columns
# (src/solve/merged/factor.jl), the equalities' first, Q_E = [Q_F Q_U] of p
# and m columns, all the columns are held: no iteration meets a core. The
# columns that a caller names, the wall's span and the directions to
# deflate, are one group more, of a zero core, so that the span is no case
# of its own. A solution is
#
#     x = x_F + Va + y,    V = P_F Q_U,    Q_Eᴴy = 0,
#
# with P_F the projector onto the equalities' directions and x_F the
# point of least norm on their set, and with Π that onto the complement of
# all the columns
#
#     H = VᴴAV,   B = ΠAV,   K = Π(𝒫 − BH⁻¹Bᴴ)Π,
#     Ky = Π(r − BH⁻¹Vᴴr),   a = H⁻¹(Vᴴr − Bᴴy)
#
# for the errors r = rhs − Ax_F. 𝒫, the quadratic without its factor
# groups, is all of A that acts on the complement. H is of the columns'
# order and holds the cores; it is formed of the quadratic as stored and
# factored in the wide type (twice the working precision), and so are
# the two projectors. The iteration runs on K, in the working precision,
# through the restricted quadratic (src/solve/restricted.jl) with its held
# preconditioner. By Haynsworth A's inertia on the equalities' directions
# is H's and K's together, so that a negative eigenvalue of H is a
# negative curvature of A, known before any iteration.
#
# A solve is the merged solve's rounds (`_refinedRounds`) on the errors of
# the quadratic as stored, in the wide type, each answered by the
# elimination above with one run of conjugate gradients. The errors go
# through it whole: split onto the factor, as the merged solve's rounds
# have them (`_splitErrors`), a stiff column's force σ would leave
# ε‖U′‖‖σ‖ beside it, since U′ = Q_U T_E to the working precision alone,
# which H⁻¹ divides by the wall's eigenvalue.
#
# Over the rows are Q_E, the held columns [F′ Q_U] and B, with K's own
# arrays: all of the rows by the k = p + m columns or twice that, and none
# of the rows by the rows. They stay on the quadratic's device; what is
# of the columns' order (H, the Gram matrices, their factorizations) is on
# the host, as the merged solve has it (src/linalg/rows.jl).

# `rounds`: the most rounds on the stored errors, by the prototype's
# measurements, where 952 solves with the wall's span named settled within
# three (experimental/complementProducts, table (a) of `measureWall.jl`).
# `contraction`: what a run may leave of its right-hand side's solution,
# where K's least curvature, as the runs before it met it, says that a
# residual of √ε leaves more (`_innerTolerance`); set on the same instances
# with a span turned by 0.1 (developer notes §9).
# `columns`: the most columns that are held, since the set-up's time and
# memory grow as their square for each row. With 128 a solve took at most
# ten times as long as without the option where a third of the cores or more
# are stiff, on 1024 to 16384 rows, on blocks or as one group; where none is
# it takes 16 times as long or more from two columns on, and 70 to 330 times
# at 128 (developer notes §9, "By the columns").
const _COMPLEMENT_LIMITS = (; rounds = 3, contraction = 1 / 64, columns = 128)

# The solves of one call in this form, from one set-up: x⊛ into x and the
# fields of W into Y, either of them nothing for no such solve, with the
# set-up; or, where the form does not take the quadratic, why
# (`_complementSetup`; :columns for columns that are not of the
# quadratic's type, `_takesColumns`), for the caller to go on as without
# the option. `q`: the quadratic as it was given (the form makes its own
# basis of the columns, as the merged solve does). The set-up's arrays are
# in `storage`, that of a caller that keeps it. `held`: what a caller keeps
# of the columns' factor from point to point, or nothing.
function _complementSolves!(x, Y, q::Quadratic, W, method::ConjugateGradient,
                            workspace::Workspace,
                            storage::Workspace = workspace; wall = nothing,
                            deflation = nothing,
                            held::Union{Nothing, _HeldFactor} = nothing
                            )::Union{Symbol, Tuple}
    _takesColumns(q, W) || return :columns
    setup = _complementSetup(method, q, _subWorkspace(storage, :complement);
                             wall, deflation, held)
    setup isa Symbol && return setup
    # (The set-up's kind is known when it is made: what follows is compiled
    # for the one that arrives.)
    solved = Base.inferencebarrier(_complementSolve!)
    stationary = x === nothing ? nothing :
                 solved(x, setup, nothing, workspace; countSetup = true)
    fields = Y === nothing ? nothing :
             solved(Y, setup, W, workspace; countSetup = x === nothing)
    return stationary, fields, setup
end

# The set-up of q, or why the form does not take it:
#
# - :eltype, an element type beyond the machine's floats: the columns'
#   block is formed in twice the working precision, a type of the
#   hardware's or the package's double words only for those;
# - :device, a quadratic on a device with couplings or rule parts, whose
#   errors in the wide type are formed on the host alone (`_errorsOver`);
# - :columns, named columns that are not of the quadratic's type;
# - :noColumns, nothing to hold: K would be the quadratic itself;
# - :manyColumns, more columns than `_COMPLEMENT_LIMITS.columns`, counted
#   as they are given, before any work on them;
# - :range, a norm or a block that is not finite;
# - :singular, H singular to its factorization, which says nothing of A
#   (H is A on the columns' span alone);
# - and what the columns' factor says (`_columnFactor`: :equalities, one of
#   them dependent on the others).
#
# `wall`, `deflation`: the columns named, checked, or nothing.
function _complementSetup(method::ConjugateGradient, q::Quadratic,
                          storage::Workspace; wall = nothing,
                          deflation = nothing,
                          held::Union{Nothing, _HeldFactor} = nothing
                          )::Union{Symbol, _ComplementSetup}
    eltype(q) <: _FaerTypes || return :eltype
    _isOnDevice(q) && (q.rules !== nothing || q.couplings !== nothing) &&
        return :device
    (_takesColumns(q, wall) && _takesColumns(q, deflation)) ||
        return :columns
    q.lowRank === nothing && wall === nothing && deflation === nothing &&
        return :noColumns
    working = _workingQuadratic(q)
    _givenColumns(working, wall, deflation) <= _COMPLEMENT_LIMITS.columns ||
        return :manyColumns
    normA = normBound(working)
    isfinite(normA) || return :range
    projector = _equalityProjector(_evenColumns(working))
    named = _namedColumns(working, wall, deflation, projector)
    form, one = _basisForm(_withNamedColumns(working, named), held)
    factor = _columnFactor(held, form, one)
    factor isa Symbol && return factor
    size(factor.QE, 2) == 0 && return :noColumns
    # (The spans as they were named, in copies: a kept set-up is compared
    # with them, and a caller's array may be written since.)
    kept(X)::Union{Nothing, AbstractMatrix} = X === nothing ? nothing :
                                                              copy(X)
    return Base.inferencebarrier(_eliminatedColumns)(
        method, working, factor, projector, normA,
        named === nothing ? 0 : size(named, 2), kept(wall), kept(deflation),
        storage)
end

# The set-up from the columns' factor. It takes one product with A for each
# column of V and one with 𝒫 for each held column (`_restricted`, which
# takes those of the m columns again: it has no argument for a product
# that a caller has).
function _eliminatedColumns(method::ConjugateGradient, q::Quadratic{T},
                            factor::_ColumnFactor, projector, normA::Real,
                            named::Int, wall, deflation, storage::Workspace
                            )::Union{Symbol, _ComplementSetup} where {T}
    TW = extendedType(T)
    (; QE, p) = factor
    n, k = size(QE)
    m = k - p
    bare = _explicitPart(q)
    own = _factorEqualities(factor)
    columns = _heldColumns(own === nothing ? QE : hcat(own.F, QE[:, p+1:k]),
                           TW)
    H, B = zeros(TW, m, m), fill!(similar(QE, n, m), 0)
    zeroSide = fill!(similar(QE, n), 0)
    for j in 1:m
        v = _ontoSet(own, TW.(QE[:, p+j]), false)
        Av = .-_storedErrorsOf(q, bare, v, zeroSide)
        H[:, j] = _alongColumns(own, columns, p, Av)
        B[:, j] = T.(_ontoSet(columns, Av, false))
    end
    all(isfinite, H) || return :range
    H = hermitianPart(H)
    F = factorLU(H)
    F.info == 0 || return :singular
    negative = m == 0 ? 0 : hermitianInertia(H)[2]
    restricted, iteration, products = nothing, nothing, m
    # (Nothing to iterate on where H decides, or where the columns span
    # every row.)
    if negative == 0 && k < n
        inverse = _luSolution(F, Matrix{TW}(I, m, m))
        K = _complementQuadratic(bare, QE, B, inverse)
        restricted = _restricted(K, _equalityProjector(K))
        iteration = _cgSetup(_innerIteration(method, method.tolerance),
                             restricted.quadratic, storage; held = restricted)
        products += restricted.products
    end
    return _ComplementSetup(method, q, bare, p, named, own, columns, B,
                            _isOnDevice(B) ? nothing : Matrix(B'), H, F,
                            negative, restricted, iteration, projector,
                            Float64(normA), wall, deflation, products)
end

# solve(q) (`W === nothing`) or solve(q, W) from a set-up, into Xout,
# column by column: the first solve is that of the errors at zero, moved
# onto the equalities' set, and the rounds follow (`_refinedRounds`). The
# status is that of the first solve's iteration where it did not converge,
# :negativeCurvature where any of them met one, and otherwise the
# estimate of the relative error decides: :converged where it is at most
# the method's `tolerance`, :unsettled beyond (`method`: the set-up's, or
# one to another tolerance). The certificates are
# those of the quadratic from its own parts, as every solve's are
# (`_solutionCertificates`). `countSetup`: whether the products of the
# set-up are this result's to count.
function _complementSolve!(Xout::AbstractVecOrMat, setup::_ComplementSetup,
                           W, workspace::Workspace;
                           method::ConjugateGradient = setup.method,
                           countSetup::Bool = false)::SolveResult
    (; quadratic, projector, iteration) = setup
    q, T = quadratic, eltype(quadratic)
    offsets = W === nothing
    X, Wmatrix = _asMatrix(Xout), _columns(q, W)
    rhs = offsets ? _stationaryRightHandSide!(
              _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q) :
          Wmatrix
    _finiteRightHandSide(offsets ? [norm(rhs)] : _columnNorms(rhs), rhs) ||
        return _nonFiniteSolve(Xout, nothing)
    taken = _ComplementTaken(countSetup ? setup.products : 0)
    status, rounds, estimate = :converged, _COMPLEMENT_LIMITS.rounds, 0.0
    if setup.negative > 0
        # (H is A on V: its eigenvector is a direction of A's.)
        status = :negativeCurvature
        taken.direction = _softDirection(setup)
        _ontoEqualities!(fill!(X, 0), projector, offsets)
        rounds, estimate = 0, Inf
    else
        for j in axes(X, 2)
            x, solved = _complementColumn(
                setup, method, offsets ? nothing : T.(Wmatrix[:, j]),
                workspace, taken)
            view(X, :, j) .= x
            status === :converged && (status = solved.status)
            rounds = min(rounds, solved.rounds)
            estimate = max(estimate, solved.estimate)
        end
        taken.direction === nothing || (status = :negativeCurvature)
    end
    _, residual, equalityError = _solutionCertificates(
        q, X, Wmatrix, projector, setup.normA, workspace, :complementErrors)
    status === :converged && !isfinite(residual) && (status = :singular)
    factor = iteration === nothing ? nothing : iteration.factor
    details = (; complement = (; columns = size(setup.columns.F, 2),
                               setup.named, products = setup.products,
                               rounds, estimate))
    return SolveResult(Xout, status, residual, taken.iterations,
                       taken.products + size(X, 2), taken.direction, nothing,
                       factor === nothing ? 0.0 : factor.backwardError,
                       nothing, equalityError, 0,
                       iteration === nothing ? details :
                       merge(_cgDetails(iteration), details))
end

# One column's solution, with its status, the rounds kept and the estimate:
# the last correction's length relative to x's, or what the last run may
# have left where that is more (`_ComplementTaken`): a correction from a
# K nearly singular is short of the part that its run did not resolve, and
# its length alone does not see that.
function _complementColumn(setup::_ComplementSetup,
                           method::ConjugateGradient, rhs,
                           workspace::Workspace, taken::_ComplementTaken
                           )::Tuple{AbstractVector, NamedTuple}
    (; quadratic, bare, own, columns) = setup
    q, T = quadratic, eltype(quadratic)
    TW = extendedType(T)
    # The correction of an iterate z: its move onto the equalities' set, in
    # the wide type (`_ontoSet` says why), with the solve of the errors
    # there; nothing where the iteration did not converge.
    function correction(z::AbstractVector)::Union{Nothing, AbstractVector}
        on = _ontoSet(own, TW.(z), rhs === nothing)
        r = _storedErrorsOf(q, bare, on, rhs)
        taken.products += 1
        δ = T.((on .- z) .+ _throughColumns(setup, method, r, workspace,
                                              taken))
        return taken.status === :converged && all(isfinite, δ) ? δ : nothing
    end
    taken.curvature = Inf
    x = fill!(similar(columns.F, T, q.n), 0)
    start = correction(x)
    start === nothing && return x, (; rounds = 0, estimate = Inf,
        status = taken.status === :converged ? :singular : taken.status)
    x, rounds, estimate, _ = _refinedRounds(
        correction, start, _unitRoundoff(T), _COMPLEMENT_LIMITS.rounds)
    estimate = max(estimate, taken.left / max(Float64(norm(x)),
                                              floatmin(Float64)))
    settled = estimate <= method.tolerance
    return x, (; rounds, estimate,
               status = settled ? :converged : :unsettled)
end

# The y of Ay = r on the equalities' directions by the elimination, r in
# the wide type and y with it: H's equations taken out, one run of
# conjugate gradients on K, by `method` to `_innerTolerance`, and the way
# back. What the run leaves of y, at most its residual over K's least
# eigenvalue, is noted in `taken` by the least curvature gᴴy/‖y‖² of the
# column's solutions, which a solution near a soft direction of K has.
function _throughColumns(setup::_ComplementSetup, method::ConjugateGradient,
                         r::AbstractVector{TW},
                         workspace::Workspace, taken::_ComplementTaken
                         )::AbstractVector{TW} where {TW}
    (; quadratic, p, own, columns, B, Bt, F, restricted, iteration) = setup
    T = eltype(quadratic)
    along = _alongColumns(own, columns, p, r)
    iteration === nothing &&
        return _ofColumns(own, columns, p, _luSolution(F, along))
    # Π(r − BH⁻¹Vᴴr), rounded once, where the iteration takes it.
    g = _ontoSet(columns, r .- _timesWide(B, _solvedBy(F, along)), false)
    G, Y = reshape(T.(g), :, 1), similar(columns.F, T, quadratic.n, 1)
    tolerance = _innerTolerance(setup, method, taken.curvature)
    inner = _cgSolve!(Y, iteration, _innerIteration(method, tolerance),
                      restricted.quadratic, G, workspace)
    length2 = Float64(sum(abs2, Y))
    length2 > 0 && (taken.curvature = min(
        taken.curvature, abs(Float64(real(dot(G, Y)))) / length2))
    taken.left = tolerance * Float64(norm(G)) / taken.curvature
    taken.iterations += inner.iterations
    taken.products += inner.products
    taken.status = inner.status
    inner.direction === nothing ||
        (taken.direction = _complementDirection(setup, inner.direction))
    y = _ontoSet(columns, TW.(vec(Y)), false)
    a = _solvedBy(F, along .- _adjointWide(B, Bt, y, TW))
    return _ofColumns(own, columns, p, a) .+ y
end

# =============================================================================
# What a caller that keeps the set-up reads of it (src/solve/setups.jl)
# =============================================================================

_setupNormA(setup::_ComplementSetup)::Real = setup.normA
_setupMethod(setup::_ComplementSetup)::SolveMethod = setup.method
_setupSpan(setup::_ComplementSetup)::Union{Nothing, AbstractMatrix} =
    setup.wall
_sameSpan(setup::_ComplementSetup, wall)::Bool =
    _sameDirections(setup.wall, wall)
_setupCheckStart(::_ComplementSetup, method, workspace::Workspace)::Nothing =
    nothing

# =============================================================================
# Helpers
# =============================================================================

# The number of columns that the form would hold, as they are given: the
# equalities', the factor groups' and the named ones. (Their basis may fold
# some of them, but making it costs as their number squared for each row.)
_givenColumns(q::Quadratic, named...)::Int =
    q.n - _directionCount(q) + _storedColumns(q) +
    sum(X -> X === nothing ? 0 : size(X, 2), named)

# The columns that a caller names, on the equalities' directions: the
# wall's span on the package's basis of it, with its refusals
# (`_wallBasis`), and the directions to deflate as conjugate gradients take
# them (`_callerDirections`: an orthonormal basis, dependent ones dropped).
# Nothing for none.
function _namedColumns(q::Quadratic{T}, wall, deflation, projector
                       )::Union{Nothing, AbstractMatrix{T}} where {T}
    span = wall === nothing ? nothing : _wallBasis(q, wall, projector)
    deflation === nothing && return span
    directions = _orthonormalColumns(_ontoEqualities!(
        _copyAs(T, deflation), projector, false))
    return directions === nothing ? span :
           span === nothing ? directions : hcat(span, directions)
end

# q with the named columns in one group more, of a zero core, which adds
# nothing to A. The basis of all the columns folds what of them the others
# span. (The group is on every row, so that it joins the sets of groups
# that share no row, `_columnSets`, into one.)
_withNamedColumns(q::Quadratic, ::Nothing)::Quadratic = q
function _withNamedColumns(q::Quadratic{T}, Z::AbstractMatrix{T}
                           )::Quadratic{T} where {T}
    K = size(Z, 2)
    group = LowRank(Z, fill!(similar(Z, K), 0), fill!(similar(Z, K, K), 0);
                    support = _allBlocks(q.layout))
    return Quadratic{T}(q, q.c, q.b, q.D,
                        LowRank{T}[something(q.lowRank, LowRank{T}[]); group],
                        q.couplings, q.offsets, q.rules)
end

# K as a quadratic held to Q_Eᴴy = 0, the shape in which the stiff columns
# are held (`_stiffHeld`): 𝒫 with the factor group B(−H⁻¹)Bᴴ, and the
# columns as equalities. H⁻¹ is rounded to the working precision here, in
# the operator that the iteration runs on; the elimination has H's factors
# in the wide type. (`_restricted` lays the equalities out on every row,
# and so Q_E is one group.)
function _complementQuadratic(bare::Quadratic{T}, QE::AbstractMatrix{T},
                              B::AbstractMatrix{T}, inverse::Matrix
                              )::Quadratic{T} where {T}
    groups = LowRank{T}[]
    support = _allBlocks(bare.layout)
    isempty(inverse) ||
        push!(groups, LowRank(B, _movedTo(B, hermitianPart(T.(.-inverse)));
                              support))
    push!(groups, Equalities(QE; support))
    return Quadratic{T}(bare, zero(bare.c), nothing, bare.D, groups,
                        bare.couplings, nothing, bare.rules)
end

# The conjugate gradients of the inner solves: the caller's, stopped at
# `tolerance`, and with no column kept in the preconditioner, K having none
# of A's.
_innerIteration(method::ConjugateGradient, tolerance::Real
                )::ConjugateGradient =
    _withFields(method; tolerance, preconditionerColumns = :none,
                complement = false)

# Where a run stops: at √ε, or at the caller's tolerance where that is
# looser, since the rounds take the rest. A residual of τ‖g‖ leaves up to
# τ‖K‖/λ of a round's solution, λ the least eigenvalue of K, which is far
# below ‖K‖ where a span misses the wall's direction: the runs after the
# first stop where that is `contraction`, by the least curvature λ met so
# far, but not below ε.
function _innerTolerance(setup::_ComplementSetup, method::ConjugateGradient,
                         curvature::Float64)::Float64
    εT = Float64(eps(real(eltype(setup.quadratic))))
    asked = max(Float64(method.tolerance), sqrt(εT))
    isfinite(curvature) || return asked
    return min(asked, max(εT, _COMPLEMENT_LIMITS.contraction * curvature /
                              Float64(setup.iteration.normA)))
end

# The held columns E = [F′ Q_U] in the shape of `_factorEqualities`, for
# `_ontoSet` to take a vector onto their complement in the wide type: with
# the factorization of their Gram matrix there and no offsets.
function _heldColumns(E::AbstractMatrix{T}, ::Type{TW})::NamedTuple where {T,
                                                                          TW}
    k = size(E, 2)
    Et = _isOnDevice(E) ? nothing : Matrix(E')
    G = Et === nothing ?
        reduce(hcat, [_adjointWide(E, nothing, E[:, j], TW) for j in 1:k]) :
        _wideTimes(Et, TW.(E))
    return (; F = E, Ft = Et, gram = factorLU(hermitianPart(G)),
            φ = zeros(TW, k))
end

# Vᴴr and Va in the wide type, V = P_F Q_U: Q_U the held columns after the
# first p, and P_F applied to the vector over the rows.
_alongColumns(own, columns::NamedTuple, p::Int, r::AbstractVector{TW}
              ) where {TW} =
    _adjointWide(columns.F, columns.Ft, _ontoSet(own, r, false), TW)[p+1:end]
_ofColumns(own, columns::NamedTuple, p::Int, a::AbstractVector{TW}
           ) where {TW} =
    _ontoSet(own, _timesWide(columns.F, [zeros(TW, p); a]), false)

# H⁻¹g by the kept factors (g itself without columns of a core).
_solvedBy(F, g::AbstractVector)::AbstractVector =
    isempty(g) ? g : _luSolution(F, g)

# The errors rhs − Ax of the quadratic as stored in the wide type (nothing:
# its own right-hand side), where its arrays are.
function _storedErrorsOf(q::Quadratic, bare::Quadratic,
                         x::AbstractVector{TW}, rhs)::AbstractVector where {TW}
    _isOnDevice(q) && return _errorsOver(q, x, rhs, TW)
    q.rules === nothing || return _ruleStoredErrors(q, x, rhs; bare)
    wide(v)::Matrix{TW} = reshape(TW.(v), :, 1)
    return vec(first(_refinedErrors(q, nothing, wide(x),
                                    rhs === nothing ? nothing : wide(rhs))))
end

# The unit direction Vv of A's negative curvature, v the eigenvector of H's
# least eigenvalue.
function _softDirection(setup::_ComplementSetup)::AbstractVector
    values, vectors = hermitianEigen(setup.H)
    return _unitDirection(setup, _ofColumns(setup.own, setup.columns,
                                            setup.p,
                                            vectors[:, argmin(values)]))
end

# A direction d of negative curvature of K as one of A's: Πd − VH⁻¹BᴴΠd.
function _complementDirection(setup::_ComplementSetup, d::AbstractVector
                              )::AbstractVector
    (; own, columns, p, B, Bt, F) = setup
    TW = extendedType(eltype(setup.quadratic))
    y = _ontoSet(columns, TW.(d), false)
    a = _solvedBy(F, _adjointWide(B, Bt, y, TW))
    return _unitDirection(setup, y .- _ofColumns(own, columns, p, a))
end
function _unitDirection(setup::_ComplementSetup, d::AbstractVector
                        )::AbstractVector
    direction = eltype(setup.quadratic).(d)
    return direction ./ norm(direction)
end
