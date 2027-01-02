# Stiff columns in conjugate gradients (developer notes §7, "Stiff columns
# held"): which columns are stiff, on a rough basis of them, and the solve
# that holds them as the equalities they are in the limit.

# The stiff columns conjugate gradients hold as equalities (`_stiffHeld`;
# developer notes §7): the compressed factor columns u₊ᵢ (developer notes §6)
# with |Λᵢ|‖u₊ᵢ‖² ≥ stiffness·d_max, whose products with a direction round at
# about ε|Λᵢ|‖u₊ᵢ‖², beyond what the rest of A resolves, those of all groups
# on a rough basis of them (developer notes §6, "The columns' basis"):
# columns of different groups may depend on each other, as a constraint's do
# with those of its parts on their own blocks. Returns the basis Z (n × k) on
# the device; on the host its Gram matrix ZᴴZ, the offsets β_Z, the core and
# the vector c with which yᴴCy + 2 Re(yᴴc), C the core and y = Zᴴx + β_Z, is
# the stiff columns' part up to a constant (zero where their offsets agree);
# and for `_restRightHandSide!` the compression, the stiff columns'
# positions and every column's offset.
# Nothing when no column is stiff, without a factored part, or with rule
# parts; `(; refused)` when ZᴴZ is singular to coreTolerance all the same or
# not finite.
# `gram`: the Gram matrix of q's factor groups, stacked (`_stackedGram`),
# from a caller that holds it, or nothing. `tested`: that the caller has run
# the test by groups (`_noneStiff`) and found a stiff column.
function _stiffColumns(method::ConjugateGradient, q::Quadratic{T},
                       normA::Real, gram::Union{Nothing, Matrix} = nothing;
                       tested::Bool = false
                       )::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    (isfinite(method.stiffness) && q.lowRank !== nothing &&
     q.rules === nothing) || return nothing
    dScale = _stiffScale(q, normA)
    # Whether any column is stiff is read first from the groups compressed
    # each on its own (`_noneStiff`), which form no Gram matrix of every
    # group's columns stacked: most solves have none, and stop here. (A
    # caller's Gram matrix is that matrix already, and serves below.)
    gram === nothing && !tested && _noneStiff(method, q, normA, dScale) &&
        return nothing
    # The compression with the scales given, the caller's bound on ‖A‖ and
    # the test's d_max: it decides nothing by them (each decision is
    # relative to its own group's scale, developer notes §6) and nothing
    # here reads them back, where finding them takes the largest
    # eigenvalue of the Gram matrix of every column stacked, O(p³) for p
    # columns (all but 0.1 s of 6 s at p = 3 700: developer notes §7).
    compressed = _compress(q, method.coreTolerance; bracket = false,
                           normA = RealT(normA), dMax = dScale,
                           keptGram = gram === nothing ? nothing : (; gram))
    p = length(compressed.Λhost)
    p == 0 && return nothing
    weights, norms = zeros(RealT, p), zeros(RealT, p)
    offsets = zeros(eltype(compressed.prototype), p)
    for group in compressed.groups
        norms[group.columns] .= _columnNorms(group.U)
        weights[group.columns] .= abs.(compressed.Λhost[group.columns]) .*
                                  norms[group.columns] .^ 2
        offsets[group.columns] .= Array(group.β)
    end
    stiff = findall(>=(RealT(method.stiffness) * dScale), weights)
    isempty(stiff) && return nothing
    k = length(stiff)
    # The stiff columns, each times a power of two that brings its norm into
    # [1/2, 1): exactly, and so that their Gram matrix is finite where the
    # columns' own overflows (subset-sum weights of 30 bits in Float32;
    # developer notes §7) and tells how near they are to dependent whatever
    # their lengths: a column that stands alone in its core keeps its own,
    # one of a factored component has about one. Their offsets and cores
    # scale with them.
    units = inv.(_powerOfTwo.(norms[stiff]) .* 2)
    selection = zeros(eltype(compressed.prototype), p, k)
    for (j, i) in enumerate(stiff)
        selection[i, j] = units[j]
    end
    TZ = promote_type(T, eltype(compressed.prototype))
    columns = _factorTimes!(similar(compressed.prototype, TZ, q.n, k),
                            compressed, selection)
    products = _onHost(multiply(columns', columns))
    products = hermitianPart(products)
    all(isfinite, products) || return (; refused = true)
    core = Matrix{TZ}(Diagonal(compressed.Λhost[stiff] ./ units .^ 2))
    (; U, gram, C, β, c, left) = _apartColumns(columns, products, core,
                                               TZ.(units .* offsets[stiff]))
    # What is left of a column that others hold is not stiff by itself, and
    # gives its offset to c: at its unit norm the offset is huge, and the point
    # where its argument vanishes far away. Of a size with the rounding of the
    # columns, which the compression rotates and equalities project, it is
    # none, and may lie along the equalities themselves.
    soft = abs.(real.(diag(C))) .< RealT(method.stiffness) * dScale
    βZ = ifelse.(soft, zero(β), β)
    c .+= C * (β .- βZ)
    held = findall(.!(soft .& (left .<= 100 * eps(RealT))))
    gramZ = gram[held, held]
    # Columns that their own Gram matrix does not resolve would do harm: then
    # none is held.
    values = abs.(hermitianEigenvalues(gramZ))
    minimum(values) > method.coreTolerance * maximum(values) ||
        return (; refused = true)
    return (; Z = length(held) == length(soft) ? U : U[:, _indexSet(U, held)],
            gramZ, βZ = βZ[held], core = C[held, held], c = c[held],
            compressed, stiff, offsets)
end

# The scale d_scale of the stiff test: the pointwise part's, or ‖A‖ where
# there is none.
function _stiffScale(q::Quadratic{T}, normA::Real)::real(T) where {T}
    pointwiseNorm = _pointwiseNorm(q)
    return pointwiseNorm > 0 ? pointwiseNorm : real(T)(normA)
end

# Whether no column of q's factor groups is stiff by `_stiffColumns`' test,
# |Λᵢ|‖u₊ᵢ‖² ≥ stiffness·d_scale, read from the groups compressed each on
# its own with that test's scales (`_groupwiseCompressed`): their columns
# and core values are those of the compression of all the groups at once,
# bit for bit, and the test reads nothing between two groups, where that
# compression holds the Gram matrix of every group's columns stacked, p × p
# for p columns in all (developer notes §7, "The stiff columns on a basis of
# their own", *The test, by groups first*). With an equality group it
# decides nothing (false): the test of all the groups at once does.
function _noneStiff(method::ConjugateGradient, q::Quadratic{T}, normA::Real,
                    dScale::Real)::Bool where {T}
    RealT = real(T)
    any(group -> group.hard, q.lowRank) && return false
    threshold = RealT(method.stiffness) * dScale
    pieces = _groupwiseCompressed(q, q.lowRank, method.coreTolerance, normA;
                                  dMax = dScale)
    for piece in pieces
        norms = RealT.(_columnNorms(piece.U))
        weights = RealT.(abs.(piece.Λ) .* norms .^ 2)
        any(>=(threshold), weights) && return false
    end
    return true
end

# The Gram matrix of q's factor groups without its equality groups, stacked,
# from that of all of them (`_KeptGram`); nothing for nothing.
_softGram(q::Quadratic, ::Nothing)::Nothing = nothing
function _softGram(q::Quadratic, kept::_KeptGram)::Matrix
    rows = Int[i for (group, range) in zip(q.lowRank,
                                           _groupColumns(q.lowRank))
               if !group.hard for i in range]
    return kept.gram[rows, rows]
end

# The stationarity error of solve(q) at x_p, where the stiff columns'
# factored arguments vanish (`_stiffHeldSolve!`), formed from the
# compression with those terms left out: b − (D + Ξ)x_p − ρ −
# Σᵢ u₊ᵢΛᵢ(u₊ᵢᴴx_p + β₊ᵢ) over the other columns i, ρ the compression's
# remainder. Leaving them out perturbs the stiff offsets by the rounding of
# Zᴴx_p, where the raw form's evaluation of the stiff arguments adds that
# rounding, of size ε‖A‖‖x_p‖, along Z to the right-hand side. Where their
# offsets disagree they leave Zρ there (`_stiffHeld`), of the rest's size,
# ρ = `left`. Into E.
function _restRightHandSide!(E::AbstractMatrix, q::Quadratic,
                             Xp::AbstractMatrix, columns::NamedTuple,
                             workspace::Workspace)::AbstractMatrix
    (; Z, left, compressed, stiff, offsets) = columns
    _pointwiseErrors!(E, q, Xp)
    compressed.remainder === nothing || (E .-= compressed.remainder)
    all(iszero, left) ||
        multiply!(E, Z, _onDeviceOf(Z, left), -1, true)
    ζ = zeros(eltype(offsets), length(offsets), 1)
    for group in compressed.groups
        ζ[group.columns, :] .= Array(_measure(compressed.layout, group, Xp))
    end
    coefficients = compressed.Λhost .* (ζ .+ offsets)
    coefficients[stiff, :] .= 0
    terms = _scratch(workspace, :deflatedTerms, E, eltype(E), size(E)...)
    E .-= _factorTimes!(terms, compressed, coefficients)
    q.b === nothing || (E .+= q.b)
    return E
end

# A's stiff columns held as the equalities they are in the limit, with
# their finite cores kept exactly (developer notes §7, "Stiff columns
# held"). With Z a basis of the stiff columns and Λ_Z their core on it
# (`_stiffColumns`), A = A_r + ZΛ_ZZᴴ, and A y = r is
#
#     A_r y + Z η = r,    Zᴴy = t,    η = Λ_Z t:
#
# an equality whose right-hand side its own multiplier η gives. Write
# y = y′ + Z̃t with Z̃ = Z(ZᴴZ)⁻¹, so that Zᴴy′ = 0. The equations along Z̃
# give t, E t = Z̃ᴴr − Cᴴy′, with C = A_rZ̃ and E = Z̃ᴴA_rZ̃ + Λ_Z (k × k: the
# stiff core, which may be singular where columns' cores cancel, and a term
# of the rest's size); those on the directions Zᴴy′ = 0 are then
#
#     (A_r − C E⁻¹Cᴴ) y′ = r − C E⁻¹Z̃ᴴr,
#
# the system of a quadratic held to the equalities Zᴴy′ = 0 whose operator
# is the rest of A less a term of rank k, of the size of ‖A_r‖²/‖Λ_Z‖, with
# no stiff column in it. Conjugate gradients solve it as they solve any
# quadratic held to equalities (src/solve/restricted.jl), their
# preconditioner held to the directions, and no product passes through a
# stiff column, so that nothing rounds at the stiff columns' scale. A_r is
# the pointwise part with the compression's columns (§6), the stiff ones'
# cores set to zero, group by group on their supports.
#
# A quadratic held to equalities of its own, Fᴴx + φ = 0, takes the stiff
# columns into them. Everything is then on S: the stiff test and the
# columns are those of the factor groups taken onto F's directions, P_FU_g
# with the offsets at x₀, as the restricted quadratic holds them
# (`_groupsOnDirections`), so that a column the equalities hold already (it
# lies in their span) has no weight left and is none of Z, and one they
# leave stiff enters with what it keeps on S. Z lies there, Z̃ = Z(ZᴴZ)⁻¹
# with it, the equations are the same, and the held system is on the
# directions of F and Z together, two sets of columns orthogonal to each
# other.
#
# E is A on Z̃'s span, Z̃ᴴAZ̃, and the held operator its Schur complement,
# so that A's inertia (on F's directions) is E's plus the held operator's
# on the complement: a negative eigenvalue of E, as a stiff column of
# negative core gives, is a negative curvature of A along Z̃v for its
# vector v, known before any iteration (`negative`, the unit direction).
#
# Returns that held quadratic with Z̃, C, E, the stiff columns' record
# (`_stiffColumns`, of q itself or of its groups on S, `bare`), F's
# projector (`projector`, from a caller that holds it) and q (`source`);
# or the direction of negative curvature that E holds, with the record; or
# nothing: where no column is stiff (or `stiffness` is Inf), where E is
# singular to coreTolerance, and on a quadratic with rule parts or mixed
# fields (a mixed one's solves run on its realification). The iteration
# then meets the columns as they are. In single precision, whose coreTolerance
# is no small number, a singular E is that of stiff columns whose cores
# cancel to some 10⁻⁵ or less, and the iteration would lose what they leave:
# the solve is made in double instead (`(; refused)`, with ‖A‖ and the
# projector; `_stiffHeldSolve!`). `gram`, the Gram matrix of q's factor
# groups from a caller that keeps it (`_keptGram!`), spares forming it for
# ‖A‖ and for the columns as given. With `split`, from a solve that nothing
# keeps on every row at once, and a stiff column found, the quadratic's
# chunks with ‖A‖ instead, before anything over every row is formed, where
# it falls into several (`_productChunks`; `given`, the quadratic whose
# solved form q is, for theirs): each holds its own stiff columns
# (`_chunkedSolves!`).
function _stiffHeld(method::ConjugateGradient, q::Quadratic{T},
                    plan::Union{Nothing, BlockPlan}; projector = nothing,
                    gram::Union{Nothing, _KeptGram} = nothing,
                    split::Bool = false, given::Quadratic = q
                    )::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    (isfinite(method.stiffness) && q.rules === nothing && !isMixed(q)) ||
        return nothing
    equalities = _hasEqualities(q)
    d = q.D === nothing ? nothing : q.D.diag
    if equalities
        # No column is stiff on S that is not stiff as given (a group's
        # operator on the directions is a compression of its own): the
        # test of the columns as given spares the projection where it
        # finds none, as it mostly does.
        raw = LowRank[group for group in q.lowRank if !group.hard]
        normA = RealT(_cgNorm(q, nothing, gram))
        (isempty(raw) ||
         _stiffColumns(method, _withCouplingsOf(q; D = d, lowRank = raw),
                       normA, _softGram(q, gram)) === nothing) &&
            return nothing
        # On S: q's factor groups on the equalities' directions, with
        # their offsets at x₀, the point of least norm on S.
        projector === nothing && (projector = _independentProjector(q))
        x₀ = _ontoEqualities!(_zerosLike(_prototype(q), T, q.n, 1),
                              projector, true)
        soft = _groupsOnDirections(
            q, projector, x₀, any(!iszero, _equalityOffsets(projector)))
        bare = _withCouplingsOf(q; b = q.b,
                                D = _shiftedDiagonal(q, nothing),
                                lowRank = isempty(soft) ? nothing : soft)
        hard = LowRank[group for group in q.lowRank if group.hard]
        stiff = _stiffColumns(method, bare, normA)
    else
        bare, projector, hard = q, nothing, LowRank[]
        normA = RealT(_cgNorm(q, plan, gram))
        if split
            (q.lowRank === nothing ||
             _noneStiff(method, q, normA, _stiffScale(q, normA))) &&
                return nothing
            chunks = _productChunks(q, given, plan)
            chunks === nothing || return (; chunks, normA)
        end
        stiff = _stiffColumns(method, bare, normA,
                              gram === nothing ? nothing : gram.gram;
                              tested = split)
    end
    stiff === nothing && return nothing
    refused = _extendedType(RealT) === Float64 ?
              (; refused = true, normA, projector) : nothing
    haskey(stiff, :refused) && return refused
    (; Z, gramZ, compressed) = stiff
    Λ = compressed.Λhost
    Ztilde = multiply(Z, _onDeviceOf(Z, inv(gramZ)))
    # The rest of A as a quadratic: the compression's groups with the stiff
    # columns' cores at zero.
    kept = copy(Λ)
    kept[stiff.stiff] .= 0
    groups = LowRank[]
    for group in compressed.groups
        all(iszero, kept[group.columns]) && continue
        core = _onDeviceOf(group.U, Matrix(Diagonal(kept[group.columns])))
        push!(groups, LowRank(group.U, fill!(similar(group.β), 0), core;
                              support = group.support))
    end
    rest = _withCouplingsOf(q; D = d,
                            lowRank = isempty(groups) ? nothing : groups)
    C = applyA!(similar(Ztilde), rest, Ztilde)
    Eᵣ = _onHost(multiply(Ztilde', C))
    Eᵣ = hermitianPart(Eᵣ)
    E = Eᵣ + stiff.core
    all(isfinite, E) || return refused
    # Judged and inverted with its diagonal near one, since the stiff cores
    # may lie any number of orders apart.
    N = _columnScales(abs.(E))
    values, vectors = hermitianEigen(E ./ (N .* transpose(N)))
    level = method.coreTolerance * maximum(abs, values)
    if minimum(values) < -level
        v = reshape(eltype(Ztilde).(vectors[:, argmin(values)] ./ N), :, 1)
        negative = vec(multiply(Ztilde, _onDeviceOf(Ztilde, v)))
        negative ./= sqrt(sum(abs2, negative))
        return (; negative, stiff, normA, projector)
    end
    minimum(values) > level || return refused
    Einverse = inv(E ./ (N .* transpose(N)))
    Einverse = (Einverse + Einverse') ./ (2 .* N .* transpose(N))
    all(isfinite, Einverse) || return refused
    push!(groups, LowRank(C, _onDeviceOf(C, -Einverse)))
    # The point x_p: where the stiff offsets disagree (c ≠ 0) no point makes
    # every argument zero, but at Zᴴx + β_Z = −E⁻¹c the stiff terms add up
    # to Zρ with ρ = c − Λ_ZE⁻¹c = Z̃ᴴA_rZ̃ E⁻¹c, of the rest's size.
    τ = Einverse * stiff.c
    stiff = merge(stiff, (; βZ = stiff.βZ + τ,
                          left = reshape(Eᵣ * τ, :, 1)))
    # The equalities: q's own with their offsets, and the stiff columns,
    # beside them with theirs, so that the point of least norm on all of
    # them is x_p (`_stiffHeldSolve!`).
    append!(groups, hard)
    push!(groups, equalities ?
          Equalities(Z, _onDeviceOf(Z, eltype(Z).(stiff.βZ))) :
          Equalities(Z))
    quadratic = _withCouplingsOf(q; D = d, lowRank = groups)
    return (; stiff, Ztilde, C, E, quadratic, normA, bare, projector,
            source = q,
            restricted = _restricted(quadratic,
                                     _equalityProjector(quadratic)))
end

# X + y, y the solution of A y = R by the held system (`_stiffHeld`): y′ by
# the inner solve on its restricted quadratic (as `_heldSolve!`, whose
# certificate of that system is not asked for), or with the wall's span by
# its elimination on the held quadratic (`wall`, the setup of that
# elimination: `_spanSolve!`; `measured`, the span's coefficients of R where
# the caller has them), t from its own equation, and y = y′ + Z̃t. Returns
# the inner solve's result, with the products of the restricted quadratic's
# set-up (`countSetup`) and its direction taken to A's.
function _addHeldSolution!(X::AbstractMatrix, held::NamedTuple,
                           method::ConjugateGradient, R::AbstractMatrix,
                           workspace::Workspace; deflation, countSetup::Bool,
                           kept, wall, correction::Bool,
                           measured::Union{Nothing, AbstractMatrix}
                           )::SolveResult
    (; stiff, Ztilde, C, E, restricted) = held
    onDevice(A) = _onDeviceOf(stiff.Z, A)
    # The right-hand side of the held system, r − C E⁻¹Z̃ᴴr.
    along = _onHost(multiply(Ztilde', R))
    Rheld = copyto!(_scratch(workspace, :stiffHeldRhs, R, eltype(R),
                             size(R)...), R)
    multiply!(Rheld, C, onDevice(E \ along), -1, true)
    Y = _scratch(workspace, :stiffHeldSolution, X, eltype(X), size(X)...)
    within = _withFields(method; stiffness = Inf)
    below = _subWorkspace(workspace, :stiffHeld)
    inner = wall === nothing ?
            _solve!(within, restricted.quadratic, Y,
                    _onDirections(restricted, Rheld), below;
                    deflation = _onDirections(restricted, deflation),
                    _heldKeyword(method, restricted)..., kept) :
            _spanSolve!(Y, wall, held.quadratic, Rheld, below;
                        method = within, deflation, countSetup, correction,
                        measured = measured === nothing ?
                                   _spanMeasure(wall, R) : measured)
    _ontoEqualities!(Y, restricted.projector, false)
    t = E \ (along .- _onHost(multiply(C', Y)))
    X .+= Y
    multiply!(X, Ztilde, onDevice(t), true, true)
    direction = inner.direction
    if direction !== nothing
        # Onto the held system's directions first, where it is one of the
        # held operator's (the iteration's operator is the restricted
        # quadratic's, σ off them, and what its direction keeps there the
        # stiff columns would weigh: `_heldResult` does the same).
        p = _ontoEqualities!(reshape(copy(direction), :, 1),
                             restricted.projector, false)
        multiply!(p, Ztilde, onDevice(E \ _onHost(multiply(C', p))), -1, true)
        direction = vec(p ./ sqrt(sum(abs2, p)))
    end
    return _withFields(inner; direction,
                       products = inner.products +
                                  (countSetup ? restricted.products : 0))
end

# solve(q) (`W === nothing`) or solve(q, W) with the stiff columns held as
# equalities (`_stiffHeld`): the held system solved for y′, t from its own
# equation, y = y′ + Z̃t. solve(q) starts from x_p, where the stiff columns'
# factored arguments vanish (and q's own equalities hold, where it has
# some: the point of least norm on all of them), and solves for the
# stationarity error there, formed without the stiff terms
# (`_restRightHandSide!`), so that the stiff offsets enter no right-hand
# side. The inner solve meets no stiff column (there is none left) and
# deflates the caller's directions. With `wall`, the setup of the wall's
# span eliminated on the held quadratic (`_wallSetup`,
# src/solve/wallProducts.jl: "Stiff columns first"), the inner solve is
# that elimination's (`_spanSolve!`; for a refinement's `correction` its
# complement's part alone), with what the setup keeps of its set-up, and
# `kept` is not read.
# The span's coefficients are then read here, of q's own right-hand sides,
# since the setup's V is A-orthogonal to the stiff columns (`_stiffInSpan`):
# the caller's as they are given, and the stationary point's from the
# extended precision (the setup's `stationary`).
# A direction of negative curvature p of the held operator, the inner
# solve's taken onto the held system's directions, is one of A's as
# p − Z̃E⁻¹Cᴴp. The certificates are those of every conjugate-gradient
# solve, from the true errors of the solution in q (`_cgResult`; on the
# directions of q's own equalities, with their error, as `_heldResult`
# states them), and the products are the set-up's (C, the stationarity
# error and the restricted quadratic's, with `countSetup`), the inner
# solve's with its own certificate, and this one's; `details.stiffColumns`
# holds the number of columns held. Where E holds a direction of negative
# curvature the solve ends with it before any iteration, as the deflated
# solve does for a caller's direction (`_negativeCurvatureSolve!`): the
# solution zero (on q's own equalities, the point of least norm), whose
# residual is the right-hand side's.
#
# The columns of different groups may depend on each other, and then the
# terms of the groups cancel, at x_p or in the solution, by more than the
# working precision holds (developer notes §6, "Terms that cancel"): the
# error at x_p is then taken in twice that precision, from `given`, the
# quadratic whose solved form q is (`_errorsWhereCancelled!`), and in single
# precision the solve is made in double (`_solvedInDouble`), as it is, before
# any iteration, where single precision cannot hold the columns
# (`held.refused`).
function _stiffHeldSolve!(Xout::AbstractVecOrMat, held::NamedTuple,
                          method::ConjugateGradient, q::Quadratic{T}, W,
                          workspace::Workspace; deflation = nothing,
                          countSetup::Bool = false,
                          kept::Union{Nothing, _CGKept} = nothing,
                          wall::Union{Nothing, _WallSetup} = nothing,
                          correction::Bool = false, given::Quadratic = q
                          )::SolveResult where {T}
    if haskey(held, :negative)
        X = fill!(_asMatrix(Xout), 0)
        offsets = W === nothing
        _ontoEqualities!(X, held.projector, offsets)
        errors = _ontoEqualities!(
            _solveErrors!(_scratch(workspace, :errors, X,
                                   promote_type(T, eltype(X)), size(X)...),
                          q, X, _columns(q, W)), held.projector, false)
        residuals = _residuals(errors, X, held.normA, _columnNorms(errors))
        k = size(held.stiff.Z, 2)
        return SolveResult(Xout, :negativeCurvature,
                           Float64(_largest(residuals)), 0,
                           (countSetup ? k : 0) + size(X, 2), held.negative,
                           nothing, 0.0, nothing,
                           _equalityError(X, held.projector, offsets), 0,
                           (; stiffColumns = k))
    end
    (; normA, projector) = held
    Wmatrix = _columns(q, W)
    X = fill!(_asMatrix(Xout), 0)
    offsets = W === nothing
    rhs = offsets ? _stationaryRightHandSide!(
              _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q) :
          Wmatrix
    rhsNorms = offsets ? [norm(rhs)] : _columnNorms(rhs)
    _finiteRightHandSide(rhsNorms, rhs) ||
        return _nonFiniteSolve(Xout, nothing)
    inner, products = haskey(held, :refused) ? (nothing, 0) :
                      _heldInPlace!(X, held, method, q, Wmatrix, workspace;
                                    deflation, countSetup, kept, wall,
                                    correction, given)
    if inner === nothing
        # (Compiled when a solve first comes to it, as in
        # `_refineCancelled!`.)
        inDouble = Base.inferencebarrier(_solvedInDouble)
        inner = inDouble(method, given, Wmatrix,
                         wall === nothing ? nothing : _spanColumns(wall),
                         deflation)::SolveResult
        products += inner.products
        X .= eltype(X).(_asMatrix(inner.x))
    end
    direction = inner.direction === nothing ? nothing :
                _copyAs(eltype(X), inner.direction)
    projector === nothing &&
        return _cgResult(Xout, X, q, Wmatrix, normA, rhsNorms, inner.status,
                         inner.iterations, products, direction, nothing,
                         workspace, inner.details)
    # On q's own equalities: the certificates on their directions.
    _ontoEqualities!(X, projector, offsets)
    errors = _ontoEqualities!(
        _solveErrors!(_scratch(workspace, :heldErrors, X,
                               promote_type(T, eltype(X)), size(X)...),
                      q, X, Wmatrix), projector, false)
    residuals = _residuals(errors, X, normA, rhsNorms)
    finite = all(isfinite, residuals)
    status = inner.status === :converged && !finite ? :singular :
             inner.status
    return SolveResult(Xout, status,
                       finite ? Float64(_largest(residuals)) : Inf,
                       inner.iterations, products + size(X, 2), direction,
                       nothing, 0.0, nothing,
                       finite ? _equalityError(X, projector, offsets) : Inf,
                       0, inner.details)
end

# The solution of `_stiffHeldSolve!` by the columns held, into X (zeros at
# the start), in the working precision: the inner solve's result with
# `details.stiffColumns`, and the products taken. Nothing for the result
# where single precision loses the digits, at x_p or in the solution (a
# refinement's `correction` is no solution of q's and is not measured).
function _heldInPlace!(X::AbstractMatrix, held::NamedTuple,
                       method::ConjugateGradient, q::Quadratic{T}, Wmatrix,
                       workspace::Workspace; deflation, countSetup::Bool,
                       kept, wall, correction::Bool, given::Quadratic
                       )::Tuple{Union{Nothing, SolveResult}, Int} where {T}
    (; stiff, bare, projector, restricted) = held
    (; Z, gramZ, βZ) = stiff
    k = size(Z, 2)
    products = countSetup ? k : 0
    single = !correction && _extendedType(real(eltype(X))) === Float64
    offsets = Wmatrix === nothing
    linear = offsets ? _linearColumn(q) : Wmatrix
    cancellation()::Real =
        _largestRatio(_cancellation(q, X, linear, offsets))
    R, measured = Wmatrix, nothing
    if offsets
        projector === nothing ?
            multiply!(X, Z, _onDeviceOf(Z, reshape(-solveLU(gramZ, βZ), :,
                                                   1))) :
            _ontoEqualities!(X, restricted.projector, true)
        ratio = cancellation()
        cancelled = ratio > _CANCELLED
        single && cancelled && return nothing, products
        R = _scratch(workspace, :shiftedRhs, X, promote_type(T, eltype(X)),
                     size(X)...)
        cancelled ?
            Base.inferencebarrier(_errorsWhereCancelled!)(R, X, held, given,
                                                          ratio) :
            _restRightHandSide!(R, bare, X, stiff, workspace)
        products += 1
        wall === nothing || (measured = _asMatrix(wall.stationary))
    end
    inner = _addHeldSolution!(X, held, method, R, workspace; deflation,
                              countSetup, kept, wall, correction, measured)
    products += inner.products
    single && inner.status === :converged && cancellation() > _CANCELLED &&
        return nothing, products
    return _withFields(inner; details = merge(inner.details,
                                              (; stiffColumns = k))), products
end
