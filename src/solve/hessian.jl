# The solves behind a Lagrangian's Hessian (developer notes §10): the
# energy split of the direct methods' bordered system, and conjugate
# gradients with Gauss quadrature bounds, with the certified node of
# those bounds. Their callers are in src/qcqp/evalSlots.jl.

# =============================================================================
# The energy split: A⁻¹ read through given columns
# =============================================================================
#
# The Hessian of a Lagrangian's dual reads A⁻¹ only through GᴴA⁻¹G for its
# columns G (developer notes §10). For a column g, the bordered system of the
# direct solve gives x = A⁻¹g (at σ = 0; with couplings in the factor basis,
# g → T⁻¹g) as x_S, from its solution (x_S, η), and x_S̄ = Wg′, with
# g′ = g_S̄ − U_S̄η and W = (D_S̄)⁻¹: the elimination read before its division
# by D. The energy of x splits along the parts of A = D + UΛUᴴ, with
# ζ = Uᴴx = Λ⁻¹η:
#
#     gᴴA⁻¹g = xᴴAx = g′ᴴWg′ + x_SᴴD_S x_S + ηᴴΛ⁻¹η,
#
# and bilinearly g_iᴴA⁻¹g_j = x_iᴴAx_j. The three terms are Gram matrices, so
# the compression is Hermitian by construction, and each is positive
# semidefinite when D and Λ are: the terms cannot cancel then. The solve's own
# form gᴴx = g_S̄ᴴWg_S̄ − (U_S̄ᴴWg_S̄)ᴴη + g_Sᴴx_S cancels instead wherever g
# lies along a dominant factored direction, losing ε times about ΛUᴴWU (for
# subset sum Σᵢsᵢ²/dᵢ, ‖s‖² over the multipliers), and stationarity puts the
# binary family's half-gradient exactly along s. In the split such a column
# leaves a small g′, whose rounding enters squared.

# The pieces of the energy split of the columns of G (n × N, in x): g′ and
# Wg′ on the device (their rows on S are not read: W is zero there), and on
# the host the columns' rows on S in the factor basis, x_S and η. With
# couplings the columns go into the factor basis first, T⁻¹G, and nothing
# comes back. g′ is formed in place of the columns in the factor basis, in
# workspace storage under `role`, or in G itself when `overwrite` (G is then
# lost, as the Lagrangian's Hessian allows), with fused multiply-adds for the
# groups of one column (`_subtractGroupProduct!`): where uη cancels g, a
# product rounded before the subtraction would leave ε|uη| in the small g′,
# which enters the energy at first order (developer notes §10). The
# measurements U_S̄ᴴWg_S̄ are (W ∘ U)ᴴg, so that no n × N array is weighted
# before the solve. Throws SingularException when the bordered system is
# singular.
function _energySplit!(setup::_DirectSetup, q::Quadratic, G::AbstractMatrix,
                       workspace::Workspace, role::Symbol;
                       overwrite::Bool = false)::NamedTuple
    (; factor, compressed, system) = setup
    (; layout, groups, Λhost) = compressed
    (; inverseDiagonal, S, B) = system
    T = _solveEltype(compressed, factor === nothing ? G :
                                 _transformEltype(factor, G))
    P = overwrite && factor === nothing && eltype(G) === T ? G :
        _scratch(workspace, (role, :split), G, T, size(G)...)
    if factor !== nothing
        _transform!(P, factor, q.pointwise, G, :inverse, workspace)
    else
        P === G || copyto!(P, G)
    end
    s, p = length(S), length(Λhost)
    # The right-hand side of the bordered system, [g_S; −U_S̄ᴴWg_S̄].
    rhs = zeros(promote_type(T, eltype(B)), s + p, size(P, 2))
    s > 0 && (rhs[1:s, :] .= Array(P[S, :]))
    for (g, group) in enumerate(groups)
        weighted = _scratch(workspace, (role, :weightedGroup, g), group.U,
                            eltype(group.U), size(group.U)...)
        weighted .= _supportRows(inverseDiagonal, layout, group.support) .*
                    group.U
        rhs[s .+ group.columns, :] .=
            .-Array(_measure(layout, (; support = group.support,
                                      U = weighted), P))
    end
    solution = s + p == 0 ? rhs : _smallSolve(system, rhs)
    XS, xS, η = rhs[1:s, :], solution[1:s, :], solution[s+1:s+p, :]
    # g′ = g − Uη, before the division by D.
    for group in groups
        _subtractGroupProduct!(P, layout, group, η[group.columns, :])
    end
    WP = _scratch(workspace, (role, :weightedSplit), P, T, size(P)...)
    WP .= inverseDiagonal .* P
    return (; XS, P, WP, xS, η)
end

# The energy of the split between columns I and J, G_IᴴA⁻¹G_J, on the host,
# in its three parts: g′_IᴴWg′_J, x_S,IᴴD_S x_S,J and η_IᴴΛ⁻¹η_J.
function _energyParts(split::NamedTuple, setup::_DirectSetup, I,
                      J)::NTuple{3, Matrix}
    (; P, WP, xS, η) = split
    dS, Λ = setup.partition.dS, setup.compressed.Λhost
    T = eltype(xS)
    part(Z, weights) = size(Z, 1) == 0 ? zeros(T, length(I), length(J)) :
                       Matrix(multiply(Z[:, I]', weights .* Z[:, J]))
    return (Array(multiply(view(P, :, I)', view(WP, :, J))), part(xS, dS),
            part(η, inv.(Λ)))
end

# A⁻¹C into Z, for columns C (n × N, in x) whose products with other columns
# gᴴA⁻¹c are wanted (hessianTimes!): the bordered system of the energy split,
# with one step of refinement of the split itself. Its two relations,
#
#     D_S x_S + U_S η = c_S,      U_S̄ᴴWg′ = Λ⁻¹η − U_Sᴴx_S,
#
# are checked with g′ as formed, and their residuals solved for with the same
# system, (δx_S, δη), so that g′ − U_S̄δη keeps no rounding along U_S̄. That
# rounding is what a column g along U would see in gᴴWg′ (as it does in the
# solve's x_S̄ = W(c − Uη)), and what it then sees is only g′'s own. Z is
# [x_S; Wg′] in the factor basis, brought back by T⁻ᴴ; Z itself is no more
# accurate than the solve's, only its products with columns are. C is lost
# when `overwrite`, as for `_energySplit!`.
function _splitSolve!(Z::AbstractMatrix, setup::_DirectSetup, q::Quadratic,
                      C::AbstractMatrix, workspace::Workspace;
                      overwrite::Bool = false)::AbstractMatrix
    (; factor, compressed, partition, system) = setup
    (; layout, groups, Λhost) = compressed
    (; inverseDiagonal, S) = system
    (; XS, P, WP, xS, η) = _energySplit!(setup, q, C, workspace, :splitSolve;
                                         overwrite)
    s, p = length(S), length(Λhost)
    if s + p > 0
        # The residuals of the two relations, [c_S − D_S x_S − U_S η;
        # Λ⁻¹η − U_Sᴴx_S − U_S̄ᴴWg′].
        residual = zeros(eltype(xS), s + p, size(C, 2))
        s > 0 && (residual[1:s, :] .= XS .- partition.dS .* xS)
        s > 0 && p > 0 && (residual[1:s, :] .-= multiply(partition.US, η))
        for group in groups
            residual[s .+ group.columns, :] .=
                view(η, group.columns, :) ./ view(Λhost, group.columns) .-
                Array(_measure(layout, group, WP))
        end
        s > 0 && p > 0 &&
            (residual[s+1:s+p, :] .-= multiply(partition.US', xS))
        correction = _smallSolve(system, residual)
        xS .+= correction[1:s, :]
        for group in groups
            _subtractGroupProduct!(P, layout, group,
                                   correction[s .+ group.columns, :])
        end
    end
    inner = factor === nothing ? Z :
            _scratch(workspace, (:splitSolve, :solution), P, eltype(P),
                     size(P)...)
    inner .= inverseDiagonal .* P
    s > 0 && (view(inner, S, :) .= _onDeviceOf(inner, xS))
    factor === nothing && return Z
    return _transform!(Z, factor, q.pointwise, inner, :inverseAdjoint,
                       workspace)
end

# =============================================================================
# The Hessian by conjugate gradients with quadrature bounds
# =============================================================================

# Conjugate gradients on A Z = G from Z = 0, column by column, with each
# column's energy gᴴA⁻¹g bracketed by Gauss quadrature (developer notes §10);
# without a node (μ = 0) this is `_cgSolve!`'s iteration. After k steps the
# Gauss rule ℓ = Σᵢ αᵢ rᵢᴴM⁻¹rᵢ is a lower bound, gᴴA⁻¹g − ℓ = ‖e_k‖²_A
# being the energy of z_k's error, and for
# 0 < μ ≤ λ_min(M⁻¹A) the Gauss–Radau rule bounds that energy above,
# ‖e_k‖²_A ≤ b_k = γ_k r_kᴴM⁻¹r_k (Meurant and Tichý 2013), with γ₀ = 1/μ and
#
#     γ_{k+1} = (γ_k − α_k)/(μ(γ_k − α_k) + δ_{k+1}),
#     δ_{k+1} = r_{k+1}ᴴM⁻¹r_{k+1} / r_kᴴM⁻¹r_k.
#
# The columns come in groups of equal size, `groups[j]` that of column j, and
# column j stops once (group size)·b_j ≤ tolerance·Σ ℓ over its group, so
# that each group's summed energy is bracketed to the relative tolerance;
# with `base`, each group's energy that a caller has from elsewhere (the
# wall's span's part, src/solve/wall.jl) is counted in that sum, so that
# the tolerance is relative to the whole. A
# column without a bound (μ = 0, or γ − α no longer positive, which rounding
# alone can make so) stops when its recurrence residual reaches
# method.tolerance relative to its right-hand side, as in solve! (or is not
# a number), and every column where rᴴM⁻¹r vanishes. With a
# bound, A ⪰ μM ≻ 0 is certified, and only a curvature pᴴAp ≤ 0 (a breakdown
# by rounding) stops the iteration as negative: the test of solve!,
# pᴴAp ≤ curvatureTolerance·‖A‖·‖p‖², would stop it wherever A's condition
# exceeds 1/curvatureTolerance, as on the stiff columns of subset sum.
#
# Only the active columns are multiplied and preconditioned (a last one
# beside a stale one). They form a block, the first a columns of the
# workspace's arrays (E, W, P and AP), and a column that stops leaves it for
# good, the block's last column taking its place (`_leaveBlock!`; developer
# notes §10). Z, the caller's array, holds each column's iterate in its own
# place. Returns the status, the iterations and products, each column's ℓ
# and b (Inf without a bound), the true residuals G − AZ in workspace storage
# (with `errors`, and not where a curvature stops the iteration,
# :negativeCurvature or :unresolvedCurvature), the number of columns active
# at each iteration, and the unit direction of a negative curvature (of the
# first such column of G) or nothing.
function _quadratureSolve!(Z::AbstractMatrix, setup::_CGSetup,
                           method::ConjugateGradient, q::Quadratic{T},
                           G::AbstractMatrix, μ::Real,
                           groups::AbstractVector{<:Integer}, tolerance::Real,
                           workspace::Workspace; errors::Bool = true,
                           base::Union{Nothing, AbstractVector} = nothing
                           )::NamedTuple where {T}
    RealT = real(T)
    μ = RealT(μ)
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
    groupSize = [count(==(g), groups) for g in groups]
    bounded = fill(μ > 0, c)
    γ = fill(μ > 0 ? inv(μ) : RealT(Inf), c)
    lower = zeros(RealT, c)
    upper = [bounded[j] ? γ[j] * ez[j] : RealT(Inf) for j in 1:c]
    # The block: column order[p] at position p ≤ a, without the columns that
    # have nothing to solve.
    order = collect(1:c)
    idle = findall(j -> !(rhsNorms[j] > 0 && ez[j] > 0), 1:c)
    upper[idle] .= 0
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
    activeColumns = Int[]
    flat = μ > 0 ? zero(RealT) : RealT(method.curvatureTolerance * setup.normA)
    while a > 0 && iterations < method.maxIterations
        iterations += 1
        push!(activeColumns, a)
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
        # With a certified node (flat = 0) the test is the sign alone, and
        # the lengths cost a reduction and a transfer for nothing.
        lengths² = iszero(flat) ? nothing : _columnNorms(Pb) .^ 2
        breakdown = iszero(flat) ? any(curvature .<= 0) :
                    any(curvature .<= flat .* lengths²)
        if breakdown
            # A negative curvature proves A indefinite, one within rounding
            # of zero proves nothing (`_curvatureStop`, as in the solves).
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
        lower[columns] .+= α .* ez[columns]
        # As the product: a rule's preconditioner may round one column
        # apart from several.
        _precondition!(view(W, :, 1:width), view(E, :, 1:width), setup, q,
                       workspace; capacity = c)
        ezNext = real.(_columnDots(Eb, Wb))
        for (p, j) in enumerate(columns)
            bounded[j] || continue
            gap = γ[j] - α[p]
            if gap > 0
                γ[j] = gap / (μ * gap + ezNext[p] / ez[j])
                upper[j] = γ[j] * ezNext[p]
            else
                bounded[j], upper[j] = false, RealT(Inf)
            end
        end
        # Each group's Gauss rule, and the positions of the columns that have
        # met their share of it.
        groupLower = base === nothing ? zeros(RealT, maximum(groups)) :
                                        RealT.(base)
        for j in 1:c
            groupLower[groups[j]] += lower[j]
        end
        residualNorms = all(bounded[columns]) ? nothing : _columnNorms(Eb)
        # A column whose rᴴM⁻¹r came to zero stops below; it is resolved
        # only where its residual is at its tolerance.
        if any(iszero, ezNext)
            norms = something(residualNorms, _columnNorms(Eb))
            unresolved |= any(p -> iszero(ezNext[p]) &&
                                   norms[p] > method.tolerance *
                                              rhsNorms[columns[p]], 1:a)
        end
        stops = Int[]
        for (p, j) in enumerate(columns)
            done = iszero(ezNext[p]) ||
                   (bounded[j] ? groupSize[j] * upper[j] <=
                                 tolerance * groupLower[groups[j]] :
                                 !(residualNorms[p] >
                                   method.tolerance * rhsNorms[j]))
            done || continue
            push!(stops, p)
            iszero(ezNext[p]) && (upper[j] = zero(RealT))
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
    if errors && !(status in (:negativeCurvature, :unresolvedCurvature))
        applyA!(E, q, Z)
        E .= G .- E
        products += c
    end
    return (; status, iterations, products, lower, upper, errors = E,
            activeColumns, direction)
end

# The quadrature's block (`_quadratureSolve!`) without the positions `stops`
# (ascending) among its first a: from the last of them down, each takes the
# column at the block's last position, with its error and direction (its own
# are no longer read; W and AP are recomputed before they are), and the block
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

# The columns of Z in the quadrature's block, in its order: a strided view
# while they are contiguous, through device indices otherwise.
_blockColumns(Z::AbstractMatrix, order::Vector{Int}, a::Integer
              )::AbstractMatrix =
    view(Z, :, _indexSet(Z, view(order, 1:a)))

# A lower bound μ on λ_min(M⁻¹A) for the preconditioner M of `setup`
# (`_cgSetup`), the node of the Gauss–Radau bounds, certified by an inertia
# count: A − μM has no negative eigenvalue. M = |D| (with ‖A‖ for zero
# entries), or with couplings T|D_T|Tᴴ from the factorization at 0, for which
# A − μM = T(D_T − μ|D_T|)Tᴴ + UCUᴴ is congruent to the compression in the
# factor basis with the diagonal D_T − μ|D_T|; so in both cases the count is
# that of the compression with the diagonal d − μm, m = |d| (‖A‖ for zeros),
# by the bordered system with the options of a direct `eigenMethod`. The
# candidate is 7/8 of an estimate of λ_min (`_preconditionedEstimate`), at
# most 3/4, so that |dᵢ − μmᵢ| ≥ |dᵢ|/4 keeps the bordered system as small as
# A's own; after a count that fails, a quarter of it, four times. Without a
# preconditioner M = I, and the bound is one on λ_min(A) itself
# (`_spectrumFloor`). 0 when no bound is found: with rule parts, with an
# iterative eigenMethod, or where A is not certified positive definite.
function _preconditionedBound(q::Quadratic{T}, setup::_CGSetup,
                              eigenMethod::EigenMethod,
                              workspace::Workspace)::real(T) where {T}
    RealT = real(T)
    (; normA, factor, Minv) = setup
    # With rule parts the preconditioner is not diagonal: no certified node.
    (q.rules !== nothing ||
     !(eigenMethod isa Union{DirectEigen, InertiaCount})) && return zero(RealT)
    work = _subWorkspace(workspace, :preconditionedBound)
    Minv === nothing && return _spectrumFloor(q, eigenMethod, work)
    compressed = factor === nothing ?
                 _compress(q, eigenMethod.coreTolerance; bracket = false) :
                 _compress(q, eigenMethod.coreTolerance, factor, normA,
                           _pointwiseNorm(q),
                           _groupsOnPairs(q, factor.pairs, work), work;
                           bracket = false)
    d = compressed.d
    m = ifelse.(iszero.(d), RealT(normA), abs.(d))
    estimate = _preconditionedEstimate(compressed, m, work)
    estimate > 0 || return zero(RealT)
    threshold = eigenMethod.smallDiagonal * compressed.dMax
    μ = min(7 * estimate / 8, RealT(3) / 4)
    for _ in 1:5
        _noneBelow(_generalizedCount(compressed, m, μ, threshold, work;
                                     pivot = eigenMethod.smallPivot)) &&
            return μ
        μ /= 4
    end
    return zero(RealT)
end

# A certified lower bound on λ_min(A), the node where conjugate gradients
# take no preconditioner (M = I; developer notes §10), by counts of A − σ
# with the options of the direct `eigenMethod`. From h, the upper end of the
# direct methods' first bracket of λ_min (`_bracket`): h/2 where a count
# certifies no eigenvalue below it; else down by sixteens to a shift so
# certified, then up twice by the root of what is left, so that the bound
# is within a factor two of the lowest shift not certified. 0 where the
# count at 0 does not certify A positive semidefinite, where h is not
# positive, and where no shift down to ε·h/2⁸ is certified. The counts
# certify every candidate; the steps set the node's tightness and the
# number of counts alone (at most a quarter of the precision's bits, and
# six).
function _spectrumFloor(q::Quadratic{T},
                        eigenMethod::Union{DirectEigen, InertiaCount},
                        workspace::Workspace)::real(T) where {T}
    RealT = real(T)
    systems = _ShiftedSystems(q, eigenMethod, workspace)
    none(σ)::Bool = _noneBelow(_countBelow(systems, σ))
    h = RealT(last(_bracket(systems)))
    (isfinite(systems.normA) && isfinite(h) && h > 0 &&
     none(zero(RealT))) || return zero(RealT)
    lo = h / 2
    none(lo) && return lo
    for step in 1:cld(precision(RealT), 4) + 2
        lo /= 16
        none(lo) && break
        step == cld(precision(RealT), 4) + 2 && return zero(RealT)
    end
    hi = 16 * lo
    for _ in 1:2
        middle = sqrt(lo * hi)
        none(middle) ? (lo = middle) : (hi = middle)
    end
    return lo
end

# An estimate of λ_min(N) for N = M^(−1/2)AM^(−1/2) = J + ŨΛŨᴴ, from the
# compression (A = D + UΛUᴴ, in the factor basis with couplings) and M's
# diagonal m: J = sign(d) and Ũ = m^(−1/2)U. In each sign class s, the
# class's coordinates orthogonal to the range of its rows Ũ_s are
# eigenvectors with eigenvalue s; on the rest N acts as
# S = diag(I, J_rest) + RΛRᴴ, with R₊ᴴR₊ = Ũ₊ᴴŨ₊ (from the eigendecomposition
# of that Gram matrix, p × p, whose null directions add eigenvalues 1 to S,
# harmless below 3/4) and the rows of the classes 0 and −1 of Ũ themselves.
# More of those than columns (p) leave a direction on which N ⪯ 0: 0.
function _preconditionedEstimate(compressed::_Compressed{RealT},
                                 m::AbstractVector,
                                 workspace::Workspace)::RealT where {RealT}
    (; layout, groups, d, Λhost) = compressed
    p = length(Λhost)
    rest = findall(d .<= 0)                      # the classes 0 and −1
    k = length(rest)
    k > p && return zero(RealT)
    p == 0 && return one(RealT)
    weights = ifelse.(d .> 0, inv.(m), zero(RealT))
    work = [_scratch(workspace, (:preconditionedGram, g), group.U,
                     eltype(group.U), size(group.U)...)
            for (g, group) in enumerate(groups)]
    for (group, scratch) in zip(groups, work)
        scratch .= _supportRows(weights, layout, group.support) .* group.U
    end
    gram = _weightedGram(compressed, work)
    values, vectors = hermitianEigen((gram + gram') / 2)
    R = sqrt.(max.(values, zero(RealT))) .* vectors'
    signs = ones(RealT, p)
    if k > 0
        R = vcat(R, _factorRows(compressed, rest) ./ sqrt.(Array(m[rest])))
        append!(signs, Array(sign.(d[rest])))
    end
    S = R * Diagonal(Λhost) * R'
    S = (S + S') / 2
    for i in eachindex(signs)
        S[i, i] += signs[i]
    end
    return min(RealT(first(hermitianEigen(S)[1])), one(RealT))
end

# The number of negative eigenvalues of the compression with the diagonal
# d − σm in place of d (A − σM, M's diagonal m), from its bordered system,
# certified where it can be (`_inertiaCount`).
function _generalizedCount(compressed::_Compressed, m::AbstractVector,
                           σ::Real, threshold::Real, workspace::Workspace;
                           pivot::Real = 0)::_Count
    (; layout, d, prototype, groups, pairs, Λ, Λhost, gram₊, normA, dMax,
       remainder) = compressed
    shifted = _Compressed(layout, d .- σ .* m, prototype, groups, pairs, Λ,
                          Λhost, gram₊, normA, dMax, remainder)
    return _inertiaCount(shifted, 0, threshold, workspace; pivot)
end
