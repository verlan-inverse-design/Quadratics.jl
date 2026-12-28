# =============================================================================
# The wall's span eliminated
# =============================================================================

# The direct methods with the near-null space of A named by a caller (the
# keyword `wall` of solve and definiteCheck; developer notes §6, "The wall's
# span eliminated"; the plan's W17). With Z an orthonormal basis of its
# columns and Π = I − ZZᴴ, the structured path runs on A held to the span's
# complement, Zᴴx = 0: the saddle-point system
#
#     [ A − μ   Z ] [ x ]   [ R ]
#     [ Zᴴ      0 ] [ η ] = [ 0 ],          x = B_μ⁺ΠR,
#
# of the quadratic with Z's columns as equalities (`_wallQuadratic`; §6,
# "Equalities"), whose block B = ΠAΠ on Z's complement keeps A's spectrum
# but the wall's, and whose count is that of B, the eigenvalues of A on the
# complement of the stored Z. With X_W = B⁺ΠW for W = AZ and Ṽ = Z − X_W,
# AṼ = ZS lies in the span, S = ṼᴴAṼ its K × K Schur complement, and
#
#     A⁻¹ = B⁺ + ṼS⁻¹Ṽᴴ = B⁺ + VΘ⁻¹Vᴴ,        V = ṼQ, S = QΘQᴴ:
#
# a solve is x = X_R + VΘ⁻¹VᴴR with X_R = B⁺ΠR, the complement's part from
# the held quadratic's structure and the span's from S, which is formed and
# diagonalized in the extended precision (`_extendedType`, `_wallInverse`).
# A count below μ is #neg(B − μ) + #neg(S(μ)) (Haynsworth), S's inertia
# certified with the error of the solve it takes (`_wallCount`).
#
# A quadratic held to equalities of its own, Fᴴx + φ = 0, takes the span on
# S: the columns are projected onto S's directions first, the held
# quadratic carries [F Z], B is A on the directions of S that Z's columns
# are orthogonal to, and everything above is read there, with P_F Z for Z
# and the projector onto [F Z]'s complement for Π (developer notes §6, "The
# span on S").

# The arithmetic of the span's part, the type in which the Schur complement
# S̃, the corrected Ṽ and the residual that refines them are formed from A's
# products on the host: twice the working precision (`_extendedType`)
# wherever A's products can be had in it, and the working precision itself
# beside rule parts, which is all that a rule's products give (Sean's
# decision of 2026-12-21 on its measurement: developer notes §6, "The
# span's part in the working precision"). A span carries it, as the
# element type of its basis.
(_spanArithmetic(q::Quadratic{T})::Type) where {T} =
    q.rules === nothing ? _extendedType(T) : T

# The span of `wall`'s columns (n × K, on q's device): its orthonormal basis
# and what the direct methods read of it (`_WallSpan`), with a copy of the
# columns as given. The bound on ‖A‖ is the one q's own setup takes by the
# path of `plan`, q's: on a block plan from the chunks' factored norms and
# the border's (`_chunkScales`, at most twice normBound(q)), which spares
# the Gram matrix of all of q's columns. `projector` is that of q's own
# equalities (nothing without any), which a caller that holds it passes.
# Without `gram`, ZᴴAZ is left out (K × 0): a check's search starts from
# it, and the solves by products read nothing of it. `normA` gives the
# bound in the plan's place (the iterative methods', `_cgNorm`), and then
# no plan is read. With `held`, the structure of the stiff columns that q
# holds for another quadratic (`_stiffHeld`), the extended precision reads
# the columns too (`_stiffInSpan`).
#
# What the extended precision reads of A it reads from `given`, the
# quadratic whose solved form q is (or the one that holds its stiff
# columns): the solved form's columns, on their bases, are right to ε of
# their terms, which is λ_min's own size at a wall, and the span's part has
# to be right to more (developer notes §6, "The span of the given
# quadratic"). Beside rule parts, in the working precision, it reads q,
# whose groups have summed what cancels in them already.
function _wallSpan(q::Quadratic{T}, wall::AbstractMatrix,
                   plan::Union{Nothing, BlockPlan},
                   projector = _equalityProjector(q); given::Quadratic = q,
                   gram::Bool = true,
                   normA::Union{Nothing, Real} = nothing,
                   held::Union{Nothing, NamedTuple} = nothing
                   )::_WallSpan where {T}
    RealT = real(T)
    Z = _wallBasis(q, wall, projector)
    ΠW = _ontoEqualities!(_offSpan!(applyA!(similar(Z), q, Z), Z), projector,
                          false)
    source = q.rules === nothing ? given : q
    host = _realification(adapt(Array, source))
    normA = RealT(normA !== nothing ? normA :
                  _isChunked(plan) ? last(_chunkQuadratics(q, plan)).normA :
                                     normBound(q))
    TE = _spanArithmetic(q)
    own = LowRank[adapt(Array, group) for group in _equalityGroups(q)]
    basis, complement = _spanOnHost(host, own, Array(Z), TE)
    ZAZ = gram ? _spanGram(host, basis) : basis[1:0, 1:0]
    stiff = held === nothing ? nothing : _stiffInSpan(host, held.stiff, TE)
    origin = held === nothing ? _spanOrigin(host, own, TE) : nothing
    return _WallSpan(Z, ΠW, basis, ZAZ, normA, host, source !== q, complement,
                     projector, origin, copy(wall), stiff)
end

# A held to the span's complement: q with Z's columns as equalities on
# every block, Zᴴx = 0 (`Equalities`): a group after q's, and beside
# couplings the pointwise structure with its closure (`_withGroupClosure`),
# q's own holding one for each of q's groups; or, where q is held to an
# equality group on every block already, more columns of that group (a
# quadratic keeps one group of a kind per support), which leaves q's
# structures as they are. The direct methods hold it as they hold any
# equalities (developer notes §6, "Equalities"): the columns enter the
# bordered systems as they are stored, never reduced, with a zero in the
# core's place, so that the systems are the saddle-point systems of A on
# the complement of the stored Z (on S, with q's own equalities) and their
# counts B's.
#
# Its stationary point solves [A Z; Zᴴ 0][x; η] = [R; 0] for R the
# right-hand side of solve(q): the complement's part of solve(q) itself,
# with the flux of the span's columns at it, η = Zᴴ(R − Ax), an unknown of
# the system beside the fluxes of q's own groups, so that a term of R far
# above the others along the span (an objective's column with a large
# offset, u·cβ, for a span not orthogonal to u) is never formed (developer
# notes §6, "A stiff direction beside the span").
(_wallQuadratic(q::Quadratic{T},
                span::_WallSpan)::Quadratic{T}) where {T} =
    _heldToSpan(q, span.Z)

# q held to the complement of the span of Z's columns (n × K, on q's
# device), as `_wallQuadratic` above: also the quadratic that the check on
# the wall's complement holds (`WallComplement`, src/wallComplement.jl).
function _heldToSpan(q::Quadratic{T}, Z::AbstractMatrix)::Quadratic{T} where {T}
    K = size(Z, 2)
    blocks = collect(1:blockCount(q))
    groups = something(q.lowRank, LowRank{T}[])
    every = findfirst(group -> group.support == blocks && group.hard, groups)
    pointwise = q.pointwise
    held = if every === nothing
        pointwise === nothing ||
            (pointwise = _withGroupClosure(pointwise, q.layout, blocks, Z))
        [groups; Equalities(Z; support = blocks)]
    else
        g = groups[every]
        r = size(g.U, 2)
        merged = _groupLike(T, g, hcat(g.U, Z),
                            vcat(g.β, fill!(similar(g.β, K), 0)),
                            fill!(similar(g.C, r + K, r + K), 0), blocks)
        [i == every ? merged : groups[i] for i in eachindex(groups)]
    end
    return Quadratic{T}(q, q.c, q.b, q.D, held, q.couplings, q.offsets,
                        q.rules; pointwise)
end

# The direct solves' setup with the span of `wall`'s columns eliminated
# (`_WallSetup`): the setup of the held quadratic (by the path of `plan`,
# q's: a block plan of its own, `_wallPlan`), the span's part of A⁻¹
# (`_wallInverse`), and the count of negative eigenvalues and the status
# from the counts at 0 and ±window as the plain setup takes them
# (`_solveStatus`). `projector`: that of q's own equalities, from a caller
# that holds it; `given`: the quadratic whose solved form q is (`_wallSpan`).
function _wallSetup(method::DirectSolve, q::Quadratic{T},
                    wall::AbstractMatrix, workspace::Workspace,
                    plan::BlockPlan;
                    projector = _equalityProjector(q),
                    given::Quadratic = q)::_WallSetup where {T}
    RealT = real(T)
    span = _wallSpan(q, wall, plan, projector; given)
    quadratic = _wallQuadratic(q, span)
    inner = _directSetup(_withoutStatusCounts(method), quadratic,
                         _subWorkspace(workspace, :wallInner),
                         _wallPlan(quadratic, plan))
    V, θ, stationary = _wallInverse(inner, quadratic, span,
                                    _subWorkspace(workspace, :wallSolve))
    shifts = _wallShifts(inner, quadratic, method,
                         _subWorkspace(workspace, :wallShifts))
    window = RealT(method.singularTolerance) * shifts.dMax
    countAt(σ)::_Count = _wallCount(shifts, span, σ)
    atZero = countAt(zero(RealT))
    negativeCount, status =
        method.statusCounts ? _solveStatus(atZero, countAt, window) :
                              (_certainValue(atZero), :converged)
    return _WallSetup(inner, quadratic, span, V, θ, stationary, shifts,
                      negativeCount, status)
end

# The span's part of A⁻¹ = B⁺ + VΘ⁻¹Vᴴ, from the held quadratic's setup
# `inner`: V (n × K, on the device) and Θ's diagonal θ, in the working
# precision. X_W = B⁺ΠW is solved by the held quadratic's structure and
# corrected from its residual r = P⊥A(Z − P⊥X_W), taken in the extended
# precision (`_wallSchur`, `_wallRefined`): one step of refinement, which
# leaves the coupling of the span to its complement, r, at the square of the
# solve's error, and where that is not enough, as beside stiff directions,
# further ones, combined so that they leave the least of it. The corrected X_W
# stays in the extended precision, the sum of the solve and its corrections,
# and Ṽ = Z − P⊥X_W is formed from it there: rounded into the working
# precision first, X_W would leave Ṽ with that rounding wherever the two
# cancel, as on the blocks of a quadratic that the wall does not reach, and
# VᴴG would read a column there as a part along the wall, divided by Θ
# (developer notes §10, "With the wall's span"). S = ṼᴴAṼ and its
# eigendecomposition S = QΘQᴴ are formed in the extended precision too, and
# V = ṼQ. Each column of V then meets A's part on the span alone, VᴴAV = Θ,
# so that the wall's eigenvalues keep their own precision whatever basis of
# the span the caller named, and nothing is solved with S in the working
# precision. Where the held quadratic's bordered system is singular, or its
# solves are not finite: θ not a number, which the solves read as a singular A
# (`_spanValues`). Returns V, θ and the span's coefficients at solve(q)
# (`_stationaryMeasure`), taken from V before it is rounded.
function _wallInverse(inner, quadratic::Quadratic{T}, span::_WallSpan,
                      workspace::Workspace)::Tuple where {T}
    RealT = real(T)
    (; Z, ΠW) = span
    K = size(Z, 2)
    singular()::Tuple = (Z, fill(RealT(NaN), K), zeros(T, K))
    XW = similar(ΠW, _setupEltype(inner, ΠW), size(ΠW))
    function solve(rhs::AbstractMatrix, again::Bool = false
                   )::Union{Nothing, AbstractMatrix}
        X = rhs === ΠW ? XW : similar(XW)
        try
            _setupSolve!(X, inner, quadratic, rhs, false, workspace; again)
        catch err
            err isa SingularException || rethrow()
            return nothing
        end
        return all(isfinite, _columnNorms(X)) ? X : nothing
    end
    solve(ΠW) === nothing && return singular()
    # Corrected until ‖r‖‖Ṽ‖ is ε of S̃'s least eigenvalue in magnitude, or
    # as far as the extended precision goes. Ṽ is off by B⁺r: V's measures of
    # right-hand sides are off by rᴴX_R, which VΘ⁻¹ takes into the solution,
    # and S̃ by rᴴB⁺r. (A Ṽ that is far off, along a stiff direction, has a
    # large S̃, and ‖r‖ passes against its eigenvalues alone: with Ṽ's norm
    # beside it, which bounds B⁺r there, what passes has S̃ right too.)
    settled(schur::NamedTuple)::Bool =
        schur.ρ² * sum(abs2, schur.V) <=
        (eps(RealT) * minimum(abs, schur.λ))^2
    schur = _wallRefined(span, solve, XW, _wallSchur(span, XW, zero(RealT)),
                         zero(RealT), settled)
    schur === nothing && return singular()
    return _wallDiagonalized(span, schur, eltype(XW))
end

# The span's part of A⁻¹ from the parts of `_wallSchur` at μ = 0, in the
# element type TX on the span's device: S̃ = QΘQᴴ in the extended precision,
# V = ṼQ, Θ's diagonal and the span's coefficients at solve(q)
# (`_stationaryMeasure`, taken from V before it is rounded).
function _wallDiagonalized(span::_WallSpan, schur::NamedTuple,
                           ::Type{TX})::Tuple where {TX}
    RealT = real(eltype(span.Z))
    (; S, V) = schur
    θ, VQ, stationary = _extended(RealT) do
        values, vectors = hermitianEigen(JuliaBackend(), S)
        VQ = V * vectors
        values, VQ, _stationaryMeasure(span, VQ)
    end
    return _onDeviceOf(span.Z, TX.(VQ)), RealT.(θ), TX.(stationary)
end

# The span's coefficients at solve(q), what V (n × K, in the extended
# precision on the host) reads of its right-hand side R = b − Σ_g U_gC_gβ_g
# (`_stationaryRightHandSide!`), all of it from the quadratic as given and
# in V's type. An objective's column with a large offset, (uᴴx + β)² with
# ‖u‖|β| far above the rest of the right-hand side, is a term that the
# wall's vectors are orthogonal to: formed in the working precision it rounds
# at ε‖u‖|β| in every measure VᴴR, which Θ⁻¹ then multiplies, where the
# bordered systems of the plain solve never form it (developer notes §6,
# "A stiff direction beside the span"). With equalities of q's own that
# have offsets, S is the translate of its directions by x₀, its point of
# least norm, and the coefficients are Vᴴ(R − Ax₀) (`origin`; developer
# notes §6, "The span on S"). Beside stiff columns that are held they are
# V's measure of the stationarity error where the columns' arguments vanish
# (`_stiffInSpan`).
function _stationaryMeasure(span::_WallSpan, VQ::Matrix)::Vector
    span.stiff === nothing || return VQ' * span.stiff.errors
    host = span.host
    TE = eltype(VQ)
    R = _explicitLinear!(zeros(TE, size(VQ, 1)), host)
    for group in something(host.lowRank, ())
        _addFactorProduct!(R, host.layout, group,
                           TE.(Array(group.C)) * TE.(Array(group.β)), -1)
    end
    span.origin === nothing || (R .-= span.origin)
    return VQ' * R
end

# What _directSolve! reads of a setup with the span
# (src/solve/direct/solve.jl):
# A's bound, the held quadratic's factorizations' backward error and core
# rank (the span's columns among them), and the solve x = X_R + VΘ⁻¹VᴴR, X_R
# from the held quadratic, which leaves it in range(Π) to rounding, and
# projected onto it. For solve(q) (`offsets`; `rhs` its explicit linear
# part, b + Σₜ Dₜoₜ) VᴴR is what the setup keeps, taken in the extended
# precision (`_stationaryMeasure`). (The span's coefficients are read from
# R, not from the system's multipliers η = Zᴴ(R − AX_R), the residual that
# the computed X_R leaves along the span: those carry X_R's error, which Θ⁻¹
# would divide, into the solution: at the reproducer's slot, forward errors
# of 4 × 10⁻¹⁴ against 10⁻¹⁵ at the same backward error; developer notes §6.)
_setupNormA(setup::_WallSetup)::Real = setup.span.normA
_setupFactorizationError(setup::_WallSetup)::Float64 =
    _setupFactorizationError(setup.inner)
_setupCoreRank(setup::_WallSetup)::Int = _setupCoreRank(setup.inner)
_isResolved(setup::_WallSetup)::Bool = _isResolved(setup.inner)
_setupReformations(setup::_WallSetup)::Int =
    _setupReformations(setup.inner) +
    (setup.shifts === nothing ? 0 : setup.shifts.reformations[])
_setupInexact(setup::_WallSetup)::Bool = _setupInexact(setup.inner)
_setupEltype(setup::_WallSetup, E::AbstractArray)::Type =
    promote_type(_setupEltype(setup.inner, E), eltype(setup.span.Z))
function _setupSolve!(X::AbstractMatrix, setup::_WallSetup, q::Quadratic,
                      rhs::AbstractMatrix, offsets::Bool,
                      workspace::Workspace;
                      again::Bool = false)::AbstractMatrix
    (; inner, quadratic, span, V) = setup
    θ = _spanValues(setup)
    XR = _setupSolve!(_scratch(workspace, :wallRhsSolve, X, eltype(X),
                               size(X)...), inner, quadratic, rhs, offsets,
                      workspace; again)
    _offSpan!(XR, span.Z)
    c = offsets ? _asMatrix(setup.stationary) : _spanMeasure(setup, rhs)
    X .= XR .+ multiply(V, _onDeviceOf(X, c ./ θ))
    return X
end

# A refinement's correction through a setup with the span, for the errors
# E = R − AX of its solutions: the complement's part, B⁺ΠE, alone. In the
# working precision E's part along the span is θ times the solution's
# error there, under the rounding of E's own products, about ε‖A‖‖x‖:
# divided by θ that rounding is εκ(A) of the solution, along the wall,
# where the solve's coefficients, read from its right-hand side, are right
# to ε of themselves. The span's term would undo what the elimination
# gains, and the residual, which hardly sees the wall, would accept it
# (developer notes §6, "Refinement leaves the span alone").
function _setupCorrection!(Δ::AbstractMatrix, setup::_WallSetup, q::Quadratic,
                           E::AbstractMatrix,
                           workspace::Workspace)::AbstractMatrix
    _setupSolve!(Δ, setup.inner, setup.quadratic, E, false, workspace)
    return _offSpan!(Δ, setup.span.Z)
end

# What a Lagrangian's evaluation slot reads of a setup with the span that
# its solve made (src/qcqp/evalSlots.jl): the method of the held
# quadratic's setup (the solve's, its status counts aside); the backward
# error of its factorization of the pointwise part at 0; whether a later
# call names the setup's span (`_sameSpan`: the same columns, bit for bit,
# and for a setup without a span no columns); and what a direct definite
# check with that span starts from (`_WallStart`): the span and the held
# quadratic's structure at the shifts for the check's method, from its
# setup where the two compress alike (`_wallShifts`), else nothing. Its
# solve of a caller's columns goes through `_splitSolve!` (below, "The span
# in a slot's solve of given columns").
_setupMethod(setup::_WallSetup)::SolveMethod = _setupMethod(setup.inner)
_setupZeroShiftError(setup::_WallSetup)::Float64 =
    _setupZeroShiftError(setup.inner)
_sameSpan(setup::_WallSetup, wall)::Bool =
    wall !== nothing && size(setup.span.columns) == size(wall) &&
    isequal(setup.span.columns, wall)
_sameSpan(setup::Union{_DirectSetup, _ChunkedSetup}, wall)::Bool =
    wall === nothing
# The columns that a setup's span was named with, or nothing: the span
# that the operations given the setup of a slot's solve take by default
# (`SolveSetup`, src/qcqp/evalSlots.jl).
_setupSpan(setup::_WallSetup)::AbstractMatrix = setup.span.columns
_setupSpan(::Union{Nothing, _DirectSetup, _ChunkedSetup})::Nothing = nothing
function _setupCheckStart(setup::_WallSetup, method, workspace::Workspace
                          )::Union{Nothing, _WallStart}
    inner = setup.inner
    shared = inner isa _ChunkedSetup ?
             all(chunk -> _sharesCompression(chunk.systems, method),
                 inner.setups) :
             _sharesCompression(inner.systems, method)
    shared || return nothing
    return _WallStart(setup.span,
                      _wallShifts(inner, setup.quadratic, method,
                                  _subWorkspace(workspace, :wallShifts)))
end

# =============================================================================
# The counts and the check
# =============================================================================

# A direct definite check with the span eliminated: DirectEigen searches on
# the counts of `_wallCount` from the span's Rayleigh–Ritz value, and its
# vector is Ṽu, u S̃(λ)'s eigenvector of its eigenvalue nearest zero, the
# eigenvector of A where S(λ)u = 0 (`_wallSchur`), or the complement's
# iterate where λ's vector lies outside the span (`_wallVector`);
# InertiaCount counts at its two shifts. `plan` is q's: the held quadratic
# takes a plan of its own by its path (`_wallPlan`). `rng` draws the start of
# the complement's iterate (DirectEigen). `given`: the quadratic whose solved
# form q is (`_wallSpan`).
function _wallCheck(method::Union{DirectEigen, InertiaCount},
                    q::Quadratic, wall::AbstractMatrix, rng::AbstractRNG,
                    workspace::Workspace, plan::Union{Nothing, BlockPlan};
                    given::Quadratic = q)::EigenResult
    plan = _planOf(q, plan)
    span = _wallSpan(q, wall, plan; given)
    quadratic = _wallQuadratic(q, span)
    shifts = _wallShifts(nothing, quadratic, method,
                         _subWorkspace(workspace, :wallShifts),
                         _wallPlan(quadratic, plan))
    return _wallCheck(method, q, _WallStart(span, shifts), rng)
end

# The check from a span and the held quadratic's structure at the shifts
# (`_WallStart`): those made above, or a kept setup's (`_setupCheckStart`),
# whose results are those of the check made afresh, bit for bit.
#
# DirectEigen's search is bisection's on the certified counts, accelerated
# as the plain check's is (`_acceleratedBisection`; developer notes §6, "The
# walled check's search"). Every count gives a Rayleigh quotient ρ that
# bounds λ_min above (`_WallProbe`): below B's spectrum that of its vector
# Ṽu, and otherwise that of an iterate of inverse iteration on B, which
# finds an eigenvector outside the span. The least of them is the next
# shift while it lies inside the bracket; where ρ has settled, within the
# resolution of its count's shift, counts close on it from both sides, and
# likewise on a shift whose count is undecided where no quotient is a shift
# to take. The search starts at the span's Rayleigh–Ritz value and takes 0
# next where the bracket holds it: the sign of λ_min, as bisection takes it
# first, and where A is definite a shift below B's spectrum. The
# certificate is bisection's: a certified count of none at the bracket's
# lower end and of at least one at its upper end, the bracket closing on
# the shifts whose counts are undecided (`_nextShift`), no nearer than
# those counts reach. `iterations` is the number of counts taken.
function _wallCheck(method::Union{DirectEigen, InertiaCount},
                    q::Quadratic{T}, start::_WallStart,
                    rng::AbstractRNG)::EigenResult where {T}
    RealT = real(T)
    (; span, shifts) = start
    if method isa InertiaCount
        taken, status, ends, negativeCount =
            _inertiaVerdict(σ -> _wallCount(shifts, span, σ),
                            _countShifts(method, shifts.dMax))
        return EigenResult(nothing, nothing, NaN, status, taken, 0,
                           negativeCount, _wallError(shifts),
                           _wallRank(shifts), ends, (;),
                           shifts.reformations[])
    end
    tolerance = RealT(method.tolerance)
    resolution(x...)::Real = tolerance * max(maximum(abs, x), shifts.dMax)
    # The bracket, with no end until a count sets it; the counts, kept by
    # shift, and the reaches of the undecided ones; and the least quotient
    # (`_wallCount`'s probe).
    bracket = _CountBracket{RealT}(RealT(-Inf), RealT(Inf), RealT[])
    probe = _WallProbe{RealT}(nothing, zero(RealT),
                              _complementStart(q, span, rng), 0)
    counted = Dict{RealT, _Count}()
    reaches = Dict{RealT, RealT}()
    best = Ref(RealT(Inf))
    taken = Ref(0)
    decided(count::_Count)::Bool = _noneBelow(count) || _someBelow(count)
    function take!(σ)::_Count
        count = counted[σ] = _wallCount(shifts, span, σ, probe)
        taken[] += 1
        _record!(bracket, σ, count)
        decided(count) || (reaches[σ] = probe.reach)
        # The least quotient above the bracket's lower end (one at or
        # below it has served: rounding can put a quotient below λ_min).
        best[] > bracket.lo || (best[] = RealT(Inf))
        ρ = probe.quotient
        ρ !== nothing && bracket.lo < ρ < best[] && (best[] = ρ)
        return count
    end
    # Resolved to the tolerance. Where counts are undecided, each part of
    # the bracket beside their shifts is (`_nextShift`), to what the counts
    # themselves resolve where that is wider: the extent of the undecided
    # shifts, no count between them decided, and twice the reach of the
    # one beside the part.
    resolved(lo, hi)::Bool =
        hi - lo <= max(resolution(lo, hi),
                       maximum(bracket.uncertain; init = RealT(-Inf)) -
                       minimum(bracket.uncertain; init = RealT(Inf))) +
                   2 * max(get(reaches, lo, zero(RealT)),
                           get(reaches, hi, zero(RealT)))
    # Whether ρ can be the next shift: inside the bracket, below every
    # shift whose count was undecided.
    usable(ρ)::Bool =
        bracket.lo < ρ < minimum(bracket.uncertain; init = bracket.hi)
    # Counts outward from x on each side until one is decided, the steps
    # doubling: with none below x and some above it, the bracket is
    # resolved. The first step is 0.45 of the resolution, or twice the
    # reach of the last count (at x, or beside it) where that is longer:
    # nearer than its reach a count is undecided by its own bound, and a
    # side whose end lies within that step is closed already.
    function close!(x)::Nothing
        δ, reach = RealT(0.45) * resolution(x), 2 * probe.reach
        for direction in (-1, 1)
            offset = direction * max(δ, reach)
            while bracket.lo < x + offset < bracket.hi &&
                  taken[] < method.maxBisections
                decided(take!(x + offset)) && break
                offset *= 2
            end
        end
        return nothing
    end
    # The count at σ, a quotient where `quotient`, and what follows from
    # it. With none below a quotient, which bounds λ_min above, λ_min lies
    # within rounding of it, and the counts close on it; they close on the
    # count's own quotient ρ where it has settled, within 0.45 of the
    # resolution of σ; and on σ where its count is the first undecided and
    # no quotient is a shift to take. A settled quotient with eigenvalues
    # below it was another eigenvalue's, of A or of B: the complement's
    # iterate, which holds that eigenvalue's vector and would keep it,
    # starts again.
    function step!(σ, quotient::Bool)::Nothing
        count = take!(σ)
        quotient && _noneBelow(count) && return close!(σ)
        ρ = probe.quotient
        if ρ !== nothing && abs(ρ - σ) <= RealT(0.45) * resolution(ρ)
            close!(ρ)
            bracket.hi < ρ && (probe.iterate = _complementStart(q, span, rng))
            return nothing
        end
        # (The bracket's first undecided shift: beside others, bisection
        # of the parts beside them closes on what the counts leave.)
        (decided(count) || usable(best[]) || bracket.uncertain != [σ]) ||
            close!(σ)
        return nothing
    end
    # From the least eigenvalue of ZᴴAZ, which bounds λ_min above
    # (Rayleigh–Ritz). Then the ends that no count has set yet: upward
    # from it, the steps doubling; downward 0 first where the bracket holds
    # it, and −‖A‖'s bound, where a count certifies none, doubling likewise.
    top = RealT(minimum(hermitianEigenvalues(JuliaBackend(), T.(span.ZAZ))))
    step = max(tolerance * shifts.dMax, floatmin(RealT))
    far = max(span.normA, step)
    step!(top, true)
    isfinite(bracket.hi) ||
        _widen(top + step, step, σ -> !_someBelow(take!(σ)))
    if !isfinite(bracket.lo)
        bracket.hi > 0 && step!(zero(RealT), false)
        isfinite(bracket.lo) ||
            _widen(-far, -far, σ -> !_noneBelow(take!(σ)))
    end
    # The least quotient is the next shift while the quotients' steps at
    # least halve, as a converging iteration's do, and the bisection point
    # otherwise: beside an eigenvalue of B just above it, a pole of S,
    # Newton's steps double. (`last`: the last quotient's shift and its
    # step's length, NaN and ∞ after a bisection point.)
    last = Ref((RealT(NaN), RealT(Inf)))
    while taken[] < method.maxBisections
        point = _nextShift(bracket, resolved)
        point === nothing && break
        ρ, (from, reach) = best[], last[]
        if usable(ρ) && !(abs(ρ - from) > reach / 2)
            last[] = (ρ, isnan(from) ? RealT(Inf) : abs(ρ - from))
            step!(ρ, true)
        else
            last[] = (RealT(NaN), RealT(Inf))
            step!(point, false)
        end
    end
    lo, hi = bracket.lo, bracket.hi
    status = _nextShift(bracket, resolved) === nothing ? :converged :
                                                       :maxIterations
    λ = (lo + hi) / 2
    # With a certified count of none at lo ≥ 0 no eigenvalue is negative;
    # otherwise the count at 0, which the search has taken where it began
    # above 0.
    atZero = lo >= 0 ? nothing :
             get(() -> _wallCount(shifts, span, zero(RealT)), counted,
                 zero(RealT))
    negativeCount = atZero === nothing ? 0 : _negativeCount(atZero, lo)
    w, residual, products = _wallVector(shifts, span, q, λ, probe)
    # (With equalities of q's own, their error at the vector, as the plain
    # check reports it.)
    details = span.equalities === nothing ? (;) :
              (; equalityError = _equalityError(reshape(w, :, 1),
                                                span.equalities, false))
    return EigenResult(λ, w, residual, status, taken[], products,
                       negativeCount, _wallError(shifts), _wallRank(shifts),
                       (lo, hi), details, shifts.reformations[])
end

# The number of A's eigenvalues below μ (`_Count`). With δ the direct
# methods' resolution at μ (`_wallOffset`), the held quadratic's structure
# at ν = μ + δ gives the count of B's below ν and Y = B⁺ΠW there
# (`_wallShifted`), and S(μ) comes from Y (`_wallSchur`):
# S = S̃ − rᴴ(B − μ)⁺r. Where none of B's lies below ν, B − μ ⪰ δ and
# S ⪯ S̃ ⪯ S + (‖r‖²/δ)I; where the counts at μ ± δ agree, no eigenvalue of
# B lies within δ of μ and |S − S̃| ⪯ ‖r‖²/δ: S's inertia is certified
# outside those intervals, with the extended precision's own rounding.
# Otherwise the count is bounded by interlacing, B's count below μ and K
# more. The held quadratic's counts are B's as they stand, those of A on
# the complement of the stored Z (developer notes §6, "Equalities"), which
# is the subspace `_wallSchur` projects onto.
#
# ‖r‖ is first order in Y's error, the working precision's solve of columns
# as long as the span is far from invariant (a span turned from the wall,
# or with a column that the wall does not need): where ‖r‖²/δ leaves an
# eigenvalue of S̃ undecided, Y is corrected, any correction keeping the
# identity above (`_wallRefined`; developer notes §6, "The wall's span
# eliminated" and "A stiff direction beside the span"), and S̃ formed
# again. `probe`, where given (`_WallProbe`), takes a Rayleigh quotient, of
# the count's vector where none of B's lies below ν and of its iterate,
# stepped, otherwise (`_complementStep!`), and the count's reach
# (`_wallReadings`).
function _wallCount(shifts::_WallShifts, span::_WallSpan, μ::Real,
                    probe::Union{Nothing, _WallProbe} = nothing)::_Count
    RealT = typeof(span.normA)
    K = size(span.Z, 2)
    probe === nothing || (probe.quotient = nothing; probe.reach = 0)
    ν = μ + _wallOffset(shifts, μ)
    above, solve = _wallShifted(shifts, ν, true)
    none = above.low == above.high == 0
    # The gap that the counts certify around μ, less its own rounding: up to
    # ν where none of B's lies below it, and otherwise down to the lower
    # count's shift as well.
    lowerShift = μ - (ν - μ)
    below = none ? above : first(_wallShifted(shifts, lowerShift, false))
    δ = (ν - μ) * (1 - 4 * eps(RealT))
    Y₀ = solve(span.ΠW)
    Y₀ === nothing &&
        return _boundedCount(above.value, below.low, above.high + K)
    (probe === nothing || none) ||
        (probe.quotient = _complementStep!(probe, solve, RealT(ν)))
    schur = _wallSchur(span, Y₀, μ)
    (none || (above.low == above.high == below.low == below.high && δ > 0)) ||
        return _boundedCount(above.value + count(<(0), schur.λ), below.low,
                             above.high + K)
    function counted(schur::NamedTuple)::_Count
        (; λ, ρ², allowance) = schur
        negative = count(<(0), λ)
        none && return _Count(negative, count(<(-allowance), λ),
                              count(<(ρ² / δ + allowance), λ))
        e = ρ² / δ + allowance
        b = above.value
        return _Count(b + negative, b + count(<(-e), λ), b + count(<(e), λ))
    end
    settled(schur::NamedTuple)::Bool =
        (c = counted(schur); c.low == c.high) ||
        schur.ρ² / δ <= schur.allowance
    settled(schur) ||
        (schur = something(_wallRefined(span, solve, Y₀, schur, μ, settled),
                           schur))
    probe === nothing && return counted(schur)
    quotient, probe.reach = _wallReadings(schur, RealT(μ), RealT(δ))
    none && (probe.quotient = quotient)
    return counted(schur)
end

# What a search reads of a count's parts at μ (`_wallSchur`), beside the
# count: a quotient and a reach.
#
# The quotient is the Rayleigh quotient of A at Ṽu, u S̃'s eigenvector of
# its least eigenvalue θ: μ + θ/‖Ṽu‖², S̃ being Ṽᴴ(A − μ)Ṽ. It bounds λ_min
# above whatever Ṽ, and is Newton's step for the least eigenvalue of S(μ),
# S′ = −VᴴV. Below B's spectrum that eigenvalue is concave and falling in
# μ, its root λ_min: the quotient of a shift above λ_min lies between the
# two, so that the quotients fall to λ_min monotonically, at second order.
# With eigenvalues of B below the shift it may be the root of another
# eigenvalue of A, and the counts take none (`_wallCount`).
#
# The reach is how near μ the count decides an eigenvalue: S̃'s eigenvalue
# nearest zero is undecided within e = ‖r‖²/δ + the allowance, and moves
# with μ at the rate ‖Ṽu‖² of its own eigenvector, so that a count nearer
# than e/‖Ṽu‖² to an eigenvalue of A leaves it undecided. The allowance is
# a bound for all of S̃, on the scale ‖Ṽ‖_F²: beside a pole of S, where
# another direction of Ṽ grows without bound, it says nothing of this
# eigenvalue, and the reach is zero wherever ‖Ṽ‖_F² exceeds
# `_WALL_REACH_SCALE`·K‖Ṽu‖².
function _wallReadings(schur::NamedTuple, μ::RealT,
                       δ::RealT)::Tuple{RealT, RealT} where {RealT<:Real}
    return _extended(RealT) do
        values, vectors = hermitianEigen(JuliaBackend(), schur.S)
        rate(k) = sum(abs2, schur.V * view(vectors, :, k))
        nearest = rate(argmin(abs.(values)))
        scale = _WALL_REACH_SCALE * length(values) * nearest
        bound = schur.ρ² / δ + schur.allowance
        RealT(μ + values[1] / rate(1)),
        sum(abs2, schur.V) <= scale ? _upperBound(RealT, bound / nearest) :
                                      zero(RealT)
    end
end

# How far ‖Ṽ‖_F² may exceed K times the rate ‖Ṽu‖² of S̃'s eigenvalue
# nearest zero for a count's reach to stand (`_wallReadings`): 1 for a span
# that is the wall's own, a few where its columns hold other directions.
const _WALL_REACH_SCALE = 4

# One step of inverse iteration on B at ν for the probe's iterate w, a unit
# column off the span: y = (B − ν)⁺Πw from the held quadratic's solve,
# normalized, replaces it, and the step returns its Rayleigh quotient,
# ν + Re(yᴴw)/‖y‖², read from the solve as `_acceleratedBisection` reads
# its own (y lies in the complement, so the quotient is B's). None of B's
# eigenvalues lies below λ_min: where λ_min's vector lies outside the span,
# B holds its eigenvalue, S̃ says nothing of it, and these quotients are
# what a search's shifts can follow. Nothing where the probe holds no
# iterate or the solve fails.
function _complementStep!(probe::_WallProbe{RealT}, solve,
                          ν::RealT)::Union{Nothing, RealT} where {RealT}
    w = probe.iterate
    w === nothing && return nothing
    y = solve(w)
    quotient = _unitStep!(y, w, ν)
    quotient === nothing && return nothing
    probe.iterate = y
    probe.steps += 1
    return quotient
end

# The start of the complement's iterate: a random unit column off the span
# (on S's directions, with equalities of q's own), on q's device; nothing
# where the span leaves no complement.
function _complementStart(q::Quadratic{T}, span::_WallSpan,
                          rng::AbstractRNG
                          )::Union{Nothing, AbstractMatrix} where {T}
    size(span.complement.gram, 1) < q.n || return nothing
    w = _offSpan!(_ontoEqualities!(_randomBlock(rng, _prototype(q), T, q.n,
                                                1), span.equalities, false),
                  span.Z)
    return w ./ norm(w)
end

# The offset δ of a count's shift ν = μ + δ: the direct methods' resolution
# at μ, ε·max(|μ|, d_max), the least distance at which their counts tell
# two shifts apart. The bound ‖r‖²/δ of `_wallCount` holds ‖r‖ ≈ δ‖Y‖ for
# the offset itself, and the solve's own error squared over δ: it is least
# where δ is the solve's residual per unit of Y, which is this resolution
# (developer notes §6, "The wall's span eliminated").
function _wallOffset(shifts::_WallShifts, μ::Real)::Real
    RealT = typeof(shifts.dMax)
    return max(eps(RealT) * max(abs(RealT(μ)), shifts.dMax), floatmin(RealT))
end

# A count with bounds, its value moved into them.
_boundedCount(value::Integer, low::Integer, high::Integer)::_Count =
    _Count(clamp(value, low, high), low, high)

# S̃ = Ṽᴴ(A − μ)Ṽ in the extended precision on the host, Ṽ = Z − P⊥Y with
# P⊥ = I − ZG⁻¹Zᴴ, G = ZᴴZ, the projector onto the complement of the stored
# Z (`span.complement`): with V = Z − B_μ⁺P⊥(A − μ)Z, for which (A − μ)V
# lies in range(Z), S(μ) = Vᴴ(A − μ)V, and Ṽ − V lies in range(P⊥), so that
# S(μ) = S̃ − rᴴB_μ⁺r with r = P⊥(A − μ)Ṽ: second order in Y's error. On S
# (q held to equalities F of its own) the same with P_F Z for Z
# (`span.basis`) and P⊥ the projector onto the complement of [F Z], the
# directions of S that Z's columns are orthogonal to: Ṽ lies on S's
# directions, and (A − μ)V in range([F Z]). Beside stiff columns that are
# held (`span.stiff`; by products, at μ = 0) Ṽ is lifted off them, to be
# A-orthogonal to them as well: S̃ is then the Schur complement of A itself
# (`_stiffInSpan`). From another `basis`, a Ṽ that rounds before have
# corrected, Ṽ is that less P⊥Y. Returns S̃'s eigenvalues, ‖r‖²_F, an
# allowance for the extended precision's rounding, S̃, Ṽ and r.
function _wallSchur(span::_WallSpan, Y::AbstractMatrix, μ::Real,
                    basis::Matrix = span.basis)::NamedTuple
    (; Z, complement, stiff) = span
    TE = eltype(basis)
    return _extended(real(eltype(Z))) do
        V = basis .- _ontoEqualities!(TE.(Array(Y)), complement, false)
        stiff === nothing || (V .-= stiff.Ztilde * (stiff.lift * V))
        return _wallParts(span, V, μ)
    end
end

# The parts of `_wallSchur` at Ṽ, in the extended precision.
function _wallParts(span::_WallSpan, V::Matrix{TE},
                    μ::Real)::NamedTuple where {TE}
    (; host, normA, byTerms, complement) = span
    RE = real(TE)
    AV = applyA!(zeros(TE, size(V)...), host, V) .- RE(μ) .* V
    St = V' * AV
    St = (St .+ St') ./ 2
    r = _ontoEqualities!(copy(AV), complement, false)
    n, held = size(V, 1), size(complement.gram, 1)
    unit = 8 * (n + held + 10) * eps(RE)
    ν² = sum(abs2, V)
    allowance = unit * abs(RE(μ)) * ν² +
                (byTerms ? _termsRounding(host, V, unit) :
                           unit * RE(normA) * ν²)
    return (; λ = hermitianEigenvalues(JuliaBackend(), St),
            ρ² = sum(abs2, r), allowance, S = St, V, r)
end

# The parts of `_wallSchur` for Y corrected from its residual
# r = P⊥(A − μ)Ṽ, Y₀ = B_ν⁺ΠW being `solve`'s first solution (in the
# working precision, on the device) and `schur` its parts. A round solves for
# the residual through the structure and takes that step, in the extended
# precision, which squares the solve's error where the structure resolves r.
# It does not where r lies along A's stiff directions: a solve leaves ε‖A‖
# of its solution there, more than r asks for, and r's parts off them are
# lost where r is rounded into the working precision. So the rounds after
# the first solve with the columns' forces taken off (`again`,
# `_borderedSolve!`), and unless a step settles it they are generalized
# conjugate residuals: of the steps so far the combination that leaves the
# least residual, column by column (`_leastResidual!`), which takes a stiff
# direction out of r once a step has reached it, so that the next solve sees
# the rest. Where the solve's step does not halve ‖r‖, r itself is a second
# one: the solve may miss a direction altogether, in the first round along
# the stiff columns, and in any where the bordered system has lost the sum
# of two cores of opposite signs. Each round ends with the residual taken
# afresh, so that nothing stays of what a larger Ṽ before it rounded. Ends
# once `settled(parts)` holds, where a round gains nothing, or where one does
# not halve ‖r‖ within the extended precision's rounding (the allowance of
# S̃'s, over ‖Ṽ‖; above it ‖r‖ may stay while the rounds find the stiff
# directions). Within it a round is kept whatever it gained: ‖r‖ is then what
# A rounds along the stiff directions, and shows nothing of the rest of r,
# which fields meet and which the round's solve has taken down by ε. Returns
# the last parts, or nothing where the first solve fails (the held
# quadratic's system singular at ν).
function _wallRefined(span::_WallSpan, solve, Y₀::AbstractMatrix,
                      schur::NamedTuple, μ::Real,
                      settled)::Union{Nothing, NamedTuple}
    RealT = real(eltype(span.Z))
    steps = NamedTuple[]
    for round in 1:_WALL_ROUNDS
        ΔY = solve(_onDeviceOf(Y₀, eltype(Y₀).(schur.r)), round > 1)
        ΔY === nothing && return round == 1 ? nothing : schur
        plain = round == 1 ? _wallSchur(span, _spanSum(span, Y₀, ΔY), μ) :
                             _wallSchur(span, ΔY, μ, schur.V)
        settled(plain) && return plain
        least = _leastResidual!(steps, schur, plain, RealT)
        4 * sum(abs2, least.r) > schur.ρ² &&
            (least = _leastResidual!(steps, least,
                                     _wallSchur(span, least.r, μ, least.V),
                                     RealT))
        next = _extended(() -> _wallParts(span, least.V, μ), RealT)
        within = next.ρ² * sum(abs2, next.V) <= next.allowance^2
        next.ρ² < schur.ρ² || within || return schur
        halved = 4 * next.ρ² <= schur.ρ²
        schur = next
        (settled(schur) || within && !halved) && return schur
    end
    return schur
end

# The most rounds of `_wallRefined`, which took at most 12 beside up to 40
# stiff columns (developer notes §6, "The span's columns corrected").
const _WALL_ROUNDS = 20

# Ṽ and its residual r at the combination of the `steps` so far and the one
# from `schur` to `plain` that leaves the least residual in each column: the
# new step made orthogonal to the others in the residuals that they take
# away, scaled to unit norm there and joined to them, and every one's share
# of r taken out (of the older ones' what a residual taken afresh has of
# them again). A column whose step the others hold already, to the rounding
# of the working type T, gets none.
function _leastResidual!(steps::Vector{NamedTuple}, schur::NamedTuple,
                         plain::NamedTuple, ::Type{T})::NamedTuple where {T}
    function without(V::Matrix, r::Matrix)::NamedTuple
        for step in steps
            share = sum(conj.(step.r) .* r; dims = 1)
            V, r = V .- step.V .* share, r .- step.r .* share
        end
        return (; V, r)
    end
    lengths(r::Matrix)::Matrix = sqrt.(sum(abs2, r; dims = 1))
    held = eps(T)
    return _extended(T) do
        taken = schur.r .- plain.r
        step = without(schur.V .- plain.V, taken)
        scale = map(lengths(step.r), lengths(taken)) do rest, whole
            rest > held * whole ? inv(rest) : zero(rest)
        end
        push!(steps, map(part -> part .* scale, step))
        return without(schur.V, schur.r)
    end
end

# The eigenvector of λ (on q's device, of unit norm), its residual
# ‖Aw − λw‖/‖A‖ and the products with A that the residuals took: Ṽu, u
# S̃(λ)'s eigenvector of its eigenvalue nearest zero (`_wallSchur`), from Z
# alone where the held quadratic's system does not solve at λ; or, where
# the search stepped the complement's iterate and it leaves the smaller
# residual, that iterate after one more step at λ (`_complementStep!`): the
# eigenvector where it lies outside the span, which Ṽ does not reach
# (decoupled from the span, Ṽ is Z). On S, the vector on its directions and
# the residual projected onto them, as the plain check's are.
function _wallVector(shifts::_WallShifts, span::_WallSpan, q::Quadratic,
                     λ::RealT, probe::_WallProbe{RealT}
                     )::Tuple{AbstractVector, Float64, Int} where {RealT}
    (; Z, normA, equalities) = span
    ν = λ + _wallOffset(shifts, λ)
    solve = last(_wallShifted(shifts, ν, true))
    Y = solve(span.ΠW)
    Y === nothing && (Y = zero(Z))
    (; S, V) = _wallSchur(span, Y, λ)
    values, vectors = hermitianEigen(JuliaBackend(), S)
    w = eltype(Z).(V * vectors[:, argmin(abs.(values))])
    w = _onDirections(_onDeviceOf(Z, w ./ norm(w)), equalities)
    residual = _eigenResidual(q, w, λ, normA, equalities)
    (probe.steps > 0 && _complementStep!(probe, solve, ν) !== nothing) ||
        return w, residual, 1
    y = _onDirections(vec(probe.iterate), equalities)
    other = _eigenResidual(q, y, λ, normA, equalities)
    return other < residual ? (y, other, 2) : (w, residual, 2)
end

# =============================================================================
# The span in a slot's solve of given columns
# =============================================================================
#
# With A⁻¹ = B⁺ + VΘ⁻¹Vᴴ, the solve of columns C through a setup with the
# span, which a Lagrangian's evaluation slot makes for a caller's right-hand
# sides (`solve!(Z, L, k, G)`: the Hessian's columns, developer notes §10,
# "With the wall's span"), splits along the complement and the span:
#
#     A⁻¹C = B⁺(ΠC) + VΘ⁻¹(VᴴC).
#
# The first term is the split solve of the held quadratic's setup (its
# bordered system, which the wall does not condition, the span's columns
# adding nothing to it: their core's reciprocal is zero), and the second
# the columns measured along V and weighted by Θ⁻¹: the part that grows as
# λ_min⁻¹ at the wall, from the eigenvalues that resolve it.

# Θ's diagonal for a solve: SingularException where an entry is zero, or
# not a number (the held quadratic's bordered system singular,
# `_wallInverse`).
function _spanValues(setup::_WallSetup)::Vector
    θ = setup.θ
    all(x -> isfinite(x) && !iszero(x), θ) || throw(SingularException(0))
    return θ
end

# VᴴC for columns C (n × N), on the host: what the span reads of them.
_spanMeasure(setup::_WallSetup, C::AbstractMatrix)::Matrix =
    Array(multiply(setup.V', C))

# A⁻¹C into X through a setup with the span, for a Lagrangian's slot
# (`_splitSolve!`, src/solve/hessian.jl): the split solve of the held
# quadratic's setup for ΠC, projected, and VΘ⁻¹VᴴC; for a refinement's
# `correction`, C the errors of solutions, the first alone
# (`_setupCorrection!`). C is lost when `overwrite`. Throws
# SingularException where the span's part or the held quadratic's bordered
# system is singular.
function _splitSolve!(X::AbstractMatrix, setup::_WallSetup, q::Quadratic,
                      C::AbstractMatrix, workspace::Workspace;
                      overwrite::Bool = false,
                      correction::Bool = false)::AbstractMatrix
    (; inner, quadratic, span, V) = setup
    y = _spanMeasure(setup, C) ./ _spanValues(setup)
    ΠC = overwrite ? C :
         copyto!(_scratch(workspace, (:wallSplit, :rhs), C, eltype(C),
                          size(C)...), C)
    _offSpan!(ΠC, span.Z)
    _splitSolve!(X, inner, quadratic, ΠC, workspace; overwrite = true)
    _offSpan!(X, span.Z)
    correction || (X .+= multiply(V, _onDeviceOf(X, y)))
    return X
end

# =============================================================================
# The held quadratic at the shifts
# =============================================================================

# The held quadratic's structure for the counts: from a solve's setup of it
# (`inner`), the systems of a later call at the same quadratic, which share
# what does not depend on the shift
# (`_ShiftedSystems(systems, method, workspace)`), or made for a check by
# `plan`'s path. In their own workspaces, so that the setup's solves keep
# theirs.
function _wallShifts(inner, quadratic::Quadratic{T}, method,
                     workspace::Workspace,
                     plan::Union{Nothing, BlockPlan} = nothing
                     )::_WallShifts where {T}
    RealT = real(T)
    if inner isa _DirectSetup
        systems = _ShiftedSystems(inner.systems, method,
                                  _subWorkspace(workspace, :whole))
        return _WallShifts(quadratic, method, Ref{Any}(systems), nothing,
                           RealT(systems.dMax), workspace, Ref(0))
    elseif inner isa _ChunkedSetup
        (; plan, quadratics, scales, border) = inner
        # (The chunks' workspaces made before the tasks, which would share
        # the dictionary that makes them.)
        workspaces = [_subWorkspace(workspace, (:chunk, c))
                      for c in eachindex(plan.chunks)]
        systems = _inRuns(plan) do c
            _ShiftedSystems(inner.setups[c].systems, method, workspaces[c])
        end
        return _WallShifts(quadratic, method, Ref{Any}(nothing),
                           (; plan, quadratics, scales, systems, border),
                           RealT(scales.dMax), workspace, Ref(0))
    end
    plan = something(plan, blockPlan(quadratic; path = :whole))
    if !_isChunked(plan)
        systems = _ShiftedSystems(quadratic, method,
                                  _subWorkspace(workspace, :whole), plan)
        return _WallShifts(quadratic, method, Ref{Any}(systems), nothing,
                           RealT(systems.dMax), workspace, Ref(0))
    end
    quadratics, scales = _chunkQuadratics(quadratic, plan)
    border = _borderParts(quadratic, plan, method, scales, quadratics)
    workspaces = [_subWorkspace(workspace, (:chunk, c))
                  for c in eachindex(plan.chunks)]
    systems = _inRuns(plan) do c
        _ShiftedSystems(quadratics[c], method, workspaces[c],
                        blockPlan(quadratics[c]; path = :whole); scales)
    end
    return _WallShifts(quadratic, method, Ref{Any}(nothing),
                       (; plan, quadratics, scales, systems, border),
                       RealT(scales.dMax), workspace, Ref(0))
end

# The held quadratic's structure at ν: B's count below ν and, with
# `solves`, the solve X = (B − ν)⁺Πrhs of its saddle-point system as a
# function of rhs (X, or nothing where the system is singular), which a
# caller may call for more than one, a refinement's residual after the first
# solution, and with `again` for a solve with the columns' forces taken off
# rhs (`_borderedSolve!`); without `solves`, nothing in its place. From the
# whole quadratic's bordered system, or the block plan's composition at ν
# (`_borderedShift`), and where a shift cannot be composed, the whole
# quadratic's (its systems made at the first such shift).
function _wallShifted(shifts::_WallShifts, ν::Real,
                      solves::Bool)::Tuple{_Count, Union{Nothing, Function}}
    (; quadratic, method, chunked) = shifts
    # (Each count's bordered matrices formed again, tallied for the
    # result.)
    tallied(c::_Count)::_Count = (shifts.reformations[] += c.reformed; c)
    if chunked !== nothing
        (; plan, quadratics, scales, systems, border) = chunked
        borderWorkspace = _subWorkspace(shifts.workspace, :border)
        shift = _borderedShift(border, quadratics, plan, method, scales, ν,
                               c -> systems[c], borderWorkspace)
        if shift !== nothing
            tallied(shift.count)
            solves || return shift.count, nothing
            function composed(rhs::AbstractMatrix, again::Bool = false
                              )::Union{Nothing, AbstractMatrix}
                X = similar(rhs, promote_type(eltype(quadratic), eltype(rhs)),
                            size(rhs))
                try
                    _composedSolve!(X, shift, border, quadratics, plan,
                                    quadratic, rhs, false,
                                    [s.workspace for s in systems],
                                    borderWorkspace; again)
                catch err
                    err isa SingularException || rethrow()
                    return nothing
                end
                return X
            end
            return shift.count, composed
        end
        shifts.whole[] === nothing && (shifts.whole[] = _ShiftedSystems(
            quadratic, method, _subWorkspace(shifts.workspace, :whole),
            blockPlan(quadratic; path = :whole); scales))
    end
    systems = shifts.whole[]
    solves || return tallied(_countBelow(systems, ν)), nothing
    factor, compressed, σᵦ = _shifted(systems, ν)
    system = _solvingSystem(systems, factor, compressed, σᵦ, ν)
    function whole(rhs::AbstractMatrix, again::Bool = false
                   )::Union{Nothing, AbstractMatrix}
        X = similar(rhs, _shiftedEltype(factor, compressed, rhs), size(rhs))
        try
            _shiftedSolve!(X, factor, compressed, system, quadratic, rhs,
                           false, systems.workspace; again)
        catch err
            err isa SingularException || rethrow()
            return nothing
        end
        return X
    end
    return tallied(_inertiaCount(compressed, system)), whole
end

# What a check with the span reports of the held quadratic's structure: the
# largest backward error of its factorizations and its core rank (the
# span's columns among them).
function _wallError(shifts::_WallShifts)::Float64
    whole = shifts.whole[]
    error = whole === nothing ? 0.0 : whole.factorizationError[]
    shifts.chunked === nothing && return error
    return max(error, maximum(s -> s.factorizationError[],
                              shifts.chunked.systems; init = 0.0))
end
function _wallRank(shifts::_WallShifts)::Int
    whole = shifts.whole[]
    shifts.chunked === nothing && return max(whole.coreRank[], 0)
    (; plan, quadratics, systems, border) = shifts.chunked
    return sum(c -> _realDimension(plan.chunks[c], quadratics[c]) *
                    max(systems[c].coreRank[], 0),
               eachindex(systems); init = 0) +
           length(border.compressed.Λhost)
end

# =============================================================================
# The span eliminated by products
# =============================================================================
#
# Conjugate gradients with the wall's span named (`wall`; developer notes
# §7, "The wall's span by products"): the elimination above, the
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

# =============================================================================
# Helpers
# =============================================================================

# An orthonormal basis of `wall`'s columns, on q's device
# (`_orthonormalColumns`: unit columns, then the Gram matrix's eigenvectors
# twice, the K × K work on the host through the backend); refused where the
# columns are not independent in the working precision, which is where that
# drops one: a zero or non-finite column, or a direction of the unit columns
# below `_dependenceThreshold`. With equalities of q's own (`projector`),
# of the columns' projections onto S's directions, which is where the
# quadratic is solved and checked: a column that the equalities' columns
# span, to that threshold of its length, names no direction of S and is
# refused, and the basis is projected once more, its combinations of the
# projected columns leaving S's directions by their rounding.
function _wallBasis(q::Quadratic{T}, wall::AbstractMatrix,
                    projector = nothing)::AbstractMatrix where {T}
    T <: Complex || eltype(wall) <: Real || throw(ArgumentError(
        "wall: a real quadratic's wall is real; got $(eltype(wall))"))
    columns = similar(wall, T, size(wall))
    columns .= wall
    if projector !== nothing
        given = _columnNorms(columns)
        _ontoEqualities!(columns, projector, false)
        all(_columnNorms(columns) .>
            _dependenceThreshold(real(T)) .* given) || throw(ArgumentError(
            "wall: a column lies in the span of the quadratic's equalities " *
            "(Equalities) in $(real(T)), and names no direction of S"))
    end
    Z = _orthonormalColumns(columns)
    (Z === nothing || size(Z, 2) < size(wall, 2)) && throw(ArgumentError(
        "wall: its $(size(wall, 2)) columns are not independent in " *
        "$(real(T))" * (projector === nothing ? "" :
                        " on S, the subspace of the quadratic's equalities")))
    return _ontoEqualities!(Z, projector, false)
end

# X + Δ in the span's arithmetic, on the host: a solution with its
# refinement's correction, which the working precision would round where
# the span's is the extended one. X may be in that arithmetic already (a
# solution corrected before).
function _spanSum(span::_WallSpan, X::AbstractMatrix,
                  Δ::AbstractMatrix)::Matrix
    TE = eltype(span.basis)
    return _extended(real(eltype(span.Z))) do
        TE.(Array(X)) .+ TE.(Array(Δ))
    end
end

# ZᴴAZ from q's parts on the host, for the span's columns `basis` in the
# extended precision (K × K, Hermitian): the span's Rayleigh–Ritz matrix,
# whose least eigenvalue a check's search starts from.
function _spanGram(host::Quadratic{T}, basis::Matrix)::Matrix where {T}
    return _extended(real(T)) do
        ZAZ = basis' * applyA!(zeros(eltype(basis), size(basis)...), host,
                               basis)
        (ZAZ .+ ZAZ') ./ 2
    end
end

# What the extended precision's products read of the span on the host
# (`_WallSpan`), for the stored Z (n × K) and the equality groups `own` of
# the quadratic it is eliminated on (F), as (basis, complement):
#
# - the span's columns on S's directions, P_F Z, where the working
#   precision leaves Z to its rounding (Z itself without equalities);
# - the projector onto the complement of the held quadratic's equality
#   columns [F Z] (`_wallQuadratic`), P⊥ = I − ZG⁻¹Zᴴ with G = ZᴴZ without
#   equalities of q's own: the subspace of the structure's counts, so that
#   the Schur complement and the counts are of the same B.
#
# The Gram matrices are formed and factored in the extended precision
# (`_projectorIn`).
function _spanOnHost(host::Quadratic{T}, own::AbstractVector, Z::Matrix,
                     ::Type{TE})::Tuple where {T, TE}
    span = Equalities(Z; support = collect(1:blockCount(host)))
    return _extended(real(T)) do
        complement = _projectorIn(TE, _groupsProjector(host.layout,
                                                       [own; span]))
        _ontoEqualities!(TE.(Z), _projectorOf(host.layout, own, TE), false),
        complement
    end
end

# Ax₀ for x₀ = −F(FᴴF)⁻¹φ, the point of least norm on S, in the extended
# precision, which the span's coefficients at solve(q) take
# (`_stationaryMeasure`); nothing where the equalities `own` have no offsets,
# or there are none.
function _spanOrigin(host::Quadratic{T}, own::AbstractVector, ::Type{TE}
                     )::Union{Nothing, Vector} where {T, TE}
    isempty(own) && return nothing
    return _extended(real(T)) do
        x₀ = _ontoEqualities!(zeros(TE, host.n, 1),
                              _projectorOf(host.layout, own, TE), true)
        iszero(x₀) ? nothing :
        vec(applyA!(zeros(TE, size(x₀)...), host, x₀))
    end
end

# The projector of the equality groups `own`, formed in TE; nothing without
# any.
_projectorOf(layout::BlockLayout, own::AbstractVector, ::Type{TE}
             ) where {TE} =
    isempty(own) ? nothing :
    _projectorIn(TE, _groupsProjector(layout, own))

# What the span's arithmetic TE reads of the stiff columns that are held
# beside it (`_WallSpan`'s `stiff`), on the host: Z (n × k) with the offsets
# β_Z, as `_stiffColumns` gives them (`columns`), on the directions of the
# equalities F of `host`, the quadratic A that they are columns of. With
# Z̃ = P_FZ(ZᴴP_FZ)⁻¹, y = y′ + Z̃Zᴴy splits a direction of F's off them,
# and E = Z̃ᴴAZ̃ is A along them:
#
# - `Ztilde` and `lift` = E⁻¹(AZ̃)ᴴ: V − Z̃E⁻¹(AZ̃)ᴴV, for columns V on the
#   directions that Z is orthogonal to, is A-orthogonal to Z̃, so that the
#   span's part of A⁻¹ is that of its Schur complement in A itself: what
#   the held quadratic, the Schur complement of A on the stiff columns
#   stored in the working precision, gives to ε·d_max alone;
# - `errors`: the stationarity error of solve(q) at the point
#   x_p = x₀ − Z̃β_Z, where the stiff columns' arguments vanish, whose
#   measure by the lifted V is the stationary point's coefficient on the
#   span. It is the same from any point of x₀ + range(Z̃), and from this
#   one no term of the columns' own size enters it (`_joinRepeats!`:
#   where a column is stated twice, with offsets of its own, neither
#   argument vanishes, and their sum does).
#
# Everything comes from A's stored parts, in k + 1 products. A stiff
# column enters their rounding at the size of its own coefficient, which
# is small beside the lifted V (`_termsRounding`).
function _stiffInSpan(host::Quadratic{T}, columns::NamedTuple, ::Type{TE}
                      )::NamedTuple where {T, TE}
    return _extended(real(T)) do
        along = _projectorOf(host.layout, _equalityGroups(host), TE)
        Z = TE.(Array(columns.Z))
        onS = _ontoEqualities!(copy(Z), along, false)
        G = Z' * onS
        Ztilde = Matrix(solveLU((G .+ G') ./ 2, Matrix(onS'))')
        AZ = applyA!(zeros(TE, size(Z)...), host, Ztilde)
        E = Ztilde' * AZ
        point = _ontoEqualities!(zeros(TE, host.n, 1), along, true)
        point .-= Ztilde * TE.(columns.βZ)
        errors = _pointwiseErrors!(zeros(TE, host.n, 1), host, point)
        host.b === nothing || (errors .+= host.b)
        for group in host.lowRank
            arguments = _measure(host.layout, group, point) .+ group.β
            _addFactorProduct!(errors, host.layout, group,
                               _joinRepeats!(group.C * arguments, group.U),
                               -1)
        end
        (; Ztilde, lift = solveLU((E .+ E') ./ 2, Matrix(AZ')),
         errors = vec(errors))
    end
end

# The coefficients c (r × k) of the columns of U, on the host, with those
# of a column that repeats an earlier one added to that one's: Uc is the
# same, and what cancels between equal columns does so here, exactly to
# rounding along the column, and not in each entry of the product.
function _joinRepeats!(c::AbstractMatrix, U::AbstractMatrix)::AbstractMatrix
    seen = Dict{AbstractVector, Int}()
    for j in axes(U, 2)
        i = get!(seen, view(U, :, j), j)
        i == j && continue
        view(c, i, :) .+= view(c, j, :)
        view(c, j, :) .= 0
    end
    return c
end

# An allowance for the rounding of VᴴAV, formed from q's parts on the host
# in V's type, where `unit` is that of one of its sums: the pointwise
# part's at its norm, and a factor column's at its length times its own
# coefficient in C(UᴴV), which is small where V is nearly orthogonal to
# the column, however heavy it is; with the rounding of those coefficients,
# at the terms that they are summed of, and that of UᴴV itself, which enters
# twice. `unit`·‖A‖‖V‖² is far above it beside a stiff column that V is
# taken off, and below it where columns along each other have cores that
# cancel.
function _termsRounding(q::Quadratic, V::Matrix, unit::Real)::Real
    ν = norm(V)
    bound = _pointwiseNorm(q) * ν^2
    for group in something(q.lowRank, ())
        group.hard && continue
        lengths, C = _columnNorms(group.U), Array(group.C)
        UV = _measure(q.layout, group, V)
        measured, sizes = norm.(eachrow(UV)), abs.(C)
        bound += 2ν * dot(lengths, norm.(eachrow(C * UV))) +
                 dot(measured, sizes, measured) +
                 unit * ν^2 * dot(lengths, sizes, lengths)
    end
    return unit * bound
end

# The held quadratic's plan, from q's (`plan`): the path of q's, the whole
# quadratic or blocks, with the span's equalities in the border where it is
# by blocks (`_heldPlan`, src/blockPlan.jl): the chunks are q's, whose plan
# does not know the span's group, and none holds an equality.
_wallPlan(quadratic::Quadratic, plan::BlockPlan)::BlockPlan =
    _isChunked(plan) ? _heldPlan(quadratic) :
                       blockPlan(quadratic; path = :whole)

# The wall's span for solve and definiteCheck (`wall`): nothing, or n rows
# and at most as many columns as the quadratic has directions (n, less its
# equalities), on the quadratic's device (copied there, with a warning, from
# elsewhere), as an n × K matrix; refused beside rule parts by the methods
# that do not hold it there (`_checkSpanRules`).
function _checkWall(q::Quadratic, wall, operation::String,
                    method = nothing)::Union{Nothing, AbstractMatrix}
    wall === nothing && return nothing
    size(wall, 1) == q.n || throw(DimensionMismatch(
        "wall has $(size(wall, 1)) rows; expected n = $(q.n)"))
    directions = _directionCount(q)
    1 <= size(wall, 2) <= directions || throw(DimensionMismatch(
        "wall has $(size(wall, 2)) columns; expected 1 to $directions, " *
        "the quadratic's directions"))
    _checkSpanRules(q, method, operation)
    wall = _matchDevice(_deviceArray(q), wall, operation, "wall")
    return wall isa AbstractVector ? reshape(wall, :, 1) : wall
end

# Beside rule parts the methods by products take the wall's span, its part
# in the working precision (`_spanArithmetic`), the held quadratic being
# theirs to hold (developer notes §7, "Equalities by products", beside rule
# parts); the direct methods, whose systems of rule parts hold no
# equalities, refuse it by name. `method`: nothing for a caller that names
# none.
function _checkSpanRules(q::Quadratic, method, operation::String)::Nothing
    q.rules === nothing && return nothing
    (method === nothing || _holdsEqualitiesBesideRules(method)) ||
        throw(ArgumentError(
            "$operation: $(nameof(typeof(method))) does not eliminate the " *
            "wall's span with rule parts; ConjugateGradient and " *
            "WallComplement do, by products"))
    return nothing
end
