# The checks through a composition with a border (developer notes §6, "The
# border"): the count below a shift, the definite checks, and the inverse
# iteration and the bracket they share.

# The count of A's eigenvalues below σ through the composition, each chunk's
# structure built from `systemsOf(c)` in a workspace of its own under
# `workspace`; through the whole quadratic's systems, made here, where the
# composition cannot be trusted at σ.
function _composedCount(border::_Border, quadratics, plan::BlockPlan, method,
                        scales::NamedTuple, σ::Real, systemsOf,
                        workspace::Workspace, q::Quadratic)::_Count
    systems = [_ShiftedSystems(systemsOf(c), method,
                               _subWorkspace(workspace, (:chunk, c)))
               for c in eachindex(plan.chunks)]
    return _countBelow(
        _Shifts(q, method, Ref{Any}(nothing),
                (; plan, quadratics, scales, systems, border), scales.dMax,
                _subWorkspace(workspace, :whole), workspace, Ref(0)), σ)
end

# InertiaCount and DirectEigen with a border: the counts composed at each
# shift (`_borderedShift`), and where a shift cannot be composed, the whole
# quadratic's at that shift (its systems made at the first such shift, with
# the same scales). InertiaCount counts at its two shifts as for the whole
# quadratic. DirectEigen bisects on the composed counts from a bracket of
# the whole quadratic (`_borderBracket`), as the whole path does, and finds
# the eigenvector by inverse iteration through the composition
# (`_composedInverseIteration`). `kept`, a chunked setup of q's, gives the
# chunks' quadratics, the scales, the border and the chunks' systems to
# start from, as for the chunks without a border.
function _borderedCheck(method::Union{DirectEigen, InertiaCount},
                        q::Quadratic{T}, plan::BlockPlan, rng::AbstractRNG,
                        workspace::Workspace,
                        kept::Union{Nothing, _ChunkedSetup}
                        )::EigenResult where {T}
    RealT = real(T)
    shifts = _borderedShifts(q, plan, method, workspace, kept)
    scales = shifts.chunked.scales
    below(σ)::_Count = _countBelow(shifts, σ)
    if method isa InertiaCount
        if iszero(scales.dMax)               # A = 0: every eigenvalue is zero
            return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                               _shiftsError(shifts), _shiftsRank(shifts),
                               (zero(RealT), zero(RealT)))
        end
        counts, status, bracket, negativeCount =
            _inertiaVerdict(below, _countShifts(method, scales.dMax))
        return EigenResult(nothing, nothing, NaN, status, counts, 0,
                           negativeCount, _shiftsError(shifts),
                           _shiftsRank(shifts), bracket, (;),
                           shifts.reformations[])
    end
    tolerance = RealT(method.tolerance)
    countAtZero = Ref{Union{Nothing, _Count}}(nothing)
    counted(σ)::_Count = !iszero(σ) ? below(σ) :
                         countAtZero[] !== nothing ? countAtZero[] :
                         (countAtZero[] = below(σ))
    resolution(x...)::Real = tolerance * max(maximum(abs, x), scales.dMax)
    lo, hi = _borderBracket(q, scales)
    step = max(tolerance * scales.dMax, floatmin(RealT))
    lo = _widen(lo, -step, σ -> !_noneBelow(counted(σ)))
    hi = _widen(hi, step, σ -> !_someBelow(counted(σ)))
    # The bisection accelerated as where every count refactors
    # (`_acceleratedBisection`, by its search, `_acceleratedSearch`): every
    # composed count refactors every chunk, and its solve of the current
    # vector gives the next, and the next shift, its Rayleigh quotient;
    # once that settles, two counts around it close the bracket. A shift
    # that cannot be composed takes the whole quadratic's count, without a
    # solve: the search bisects on. A count that is not certified moves
    # neither end, and the search bisects the parts of the bracket beside
    # such shifts (`_nextShift`; developer notes §6, "Certified counts").
    function structureAt(σ)::Tuple
        shift = _composition(shifts, σ)
        shift === nothing &&
            return _tallied(shifts, _countBelow(_wholeSystems(shifts), σ)),
                   nothing
        return _tallied(shifts, shift.count), _composedSolver(shifts, shift)
    end
    w = _randomBlock(rng, _prototype(q), T, q.n, 1)
    w ./= norm(w)
    lo, hi, bisections, w, settled =
        _acceleratedSearch(RealT, structureAt, counted, resolution, lo, hi,
                           w, method.maxBisections)
    status = settled ? :converged : :maxIterations
    λ = (lo + hi) / 2
    negativeCount = _negativeCount(counted(zero(RealT)), lo)
    # With equalities, the eigenvector is a direction of S and its residual
    # is taken there, as on the whole path (`_inverseIteration`).
    projector = _equalityProjector(q)
    w, residual, products = _composedInverseIteration(
        shifts, λ, lo, hi, rng; start = w, projector)
    details = projector === nothing ? (;) :
              (; equalityError = _equalityError(reshape(w, :, 1), projector,
                                                false))
    return EigenResult(λ, w, residual, status, bisections, products,
                       negativeCount, _shiftsError(shifts),
                       _shiftsRank(shifts), (lo, hi), details,
                       shifts.reformations[])
end

# q's structure at the shifts of a method's counts through a plan with a
# border (`_Shifts`): the chunks' quadratics, the scales, the border and the
# chunks' systems, made here in workspaces of their own under `workspace`,
# or from `kept`, a chunked setup of q's; the whole quadratic's systems are
# not made before a shift asks for them (`_wholeSystems`).
function _borderedShifts(q::Quadratic, plan::BlockPlan, method,
                         workspace::Workspace,
                         kept::Union{Nothing, _ChunkedSetup} = nothing
                         )::_Shifts
    quadratics, scales = _chunkParts(q, plan, kept)
    border = kept === nothing || kept.border === nothing ?
             _borderParts(q, plan, method, scales, quadratics) : kept.border
    workspaces = [_subWorkspace(workspace, (:borderChunk, c))
                  for c in eachindex(plan.chunks)]
    systems = _inRuns(plan) do c
        kept === nothing ?
            _ShiftedSystems(quadratics[c], method, workspaces[c],
                            blockPlan(quadratics[c]; path = :whole); scales) :
            _ShiftedSystems(kept.setups[c].systems, method, workspaces[c])
    end
    return _Shifts(q, method, Ref{Any}(nothing),
                   (; plan, quadratics, scales, systems, border),
                   scales.dMax, _subWorkspace(workspace, :borderWhole),
                   _subWorkspace(workspace, :border), Ref(0))
end

# Inverse iteration with the shift σ just below the bracket, through the
# composition at σ (`_composition`, `_composedSolver`), on the ladder of
# shifts of `_inverseIteration` (`_ladderIteration`), from `start` (the
# bisection's last vector); where the composition cannot be trusted at a
# shift, the whole quadratic's iteration takes over (`_wholeSystems`), from
# the same start. With equalities (`projector`, that of q's, in the
# border): the iterate on S's directions, where the composed solves leave
# it to rounding, and the residual projected onto them, as
# `_inverseIteration` has them.
function _composedInverseIteration(shifts::_Shifts, λ, lo, hi, rng;
                                   start::AbstractMatrix,
                                   projector = _equalityProjector(
                                       shifts.quadratic)
                                   )::Tuple{AbstractVector, Float64, Int}
    q, scales = shifts.quadratic, shifts.chunked.scales
    function solverAt(σ)::Union{Nothing, Function}
        shift = _composition(shifts, σ)
        return shift === nothing ? nothing : _composedSolver(shifts, shift)
    end
    return _ladderIteration(
        q, shifts.method, scales.dMax, scales.normA, λ, lo, hi, start,
        projector; solverAt, product = w -> applyA(q, w),
        otherwise = () -> _inverseIteration(_wholeSystems(shifts), λ, lo, hi,
                                            rng; start, projector))
end

# A bracket of λ_min of the whole quadratic from its structure: below, the
# Gershgorin bound of D + Ξ less the factored part's bound
# ‖U|C|Uᴴ‖ ≤ ‖A‖ − ‖D + Ξ‖ of the scales, which is not needed where every
# core is positive semidefinite (Weyl); above, the smallest diagonal entry of
# A, the Rayleigh quotient of a coordinate vector. With equalities the lower
# end stands for A on S's directions, and the upper is a first guess, a
# coordinate vector being no direction of S: the caller moves each end by
# certified counts before it bisects (`_widen`), which makes them ends.
function _borderBracket(q::Quadratic{T},
                        scales::NamedTuple)::Tuple{Real, Real} where {T}
    RealT = real(T)
    lower, _ = _pointwiseBounds(q)
    semidefinite = all(group -> minimum(hermitianEigenvalues(
                                    Array(group.C))) >= 0, q.lowRank)
    pointwise = q.D === nothing && q.couplings === nothing ? zero(RealT) :
                _pointwiseNorm(q)
    lo = semidefinite ? RealT(lower) :
         RealT(lower) - (scales.normA - pointwise)
    diagonal = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) :
               copy(real.(q.D.diag))
    for group in q.lowRank
        part = vec(sum(real.(multiply(group.U, _onDeviceOf(group.U,
                                                           Array(group.C))) .*
                             conj.(group.U)); dims = 2))
        for (rowsGroup, rowsX) in _sharedRuns(q.layout, group.support,
                                              _allBlocks(q.layout))
            view(diagonal, rowsX) .+= view(part, rowsGroup)
        end
    end
    return lo, RealT(minimum(diagonal))
end
