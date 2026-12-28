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
    shifted = [_ShiftedSystems(systemsOf(c), method,
                               _subWorkspace(workspace, (:chunk, c)))
               for c in eachindex(plan.chunks)]
    shift = _borderedShift(border, quadratics, plan, method, scales, σ,
                           c -> shifted[c], workspace)
    shift === nothing || return shift.count
    whole = _ShiftedSystems(q, method, _subWorkspace(workspace, :whole),
                            blockPlan(q; path = :whole); scales)
    return _countBelow(whole, σ)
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
    borderWorkspace = _subWorkspace(workspace, :border)
    whole = Ref{Union{Nothing, _ShiftedSystems}}(nothing)
    function wholeSystems()::_ShiftedSystems
        whole[] === nothing && (whole[] = _ShiftedSystems(
            q, method, _subWorkspace(workspace, :borderWhole),
            blockPlan(q; path = :whole); scales))
        return whole[]
    end
    shiftAt(σ)::Union{Nothing, _BorderedShift} =
        _borderedShift(border, quadratics, plan, method, scales, σ,
                       c -> systems[c], borderWorkspace)
    reformations = Ref(0)      # of the counts below, as each is taken
    function below(σ)::_Count
        shift = shiftAt(σ)
        c = shift === nothing ? _countBelow(wholeSystems(), σ) : shift.count
        reformations[] += c.reformed
        return c
    end
    factorizationError()::Float64 = max(
        maximum(s -> s.factorizationError[], systems; init = 0.0),
        whole[] === nothing ? 0.0 : whole[].factorizationError[])
    coreRank()::Int = sum(c -> _realDimension(plan.chunks[c], quadratics[c]) *
                               max(systems[c].coreRank[], 0),
                          eachindex(systems); init = 0) +
                      length(border.compressed.Λhost)
    if method isa InertiaCount
        if iszero(scales.dMax)               # A = 0: every eigenvalue is zero
            return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                               factorizationError(), coreRank(),
                               (zero(RealT), zero(RealT)))
        end
        counts, status, bracket, negativeCount =
            _inertiaVerdict(below, _countShifts(method, scales.dMax))
        return EigenResult(nothing, nothing, NaN, status, counts, 0,
                           negativeCount, factorizationError(), coreRank(),
                           bracket, (;), reformations[])
    end
    tolerance = RealT(method.tolerance)
    countAtZero = Ref{Union{Nothing, _Count}}(nothing)
    counted(σ)::_Count = !iszero(σ) ? below(σ) :
                         countAtZero[] !== nothing ? countAtZero[] :
                         (countAtZero[] = below(σ))
    resolution(x...)::Real = tolerance * max(maximum(abs, x), scales.dMax)
    solveAt(rhs, shift)::AbstractMatrix =
        _composedSolve!(similar(rhs, T, size(rhs)...), shift, border,
                        quadratics, plan, q, rhs, false, workspaces,
                        borderWorkspace)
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
        shift = shiftAt(σ)
        c = shift === nothing ? _countBelow(wholeSystems(), σ) : shift.count
        reformations[] += c.reformed
        return c, shift === nothing ? nothing : rhs -> solveAt(rhs, shift)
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
        q, method, scales, λ, lo, hi, rng, shiftAt, solveAt, wholeSystems;
        start = w, projector)
    details = projector === nothing ? (;) :
              (; equalityError = _equalityError(reshape(w, :, 1), projector,
                                                false))
    return EigenResult(λ, w, residual, status, bisections, products,
                       negativeCount, factorizationError(), coreRank(),
                       (lo, hi), details, reformations[])
end

# Inverse iteration with the shift σ just below the bracket, through the
# composition at σ (`shiftAt`, `solveAt(rhs, shift)`), on the ladder of
# shifts of `_inverseIteration` (`_ladderIteration`), from `start` (the
# bisection's last vector); where the composition cannot be trusted at a
# shift, the whole quadratic's iteration takes over (`wholeSystems`), from
# the same start. With equalities (`projector`, that of q's, in the
# border): the iterate on S's directions, where the composed solves leave
# it to rounding, and the residual projected onto them, as
# `_inverseIteration` has them.
function _composedInverseIteration(q::Quadratic, method::DirectEigen,
                                   scales::NamedTuple, λ, lo, hi, rng,
                                   shiftAt, solveAt, wholeSystems;
                                   start::AbstractMatrix,
                                   projector = _equalityProjector(q)
                                   )::Tuple{AbstractVector, Float64, Int}
    function solverAt(σ)::Union{Nothing, Function}
        shift = shiftAt(σ)
        return shift === nothing ? nothing : w -> solveAt(w, shift)
    end
    return _ladderIteration(
        q, method, scales.dMax, scales.normA, λ, lo, hi, start, projector;
        solverAt, product = w -> applyA(q, w),
        otherwise = () -> _inverseIteration(wholeSystems(), λ, lo, hi, rng;
                                            start, projector))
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
