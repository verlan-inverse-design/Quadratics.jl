# The extremes of a factored part whose groups join the blocks, by
# certified counts through its block plan with a border: what
# `spectrumBounds` takes where the Gram matrix of every column would cost
# more (`_joinedFactorBounds`, src/quadratic/bounds.jl; developer notes §9,
# "The spectrum's bounds beside a border"). The counts and the solves are
# the border check's (`_borderedShifts`, src/solve/borderCheck.jl), and the
# search is `DirectEigen`'s (`_acceleratedSearch`).

# The extremes of the factored part F, a quadratic of factor groups alone,
# with zero between them, by counts through `plan`, which has a border: each
# end is a shift beyond which a certified count finds no eigenvalue of F,
# within `tolerance` times F's norm bound s of the extreme where the counts
# near it are certified (`_searchedEnd`), widened by what the compression of
# the cores rounds off (`_compressionRounding`), since the counts are those
# of the compressed groups. F has no diagonal, so the small set of a shift ℓ
# is every row or none: no shift is nearer zero than tolerance·s, where
# `smallDiagonal` leaves every row out. An end on whose side no core has a
# value is zero, without a count. The whole line for a core that is not
# finite.
function _searchedFactorBounds(
        q::Quadratic{T}, plan::BlockPlan;
        tolerance::Real = max(_SEARCH_TOLERANCE, 100 * eps(real(T)))
        )::Tuple{real(T), real(T)} where {T}
    RealT = real(T)
    method = DirectEigen(T; tolerance, smallDiagonal = tolerance / 4)
    rounding = _compressionRounding(q, plan, method.coreTolerance)
    isfinite(rounding) || return RealT(-Inf), RealT(Inf)
    shifts = _borderedShifts(q, plan, method, Workspace())
    (; systems, border) = shifts.chunked
    values = [[last(chunk.fixed).Λhost for chunk in systems];
              [border.compressed.Λhost]]
    reaches(side)::Bool = any(Λ -> any(λ -> side * λ > 0, Λ), values)
    lower = reaches(-1) ? _searchedEnd(shifts, -1) : zero(RealT)
    upper = reaches(1) ? -_searchedEnd(shifts, 1) : zero(RealT)
    return lower - rounding, upper + rounding
end

# A shift ℓ < 0 below which −side·F has certainly no eigenvalue, F the
# quadratic of `shifts` (side −1: F itself, ℓ its lower end; side 1: −F,
# −ℓ the upper end of F), by the search of `DirectEigen` with a border
# (`_acceleratedSearch`) between −s, s the norm bound, moved out until a
# count certifies it, and the floor −tolerance·s, which is the end where
# its count finds nothing below it. Counts are the composition's alone
# (`_composition`): where a shift has none, a chunk being singular there,
# the count is open, which moves no end, and the search goes around it; the
# whole quadratic's systems, dense in all the columns, are never made.
# Where the floor is below the type's range no shift has a reciprocal, and
# the end is past the norm bound.
function _searchedEnd(shifts::_Shifts{<:Any, <:Any, RealT},
                      side::Int)::RealT where {RealT}
    (; quadratic, method, dMax) = shifts
    (; n) = quadratic
    step = RealT(method.tolerance) * dMax
    # The count of −side·F below ℓ: of F below ℓ, or above −ℓ.
    counted(shift::_BorderedShift)::_Count =
        side < 0 ? shift.count :
        _Count(n - shift.count.value, n - shift.count.high,
               n - shift.count.low, shift.count.reformed)
    counted(::Nothing)::_Count = _Count(0, 0, n)
    countAt(ℓ)::_Count = counted(_composition(shifts, -side * ℓ))
    function structureAt(ℓ)::Union{Nothing, Tuple}
        shift = _composition(shifts, -side * ℓ)
        shift === nothing && return nothing
        solve = _composedSolver(shifts, shift)
        return counted(shift), w -> -side .* solve(w)
    end
    step >= floatmin(RealT) || return -2dMax - floatmin(RealT)
    _noneBelow(countAt(-step)) && return -step
    lo = _widen(-dMax, -step, ℓ -> !_noneBelow(countAt(ℓ)))
    w = _randomBlock(Xoshiro(0), _prototype(quadratic), eltype(quadratic), n,
                     1)
    w ./= norm(w)
    return first(_acceleratedSearch(RealT, structureAt, countAt,
                                    (_...) -> step, lo, -step, w,
                                    method.maxBisections))
end

# A bound on what the compression of the cores (`_compress`) changes of the
# factored part, in norm, for the groups of a plan: the most of a chunk's
# groups' together, and the border's. A diagonal core is taken as it is; any
# other is factored on its columns scaled to unit norm to within a factor of
# two, values within `coreTolerance` of their terms dropped, and its columns
# rotated, each to a few r·ε of Σᵢⱼ νᵢ|Cᵢⱼ|νⱼ for r columns of norms ν.
# Infinite where a core or a column is not finite.
function _compressionRounding(q::Quadratic{T}, plan::BlockPlan,
                              coreTolerance::Real)::real(T) where {T}
    RealT = real(T)
    cores = _allOnHost([group.C for group in q.lowRank])
    function rounding(g::Int)::RealT
        C = cores[g]
        all(isfinite, C) || return RealT(Inf)
        isdiag(C) && return zero(RealT)
        r, ν = size(C, 1), _columnNorms(q.lowRank[g].U)
        return 4r * (RealT(coreTolerance) + 8r * eps(RealT)) *
               RealT(dot(ν, abs.(C), ν))
    end
    together(groups)::RealT = sum(rounding, groups; init = zero(RealT))
    return maximum(chunk -> together(chunk.groups), plan.chunks) +
           together(plan.border)
end
