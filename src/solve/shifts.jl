# A's structure at the shifts of its counts (`_Shifts`), for whoever counts
# and solves at more than one shift where a block plan has a border
# (developer notes §6, "The border"): the plan's composition at the shift
# and, where a shift cannot be composed, the whole quadratic's shifted
# systems. The checks with a border (src/solve/borderCheck.jl) and the
# counts with the wall's span (src/solve/wall.jl) go through it.

# The composition at σ (`_borderedShift`); nothing without a plan's parts,
# and where the shift cannot be composed.
function _composition(shifts::_Shifts,
                      σ::Real)::Union{Nothing, _BorderedShift}
    shifts.chunked === nothing && return nothing
    (; plan, quadratics, scales, systems, border) = shifts.chunked
    return _borderedShift(border, quadratics, plan, shifts.method, scales, σ,
                          c -> systems[c], shifts.borderWorkspace)
end

# The whole quadratic's shifted systems: beside a plan's parts they are made
# at the first shift that cannot be composed, with the parts' scales.
function _wholeSystems(shifts::_Shifts)::_ShiftedSystems
    shifts.whole[] === nothing && (shifts.whole[] = _ShiftedSystems(
        shifts.quadratic, shifts.method, shifts.wholeWorkspace,
        blockPlan(shifts.quadratic; path = :whole);
        scales = shifts.chunked.scales))
    return shifts.whole[]
end

# The number of A's eigenvalues below σ: the composition's, and the whole
# quadratic's where the shift cannot be composed.
function _countBelow(shifts::_Shifts, σ::Real)::_Count
    shift = _composition(shifts, σ)
    return _tallied(shifts, shift === nothing ?
                            _countBelow(_wholeSystems(shifts), σ) :
                            shift.count)
end

# A count taken through `shifts`, its bordered matrices formed again added
# to theirs.
function _tallied(shifts::_Shifts, c::_Count)::_Count
    shifts.reformations[] += c.reformed
    return c
end

# The solve through a composition, rhs ↦ (A − σ)⁻¹rhs into a new array,
# with `again` as `_borderedSolve!` has it. A SingularException from it is
# σ an eigenvalue to rounding.
function _composedSolver(shifts::_Shifts, shift::_BorderedShift)::Function
    (; plan, quadratics, systems, border) = shifts.chunked
    q = shifts.quadratic
    workspaces = [s.workspace for s in systems]
    function composed(rhs::AbstractMatrix,
                      again::Bool = false)::AbstractMatrix
        X = similar(rhs, promote_type(eltype(q), eltype(rhs)), size(rhs))
        return _composedSolve!(X, shift, border, quadratics, plan, q, rhs,
                               false, workspaces, shifts.borderWorkspace;
                               again)
    end
    return composed
end

# What a check reports of the structure: the largest backward error of its
# factorizations, and its core rank.
function _shiftsError(shifts::_Shifts)::Float64
    whole = shifts.whole[]
    error = whole === nothing ? 0.0 : whole.factorizationError[]
    shifts.chunked === nothing && return error
    return max(error, maximum(s -> s.factorizationError[],
                              shifts.chunked.systems; init = 0.0))
end
function _shiftsRank(shifts::_Shifts)::Int
    whole = shifts.whole[]
    shifts.chunked === nothing && return max(whole.coreRank[], 0)
    (; plan, quadratics, systems, border) = shifts.chunked
    return sum(c -> _realDimension(plan.chunks[c], quadratics[c]) *
                    max(systems[c].coreRank[], 0),
               eachindex(systems); init = 0) +
           length(border.compressed.Λhost)
end
