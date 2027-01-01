# The state of the least eigenvalue by merged points
# (src/solve/merged/eigen.jl).

# What the points of one search share, and what they took. `quadratic`: the
# working quadratic (`_workingQuadratic`). `columns`: the setup of its
# columns' factor with the core, the force, the form and the diagonal
# (`_shiftColumns`), on which a shift σ is a point at d − σ; nothing where
# each shift's point is `_mergedPoint`'s of the shifted quadratic. `held`:
# the columns' factor that those points keep between them. `wall`: the
# wall's span, or nothing. `counting`: the options of the points and of
# their counts, as a definite check by the merged counts names them.
# `raisedRows`, `openReach`: the search's limits, its method's.
# `last`: the last point made; `stacked`, `dense`: what the counts in the
# wide type stand on, made when a count first asks (`_stackedColumns`,
# `_denseCount!`). The three are of types known only when they are made.
# `interval`, `weight`: the last certificate's interval in the coordinates
# scaled by D̂, and yᴴD̂y/‖y‖² of the last solution y, which makes it an
# interval of the eigenvalue (`weighed`: whether there was a solution).
mutable struct _EigenPoints{TQ<:Quadratic, TC<:Union{Nothing, NamedTuple},
                            TW<:Union{Nothing, AbstractVecOrMat}}
    const quadratic::TQ
    const columns::TC
    const held::_HeldFactor
    const wall::TW
    const counting::InertiaCount
    const raisedRows::Int
    const openReach::Float64
    last::Any
    stacked::Any
    dense::Any
    interval::Float64
    weight::Float64
    weighed::Bool
    made::Int            # points made
    grams::Int           # Gram matrices over the rows that they took
    eliminations::Int    # counts taken by the diagonal first
    denseCounts::Int     # counts taken by the dense solve
    open::Int            # counts that no certificate decided
    raised::Int          # the most rows raised at a point
    declined::Vector{Pair{Float64, Symbol}}    # shifts without a point
end
_EigenPoints(q::Quadratic, columns, held::_HeldFactor, wall,
             counting::InertiaCount, method::DirectEigen)::_EigenPoints =
    _EigenPoints(q, columns, held, wall, counting, method.raisedRows,
                 method.openReach, nothing, nothing, nothing, 0.0, 0.0,
                 false, 0, 0, 0, 0, 0, 0, Pair{Float64, Symbol}[])
