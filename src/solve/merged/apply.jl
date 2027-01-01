# The merged solve: the solve at a point and its rounds.

# What a point's solve reports (`_pointSolve`, below) where it took
# nothing: no round, no product, an estimate that says nothing. A point
# that has no solve to give returns it beside a solution that is not
# finite (`_heldCorrection`): every name that a quadratic in parts reads
# of its parts' solves is there (`_SplitPoint`).
_nothingTaken()::NamedTuple =
    (; rounds = 0, stored = 0, estimate = Inf, cancellation = NaN,
     open = 0.0, products = 0, steps = 0, widened = 0)

# x for q's own right-hand side, b with the force of the groups' offsets
# and the equalities' own, at the point; or A⁻¹w on the equalities'
# directions for a column w, or the columns of a matrix. With `rounds`, the
# rounds are taken column by column (`_refinedRounds`): on the errors of
# the form on the basis, in factored form (`_factoredErrors`), and then as
# many on those of the quadratic as stored (`_storedErrors`), whose first
# correction is also what shows the form's last round kept.
# Returns x and (; rounds, stored, estimate, cancellation, open, products,
# steps, widened): the rounds kept of each kind (the fewest of the
# columns), their estimate of x's error (Inf without rounds),
# max|rhsᵢ/d̂ᵢ| / max|xᵢ|, what the sum that forms a column of x cancels
# (the most of the columns), what the rounds leave open of the columns
# whose sums cancel (`_pointRounds`), the errors that the rounds formed
# (each a product with A, over all the columns: a result's `products` with
# the certificate's own), and the small system's steps and solves in the
# wide type so far.
#
# Where rounds are asked for, a column that may be zero is returned as
# that, and takes no round, where it is (`_vanishing`): one that the first
# solve leaves at zero, or whose sum cancels to the root of a rounding.
# (The rounds would put their own rounding in its place, 10⁻³² of the
# right-hand side.)
#
# `workspace`: the solve's, which keeps the arrays over the rows that the
# solve and its rounds work in (`_roundArrays`): what they return is their
# own.
function _pointSolve(point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing;
                     rounds::Integer = 0, complement::Bool = false,
                     workspace::Workspace = Workspace()
                     )::Tuple where {T, RealT, TW}
    q = _workingQuadratic(q)
    own = w === nothing
    (; pointwise, setup) = point
    # (The caller's columns as they are where they are the solve's kind of
    # array: they are read, never written.)
    given = own ? _ownSide(q) :
            _isOnDevice(setup.QE) ?
            _movedTo(setup.QE, eltype(w) === T ? w : T.(w)) :
            w isa Array{T} ? w : Array{T}(w)
    # (In the basis of the pointwise factorization where there is one: the
    # right-hand sides brought in by T⁻¹, the solutions out by T⁻ᴴ.)
    b = _toFactorBasis(pointwise, given)
    arrays = _roundArrays(workspace, b, TW; rounds = rounds > 0)
    x, reach = _firstSolve(point, b, own, arrays)
    vanished = Int[]
    if rounds > 0
        early = _sumsCancelled(reach, x)
        tops = _columnTops(x)
        # (A column of zeros for a right-hand side of zeros is zero: for
        # the quadratic's own, where its offsets' force and the
        # equalities' offsets are zero too. Not asked: a quadratic without
        # a linear part is solved so at every point.)
        plain = !own || (all(iszero, point.f) && all(iszero, setup.φ))
        vanished = [j for j in eachindex(tops)
                    if plain && iszero(tops[j]) && iszero(reach[j])]
        asked = [j for j in eachindex(tops)
                 if iszero(tops[j]) ? !(j in vanished) :
                    early[j] * sqrt(eps(RealT)) >= 1]
        # (Compiled when a solve first comes to it: few do.)
        isempty(asked) || append!(vanished, Base.inferencebarrier(_vanishing)(
            point, q, given, x, asked, own)::Vector{Int})
        for j in vanished
            x isa AbstractVector ? fill!(x, 0) : fill!(view(x, :, j), 0)
        end
    end
    kept, stored, estimate, leftOpen, products = 0, 0, Inf, 0.0, 0
    if rounds > 0 && (!_isOnDevice(setup.QE) || pointwise === nothing)
        # (On a device too: the rounds' products in the wide type are
        # passes over the rows there, `_timesWide` and `_adjointWide`.)
        x, kept, stored, estimate, leftOpen, products = _pointRounds(
            point, q, given, b, x, own; rounds, reach, vanished, arrays,
            workspace)
    elseif rounds > 0
        # With couplings the rounds are the host's (the package's own
        # refinement brings a device's quadratic there too): the point's
        # twin on the host, the solution refined there and brought back.
        there = _pointTwin(point, q)
        refined, kept, stored, estimate, leftOpen, products = _pointRounds(
            there.point, there.quadratic, _onHost(given),
            _onHost(b), _onHost(x), own; rounds, reach, vanished,
            arrays = _roundArrays(workspace, _onHost(b), TW), workspace)
        x = _movedTo(setup.QE, refined)
    end
    return _fromFactorBasis(pointwise, x),
           (; rounds = kept, stored, estimate,
            cancellation = maximum(_sumsCancelled(reach, x)),
            open = leftOpen, products, steps = point.small.steps,
            widened = point.small.widened)
end

# The largest |entry| of each column of y (of a vector, its own), on the
# host: there column by column, each one reduction of its own (a third of
# the time of one over the matrix's first dimension), and on a device one
# reduction of them all.
function _columnTops(y::AbstractVecOrMat)::Vector{<:Real}
    _isOnDevice(y) &&
        return vec(_onHost(maximum(abs, _asMatrix(y); dims = 1)))
    return real(eltype(y))[maximum(abs, view(y, :, j)) for j in axes(y, 2)]
end

# For each column of x, max|rhsᵢ/d̂ᵢ| / max|xᵢ| with `reach` the first of
# them (`_columnTops` of the right-hand sides over the point's diagonal):
# what the sum that forms the column cancels; zero for a column that is
# zero.
_sumsCancelled(reach::Vector{<:Real}, x::AbstractVecOrMat)::Vector{<:Real} =
    [iszero(top) ? zero(top) : given / top
     for (given, top) in zip(reach, _columnTops(x))]

# Which of the columns `asked` of x, a point's first solve of the
# right-hand sides `given`, are zero. A right-hand side that the
# equalities take, or one that the groups' offsets cancel, has the solution
# zero, and of what a solve leaves in its place no digit is right against
# itself, in any type: no round settles it, and its residual may be as
# large as the columns are stiff. The answer is the package's own, as its
# refinement in twice the working precision asks it of a solution that is
# small against its right-hand side (`_extendedErrors`' `vanishes`):
# whether anything is left of the errors at zero on the equalities'
# directions, in the wide type, to the rounding of their parts. On the
# host, with the quadratic brought there.
function _vanishing(point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                    given::AbstractVecOrMat{T}, x::AbstractVecOrMat{T},
                    asked::Vector{Int}, own::Bool
                    )::Vector{Int} where {T, RealT, TW}
    # (Its columns even, as the solves' certificates take the equalities':
    # `_mergedSetup`.)
    exact = _extendedErrors(_evenColumns(_movedTo(T[], q)), T, TW, own, 0,
                            eps(RealT))
    out = _onHost(_asMatrix(_fromFactorBasis(point.pointwise, x)))
    sides = own ? nothing : _onHost(_asMatrix(given))
    return filter(asked) do j
        w = sides === nothing ? nothing : sides[:, j:j]
        exact.vanishes(TW.(out[:, j:j]), w, w === nothing ? nothing : TW.(w))
    end
end

# The rounds of a solve at a point, where its arrays are: x, in the basis of
# the pointwise factorization where there is one, for the right-hand sides
# `given` (b in that basis); with the rounds kept of each kind (the fewest
# of the columns), their estimate, what they leave open, and the errors
# formed for them, over all the columns. The columns `vanished` take none
# (`_vanishing`). A column's rounds are its own (`_columnRounds!`): on the
# host, with the solve's `workspace`, the columns go to tasks on Julia's
# threads where there are several of both (`_runSlots`, `_eachRun`: as
# many tasks as the columns' work carries, `_TASK_TERMS` each, and no more
# than there are columns), each task with arrays over the rows and a small
# system's counts of its own, and every column's result is to the bit what
# one task alone gives it.
#
# What the stored errors can tell. They are formed in the wide type, and are
# right to that type's rounding of what they are the sum of: the
# right-hand side's part (`reach`) and their own size, which at a solution
# off a stiff column's plane is that column's term (`_storedErrors`' last
# value), both over the diagonal, as the point answers an error on a row.
# Where that rounding is above `_LOST` roundings of the solution, what the
# solve calls settled, a correction below it is made of it, unless the one
# before it was above (a round's corrections end there where it has
# converged, and the next errors can then tell whether it has): such a
# correction is not formed, and no stored round is taken from there. (Four
# rows under a column with a core of 2²¹², a right-hand side along it, two
# rounds: the stored errors at the form's solution are 10¹⁹, their
# correction 10³² times that solution and all rounding, and at the
# solution so moved the next one cancelled to zero, which kept both
# rounds, :converged at 10⁵⁰ times the solution.) Below `_LOST` roundings
# every correction is formed: the rounding is a bound, the errors are
# mostly right far under it (a core of 2⁴⁹, the bound at thirteen
# roundings of the solution: 0.8 with the corrections, 8 without).
#
# Open: over the columns whose sums cancel by more than `_CANCELLED`
# (`reach` over the column's largest entry after the rounds,
# `_sumsCancelled`; all of a column that they leave at zero for a
# right-hand side that is not), the largest of what the stored errors' last
# correction left, kept or not (the form's own where none of theirs could
# be formed), of the last stored errors' rounding relative to the solution,
# and of the wide type's own rounding of what cancels; zero where no
# column's does. A solution that is small against what it is the sum of is
# the form's to the rounding of the form's columns times what cancels, and
# the quadratic's own only as far as the stored errors bring it there.
# Where their corrections stop above a rounding it is not settled, at any
# residual (a right-hand side along a column with a core of 2⁶³: the form's
# solution 10⁴ roundings off, one round of the stored errors kept at an
# estimate of 10⁻¹², the residual below a rounding). And the stored errors
# show what is asked only where the rounding of what they are the sum of
# is below it: beyond that they are all rounding (in single precision
# under a core of 2⁵⁴, a solution 4 × 10⁸ roundings off at a last
# correction of 10⁻⁸ of a rounding). A solve reads it against the
# residual's own measure (`_solutionOpen`).
function _pointRounds(point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                      given::AbstractVecOrMat{T}, b::AbstractVecOrMat{T},
                      x::AbstractVecOrMat{T}, own::Bool; rounds::Integer,
                      reach::Vector{<:Real} = zeros(RealT, size(x, 2)),
                      vanished::Vector{Int} = Int[],
                      arrays::NamedTuple = _roundArrays(Workspace(), b, TW),
                      workspace::Union{Nothing, Workspace} = nothing
                      )::Tuple where {T, RealT, TW}
    length(vanished) == size(x, 2) && return x, 0, 0, 0.0, 0.0, 0
    held = _factorEqualities(point.setup)
    if x isa AbstractVector
        one = _columnRounds!(x, point, q, given, b, own, held; rounds,
                             reach = only(reach), arrays)
        return x, one.kept, one.stored, one.estimate, one.open, one.formed
    end
    columns = [j for j in axes(x, 2) if !(j in vanished)]
    hosted = !_isOnDevice(x)
    # (As many tasks as the columns' work carries, `_TASK_TERMS` each.)
    work = length(columns) * (_COLUMN_TERMS + length(point.setup.U))
    slots = workspace === nothing || !hosted ? 1 :
            _runSlots(min(length(columns), work ÷ _TASK_TERMS))
    # (What a task has of its own: the solve's arrays over the rows, and
    # the small system's counts and its factorization in the wide type,
    # which a solve writes; what is made when first asked for and shared
    # is made before the tasks are: the columns' adjoint, and for a
    # device's point brought to the host the twin there of the setup that
    # it was made from, `_offColumns!`.)
    slots > 1 &&
        foreach(_wideColumns,
                (point.setup,
                 _hostTwin(something(point.setup.base, point.setup))))
    points = [slot == 1 ? point : _slotPoint(point) for slot in 1:slots]
    slotArrays = [slot == 1 ? arrays :
                  _roundArrays(_subWorkspace(workspace, (:mergedSlot, slot)),
                               b, TW) for slot in 1:slots]
    taken = Vector{NamedTuple}(undef, length(columns))
    # (A column in its place on the host; on a device a copy of it, written
    # back. A task's column is its own: a name of this function's would be
    # one variable for all the tasks.)
    column(X::AbstractMatrix, j::Int)::AbstractVector =
        hosted ? view(X, :, j) : X[:, j]
    _eachRun(1:length(columns), 1, slots) do c, slot
        local j, y
        j = columns[c]
        y = column(x, j)
        taken[c] = _columnRounds!(y, points[slot], q, column(given, j),
                                  column(b, j), own, held; rounds,
                                  reach = reach[j],
                                  arrays = slotArrays[slot])
        hosted || (x[:, j] = y)
    end
    foreach(other -> _addCounts!(point.small, other.small), points[2:end])
    return x, minimum(column -> column.kept, taken; init = rounds),
           minimum(column -> column.stored, taken; init = rounds),
           maximum(column -> column.estimate, taken; init = 0.0),
           maximum(column -> column.open, taken; init = 0.0),
           sum(column -> column.formed, taken; init = 0)
end

# What a task of the columns' rounds carries at the least (`_pointRounds`),
# and what a column's rounds cost beside their products, both in terms of
# a product of the rows by the columns in the wide type. A column's rounds
# are five such products and a part that does not grow with the rows, the
# small system's solves and the passes' fixed costs: 8.9 µs a column at 21
# rows by 2 columns, 21 at 81 by 8, 980 at 10 000 by 6, which is 16 ns a
# term and 500 terms' time beside them (experimental/mergedScaling, the
# study `sides`). A task costs its making and, where its thread sleeps,
# the wait for it, and pays from about 35 µs of work, which 2¹¹ terms are.
# Measured on two threads (`records/sides-7c0252e-2` there, beside
# `sides-3c50fc1-2` with this at 2¹²): eight columns at 21 rows by 2, 36 µs
# a task, take 85 µs on two tasks and 106 on one, and four at 81 rows by 8
# take 116 and 146; the 13 right-hand sides of a dual solve's slot at 21
# and at 81 rows under a span of 13 columns, 90 and 180 µs a task, take 6
# to 23 % and 6 to 8 % more without tasks (the playground's dual solves
# with this at 2¹⁵: `records/dual-tasks15`); and two columns of 10 000 rows
# take 1.6 ms on a task each, what one takes alone.
const _TASK_TERMS = 2^11
const _COLUMN_TERMS = 2^9

# One column's rounds (`_pointRounds`), in its place: y, the point's first
# solve of the right-hand side `side` (rhs in the basis of the pointwise
# factorization where there is one), becomes the solution after the
# rounds. Returns the rounds kept of each kind, their estimate, the errors
# formed for them, and what they leave open of a column whose sum cancels
# (zero for one whose sum does not). `reach`: the column's own,
# max|rhsᵢ/d̂ᵢ|. `held`: the setup's equalities in the wide type
# (`_factorEqualities`). `arrays`: the arrays over the rows that the column
# works in, its task's own (`_roundArrays`): the solutions and the
# corrections of the rounds are theirs, and no array over the rows is made
# for a round but what the package's own errors make.
function _columnRounds!(y::AbstractVector{T},
                        point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                        side::AbstractVector{T}, rhs::AbstractVector{T},
                        own::Bool, held; rounds::Integer, reach::Real,
                        arrays::NamedTuple)::NamedTuple where {T, RealT, TW}
    through(errors, into::AbstractVector{T})::AbstractVector{T} =
        _applyPoint!(into, point, errors..., arrays)
    # (Of the stored rounds: the size of the last correction formed, and
    # the last errors' rounding relative to the solution.)
    previous, lost = Ref(0.0), Ref(0.0)
    # (The stored quadratic's errors at the solution on the equalities' set
    # in the wide type: `_ontoSet`. The correction is the move there with
    # the point's answer, formed where the answer is.)
    function later(z::AbstractVector, into::AbstractVector{T}
                   )::Union{Nothing, AbstractVector{T}}
        at = eltype(z) === TW ? z : (arrays.wideAt .= TW.(z))
        back = _ontoSet(held, at, own, arrays.column)
        ρ₀, force, errors, sizes =
            _storedErrors(point, q, side, back, own, held, arrays)
        answer = through((ρ₀, force, errors), into)
        rounding = Float64(eps(real(TW)) * (reach + sizes.stiff))
        step = Float64(only(_columnTops(answer)))
        # (Errors that are not finite could not be formed.)
        relative = rounding / Float64(sizes.top)
        lost[] = iszero(rounding) ? 0.0 : isnan(relative) ? Inf : relative
        (lost[] > _LOST * eps(RealT) &&
         !(max(step, previous[]) >= rounding)) && return nothing
        previous[] = step
        into .= T.((back .- TW.(z)) .+ answer)
        return into
    end
    # (The last of the form's rounds is seen kept by the stored errors'
    # first correction, which the rounds on them then start from:
    # `_refinedRounds`.)
    arrays.iterate .= y
    solved, k, e, m, ahead = _refinedRounds(
        (z, into) -> through(_factoredErrors(point, rhs, z, own, arrays),
                             into),
        arrays.iterate, _unitRoundoff(T), rounds; after = later,
        buffers = (; spare = arrays.moved, answers = arrays.answers))
    # (The stored errors' rounds on a solution of the wide type, rounded
    # once after the last: each correction moves it onto the stiff columns'
    # own planes to that correction's rounding, where the next errors hold
    # no more of a stiff term than its multiplier's worth; rounded in
    # between, it would lie off them by ε again and the corrections would
    # not fall below that.)
    ahead === missing && ((previous[], lost[]) = (0.0, 0.0))
    # (An iterate of the wide type's length is its rounding's, taken in the
    # column's array.)
    arrays.wide .= TW.(solved)
    wide, k₂, e₂, m₂ = _refinedRounds(
        later, arrays.wide, _unitRoundoff(T), rounds, T;
        rounded = arrays.rounded, from = ahead,
        buffers = (; spare = arrays.wideMoved, answers = arrays.answers))
    if k₂ > 0
        y .= T.(wide)
        e = e₂
    else
        y .= solved
    end
    cancels = iszero(only(_columnTops(y))) && !iszero(reach) ? Inf :
              only(_sumsCancelled([reach], y))
    open = cancels > _CANCELLED ?
           max(k₂ > 0 || !isfinite(e₂) ? e : max(e, e₂), lost[],
               Float64(cancels * eps(real(TW)))) : 0.0
    return (; kept = k, stored = k₂, estimate = e, formed = m + m₂, open)
end

# A point for a task of its own: the same in all that a solve reads, with a
# small system whose counts and whose factorization in the wide type, which
# a solve writes, are the task's (`_slotSystem`).
function _slotPoint(point::_FactoredPoint{T, RealT, TW}
                    )::_FactoredPoint{T, RealT, TW} where {T, RealT, TW}
    return _FactoredPoint{T, RealT, TW}(
        point.setup, point.d, point.d̂, point.raised,
        _slotSystem(point.small), point.f, point.correction, point.form,
        point.pointwise, point.done)
end

# A point on a device as the same point on the host, with the quadratic
# there (the package's `_movedTo`): the setup's twin, the same small
# system, and the pointwise factorization made again on the host where
# there is one.
function _pointTwin(point::_FactoredPoint{T, RealT, TW}, q::Quadratic
                    )::NamedTuple where {T, RealT, TW}
    quadratic = _movedTo(T[], q)
    twin = _FactoredPoint{T, RealT, TW}(
        _hostTwin(point.setup), _onHost(point.d), _onHost(point.d̂),
        point.raised, point.small, point.f, point.correction, point.form,
        point.pointwise === nothing ? nothing :
        _pointwiseAt(quadratic, point.pointwise.options),
        point.done)
    return (; point = twin, quadratic)
end

# A⁻¹(rhs − U′force) on the equalities' subspace (`offsets`: theirs, or
# nothing for its directions), through the point and then the raised rows'
# correction, for a vector or the columns of a matrix. With rows raised,
# their own part of the solution is taken in the wide type throughout and
# rounded once, and so are the multipliers that reach the other rows: the
# raised point's and the way back's are one sum in that type,
# x = D̂⁻¹(rhs + Q_E(T_D⁻¹z + M_S y)), before anything is rounded. A raise
# moves the raised point's solution by what the raised rows carry: a row
# that a column holds at an offset keeps its value under any entry, and the
# raised point takes that value up on the other rows, through the column's
# small entries. Its multipliers and the way back's are then each far
# larger than their sum, and two sums over the rows in the working
# precision lose what cancels between them (a stiff column on a lever's
# arm of 1e-4 beside a diagonal in [2, 3], one row raised: 236ε as two
# sums, 0.3ε as one; rows tied to one under an entry of 1e10: 4e7ε and
# 0.6ε).
# rhs, x and Q_E are over the rows, where the setup's arrays are; γ, z and
# the raised rows' small vectors are on the host. x is a new array
# (`_applyPoint!`: the array given, which is neither rhs nor the solve's
# array that rhs is scaled in, `arrays.scaled`), and what is formed over
# the rows on the way to it is in that array or in x itself.
(_applyPoint(point::_FactoredPoint{T, RealT, TW}, rhs::AbstractVector{T},
             force::Union{Nothing, AbstractVector{TW}},
             offsets::Union{Nothing, AbstractVector{TW}},
             arrays::NamedTuple = _roundArrays(Workspace(), rhs, TW)
             )::AbstractVector{T}) where {T, RealT, TW} =
    _applyPoint!(similar(rhs), point, rhs, force, offsets, arrays)
# (`product`: the array that Q_E's product over the rows is formed in, x
# itself unless x is a part of a larger array.)
function _applyPoint!(x::AbstractVector{T},
                      point::_FactoredPoint{T, RealT, TW},
                      rhs::AbstractVector{T},
                      force::Union{Nothing, AbstractVector{TW}},
                      offsets::Union{Nothing, AbstractVector{TW}},
                      arrays::NamedTuple;
                      product::AbstractVector{T} = x
                      )::AbstractVector{T} where {T, RealT, TW}
    (; setup, raised, small, correction, d̂) = point
    QE = setup.QE
    scaled = arrays.scaled
    scaled .= rhs ./ d̂
    γ = TW.(_onHost(multiply(QE', scaled)))
    z = _pointCoordinates(small, γ, force, offsets;
                          tight = correction !== nothing)
    if correction === nothing
        along = solveTriangular(small.TD, T.(z); upper = true)
        multiply!(product, QE, _movedTo(QE, along))
        x .= (rhs .+ product) ./ d̂
        return x
    end
    # The raised rows of x⁰ in the wide type, as K's right-hand side.
    there = _indexSet(rhs, raised)
    lift = solveTriangular(small.TD, z; upper = true)
    x⁰ = (TW.(_onHost(rhs[there])) .+ multiply(correction.QS, lift)) ./
         correction.d̂S
    y = _luSolution(correction.F, x⁰)
    along = T.(lift .+ multiply(correction.M, y))
    multiply!(product, QE, _movedTo(QE, along))
    x .= (rhs .+ product) ./ d̂
    x[there] = _movedTo(QE, T.(y ./ correction.δ))
    return x
end

# The point's first solve of the right-hand sides b, a vector (`own`: the
# quadratic's own, with the force and the offsets) or the columns of a
# matrix: x, a new array, and each column's reach, max|rhsᵢ/d̂ᵢ|, read from
# the array that the solve leaves the right-hand side over the diagonal in
# (no other pass divides it, and no array of all the columns holds it). On
# the host a column is solved in its place, its product in one of the
# solve's arrays; on a device in that array, and written to its place.
function _firstSolve(point::_FactoredPoint{T, RealT, TW},
                     b::AbstractVecOrMat{T}, own::Bool, arrays::NamedTuple
                     )::Tuple where {T, RealT, TW}
    x = similar(b)
    reached()::RealT = only(_columnTops(arrays.scaled))
    if b isa AbstractVector
        _applyPoint!(x, point, b, own ? point.f : nothing,
                     own ? point.setup.φ : nothing, arrays)
        return x, [reached()]
    end
    hosted = !_isOnDevice(b)
    reach = zeros(RealT, size(b, 2))
    for j in axes(b, 2)
        if hosted
            _applyPoint!(view(x, :, j), point, view(b, :, j), nothing,
                         nothing, arrays; product = first(arrays.answers))
        else
            x[:, j] = _applyPoint!(first(arrays.answers), point, b[:, j],
                                   nothing, nothing, arrays)
        end
        reach[j] = reached()
    end
    return x, reach
end

# The errors of a solution x of the form on the basis, for the right-hand
# side rhs, in factored form: with a = Uᴴx the columns' arguments in the
# wide type and any ψ̄ on the columns,
#
#     rhs − Dx − U′(W a_U + f) = ρ₀ + F′ψ̄_F + U′σ,
#     ρ₀ = rhs − Dx − Uψ̄,   σ = ψ̄_U − (W a_U + f),
#
# exactly. ψ̄ = T_E⁻¹Q_Eᴴ(rhs − Dx) leaves ρ₀ small, the part of rhs − Dx
# off the columns and what x's own rounding left: it is formed in the wide
# type and rounded once, at its own size. σ stays in the wide type, for the
# small system: multiplied out over the rows, the stiff columns' part would
# round the rest of the errors away. (F′ψ̄_F is the equalities' to take.)
# Returns ρ₀, the force −σ and the equalities' errors F′ᴴx + φ′ (`own`: for
# the quadratic's own right-hand side, with f and φ′; else without).
function _factoredErrors(point::_FactoredPoint{T, RealT, TW},
                         rhs::AbstractVector{T}, x::AbstractVector{T},
                         own::Bool,
                         arrays::NamedTuple =
                             _roundArrays(Workspace(), rhs, TW)
                         )::Tuple where {T, RealT, TW}
    (; setup, small, d) = point
    (; coarse, errors) = arrays
    coarse .= rhs .- d .* x
    errors .= TW.(rhs) .- TW.(d) .* TW.(x)
    return _splitErrors(setup, small.W, point.f, coarse, errors, x, own,
                        arrays)
end

# The split above for the errors r of the part that is not the columns'
# (rhs − Dx, or with rule parts rhs − 𝒫x), in the wide type, with `coarse`
# the same in the working precision, which ψ̄ is taken from. r is the
# caller's to give up: the remainder is formed in it (`_lessTimes!`) and
# rounded into the solve's array for it (`arrays`: `_roundArrays`), or into
# a new one where none is kept (nothing).
function _splitErrors(setup::_ColumnFactor{T, RealT, TW}, W::Matrix{TW},
                      f::Vector{TW}, coarse::AbstractVector{T},
                      r::AbstractVector{TW}, x::AbstractVector{T}, own::Bool,
                      arrays::Union{Nothing, NamedTuple} = nothing
                      )::Tuple where {T, RealT, TW}
    p, k = setup.p, size(setup.QE, 2)
    (; U, Ut) = _wideColumns(setup)
    ψ̄ = solveTriangular(setup.TE,
                         TW.(_onHost(multiply(setup.QE', coarse)));
                         upper = true)
    words, column = arrays === nothing ? (nothing, nothing) :
                    (arrays.words, arrays.column)
    left = _lessTimes!(r, U, ψ̄, words)
    ρ₀ = arrays === nothing ? T.(left) : (arrays.remainder .= T.(left))
    a = _adjointWide(U, Ut, x, TW, column)
    forces = multiply(W, a[p+1:k])
    own && (forces .+= f)
    errors = own ? a[1:p] .+ setup.φ : a[1:p]
    return ρ₀, forces .- ψ̄[p+1:k], errors
end

# The equalities of a setup in the wide type: their unit columns F′ with
# the factorization of their Gram matrix there, and their offsets φ′;
# nothing without equalities.
function _factorEqualities(setup::_ColumnFactor{T, RealT, TW}
                           )::Union{Nothing, NamedTuple} where {T, RealT, TW}
    p = setup.p
    p == 0 && return nothing
    (; U, Ut) = _wideColumns(setup)
    F = U[:, 1:p]
    Ft = Ut === nothing ? nothing : _laidAdjoint(F)
    G = Ft === nothing ?
        reduce(hcat, [_adjointWide(F, nothing, F[:, j], TW) for j in 1:p]) :
        _wideTimes(Ft, TW.(F))[1:p, :]
    return (; F, Ft, gram = factorLU((G .+ G') ./ 2), φ = setup.φ)
end

# x, in the wide type, moved onto the set that the equalities `held` hold,
# x − F′G⁻¹(F′ᴴx + φ′), or without `offsets` onto their directions; x
# itself without equalities. A solution rounded to the working precision
# leaves that set by ε of its length. Its errors for the quadratic as
# stored then hold what the equalities' multipliers and the stiff cores
# make of that, and near a wall, where the solution is long, the
# corrections stop at it (stiff columns and two equalities with the least
# eigenvalues at 1e-8 and 1e-7: 8.5e4 to 3.3e6 ε left by rounds on the
# stored errors that kept none). So those errors are taken at the solution
# moved onto the set, and the correction is the move with the solve.
function _ontoSet(held, x::AbstractVector{TW}, offsets::Bool,
                  column::Union{Nothing, Matrix{TW}} = nothing
                  )::AbstractVector{TW} where {TW}
    held === nothing && return x
    measured = _adjointWide(held.F, held.Ft, x, TW, column)
    offsets && (measured .+= held.φ)
    return x .- _timesWide(held.F, _luSolution(held.gram, measured))
end

# The errors of x for q as stored, split the same way. The form on the
# basis is the stored quadratic to the rounding of its columns'
# representation, which a quadratic near a wall multiplies: there the two
# solutions differ by more than a rounding, and the stored one is the
# reference. The errors themselves, r = rhs − Dx − Σ U_gC_g(U_gᴴx + β_g), are
# the package's, in the wide type (`_refinedErrors`, as its own refinement
# forms them); σ = T_E⁻¹Q_Eᴴr and ρ₀ = r − [F′ U′]σ, rounded once. Their
# stiff terms are multiplied out over the rows, in the wide type: under a
# diagonal spread over many decades beside stiff cores that type's own
# rounding of them covers the weak rows' errors, the round does not
# contract and is not kept (`_refinedRounds`), which is why these come
# second, after the form's own. Returns ρ₀, the force −σ, the equalities'
# errors, and two sizes: `stiff`, the largest entry of r over the point's
# diagonal (in the basis of the pointwise factorization where there is
# one), and `top`, the largest of x. `held`: the setup's equalities in the
# wide type (`_factorEqualities`), whose errors are taken on their own
# columns. The errors and their remainder are one array of the solve's
# (`arrays`: `_roundArrays`), the split taken in its place (`_offColumns!`),
# so that the errors' size is read before it, and ρ₀ is rounded into
# another of them.
function _storedErrors(point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                       rhs::AbstractVector{T}, x::AbstractVector, own::Bool,
                       held = _factorEqualities(point.setup),
                       arrays::NamedTuple =
                           _roundArrays(Workspace(), rhs, TW)
                       )::Tuple where {T, RealT, TW}
    (; setup, pointwise) = point
    p, k = setup.p, size(setup.QE, 2)
    # (x is in the basis of the pointwise factorization where there is one;
    # the errors themselves are of q's own rows.)
    r = _isOnDevice(setup.QE) ?
        _errorsOver(q, x, own ? nothing : rhs, TW) :
        _hostErrors(q, _fromFactorBasis(pointwise, x), own ? nothing : rhs,
                    arrays)
    # (Split again where a split's remainder is rounded at more than the
    # rounds stop at, and beside a pointwise factorization: `_offColumns!`.
    # `stiff`: the errors' own size, as the point answers them, which is
    # what the wide type rounds them at; `top`: the solution's. In one pass
    # over the rows where there are three sizes to take.)
    if pointwise === nothing
        sized = arrays.sizes
        sized[:, 1] .= abs.(T.(r)) ./ point.d̂
        σ, ρ₀ = _offColumns!(r, setup, arrays)
        sized[:, 2] .= abs.(T.(ρ₀)) ./ point.d̂
        sized[:, 3] .= abs.(T.(x))
        stiff, left, top = _columnTops(sized)
        again = 4 * left > top
    else
        stiff = only(_columnTops(_toFactorBasis(pointwise, T.(r)) ./ point.d̂))
        σ, ρ₀ = _offColumns!(r, setup, arrays)
        top, again = only(_columnTops(T.(x))), true
    end
    if again
        more, ρ₀ = _offColumns!(ρ₀, setup, arrays)
        σ = σ .+ more
    end
    pointwise === nothing ||
        (ρ₀ = Vector{TW}(_toFactorBasis(pointwise, ρ₀)))
    errors = held === nothing ? zeros(TW, 0) :
             _adjointWide(held.F, held.Ft, x, TW, arrays.column)
    own && (errors .+= setup.φ)
    arrays.remainder .= T.(ρ₀)
    return arrays.remainder, .-σ[p+1:k], errors, (; stiff, top)
end

# The errors of x for q as stored on the host, in the wide type: the
# package's (`_solveErrors!`, which its own refinement forms them by,
# `_refinedErrors`), rhs − Ax or for rhs = nothing q's own, into the
# solve's array (`arrays.stored`); x where it is of that type is read as
# it is.
function _hostErrors(q::Quadratic, x::AbstractVector,
                     rhs::Union{Nothing, AbstractVector}, arrays::NamedTuple
                     )::Vector
    E = arrays.stored
    TW = eltype(E)
    _solveErrors!(E, q, _wideColumn(x, TW, arrays.column),
                  rhs === nothing ? nothing :
                  _wideColumn(rhs, TW, arrays.side))
    return vec(E)
end

# The stored errors r, over q's own rows in the wide type, split on the
# columns: σ and ρ₀ with r = ρ₀ + [F′ U′]σ. σ is the factor's, T_E⁻¹Q_Eᴴr in
# the working precision, and what it misses of r's part along the columns
# stays in ρ₀ along those same columns, which the point's solve answers by
# next to nothing, however large that part is: a solution of the working
# precision lies off a stiff column's own plane by its rounding, and the
# column's term of r is that distance by the column's weight. So the split
# is taken on the columns as they were given (`base`), whose stiff terms r
# holds to the wide type's rounding.
#
# What a split leaves along the columns is ε of r's part there, and it is
# rounded to the working precision with ρ₀ at its own size, which is not
# the errors' size. In two cases that rounding reaches the solution, and
# there `_storedErrors` splits the remainder again, in the wide type:
#   - over the rows, where the point's solve cancels the remainder against
#     the columns' answer in the working precision. A remainder that is not
#     small against the solution leaves the last digits of that sum for a
#     correction (two rows under a column with a core of 2¹⁰⁶: a remainder
#     of 212 beside a solution of 4, a correction of 19 roundings, most of
#     it along the column, and at the solution so moved a sum that
#     cancelled to zero, which kept it). Split again where ε of the
#     remainder over the diagonal is above the u/2 of the solution at which
#     a round stops (`_refinedRounds`): four times its largest entry above
#     the solution's.
#   - in the basis of a pointwise factorization, where the columns are
#     T⁻¹[F′ U′] rounded once more: r's part along a stiff column would
#     leave its product with that rounding off the columns, for the point
#     to answer as errors of the weak rows (a column of integers up to 2⁴⁰
#     over a diagonal of 1e-6 beside couplings, the restructuring session's
#     finding of 2026-12-31: 1e-8 left of a part of 5e8, a correction of 1 %
#     of a solution that was right to 4ε). Always split again before ρ₀ is
#     brought into the basis by T⁻¹.
#
# The remainder takes r's place (`_lessTimes!`), and r's rounding to the
# working precision is in the solve's array (`arrays.coarse`).
function _offColumns!(r::AbstractVector{TW},
                      setup::_ColumnFactor{T, RealT, TW},
                      arrays::NamedTuple
                      )::Tuple where {T, RealT, TW}
    # (The columns as given where the setup is: for a point's twin on the
    # host, the given setup's own twin there.)
    given = something(setup.base, setup)
    _isOnDevice(setup.QE) || (given = _hostTwin(given))
    (; coarse) = arrays
    coarse .= T.(r)
    σ = solveTriangular(given.TE,
                        TW.(_onHost(multiply(given.QE', coarse)));
                        upper = true)
    return σ, _lessTimes!(r, _wideColumns(given).U, σ, arrays.words)
end

# The errors of x for q as stored over the rows of a device, in the wide
# type: rhs − Ax, or for rhs = nothing q's own, b − Dx − Σ U_gC_g(U_gᴴx + β_g)
# with the diagonal's offsets as −D_t(x − o_t), what the package's
# `_solveErrors!` forms on the host; for a quadratic without couplings or
# rule parts (with them the rounds are the host's, `_pointSolve`).
# (`_solveErrors!` multiplies by a device's own products, in one element
# type; columns of the working precision with a vector in the wide type
# are the rows' kernels, `_adjointWide` and `_timesWide`, which this is
# written on.)
function _errorsOver(q::Quadratic{T}, x::AbstractVector{TW},
                     rhs::Union{Nothing, AbstractVector{T}}, ::Type{TW}
                     )::AbstractVector{TW} where {T, TW}
    own = rhs === nothing
    if own && q.offsets !== nothing
        r = fill!(similar(x), 0)
        for part in q.offsets
            r .-= part.d .* (x .- part.o)
        end
    else
        r = q.D === nothing ? fill!(similar(x), 0) : .-(q.D.diag .* x)
    end
    for g in something(q.lowRank, ())
        g.hard && continue
        rows = _supportRows(collect(1:q.n), q.layout, g.support)
        whole = rows == 1:q.n
        there = whole ? (:) : _indexSet(x, rows)
        ζ = _adjointWide(g.U, nothing, whole ? x : x[there], TW)
        own && (ζ .+= TW.(_onHost(g.β)))
        term = _timesWide(g.U, multiply(TW.(_onHost(g.C)), ζ))
        whole ? (r .-= term) : (r[there] = r[there] .- term)
    end
    own ? (q.b === nothing || (r .+= q.b)) : (r .+= rhs)
    return r
end

# The rounds of a solve on x: `correction(y)` is the solve of the errors at
# y through the same elimination (nothing where it cannot be formed), u the
# working precision's unit roundoff. A round is kept where its correction
# is at most half the rounding of what it corrects (u/2 of its length: the
# correction no longer changes it), or where the next correction is at most
# half of it (`_SMALL_LIMITS.contraction`) or within that rounding itself
# (u of the length, which is what rounding a solution leaves of it at the
# most: a solution so near has nothing left to contract, and the next
# correction of a first solve that is right to a rounding is the rounding
# of their sum, seldom half of so little). Returns x, the rounds kept, the
# estimate (the last correction formed relative to ‖x‖; Inf where none
# could be) and the corrections formed, each of the errors at a solution: a
# product with A. `T`: the working precision's element type, in which the
# lengths are taken, of an iterate in the wide type by its rounding: they
# are compared to a factor of two, and a device's reduction takes that
# type's where it does not take the wide type's own (a complex one's `abs`
# does not compile there, which a length asks for where the squares leave
# the range).
# `rounded`: an array of the working precision over the rows for that
# rounding (a new one at each length where none is given).
#
# `after`: the correction of the rounds that follow these, of another kind
# (the stored errors' after the factored form's). The last of these rounds
# forms its next correction only to see itself kept, and applies none of
# it; the other kind's first is formed at the same solution in any case,
# and shows as much where it is at most half of the round's or within the
# rounding. So it is formed in that one's place, and returned with the rest
# (the fifth value; `missing` where none was formed at the x returned) for
# the rounds that follow to start from (`from`: their first correction
# where it is formed already). Where it does not show the round kept, the
# round's own next correction is formed, as without it.
#
# `buffers`: nothing, and every solution moved and every correction is a new
# array (`correction(y)`); or arrays to form them in, (; spare, answers):
# `spare` one like x, which takes the solution moved and changes places with
# x where a round is kept, so that the x returned is one of the two; and
# `answers`, two for the corrections (`correction(y, into)`), the first for
# this kind's own and the second for `after`'s. A correction is read for
# its length and for the solution that it moves, both before the next one
# is formed, so that one array serves each kind; `from` is in the second
# where the rounds before these left it.
function _refinedRounds(correction::Function, x::AbstractVector, u::Float64,
                        rounds::Integer, ::Type{T} = eltype(x);
                        rounded::Union{Nothing, AbstractVector{T}} = nothing,
                        from = missing,
                        after::Union{Nothing, Function} = nothing,
                        buffers::Union{Nothing, NamedTuple} = nothing
                        )::Tuple where {T}
    roundsTaken, remaining = 0, Inf
    long(y::AbstractVector)::Float64 =
        Float64(norm(eltype(y) === T ? y :
                     rounded === nothing ? T.(y) : (rounded .= T.(y))))
    relative(ν::Float64, y::AbstractVector)::Float64 =
        ν / max(long(y), floatmin(Float64))
    spare = buffers === nothing ? nothing : buffers.spare
    own, other = buffers === nothing ? (nothing, nothing) : buffers.answers
    at(form::Function, y::AbstractVector,
       into)::Union{Nothing, AbstractVector} =
        into === nothing ? form(y) : form(y, into)
    formed = from === missing ? 1 : 0
    δ = from === missing ? at(correction, x, own) : from
    ahead = missing
    for round in 1:rounds
        δ === nothing && break
        ν = long(δ)
        isfinite(ν) || break
        remaining = relative(ν, x)
        moved = spare === nothing ? x .+ δ : (spare .= x .+ δ)
        rounding = u * long(moved)
        if ν <= rounding / 2
            x, roundsTaken = moved, round
            remaining = relative(ν, x)
            break
        end
        kept = max(_SMALL_LIMITS.contraction * ν, rounding)
        if round == rounds && after !== nothing
            ahead = at(after, moved, other)
            formed += 1
            seen = ahead === nothing ? Inf : long(ahead)
            if seen <= kept
                x, roundsTaken = moved, round
                remaining = relative(seen, x)
                break
            end
        end
        next = at(correction, moved, own)
        formed += 1
        # (What the other kind formed is of a solution that is not kept.)
        (next !== nothing && long(next) <= kept) || (ahead = missing; break)
        spare === nothing || (spare = x)
        x, roundsTaken, δ = moved, round, next
        remaining = relative(long(next), x)
    end
    return x, roundsTaken, remaining, formed, ahead
end
