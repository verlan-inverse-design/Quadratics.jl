# The refinement of solutions in twice the working precision: of those whose
# terms cancel (developer notes §6, "Terms that cancel"), and what it shares
# with the certificates' (§1; src/qcqp/evalSlots.jl) and the wall's span
# (src/solve/wall.jl): the extended type, a solution's errors in it, and the
# polish that takes a residual's part along the stiff directions out.

# =============================================================================
# Solutions whose terms cancel
# =============================================================================
#
# A solve forms x from the terms of the factor groups, Dx = b − Σ_g U_gc_g
# with c_g = C_g(U_gᴴx + β_g), and rounds at the size of the terms. Within a
# group they hardly cancel, since its columns are apart from each other
# (src/solve/columnBasis.jl). Between groups on different blocks nothing
# keeps them from it: beside constraints on single blocks, one across the
# blocks has columns in the span of theirs, and stiff columns whose offsets
# disagree by δ pull against each other with their weight times δ. The
# solution is then off by the terms' rounding, and nothing in the working
# precision sees it, since the residual rounds at the same terms.
#
# (The dependence is not folded, as a group's own is: one group that holds
# all of them is dense over every block they touch, and costs the block
# structure.)
#
# So the terms are measured against what holds x (`_cancellation`), at half a
# product, and a solution whose terms cancel by more than `_CANCELLED` is
# refined with its errors in twice the working precision. The errors are
# those of the quadratic as it was given: its groups on their bases have
# columns right to ε, which the terms magnify as they do the solution's.
#
# A single group's terms cancel in one case: where the solution lies along
# its stiff columns, under ε times D⁻¹rhs. Those of its columns it holds then
# are all rounding, and the residual says so: such a solution is refined in
# the same way.

# By how much the terms of a solution may exceed what holds it before it is
# refined: about what it loses to them, in units of its rounding.
const _CANCELLED = 16

# Above how much of the accuracy asked for a residual shows a solution to be
# lost.
const _LOST = 16

# The most rounds of refinement of one solution, and in each the most
# polishes: beside a solution that is zero these would halve the errors
# without end, in a type whose numbers do not run out.
const _EXTENDED_ROUNDS = 20

# The share of its solution that a solve in single precision may leave along
# the stiff directions, ε‖A‖/d, before the solve in double takes its place
# at once; and what a polish leaves of the errors, relative, before another
# gains nothing.
const _POLISHED_LOSS = 1 / 64

# How much arithmetic a solve of the whole quadratic in an extended type
# that the hardware does not have may take, in multiplications
# (`_extendedWork`), where the refinement does not reach.
const _EXTENDED_WORK = 2^23

# How far the terms of the solutions X cancel, by what the diagonal leaves
# of them in x: for each group the norm of D⁻¹U_gc_g, with
# c_g = C_g(U_gᴴx + β_g) (without β for the fields of `solve(q, W)`:
# `offsets` false), as if its columns were orthogonal, over what holds x
# against it, ‖x‖ + ‖D⁻¹rhs‖ on the rows of the blocks that the group
# reaches (on the others a light one would hide what cancels here); and the
# groups' ratios for each column of X in one, as if they were orthogonal
# too. Where nothing cancels the terms are of the size of b − Dx, and the
# ratio of order one. Each row counts by
# its own diagonal entry, with its couplings: by the largest, d, a heavy row
# would hide what cancels in the others. D⁻¹ is `lift`/d, with lift = 1 in
# the rows that are zero to d's rounding, which the groups alone hold, and d
# the weight of the lightest group where every row is, of those that hold
# anything: a group whose columns cancel each other keeps none, and to ask
# for errors below its weight would be to ask for no error at all.
#
# With the ratios: d; `light`, how much lighter than d the rows are where a
# column lies, for the column that lies on the lightest; the groups that are
# not equalities, `soft`; and for `_stiffNegative` the `lengths`
# √(d·uᴴD⁻¹u) of each one's columns and its weight against d, ‖UCUᴴ‖_F on
# orthogonal columns of these lengths. Nothing where no terms may cancel
# (`_mayCancel`), and with rule parts, whose errors the extended type does not
# reach. With `whole` for the terms of a single group too, and with the
# `shares`: for each column of X the size of all that x is the sum of,
# ‖D⁻¹rhs‖ and the terms, over ‖x‖, which the rounding of a solution, or of
# its errors, is to be multiplied with where it is asked against x alone.
function _cancellation(q::Quadratic, X::AbstractMatrix, rhs::AbstractMatrix,
                       offsets::Bool, whole::Bool = false
                       )::Union{Nothing, NamedTuple}
    (q.rules === nothing && q.lowRank !== nothing &&
     (whole || _mayCancel(q))) || return nothing
    isMixed(q) && return _cancellation(_realification(q; phases = false), X,
                                       rhs, offsets, whole)
    soft = [group for group in q.lowRank if !group.hard]
    isempty(soft) && return nothing
    rows = _pointwiseRows(q)
    d = _maxAbs(rows)
    lift = ifelse.(rows .> eps(typeof(d)) * d, d ./ rows, one(d))
    parts = _tuplesOnHost(map(soft) do group
        ofRows(Y)::AbstractVecOrMat = _supportRows(Y, q.layout, group.support)
        ζ = _measure(q.layout, group, X)
        offsets && (ζ = ζ .+ group.β)
        onRows = ofRows(lift)
        lengths² = _columnSums(_liftedLength, onRows, group.U)
        (lengths², _columnSums(_liftedSquare, onRows, group.U),
         multiply(group.C, ζ),
         sum(reshape(lengths², :, 1) .* abs2.(group.C) .* lengths²;
             dims = (1, 2)),
         _columnSums(_liftedSquare, onRows, ofRows(rhs)),
         _columnSums(abs2, ofRows(X)))
    end)
    weights = [sqrt(only(part[4])) for part in parts]
    if iszero(d)
        heaviest = maximum(weights)
        d = minimum(filter(>(eps(typeof(d)) * heaviest), weights);
                    init = heaviest)
    end
    ratios = map(sqrt, sum(parts) do (_, reach², c, _, rhs², x²)
        [iszero(t²) ? zero(t²) : t² / (d * sqrt(h²) + sqrt(r²))^2
         for (t², h², r²) in zip(vec(reach² * abs2.(c)), x², rhs²)]
    end)
    light = maximum(parts) do (lengths², reach²)
        maximum(iszero(l²) ? one(d) : r² / l²
                for (l², r²) in zip(lengths², reach²); init = one(d))
    end
    shares = nothing
    if whole
        terms² = sum(vec(part[2] * abs2.(part[3])) for part in parts)
        rhs², x² = _tuplesOnHost([(_columnSums(_liftedSquare, lift, rhs),
                                   _columnSums(abs2, X))])[1]
        shares = [iszero(t² + r²) ? zero(t²) :
                  (sqrt(t²) + sqrt(r²)) / (d * sqrt(h²))
                  for (t², h², r²) in zip(terms², x², rhs²)]
    end
    return (; ratios, shares, d, light, soft,
            lengths = [sqrt.(vec(part[1])) for part in parts], weights)
end

# Whether terms of two groups of q, on their columns' bases, may cancel: where
# two reach a block in common. In a row that one group alone reaches its term
# is b − Dx, which holds x. An equality group counts as one, since its
# multipliers may hold a stiff column in its span, but not beside a group with
# all of its blocks, in its field: that one's columns are apart from the
# equalities' (`_equalitiesBeside`).
function _mayCancel(q::Quadratic)::Bool
    groups = q.lowRank
    on = zeros(Int, blockCount(q.layout))            # the group on each block
    for (g, group) in enumerate(groups)
        group.hard && continue
        all(k -> iszero(on[k]), group.support) || return true
        on[group.support] .= g
    end
    for equalities in groups
        equalities.hard || continue
        g = on[first(equalities.support)]
        all(k -> on[k] == g, equalities.support) || return true
        iszero(g) || eltype(groups[g]) === eltype(equalities) || return true
    end
    return false
end

_liftedLength(lift::Real, u::Number)::Real = lift * abs2(u)
_liftedSquare(lift::Real, u::Number)::Real = abs2(lift * u)

# The largest of the ratios that `_cancellation` found, zero where nothing.
_largestRatio(::Nothing)::Float64 = 0.0
_largestRatio(found::NamedTuple)::Float64 =
    Float64(maximum(found.ratios; init = 0))

# The right-hand side of solve(q) as `_cancellation` weighs it, b with the
# diagonal's offsets, as a matrix: zeros where there is none.
function _linearColumn(q::Quadratic)::AbstractMatrix
    b = _explicitLinear(q)
    return b === nothing ? _zerosLike(_prototype(q), eltype(q), q.n, 1) :
           _asMatrix(b)
end

# Whether a solve's `details` say that its refinement left a solution
# unsettled, for the status `:unsettled`.
_leftUnsettled(details::NamedTuple)::Bool =
    haskey(details, :refinement) && details.refinement.outcome === :unsettled

# The solutions X of a direct solve, those whose terms cancel refined, in
# place (the comment above): X as `setup` solved them, the setup of q, the
# solved form of `given`, for the right-hand sides `rhs` (b for solve(q), with
# Wmatrix nothing, and else the fields' own), and `accuracy` what is asked of
# them, relative (nothing: the working precision), for which a type wider
# than the hardware's has digits to spare: there they are refined where the
# terms would take those as well. Each round takes the error in twice the
# working precision to a correction by the setup (with the wall's span its
# part too, which an error in the working precision could not give,
# `_setupCorrection!`), in two passes, the second with the columns' forces
# taken off (`_borderedSolve!`), since one would leave up to ε‖A‖/d of it
# along the stiff directions; after a polish of the error's part along those
# where the setup's systems lose it all the same. The solutions that the
# rounds do not settle are the whole quadratic's in the extended type
# (`_solvedInExtended`), if that costs little; so are, at once, those of
# single precision whose solves leave that much, since the solve in double
# costs about two of its own. An extended solve hands on what it does not
# settle in its turn, and one in BigFloat keeps it: the types end there, and
# a quadratic that is singular in every one would settle in none.
#
# Beside a stiff core of negative sign (`_stiffNegative`) every solution is
# refined, whatever its terms: others must outweigh that core where A is
# definite, and where the working precision keeps nothing of what they leave
# the solution holds their column as if it were stiff, and its terms there,
# which are small then, do not show it. So is every one where the solves may
# leave all of it along the stiff directions, ε‖A‖/d above one: what they lose
# of the rest there does not show in the terms either.
#
# And so is every one whose `residuals` show it to be lost, beside a single
# group too, whose terms are not looked at otherwise. (A small residual says
# that x is right for the right-hand side as it is rounded: along stiff
# columns alone, where x is as much smaller as they are stiff, its error may
# still be as large as itself. What is refined is asked against x alone, and
# so is what an extended solve returns, where the rounding of the terms and
# the right-hand side, their `shares`, sends to the refinement as well.)
#
# Returns nothing where nothing cancels, and else what `SolveResult` states:
# the rounds and products taken and `details.refinement`, the largest
# cancellation, the rounds, and what came of it: `:settled`, as right as the
# working precision is on a quadratic whose terms do not cancel, `:extended`,
# solved in the extended type and held to the same (`_refinedColumn`), or
# `:unsettled`, as near as the rounds brought it; with the extended solve's
# count and status where the setup's count is open (`counted`).
function _refineCancelled!(X::AbstractMatrix, setup, method::DirectSolve,
                           q::Quadratic, given::Quadratic,
                           rhs::AbstractMatrix, Wmatrix,
                           workspace::Workspace,
                           accuracy::Union{Nothing, Real},
                           residuals::Vector{<:Real}
                           )::Union{Nothing, NamedTuple}
    RealT = real(eltype(X))
    asked = something(accuracy, eps(RealT))
    lost = residuals .> _LOST * asked
    found = _cancellation(q, X, rhs, Wmatrix === nothing,
                          accuracy !== nothing || any(lost))
    if found === nothing
        any(lost) || return nothing
        refinement = (; cancellation = 0.0, rounds = 0, outcome = :unsettled)
        return (; rounds = 0, products = 0, counted = nothing,
                details = (; refinement))
    end
    # An extended solve's are asked against x alone, where the working
    # precision's stand for b as it is rounded; and every one of them in a
    # type that has the digits for all of their errors, in that type. (Cores
    # that cancel lose the square of their weight in the bordered system, and
    # the terms show the weight: a solution whose terms leave the type its
    # digits may be off too.)
    accuracy === nothing || (lost .|= eps(RealT) .* found.shares .> asked)
    spare = accuracy !== nothing && !(RealT <: Base.IEEEFloat)
    accuracy = asked
    cancelled = spare ? max(_CANCELLED, accuracy / eps(RealT)) : _CANCELLED
    negative = _stiffNegative(found)
    loss = iszero(found.d) ? zero(RealT) :
           eps(RealT) * _setupNormA(setup) * found.light / found.d
    columns = _mayCancel(q) && (negative > 0 || loss > 1) ?
              collect(axes(X, 2)) :
              findall(lost .| (found.ratios .> cancelled))
    TE = _extendedType(eltype(X))
    spare && ((columns, TE) = (collect(axes(X, 2)),
                               isempty(columns) ? eltype(X) : TE))
    isempty(columns) && return nothing
    goesOn = !(spare && RealT <: BigFloat)
    # Compiled when a solve first comes to it and never inferred for a
    # caller's, as `_countBelow` (src/solve/direct/shifts.jl): behind it is the
    # whole solve in the extended type, which few solves need.
    refine = Base.inferencebarrier(_refineColumns!)
    return refine(X, setup, method, q, given, Wmatrix, workspace, accuracy,
                  found, negative, loss, columns, TE, goesOn)::NamedTuple
end

# The `columns` of X that `_refineCancelled!` refines, with their errors in
# the type TE, for what `_cancellation` `found`, the weight `negative` of
# `_stiffNegative` and the share `loss` = ε‖A‖/d that the solves leave; those
# that the rounds do not settle solved in the extended type where the solve
# `goesOn` to it.
function _refineColumns!(X::AbstractMatrix, setup, method::DirectSolve,
                         q::Quadratic, given::Quadratic, Wmatrix,
                         workspace::Workspace, accuracy::Real,
                         found::NamedTuple, negative::Real, loss::Real,
                         columns::Vector{Int}, ::Type{TE}, goesOn::Bool
                         )::NamedTuple where {TE}
    (; ratios) = found
    d = found.d / found.light            # where the terms are
    T = eltype(X)
    RealT = real(T)
    host = _movedTo(T[], given)
    W = Wmatrix === nothing ? nothing : Array(Wmatrix)
    # A⁻¹R by the setup in two passes, on the host; nothing where it breaks
    # down.
    function solved(R::Matrix)::Union{Nothing, Matrix}
        E = _onDeviceOf(X, R)
        Δ = _scratch(workspace, :extendedCorrection, E, _setupEltype(setup, E),
                     size(E)...)
        try
            _setupSolve!(Δ, setup, q, E, false, workspace; again = true)
        catch err
            err isa SingularException || rethrow()
            return nothing
        end
        return Array(Δ)
    end
    atOnce = _extendedType(RealT) === Float64 &&
             (negative > 0 || loss > _POLISHED_LOSS)
    unsettled = atOnce ? columns : Int[]
    exact = atOnce ? nothing :
            _extendedErrors(host, T, TE, W === nothing,
                            max(maximum(view(ratios, columns)), negative),
                            accuracy)
    seesAll = !atOnce && _seesAll(setup)
    rounds = products = 0
    left = atOnce ? Int[] : columns
    if seesAll && length(left) > 1
        many, left = left, Int[]
        for some in Iterators.partition(many, max(1, _TOGETHER ÷ size(X, 1)))
            refined = _refinedTogether(exact, Array(X[:, some]),
                                       W === nothing ? nothing : W[:, some],
                                       d, accuracy, solved)
            rounds = max(rounds, refined.rounds)
            products += refined.products
            (; settled) = refined
            _copyColumns!(X, some[settled], refined.X[:, settled])
            append!(left, some[.!settled])
        end
    end
    for k in left
        refined = _refinedColumn(exact, Array(view(X, :, k:k)),
                                 W === nothing ? nothing : W[:, k:k], d,
                                 accuracy, seesAll, solved)
        rounds = max(rounds, refined.rounds)
        products += refined.products
        refined.settled || push!(unsettled, k)
        view(X, :, k:k) .= _onDeviceOf(X, _roundedTo(T, refined.x))
    end
    outcome, counted = isempty(unsettled) ? :settled : :unsettled, nothing
    if !isempty(unsettled) && goesOn
        # (Compiled in its turn when a refinement first comes to it.)
        extended = Base.inferencebarrier(_solvedInExtended)
        whole = extended(method, setup, given, host,
                         W === nothing ? nothing : W[:, unsettled],
                         RealT)::Union{Nothing, NamedTuple}
        if whole !== nothing
            _copyColumns!(X, unsettled, whole.X)
            (; outcome, counted) = whole
        end
    end
    refinement = (; cancellation = _largestRatio(found), rounds, outcome)
    return (; rounds, products, counted, details = (; refinement))
end

# The weight against d of the heaviest group that `_cancellation` found with a
# direction below −d/√ε, from where on a core of the opposite sign can leave
# less of it than the working precision holds; zero where there is none. By a
# Cholesky factorization of the core on its columns' lengths, shifted, on the
# host, for the groups that are heavy enough.
function _stiffNegative((; d, soft, lengths, weights)::NamedTuple)::Real
    iszero(d) && return d
    stiff = d / sqrt(eps(typeof(d)))
    return maximum(zip(soft, lengths, weights);
                   init = zero(d)) do (group, lengths, weight)
        weight > stiff || return zero(d)
        C = Array(group.C) .* lengths .* transpose(lengths)
        return isposdef(Hermitian(C + stiff * I)) ? zero(d) : weight / d
    end
end

# The columns of `whole`, on the host, into those of X.
function _copyColumns!(X::AbstractMatrix, columns, whole::Matrix)::Nothing
    for (i, k) in enumerate(columns)
        view(X, :, k:k) .= _onDeviceOf(X, _roundedTo(eltype(X),
                                                     whole[:, i:i]))
    end
    return nothing
end

# The solutions X of a direct solve whose small system is singular in the
# working precision (`setup`, of `given`'s solved form q) while A's counts
# find A itself not to be, or, in single precision, leave that open
# (`_isOpen`): beside stiff columns that depend on each other across groups
# the cores' inverses are lost in the columns' Gram matrix from a stiffness
# of 1/ε. They are those of the solve in the extended type, if it costs
# little, stated as the refinement's (`_refineCancelled!`); nothing where
# there is none or A is singular there too, with rule parts, or in a type
# that the hardware does not have (a system that is singular in every type
# would end nowhere).
function _solveBrokenDown!(X::AbstractMatrix, setup, method::DirectSolve,
                           q::Quadratic, given::Quadratic,
                           rhs::AbstractMatrix, Wmatrix
                           )::Union{Nothing, NamedTuple}
    T = eltype(X)
    open = _isOpen(setup)
    (method.refinementSteps > 0 && q.rules === nothing &&
     real(T) <: Base.IEEEFloat &&
     (!open || _extendedType(real(T)) === Float64)) || return nothing
    # (Compiled when a solve first comes to it, as in `_refineCancelled!`.)
    solved = Base.inferencebarrier(_solvedInExtended)
    whole = solved(method, setup, given, _movedTo(T[], given),
                   Wmatrix === nothing ? nothing : Array(Wmatrix),
                   real(T))::Union{Nothing, NamedTuple}
    (whole === nothing || open && whole.counted === nothing) && return nothing
    _copyColumns!(X, axes(X, 2), whole.X)
    found = _cancellation(q, X, rhs, Wmatrix === nothing)
    refinement = (; cancellation = _largestRatio(found), rounds = 0,
                  whole.outcome)
    return (; rounds = 0, products = 0, whole.counted,
            details = (; refinement))
end

# Whether a setup's solves see every direction of A: where the working
# precision resolves its bordered systems, as its count says that was
# certified in that precision, and else their inverses. (Beside a border the
# count is of other matrices than the solves', `_arrowCount`, but with a
# bound on what the chunks' terms round off, which the solves' have too.)
_seesAll(setup)::Bool =
    setup.negativeCount !== nothing && _setupReformations(setup) == 0 ||
    _isResolved(setup)

# Whether the counts of a setup leave open whether A is singular.
_isOpen(setup)::Bool =
    setup.negativeCount === nothing || setup.status === :singular

# How many rounds solutions are refined together by, and how many numbers
# they have at most.
const _TOGETHER_ROUNDS = 3
const _TOGETHER = 2^18

# The solutions X refined together by the first rounds of `_refinedColumn`,
# without its polishes, each settled as it does there: for a setup whose
# solves see every direction, where nearly all settle so and the products
# and solves of many columns cost a fraction of as many of one. Returns them
# in the extended type, the rounds and products, and which `settled`: the
# others are for that function to refine from where they came, as is one that
# may vanish.
function _refinedTogether(exact::NamedTuple, X::Matrix{T}, W, d::Real,
                          accuracy::Real, solved)::NamedTuple where {T}
    (; onto, TE) = exact
    ε = real(TE)(accuracy)
    of(Y, on) = Y === nothing ? nothing : Y[:, on]
    wide = W === nothing ? nothing : _extended(() -> TE.(W), T)
    Z = _extended(() -> onto(TE.(X)), T)
    settled = falses(size(X, 2))
    left = findall(.!exact.mayVanish(Z, W))
    rounds = products = 0
    while !isempty(left) && rounds < _TOGETHER_ROUNDS
        start = Z[:, left]
        E = exact.errors(start, of(wide, left))
        products += length(left)
        Δ = solved(_roundedTo(T, E))
        Δ === nothing && break
        rounds += 1
        now = _extended(T) do
            next = Z[:, left] = onto(start .+ TE.(Δ))
            arrived = 16 .* _columnNorms(next .- start) .<=
                      ε .* _columnNorms(next)
            any(arrived) || return arrived
            shares = exact.shares(start, of(W, left))
            return arrived .& (eps(real(TE)) .* shares .<= ε) .&
                   (4 * eps(real(T)) .* _columnNorms(E) .<=
                    d * ε .* _columnNorms(start))
        end
        settled[left[now]] .= true
        left = left[.!now]
    end
    return (; X = Z, rounds, products, settled)
end

# One solution x (n × 1, on the host) of a quadratic, or of it and the field
# w, refined to the relative `accuracy` with its errors in twice the working
# precision (`exact`, `_extendedErrors`), and carried there: x + A⁻¹e by
# `solved`, a solve in the working precision, for the error e at x.
#
# A round's step, all that its polishes and its solve move, is the error of
# the iterate that it starts from, as far as they are right, and what it
# leaves of that shows in the next step alone: no ratio of the steps before
# says it, since the solves hold the error's parts differently well, and the
# first step may be a part that they take out at once. So the steps have
# arrived where the last one is itself below a sixteenth of what is asked of
# the solution, which is then right to that wherever a round takes a
# sixteenth of the error out; and it has settled where they have, if the
# setup's solves see every direction of A (`seesAll`, `_seesAll`) and the
# errors that the last one starts from are below d‖x‖/4. Those are rounded
# to the working precision for it, and their part along columns stiffer than
# 1/ε² may be so much larger than the rest that this rounding hides an error
# in the other directions, which no step shows then. A solve that does not
# see a direction, as cores that cancel make it, takes small steps whatever
# it leaves along it, and the errors alone show that: measured there, at the
# iterate that the last solve starts from or after it, they must then be
# below a quarter of what is asked times d. The solution is then
# that of a quadratic as near the given one as this is to d, which is what
# the working precision gives where nothing cancels: along a direction that A
# holds by λ < d it may be off by up to d/(4λ) times what is asked. (Asked of
# every solution, that would hold the errors' part along the stiff directions
# to it as well, which moves the solution by nothing and may be below what
# twice the precision resolves.) And the errors have to show what is asked,
# all else being a chance: the rounding of what they are the sum of
# (`exact.shares`) must be below it. A solution along stiff columns alone is
# as much smaller than its right-hand side as they are stiff, and beside
# columns stiffer than 1/ε its other parts are lost there. A solution that
# is zero, the equalities taking all of its right-hand side, is returned as
# that: of what a solve leaves in its place no digit is right against
# itself, in any type (`exact.vanishes`).
#
# The rounds go on while the steps shrink to half or less, or the errors do.
# A solve that does not see every direction loses its digits to the errors'
# part along the stiff ones, whose small system has few left where columns
# depend on each other or none where cores cancel: there, and once neither
# steps nor errors shrink, polishes take that part out first (`_polished`),
# one after another while they halve the errors. Where neither shrinks under
# the polish too, the solution is the iterate before the least step, once the
# steps have shrunk at all, and otherwise as it came. Returns it in the
# extended type, the rounds and products, and whether it settled.
function _refinedColumn(exact::NamedTuple, x::Matrix{T}, w, d::Real,
                        accuracy::Real, seesAll::Bool, solved
                        )::NamedTuple where {T}
    (; onto, TE) = exact
    ε = real(TE)(accuracy)
    wide = w === nothing ? nothing : _extended(() -> TE.(w), T)
    small(z, e, bound = ε)::Bool =
        _extended(() -> 4 * norm(e) <= d * bound * norm(z), T) &&
        _extended(() -> eps(real(TE)) * only(exact.shares(z, w)) <= ε, T)
    shown = seesAll ? _extended(() -> ε / eps(real(T)), T) : ε
    z = best = _extended(() -> onto(TE.(x)), T)
    exact.vanishes(z, w, wide) &&
        return (; x = zero(z), rounds = 0, products = 1, settled = true)
    last = least = lastLeft = typeof(ε)(Inf)
    rounds = products = 0
    settled = arrived = shrinks = shrunk = false
    polishes = !seesAll
    while !settled && rounds < _EXTENDED_ROUNDS
        start, e::Matrix = z, exact.errors(z, wide)
        products += 1
        settled = arrived && small(z, e)
        settled && break
        for _ in 1:(polishes ? _EXTENDED_ROUNDS : 0)
            before = e
            z, e, taken = _polished(T, exact, wide, z, e)
            products += taken
            _extended(T) do
                2 * norm(e) <= norm(before) &&
                    norm(e) > _POLISHED_LOSS * d * norm(z)
            end || break
        end
        Δ = solved(_roundedTo(T, e))
        Δ === nothing && break
        next = _extended(() -> onto(z .+ TE.(Δ)), T)
        rounds += 1
        step, level, left = _extended(T) do
            norm(next .- start), ε * norm(next), norm(e)
        end
        isfinite(step) || break
        shrinks = 0 < 2 * step <= last && rounds > 1
        shrunk |= shrinks
        shrunk && step < least && ((best, least) = (start, step))
        moves = shrinks || 2 * left <= lastLeft
        arrived = 16 * step <= level
        settled = arrived && small(z, e, shown)
        if !settled && !moves
            polishes && break
            polishes = true
        end
        z, last, lastLeft = next, step, left
    end
    return (; x = settled || shrinks && rounds == _EXTENDED_ROUNDS ? z : best,
            rounds, products, settled)
end

# The solution z with the errors e, both in the extended type of T (`exact`;
# `wide` its field in that type, or nothing), corrected along the stiff
# directions (`_conjugateResiduals`), its errors and the products with A
# taken: by products in the working precision, and, where these do not halve
# the errors, as where cores that cancel leave them nothing, in the extended
# type; z and e as they are where neither does.
function _polished(::Type{T}, exact::NamedTuple, wide, z::Matrix, e::Matrix
                   )::Tuple{Matrix, Matrix, Int} where {T}
    (; errors, onto, inWorking, times) = exact
    products = Ref(0)
    for (product, r) in ((inWorking, _roundedTo(T, e)), (times, e))
        counted(V)::Matrix = (products[] += 1; product(V))
        y = _extended(() -> _conjugateResiduals(counted, r,
                                                _STIFF_POLISH_STEPS), T)
        y === nothing && continue
        next = _extended(() -> onto(z .+ eltype(z).(y)), T)
        left = errors(next, wide)
        products[] += 1
        _extended(() -> 2 * norm(left) <= norm(e), T) &&
            return next, left, products[]
    end
    return z, e, products[]
end

# For solutions of `host` in the type TE (n × 1, on the host), the extended
# type of the working type T or T itself, with its `offsets` or of it and
# fields, what a refinement asks of them, as functions made once for all of
# them: their errors, for the field `wide` in that type or nothing, on the
# directions of the equalities; the map `onto` the equalities; the products
# of A with vectors on those directions, in the working precision
# (`inWorking`) and in TE (`times`); for the fields W in the working type or
# nothing, the `shares` of what the errors are the sum of (`_cancellation`);
# and whether one solution `vanishes`, asked of those that are small against
# their right-hand sides (`mayVanish`): where nothing is left of the errors
# at zero on the directions of the equalities, these without offsets
# (`_vanishesOnto`). The
# terms of a core far heavier than the rest are taken apart in the errors
# where, cancelling by `ratio`, their rounding would reach the `accuracy`
# asked for even so (`_heavyBlocks`).
function _extendedErrors(host::Quadratic, ::Type{T}, ::Type{TE},
                         offsets::Bool, ratio::Real, accuracy::Real
                         )::NamedTuple where {T, TE}
    RE = real(TE)
    working = _rowsProjector(host)
    TH = TE === T ? eltype(host) : _extendedType(eltype(host))
    along = working === nothing ? nothing :
            _extended(() -> _projectorIn(TH, working), T)
    plain = _realification(host; phases = false)
    heavy = 8 * RE(ratio) * eps(RE) > accuracy ? _heavyBlocks(plain, 32) :
            nothing
    errors(z, wide)::Matrix = _extended(T) do
        _ontoEqualities!(first(_refinedErrors(plain, heavy, z, wide)), along,
                         false)
    end
    onto(z)::Matrix = _ontoEqualities!(z, along, offsets)
    inWorking(V)::Matrix = _ontoEqualities!(applyA!(similar(V), host, V),
                                            working, false)
    times(V)::Matrix = _extended(T) do
        _ontoEqualities!(applyA!(similar(V), plain, V), along, false)
    end
    linear = offsets ? _linearColumn(plain) : nothing
    function shares(Z, W)::Vector
        found = _cancellation(plain, _roundedTo(T, Z), something(W, linear),
                              offsets, true)
        return found === nothing ? zeros(real(T), size(Z, 2)) : found.shares
    end
    through = along === nothing || !offsets ||
              all(iszero, _equalityOffsets(along))
    # (A share is zero under the type's range.)
    mayVanish(Z, W)::BitVector =
        through .& .!(0 .< sqrt(eps(real(T))) .* shares(Z, W) .< 1)
    vanishes(z, w, wide)::Bool = only(mayVanish(z, w)) && _extended(T) do
        _vanishesOnto(first(_refinedErrors(plain, heavy, zero(z), wide)),
                      along)
    end
    return (; TE, errors, onto, inWorking, times, shares, mayVanish, vanishes)
end

# The errors of solve(q) at X (n × 1), where the arguments of q's stiff
# columns vanish (`held`, `_stiffHeldSolve!`), into R, from `given`, the
# quadratic whose solved form q is, in twice the working precision and
# rounded once, where its terms there cancel by `ratio` (`_cancellation`). X
# rounds, and its error along the stiff columns is as stiff: rounded with
# the rest it would take the rest's digits. So X is first corrected along
# them by their own system, until what the errors hold along them is no
# more than the rest of them.
function _errorsWhereCancelled!(R::AbstractMatrix, X::AbstractMatrix,
                                held::NamedTuple, given::Quadratic,
                                ratio::Real)::Nothing
    T = eltype(X)
    TE = _extendedType(T)
    host = _movedTo(T[], given)
    (; errors, onto) = _extendedErrors(host, T, TE, true, ratio, eps(real(T)))
    x, r = _extended(T) do
        Z, Ztilde = TE.(Array(held.stiff.Z)), TE.(Array(held.Ztilde))
        z = onto(TE.(Array(X)))
        r = errors(z, nothing)
        t = Ztilde' * r
        stiffPart = norm(Z * t)
        for _ in 1:_EXTENDED_ROUNDS
            2 * stiffPart^2 > norm(r)^2 || break
            zNext = onto(z .+ Ztilde * TE.(held.E \ T.(t)))
            rNext = errors(zNext, nothing)
            t = Ztilde' * rNext
            previous, stiffPart = stiffPart, norm(Z * t)
            2 * stiffPart <= previous || break
            z, r = zNext, rNext
        end
        z, r
    end
    copyto!(X, _roundedTo(T, x))
    copyto!(R, _roundedTo(eltype(R), r))
    return nothing
end

# The solutions X of q, or of q and the fields W (on the host), with every
# step of the solve in the extended type of RealT, on the host, and the
# wall's span eliminated where `setup`, that of the solve by `method` in the
# working precision, has one; nothing where the hardware does not have that
# type and the solve would take more than `_EXTENDED_WORK`, or where it breaks
# down. In single precision that is a solve in double, on q's device, which
# is refined in turn as any solve in double, to an eighth of single precision's
# rounding: what its terms lose is more than their size says where columns of
# two groups are nearly equal. Where the setup's counts leave A open
# (`_isOpen`), `counted` is the extended solve's count with its status, by the
# method's own window about zero, and nothing where that count is open too.
function _solvedInExtended(method::DirectSolve, setup, q::Quadratic,
                           host::Quadratic, W, ::Type{RealT}
                           )::Union{Nothing, NamedTuple} where {RealT}
    Z = _spanColumns(setup)
    native = _extendedType(RealT) === Float64
    native || _extendedWork(_realification(host), Z) <= _EXTENDED_WORK ||
        return nothing
    open = _isOpen(setup)
    ε = eps(RealT)                # (BigFloat's at the precision outside)
    return _extended(RealT) do
        wide = _inPrecision(_extendedType(eltype(host)), native ? q : host)
        solved = _solvedForm(wide)
        TE = W === nothing ? eltype(wide) :
             promote_type(eltype(wide), _extendedType(eltype(W)))
        X = similar(_prototype(wide), TE, wide.n,
                    W === nothing ? 1 : size(W, 2))
        fields = W === nothing ? nothing : _onDeviceOf(X, TE.(W))
        within = DirectSolve(eltype(wide); method.singularTolerance,
                             statusCounts = method.statusCounts && open)
        x, Y = W === nothing ? (X, nothing) : (nothing, X)
        wall = Z === nothing ? nothing :
               _onDeviceOf(X, eltype(solved).(Array(Z)))
        results = _directSolves!(x, Y, solved, fields, within, Workspace(),
                                 Workspace(), nothing; wall, given = wide,
                                 accuracy = ε / 8)
        (; negativeCount, status, details) = something(results[1], results[2])
        x = Array(X)
        all(isfinite, x) || return nothing
        (; X = x, outcome = _leftUnsettled(details) ? :unsettled : :extended,
         counted = open && negativeCount !== nothing ?
                   (; negativeCount, status) : nothing)
    end
end

# The solve of q, or of q and the fields W, by conjugate gradients in double
# where the single precision's loses its digits to terms that cancel, or to
# stiff columns that it cannot hold: by `method`, the resolutions of its own
# tests those of double, with the wall's span Z and the directions
# `deflation` that the caller names. Its result, stating in
# `details.refinement` how far its terms cancel and that it was made so, as
# the direct method's does. (An iteration costs about two, and a solve whose
# iteration is refined would take one more for each round.)
function _solvedInDouble(method::ConjugateGradient, q::Quadratic, W, Z,
                         deflation)::SolveResult
    wide(A) = A === nothing ? nothing : _copyAs(_extendedType(eltype(A)), A)
    fine = 100 * eps()
    within = _withFields(
        method; coreTolerance = min(method.coreTolerance, fine),
        curvatureTolerance = min(method.curvatureTolerance, fine))
    q, W = _inPrecision(_extendedType(eltype(q)), q), wide(W)
    solved = _solveEntry(q, W, within, Workspace(), wide(deflation), nothing,
                         wide(Z))
    found = _cancellation(q, _asMatrix(solved.x),
                          W === nothing ? _linearColumn(q) : W, W === nothing)
    refinement = (; cancellation = _largestRatio(found), rounds = 0,
                  outcome = :extended)
    return _withFields(solved; details = merge(solved.details,
                                               (; refinement)))
end

# A count of the multiplications of a direct solve of q (of a mixed one, that
# of its realification): the small system's formation and factorization, and
# for a wall's span with the basis Z the products of its part, which are in
# twice that precision again: some ten products with A, each multiplication
# worth eight.
function _extendedWork(q::Quadratic, Z)::Int
    p = q.lowRank === nothing ? 0 : _rank(q.lowRank)
    d = q.D === nothing ? nothing : real.(q.D.diag)
    small = d === nothing ? q.n :
            count(<=(sqrt(eps(eltype(d))) * _maxAbs(d)), abs.(d))
    largest = q.pointwise === nothing ? 1 : q.pointwise.largest
    K = Z === nothing ? 0 : size(Z, 2)
    return q.n * (p^2 + largest^2 + 80 * K * (p + K)) + (p + small + K)^3
end

# The basis of the span that a setup eliminates, or nothing.
_spanColumns(setup)::Nothing = nothing
_spanColumns(setup::_WallSetup)::AbstractMatrix = setup.span.Z

# q with its numbers in the element type TE of wider precision, exactly, and
# its structures shared (as `copy` shares them). Without rule parts.
function _inPrecision(::Type{TE}, q::Quadratic)::Quadratic{TE} where {TE}
    wide(X)::AbstractArray =
        _copyAs(eltype(X) <: Complex ? complex(real(TE)) : real(TE), X)
    groups = q.lowRank === nothing ? nothing :
             _groupVector([begin
                               U = wide(group.U)
                               LowRank{eltype(U)}(_GivenParts(), U,
                                                  wide(group.β),
                                                  wide(group.C), group.support,
                                                  group.hard)
                           end for group in q.lowRank])
    couplings = q.couplings === nothing ? nothing :
                [_coupling(x.k, x.l, x.rows, x.cols, wide(x.ξ), x.globalRows,
                           x.globalCols, x.ports) for x in q.couplings]
    offsets = q.offsets === nothing ? nothing :
              [OffsetDiagonal(wide(part.d), wide(part.o), part.support)
               for part in q.offsets]
    return Quadratic{TE}(q, q.c, q.b === nothing ? nothing : wide(q.b),
                         q.D === nothing ? nothing : Diagonal(wide(q.D.diag)),
                         groups, couplings, offsets, nothing)
end

# =============================================================================
# The extended type
# =============================================================================

# Twice the working precision, where the package has it: Float64 for Float16
# and Float32, Double64 for Float64, BigFloat beyond, and for BigFloat
# itself BigFloat at twice the precision in force (`_extended`).
_extendedType(::Type{<:Union{Float16, Float32}})::Type = Float64
_extendedType(::Type{Float64})::Type = Double64
_extendedType(::Type{<:AbstractFloat})::Type = BigFloat
(_extendedType(::Type{Complex{T}})::Type) where {T} =
    Complex{_extendedType(T)}

# f(), the computations in the extended type, at twice BigFloat's precision
# where the working type is BigFloat: a BigFloat rounds to the precision in
# force where it is computed, so at its own the extended residual would be
# mostly its rounding, and a refined bound fall below what it bounds. The
# values come back at that precision; the working type's are taken from
# them outside (`_upperBound`), and the solves in working precision run
# outside too. Any other type is its own extended type's: f() as it is.
_extended(f, ::Type{T}) where {T} =
    real(T) <: BigFloat ? setprecision(f, BigFloat, 2 * precision(BigFloat)) :
                          f()

# X, computed in the extended type, in the working type T. (A BigFloat made of
# another rounds to the precision in force; a complex number of two keeps
# them as they are.)
_roundedTo(::Type{T}, X::AbstractArray) where {T} = T.(X)
_roundedTo(::Type{Complex{BigFloat}}, X::AbstractArray) =
    complex.(BigFloat.(real.(X)), BigFloat.(imag.(X)))

# A bound computed in the extended type, in the working type RealT without
# rounding down: RealT's nearest value, or the next one up where that lies
# below the bound, compared after converting it back to the extended type
# (DoubleFloats compares a Double64 with a BigFloat in Double64). A Double64's
# next value steps its low word, by more than its rounding from BigFloat.
# Rounded to nearest, a refined bound tight to less than half an ulp would
# fall below what it bounds (developer notes §1, "Into the working type").
function _upperBound(::Type{RealT}, x::Real)::RealT where {RealT <: Real}
    r = RealT(x)
    return typeof(x)(r) < x ? nextfloat(r) : r
end

# =============================================================================
# A solution's errors in the extended type
# =============================================================================

# The errors W − AX of a refinement, or b − … for W = nothing, as
# `_solveErrors!` forms them, in X's type on the host, with the terms of the
# heavy blocks (`_heavyBlocks`; none for `heavy` = nothing) taken apart: the
# rest's by `_solveErrors!`, theirs by `_addHeavyTerms!`. Returns the errors
# and, column by column, the scale of the heavy terms' rounding (zeros
# without them).
function _refinedErrors(host::Quadratic, heavy::Union{Nothing, NamedTuple},
                        X::Matrix, W)::Tuple{Matrix, Vector}
    E = zeros(eltype(X), size(X))
    heavy === nothing &&
        return _solveErrors!(E, host, X, W), zeros(real(eltype(X)), size(X, 2))
    _solveErrors!(E, heavy.rest, X, W)
    return E, _addHeavyTerms!(E, host.layout, heavy, X, W === nothing)
end

# The core blocks of q's factor groups that outweigh the rest of A, for the
# refinement's residuals (developer notes §1, "The extended residual's own
# rounding"). A term U C (Uᴴx + β) rounds at the size of what it sums, ε_E
# times |U||C|(|Uᴴ||x| + |β|), whatever cancels in it: a block of a core far
# heavier than the rest of A sets the rounding of a residual it hardly
# enters (a stiff column that x is nearly orthogonal to, as at a wall's
# corner), and A⁻¹ amplifies that by up to 1/λ_min. The blocks are the
# connected components of each core's nonzero pattern (`_coreComponents`,
# src/solve/compression.jl: the sets of columns it couples), weighed by
# ‖U_J‖²_F‖C_J‖_F, a bound on their terms' norms; in descending order, the
# heavy ones are those down to the last whose weight is above `units` times
# all that is lighter with the pointwise part (`_pointwiseNorm`): the blocks
# whose own rounding, at one unit, is above the allowance of the rest
# (`units` = the certificates' `roundingUnits`; none for 0, the arithmetic
# without allowances). Returns nothing where there is none, or the
# quadratic `rest` with those blocks of its cores zero, its norm bound
# `normA`, and each heavy block as a group of its own (`group`: its columns,
# offsets and core on its group's support) with `frobenius` = ‖U_J‖_F. On
# the host, for a quadratic without rule parts or a mixed layout; its
# equality groups stay with the rest.
function _heavyBlocks(q::Quadratic{T},
                      units::Real)::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    (units > 0 && q.lowRank !== nothing && q.rules === nothing &&
     !isMixed(q)) || return nothing
    blocks = NamedTuple[]
    for (g, group) in enumerate(q.lowRank)
        group.hard && continue
        C = Array(group.C)
        squares = RealT.(_columnNorms(group.U)) .^ 2
        for columns in _coreComponents(C)
            weight = sum(view(squares, columns)) *
                     RealT(norm(view(C, columns, columns)))
            weight > 0 && push!(blocks, (; g, columns, weight,
                                         frobenius = sqrt(sum(view(
                                             squares, columns)))))
        end
    end
    sort!(blocks; by = block -> block.weight, rev = true)
    lighter = _pointwiseNorm(q)
    count = 0
    for m in length(blocks):-1:1
        blocks[m].weight > units * lighter && (count = m; break)
        lighter += blocks[m].weight
    end
    count == 0 && return nothing
    heavy = blocks[1:count]
    groups = map(enumerate(q.lowRank)) do (g, group)
        C = copy(Array(group.C))
        for block in heavy
            block.g == g && (C[block.columns, block.columns] .= 0)
        end
        LowRank{T}(_GivenParts(), group.U, group.β, C, group.support,
                   group.hard)
    end
    rest = Quadratic{T}(q, q.c, q.b, q.D, groups, q.couplings, q.offsets,
                        q.rules)
    apart = map(heavy) do block
        group = q.lowRank[block.g]
        (; group = LowRank{T}(_GivenParts(), group.U[:, block.columns],
                              group.β[block.columns],
                              Array(group.C)[block.columns, block.columns],
                              group.support, false),
         block.frobenius)
    end
    return (; rest, normA = normBound(rest), blocks = apart)
end

# The heavy blocks' terms of a refinement's errors, −Σ_J U_J C_J (U_JᴴX + β_J)
# (the offsets with `offsets`: the errors of solve(q); without, those of
# W − AX), into E, which holds the rest's (`_refinedErrors`). The
# measurements and their products with the cores are taken in BigFloat at
# twice the precision of E's type and 64 bits more, where a product of two
# of its numbers is exact, so that what cancels in them leaves the rounding
# of their values; the products with U_J are E's type's, and round at
# ‖U_J‖_F‖c_J‖, whose sum over the blocks is returned for each column of X.
function _addHeavyTerms!(E::Matrix, layout::BlockLayout, heavy::NamedTuple,
                         X::Matrix, offsets::Bool)::Vector
    TE = eltype(E)
    scales = zeros(real(TE), size(X, 2))
    for block in heavy.blocks
        (; U, β, C, support) = block.group
        c = setprecision(BigFloat, 2 * precision(real(TE)) + 64) do
            wideU = big.(U)
            wide = LowRank{eltype(wideU)}(_GivenParts(), wideU, big.(β),
                                          big.(C), support, false)
            ζ = _measure(layout, wide, big.(X))
            offsets && (ζ .+= wide.β)
            TE.(wide.C * ζ)
        end
        _addFactorProduct!(E, layout, block.group, c, -1)
        scales .+= block.frobenius .* norm.(eachcol(c))
    end
    return scales
end

# =============================================================================
# A residual's part along the stiff directions
# =============================================================================

# Conjugate residuals on M·y = r from zero, column by column, in r's element
# type on the host: `times(X)` is M·X for a Hermitian M, and for the columns
# of a subspace that M keeps where the caller projects inside it. The steps
# go on while each brings ‖r‖_F to half or less, at most `steps` of them,
# one product apiece and one more; the first is judged with the second, since
# where most of r is soft, with a small part along the stiff directions, it
# takes neither. Returns y, or nothing where the steps do not bring ‖r‖_F to
# half of what it was.
#
# What it is for: a solve through the structure in the working precision
# leaves ε‖A‖ of its solution's length as residual along a direction that
# is stiff against the rest of A (a column's weight ‖u‖²|c| far above the
# other parts': the solution's component there is small, and rounds at ε of
# its length), and a refinement through the same structure gains nothing
# there, its right-hand side cancelling along that direction. In a Krylov
# space of r each such direction is an isolated eigenvalue, which one step
# removes (developer notes §6, "A stiff direction beside the span"). The
# caller sets the precision of an extended type (`_extended`).
function _conjugateResiduals(times, r::Matrix,
                             steps::Integer)::Union{Nothing, Matrix}
    RE = real(eltype(r))
    columnDots(X, V)::Vector = [real(dot(view(X, :, k), view(V, :, k)))
                                for k in axes(X, 2)]
    ratio(a, b)::Real = iszero(b) || !isfinite(a / b) ? zero(RE) : a / b
    y = zeros(eltype(r), size(r))
    ρ, p = copy(r), copy(r)
    Bρ = times(ρ)
    Bp = copy(Bρ)
    ρBρ = columnDots(ρ, Bρ)
    initial = previous = sum(abs2, ρ)
    for step in 1:steps
        α = ratio.(ρBρ, columnDots(Bp, Bp))
        y .+= p .* transpose(α)
        ρ .-= Bp .* transpose(α)
        current = sum(abs2, ρ)
        progress = 4 * current <= previous || step == 1
        previous = current
        (progress && step < steps && !iszero(current)) || break
        Bρ = times(ρ)
        next = columnDots(ρ, Bρ)
        β = ratio.(next, ρBρ)
        ρBρ = next
        p .= ρ .+ p .* transpose(β)
        Bp .= Bρ .+ Bp .* transpose(β)
    end
    return 4 * previous <= initial ? y : nothing
end

# The most steps of conjugate residuals that a polish takes
# (`_conjugateResiduals`): one for each level of stiffness in A, of which a
# quadratic has few (an objective's column above its constraints'
# multipliers).
const _STIFF_POLISH_STEPS = 6
