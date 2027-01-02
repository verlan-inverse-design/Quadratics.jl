# The minimal eigenpair by shift-and-invert Davidson (developer notes §11):
# Davidson on full vectors, Rayleigh–Ritz with A, its directions from solves
# with A − σ through the coupled system of the direct methods, the package
# side eliminated exactly into the rule's reduced parameter ϑ_eff(σ) and the
# rule block solved by a few iterations of MINRES preconditioned with
# rulePreconditioner(rule, ϑ_eff, σ), the preconditioner of TwoPathDavidson's
# path 1. With a factorization of every rule (or without rule parts) the
# solves are exact and each shift's factorization counts: a count at a
# Rayleigh quotient less a resolved margin then closes a certified bracket.
# The type (ShiftInvertDavidson) is in src/types/.
#
# The costs, for a rule block with r ports coupled on port 2 (developer notes
# §11, "Measurements"): one outer iteration is one product with A for the
# new direction and one coupled solve, whose rule block takes m MINRES
# iterations (one product with the rule block each) and whose elimination
# two port products (the reduced right-hand side and the back-substitution);
# one shift is the border's solves, |S| + p columns of MINRES to its
# tolerance, their port products, and one product for the error of the
# rule's solves.

"""
    ShiftInvertDavidson(T = Float64; tolerance, maxIterations, blockSize,
                        basisSize, restartSize, innerIterations,
                        innerTolerance, borderIterations, borderTolerance,
                        gapFraction, resolution, reshift, minimumMargin,
                        smallDiagonal, smallPivot, coreTolerance, pointwise,
                        startMethod, ruleSchurLimit)

Experimental: kept until its use case, the factored regime on a real
problem, decides (developer notes §11, "The group's call").

The minimum eigenvalue of A and its eigenvector by shift-and-invert
Davidson (developer notes §11, "The minimum eigenvalue by shift-and-invert
Davidson"): Davidson on full vectors, with Rayleigh–Ritz on A, whose new
direction at each step solves (A − σ)t = r for the residual r = Au − θu of
the lowest Ritz pair (θ, u) at a shift σ below θ. The solve is the
elimination of the direct methods: the other blocks are eliminated exactly
into each rule's reduced parameter ϑ_eff(σ), once per shift with the border
of the coupled system, and the rule block is solved with the rule's
factorization when it has one, and otherwise by `innerIterations` of MINRES
preconditioned with [`rulePreconditioner`](@ref) at (ϑ_eff, σ), the
preconditioner of [`TwoPathDavidson`](@ref)'s path `:reduced`. A quadratic
without rule parts is solved exactly at each shift, by the bordered systems
of [`DirectEigen`](@ref).

`startMethod` finds the neighbourhood of λ_min first: its vector alone
starts the basis, and the shifts and solves then lock in. By default it is
`TwoPathDavidson(T; tolerance = max(1e-6, tolerance), paths = :reduced)`
with the package options below, which a quadratic without rule parts skips;
with `nothing` the method starts from the warm start, the rules' witnesses
and random vectors (`blockSize` of them), and from a cold start it can
converge to a higher eigenvalue, which only counts would catch.

The shift is σ = θ₁ − margin, θ₁ ≤ θ₂ the lowest Ritz values: the margin is
gapFraction·(θ₂ − θ₁) once the lowest pair is resolved,
‖r‖ ≤ resolution·(θ₂ − θ₁), and ‖r‖ before, floored at
minimumMargin·max(|θ₁|, d_max); a shift is kept while the contraction it
promises, |θ₁ − σ|/(θ₂ − σ), is at most `reshift`.

λ is the Rayleigh quotient of the returned vector, from a product with A,
and the residual is measured against it. Without a factorization of every
rule, products certify nothing below: `bracket` is (−Inf, λ), as for
`TwoPathDavidson`. With one (or without rule parts) every shift counts the
eigenvalues below it, and the iteration closes once the residual meets the
tolerance and θ₁ has settled to the resolution tolerance·max(|λ|, d_max).
The vector is then that of one more exact solve (A − σ)y = u, and the
bracket comes from it (developer notes §6, "A count beside rule parts"):
its Rayleigh quotient θ and its residual ρ are read from the quadratic as
stored, in twice the working precision, a certified count finds exactly
one eigenvalue below a margin β above θ, no more than `gapFraction` of the
gap to the second Ritz value, and Kato's and Temple's bound encloses
λ_min in [θ − ρ²/(β − θ), θ], each end moved outward by the allowance for
θ's and ρ's rounding; λ is θ. The enclosure needs no count next to λ_min,
where a count is least certain, and its ends are as near as the stored
parts say, not as a count resolves. Where no margin serves (the least
eigenvalue in a cluster closer than a margin resolves, or counts that are
not certified), closing counts below λ decide: at λ − δ, δ from Kato and
Temple's bound 4‖r‖²/(θ₂ − λ) (or ‖r‖ if that count finds an eigenvalue;
only margins within the resolution are tried), the first that finds no
eigenvalue is the lower end. A count that finds an eigenvalue below λ − δ
for every margin means the iteration missed the minimum, and it carries on
below it, bisecting the counted bracket. A count that is not certified
decides neither: while none has found an eigenvalue, the margin steps up
tenfold to the resolution, and where no count up to it is certified the
iteration ends, the bracket's lower end the last certified count's.
Converged or not, the bracket is certified: below, the enclosure's end or
the highest shift with a certified count of none, −Inf where there is
neither; above, the vector's Rayleigh quotient on the stored parts with
its allowance, and without rule parts the lowest shift below which a count
found an eigenvalue where that is lower. Beside rule parts the shifts'
counts steer only, and the lower end is counted again where one of them
gave it. `details.enclosure` says which it is.
`negativeCount` is 0 when the lower end is above zero, otherwise `nothing`.

A quadratic held to equalities ([`Equalities`](@ref)) is checked on the
directions of S. Without rule parts the shifted systems hold the
equalities' columns, as `DirectEigen`'s do, so that the counts and the
solves are those of A on the directions, and the iteration is kept on
them: its start, its products and each solve's result are taken onto
them, the bracket is read from the stored parts there, and
`details.equalityError` is ‖Fᴴw‖∞ of the vector, as the direct check
reports it. Beside rule parts the check runs on the restricted quadratic
(developer notes §7, "Equalities by products"), as the Lanczos checks do,
and is this method's there.

`wall`, the wall's span of [`definiteCheck`](@ref), starts the iteration:
the least Ritz vector of the span, on the directions of S, joins the warm
start, at the span's K products with A. Where the quadratic stands at a
wall the span holds most of the least eigenvector. The span is not
eliminated, as the direct methods eliminate it: the bracket comes from the
vector and one count in the gap above λ_min, so the counts and the
certificate are those of the check without the span.

Defaults, with ε = `eps(real(T))`: `tolerance = ε^(2/3)` (on ‖Aw − λw‖/‖A‖),
`maxIterations = 200` (outer iterations), `blockSize = 2`, `basisSize = 30`
and `restartSize = 4` (restarts keep the lowest Ritz vectors),
`innerIterations = 2` and `innerTolerance = √ε` (MINRES on a rule block per
expansion: at most `innerIterations`, stopping once its residual falls by
`innerTolerance`), `borderIterations = innerIterations` and
`borderTolerance = innerTolerance` (the border's MINRES at each shift),
`gapFraction = 0.1`, `resolution = 0.5`, `reshift = 0.5`,
`minimumMargin = 1e-6`, and the options of the package's direct solves,
`smallDiagonal = √ε`, `smallPivot = 0`, `coreTolerance = 100ε`,
`pointwise = PointwiseFactorization()` and `ruleSchurLimit = 2048`: on a
mixed quadratic, a complex rule that factors proper parameters only is
factored at its shifts beside real coordinates as in
[`DirectEigen`](@ref), their rows kept in the dense bordered system up to
that many, so that its solves are exact and count there; beyond it they
are MINRES's, and the bracket is (−Inf, λ).

`products` counts the products with A, the start's, and the products with a
rule block inside MINRES and in the error checks of the rule's solves (one
per column); `details` has the shifts, the factorizations (a rule's, at
each shift and closing count), the counts, the MINRES iterations of the
expansions (`innerIterations`) and of the borders (`borderIterations`), the
rule products among `products`, the elimination's port products, the
start's iterations and products, and the start's `ruleVector` where it
verified the rule side (a start for the next point's check, as
[`TwoPathDavidson`](@ref)'s). `factorizationError` is that of the
factorizations (the package's pointwise part, the rules', the start's); a
rule block's MINRES solves are inexact by design and are not in it.
"""
ShiftInvertDavidson(T::Type{<:Number} = Float64;
                    tolerance = eps(real(T))^(2 / 3), maxIterations = 200,
                    blockSize = 2, basisSize = 30, restartSize = 4,
                    innerIterations = 2,
                    innerTolerance = sqrt(eps(real(T))),
                    borderIterations = innerIterations,
                    borderTolerance = innerTolerance, gapFraction = 0.1,
                    resolution = 0.5, reshift = 0.5, minimumMargin = 1e-6,
                    smallDiagonal = sqrt(eps(real(T))), smallPivot = 0.0,
                    coreTolerance = 100 * eps(real(T)),
                    pointwise = PointwiseFactorization(),
                    startMethod = TwoPathDavidson(
                        T; tolerance = max(1e-6, tolerance), paths = :reduced,
                        smallDiagonal, smallPivot, coreTolerance, pointwise),
                    ruleSchurLimit = _RULE_SCHUR_LIMIT
                    )::ShiftInvertDavidson =
    ShiftInvertDavidson(tolerance, maxIterations, blockSize, basisSize,
                        restartSize, innerIterations, innerTolerance,
                        borderIterations, borderTolerance, gapFraction,
                        resolution, reshift, minimumMargin, smallDiagonal,
                        coreTolerance, pointwise, startMethod, ruleSchurLimit,
                        smallPivot)

# `given`: the quadratic whose solved form q is, which the closing's
# bracket is read from (`_storedRitz`). `wall`: the wall's span (n × K,
# checked: `_checkWall`), whose least Ritz vector starts the iteration
# beside the warm start (`_spanStart`); the span is not eliminated.
# `restricted`: the restricted quadratic of a q held to equalities beside
# rule parts, where a caller keeps it (a Lagrangian's evaluation slot).
function _definiteCheck(method::ShiftInvertDavidson, q::Quadratic{T},
                        warmStart, rng, workspace::Workspace,
                        restricted::Union{Nothing, _Restricted} = nothing;
                        given::Quadratic = q,
                        wall::Union{Nothing, AbstractMatrix} = nothing
                        )::EigenResult where {T}
    # Held to equalities beside rule parts: on the restricted quadratic
    # (src/solve/restricted.jl), as the methods by products hold them, since
    # the coupled systems do not hold the equalities' columns. That check
    # comes back here with the restricted quadratic for q, which has none,
    # and with the span's vector in its start.
    if q.rules !== nothing && _hasEqualities(q)
        start, spanProducts = _spanStart(q, warmStart, wall,
                                         _equalityProjector(q))
        held = _heldCheck(method, q, start, rng, workspace, restricted)
        return _withCounts(held, 0, spanProducts)
    end
    RealT = real(T)
    systems = _ShiftedSystems(q, method, workspace)
    # Held to equalities without rule parts: the shifted systems hold the
    # equalities' columns, as DirectEigen's do, so that their counts and
    # solves are those of A on the directions of S (developer notes §6,
    # "Equalities"), and the iteration stays on the directions: its basis,
    # its products and with them the residuals are taken onto them
    # (`projector`, nothing without equalities).
    projector = _equalityProjector(q)
    product(X)::AbstractMatrix =
        _ontoEqualities!(applyA(q, X), projector, false)
    normA = systems.normA
    target = RealT(method.tolerance) * normA       # in the problem's precision
    scale = systems.dMax
    # The rounding of a Rayleigh quotient and of a count near λ.
    rounding(λ) = 10 * eps(RealT) * max(abs(λ), scale)
    cost = _ShiftInvertCost()
    warmStart, spanProducts = _spanStart(q, warmStart, wall, projector)
    cost.products += spanProducts

    # Started by another method: its vector alone starts the basis, so that
    # the first margin is its residual rather than a gap to a random vector.
    # Its verification's vector (TwoPathDavidson's, where it verified the
    # rule side) goes into the result's details, for the next point's start.
    blockSize = method.blockSize
    ruleVector = nothing
    if method.startMethod !== nothing &&
       !(method.startMethod isa TwoPathDavidson && q.rules === nothing)
        startWorkspace = _subWorkspace(workspace, :shiftInvertStart)
        startSystems = _startSystems(systems, method.startMethod,
                                     startWorkspace)
        start = startSystems === nothing ?
                _definiteCheck(method.startMethod, q, warmStart, rng,
                               startWorkspace) :
                _twoPathCheck(method.startMethod, q, warmStart, rng,
                              startWorkspace, startSystems)
        cost.startIterations, cost.startProducts = start.iterations,
                                                   start.products
        cost.products += start.products
        systems.factorizationError[] = max(systems.factorizationError[],
                                           start.factorizationError)
        warmStart, blockSize = start.w, 1
        ruleVector = get(start.details, :ruleVector, nothing)
    end
    V = _shiftInvertStart(q, blockSize, warmStart, rng, projector)
    AV = product(V)
    cost.products += size(V, 2)
    shift = nothing                     # the current shift and its systems
    lower, upper = RealT(-Inf), RealT(Inf)   # the counts' bracket
    # Beside rule parts the shifts' counts steer: `steered` is the highest
    # lower end that only such a count gave. `enclosed` is the bracket from
    # the converged vector, and `ritz` that vector's Rayleigh quotient and
    # residual on the quadratic as stored, from which it comes.
    steered, enclosed, ritz = RealT(-Inf), nothing, nothing
    marginFactor = one(RealT)           # doubled where a shift failed
    stalled = false                     # the last pass added no direction
    # After a closing count found an eigenvalue below the iteration's, the
    # next direction solves from a random right-hand side below it, and the
    # shifts bisect the counted bracket from DirectEigen's lower bound.
    explore = false
    floorGuess = nothing
    # With counts the bracket decides, at DirectEigen's kind of resolution,
    # relative to max(|λ|, d_max) rather than to ‖A‖: the Ritz value must
    # have settled to it before the closing count.
    resolve(λ) = RealT(method.tolerance) * max(abs(λ), scale)
    previous = RealT(Inf)
    u = Au = nothing
    λ = RealT(NaN)
    fresh = false                       # Au from a product with u itself
    status = :maxIterations
    iterations = 0
    while iterations < method.maxIterations
        iterations += 1
        θ, C = _rayleighRitz(V, AV)
        θ = RealT.(θ)
        coefficients = _onDeviceOf(V, C[:, 1:1])
        u, Au = _unitRitzVector(V, AV, coefficients)
        fresh = false
        λ = _rayleighQuotient(u, Au)
        r = Au .- λ .* u
        rnorm = RealT(norm(r))
        counted = shift === nothing ? _countable(systems) : shift.counted
        settled = !counted || abs(θ[1] - previous) <= resolve(θ[1])
        previous = θ[1]
        # Converged only below what a count has bracketed: θ₁ ≥ upper means
        # an eigenvalue lies below the iteration's.
        if rnorm <= target && θ[1] < upper && settled
            # Confirmed with a fresh product, which the reported λ uses.
            Au = product(u)
            cost.products += 1
            fresh = true
            λ = _rayleighQuotient(u, Au)
            r = Au .- λ .* u
            rnorm = RealT(norm(r))
            if rnorm <= target
                if !counted
                    status = :converged
                    break
                end
                # Counted: the vector and its Rayleigh quotient from one
                # more exact solve at the shift, σ + Re(yᴴu)/‖y‖² for
                # (A − σ)y = u, which a product would round at ε‖A‖ (§6),
                # then the closing count.
                shift === nothing &&
                    (shift = _shiftSystems(systems, method, _shiftTarget(
                        method, θ, rnorm, scale, marginFactor), cost))
                closing = _structuredQuotient(shift, q, u, systems.workspace,
                                              cost, projector)
                if closing !== nothing
                    u, λ = closing
                    Au = product(u)
                    cost.products += 1
                    rnorm = RealT(norm(Au .- λ .* u))
                end
                θ₂ = length(θ) >= 2 ? θ[2] : RealT(Inf)
                # The bracket from u, where a margin serves.
                ritz = _storedRitz(systems, u, given)
                enclosed = _davidsonEnclosure(systems, method, ritz, θ₂,
                                              resolve(λ),
                                              _solveError(shift.system), cost)
                if enclosed !== nothing
                    status = :converged
                    break
                end
                outcome, lower, upper = _closingCount(
                    systems, λ, rnorm, θ₂, lower, upper, resolve(λ),
                    rounding(λ), cost)
                # Closed; or no count up to the resolution certified, which
                # more iterations at the settled λ would not change: the
                # bracket's lower end is the last certified count's.
                if outcome !== :missed
                    status = :converged
                    break
                end
                # A missed eigenvalue below λ − ‖r‖ (upper is now below
                # θ₁): carry on below it, to another vector.
                shift, explore, ritz = nothing, true, nothing
            end
        end

        # The shift: kept while it promises enough contraction, else placed
        # below θ₁, within what the counts have bracketed. A count above zero
        # at a shift below θ₁ is the descent of a cold start, and the shift
        # stays: its solves find the eigenvalues next to it. While a count
        # shows an eigenvalue below θ₁ (θ₁ ≥ upper, after a closing count
        # failed), the shifts bisect the counted bracket, each solve from a
        # random right-hand side, until Rayleigh–Ritz finds it.
        missed = θ[1] >= upper
        if shift === nothing || missed || !_keepShift(method, shift.σ, θ)
            if missed
                floorGuess === nothing &&
                    (floorGuess = RealT(_bracketFloor(systems)))
                if !isfinite(lower) && upper - floorGuess <= resolve(upper)
                    floorGuess -= max(abs(floorGuess), scale)  # not below
                end
                σ = RealT(_bisectionPoint(isfinite(lower) ? lower :
                                                            floorGuess,
                                          upper))
                explore = true
            else
                σ = _shiftTarget(method, θ, rnorm, scale, marginFactor)
                isfinite(lower) && σ < lower && (σ = lower)
                σ < upper || (σ = upper - _margin(method, θ, rnorm, scale))
            end
            shift = _shiftSystems(systems, method, σ, cost)
            if shift.below !== nothing       # (moving neither end where
                _noneBelow(shift.below) &&   # the count is not certified)
                    σ > lower && (lower = steered = σ)
                _someBelow(shift.below) && (upper = min(upper, σ))
                marginFactor = one(RealT)
            end
        end

        rhs = explore ? _randomBlock(rng, _prototype(q), T, q.n, 1) : r
        explore = false
        t = _shiftInvertSolve(shift, q, rhs, systems.workspace, cost)
        if t === nothing                     # singular at σ: a new shift
            marginFactor *= 2
            shift = nothing
            continue
        end
        # (A held system's solution lies on the directions, to its rounding.)
        _ontoEqualities!(t, projector, false)
        if size(V, 2) + 1 > method.basisSize
            keep = _onDeviceOf(V, C[:, 1:min(method.restartSize, size(C, 2))])
            V, AV = multiply(V, keep), multiply(AV, keep)
        end
        added = size(V, 2)
        V, AV = _appendDirections(q, V, AV, t, cost, projector)
        if size(V, 2) == added
            # No direction added, so θ₁ cannot move, which is what the
            # closing waits for: where the counts close and the residual
            # meets the tolerance, one more pass takes the closing (a start
            # that is an eigenvector already ends here at its first pass).
            # Anywhere else, and after that pass, the iteration has
            # stagnated.
            closes = shift.counted && rnorm <= target && θ[1] < upper
            if stalled || !closes || iterations == method.maxIterations
                status = :stagnated
                break
            end
            stalled = true
            continue
        end
        stalled = false
    end
    if !fresh
        Au = product(u)
        cost.products += 1
        λ = _rayleighQuotient(u, Au)
    end
    residual = normA > 0 ? Float64(norm(Au .- λ .* u) / normA) : 0.0
    status === :stagnated && residual <= method.tolerance &&
        (status = :converged)
    # The counts certify their bracket converged or not; λ bounds λ_min
    # above as a Rayleigh quotient, and so does a count above zero. Where
    # the solves count, the bracket is the enclosure's, or the upper end is
    # the quotient's on the quadratic as stored and the lower one a
    # certified count's (`_davidsonEnds`).
    above = upper                       # the counts' upper end
    upper, bounds = min(RealT(λ), upper), (;)
    if enclosed !== nothing || cost.counts > 0
        if enclosed === nothing
            ritz === nothing && (ritz = _storedRitz(systems, u, given))
            enclosed = _davidsonEnds(systems, ritz, lower, above,
                                     lower == steered, cost)
        end
        (; λ, residual) = enclosed
        lower, upper = enclosed.bracket
        bounds = (; enclosed.enclosure)
    end
    negativeCount = lower >= 0 ? 0 : nothing
    coreRank = systems.coreRank[] >= 0 ? systems.coreRank[] : nothing
    # (Held to equalities: what the vector is off them, as the direct check
    # and the checks on the restricted quadratic report it.)
    projector === nothing ||
        (bounds = (; bounds...,
                   equalityError = _equalityError(u, projector, false)))
    return EigenResult(λ, vec(u), residual, status, iterations,
                       cost.products, negativeCount,
                       systems.factorizationError[], coreRank,
                       (lower, upper),
                       (; _details(cost, ruleVector)..., bounds...),
                       systems.reformations[])
end

# =============================================================================
# Helpers
# =============================================================================

function _details(cost::_ShiftInvertCost, ruleVector)::NamedTuple
    details = (shifts = cost.shifts, factorizations = cost.factorizations,
               counts = cost.counts, innerIterations = cost.innerIterations,
               borderIterations = cost.borderIterations,
               ruleProducts = cost.ruleProducts,
               portProducts = cost.portProducts,
               startIterations = cost.startIterations,
               startProducts = cost.startProducts)
    return ruleVector === nothing ? details : (; details..., ruleVector)
end

# The shifted systems of the start method, shared with the iteration's own
# (`_ShiftedSystems(systems, method, workspace)`: the pairs, the scales, the
# rule blocks' base with the rules' kept norms, and the factorization at
# zero and the compression where they hold at every shift), for a two-path
# start that factors and compresses as the iteration does (the default
# start does); nothing for another, which builds its own. Its results are
# those of its own systems, bit for bit.
function _startSystems(systems::_ShiftedSystems, start,
                       workspace::Workspace)::Union{Nothing, _ShiftedSystems}
    start isa TwoPathDavidson || return nothing
    (_sharesCompression(systems, start) &&
     systems.method.pointwise == start.pointwise) || return nothing
    return _ShiftedSystems(systems, start, workspace)
end

# The start: the warm start, each rule's witnesses on its block's rows, and
# random vectors, to the block size, orthonormal (a larger warm start is
# kept whole, up to n). With `projector`, that of q's equalities, on the
# directions of S (`_heldStart`), to the block size or as many as there
# are directions.
function _shiftInvertStart(q::Quadratic{T}, blockSize, warmStart, rng,
                           projector = nothing)::AbstractMatrix where {T}
    proto = _prototype(q)
    target = min(blockSize, _directionCount(q))
    projector === nothing ||
        return _heldStart(q, target, warmStart, rng, projector)
    X = warmStart === nothing ? _zerosLike(proto, T, q.n, 0) :
        _orthonormalize(_copyAs(T, _asMatrix(warmStart)))
    for term in something(q.rules, ())
        size(X, 2) >= target && break
        length(term.blocks) == 1 || continue    # a rule's witnesses: one field
        W = ruleWitnesses(term.rule, term.ϑ, target - size(X, 2))
        (W === nothing || size(W, 2) == 0) && continue
        embedded = _zerosLike(proto, T, q.n, size(W, 2))
        _rowView(embedded, blockRange(q.layout, first(term.blocks))) .= W
        X = hcat(X, _orthonormalize(_projectOut(embedded, X)))
    end
    return _randomFill(X, rng, proto, T, q.n, target)
end

# The start on the directions of q's equalities (`projector`): the warm
# start's columns taken onto them, and random vectors, orthonormal on the
# directions (`_orthonormalAgainst` within the projection), `target` columns
# or as many as five draws give (as `_randomFill`). A warm column that the
# equalities' columns span names no direction of S and is left out, as
# `_wallBasis` judges a span's: what the projection leaves of it is at
# most `_dependenceThreshold` of its length, which is its rounding.
function _heldStart(q::Quadratic{T}, target::Integer, warmStart, rng,
                    projector::EqualityProjector)::AbstractMatrix where {T}
    proto = _prototype(q)
    onto = _ontoDirections(projector)
    X = _zerosLike(proto, T, q.n, 0)
    if warmStart !== nothing
        W = _copyAs(T, _asMatrix(warmStart))
        given = _columnNorms(W)
        named = findall(_columnNorms(onto(W)) .>
                        _dependenceThreshold(real(T)) .* given)
        X = _orthonormalAgainst(X, W[:, named], onto)
    end
    for attempt in 1:5
        size(X, 2) >= target && break
        drawn = _randomBlock(rng, proto, T, q.n, target - size(X, 2))
        X = hcat(X, _orthonormalAgainst(X, drawn, onto))
    end
    return X
end

# The projection onto the directions of a quadratic's equalities as a
# function of a block of columns, in place (`_orthonormalAgainst`'s `onto`);
# the identity without equalities.
_ontoDirections(::Nothing)::Function = identity
_ontoDirections(projector::EqualityProjector)::Function =
    X -> _ontoEqualities!(X, projector, false)

# The warm start with the least Ritz vector of the wall's span beside it,
# and the products with A that it took (the span's K columns'); the warm
# start itself, as a matrix, without a span. Where the quadratic stands at a
# wall, the span that a caller's solve eliminated holds most of the least
# eigenvector (the walled search starts from the span's Ritz value,
# `_wallCheck`), and with it the iteration took a third fewer shifts at the
# dual solves' checks (developer notes §9). On the directions of q's
# equalities (`projector`), on which the span's basis is taken
# (`_wallBasis`, which refuses columns that are not independent there).
function _spanStart(q::Quadratic{T}, warmStart, wall,
                    projector)::Tuple{Union{Nothing, AbstractMatrix},
                                      Int} where {T}
    warm = warmStart === nothing ? nothing : _asMatrix(warmStart)
    wall === nothing && return warm, 0
    Z = _wallBasis(q, wall, projector)
    θ, Y = _rayleighRitz(Z, _ontoEqualities!(applyA(q, Z), projector, false))
    least = multiply(Z, _onDeviceOf(Z, Y[:, 1:1]))
    return warm === nothing ? least : hcat(_copyAs(T, warm), least),
           size(Z, 2)
end

# The closing count of the counted regime: the bracket (λ − δ, λ) for the
# first δ whose count finds no eigenvalue below λ − δ, of the resolution
# asked for (resolve), Kato and Temple's 4‖r‖²/(θ₂ − λ) and Weyl's ‖r‖, those
# within the resolution (each with the rounding of a count added, in
# increasing order, a count each). A count that is not certified (developer
# notes §6, "Certified counts") decides neither way: while no count has
# found an eigenvalue, the margin past the list steps up tenfold to the
# resolution, so that the bracket closes at the first margin whose count is
# certified, its lower end only ever a certified count's.
# Returns :closed, :missed (a count found an eigenvalue below λ − δ: the
# iteration missed the minimum) or :undecided (no count up to the
# resolution was certified: the lower end stays where the certified counts
# left it), and the bracket of the counts, the failed shifts' lowering its
# upper end.
function _closingCount(systems::_ShiftedSystems, λ::RealT, rnorm::RealT,
                       θ₂::RealT, lower::RealT, upper::RealT, resolve::RealT,
                       rounding::RealT,
                       cost::_ShiftInvertCost)::Tuple where {RealT}
    temple = min(4 * rnorm^2 / max(θ₂ - λ, floatmin(RealT)), rnorm)
    # Only brackets as narrow as asked: a margin beyond the resolution (Weyl's
    # ‖r‖ where products resolve only ε‖A‖ ≫ λ, on graded problems) would
    # certify an interval too wide to tell anything.
    margins = filter(<=(resolve), unique(sort([min(resolve, temple), temple,
                                               rnorm]))) .+ rounding
    widest = resolve + rounding
    found = false                       # a count found an eigenvalue
    k, δ = 1, first(margins)
    while true
        λ - δ <= lower && return :closed, lower, upper
        cost.counts += 1
        cost.factorizations += _factorsPerShift(systems)
        below, at = _countAt(systems, λ - δ)
        _noneBelow(below) && return :closed, at, upper
        _someBelow(below) && (upper = min(upper, λ - δ); found = true)
        if k < length(margins)
            k += 1
            δ = margins[k]
        elseif !found && δ < widest
            δ = min(10δ, widest)
        else
            break
        end
    end
    return found ? :missed : :undecided, lower, upper
end

# The bracket of λ_min from the converged unit column (developer notes §6,
# "A count beside rule parts"), of which `ritz` holds the Rayleigh quotient
# θ, which is λ, and the residual on the quadratic as stored
# (`_storedRitz`): from a certified count that finds exactly one eigenvalue
# below a margin β above θ. The margins go up from the least that serves
# (`_CLOSING_MARGIN`): where Kato's and Temple's term ρ²/(β − θ) is an
# eighth of a rounding of max(|θ|, d_max), and no less than a multiple of
# what the rules' factorizations may be off by, `error` at the iteration's
# last shift (zero without rule parts); then eightfold where a count is
# open. None is more than the method's fraction of the gap to the second
# Ritz value θ₂. Nothing where a count certainly finds more than one (a
# cluster within the margin), where no margin serves, or where the lower end
# is farther below θ than the resolution `resolve` beyond the allowance: the
# closing counts then decide (`_closingCount`).
function _davidsonEnclosure(systems::_ShiftedSystems,
                            method::ShiftInvertDavidson, ritz::NamedTuple,
                            θ₂::RealT, resolve::RealT, error::Real,
                            cost::_ShiftInvertCost
                            )::Union{Nothing, NamedTuple} where {RealT}
    λ, allowance = RealT(first(ritz.θ)), RealT(ritz.allowance)
    scale = max(abs(λ), systems.dMax)
    (; multiple, growth, tries) = _CLOSING_MARGIN
    least = max(8 * (RealT(ritz.ρ) + allowance)^2 / (eps(RealT) * scale),
                multiple * RealT(max(error, _shiftNudge(systems, λ))))
    widest = θ₂ > λ ? RealT(method.gapFraction) * (θ₂ - λ) : RealT(Inf)
    step = max(min(least, widest), 4 * allowance)
    search = _RuleSearch{RealT}()
    for _ in 1:tries
        margin = _marginAt!(search, systems, λ + step)
        cost.counts += 1
        cost.factorizations += _factorsPerShift(systems)
        if margin !== nothing
            bracket = _enclosedEnds(ritz, margin, RealT)
            λ - first(bracket) <= resolve + 2 * allowance || return nothing
            return _davidsonBracket(systems, ritz, λ, bracket, margin,
                                    :enclosed)
        end
        (search.several || step >= widest) && return nothing
        step = min(growth * step, widest)
    end
    return nothing
end

# The margins of a closing enclosure: the multiple of the counts' error that
# the first is at least, and how many are tried, each `growth` times the one
# before.
const _CLOSING_MARGIN = (; multiple = 256, growth = 8, tries = 4)

# The bracket of λ_min where no enclosure closed the iteration, from its
# last unit column, of which `ritz` holds the Rayleigh quotient on the
# quadratic as stored (`_storedRitz`): above, that quotient with its
# allowance, and without rule parts `above` where that is lower, the lowest
# shift below which a count of the iteration found an eigenvalue (beside
# rule parts those counts steer and bound nothing); below, `lower`, which
# beside rule parts is certified by a count here where only a count that
# steers gave it (`steered`), and moved outward where that count does not
# find it (`_countedEnd`), to −Inf where none does: the lower end is then of
# no kind (:none).
function _davidsonEnds(systems::_ShiftedSystems, ritz::NamedTuple,
                       lower::RealT, above::RealT, steered::Bool,
                       cost::_ShiftInvertCost)::NamedTuple where {RealT}
    λ = RealT(first(ritz.θ))
    upper = last(_enclosedEnds(ritz, nothing, RealT))
    steering = steered && systems.rules !== nothing
    systems.rules === nothing && (upper = min(upper, above))
    if steering && isfinite(lower)
        search = _RuleSearch{RealT}()
        step = _COUNTED_END.multiple * _shiftNudge(systems, λ)
        counted = _countedEnd(systems, search, lower, step, RealT(-Inf))
        lower = counted === nothing ? RealT(-Inf) : RealT(counted)
        cost.counts += search.certified
        cost.factorizations += search.certified * _factorsPerShift(systems)
    end
    return _davidsonBracket(systems, ritz, λ, (lower, upper), nothing,
                            isfinite(lower) ? :counted : :none)
end

# What both report: λ, its bracket and residual, and what was done, as
# `_ruleEnclosure` has it.
_davidsonBracket(systems::_ShiftedSystems, ritz::NamedTuple, λ,
                 bracket::Tuple, margin, by::Symbol)::NamedTuple =
    (; λ, bracket, residual = _ritzResidual(ritz, λ, systems.normA),
     enclosure = (; margin, allowance = Float64(ritz.allowance),
                  lower = by))

# What the rules' factorizations of a shift's system may be off by (the
# largest of its blocks' errors), and zero for a bordered system, which has
# no rule block.
_solveError(system::_CoupledSystem)::Float64 =
    maximum(system.errors; init = 0.0)
_solveError(::_BorderedSystem)::Float64 = 0.0

# The unit vector y/‖y‖ and its Rayleigh quotient σ + Re(yᴴu)/‖y‖² for
# (A − σ)y = u, solved exactly at the shift (the counted regime), without a
# product with A; nothing where the solve fails. Held to equalities
# (`projector`), u and y lie on the directions of S and the solve is the
# held system's, P(A − σ)y = u, for which the quotient is the same: yᴴu is
# yᴴ(A − σ)y there.
function _structuredQuotient(shift::NamedTuple, q::Quadratic, u::AbstractMatrix,
                             workspace::Workspace, cost::_ShiftInvertCost,
                             projector = nothing)::Union{Nothing, Tuple}
    y = _shiftInvertSolve(shift, q, u, workspace, cost)
    y === nothing && return nothing
    _ontoEqualities!(y, projector, false)
    RealT = real(eltype(u))
    ν = RealT(norm(y))
    (isfinite(ν) && ν > 0) || return nothing
    y ./= ν
    quotient = RealT(shift.σ) + real(only(_columnDots(y, u))) / ν
    return _copyAs(eltype(u), y), quotient
end

# DirectEigen's lower bound on λ_min (Weyl's, −‖A‖ with rule parts), and
# λ_min itself where A is its diagonal (with pairs, in their factor basis),
# for which the bound is not formed.
function _bracketFloor(systems::_ShiftedSystems)::Real
    fixed = systems.fixed
    (fixed !== nothing && isempty(last(fixed).Λhost)) &&
        return minimum(last(fixed).d)
    return first(_bracket(systems))
end

# Whether the solves at a shift count: no rule parts, or every rule factored
# (whether its factorization perturbed pivots is known only once built),
# with the rows the method's ruleSchurLimit forces (`_countsServe`).
_countable(systems::_ShiftedSystems)::Bool =
    systems.rules === nothing ||
    _countsServe(systems.q, _ruleSchurLimit(systems.method),
                 systems.rules.forced)

# The rules' factorizations one count takes: one per rule with rule parts,
# none without (a count is then a bordered system, or a factorization of the
# pointwise part, which `factorizationError` covers).
_factorsPerShift(systems::_ShiftedSystems)::Int =
    systems.rules === nothing ? 0 : length(systems.q.rules)

# The margin below θ₁ (see ShiftInvertDavidson) and the shift it gives, the
# margin multiplied by `factor` where counts found eigenvalues below the last
# shift. With one Ritz value the residual's norm stands in for the gap.
function _margin(method::ShiftInvertDavidson, θ::Vector{RealT}, rnorm::Real,
                 scale::Real)::RealT where {RealT}
    floor = RealT(method.minimumMargin) * max(abs(θ[1]), RealT(scale))
    _resolved(method, θ, rnorm) ||
        return max(RealT(rnorm), floor)
    # A fraction of the gap, but no more than |θ₁| or ‖r‖: a stiff factored
    # direction in the basis can make θ₂ an outlier (10¹² on L0, whose
    # λ_min is about one), and a tenth of that "gap" a shift no better than
    # none.
    gap = RealT(method.gapFraction) * (θ[2] - θ[1])
    return max(min(gap, max(abs(θ[1]), RealT(rnorm))), floor)
end

# Whether the lowest Ritz pair is resolved: its residual at most
# `resolution` times the gap to the next Ritz value (with one Ritz value,
# never).
_resolved(method::ShiftInvertDavidson, θ::Vector, rnorm::Real)::Bool =
    length(θ) >= 2 && rnorm <= method.resolution * (θ[2] - θ[1])

(_shiftTarget(method::ShiftInvertDavidson, θ::Vector{RealT}, rnorm::Real,
              scale::Real, factor::Real)::RealT) where {RealT} =
    θ[1] - RealT(factor) * _margin(method, θ, rnorm, scale)

# Whether the shift σ still promises the contraction `reshift` towards the
# lowest Ritz value: |θ₁ − σ|/(θ₂ − σ), the ratio of exact shift-and-invert
# for the two lowest eigenvalues were they θ₁ and θ₂.
function _keepShift(method::ShiftInvertDavidson, σ::Real,
                    θ::Vector)::Bool
    length(θ) >= 2 || return σ < θ[1]
    θ[2] > σ || return false
    return abs(θ[1] - σ) / (θ[2] - σ) <= method.reshift
end

# The systems of the shift σ: the structure, the coupled system (or the
# bordered one without rules) with its border solved to the border's
# tolerance, the count of eigenvalues below σ when its solves count
# (`below`, else nothing), and the system the expansions solve with, whose
# rule blocks without a factorization take `innerIterations` of MINRES. As
# in DirectEigen's accelerated bisection, they live in the systems'
# workspace until the next shift, and counts at other shifts in its own.
function _shiftSystems(systems::_ShiftedSystems, method::ShiftInvertDavidson,
                       σ::Real, cost::_ShiftInvertCost)::NamedTuple
    factor, compressed, σᵦ = _shifted(systems, σ)
    # The residual of a rule block solved by MINRES is that of an inexact
    # solve by design, which moves only the speed (the eigenpair comes from
    # Rayleigh–Ritz with A): the error reported is the factorizations'.
    factorizationError = systems.factorizationError[]
    system = _solvingSystem(systems, factor, compressed, σᵦ, σ)
    system isa _CoupledSystem &&
        any(block -> block.factorization isa _KrylovRuleSolve,
            system.rules) &&
        (systems.factorizationError[] = factorizationError)
    cost.shifts += 1
    counted = _countable(systems) &&
              !(system isa _CoupledSystem && system.perturbed > 0)
    below = nothing
    if counted
        below = _tallied(systems, system isa _CoupledSystem ?
                         _inertiaCount(compressed, system; steering = true) :
                         _inertiaCount(compressed, system))
        cost.counts += 1
    end
    inner = system
    if system isa _CoupledSystem
        cost.factorizations += count(block -> !(block.factorization isa
                                                _KrylovRuleSolve),
                                     system.rules)
        for block in system.rules
            F = block.factorization
            # The error of the rule's solves (_ruleSolveError) takes one
            # product unless the factorization reports its own.
            backwardError(F) === nothing && (cost.ruleProducts += 1;
                                             cost.products += 1)
            F isa _KrylovRuleSolve || continue
            cost.borderIterations += F.iterationSum[]
            cost.ruleProducts += F.products[]
            cost.products += F.products[]
        end
        cost.portProducts += _portColumns(system) *
                             size(first(system.rules).W, 2)
        inner = _innerSystem(system, method)
    end
    return (; σ, factor, compressed, system, inner, below, counted)
end

# The border's solves at a shift (`_coupledSystem`): MINRES preconditioned
# with the rule's preconditioner at (ϑ_eff, σ), to the border's tolerance.
_krylovRuleSolve(rule::RulePart, ϑ, σ::Real, method::ShiftInvertDavidson,
                 workspace::Workspace)::_KrylovRuleSolve =
    _krylovRuleSolve(rule, ϑ, σ, rulePreconditioner(rule, ϑ, σ),
                     method.borderTolerance, method.borderIterations,
                     workspace)

# The coupled system with each rule block that MINRES solves taking the
# expansions' iterations and tolerance instead of the border's, with the
# same preconditioner, and the same B and place for its factorization.
function _innerSystem(system::_CoupledSystem,
                      method::ShiftInvertDavidson)::_CoupledSystem
    blocks = map(system.rules) do block
        F = block.factorization
        F isa _KrylovRuleSolve || return block
        inner = _krylovRuleSolve(F.rule, F.ϑ, F.σ, F.preconditioner,
                                 method.innerTolerance,
                                 method.innerIterations, F.workspace)
        return _RuleBlockSystem(block.index, block.rows, block.rule, block.ϑ,
                                inner, block.W, block.Z, block.columns,
                                block.ports, block.touching, block.pixelOf)
    end
    return _CoupledSystem(system.package, system.partition, blocks,
                          system.vectors, system.B, system.equilibration,
                          system.negativeRules, system.perturbed,
                          system.counted, system.errors,
                          system.factorization)
end

# The port products of the elimination per column of a solve or of the
# border: one per port j ≥ 2 that carries coupling columns (one per column,
# but for the two rows of a realified rule's port).
_portColumns(system::_CoupledSystem)::Int =
    sum(block -> count(>=(2), unique(_portOf.(block.ports,
                                              _ruleRealFic(block.rule)))),
        system.rules; init = 0)

# t ≈ (A − σ)⁻¹r through the shift's systems (exact where they are), its
# cost counted; nothing when the system is singular at σ.
function _shiftInvertSolve(shift::NamedTuple, q::Quadratic, r::AbstractMatrix,
                           workspace::Workspace,
                           cost::_ShiftInvertCost)::Union{Nothing,
                                                         AbstractMatrix}
    (; factor, compressed, inner) = shift
    t = similar(r, _shiftedEltype(factor, compressed, r))
    before = _innerCounts(inner)
    try
        _shiftedSolve!(t, factor, compressed, inner, q, r, false, workspace)
    catch err
        err isa SingularException || rethrow()
        return nothing
    end
    after = _innerCounts(inner)
    cost.innerIterations += after[1] - before[1]
    cost.ruleProducts += after[2] - before[2]
    cost.products += after[2] - before[2]
    inner isa _CoupledSystem &&
        (cost.portProducts += 2 * _portColumns(inner) * size(r, 2))
    all(isfinite, t) || return nothing
    return t
end

# The MINRES iterations and products the rule blocks of a system have taken.
_innerCounts(::_BorderedSystem)::Tuple{Int, Int} = (0, 0)
function _innerCounts(system::_CoupledSystem)::Tuple{Int, Int}
    iterations, products = 0, 0
    for block in system.rules
        F = block.factorization
        F isa _KrylovRuleSolve || continue
        iterations += F.iterationSum[]
        products += F.products[]
    end
    return iterations, products
end

# V and AV with the directions t appended, orthonormal against V (none when
# they depend on it numerically: the step has stagnated), and their products
# counted. Where q is held to equalities (`projector`), orthonormal on their
# directions, so that a basis that spans them all takes no column more
# (developer notes §11, "Equalities and the wall's span"), and the products
# taken onto them.
function _appendDirections(q::Quadratic, V::AbstractMatrix, AV::AbstractMatrix,
                           t::AbstractMatrix, cost::_ShiftInvertCost,
                           projector = nothing)::Tuple
    # Its further passes: none at the default tolerances; in Float32
    # below its resolution one on 54 to 70% of the expansions, never two
    # (developer notes §11).
    new = _orthonormalAgainst(V, t, _ontoDirections(projector))
    size(new, 2) == 0 && return V, AV
    cost.products += size(new, 2)
    return hcat(V, new),
           hcat(AV, _ontoEqualities!(applyA(q, new), projector, false))
end

# The Ritz vector u = Vc and its product Au = (AV)c, scaled to a unit u: a
# Rayleigh quotient uᴴAu of it is one of A, and so at least λ_min, whatever
# rounding has done to V's orthonormality.
function _unitRitzVector(V::AbstractMatrix, AV::AbstractMatrix,
                         c::AbstractMatrix)::Tuple
    u, Au = multiply(V, c), multiply(AV, c)
    ν = norm(u)
    return u ./ ν, Au ./ ν
end
