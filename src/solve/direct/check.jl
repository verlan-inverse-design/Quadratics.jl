# The direct methods' checks (developer notes §6): the minimum eigenvalue by
# bisection on exact counts and inverse iteration (`DirectEigen`), the
# definite check by counts alone (`InertiaCount`), and the helpers of the
# first: the searches, the inverse iterations and the cases with no factored
# part.

# Bisection on the counts for λ_min, then inverse iteration for its
# eigenvector. With couplings every count runs in the factor basis of
# P − σ = T D_T Tᴴ at its shift (and factors P − σ anew unless the components
# are all pairs), and the largest backward error of the factorizations is
# reported. `systems` may come from an earlier call at the same quadratic
# (`_ShiftedSystems(systems, method, workspace)`).
function _definiteCheck(method::DirectEigen, q::Quadratic{T}, warmStart, rng,
                        workspace::Workspace,
                        systems::_ShiftedSystems =
                            _ShiftedSystems(q, method, workspace)
                        )::EigenResult where {T}
    RealT = real(T)
    if systems.fixed !== nothing                 # the trivial structures
        factor, compressed = systems.fixed
        isempty(compressed.Λhost) &&
            return _diagonalEigen(q, compressed, factor,
                                  systems.factorizationError[])
        # A diagonal that is identically zero is no diagonal: on the general
        # path it would leave the bisection no scale but normBound(q), which
        # can exceed ‖A‖ by orders (a large core value on a short column).
        # (With equalities the general path: the factored form's
        # eigenvalues are A's, not those of A on S.)
        (q.couplings === nothing && !_hasHardColumns(compressed) &&
         (q.D === nothing || !any(!iszero, q.D.diag))) &&
            return _factoredEigen(q, compressed, method, rng)
    end
    _directionCount(q) > 0 || throw(ArgumentError(
        "the quadratic's $(_equalitiesName(q)) leave no direction among " *
        "its n = $(q.n): A on S has no eigenvalue"))
    # A = 0 (held to equalities, or parts that are all zero): no shift has
    # a scale to stand on, and a count at a subnormal one would form its
    # reciprocal.
    iszero(systems.normA) && return _zeroEigen(systems, rng)
    tolerance = RealT(method.tolerance)
    # The count at 0, which bisection takes first when the bracket holds 0
    # and negativeCount reads at the end, is taken once.
    countAtZero = Ref{Union{Nothing, _Count}}(nothing)
    below(σ)::_Count = !iszero(σ) ? _countBelow(systems, σ) :
                       countAtZero[] !== nothing ? countAtZero[] :
                       (countAtZero[] = _countBelow(systems, σ))
    # The bracket is resolved when it is below tolerance·max(|λ|, d_max):
    # relative accuracy for λ, with the diagonal scale as the floor near zero.
    resolved(lo, hi)::Bool =
        hi - lo <= tolerance * max(abs(lo), abs(hi), systems.dMax)

    # The bracket, widened where rounding in the counts disagrees (lo must
    # certainly have no eigenvalue below it and hi at least one).
    lo, hi = _bracket(systems)
    step = max(tolerance * systems.dMax, floatmin(RealT))
    lo = _widen(lo, -step, σ -> !_noneBelow(below(σ)))
    hi = _widen(hi, step, σ -> !_someBelow(below(σ)))

    if systems.fixed === nothing         # every count factors P − σ: accelerate
        lo, hi, bisections, start, settled =
            _acceleratedBisection(systems, lo, hi, rng)
    else
        # Bisection on the certified counts, closing on the shifts whose
        # counts are not certified where there are such (`_nextShift`).
        bracket = _CountBracket{RealT}(lo, hi, RealT[])
        bisections, start = 0, nothing
        while bisections < method.maxBisections
            σ = _nextShift(bracket, resolved)
            σ === nothing && break
            _record!(bracket, σ, below(σ))
            bisections += 1
        end
        lo, hi = bracket.lo, bracket.hi
        settled = _nextShift(bracket, resolved) === nothing
    end
    status = settled ? :converged : :maxIterations
    λ = (lo + hi) / 2
    # With count 0 at lo ≥ 0 no eigenvalue is negative (and P − σ need not be
    # factored at 0); where the count at 0 is not certified, the bracket
    # says so where it can.
    negativeCount = (systems.fixed === nothing && lo >= 0) ? 0 :
                    _negativeCount(below(zero(RealT)), lo)

    projector = _equalityProjector(q)
    w, residual, products = _inverseIteration(systems, λ, lo, hi, rng; start,
                                              projector)
    projector === nothing ||
        return EigenResult(λ, w, residual, status, bisections, products,
                           negativeCount, systems.factorizationError[],
                           systems.coreRank[], (lo, hi),
                           (; equalityError = _equalityError(
                                  reshape(w, :, 1), projector, false)),
                           systems.reformations[])
    return EigenResult(λ, w, residual, status, bisections, products,
                       negativeCount, systems.factorizationError[],
                       systems.coreRank[], (lo, hi), (;),
                       systems.reformations[])
end

# One count below the upper shift, and a second below the lower one when the
# first finds eigenvalues (`_countShifts`). `systems` as for DirectEigen.
function _definiteCheck(method::InertiaCount, q::Quadratic{T}, warmStart, rng,
                        workspace::Workspace,
                        systems::_ShiftedSystems =
                            _ShiftedSystems(q, method, workspace)
                        )::EigenResult where {T}
    RealT = real(T)
    if iszero(systems.dMax)              # A = 0: every eigenvalue is zero
        return EigenResult(nothing, nothing, NaN, :singular, 0, 0, 0,
                           systems.factorizationError[],
                           max(systems.coreRank[], 0),
                           (zero(RealT), zero(RealT)))
    end
    counts, status, bracket, negativeCount =
        _inertiaVerdict(σ -> _countBelow(systems, σ),
                        _countShifts(method, systems.dMax))
    return EigenResult(nothing, nothing, NaN, status, counts, 0,
                       negativeCount, systems.factorizationError[],
                       systems.coreRank[], bracket, (;),
                       systems.reformations[])
end

# The shifts below which InertiaCount counts, for the scale d_max: the upper
# one +window, window = singularTolerance·d_max, or `above` where that is
# more, and the lower one −window.
function _countShifts(method::InertiaCount,
                      dMax::RealT)::NTuple{2, RealT} where {RealT<:Real}
    window = RealT(method.singularTolerance) * dMax
    return max(window, _upperBound(RealT, method.above)), -window
end

# InertiaCount's verdict from `countAt(σ)`, the count of eigenvalues below a
# shift: one count below the upper shift, which certifies that λ_min reaches
# it, and so A ≻ 0, where it finds none (:definite), and a second below the
# lower one where it does not (`_windowVerdict`). Returns the number of
# counts taken, the status, the bracket and the count of negative
# eigenvalues (nothing where not certified).
function _inertiaVerdict(countAt, (upper, lower)::NTuple{2, RealT}
                         )::Tuple where {RealT<:Real}
    above = countAt(upper)
    _noneBelow(above) && return 1, :definite, (upper, RealT(Inf)), 0
    return (2, _windowVerdict(above, countAt(lower), (upper, lower))...)
end

# InertiaCount's verdict where its count below the upper shift, `above`, does
# not certify A ≻ 0, from that count and the count below the lower one,
# `below`: :notConcave where some eigenvalue certainly lies below the lower
# shift; otherwise :singular, with the ends its counts certify (the lower
# shift where none lies below it, the upper one where some lie below that,
# ±Inf where a count is not certified: developer notes §6, "Certified
# counts"). Returns the status, the bracket and the count below the lower
# shift where it is certified (nothing where not).
function _windowVerdict(above::_Count, below::_Count,
                        (upper, lower)::NTuple{2, RealT}
                        )::Tuple where {RealT<:Real}
    _someBelow(below) &&
        return :notConcave, (RealT(-Inf), lower), _certainValue(below)
    return :singular, (_noneBelow(below) ? lower : RealT(-Inf),
                       _someBelow(above) ? upper : RealT(Inf)),
           _certainValue(below)
end

# A direct solve's count of negative eigenvalues and its status, from its
# count at 0 and, by `countAt(σ)`, one count more, since counts grow with
# the shift: with a negative eigenvalue the count below −window says whether
# one lies below the window (:notConcave) or all lie in it (:singular);
# without, the count below +window whether one lies in it (:singular) or
# none does (:converged). Where the count at 0 is not certified (developer
# notes §6, "Certified counts"), the two counts decide what they certify,
# :notConcave below −window or :converged with none below +window, and
# otherwise the status is :singular; the count of negative eigenvalues is
# then nothing, unless none lies below +window. (One call of countAt for
# each shift: where the compiler does not cache a caller's frames, it infers
# countAt again at each call.)
function _solveStatus(atZero::_Count, countAt, window::Real)::Tuple
    if !_noneBelow(atZero)              # a negative eigenvalue, or uncertain
        _someBelow(countAt(-window)) &&
            return _certainValue(atZero), :notConcave
        _someBelow(atZero) && return _certainValue(atZero), :singular
    end
    _noneBelow(countAt(window)) && return 0, :converged
    return _noneBelow(atZero) ? 0 : nothing, :singular
end

# How many more counts at Rayleigh quotients and beside them than at
# bisection points `_acceleratedSearch` takes before it takes no more.
const _QUOTIENT_LEAD = 8

# Bisection where every count factors P − σ (components larger than pairs),
# accelerated by Rayleigh quotient iteration (developer notes §6). Each
# factorization serves twice: its count moves the bracket [lo, hi] (count 0
# at lo, at least 1 at hi), and a solve with it, y = (A − σ)⁻¹w, gives the
# next vector w ← y/‖y‖ and the next shift, the Rayleigh quotient
# ρ = σ + Re(yᴴw)/‖y‖² of y. That quotient comes from the structured solve,
# since (A − σ)y = w, rather than from a product with A, which rounds at
# ε‖A‖. ρ is the next shift when it lies inside the bracket, and the
# bisection point otherwise. Once ρ settles, two counts at ρ ∓ δ, 2δ within
# the resolution, close the bracket bisection would end with; if either
# disagrees, the search carries on from the bracket they leave. Solves that
# are off can give quotients that creep along the bracket or settle where
# there is no eigenvalue, so once the counts at the quotients and beside
# them are `_QUOTIENT_LEAD` more than those at bisection points, the search
# bisects: it stays within two more than that of twice bisection's counts.
# The certificate is bisection's: count 0 below and at least 1 above,
# within the resolution, each count certified; where a count is not
# (developer notes §6, "Certified counts"), the search bisects the parts of
# the bracket below and above such shifts (`_nextShift`). Returns the
# bracket, the number of counts, the last vector, a start for inverse
# iteration, and whether the search settled (false where it ran out of
# counts).
function _acceleratedBisection(systems::_ShiftedSystems, lo, hi,
                               rng)::Tuple{Real, Real, Int, AbstractMatrix,
                                           Bool}
    (; q, method, workspace) = systems
    T, RealT = eltype(q), real(eltype(q))
    tolerance = RealT(method.tolerance)
    resolution(x...)::Real = tolerance * max(maximum(abs, x), systems.dMax)
    # The structure at σ: its count, and its solve of the current vector
    # into the other of two workspace arrays. Nothing where a rule block is
    # singular at σ, exactly, and this elimination has no system there
    # (developer notes §11, "A rule block singular at the shift": one
    # coupled to nothing, say, whose eigenvalue the Rayleigh quotient
    # reached to the last bit).
    function structureAt(σ)::Union{Nothing, Tuple}
        factor, compressed, σᵦ = _shifted(systems, σ)
        system = _systemOrNothing(systems, factor, compressed, σᵦ, σ)
        system === nothing && return nothing
        solve(w)::AbstractMatrix = _shiftedSolve!(
            _otherIterate(workspace, :rayleighIterate, w,
                          _shiftedEltype(factor, compressed, w)),
            factor, compressed, system, q, w, false, workspace)
        return _tallied(systems, _inertiaCount(compressed, system)), solve
    end
    w = _randomBlock(rng, _prototype(q), T, q.n, 1)
    w ./= norm(w)
    return _acceleratedSearch(RealT, structureAt,
                              σ -> _countBelow(systems, σ), resolution, lo,
                              hi, w, method.maxBisections)
end

# The search of `_acceleratedBisection`, on the bracket [lo, hi] from the
# unit column w, for whoever builds A's structure at a shift (the whole
# quadratic's shifted systems; a block plan's composition,
# `_borderedCheck` of src/solve/borderCheck.jl). `structureAt(σ)` gives the
# count at σ and the solve of that structure, w ↦ (A − σ)⁻¹w (a
# SingularException from it is σ an eigenvalue to rounding), or nothing in
# the solve's place for a count that comes without one, after which the
# search bisects; or nothing at all where there is no structure at σ: the
# counts on either side of σ then move the bracket, as when the quotient
# settles, and with neither inside it the bracket is as narrow as the
# counts resolve.
# `countAt(σ)` is the count alone, for those and for the counts that close
# on a settled quotient; `resolution(x…)` the resolution at x; at most
# `maxCounts` counts. Returns what `_acceleratedBisection` returns.
function _acceleratedSearch(::Type{RealT}, structureAt, countAt, resolution,
                            lo, hi, w::AbstractMatrix, maxCounts::Integer
                            )::Tuple{Real, Real, Int, AbstractMatrix,
                                     Bool} where {RealT<:Real}
    resolved(a, b)::Bool = b - a <= resolution(a, b)
    ρ = nothing
    counts = 0
    lead = 0         # of the counts elsewhere over those at bisection points
    bracket = _CountBracket{RealT}(lo, hi, RealT[])
    while counts < maxCounts
        point = _nextShift(bracket, resolved)
        point === nothing && break
        quotient = ρ !== nothing && lead < _QUOTIENT_LEAD &&
                   isempty(bracket.uncertain) &&
                   bracket.lo < ρ < bracket.hi
        σ = quotient ? ρ : point
        lead += quotient ? 1 : -1
        ρ = nothing
        structure = structureAt(σ)
        if structure === nothing
            tried = _countsAround!(bracket, countAt, σ,
                                   RealT(0.45) * resolution(σ))
            tried == 0 && break
            counts += tried
            lead += tried - 1                    # (in place of σ's own)
            continue
        end
        count, solve = structure
        _record!(bracket, σ, count)
        counts += 1
        solve === nothing && continue
        y = try
            solve(w)
        catch err
            err isa SingularException || rethrow()
            nothing                          # σ is an eigenvalue to rounding
        end
        ρ = _unitStep!(y, w, σ)
        ρ === nothing && continue
        w = y
        δ = RealT(0.45) * resolution(ρ)
        (abs(ρ - σ) <= δ && lead <= _QUOTIENT_LEAD) || continue
        tried = _countsAround!(bracket, countAt, ρ, δ)      # settled
        counts += tried
        lead += tried
    end
    return bracket.lo, bracket.hi, counts, w,
           _nextShift(bracket, resolved) === nothing
end

# The counts at σ − δ and σ + δ (`countAt`), each where it lies inside the
# bracket, recorded in it (`_record!`). Returns the number of counts taken.
function _countsAround!(bracket::_CountBracket, countAt, σ, δ)::Int
    taken = 0
    for σc in (σ - δ, σ + δ)
        bracket.lo < σc < bracket.hi || continue
        _record!(bracket, σc, countAt(σc))
        taken += 1
    end
    return taken
end

# A count at the shift σ, inside the bracket, recorded in it: a count that
# certainly finds no eigenvalue below σ raises lo to σ, one that certainly
# finds some lowers hi to σ, and one that is not certified (developer notes
# §6, "Certified counts") moves neither, σ joining the shifts whose counts
# were not; those that a new end leaves outside the bracket are dropped.
function _record!(bracket::_CountBracket, σ, c::_Count)::Nothing
    if _noneBelow(c)
        bracket.lo = σ
    elseif _someBelow(c)
        bracket.hi = σ
    else
        push!(bracket.uncertain, σ)
    end
    filter!(u -> bracket.lo < u < bracket.hi, bracket.uncertain)
    return nothing
end

# The next shift of a bisection on counts, nothing once it is done: while
# no count in the bracket was uncertain, its bisection point
# (`_bisectionPoint`) until the bracket is resolved; otherwise the
# bisection point of the part below the shifts whose counts were not
# certified, and then of the part above them, until each is resolved, so
# that the bracket closes on the shifts that the counts cannot decide.
# Nothing as well where no representable point lies inside the part to
# bisect.
function _nextShift(bracket::_CountBracket{RealT},
                    resolved)::Union{Nothing, RealT} where {RealT}
    (; lo, hi, uncertain) = bracket
    isempty(uncertain) && return _pointInside(lo, hi, resolved)
    σ = _pointInside(lo, minimum(uncertain), resolved)
    return σ === nothing ? _pointInside(maximum(uncertain), hi, resolved) : σ
end

# The bisection point of (a, b), nothing where the part is resolved or no
# representable point lies inside it.
function _pointInside(a::RealT, b::RealT,
                      resolved)::Union{Nothing, RealT} where {RealT}
    resolved(a, b) && return nothing
    σ = _bisectionPoint(a, b)
    return a < σ < b ? σ : nothing
end

# The count of negative eigenvalues of a bisection on counts: the count at
# 0 where it is certified, 0 where the bracket's lower end lies at or above
# 0 (a certified count of none there), and nothing otherwise.
_negativeCount(atZero::_Count, lo::Real)::Union{Int, Nothing} =
    _isCertain(atZero) ? atZero.value : lo >= 0 ? 0 : nothing

# The system for solving at the shift σ (`_solvingSystem`), or nothing where
# it has none: with rule parts, where a rule block is singular at σ and its
# factorization's solve throws a SingularException.
function _systemOrNothing(systems::_ShiftedSystems, factor, compressed, σᵦ,
                          σ)::Union{Nothing, _BorderedSystem, _CoupledSystem}
    try
        return _solvingSystem(systems, factor, compressed, σᵦ, σ)
    catch err
        err isa SingularException || rethrow()
        return nothing
    end
end

# A step of inverse iteration read from its solve y = (A − σ)⁻¹w of a unit
# column w: y is scaled to a unit column, in place, and its Rayleigh
# quotient σ + Re(yᴴw)/‖y‖² returned, from the solve rather than a product
# with A (‖y‖ first: ‖y‖² can underflow or overflow). Nothing, y left as it
# is, where y is nothing (σ an eigenvalue to rounding: a solve that failed)
# or its norm is zero or not finite.
function _unitStep!(y, w::AbstractMatrix,
                    σ::RealT)::Union{Nothing, RealT} where {RealT<:Real}
    y === nothing && return nothing
    yNorm = RealT(norm(y))
    (isfinite(yNorm) && yNorm > 0) || return nothing
    y ./= yNorm
    return σ + real(only(_columnDots(y, w))) / yNorm
end

# Of the two workspace arrays that `role` alternates between for the
# iterates of a method, the one that is not `current`: the next iterate is
# solved from the current one into it.
function _otherIterate(workspace::Workspace, role, current,
                       ::Type{T})::AbstractArray{T} where {T}
    first = _scratch(workspace, (role, 1), current, T, size(current)...)
    return first === current ?
           _scratch(workspace, (role, 2), current, T, size(current)...) : first
end

# Move x by step, doubling the step, while `wrong(x)` holds. For a finite A
# the counts change before x overflows, so a non-finite x means non-finite
# data (which `_ShiftedSystems` refuses) or counts that cannot be trusted.
function _widen(x, step, wrong)::Real
    while wrong(x)
        isfinite(x) || throw(ArgumentError(
            "the eigenvalue bracket could not be widened (the shift reached " *
            "$x): are the quadratic's parts finite?"))
        x += step
        step *= 2
    end
    return x
end

# The direct methods' scale ‖A‖ (or the systems holding it), checked: a
# non-finite part of A would make the counts meaningless and the bisection
# endless.
function _checkFinite(normA::Real)::Real
    isfinite(normA) || throw(ArgumentError(
        "A has a non-finite part (normBound(q) = $normA): the direct " *
        "methods need finite D, couplings, cores and directions"))
    return normA
end
_checkFinite(systems::_ShiftedSystems)::_ShiftedSystems =
    (_checkFinite(systems.normA); systems)

# The next point to test in the bracket [lo, hi]: zero first when the bracket
# contains it (the sign of λ_min is what matters most), geometric midpoints
# while the bracket spans more than a factor of two (so eigenvalues of any
# magnitude take a similar number of steps), and arithmetic midpoints after.
function _bisectionPoint(lo, hi)::Real
    lo < 0 < hi && return zero(lo)
    0 < lo && 2lo < hi && return sqrt(lo) * sqrt(hi)
    hi < 0 && 2hi > lo && return -(sqrt(-lo) * sqrt(-hi))
    return (lo + hi) / 2
end

# The k-th smallest entry of a real vector (counting multiplicity), by k
# masked minima: reductions only, so it runs on the device.
function _kthSmallest(d::AbstractVector{RealT}, k::Integer)::RealT where {RealT}
    value = minimum(d)
    while count(<=(value), d) < k
        value = _smallestAbove(d, value)
    end
    return value
end

# The smallest entry of d above `bound` (Inf when there is none), by one
# reduction over the masked entries, which are not formed.
(_smallestAbove(d::AbstractVector{RealT}, bound::RealT)::RealT) where {RealT} =
    minimum(entry -> ifelse(entry > bound, entry, RealT(Inf)), d)

# Inverse iteration with the shift σ just below the bracket, through the
# bordered system of A − σI (so a σ close to some dᵢ is handled like a small
# diagonal entry), from `start` or a random vector. After the first step the
# contamination by other eigenvectors is about (λ − σ)/(λ₂ − σ), which can be
# well above ε for close eigenvalues; each further step multiplies it by the
# same factor. The shift is lowered further if the system is exactly
# singular, from ε‖A‖ once the bracket's own scale is spent. With couplings
# each step solves in the factor basis at the shift,
# w′ = T⁻ᴴ(bordered solve)(T⁻¹w), and the residual is taken on the raw q.
function _inverseIteration(systems::_ShiftedSystems, λ, lo, hi, rng;
                           start = nothing,
                           projector = _equalityProjector(systems.q)
                           )::Tuple{AbstractVector, Float64, Int}
    (; q, method, workspace) = systems
    T = eltype(q)
    if start === nothing                     # a random unit start
        start = _randomBlock(rng, _prototype(q), T, q.n, 1)
        start ./= norm(start)
    end
    # The solve at σ, into the other of two workspace arrays; nothing
    # where a rule block is singular at σ, and the ladder goes on.
    function solverAt(σ)::Union{Nothing, Function}
        factor, compressed, σᵦ = _shifted(systems, σ)
        system = _systemOrNothing(systems, factor, compressed, σᵦ, σ)
        system === nothing && return nothing
        return w -> _shiftedSolve!(
            _otherIterate(workspace, :inverseIterate, w,
                          _shiftedEltype(factor, compressed, w)),
            factor, compressed, system, q, w, false, workspace)
    end
    product(w)::AbstractMatrix =
        applyA!(_scratch(workspace, :product, w, promote_type(T, eltype(w)),
                         size(w)...), q, w)
    return _ladderIteration(q, method, systems.dMax, systems.normA, λ, lo,
                            hi, start, projector; solverAt, product)
end

# The ladder of `_inverseIteration`, from the unit column `start`, for
# whoever solves with A − σ (the whole quadratic's shifted systems; a
# block plan's composition, `_composedInverseIteration` of
# src/solve/borderCheck.jl). `solverAt(σ)` gives the solve w ↦ (A − σ)⁻¹w
# at σ, or nothing where there is none: `otherwise()` then gives nothing,
# and the ladder goes on to the next shift, or the result of another
# iteration, which ends this one, its products added. `product(w)` is A·w;
# `dMax` and `normA` are the scales of the resolution and of the residual.
# With equalities (`projector`, that of q's): the iterate on S's directions,
# where the solves leave it to rounding, and the residual projected onto
# them.
function _ladderIteration(q::Quadratic{T}, method::DirectEigen, dMax::Real,
                          normA::Real, λ, lo, hi, start::AbstractMatrix,
                          projector; solverAt, product,
                          otherwise = () -> nothing
                          )::Tuple{AbstractVector, Float64, Int} where {T}
    RealT = real(T)
    target = RealT(method.tolerance) * max(abs(λ), dMax)
    gap = max(hi - lo, target, floatmin(RealT))
    products = 0
    # Shifts 4ᵏ widths of the bracket below it (k ≤ 20); where d_max, which
    # sets the width, is far below ‖A‖, these can all lie within rounding of
    # a matrix singular to working precision, so the ladder goes on from
    # ε‖A‖, where A − σ is distinguishable from singular (developer notes §6).
    offsets = [gap * RealT(4)^k for k in 0:20]
    append!(offsets, filter(>(last(offsets)),
                            [eps(RealT) * normA * RealT(4)^k for k in 0:10]))
    for offset in offsets
        solve = solverAt(lo - offset)
        if solve === nothing
            other = otherwise()
            other === nothing && continue
            w, residual, more = other
            return w, residual, products + more
        end
        w = start
        residual = RealT(Inf)
        try
            for step in 1:max(method.inverseIterations, 1)
                w = solve(w)
                w ./= norm(w)
                all(isfinite, w) || throw(SingularException(0))
                if projector !== nothing
                    _ontoEqualities!(w, projector, false)
                    w ./= norm(w)
                end
                Aw = product(w)
                Aw .= Aw .- λ .* w
                _ontoEqualities!(Aw, projector, false)
                residual = norm(Aw)                          # ‖Aw − λw‖
                products += 1
                residual <= target && break
            end
        catch err
            err isa SingularException || rethrow()
            continue
        end
        # The last iterate: inverse iteration does not get worse, and on
        # graded problems every residual sits at the ε‖A‖ floor of applyA, so
        # residuals cannot rank the iterates. (Copied out of the workspace.)
        return copy(vec(w)), Float64(residual / normA), products
    end
    error("inverse iteration failed: the shifted systems stayed singular")
end

# No factored part: A = D, so λ = min dᵢ with the coordinate vector δᵢ; or,
# with pairs only, A = P = T D_T Tᴴ with T unitary, so λ = min of D_T with
# T⁻ᴴδᵢ.
function _diagonalEigen(q::Quadratic{T}, compressed::_Compressed{RealT},
                        factor = nothing,
                        factorizationError = 0.0)::EigenResult where {T, RealT}
    (; d, normA) = compressed
    λ, i = findmin(d)
    w = _zerosLike(_prototype(q), T, q.n)
    fill!(view(w, i:i), 1)
    if factor !== nothing            # the eigenvector of the pair: T⁻ᴴδᵢ = Qδᵢ
        w = _applyTInverseAdjoint(factor, q, w)
        w ./= norm(w)
    end
    return EigenResult(λ, w, _eigenResidual(q, w, λ, normA), :converged, 0, 1,
                       count(<(0), d), factorizationError, 0, (λ, λ))
end

# A = 0: every eigenvalue of A is zero, and of A on S with equalities,
# with any unit vector, or any direction of S, for its vector: a random
# one, moved onto the directions.
function _zeroEigen(systems::_ShiftedSystems, rng)::EigenResult
    q = systems.q
    T, RealT = eltype(q), real(eltype(q))
    projector = _equalityProjector(q)
    w = vec(_randomBlock(rng, _prototype(q), T, q.n, 1))
    w ./= norm(w)
    _onDirections(w, projector)
    details = projector === nothing ? (;) :
              (; equalityError = _equalityError(reshape(w, :, 1), projector,
                                                false))
    return EigenResult(zero(RealT), w, 0.0, :converged, 0, 0, 0,
                       systems.factorizationError[],
                       max(systems.coreRank[], 0),
                       (zero(RealT), zero(RealT)), details,
                       systems.reformations[])
end
