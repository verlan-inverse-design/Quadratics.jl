# The merged solve with the wall's span eliminated.

# The refusals of a wall's span, the bordered systems' own (`_wallBasis`):
# a complex span of a real quadratic, a column that the equalities' columns
# span, columns that are not independent in the working precision. The
# span's point makes them where it makes the span (`_spanPoint`,
# `_wallSpan`); a quadratic in parts takes each part's own piece of the
# span (`_spanWithin`), which may well be dependent there, and the dense
# solve takes a small quadratic whole, the span unread: so the span as it
# was given is checked once, where a setup or a definite check is made
# with it.
function _checkSpan(q::Quadratic, wall)::Nothing
    wall === nothing && return nothing
    working = _workingQuadratic(q)
    _wallBasis(working, reshape(wall, size(wall, 1), :),
               _equalityProjector(working))
    return nothing
end

# The point of q with the span of `wall`'s columns eliminated, by the
# package's parts (src/solve/wall.jl): the span (`_wallSpan`: its
# orthonormal basis Z, on the equalities' directions where q has any, and
# what the extended precision reads of it); q held to its complement
# (`_heldToSpan`: Z's columns as equalities), whose point is the one above;
# the span's fields on the complement, corrected by their residual in the
# extended precision until the span is uncoupled from it (`_wallRefined`,
# `_wallSchur`); and the Schur complement diagonalized there
# (`_wallDiagonalized`): A⁻¹ = B⁺ + VΘ⁻¹Vᴴ. :singular where the held
# quadratic's solves are not finite. (A quadratic that the dense solve
# takes whole does not come here: `_mergedPoint`.)
function _spanPoint(q::Quadratic{T}, wall::AbstractVecOrMat;
                    amplification::Real = 16,
                    method::Union{Nothing, DirectSolve, InertiaCount} =
                        nothing
                    )::Union{Symbol, _SpanPoint} where {T}
    q = _workingQuadratic(q)
    RealT = real(T)
    columns = Matrix{T}(reshape(wall, size(wall, 1), :))
    span = _wallSpan(q, columns, nothing; normA = normBound(q))
    held = _heldToSpan(q, span.Z)
    # (Compiled for the quadratic that arrives, and never inferred from
    # here: the points' constructors call each other, `_mergedPoint`.)
    inner = Base.inferencebarrier(_mergedPoint)(held; amplification, method)
    inner isa Symbol && return inner
    function heldSolve(rhs::AbstractMatrix, again::Bool = false
                   )::Union{Nothing, Matrix}
        X = first(_pointSolve(inner, held, Matrix{T}(rhs)))
        return all(isfinite, X) ? X : nothing
    end
    XW = heldSolve(span.ΠW)
    XW === nothing && return :singular
    settled(schur::NamedTuple)::Bool =
        schur.ρ² * sum(abs2, schur.V) <=
        (eps(RealT) * minimum(abs, schur.λ))^2
    schur = _wallRefined(span, heldSolve, XW,
                         _wallSchur(span, XW, zero(RealT)),
                         zero(RealT), settled)
    schur === nothing && return :singular
    # (As `_wallDiagonalized`, the span's vectors, values and coefficients
    # left in the extended precision: a caller's columns are measured
    # along the vectors there too.)
    θ, V, stationary = _extended(RealT) do
        values, vectors = _wallVectors(schur)
        VQ = multiply(schur.V, vectors)
        values, VQ, _stationaryMeasure(span, VQ)
    end
    all(x -> isfinite(x) && !iszero(x), θ) || return :singular
    done = merge(inner.done, (; span = size(span.Z, 2),
                              coupling = sqrt(Float64(schur.ρ²))))
    return _SpanPoint(inner, held, span, Matrix(V), Vector(θ),
                      vec(Array(stationary)), done)
end

# A span's point from its vectors, with their words.
_SpanPoint(inner, held::Quadratic, span, V::Matrix, θ::Vector,
           stationary::Vector, done::NamedTuple)::_SpanPoint =
    _SpanPoint(inner, held, span, V, _wordsOf(V), _wordsOf(Matrix(V')), θ,
               stationary, done)

# VΘ⁻¹VᴴR for the columns R in the extended precision, the span's part of
# their solves: both products by the kernel's sums on V's words
# (`_timesWords`, as the dense point's with its basis), which round once.
# (By the package's product of two matrices of that type each sum was taken
# term by term in the type's own arithmetic, ten times the kernel's time:
# under a span of 13 columns at 81 rows, a quarter of a solve with 13
# right-hand sides.)
(_spanPart(point::_SpanPoint, R::AbstractMatrix{TW})::Matrix{TW}) where {TW} =
    _timesWords(point.Vwords, _timesWords(point.Vtwords, R) ./ point.θ)

# x = X_R + VΘ⁻¹VᴴR: the complement's part from the held quadratic's point
# (its rounds correct that part alone, as the package's do: developer notes
# §6, "Refinement leaves the span alone"), taken off the span, and the
# span's from its coefficients, for q's own right-hand side those that the
# extended precision read (`stationary`), and for a caller's columns their
# measures along V taken there as well: in the working precision a column
# nearly orthogonal to the wall's vectors has its measure to ε of its own
# length, which Θ⁻¹ multiplies. The sum is rounded once. `complement`: the
# complement's part X_R alone, for a refinement's correction, which leaves
# the span as it is, beside rule parts too: a rule's span point takes its
# solves' rounds on the whole of a solution (`_ruleSpanSolve`), on errors
# formed in the wide type, and a correction's errors are the working
# precision's (beside a rule block at a wall of 1e-9, fields right to a
# rounding along the wall were 4e8 roundings off after the whole solve of
# them). What the complement's rounds leave open of a part whose sum
# cancels (`_pointRounds`) is not the solution's: the span's part stands
# beside it, and near the wall it is most of the solution; so `open` is
# zero here.
function _pointSolve(point::_SpanPoint, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing;
                     rounds::Integer = 0, complement::Bool = false,
                     workspace::Workspace = Workspace())::Tuple
    q = _workingQuadratic(q)
    T = eltype(q)
    (; inner, held, span, V, θ) = point
    inner isa _RulePoint && !(complement && w !== nothing) &&
        return _ruleSpanSolve(point, q, w; rounds)
    TW = eltype(V)
    if w === nothing
        x, taken = _pointSolve(inner, held; rounds, workspace)
        X = reshape(x, :, 1)
        _offSpan!(X, span.Z)
        along = _timesWords(point.Vwords,
                            reshape(point.stationary ./ θ, :, 1))
        return T.(TW.(vec(X)) .+ vec(along)), merge(taken, (; open = 0.0))
    end
    C = Matrix{T}(reshape(w, size(w, 1), :))
    X, taken = _complementPart(inner, held, span.Z, C; rounds, workspace)
    complement || (X = T.(TW.(X) .+ _spanPart(point, TW.(C))))
    return w isa AbstractMatrix ? X : vec(X), merge(taken, (; open = 0.0))
end

# The complement's part of the columns C's solve beside a span with the
# orthonormal basis Z: C is taken off the span, the held quadratic solves
# it, and the solution is taken off the span as well; with what that solve
# took.
function _complementPart(inner, held::Quadratic, Z::AbstractMatrix,
                         C::Matrix; rounds::Integer = 0,
                         workspace::Workspace = Workspace())::Tuple
    X, taken = _pointSolve(inner, held, _offSpan!(copy(C), Z); rounds,
                           workspace)
    return _offSpan!(X, Z), taken
end

# A refinement's correction beside a wall's span from a point that took
# the quadratic whole, the span unread (the dense point: `_mergedPoint`):
# the complement's part of the solve of w, a solution's errors, as a
# span's point returns it (`_pointSolve` there, `complement`). The point's
# own solve of them would divide their part along the wall by the wall's
# distance; they are formed in the working precision, ε‖A‖‖x‖ of rounding
# in them, which that makes εκ(A) of the solution along the wall, where
# the solve itself left it right to a rounding, and the residual, which
# hardly sees the wall, accepts it (fields right to 4ε along a wall at
# 1e-9 were 2e10ε off after such a correction, at a fifth of the
# residual: developer notes §6, "Refinement leaves the span alone"). So
# the correction is the held quadratic's, by the package's parts as the
# span's point makes them (`_wallSpan`, `_heldToSpan`), its point made
# with the options that the span's point would have passed on
# (`wall.options`: the solve's `amplification` and method), when a
# correction is asked for: one is rare, and a solve pays nothing for it.
# Not finite where the held quadratic has no point or its solve breaks
# down, which a caller reads as no correction. `wall`: the dense point's
# (`_DensePoint`), the span's columns and those options.
function _heldCorrection(q::Quadratic, wall::NamedTuple,
                         w::AbstractVecOrMat, workspace::Workspace)::Tuple
    q = _workingQuadratic(q)
    T = eltype(q)
    C = Matrix{T}(reshape(w, size(w, 1), :))
    span = _wallSpan(q, Matrix{T}(wall.columns), nothing;
                     normA = normBound(q))
    held = _heldToSpan(q, span.Z)
    inner = Base.inferencebarrier(_mergedPoint)(held; wall.options...)
    if inner isa Symbol
        X, taken = fill!(similar(C), T(NaN)), _nothingTaken()
    else
        X, taken = _complementPart(inner, held, span.Z, C; workspace)
    end
    return w isa AbstractMatrix ? X : vec(X), merge(taken, (; open = 0.0))
end

# The count with the span: the complement's and the span's negative values
# of Θ (Haynsworth), by their signs.
function _pointCount(point::_SpanPoint)::Union{Nothing, Int}
    inner = _pointCount(point.inner)
    return inner === nothing ? nothing : inner + count(<(0), point.θ)
end

# The certified counts with the span, as the package's `_wallCount` takes
# them: below μ, the held quadratic's count b, certified with a gap δ about
# μ in which it has no eigenvalue (its counts below μ ± δ agree), and that
# of the span's Schur complement, which is within ‖r‖²/δ of
# S̃ = Ṽᴴ(A − μ)Ṽ for the point's Ṽ and r what is left of (A − μ)Ṽ on the
# complement (the package's `_wallParts`, in the extended precision, with
# the allowance of its rounding): S̃'s eigenvalues are counted below zero
# and below that bound either way (`_spanBelow`). The widest gap of a
# ladder down to the direct methods' resolution is taken (`_GAP_LADDER`),
# by the inner point's own certificate alone, and where none is certified
# the count is bounded by interlacing, the held quadratic's count and the
# span's dimension more.
function _pointCounter(point::_SpanPoint, q::Quadratic; o...)::Function
    (; inner, held, span) = point
    below = _pointCounter(inner, held; o...)
    RealT = real(eltype(held))
    K = length(point.θ)
    scale = _windowScale(held)
    function counted(μ::Real; escalate::Bool = true)::_Count
        least = max(eps(RealT) * max(abs(RealT(μ)), scale), floatmin(RealT))
        δ, b = _GAP_LADDER.widest * scale, nothing
        while b === nothing && δ >= least
            above, under = below(μ + δ; escalate = false),
                           below(μ - δ; escalate = false)
            if _isCertain(above) && _isCertain(under) &&
               above.value == under.value
                b = above.value
            else
                δ *= _GAP_LADDER.step
            end
        end
        if b === nothing
            at = below(μ; escalate)
            return _boundedCount(at.value + count(<(μ), point.θ), at.low,
                                 at.high + K)
        end
        parts = _extended(RealT) do
            _wallParts(span, point.V, μ; eigen = false)
        end
        e = parts.ρ² / δ + parts.allowance
        (all(isfinite, parts.S) && isfinite(e)) ||
            return _boundedCount(b, b, b + K)
        return _Count(b + _spanBelow(parts.S, 0, RealT),
                      b + _spanBelow(parts.S, -e, RealT),
                      b + _spanBelow(parts.S, e, RealT))
    end
    return counted
end

# The gaps about a shift that a span's count tries for the held quadratic,
# as parts of the window's scale: from a quarter of it down by factors of
# 64, two counts a rung, so that the direct methods' resolution is reached
# in nine rungs in double precision and four in single.
const _GAP_LADDER = (; widest = 1 / 4, step = 1 / 64)
