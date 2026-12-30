# The merged solve with the wall's span eliminated.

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
                   amplification::Real = 16, passes::Integer = 1,
                   dense::Bool = true,
                   diagnose::Bool = false
                   )::Union{Symbol, _SpanPoint} where {T}
    q = _workingQuadratic(q)
    RealT = real(T)
    columns = Matrix{T}(reshape(wall, size(wall, 1), :))
    span = _wallSpan(q, columns, nothing; normA = normBound(q))
    held = _heldToSpan(q, span.Z)
    inner = _mergedPoint(held; amplification, passes, dense, diagnose)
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

# x = X_R + VΘ⁻¹VᴴR: the complement's part from the held quadratic's point
# (its rounds correct that part alone, as the package's do: developer notes
# §6, "Refinement leaves the span alone"), taken off the span, and the
# span's from its coefficients, for q's own right-hand side those that the
# extended precision read (`stationary`), and for a caller's columns their
# measures along V taken there as well: in the working precision a column
# nearly orthogonal to the wall's vectors has its measure to ε of its own
# length, which Θ⁻¹ multiplies. The sum is rounded once.
function _pointSolve(point::_SpanPoint, q::Quadratic,
                 w::Union{Nothing, AbstractVecOrMat} = nothing;
                 rounds::Integer = 0, residual::Symbol = :factored
                 )::Tuple
    q = _workingQuadratic(q)
    T = eltype(q)
    (; inner, held, span, V, θ) = point
    inner isa _RulePoint && return _ruleSpanSolve(point, q, w; rounds)
    TW = eltype(V)
    if w === nothing
        x, taken = _pointSolve(inner, held; rounds, residual)
        X = reshape(x, :, 1)
        _offSpan!(X, span.Z)
        return T.(TW.(vec(X)) .+ multiply(V, point.stationary ./ θ)),
               taken
    end
    C = Matrix{T}(reshape(w, size(w, 1), :))
    y = multiply(V', TW.(C)) ./ θ
    X, taken = _pointSolve(inner, held, _offSpan!(copy(C), span.Z);
                       rounds, residual)
    _offSpan!(X, span.Z)
    X = T.(TW.(X) .+ multiply(V, y))
    return w isa AbstractMatrix ? X : vec(X), taken
end

# The count with the span: the complement's and the span's negative values
# of Θ (Haynsworth). The complement's certificate is the point's; the
# span's values are the extended precision's, and are not certified here
# beyond their signs (the package's `_wallCount` is).
function _pointCount(point::_SpanPoint)::Union{Nothing, Int}
    inner = _pointCount(point.inner)
    return inner === nothing ? nothing : inner + count(<(0), point.θ)
end
function _certifiedPointCount(point::_SpanPoint, q::Quadratic)::Tuple
    counted, τ = _certifiedPointCount(point.inner, point.held)
    return counted === nothing ? nothing : counted + count(<(0), point.θ), τ
end
