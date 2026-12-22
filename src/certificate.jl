# The filtered one-sided certificate (developer notes §11): that A has no
# eigenvalue at or below zero, with a stated probability, from products with
# A alone, for a quadratic whose rules give no factorization. The type
# (CertificateReport) is in src/types.jl.

"""
    filteredCertificate(q; lower, upper = normBound(q), below = 0,
                        failureProbability = 1e-10, growth = 2,
                        rng = Xoshiro(0)) -> CertificateReport

Certify, from products with A alone, that A has no eigenvalue at or below
`below` (zero by default), except with probability at most
`failureProbability` over a random start. The filter is h(t) = T_d(x(t))²,
T_d the Chebyshev polynomial of degree d and x the affine map of
[`lower`, `upper`] onto [−1, 1]: on that interval h ≤ 1, and on
(−∞, `below`] h ≥ `growth`², whatever the interval, since |T_d| grows
monotonically left of it; d is the least degree that reaches the growth at
`below`, about 0.66·√(upper/(lower − below)) for growth 2, so that a
positive `below` costs about √(lower/(lower − below)) times the products of
the certificate at zero (1.41 at below = lower/2). Lanczos from a random
start runs k steps on h(A), which is positive semidefinite, and by
Kuczyński and Woźniakowski its estimate of λ_max(h(A)) falls below half of
λ_max with probability at most 1.648√n·exp(−√(1/2)(2k − 1)) (the real
case's bound; a complex start only does better): with k set by that bound,
an estimate below `growth`²/2 certifies that h(A) has no eigenvalue as
large as `growth`², so that A has none at or below `below`.

`lower` is a tentative lower bound on λ_min, such as a fraction of the
λ that [`TwoPathDavidson`](@ref) finds, and `upper` a tentative bound on
‖A‖: neither needs to hold. An eigenvalue between 0 and `lower`, or above
`upper`, raises h and can make the check inconclusive, but cannot make it
certify falsely. Each Lanczos step costs 2d products, k·2d in all
(developer notes §11). The report also gives the Rayleigh quotient of A at
the top Ritz vector of h(A): a negative one certifies a negative eigenvalue
outright, and its vector is a wall direction.

`lower` must exceed `below` by more than what products with A resolve,
100ε·`upper` in the element type's ε (an `ArgumentError` otherwise): closer,
the rounding of the products can move an eigenvalue at `below` into
[`lower`, `upper`], where the filter is small.
"""
function filteredCertificate(q::Quadratic{T}; lower::Real,
                             upper::Real = normBound(q), below::Real = 0,
                             failureProbability::Real = 1e-10,
                             growth::Real = 2,
                             rng::AbstractRNG = Xoshiro(0)
                             )::CertificateReport where {T}
    RealT = real(T)
    0 < lower < upper || throw(ArgumentError(
        "the certificate needs 0 < lower < upper; got lower = $lower, " *
        "upper = $upper"))
    0 < failureProbability < 1 || throw(ArgumentError(
        "failureProbability must lie in (0, 1)"))
    growth > 1 || throw(ArgumentError("growth must exceed 1"))
    _checkRules(q, "filteredCertificate")
    _hasEqualities(q) && throw(ArgumentError(
        "filteredCertificate: the quadratic is held to equalities " *
        "(Equalities), which the filtered certificate does not hold"))
    below < lower || throw(ArgumentError(
        "the certificate needs below < lower; got below = $below, " *
        "lower = $lower"))
    lower - below > _dependenceThreshold(RealT) * upper ||
        throw(ArgumentError(
            "lower − below = $(lower - below) is below what products with A " *
            "resolve, $(_dependenceThreshold(RealT)) · upper = " *
            "$(_dependenceThreshold(RealT) * upper)"))
    center, halfWidth = RealT(lower + upper) / 2, RealT(upper - lower) / 2
    degree = _filterDegree(lower - below, upper - below, growth)
    steps = _certificateSteps(q.n, failureProbability)
    threshold = RealT(growth)^2 / 2
    filter(V) = _chebyshevTimes(q, _chebyshevTimes(q, V, degree, center,
                                                   halfWidth),
                                degree, center, halfWidth)
    # Lanczos on h(A) from a random unit start, with full
    # reorthogonalization (steps is small).
    v = _randomBlock(rng, _prototype(q), T, q.n, 1)
    v ./= norm(v)
    basis = v
    α, β = RealT[], RealT[]
    for j in 1:steps
        w = filter(view(basis, :, j:j))
        push!(α, real(only(Array(multiply(view(basis, :, j:j)', w)))))
        # (Twice: orthogonal to working precision.)
        _offSpan!(_offSpan!(w, basis), basis)
        j == steps && break
        b = RealT(norm(w))
        b > eps(RealT) * max(abs(α[end]), one(RealT)) || break  # invariant
        push!(β, b)
        basis = hcat(basis, w ./ b)
    end
    values, vectors = hermitianEigen(Matrix(SymTridiagonal(α, β)))
    estimate = values[end]
    top = multiply(basis, _onDeviceOf(basis, reshape(vectors[:, end], :, 1)))
    quotient = _rayleighQuotient(top ./ norm(top), applyA(q, top ./ norm(top)))
    products = 2 * degree * length(α) + 1
    return CertificateReport(estimate < threshold, Float64(estimate),
                             Float64(threshold), Float64(lower),
                             Float64(upper), Float64(below), degree,
                             length(α), products,
                             Float64(failureProbability), Float64(quotient),
                             vec(top ./ norm(top)))
end

function Base.show(io::IO, report::CertificateReport)::Nothing
    print(io, "CertificateReport(", report.certified ? "certified" :
                                    "inconclusive",
          ": estimate ", round(report.estimate; sigdigits = 3), " vs ",
          report.threshold, iszero(report.below) ? "" :
          ", below " * string(report.below), ", degree ", report.degree,
          ", ", report.steps,
          " steps, ", report.products, " products, failure probability ",
          report.failureProbability, ")")
    return nothing
end

# =============================================================================
# Helpers
# =============================================================================

# T_d(x(A))V with x(A) = (A − center)/halfWidth, by the three-term
# recurrence: d products with A.
function _chebyshevTimes(q::Quadratic, V::AbstractMatrix, degree::Integer,
                         center::Real, halfWidth::Real)::AbstractMatrix
    previous = copy(V)
    current = (applyA(q, V) .- center .* V) ./ halfWidth
    for _ in 2:degree
        next = 2 .* (applyA(q, current) .- center .* current) ./ halfWidth .-
               previous
        previous, current = current, next
    end
    return current
end

# The least degree d with T_d(|x(0)|) ≥ growth, x the affine map of
# [lower, upper] onto [−1, 1]: |x(0)| = 1 + δ with δ = 2·lower/(upper −
# lower), and acosh(1 + δ) = log1p(δ + √(δ(2 + δ))), in BigFloat, since in
# the working precision 1 + δ rounds and the degree comes out too small
# where upper/lower is large, near the wall.
function _filterDegree(lower::Real, upper::Real, growth::Real)::Int
    δ = 2 * big(lower) / (big(upper) - big(lower))
    return max(1, ceil(Int, acosh(big(growth)) /
                            log1p(δ + sqrt(δ * (2 + δ)))))
end

# The Lanczos steps k for which Kuczyński and Woźniakowski's bound,
# 1.648√n·exp(−√ε(2k − 1)) with ε = 1/2, is at most the failure probability.
function _certificateSteps(n::Integer, failureProbability::Real)::Int
    k = (log(1.648 * sqrt(n) / failureProbability) / sqrt(0.5) + 1) / 2
    return max(1, ceil(Int, k))
end
