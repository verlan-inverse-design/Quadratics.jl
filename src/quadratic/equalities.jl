# The equalities a quadratic is held to (developer notes §2 and §6,
# "Equalities"): the projector onto the directions of S, the columns'
# measure and offsets, and a vector or a step brought onto S. The quadratic
# restricted to S, for the methods by products, is in
# src/solve/restricted.jl.

# The projector of q's equalities (`Equalities`), nothing without any:
# their Gram matrix G = FᴴF, formed over the groups that share blocks and
# factored once, on the host, with their offsets φ, read there once. The
# columns are taken as independent: the direct methods check it where they
# take them (`_checkIndependent`), the public `equalityProjector` checks
# it, and the methods by products, which hold the equalities through the
# projector alone, take `_independentProjector`.
function _equalityProjector(q::Quadratic
                            )::Union{Nothing, EqualityProjector}
    groups = _equalityGroups(q)
    isempty(groups) && return nothing
    return _groupsProjector(q.layout, groups)
end

# The projector of q's equalities for a method by products: their columns
# checked, to the type's resolution (`_dependenceThreshold`), to be
# independent. An identity stated twice leaves the Gram matrix singular:
# exactly, and its solves throw, or to rounding, and a method would hold
# the quadratic to directions that rounding made (a check by Lanczos
# converged on a large negative eigenvalue there). A Lagrangian checks its
# objective's once, where it is built.
function _independentProjector(q::Quadratic{T}
                               )::Union{Nothing, EqualityProjector} where {T}
    projector = _equalityProjector(q)
    projector === nothing ||
        _checkIndependent(projector.gram, projector.columns,
                          _dependenceThreshold(real(T)))
    return projector
end

# The projector of q's equalities on its rows: q's own, and for a mixed
# quadratic its realification's, whose rows are q's (a complex equality
# there is the two real ones of its real and imaginary parts): what an
# operation that holds q's vectors as rows projects with, a Lagrangian's
# and a refinement's among them.
_rowsProjector(q::Quadratic)::Union{Nothing, EqualityProjector} =
    _equalityProjector(isMixed(q) ? _realification(q) : q)

# The projector of the equality groups `groups` on `layout`: q's own
# (`_equalityProjector`), or those a method adds (the wall's span,
# src/solve/wall.jl).
function _groupsProjector(layout::BlockLayout, groups)::EqualityProjector
    G = _stackedGram(layout, groups)
    G = hermitianPart(G)
    return EqualityProjector(layout, groups, _groupColumns(groups), G,
                              factorLU(G), _stackedOffsets(groups))
end

# The offsets of groups stacked in their order, a new vector on the host
# (one transfer from a device).
_stackedOffsets(groups)::Vector =
    reduce(vcat, map(vec, _allOnHost([group.β for group in groups])))

# G⁻¹·rhs: through the factorization for a right-hand side of G's element
# type, and with the promotion of both for another (a complex field of a
# real quadratic). A right-hand side that is not finite (the measurements
# of a singular solve's solution) gives NaN, as a product with it would:
# the factorization is not asked.
function _gramSolve(projector::EqualityProjector,
                    rhs::AbstractMatrix)::Matrix
    all(isfinite, rhs) ||
        return fill(convert(float(eltype(rhs)), NaN), size(rhs))
    return eltype(rhs) === eltype(projector.gram) ?
           solveLU(projector.factorization, rhs) :
           solveLU(projector.gram, rhs)
end

# FᴴX, a row per equality (m × k, on the host), for the columns of X: each
# group's rows measured on X's device, and brought over at once. With
# `support`, a list of blocks outside which X is zero, the rows of the
# groups that share none of them are zeros, not measured (`_restricted`
# says when that is exact).
function _equalityMeasure(projector::EqualityProjector, X::AbstractMatrix,
                          support = nothing)::Matrix
    (; layout, groups, columns) = projector
    m = last(last(columns))
    T = promote_type(eltype(X), mapreduce(eltype, promote_type, groups))
    if support === nothing
        measured = similar(_dataArray(X), T, m, size(X, 2))
        for (group, range) in zip(groups, columns)
            view(measured, range, :) .= _measure(layout, group, X)
        end
        return _onHost(measured)
    end
    measured = zeros(T, m, size(X, 2))
    sharing = [g for (g, group) in enumerate(groups)
               if _sharesBlock(layout, group.support, support)]
    isempty(sharing) && return measured
    ranges = _consecutiveRanges([length(columns[g]) for g in sharing])
    gathered = similar(_dataArray(X), T, last(last(ranges)), size(X, 2))
    for (g, range) in zip(sharing, ranges)
        view(gathered, range, :) .= _measure(layout, groups[g], X)
    end
    host = _onHost(gathered)
    for (g, range) in zip(sharing, ranges)
        measured[columns[g], :] .= view(host, range, :)
    end
    return measured
end

# Whether two supports (nothing for every block) share a block.
_sharesBlock(layout::BlockLayout, a, b)::Bool =
    !isdisjoint(something(a, _allBlocks(layout)),
                something(b, _allBlocks(layout)))

# The equalities' offsets φ, stacked (on the host, read when the projector
# was formed).
_equalityOffsets(projector::EqualityProjector)::Vector = projector.offsets

# X − F·coefficients, in place (coefficients m × k, on the host, copied to
# X's device at once). With `skipZeros`, a group whose coefficients are all
# zero is left out (`_restricted` says when that is exact).
function _subtractEqualities!(X::AbstractMatrix,
                              projector::EqualityProjector,
                              coefficients::AbstractMatrix;
                              skipZeros::Bool = false)::AbstractMatrix
    (; layout, groups, columns) = projector
    onDevice = _onDeviceOf(X, coefficients)
    for (group, range) in zip(groups, columns)
        skipZeros && all(iszero, view(coefficients, range, :)) && continue
        _addFactorProduct!(X, layout, group, onDevice[range, :], -1)
    end
    return X
end

# X onto S or onto its directions, in place: each column x becomes
# x − F G⁻¹(Fᴴx + φ), the nearest point of S, with `offsets` (a solution),
# and Px = x − F G⁻¹Fᴴx without (a field, a residual, an eigenvector).
# Nothing to do without a projector.
_ontoEqualities!(X::AbstractMatrix, ::Nothing, offsets::Bool)::AbstractMatrix =
    X
function _ontoEqualities!(X::AbstractMatrix, projector::EqualityProjector,
                          offsets::Bool)::AbstractMatrix
    errors = _equalityMeasure(projector, X)
    offsets && (errors .+= _equalityOffsets(projector))
    return _subtractEqualities!(X, projector, _gramSolve(projector, errors))
end

# The projector with its Gram matrix formed and factored in T, for errors
# computed in another precision than the quadratic's (a refinement's
# residuals in twice the working precision): F's columns, as a product with
# the identity in their own type, which is exact there, then FᴴF in T. The
# offsets stay as they are stored.
function _projectorIn(::Type{T}, projector::EqualityProjector
                      )::EqualityProjector where {T}
    m = last(last(projector.columns))
    own = eltype(projector.gram)
    F = T.(_subtractEqualities!(zeros(own, _dimension(projector.layout), m),
                                projector, -Matrix{own}(I, m, m)))
    G = _equalityMeasure(projector, F)
    G = hermitianPart(G)
    return EqualityProjector(projector.layout, projector.groups,
                              projector.columns, G, factorLU(G),
                              projector.offsets)
end

# Whether a field g (n × 1, on the host, in the projector's type) has nothing
# on the directions of S: without a projector where it is zero, and with one
# where on every row what is left of it there is the rounding of its parts,
# each equality's held as long as the longest.
_vanishesOnto(g::AbstractMatrix, ::Nothing)::Bool = all(iszero, g)
function _vanishesOnto(g::AbstractMatrix, projector::EqualityProjector)::Bool
    own, m = eltype(projector.gram), last(last(projector.columns))
    F = _subtractEqualities!(zeros(own, size(g, 1), m), projector,
                             -Matrix{own}(I, m, m))
    c = _gramSolve(projector, F' * g)
    lengths = sqrt.(real.(diag(projector.gram)))
    parts = abs.(g) .+ abs.(F) * (maximum(abs, lengths .* c) ./ lengths)
    return all(abs.(g .- F * c) .<= 64 * eps(real(own)) .* parts)
end

# What a point and fields off S leave uncertain (the columns of X: a point
# x̃ with `offsets`, fields without): for each column its nearest point on
# S, x̃ − Ne with e = Fᴴx̃ + φ and N = F G⁻¹, as the step −Ne (n × k, in X's
# precision, on its device) and the errors e (m × k, on the host).
function _stepsOntoEqualities(X::AbstractMatrix,
                              projector::EqualityProjector,
                              offsets::Bool)::Tuple{AbstractMatrix, Matrix}
    errors = _equalityMeasure(projector, X)
    offsets && (errors .+= _equalityOffsets(projector))
    steps = fill!(similar(X, promote_type(eltype(X), eltype(errors)),
                          size(X)...), 0)
    _subtractEqualities!(steps, projector, _gramSolve(projector, errors))
    return steps, errors
end

# ‖Fᴴx + φ‖∞ over the columns of X (‖FᴴX‖∞ without `offsets`): the
# equalities' own error, zero without a projector.
_equalityError(X::AbstractMatrix, ::Nothing, offsets::Bool)::Float64 = 0.0
function _equalityError(X::AbstractMatrix, projector::EqualityProjector,
                        offsets::Bool)::Float64
    errors = _equalityMeasure(projector, X)
    offsets && (errors .+= _equalityOffsets(projector))
    return Float64(maximum(abs, errors; init = zero(real(eltype(errors)))))
end

# A unit vector on the directions of S, in place: projected and normalized
# again; as it is without a projector.
_onDirections(w::AbstractVector, ::Nothing)::AbstractVector = w
function _onDirections(w::AbstractVector,
                       projector::EqualityProjector)::AbstractVector
    _ontoEqualities!(_asMatrix(w), projector, false)
    w ./= norm(w)
    return w
end

# The equality columns of a compression's input must be independent: with
# the columns `ranges` of the stacked Gram matrix scaled to unit norm, the
# least eigenvalue of their Gram matrix exceeds `tolerance`. A zero column
# and a set that spans less than its number are refused here, where the
# bordered systems would be singular and their counts wrong by the columns
# in excess.
function _checkIndependent(gram::AbstractMatrix, ranges::AbstractVector,
                           tolerance::Real)::Nothing
    isempty(ranges) && return nothing
    columns = reduce(vcat, collect.(ranges))
    G = Array(gram)[columns, columns]
    norms = sqrt.(real.(diag(G)))
    all(ν -> ν > 0 && isfinite(ν), norms) || throw(ArgumentError(
        "an equality (Equalities) has a zero column, or one that is not " *
        "finite"))
    scaled = G ./ norms ./ transpose(norms)
    least = minimum(hermitianEigenvalues(hermitianPart(scaled)))
    least > tolerance || throw(ArgumentError(
        "the quadratic's equalities (Equalities) are not independent: the " *
        "least eigenvalue of their columns' Gram matrix, columns of unit " *
        "norm, is $(Float64(least)), within the tolerance $tolerance of " *
        "zero. State each identity once"))
    return nothing
end
