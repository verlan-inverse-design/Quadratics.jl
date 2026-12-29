# A scalar constraint (developer notes §10): one quadratic as a family of
# its own, with no compressed constraint.

"""
    ScalarConstraint(q; label, into = nothing)
    ScalarConstraint{T}(q; label, into = nothing)

One constraint q(x) ≥ 0 (or = 0) as a family of one: n_f = 1. Its update
changes nothing and it has no compressed constraint, so its compressed
multiplier stays inactive; it enters an evaluation slot's quadratic as λ_f q,
the multiplier weighting the core of its factored part, all of whose columns
are fixed (and merge with equal fixed columns of other terms). Its point
errors pair q with each column: E[1, 1] = q(x) and E[1, 1 + k] = −yₖᴴAyₖ.
The family holds a copy of q, in T with `{T}`; a scalar constraint is the
family without a combine function. The interval constraint
(1ᵀx − l)(u − 1ᵀx) ≥ 0, for example, is

    ScalarConstraint(Quadratic(n; lowRank = LowRank(
        [((ones(n), -l), (-ones(n), u))]; weights = [-1])); label = :inequality)
"""
ScalarConstraint

function (::Type{ScalarConstraint{T}})(q::Quadratic; label::Symbol,
                                       into = nothing
                                       )::ConstraintFamily where {T}
    R = Quadratic{T}(q)                                  # a copy
    return _newFamily(R, _ScalarUpdate(), nothing, _ScalarErrors(R), 1, label,
                      into, :all)
end

((::Type{ScalarConstraint})(q::Quadratic{T};
                            options...)::ConstraintFamily) where {T} =
    ScalarConstraint{T}(q; options...)

# ScalarConstraint: nothing to write, and the pairing of q with each column.
(::_ScalarUpdate)(R::Quadratic, r)::Quadratic = R

function (errors::_ScalarErrors)(E::AbstractMatrix, x::AbstractVector,
                                 Y::AbstractMatrix)::AbstractMatrix
    q = errors.q
    values = [evaluate(q, x)]
    if size(Y, 2) > 0
        # ŷₖ = (0, yₖ): the quadratic part alone.
        top = fill!(similar(Y, eltype(Y), 1), 0)
        append!(values, [hPair(q, Lifted(top, view(Y, :, k:k)))
                         for k in axes(Y, 2)])
    end
    copyto!(E, reshape(values, 1, :))
    return E
end
