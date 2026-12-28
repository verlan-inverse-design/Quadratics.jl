# Twice the working precision (developer notes §1, "Into the working type",
# and §6): the extended type of each working type, the computations in it,
# what comes back into the working type, and the product of a matrix of the
# working type with one of the extended type. Its kernel for Double64,
# `_addTwiceTimes!`, is in julia.jl.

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

# The runs of rows that two arrays share, as pairs of ranges, in panels of
# at most `_PANEL` rows, so that what a product takes of them stays in
# cache.
_panels(runs::Vector)::Vector =
    [(first(rows)+k:min(first(rows) + k + _PANEL - 1, last(rows)),
      first(others)+k:min(first(others) + k + _PANEL - 1, last(others)))
     for (rows, others) in runs for k in 0:_PANEL:length(rows)-1]
const _PANEL = 256

# Y += MX in the element type of Y and X, wider than M's: by a product where
# the hardware has it, for Double64 by `_addTwiceTimes!`, and term by term
# otherwise.
_addTimes!(Y::AbstractMatrix{TE}, M::AbstractMatrix,
           X::Matrix{TE}) where {TE <: LinearAlgebra.BlasFloat} =
    multiply!(Y, TE.(M), X, true, true)
function _addTimes!(Y::AbstractMatrix{TE}, M::AbstractMatrix,
                    X::Matrix{TE}) where {TE}
    for c in axes(X, 2), l in axes(X, 1), k in axes(M, 1)
        Y[k, c] += TE(M[k, l]) * X[l, c]
    end
    return Y
end
_addTimes!(Y::AbstractMatrix{Double64}, M::AbstractMatrix{Float64},
           X::Matrix{Double64}) = _addTwiceTimes!(Y, Matrix(M), X)
function _addTimes!(Y::AbstractMatrix{Complex{Double64}},
                    M::AbstractMatrix{<:Union{Float64, ComplexF64}},
                    X::Matrix{Complex{Double64}})
    # By the real and the imaginary parts of the sums over M's.
    parts = [real.(M) imag.(M)]
    Y .= complex.(_addTwiceTimes!(real.(Y), parts, [real.(X); .-imag.(X)]),
                  _addTwiceTimes!(imag.(Y), parts, [imag.(X); real.(X)]))
    return Y
end
