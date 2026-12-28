# The Hermitian eigenvalue problem of an extended type by the package's
# rotations, started from the eigenvectors of the matrix's rounding to the
# precision below: asked by the session on the solve (2026-12-28) after the
# fan-out study's trial on the wall's matrices (experimental/dualSolveClocks,
# "Which checks are the dear ones"), with the signatures of
# `hermitianEigen(::JuliaBackend, A)` and `hermitianEigenvalues`, so that it
# can be moved into src/linalg/julia.jl.
#
# A in the type T is rounded to the type below, W (Float64 for Double64,
# Double64 for BigFloat); W's eigenvectors V are taken by the same
# rotations (in Float64 they cost a small part of Double64's, and W's own
# are turned in their turn), made orthonormal in T by steps of Newton and
# Schulz, V ← V(3I − VᴴV)/2, each of which squares VᴴV − I, until that is
# T's rounding; and H = VᴴAV is formed in T. H is diagonal to W's rounding,
# each off-diagonal entry by the size of its two diagonal ones, and the
# rotations in T then finish in two or three sweeps where they take seven
# to ten from A itself.
#
# What it returns is as right as today's: V is orthonormal to T's rounding,
# so H has A's eigenvalues each to that rounding of its own size (a
# congruence by I + E moves an eigenvalue by at most 2‖E‖ of itself,
# Ostrowski), and the rotations on H are the package's own.
#
# Why the rotations for V and not LAPACK's vectors: a graded matrix. The
# rotations' eigenvectors of a graded matrix are graded with it, each
# entry right by its own size, so that VᴴAV is formed without a small
# eigenvalue's entries being rounded at the size of a large one's; LAPACK's
# vectors of a small eigenvalue are right to ε of the largest only, and
# H then holds the small eigenvalues to ε_T of the largest. It also keeps
# the method one backend's, with no library under it.
#
# A matrix is not turned, and the rotations start from it as they do
# today, where its order is below `TURNED_FROM` (nothing is gained there),
# where T has no type below it, where A is zero or has an entry that is
# not finite, and where W's rotations do not end or their vectors do not
# become orthonormal (neither was seen). A is scaled by a power of two
# before it is rounded, which is exact: a BigFloat's entries past
# Float64's range round to finite ones, and what is then below W's range
# rounds to zero, as a part that W's vectors leave where it is.
#
# With the package's recorded rotations (the restructuring's stage 2,
# `_recordedEigenvalues` and `_accumulatedVectors`) the same start serves:
# `turnedRecorded` returns the rotations on H with V, and the vectors are
# the rotations accumulated on V in place of the identity
# (`turnedAccumulated`), `turnedEigen`'s bit for bit. In the package the
# start would be a fourth field of `_JacobiRotations`.
module TurnedRotations

using LinearAlgebra
import Quadratics
using Quadratics: _checkSquare, _hermitianFromLower, _jacobi!

# The least order that is turned: below it the rotations from the matrix
# itself are as fast (measure.jl, by order).
const TURNED_FROM = 8
# The most steps of Newton and Schulz for W's vectors in T (each squares
# VᴴV − I: a step or two from Float64 to Double64, more to a BigFloat).
const ORTHONORMAL_STEPS = 12

# The type below T whose eigenvectors turn a matrix of T, and Nothing
# where there is none.
const Twice = Quadratics._extendedType(Float64)
turningType(::Type{Twice})::Type = Float64
turningType(::Type{BigFloat})::Type = Twice
(turningType(::Type{Complex{T}})::Type) where {T<:Real} =
    (W = turningType(T); W === Nothing ? Nothing : Complex{W})
turningType(::Type)::Type = Nothing

# The power of two that brings `top` into [1, 2), in `top`'s type.
function powerFor(top::RealT)::RealT where {RealT<:Real}
    e = top isa BigFloat ? exponent(top) : exponent(Float64(top))
    return abs(e) < 1000 ? RealT(ldexp(1.0, -e)) : ldexp(one(RealT), -e)
end

# The eigenvectors of a Hermitian H (both triangles as given) by the
# rotations, started from W's where H's type has a W: unsorted, as the
# sweeps leave them; nothing where the sweeps do not end.
function vectorsOf(H::Matrix{T}, maxSweeps::Integer,
                   from::Integer)::Union{Nothing, Matrix{T}} where {T}
    start = turned(H, maxSweeps, from)
    H, V = start === nothing ? (copy(H), Matrix{T}(I, size(H)...)) : start
    try
        _jacobi!(H, V, maxSweeps)
    catch
        return nothing
    end
    return V
end

# V made orthonormal in its own type, to n times its rounding entry by
# entry, by Newton and Schulz's steps; nothing where they do not get there.
function orthonormal(V::Matrix{T})::Union{Nothing, Matrix{T}} where {T}
    enough = size(V, 1) * eps(real(T))
    for _ in 0:ORTHONORMAL_STEPS
        E = V' * V - I
        size_ = maximum(abs, E)
        size_ <= enough && return V
        size_ < 1 || return nothing
        V = V - V * (E / 2)
    end
    return nothing
end

# H turned: VᴴHV, Hermitian to the bit, and V; nothing where H is not
# turned (`from`: the least order that is).
function turned(H::Matrix{T}, maxSweeps::Integer, from::Integer = TURNED_FROM
                )::Union{Nothing, Tuple{Matrix{T}, Matrix{T}}} where {T}
    W = turningType(T)
    (W === Nothing || size(H, 1) < from) && return nothing
    top = maximum(abs, H)
    (iszero(top) || !isfinite(top)) && return nothing
    rounded = W.(H .* powerFor(top))
    all(isfinite, rounded) || return nothing
    below = vectorsOf(rounded, maxSweeps, from)
    below === nothing && return nothing
    V = orthonormal(T.(below))
    V === nothing && return nothing
    return _hermitianFromLower(V' * H * V), V
end

"""
    turnedEigen(A; maxSweeps = 100, from = TURNED_FROM) -> (values, vectors)

`hermitianEigen(::JuliaBackend, A)` for a Hermitian matrix of an extended
type (the lower triangle read): the eigenvalues in ascending order and the
eigenvectors, by the same rotations, started from the eigenvectors of A's
rounding to the precision below where A is turned (this file's head;
`from` is the least order that is, for the measurements).
"""
function turnedEigen(A::AbstractMatrix; maxSweeps::Integer = 100,
                     from::Integer = TURNED_FROM)::Tuple{Vector, Matrix}
    _checkSquare(A)
    H = _hermitianFromLower(A)
    start = turned(H, maxSweeps, from)
    V = start === nothing ? Matrix{eltype(H)}(I, size(H)...) : last(start)
    start === nothing || (H = first(start))
    _jacobi!(H, V, maxSweeps)
    values = real.(diag(H))
    order = sortperm(values)
    return values[order], V[:, order]
end

"""
    turnedEigenvalues(A; maxSweeps = 100, from = TURNED_FROM) -> values

`hermitianEigenvalues(::JuliaBackend, A)` likewise: the same sweeps on the
same turned matrix without the vectors, so that the eigenvalues are
`turnedEigen`'s bit for bit.
"""
function turnedEigenvalues(A::AbstractMatrix; maxSweeps::Integer = 100,
                           from::Integer = TURNED_FROM)::Vector
    _checkSquare(A)
    H = _hermitianFromLower(A)
    start = turned(H, maxSweeps, from)
    start === nothing || (H = first(start))
    _jacobi!(H, nothing, maxSweeps)
    return sort!(real.(diag(H)))
end

# The same with the package's recorded rotations, where it has them: the
# eigenvalues in ascending order, the rotations on the turned matrix, and
# the vectors that they start from (nothing where A was not turned); and
# the eigenvectors of those in the eigenvalues' order, the rotations
# accumulated on the start as the sweeps accumulate them
# (`_accumulatedVectors`'s loop, from V in place of the identity).
if isdefined(Quadratics, :_JacobiRotations)
    function turnedRecorded(A::AbstractMatrix; maxSweeps::Integer = 100,
                            from::Integer = TURNED_FROM
                            )::Tuple{Vector, Quadratics._JacobiRotations,
                                     Union{Nothing, Matrix}}
        _checkSquare(A)
        H = _hermitianFromLower(A)
        start = turned(H, maxSweeps, from)
        start === nothing || (H = first(start))
        T = eltype(H)
        rotations = Quadratics._JacobiRotations(real(T)[], Tuple{Int, Int}[],
                                                NTuple{4, T}[])
        _jacobi!(H, nothing, maxSweeps, rotations)
        append!(rotations.values, real.(diag(H)))
        return sort(rotations.values), rotations,
               start === nothing ? nothing : last(start)
    end
    function turnedAccumulated(rotations::Quadratics._JacobiRotations{T},
                               start::Union{Nothing, Matrix{T}}
                               )::Matrix{T} where {T}
        n = length(rotations.values)
        V = start === nothing ? Matrix{T}(I, n, n) : copy(start)
        for ((p, q), (J11, J12, J21, J22)) in
                zip(rotations.pairs, rotations.entries)
            for k in 1:n
                vp, vq = V[k, p], V[k, q]
                V[k, p], V[k, q] = vp * J11 + vq * J21, vp * J12 + vq * J22
            end
        end
        return V[:, sortperm(rotations.values)]
    end
end

end # module
