# The columns' basis (src/solve/columnBasis.jl).

# A factor group's columns on a rough basis of them, whose members are apart
# from each other (src/solve/columnBasis.jl; developer notes §6, "The
# columns' basis"). Each of the basis's m columns u′_a is a column of the
# group (`own[a]`) or one of `rests`, on the group's device (`rest[a]`; zero
# for a copy): what is left of a column off the others, or a column of the
# equalities beside the group. Those are the first of `rests`, numbered in
# `own` after the group's r columns, and stand before its own in the basis.
# The group's columns and factored arguments are, x whatever it is,
#
#     u_j = U′R_j,   u_jᴴx + β_j = R_jᴴ(U′ᴴx + β′) + δ_j.
#
# R (m × r, and a column more for each equality's) has a copy's column as a
# unit vector, and δ_j is the constant that a column in the span of the
# others leaves, zero for one that is not. `lowR` is what the rounding of R
# lost: the passes add up coefficients of sizes far apart, and R + `lowR`
# is their sum to twice the working precision, on which the group's core is
# formed where its terms cancel (`_decomposedForm`). `gram` is U′ᴴU′, `order`
# the basis's columns as they were taken, each apart from the span of those
# before it, and `L` the Cholesky factor of their Gram matrix in that order,
# the columns scaled to unit norm. All but `rests` on the host. Nothing
# writes one that is made.
struct _ColumnBasis{T<:Number, TU<:AbstractMatrix}
    own::Vector{Int}
    rest::Vector{Int}
    rests::Union{Nothing, TU}
    gram::Matrix{T}
    R::Matrix{T}
    lowR::Matrix{T}
    β::Vector{T}                          # β′
    δ::Vector{T}
    order::Vector{Int}
    L::Matrix{T}
end

# One term of a group's core on the group's unit columns (`_coreTerm`,
# src/solve/columnBasis.jl): W = R̃CR̃ᴴ, Hermitian to the bit, f = R̃Cβ̃ and
# κ = β̃ᴴCβ̃ in the extended type X, no entry taken for zero, with the sizes
# of the terms that every entry was summed from (`terms` for W, `along` for
# f) and, apart, of those through a column that left the basis (`lost`,
# `lostAlong`), in the type S of X's first word. A group's core at a point
# is its terms' sum by their weights there (`_summedCore`). Nothing writes
# one that is made.
struct _CoreTerm{X<:Number, RealX<:Real, S<:Real}
    W::Matrix{X}
    f::Vector{X}
    κ::RealX
    terms::Matrix{S}
    lost::Matrix{S}
    along::Vector{S}
    lostAlong::Vector{S}
end

# The basis of a factor group's columns as a caller's `SolveSetup` holds it
# from one assembly of the quadratic to the next (`_groupBasis!`,
# src/solve/columnBasis.jl): of the columns that stay as they are, found by
# comparing the group with copies of what the basis was made for. The others
# (`written`: every column seen to change) join it anew at each use. It holds
# for the equalities it was made beside, whose offsets and products stand
# after the group's columns' in `offsets` and `gram`.
mutable struct _HeldBasis{T<:Number, RealT<:Real, TU<:AbstractMatrix}
    const given::TU                       # the group's columns then,
    const offsets::Vector{T}              # their offsets (on the host)
    const gram::Matrix{T}                 # and their Gram matrix (likewise)
    const written::Vector{Bool}
    basis::_ColumnBasis{T, TU}
    # For each column of the basis, the weight that arrived on it from the
    # columns folded onto it over its own when the basis was made
    # (`_arrivals`): how far it may drift is relative to that.
    ratios::Vector{RealT}
    columns::Union{Nothing, TU}           # U′, once formed
    # The group on it at the last point, where no column is written, with the
    # core that it had there (`_foldedGroup!`).
    folded::Union{Nothing, NamedTuple}
end
