# The types of the pointwise part (src/pointwise.jl, src/linalg/sparseLBL.jl):
# its structure, built with the quadratic, and its factorization at a shift.

# Internal: the structure, built with the quadratic from the coupling patterns.

# The pairs: the coordinates of each, first < second, as index sets (ranges
# for the pairs of an identity coupling between two blocks); and for each
# coupling, the entries of ξ that join a pair and the pairs they join (device
# vectors, used once per factorization), to assemble P's off-diagonal entries.
struct _Pairs{TI}
    first::_Indices{TI}
    second::_Indices{TI}
    entries::Vector{Tuple{TI, TI}}
end

# A front of the multifrontal factorization, over local variables numbered in
# (postordered) elimination order: the variables it eliminates (its columns),
# the static structure below them (its rows), its parent front (0 at a root)
# and children, and what it assembles, as positions in its static layout
# [columns; rows]: each child's rows, and the original off-diagonal entries of
# P it owns, (position of the row variable, of the column variable, coupling,
# index into ξ), where P[row, column] = ξ.
struct _Front
    columns::Vector{Int}
    rows::Vector{Int}
    parent::Int
    children::Vector{Int}
    childPositions::Vector{Vector{Int}}
    entries::Vector{NTuple{4, Int}}
end

# The sparse part: the components of three or more coordinates. Local
# variable v is global coordinate `coordinates[v]` (also on the device, for
# gathers and scatters); `component[v]` numbers its component. The fronts are
# listed children first, so each component's are consecutive, and `chunks`
# groups them into runs of whole components, the units that the factorization
# and its maps run in parallel, of `chunkSizes` variables each. `entries`
# lists P's off-diagonal entries by local variables, (row, column, coupling,
# index into ξ), for the certificate.
struct _SparseStructure{TI}
    coordinates::Vector{Int}
    deviceCoordinates::_Indices{TI}
    component::Vector{Int}
    components::Int
    fronts::Vector{_Front}
    chunks::Vector{UnitRange{Int}}
    chunkSizes::Vector{Int}
    entries::Vector{NTuple{4, Int}}
end

# A factor group in the factor basis: T⁻¹E_gU_g lives on the closure of the
# group's support, the blocks that share a component with it. Its rows are
# U_g's rows copied into place, then T⁻¹ on the pairs it touches (which pairs,
# and the rows of their first and second coordinates in the closure's
# stacking) and on the sparse components it touches (their local variables,
# on the host, and their rows in the stacking). `trivial` when it touches no
# coupled coordinate. With phase-normalized pairs (`_Phases`), the phases of
# the coordinates in the pairs it touches (indices into the phases), and the
# rows Re z and Im z of those coordinates in the stacking, which T⁻¹ rotates
# before the pairs (empty without).
struct _GroupClosure{TI}
    support::Vector{Int}
    copies::_RangePairs
    pairColumns::_Indices{TI}
    pairFirstRows::_Indices{TI}
    pairSecondRows::_Indices{TI}
    sparseVariables::Vector{Int}
    sparseRows::_Indices{TI}
    trivial::Bool
    phaseColumns::_Indices{TI}
    phaseReRows::_Indices{TI}
    phaseImRows::_Indices{TI}
end

# The phase-normalized pairs of a mixed quadratic's realification (developer
# notes §5; the plan's §1.5): two coordinates joined by its couplings and by
# nothing else, at least one of them complex. With a and β the realified
# couplings' values from the other coordinate's first row to the rows Re z
# and Im z of the complex coordinate z that takes the phase, the coupling is
# |ξ| = |a − iβ| to Re z' alone, z' = ωz with ω = (a − iβ)/|ξ|: a
# complex–complex pair becomes the real pairs (Re zᵢ, Re zⱼ') and
# (Im zᵢ, Im zⱼ'), z = zⱼ, of one closed form, so that their pivots pair
# bitwise, and a pair of a real r and a complex z the real pair of r and
# Re z', with the free row Im z'. Then P − σ = T D_T Tᴴ with T = ΦᴴQ, Φ the
# phases' rotations of the rows (Re z, Im z) and Q the pairs'. Index sets on
# the device: the rows of each phase's coordinate (`re`, `im`); for each
# coupling of the realification, the entries that hold a and β and the
# phases they go to; the pairs whose coupling is a phase's |ξ|, with those
# phases, and the pair of each phase's row Re z'; and the rows (Re, Im) of
# every complex coordinate of the pairs, on which D must agree for the
# phases to hold (`_realifiedPointwise`). On the host, the rows Re z of the
# complex coordinates in complex–complex pairs, whose pivots the
# factorization pairs: what tells a rule's proper pixels (developer
# notes §11).
struct _Phases{TI}
    re::_Indices{TI}
    im::_Indices{TI}
    a::Vector{Tuple{TI, TI}}
    β::Vector{Tuple{TI, TI}}
    pairColumns::_Indices{TI}
    pairPhases::_Indices{TI}
    rePairs::_Indices{TI}
    checkRe::_Indices{TI}
    checkIm::_Indices{TI}
    paired::Vector{Int}
end

"""
    PointwiseStructure

The structure of the pointwise part P = D + Ξ of a quadratic with couplings
(the field `q.pointwise`; `nothing` without couplings), built with the
quadratic from the coupling patterns and the factor groups' supports:

- the components that the couplings form: pairs, factored in closed form on
  the device, and larger components, factored by a sparse multifrontal LBLᴴ
  on the host, for which it holds the elimination order (approximate minimum
  degree) and the fronts, in chunks of whole components that the
  factorization and its maps work through on Julia's threads;
- for each factor group, its closure: the blocks that share a component with
  its support, where T⁻¹E_gU_g lives;
- in the realification of a mixed quadratic, its phase-normalized pairs
  (`nothing` otherwise): pairs of a real and a complex coordinate, or of two
  complex ones, that a phase of a complex coordinate makes real pairs, so
  that they factor in closed form too.

It holds no numbers. The solvers factor P − σ = T D_T Tᴴ at each shift they
need, as [`PointwiseFactorization`](@ref) describes (developer notes §5).
"""
struct PointwiseStructure{TI}
    largest::Int
    coupled::Int                 # the number of coupled coordinates
    pairs::_Pairs{TI}
    sparse::Union{Nothing, _SparseStructure{TI}}
    closures::Vector{_GroupClosure{TI}}
    phases::Union{Nothing, _Phases{TI}}
end

# How the solvers factor the pointwise part, P − σ = T D_T Tᴴ: the pivot
# threshold u of the sparse factorization. Constructor and documentation:
# src/pointwise.jl.
struct PointwiseFactorization
    pivotThreshold::Float64
    function PointwiseFactorization(pivotThreshold::Real
                                    )::PointwiseFactorization
        0 < pivotThreshold <= 1 || throw(ArgumentError(
            "pivotThreshold must be in (0, 1]; got $pivotThreshold"))
        return new(pivotThreshold)
    end
end

# Internal: the factorization of P − σ at one shift.

# The eigendecompositions of all pairs, as device vectors along the pairs: the
# eigenvalues of P on each (unshifted), the rotations (cs, sn, φ), the phases
# ω of phase-normalized pairs (a device vector along the phases, `_Phases`;
# nothing without), and the largest backward error.
struct _PairEigen{TR, TV, TW}
    μ₁::TR
    μ₂::TR
    cs::TR
    sn::TR
    φ::TV
    ω::TW
    backwardError::Float64
end

# What the factorization of P − σ computes once per call, for every shift it
# is needed at (`_pairEigen`, src/pointwise.jl): the pairs'
# eigendecompositions (nothing without pairs), and the sparse part's inputs
# on the host (nothing without a sparse part): D on its coordinates, and the
# couplings' values, those that do not reach it left empty on a device.
struct _PointwiseOnce{TP, TD, TX}
    pairs::TP
    sparseD::TD
    sparseξ::TX
end

# The factorization of the sparse part, T = L·blockdiag(Q) over the local
# variables, chunk by chunk, and D_T on all the local variables. The chunks
# share no variable, so each is factored and applied on its own, on Julia's
# threads, with the arithmetic of each row the same for any number of threads.
#
# In a chunk, L is stored by columns in elimination order, flat, so that one
# loop over it applies it: column j eliminates the variable pivots[j], and its
# multipliers below the unit diagonal are L[k] for rows rows[k],
# k in start[j]:start[j+1]-1. The fronts' explicit zeros are left out (adding
# a zero changes no nonzero entry). Then the eigenvectors of the chunk's
# diagonalized pivot blocks: the 2 × 2 pivots as (v₁, v₂, Q₁₁, Q₂₁, Q₁₂, Q₂₂),
# and the blocks left at roots as (variables, Q).
struct _SparseChunk{T}
    pivots::Vector{Int}
    start::Vector{Int}
    rows::Vector{Int}
    L::Vector{T}
    rotations::Vector{Tuple{Int, Int, T, T, T, T}}
    blocks::Vector{Tuple{Vector{Int}, Matrix{T}}}
end

struct _SparseFactor{T, RealT}
    chunks::Vector{_SparseChunk{T}}
    d::Vector{RealT}
end

# P − σ = T D_T Tᴴ over the flat x: D_T as a device vector `d` (d − σ on
# uncoupled coordinates), the pairs' eigendecompositions (shift-invariant, so
# reused for every σ of a call), the sparse part's factorization at σ (on the
# host), and the backward error.
struct _PointwiseFactor{TV, TP, TS}
    d::TV
    pairs::TP
    sparse::TS
    backwardError::Float64
end
