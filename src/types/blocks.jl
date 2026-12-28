# The types of blocks and couplings (src/blocks.jl): the layout of a
# variable in blocks, and a pointwise coupling between two of them.

# The marker of BlockLayout's internal constructor from rows.
struct _Rows end

"""
    BlockLayout(sizes; fields = nothing)

The split of x ∈ 𝔽ⁿ into K blocks, x = (x₁, …, x_K): the block sizes nₖ (all
positive) and their offsets oₖ = n₁ + … + nₖ₋₁, so that block k is
`x[oₖ+1 : oₖ+nₖ]`. Held on the host. A quadratic with n = 0 has no blocks.
Use [`blockCount`](@ref), [`blockRange`](@ref) and [`blockView`](@ref) rather
than the fields.

With `fields`, one of `:real` and `:complex` per block, the layout is mixed
(developer notes §3): x lies in V = ⊕ₖ 𝔽ₖ^{nₖ}, and its vectors are real,
each complex block interleaved, the real and imaginary parts of each of its
nₖ coordinates side by side in 2nₖ entries. `sizes` gives the coordinates;
the layout keeps the rows each block occupies in a vector, its realified
size, so that `blockRange(layout, k)` is the range of block k in the real
vectors. [`blockSize`](@ref) gives the coordinates, [`blockField`](@ref) the
field. Without `fields` every block has the field of the quadratic's
element type.
"""
struct BlockLayout
    sizes::Vector{Int}      # rows in a vector: 2nₖ for a complex block of
    offsets::Vector{Int}    # a mixed layout, nₖ otherwise
    fields::Union{Nothing, Vector{Symbol}}
    function BlockLayout(sizes::AbstractVector{<:Integer};
                         fields = nothing)::BlockLayout
        all(>(0), sizes) || throw(ArgumentError(
            "block sizes must be positive; got $(collect(sizes))"))
        fields === nothing &&
            return BlockLayout(_Rows(), collect(Int, sizes), nothing)
        fields = _checkFields(fields, length(sizes))
        rows = [field === :complex ? 2 * Int(n) : Int(n)
                for (n, field) in zip(sizes, fields)]
        return BlockLayout(_Rows(), rows, fields)
    end
    # Internal: from the rows of each block (the realified sizes of a mixed
    # layout), whose fields are checked.
    function BlockLayout(::_Rows, rows::Vector{Int},
                         fields::Union{Nothing, Vector{Symbol}}
                         )::BlockLayout
        offsets = isempty(rows) ? Int[] : vcat(0, cumsum(rows)[1:end-1])
        return new(rows, offsets, fields)
    end
end

# The rule labels of a quadratic's K blocks: a symmetric K × K matrix of
# :matrix and :rule that stores the pairs labelled :rule alone, (k, l) with
# k ≤ l, and reads :matrix everywhere else. A quadratic rarely has a rule,
# and a matrix of symbols for every one of them was K² words each, 128 MB
# at 4000 blocks (developer notes §9, "Nothing computed twice").
struct _RuleLabels <: AbstractMatrix{Symbol}
    blocks::Int
    rule::Set{Tuple{Int, Int}}
end

"""
    RuleUndefinedError(k, l, operation)

Thrown by every operation on a quadratic with a block (k, l) labelled
`:rule` but no rule term for it: a diagonal label without a
[`RuleTerm`](@ref), or an off-diagonal one outside the blocks of one rule
over variable fields (otherwise a rule lives on one block, and other blocks
couple to its ports). Constructors, accessors, `copy`, `adapt` and `show`
do not throw.
"""
struct RuleUndefinedError <: Exception
    k::Int
    l::Int
    operation::String
end

# Pointwise entries of A between two blocks k < l by a one-to-one index map,
# A[blockRange(k)[rows[i]], blockRange(l)[cols[i]]] = ξ[i], and their
# Hermitian mirror, with the global indices of the gathers once placed in a
# quadratic. `ports` names the port of each side: port 1 is the block's own
# coordinates, and port j ≥ 2 of a block with a port rule is that rule's
# output Lⱼxₗ (src/rules/). Constructors and documentation: src/blocks.jl.
struct PointwiseCoupling{T<:Number, TV<:AbstractVector{T}, TI}
    k::Int
    l::Int
    rows::Vector{Int}
    cols::Vector{Int}
    ξ::TV
    globalRows::TI   # oₖ .+ rows (a range, or on ξ's device); nothing unplaced
    globalCols::TI   # oₗ .+ cols
    ports::Tuple{Int, Int}
end

# Index sets for gathers and scatters (`_indexSet`): a range where the indices
# are contiguous, and otherwise a device vector of type TI.
const _Indices{TI} = Union{UnitRange{Int}, TI}
