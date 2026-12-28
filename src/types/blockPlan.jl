# The types of a block plan (src/blockPlan.jl, src/chunks.jl).

# The lens of a chunk of a mixed quadratic's block plan, which is the plan of
# its realification (src/blockPlan.jl, developer notes §6, "Mixed chunks"):
# the pointwise structure of the chunk's realified couplings with their
# phase-normalized pairs (`phased`; nothing where the chunk has none), and
# for a proper chunk (complex blocks, complex groups and couplings) the
# template of the complex quadratic whose realification it is (`complex`;
# nothing for any other chunk), with the rows Re and Im of the chunk's
# coordinates among the whole quadratic's (device index sets; nothing for a
# chunk that is not proper); and `twins`, the places among the chunk's
# couplings of the realified couplings of its complex–complex couplings,
# each (reRe, twist) pair named by its first. Each call takes them where the
# values have the realified form exactly (`_chunkQuadratic`).
struct _ChunkLens
    phased::Union{Nothing, PointwiseStructure}
    complex::Union{Nothing, Quadratic}
    reRows::Any
    imRows::Any
    twins::Vector{Int}
end

# A chunk of a block plan: its blocks (sorted), the factor groups and
# couplings that lie on them (indices into the quadratic's), an estimate of
# its work (`_chunkWork`) and its path (:whole or :blocks); for the block
# path, the template of its quadratic (the chunk's layout, labels and
# pointwise structure, which the quadratic of the chunk at each call shares)
# and its rows in the flat x, as a device index set; and for a chunk of a
# mixed quadratic's plan with phase-normalized pairs or proper, its lens
# (nothing otherwise; src/blockPlan.jl).
struct _PlanChunk
    blocks::Vector{Int}
    groups::Vector{Int}
    couplings::Vector{Int}
    work::Float64
    path::Symbol
    template::Union{Nothing, Quadratic}
    rows::Any
    lens::Union{Nothing, _ChunkLens}
end

"""
    BlockPlan

How the direct methods split a quadratic's structure into chunks, worked out
once on the host from the structure alone (the blocks, the factor groups'
supports, the couplings' patterns and the rule blocks), never from values:
the sharing graph of the factor groups, the chunks it falls into and the
path each chunk takes. Made by [`blockPlan`](@ref), which documents it, and
passed to [`solve`](@ref), [`solve!`](@ref) and [`definiteCheck`](@ref) as
`plan`; a call without one makes one (developer notes §6, "Block plans").
"""
struct BlockPlan
    layout::BlockLayout
    # Each factor group's support and its closure, the blocks it reaches in
    # the factor basis of the pointwise part (the support itself without
    # couplings).
    supports::Vector{Vector{Int}}
    closures::Vector{Vector{Int}}
    # The pairs (g, h), g ≤ h, of groups whose closures share a block: the
    # nonzero blocks of the groups' Gram matrices, sorted.
    pairs::Vector{Tuple{Int, Int}}
    # The chunks: the connected components of the sharing graph (blocks
    # joined by a group's closure or a coupling, the blocks of neither in one
    # chunk of their own), or one chunk of every block for the path :whole;
    # and the runs of chunks, consecutive and of about equal work, that run
    # as concurrent tasks.
    chunks::Vector{_PlanChunk}
    runs::Vector{UnitRange{Int}}
    # The border: the factor groups set aside before the chunks were formed
    # (sorted; none without a border), and the blocks that no chunk holds,
    # those that neither a group outside the border nor a coupling joins,
    # which the border's system takes (developer notes §6, "The border").
    border::Vector{Int}
    loose::Vector{Int}
end
