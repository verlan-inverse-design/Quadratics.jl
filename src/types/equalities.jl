# The types of a quadratic held to equalities in a solve
# (src/quadratic/equalities.jl, src/solve/restricted.jl).

"""
    EqualityProjector

The projector onto the directions of S, {v : Fᴴv = 0}, of a quadratic held
to equalities ([`Equalities`](@ref)): P = I − F G⁻¹ Fᴴ with the Gram matrix
G = FᴴF of the equalities' columns, formed and factored once, on the host.
[`equalityProjector`](@ref) makes one and [`ontoEqualities!`](@ref) applies
it. Its fields: the equality groups as the quadratic holds them (`groups`,
on its `layout`), each group's columns in their stacking (`columns`),
`gram` with its `factorization`, and the equalities' offsets φ in the same
stacking (`offsets`), on the host. It holds the equalities as they were
when it was made.
"""
struct EqualityProjector{TG, TM<:AbstractMatrix, TF, TO<:AbstractVector}
    layout::BlockLayout
    groups::Vector{TG}
    columns::Vector{UnitRange{Int}}
    gram::TM
    factorization::TF
    offsets::TO
end

# Internal: a quadratic held to equalities as the iterative methods take it
# (src/solve/restricted.jl): the restricted quadratic, an ordinary one whose
# operator is A on S's directions and σ on the equalities' span; the
# projector onto the directions; σ; normBound of the quadratic itself, the
# scale of the certificates taken back to it; the products with the
# pointwise part that forming it took (one per equality); for a
# preconditioner held to the directions (`_HeldPreconditioner`), the
# equalities' columns F on every row (n × m, on the quadratic's device)
# with G⁻¹ = (FᴴF)⁻¹ (on the host); and the quadratic it was formed from,
# whose parts a preconditioner made for it without its equalities reads
# (`_columnsPreconditioner`). A Lagrangian's evaluation slot keeps the one
# of its assembled quadratic (`_EvalSlot`).
struct _Restricted{TQ<:Quadratic, TP<:EqualityProjector, RealT<:Real,
                   TF<:AbstractMatrix, TG<:AbstractMatrix, TO<:Quadratic}
    quadratic::TQ
    projector::TP
    σ::RealT
    normA::RealT
    products::Int
    F::TF
    gramInverse::TG
    source::TO
end
