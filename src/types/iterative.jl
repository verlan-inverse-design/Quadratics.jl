# The internal state of the methods by products (src/solve/iterative/):
# conjugate gradients' setup and preconditioners, what they keep from one
# call to the next, and the congruence of a Lanczos run.

# Internal: conjugate gradients.

# What the right-hand sides of a conjugate-gradient solve share (`_cgSetup`,
# src/solve/iterative/preconditioners.jl): ‖A‖, the factorization of the
# pointwise part at 0 (with couplings, for the preconditioner
# T⁻ᴴ|D_T|⁻¹T⁻¹; nothing otherwise), the inverse entries of the diagonal
# preconditioner (nothing
# without one), each rule block's rows and preconditioner (nothing without
# rules or a preconditioner), the deflation space (nothing when there is
# nothing to deflate), the products the setup took, on the restricted
# quadratic of one held to equalities that preconditioner held to their
# directions (nothing without equalities or a preconditioner; `:refused`
# where it cannot be held, and the setup then has none), and the
# preconditioner that keeps columns of the factored part beside the
# pointwise one, where the method asks for it and it is taken
# (`_ColumnsPreconditioner`);
# `:refused` where it asks and the preconditioner is not taken, and nothing
# where it does not ask: M is then the pointwise part's as above.
struct _CGSetup{RealT<:Real, F, M, R, S, H, C}
    normA::RealT
    factor::F
    Minv::M
    rules::R
    deflation::S
    setupProducts::Int
    held::H
    columns::C
end

# A preconditioner that keeps columns of the factored part (developer
# notes §7, "Columns in the preconditioner"): M = P + U₁Λ₁U₁ᴴ, the
# pointwise part P of a quadratic with `kept` columns of its compression,
# held as a quadratic of its own, the thinned quadratic, whose direct
# setup applies M⁻¹ (`_setupSolve!`) and certifies M's count of negative
# eigenvalues, `negativeCount`. `workspace` is the setup's own.
struct _ColumnsPreconditioner{TQ<:Quadratic, TS}
    quadratic::TQ
    setup::TS
    kept::Int
    negativeCount::Int
    workspace::Workspace
end

# A preconditioner M held to the directions of a quadratic's equalities
# (src/solve/restricted.jl; developer notes §7, "The preconditioner held to
# the directions"), for the iterations on its restricted quadratic:
#
#     M_S⁻¹ = P_M M⁻¹ P_Mᴴ + F (G⁻¹/σ) Fᴴ,   P_M = I − V Fᴴ,
#
# with F the equalities' columns (n × m), G = FᴴF and σ the restricted
# operator's value on their span. M⁻¹ is the preconditioner as it is given,
# applied and never read, so that any one serves. V = M⁻¹F (FᴴM⁻¹F)⁻¹
# (n × m, FᴴV = I), for which P_M is the projector onto the directions that
# is orthogonal in M's inner product and P_M M⁻¹ P_Mᴴ the inverse of M on
# the directions. `spanCore` is G⁻¹/σ. All on the quadratic's device.
struct _HeldPreconditioner{TF<:AbstractMatrix, TV<:AbstractMatrix,
                           TS<:AbstractMatrix}
    F::TF
    V::TV
    spanCore::TS
end

# The stacked Gram matrix UᴴU of a quadratic's factor groups over the pairs of
# its block plan (`_stackedGram`), and normBound's factored term ‖U|C|Uᴴ‖
# once it is asked for (`_factoredTerm!`), which the step to the columns'
# basis, the setups of a direct method and of conjugate gradients and the
# bound on ‖A‖ all read. An evaluation slot has the one of its solved form,
# with that form's own arrays, until its next assembly. A caller's
# `SolveSetup` keeps the Gram matrix and the term from one assembly to the
# next with copies of the groups' columns and cores, which validate them bit
# for bit with the rows that the groups stand on, their blocks of the layout
# (`_sameColumns`; `_keptGram!`, src/qcqp/setups.jl); the columns of a
# basis that the `SolveSetup` holds itself (`_HeldBasis`) are kept as they
# are, not copied, since nothing writes them.
struct _KeptGram{VU<:AbstractVector, VC<:AbstractVector, G<:AbstractMatrix,
                 RealT<:Real}
    layout::BlockLayout               # the quadratic's; and each group's
    supports::Vector{Vector{Int}}     # blocks of it,
    columns::Vector{UnitRange{Int}}   # columns' places in `gram`,
    U::VU                             # columns
    held::Vector{Bool}                # (those of a held basis, not copies)
    C::VC                             # and core
    gram::G                           # on the host
    factored::Base.RefValue{Union{Nothing, RealT}}
end

# What conjugate gradients' solves of one quadratic share from one call to
# the next, where a caller keeps it (`_cgKept`, src/solve/iterative/kept.jl;
# a `SolveSetup` of a Lagrangian's evaluation slot, and a setup with the
# wall's span, `_ComplementProducts`): the storage its
# set-up is made in, which no solve works in; the method it was made for
# (`_servesCG`); the stiff columns' structure (`_stiffHeld`: nothing where
# no column is stiff, once `asked`); the restricted quadratic of a
# quadratic held to equalities, where no caller holds it; the iteration's
# set-up (`_CGSetup`), where the iteration runs on this quadratic, with a
# copy of the caller's directions that its deflation space was made from
# (`deflation`; other directions take the same set-up with their own
# space, `_keptCGSetup!`); and the same of the solve it calls on a held
# quadratic (`inner`). Each part is made by the first solve that needs it.
# `gram`, where the caller holds one, is the Gram matrix of this
# quadratic's factor groups (`_keptGram!`), which the bound on ‖A‖ and the
# search for stiff columns then take instead of forming it.
mutable struct _CGKept
    const workspace::Workspace
    const method::ConjugateGradient
    const gram::Union{Nothing, _KeptGram}
    asked::Bool
    stiff::Any
    restricted::Union{Nothing, _Restricted}
    setup::Union{Nothing, _CGSetup}
    deflation::Any
    inner::Union{Nothing, _CGKept}
end

# Internal: preconditioned Lanczos.

# The congruence F of one Lanczos run at the shift σ: x = F x̃ and
# N = Fᴴ(A − σ)F (src/solve/iterative/lanczos.jl). On the restricted
# quadratic of one held to equalities, `held` is an orthonormal basis of
# the scaled span of the equalities' columns, Fᴴ times them, where the
# congruence is held to their directions (`_heldCongruence`), and nothing
# otherwise.
struct _Congruence{Q, F, S, RealT, H}
    q::Q
    factor::F                    # the factorization of P − σ, or nothing
    scaling::S
    σ::RealT
    held::H
end
