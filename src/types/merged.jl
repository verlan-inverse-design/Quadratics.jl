# The merged solve's state (src/solve/merged/).

# What is of the columns alone: the unit columns of the equalities (`p` of
# them, first) and of the basis in the factor's order, U = Q_E T_E (`Ut`:
# Uᴴ, for the products in the wide type; `TEw`: T_E in that type), the
# equalities' offsets on their unit columns, φ′, and the squared length of
# each row of Q_E, its leverage. `order`: the form's columns in the
# factor's order. `columns`: the package's array of the unit columns that
# the factor was made of, which is the same array from point to point while
# the package's held basis serves; `given`: where the package folds nothing
# and so holds nothing, the stored columns themselves, to compare. `rung`:
# :basis (T_E read off the basis), :cholQR2 or :householder (the basis had
# no factor: made of U). `base`: nothing, or for a setup in the basis of a
# point's pointwise factorization (`_inFactorBasis`) the setup of the columns
# that it was brought from. `sets`: nothing, or for the setup of groups in
# sets that share no row (`_columnSets`) each set's own setup with its rows
# and its columns here; `parts`: the rows and columns of the sets of
# columns that share no row as the columns stand (none: all as one), by
# which the point's Gram matrix is formed. U, Q_E and the leverages are over
# the rows, where the quadratic's arrays are. `wide`:
# the columns on the host with their adjoint laid out, for the products in
# the wide type, made when a round first asks (`_hostColumns`); `twin`: for a
# setup on a device, the same on the host, made when a round or a
# certificate first asks (`_hostTwin`).
struct _ColumnFactor{T<:Number, RealT<:Real, TW<:Number,
                     TU<:AbstractMatrix{T}, TQ<:AbstractMatrix{T},
                     TL<:AbstractVector{RealT}}
    n::Int
    p::Int
    order::Vector{Int}
    U::TU
    QE::TQ
    TE::Matrix{T}
    TEw::Matrix{TW}
    φ::Vector{TW}
    leverage::TL
    columns::Any
    given::Any
    rung::Symbol
    base::Any
    sets::Any
    parts::Vector{Tuple{Vector{Int}, Vector{Int}}}
    wide::Base.RefValue{Any}
    twin::Base.RefValue{Any}
end

# What a caller keeps from point to point: the package's held bases (of the
# groups as one, by the group's number, as a `SolveSetup` keeps them), the
# equalities that they were made beside, the factor made of the basis's
# columns, and the last point, whose raised rows the next starts from.
# `made`, `served`: how often the factor was made and how often it served as
# it was. `keys`, `parts`: for groups in sets that share no row, the sets
# and what is held of each. `device`: whether what is held was made on a
# device; on the other side none of it serves (`_heldOn!`).
mutable struct _HeldFactor
    const bases::Dict{Int, _HeldBasis}
    beside::Any
    setup::Union{Nothing, _ColumnFactor}
    point::Any
    made::Int
    served::Int
    keys::Any
    parts::Vector{_HeldFactor}
    device::Bool
end

# A system solved in the wide type by refinement on a factorization of its
# rounding to the working precision (`_solveSmall!`): a point's small
# system, or the dense point's matrix. Each has its product in the wide
# type (`_timesSmall`), the factorization in the working precision (`F`,
# with `definite`), the system formed in the wide type (`_wideSystem`), and
# fields for that system's LU factorization (`wide`) and for the steps and
# the solves in the wide type taken (`steps`, `widened`).
abstract type _RefinedSystem{T<:Number, TW<:Number} end

# The small system I + Ŝ of a point, Ŝ = T̂₂₂WT̂₂₂ᴴ with T̂ = T_D T_E and its
# block of the columns that are not the `p` equalities': the two factors
# with their adjoints laid out (`TDt`, `TEt`: the products in the wide type
# take a matrix of the working precision, `_wideTimes`), W in the wide
# type, the factorization of fl(I + Ŝ) in the working precision (`F`:
# Cholesky's upper factor where it is positive definite, `definite`, else
# its LU factorization), and I + Ŝ's LU factorization in the wide type,
# formed only where the iterations do not settle. `steps`, `widened`: the
# steps of refinement and of GMRES taken, and the solves taken in the wide
# type. `words`: in double precision the arrays that a product of a factor
# with a vector of the wide type is formed in (`_smallTimes`: the kernel's
# three words and a column of that type, of the factors' order), a
# system's own; nothing for another type.
mutable struct _SmallSystem{T<:Number, TW<:Number} <: _RefinedSystem{T, TW}
    const p::Int
    const TD::Matrix{T}
    const TDt::Matrix{T}
    const TE::Matrix{T}
    const TEt::Matrix{T}
    const W::Matrix{TW}
    const F::Union{Matrix{T}, LUFactorization}
    const definite::Bool
    wide::Union{Nothing, LUFactorization}
    steps::Int
    widened::Int
    const words::Union{Nothing, Tuple{Matrix{Float64}, Matrix{Float64},
                                      Matrix{Float64}, Matrix{TW}}}
end

# A point: the setup at a diagonal d, raised to d̂ on the rows `raised`,
# with its small system, the force f, and for the rows raised the small
# matrices of their correction (δ, Q_E's rows, M_S and K with its
# factorization, in the wide type; nothing where no row is raised). `form`:
# the form on the basis that the core was taken from (the count's
# certificate reads its coefficients; nothing else does, and it is no part
# of the point's type, which the solves are compiled for). `pointwise`:
# nothing, or for a quadratic with couplings the factorization of its
# pointwise part, in whose basis the setup, d and the solves are
# (`_pointwiseAt`). `done`: what it took. d and d̂ are over the rows, where
# the setup's arrays are.
struct _FactoredPoint{T<:Number, RealT<:Real, TW<:Number,
                      TS<:_ColumnFactor{T, RealT, TW},
                      TD<:AbstractVector{RealT}, TC, TP}
    setup::TS
    d::TD
    d̂::TD
    raised::Vector{Int}
    small::_SmallSystem{T, TW}
    f::Vector{TW}
    correction::TC
    form::Any
    pointwise::TP
    done::NamedTuple
end

# The dense point's matrix NᴴAN in the wide type (`A`), for its solves by
# refinement: its words' matrices side by side in the working precision,
# [A_hi A_lo] (`words`: the products in the wide type are the package's
# kernel's, `_timesWords`; where the wide type is the hardware's, A
# itself), the factorization of fl(A) in the working precision (`F`:
# Cholesky's upper factor where it is positive definite, `definite`, else
# its LU factorization), and A's LU factorization in the wide type, formed
# where a solve first needs it (the first solve of a system of at most
# `_DENSE_WIDE` rows, each of whose solves is by it) or where the
# condition number is read in that type (`_denseCondition`). `steps`,
# `widened`: the steps of refinement and of GMRES taken, and the solves
# taken in the wide type.
mutable struct _DenseSystem{T<:Number, TW<:Number} <: _RefinedSystem{T, TW}
    const A::Matrix{TW}
    const words::Union{Matrix{T}, Matrix{TW}}
    const F::Union{Matrix{T}, LUFactorization}
    const definite::Bool
    wide::Union{Nothing, LUFactorization}
    steps::Int
    widened::Int
end

# A point solved densely on the equalities' subspace, in the wide type: an
# orthonormal basis N of the subspace's directions (nothing without
# equalities: every direction) with the words of N and of Nᴴ
# (`Nwords`, `Ntwords`, as `_DenseSystem` has A's), a point of the subspace
# (`origin`), NᴴAN with what its solves need (`system`), and q's own
# right-hand side on N. For the counts: the bounds of the matrix's
# formation, entry by entry (`bound`), what the basis's rounding may change
# of the quadratic on those directions, as a part of ‖A‖ (`interval`), and
# a bound of ‖A‖ (`scale`). `wall`: nothing, or what the point was made
# beside, (; columns, options): the columns of the wall's span as the point
# was given them (a copy; for a part of a quadratic its piece of the span,
# `_spanWithin`), and the options that a span's point would have made the
# held quadratic's point with. The solve takes the quadratic whole and
# reads neither; a refinement's correction is the held quadratic's
# (`_heldCorrection`).
struct _DensePoint{T<:Number, TW<:Number}
    n::Int
    N::Union{Nothing, Matrix{TW}}
    Nwords::Union{Nothing, Matrix{T}, Matrix{TW}}
    Ntwords::Union{Nothing, Matrix{T}, Matrix{TW}}
    origin::Union{Nothing, Vector{TW}}
    A::Matrix{TW}
    system::_DenseSystem{T, TW}
    force::Vector{TW}
    bound::Matrix{Float64}
    interval::Float64
    scale::Float64
    wall::Union{Nothing, NamedTuple}
    done::NamedTuple
end

# A point of a quadratic with rule parts, 𝒫 = D + Ξ + R the pointwise and
# rule parts: the package's setup of the quadratic without its factor
# groups (`bare`, with the method and the workspace of its solves), kept
# for every right-hand side; the columns' factor [F′ U′] = Q_E T_E, as the
# other points have it; Y = 𝒫⁻¹Q_E and N = Q_EᴴY; the core W and the force
# f; the small system of the columns' forces with its LU factorization, in
# the wide type; and x₀, the package's solve of the bare quadratic's own
# right-hand side. `count`: the package's count for 𝒫 (nothing where it has
# none); `lengths`: the lengths of Y's columns; `bound`: what a solve may
# cancel before it takes a round by itself.
struct _RulePoint{T<:Number, RealT<:Real, TW<:Number}
    bare::Quadratic
    package::Any
    method::Any
    workspace::Any
    setup::_ColumnFactor{T, RealT, TW}
    Qt::Matrix{T}
    Y::Matrix{T}
    lengths::Vector{Float64}
    N::Matrix{TW}
    W::Matrix{TW}
    f::Vector{TW}
    F::LUFactorization
    x₀::Vector{T}
    count::Union{Nothing, Int}
    bound::Float64
    done::NamedTuple
end

# A point with the wall's span eliminated: the point of the quadratic held
# to the span's complement (`held`, the span's columns its equalities), the
# package's span, and the span's part of A⁻¹ = B⁺ + VΘ⁻¹Vᴴ with the span's
# coefficients at the quadratic's own right-hand side (`stationary`; with
# rule parts they are read at each solve, `_ruleSpanSolve`). The inner
# point is in factored form, dense or a rule's; its solves are compiled for
# the point that arrives, as a quadratic's own are. `Vwords`, `Vtwords`: V
# and its adjoint as their words' matrices, which the products of a solve
# with them take (`_wordsOf`, `_spanPart`).
struct _SpanPoint
    inner::Any
    held::Quadratic
    span::Any
    V::Matrix
    Vwords::Matrix
    Vtwords::Matrix
    θ::Vector
    stationary::Vector
    done::NamedTuple
end

# A quadratic whose blocks fall into sets that nothing joins
# (`_solveComponents`), as the points of its parts: each part's blocks and rows,
# its quadratic (the one that is solved, `_splitPoint`) and that quadratic's
# point.
struct _SplitPoint
    n::Int
    parts::Vector{NamedTuple}
    done::NamedTuple
end

# A point made on the host for a quadratic whose arrays are on a device:
# the point, the quadratic brought to the host (the package's `_movedTo`),
# and an array of the device, where the solutions go back. The factored
# form's point is made on the device; the others' work in the wide type is
# the host's (a wall's span, rule parts, the dense solve), and they are
# made there whole.
struct _HostPoint
    point::Any
    quadratic::Quadratic
    like::AbstractArray
    done::NamedTuple
end

# The merged solve's setup of a quadratic, what its right-hand sides share
# (src/solve/merged/setup.jl): the point, the quadratic that is solved (the
# realification of a mixed one), the method, the bound of ‖A‖, the
# projector of that quadratic's equalities, the wall's span as it was
# named (a copy; nothing without one), the count of A's negative
# eigenvalues with the status that it gives, how many of the status's
# counts were taken again in the wide type, and the rank of the columns
# that the point holds (`_factorColumns`).
struct _MergedSetup{TP, TQ<:Quadratic, TE, TS}
    point::TP
    quadratic::TQ
    method::DirectSolve
    normA::Float64
    projector::TE
    span::TS
    negativeCount::Union{Nothing, Int}
    status::Symbol
    reformations::Int
    coreRank::Int
end

# The term of a column's sum in the wide type TW, conj(u)x of an entry u of
# the working precision and an entry x (src/linalg/rows.jl, `_adjointWide`):
# a type of its own, so that a device's kernel is compiled for TW.
struct _WideTerm{TW} end
