# The internal state of the wall's span (src/solve/wall.jl,
# src/solve/wallProducts.jl).

# The wall's span for the direct methods (src/solve/wall.jl; developer notes
# §6, "The wall's span eliminated"): Z, an orthonormal basis of the columns
# a caller names (n × K, on the quadratic's device), on S's directions for
# a quadratic held to equalities; ΠW, AZ projected onto the span's
# complement (on S), the right-hand sides of the span's fields there; and,
# on the host in the extended precision, for its products: `basis`, the
# span's columns as the Schur complement takes them (Z, and P_F Z with
# equalities, exactly on S's directions), ZᴴAZ of those columns (K × K),
# the projector onto the complement of the held quadratic's equality
# columns, q's own and the stored Z (`complement`), and Ax₀ for x₀ the
# point of least norm on S (`origin`; nothing without equalities' offsets).
# Besides: the bound ‖A‖ ≤ normA; `host`, the quadratic whose parts the
# products are formed from, on the host: the one asked for as it is given,
# which the one that the span is eliminated on may be the solved form of
# (its groups on their columns' bases), and the rounding of S̃ is then
# allowed for by the terms of `host`, not by normA (`byTerms`;
# `_termsRounding`); the projector of q's own equalities in the working
# precision (`equalities`; nothing without any); and a copy of the caller's
# columns, which a later call's are compared with where a setup is kept
# (`_sameSpan`). By products, beside stiff columns that are held
# (`_stiffHeld`), the span is that of the quadratic which holds them,
# `complement` the projector off their columns too, and `stiff` what the
# extended precision reads of the columns (`_stiffInSpan`), nothing without
# any.
struct _WallSpan{TZ<:AbstractMatrix, TB<:AbstractMatrix, TG<:AbstractMatrix,
                 RealT<:Real, TQ, TP<:EqualityProjector, TE, TO,
                 TC<:AbstractMatrix, TS}
    Z::TZ
    ΠW::TZ
    basis::TB
    ZAZ::TG
    normA::RealT
    host::TQ
    byTerms::Bool
    complement::TP
    equalities::TE
    origin::TO
    columns::TC
    stiff::TS
end

# The complement's structure at the shifts of the counts with the wall's
# span (src/solve/wall.jl): the quadratic held to the span's complement
# (`_wallQuadratic`) and the method, and either the shifted systems of the
# whole quadratic or a block plan's parts (the plan, the chunks' quadratics
# and shifted systems, the scales, the border and its workspace), with the
# whole quadratic's systems made where a shift cannot be composed; d_max,
# which is A's; and how many of its counts' bordered matrices were formed
# again in the extended precision (`reformations`).
struct _WallShifts{TQ, TM, RealT<:Real}
    quadratic::TQ
    method::TM
    whole::Base.RefValue{Any}
    chunked::Any
    dMax::RealT
    workspace::Workspace
    reformations::Base.RefValue{Int}     # of the counts taken through it
end

# The complement's solves by products, for a setup with the wall's span
# (`_WallSetup`'s `inner` where the method is conjugate gradients;
# src/solve/wallProducts.jl): the method; the
# restricted quadratic of the quadratic held to the span's complement
# (src/solve/restricted.jl), which the iterations run on; the caller's
# directions for them to deflate (nothing for none); and of the span's own
# solve, X_W = B⁺ΠAZ: its status, residual, iterations and products
# (`spanSolve`), its direction of negative curvature (nothing without
# one), and what it leaves of the span's coupling to its complement,
# ‖P⊥AṼ‖_F for Ṽ = Z − X_W (`coupling`). `allowance` is the rounding of the
# span's Schur complement in the extended precision, below which the sign
# of one of its eigenvalues is not resolved, and `products` counts the
# products with A that the set-up took, the host's in the extended
# precision among them. `kept` is what the complement's solves share from
# one to the next (`_CGKept`): the span's own solve made it. `stiff` is the
# stiff columns' structure of the quadratic the setup was asked for
# (`_stiffHeld`, src/solve/iterative/stiff.jl), where it has stiff columns to
# hold: the setup is then that of the quadratic which holds them, the span
# on their directions, and a solve holds them first ("Stiff columns
# first", src/solve/wallProducts.jl); nothing otherwise.
struct _ComplementProducts{TM<:SolveMethod, TR<:_Restricted, TD, TV, TK, TS}
    method::TM
    restricted::TR
    deflation::TD
    spanSolve::NamedTuple{(:status, :residual, :iterations, :products),
                          Tuple{Symbol, Float64, Int, Int}}
    direction::TV
    coupling::Float64
    allowance::Float64
    products::Int
    kept::TK
    stiff::TS
end

# A solve's setup with the wall's span eliminated (src/solve/wall.jl): the
# setup of the quadratic held to the span's complement (`inner`, of
# `quadratic`: a direct method's, or conjugate gradients' solves there,
# `_ComplementProducts`), the span, its part of A⁻¹ = B⁺ + VΘ⁻¹Vᴴ (V, n × K
# on the device, with VᴴAV = Θ, and Θ's diagonal θ: the Schur complement on
# the span, diagonalized; not a number where the complement's system is
# singular), the span's coefficients at solve(q), what V reads of its
# right-hand side (`stationary`: K, on the host; `_stationaryMeasure`), and
# for a direct method the shifts for the counts, and the count of negative
# eigenvalues and the status from them (by products: nothing, nothing and
# the status of the span's solve).
struct _WallSetup{TI, TQ, TS<:_WallSpan, TX<:AbstractMatrix, RealT<:Real,
                  TO<:AbstractVector, TW}
    inner::TI
    quadratic::TQ
    span::TS
    V::TX
    θ::Vector{RealT}
    stationary::TO
    shifts::TW
    negativeCount::Union{Nothing, Int}
    status::Symbol
end

# What a check with the wall's span reads of a count beside its value
# (`_wallCount`, src/solve/wall.jl), and the iterate that its counts step.
# `quotient` is a Rayleigh quotient that bounds λ_min above, a shift for
# the check's search: where the count certified that none of B's
# eigenvalues lies below its shift, that of the count's vector Ṽu, u S̃'s
# eigenvector of its least eigenvalue (`_wallReadings`); otherwise that of
# `iterate`, a unit column off the span, after one step of inverse
# iteration on B at the count's shift (`_complementStep!`, which `steps`
# counts); nothing where the count gave neither. `reach` is how near its
# shift the count can decide an eigenvalue, by its own bound (zero where it
# formed none, or one that says nothing of that eigenvalue): from a shift
# whose count is undecided, the search steps by it and stops within it.
mutable struct _WallProbe{RealT<:Real}
    quotient::Union{Nothing, RealT}
    reach::RealT
    iterate::Union{Nothing, AbstractMatrix}
    steps::Int
end

# What a direct definite check with the wall's span starts from where the
# caller holds the setup of an evaluation slot's solve with the same span
# (`_setupCheckStart`, src/solve/wall.jl): the span and the complement's
# structure at the shifts
# for the check's method, sharing what the setup's own holds at every shift.
struct _WallStart{TS<:_WallSpan, TW<:_WallShifts}
    span::TS
    shifts::TW
end
