# The check on the wall's complement (developer notes §7, "The check on the
# wall's complement"): a lower bound on λ_min(A) from products with A alone,
# for a check given the span of the wall's near-null space (`wall`), whose
# directions the direct methods eliminate (src/solve/wall.jl). The type is
# in src/types.jl.

"""
    WallComplement(T = Float64; inner, solver, roundingUnits)

The definite check on the wall's complement, from products with A alone
(developer notes §7, "The check on the wall's complement"), for a check
given the wall's span (the keyword `wall` of [`definiteCheck`](@ref), as
the direct methods take it). With Z an orthonormal basis of the span (r
columns) and Π = I − ZZᴴ, `inner` checks B, A held to the span's complement
(Zᴴx = 0, by products: developer notes §7, "Equalities by products"), whose
bottom lies above the wall's eigenvalues, so that its resolution relative to
‖A‖ costs little there; it certifies ℓ_B ≤ λ_min(B). `solver` solves
B X = ΠAZ on the complement, and Ṽ = Z − X spans the directions whose
Schur complement ṼᴴAṼ the span's eigenvalues are read from. For every
μ < ℓ_B,

    λ_min(A) ≥ μ   wherever   ṼᴴAṼ − μṼᴴṼ − HᴴH/(ℓ_B − μ) ⪰ 0,
    H = Π(A − μ)Ṽ,

for any Ṽ with ZᴴṼ invertible: every x is Ṽa + y with Zᴴy = 0, and
xᴴ(A − μ)x = aᴴ(ṼᴴAṼ − μṼᴴṼ)a + 2Re yᴴHa + yᴴ(B − μ)y, whose last two terms
are at least −‖Ha‖²/(ℓ_B − μ). The solve's accuracy moves the bound's
tightness, never its validity: H is the solve's residual less μΠṼ = −μX, so
that with an exact solve the bound gives up μ²‖Xa‖²/(ℓ_B − μ), of the
second order in the span's coupling to its complement. The largest such μ
is found by bisection on r × r matrices, below the bottom Ritz value of A
on Ṽ's span and below ℓ_B, the matrices carrying the products' rounding,
`roundingUnits`·ε·‖A‖ per unit column, as the split certificate's do
([`SplitLanczos`](@ref)).

Options:

- `inner = PreconditionedLanczos(T; signCounts = false)`: the check of B,
  a [`PreconditionedLanczos`](@ref) or a [`SplitLanczos`](@ref), from the
  warm start's part on the complement. B's bottom lies well above the
  wall's eigenvalues, where Lanczos's confirming run alone certifies it at
  less cost than the split (developer notes §7, measured).
- `solver = ConjugateGradient(T; tolerance = √ε)`: the solves on the
  complement, r columns at once; `nothing` takes Ṽ = Z, the span as given,
  whose bound gives up the square of its Ritz vectors' residuals over the
  gap instead.
- `roundingUnits = 100`: the allowance, in units of ε‖A‖ per unit column.

The result: λ, the lower of the bottom Ritz value of A on Ṽ's span and the
inner check's upper end on the complement, with its vector and residual for
A; the bracket (ℓ, λ), with ℓ the bound above (−Inf where the complement's
check certifies A indefinite: its upper end, then λ, is negative); the
inner check's status and counts of work with the solve's and the 2r
products of Z and Ṽ; and in `details.wallComplement`: the span's rank, the
complement's bracket (ℓ_B, θ_B), the Ritz value θ_V on Ṽ's span, the
solve's status, residual, iterations and products, the inner check's
products, the vector of its upper end (`complementVector`, a start for the
next check of a nearby operator), and `fallback`, `:none` where the bound
was formed. Where it is not formed, the result is the inner check's on A
itself, with `fallback` saying why: `:norm` without a finite positive ‖A‖,
`:span` for a span of every direction, `:complement` where the complement's
check certifies neither sign of B, or `:basis` where ZᴴṼ is not invertible.
Without `wall`, the inner check on A, bit for bit.

A quadratic held to equalities of its own takes the span on S, as the
direct methods do: the columns' parts on S's directions, B the quadratic
on the directions of S that they are orthogonal to, and the bound one on
λ_min of A on S's directions. On a Lagrangian's slot whose solve by
conjugate gradients eliminated the same span, the check takes that
solve's Ṽ and makes no solve of its own (`shared` in the details).
"""
WallComplement(T::Type{<:Number} = Float64;
               inner = PreconditionedLanczos(T; signCounts = false),
               solver = ConjugateGradient(T; tolerance = sqrt(eps(real(T)))),
               roundingUnits = 100)::WallComplement =
    WallComplement(inner, solver, roundingUnits)

# Without the wall's span: the inner check on A, bit for bit (held to
# equalities, on the restricted quadratic, the caller's where it keeps it).
_definiteCheck(method::WallComplement, q::Quadratic, warmStart, rng,
               workspace::Workspace,
               restricted::Union{Nothing, _Restricted} = nothing
               )::EigenResult =
    _definiteCheck(method.inner, q, warmStart, rng, workspace, restricted)

# definiteCheck by a WallComplement with the wall's span `wall` (n × r on
# q's device, as `_checkWall` gives it; nothing: the inner check on A), as
# its docstring says. `kept` is what a caller keeps of q, or nothing: its
# restricted quadratic, for the inner check on A of a quadratic held to
# equalities; or a setup of conjugate gradients with this span
# (`_wallSetup`, src/solve/wall.jl), whose basis, held quadratic and
# corrected span Ṽ the check then takes, with no solve of its own.
#
# On a quadratic held to equalities of its own everything is read on S:
# the span's columns on its directions (`_wallBasis`), B the quadratic on
# the directions of S that they are orthogonal to, H projected onto those,
# and the bound one on λ_min of A on S's directions, as every check of a
# held quadratic gives it.
function _wallComplementCheck(method::WallComplement, q::Quadratic{T},
                              warmStart, rng::AbstractRNG,
                              workspace::Workspace, wall,
                              kept = nothing)::EigenResult where {T}
    shared = kept isa _WallSetup ? kept : nothing
    restricted = kept isa _Restricted ? kept : nothing
    wall === nothing && return _definiteCheck(method, q, warmStart, rng,
                                              workspace, restricted)
    RealT = real(T)
    normA = RealT(normBound(q))
    reason = !(isfinite(normA) && normA > 0) ? :norm :
             size(wall, 2) >= q.n - equalityCount(q) ? :span : :none
    reason === :none || return _wallComplementFallback(
        method, q, warmStart, rng, workspace, restricted, reason)
    unit = RealT(method.roundingUnits) * eps(RealT) * normA
    projector = shared === nothing ? _equalityProjector(q) :
                                     shared.span.equalities
    Z = shared === nothing ? _wallBasis(q, wall, projector) : shared.span.Z
    r = size(Z, 2)
    held = shared === nothing ? _heldToSpan(q, Z) : shared.quadratic
    onComplement = shared === nothing ? _restricted(held) :
                                        shared.inner.restricted
    # The complement's check: B's bracket (ℓ_B, θ_B) and the vector of θ_B,
    # on the complement.
    complement = _heldCheck(method.inner, held, warmStart, rng,
                            _subWorkspace(workspace, :wallComplement),
                            onComplement)
    ℓB, θB = RealT(complement.bracket[1]), RealT(complement.bracket[2])
    products, iterations = complement.products, complement.iterations
    solve = (; status = :none, residual = 0.0, iterations = 0,
             products = 0)
    found = (; rank = r, ℓB, θB, θV = RealT(NaN), solve,
             complementProducts = complement.products,
             shared = shared !== nothing)
    if !(ℓB > 0)
        # B is A on the complement: a negative upper end there is one of A,
        # whose vector the complement's check gave; with neither sign of B
        # certified, the inner check on A decides.
        θB < 0 || return _wallComplementFallback(
            method, q, warmStart, rng, workspace, restricted, :complement,
            products, iterations)
        return _complementEnd(q, complement, normA, products, iterations,
                              RealT(-Inf), found, projector)
    end
    # The span corrected by the complement's solves, Ṽ = Z − B⁻¹ΠAZ: a
    # kept setup's (whose solve is counted where it was made), the check's
    # own, or the span as it is.
    if shared !== nothing
        V = shared.V
        AV = applyA(q, V)
        products += r
        solve = merge(shared.inner.spanSolve, (; iterations = 0,
                                               products = 0))
    else
        AZ = applyA(q, Z)
        products += r
        V, AV = Z, AZ
        if method.solver !== nothing
            X = similar(AZ)
            solved = _heldSolve!(method.solver, held, X, AZ,
                                 _subWorkspace(workspace,
                                               :wallComplementSolve);
                                 restricted = onComplement)
            # The restricted quadratic's setup is counted once, with the
            # check.
            solveProducts = solved.products - onComplement.products
            solve = (; solved.status, solved.residual, solved.iterations,
                     products = solveProducts)
            products += solveProducts + r
            iterations += solved.iterations
            V = Z .- X
            AV = applyA(q, V)
        end
    end
    blocks = _spanBlocks(Z, V, AV, unit, normA, projector)
    blocks === nothing && return _wallComplementFallback(
        method, q, warmStart, rng, workspace, restricted, :basis, products,
        iterations)
    (; θV) = blocks
    ℓ = _obliqueBound(blocks, ℓB)
    found = merge(found, (; θV, solve))
    θB < θV && return _complementEnd(q, complement, normA, products,
                                     iterations, ℓ, found, projector)
    w = blocks.w
    residual = Float64(norm(_ontoEqualities!(blocks.Aw .- θV .* w, projector,
                                             false)) / normA)
    details = merge(_heldDetails(w, projector),
                    (; wallComplement = merge(found, (; fallback = :none,
                                              complementVector =
                                                  complement.w))))
    return EigenResult(θV, vec(w), residual, complement.status, iterations,
                       products, nothing, complement.factorizationError,
                       complement.coreRank, (ℓ, θV), details)
end

# =============================================================================
# Helpers
# =============================================================================

# The result where the complement's check gives the upper end: λ = θ_B with
# its vector, the complement's, and its residual for A (one product; on S's
# directions with `projector`, that of q's own equalities), the bracket
# (ℓ, θ_B).
function _complementEnd(q::Quadratic, complement::EigenResult, normA::Real,
                        products::Integer, iterations::Integer, ℓ::Real,
                        found::NamedTuple, projector = nothing)::EigenResult
    w = complement.w
    θB = found.θB
    residual = w === nothing ? Inf :
               _eigenResidual(q, w, θB, normA, projector)
    w === nothing || (products += 1)
    details = merge(w === nothing ? (;) : _heldDetails(w, projector),
                    (; wallComplement = merge(found, (; fallback = :none,
                                              complementVector = w))))
    return EigenResult(θB, w, residual, complement.status, iterations,
                       products, nothing, complement.factorizationError,
                       complement.coreRank, (ℓ, θB), details)
end

# What a check's result says of its vector w on a quadratic held to
# equalities (their projector; nothing without any): ‖Fᴴw‖∞, as the checks
# of a held quadratic report it (`_heldCheck`).
_heldDetails(w, ::Nothing)::NamedTuple = (;)
_heldDetails(w, projector::EqualityProjector)::NamedTuple =
    (; equalityError = _equalityError(reshape(w, :, 1), projector, false))

# The inner check on A itself where the bound is not formed, with the work
# done before (`products`, `iterations`) counted, and `fallback` in
# `details.wallComplement`.
function _wallComplementFallback(method::WallComplement, q::Quadratic,
                                 warmStart, rng::AbstractRNG,
                                 workspace::Workspace, restricted,
                                 fallback::Symbol, products::Integer = 0,
                                 iterations::Integer = 0)::EigenResult
    inner = _withCounts(_definiteCheck(method.inner, q, warmStart, rng,
                                       workspace, restricted),
                        iterations, products)
    details = merge(inner.details, (; wallComplement = (; fallback)))
    return EigenResult(inner.λ, inner.w, inner.residual, inner.status,
                       inner.iterations, inner.products, inner.negativeCount,
                       inner.factorizationError, inner.coreRank,
                       inner.bracket, details, inner.reformations)
end

# The r × r blocks of the bound from the span's basis Z, Ṽ and AṼ (on the
# device): S = ṼᴴAṼ, G = ṼᴴṼ, and with E = Π(AṼ) and P = ΠṼ (with
# `projector`, that of the quadratic's own equalities, Π the projector onto
# the directions of S that Z's columns are orthogonal to, Ṽ lying on S's
# directions already) the parts of
# HᴴH = EᴴE − μ(EᴴP + PᴴE) + μ²PᴴP, on the host; the bottom Ritz value θ_V
# of A on Ṽ's span, from (S, G), with its unit vector w = Ṽc/‖Ṽc‖ and Aw;
# and the allowances for the products' rounding, `unit` per unit column
# (‖A‖ = `normA`): δS = unit·√(‖G‖ tr G) on S (‖Ṽᴴδ‖ ≤ ‖Ṽ‖‖δ‖_F),
# η = unit·√(tr G) on H's columns, and δS/‖A‖ on G. Nothing where ZᴴṼ is
# not invertible (its least singular value below 1/2: the decomposition
# x = Ṽa + y, Zᴴy = 0, would not reach every x) or G is not positive.
function _spanBlocks(Z::AbstractMatrix, V::AbstractMatrix,
                     AV::AbstractMatrix, unit::RealT, normA::RealT,
                     projector = nothing
                     )::Union{Nothing, NamedTuple} where {RealT <: Real}
    hermitian(M)::AbstractMatrix = (M + M') / 2
    ZV = Array(multiply(Z', V))
    singular = sqrt(max(first(hermitianEigen(hermitian(ZV' * ZV))[1]),
                        zero(RealT)))
    singular >= 1 / 2 || return nothing
    S = hermitian(Array(multiply(V', AV)))
    G = hermitian(Array(multiply(V', V)))
    E = _ontoEqualities!(AV .- multiply(Z, multiply(Z', AV)), projector,
                         false)
    P = V .- multiply(Z, _onDeviceOf(Z, ZV))
    EE = hermitian(Array(multiply(E', E)))
    EP = Array(multiply(E', P))
    PP = hermitian(Array(multiply(P', P)))
    g, U = hermitianEigen(G)
    minimum(g) > 0 || return nothing
    # Rayleigh–Ritz on Ṽ's span through G^(−1/2).
    root = U * Diagonal(inv.(sqrt.(g))) * U'
    θ, Y = hermitianEigen(hermitian(root * S * root))
    c = root * Y[:, 1:1]
    Vc = multiply(V, _onDeviceOf(V, c))
    scale = norm(Vc)
    w = Vc ./ scale
    Aw = multiply(AV, _onDeviceOf(AV, c)) ./ scale
    traceG, normG = sum(g), maximum(g)
    δS = unit * sqrt(normG * traceG)
    return (; S, G, EE, EP, PP, θV = RealT(θ[1]), w, Aw, δS,
            δG = δS / normA, η = unit * sqrt(traceG))
end

# The largest μ < ℓ_B found with ṼᴴAṼ − μṼᴴṼ − HᴴH/(ℓ_B − μ) ⪰ 0 less the
# allowances (`_spanBlocks`): HᴴH ⪯ H̃ᴴH̃ + (2‖H̃‖η + η²)I for the computed
# H̃ with ‖H − H̃‖ ≤ η, δS on S and |μ|δS/‖A‖ on G. Below min(θ_V, ℓ_B),
# where it is not met (S − μG has a negative eigenvalue above θ_V), from
# the bound of the 2 × 2 norms, the root of (θ_V − μ)(ℓ_B − μ) = ‖H‖²/λ_min(G)
# at the top, lowered until it is met, then by bisection, as `_splitBound`.
# Every μ it returns is met, whether or not the condition is monotone in μ;
# −Inf where none is found.
function _obliqueBound(blocks::NamedTuple, ℓB::RealT)::RealT where {RealT}
    (; S, G, EE, EP, PP, θV, δS, δG, η) = blocks
    crossing = EP + EP'
    function met(μ)::Bool
        μ < ℓB || return false
        HH = (EE - μ * crossing) + μ^2 * PP
        h = sqrt(max(_largestEigenvalue(HH), zero(RealT)))
        allowance = δS + abs(μ) * δG + (2h * η + η^2) / (ℓB - μ)
        return _smallestEigenvalue((S - μ * G) - HH / (ℓB - μ)) >= allowance
    end
    hi = min(θV, ℓB)
    isfinite(hi) || return RealT(-Inf)
    HH = (EE - hi * crossing) + hi^2 * PP
    b² = max(_largestEigenvalue(HH), zero(RealT)) /
         max(_smallestEigenvalue(G), floatmin(RealT))
    lo = ((θV + ℓB) - sqrt((ℓB - θV)^2 + 4b²)) / 2
    lo = min(lo, hi)
    step = max(abs(lo), eps(RealT) * (abs(θV) + abs(ℓB)), floatmin(RealT))
    for attempt in 1:200
        met(lo) && break
        lo -= step
        step *= 2
    end
    met(lo) || return RealT(-Inf)
    hi > lo || return lo
    met(hi) && return hi
    for iteration in 1:200
        mid = (lo + hi) / 2
        (mid <= lo || mid >= hi) && break
        met(mid) ? (lo = mid) : (hi = mid)
    end
    return lo
end
