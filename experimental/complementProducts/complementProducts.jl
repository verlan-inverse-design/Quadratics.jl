# The solves by products on the columns' complement (the plan's §5.12, W32):
# a prototype on the package's own functions. The package does not load it.
#
# With [F′ U′] = Q_E T_E the factor of a quadratic's columns, the
# equalities' first (Q_E = [Q_F Q_U], of p and m columns), A on the
# equalities' directions is 𝒫 + Q_U S Q_Uᴴ, S = T₂₂WT₂₂ᴴ, with 𝒫 the
# pointwise part and the rule blocks. A solution is x = x_F + Q_U a + y with
# Q_Eᴴy = 0, and
#
#     B = 𝒫Q_U,   H = Q_UᴴB + S,   K = Π(𝒫 − BH⁻¹Bᴴ)Π,   Π = I − Q_E Q_Eᴴ,
#     K y = Π(g − BH⁻¹g_U),   a = H⁻¹(g_U − Bᴴy),
#
# (B = ΠAQ_U in the code, which is Π𝒫Q_U: AQ_U is formed whole, from the
# quadratic as stored.) The wall's span and a caller's deflated directions
# are columns of Q_U too, columns whose core is zero.
#
# H is of the columns' order and in the wide type, and conjugate
# gradients run on K, in which there is no core. Around them are the merged
# solve's rounds on the errors of the quadratic.
#
# What did not fit as the package has it is marked "Misfit" here and listed
# in the README.
module ComplementProducts

using LinearAlgebra, Random
import Quadratics as Quad
using Quadratics: ConjugateGradient, EigenMethod, Equalities, LowRank,
                  Quadratic, SplitLanczos, Workspace, applyA!, extendedType,
                  factorLU, hermitianEigen, hermitianInertia, multiply,
                  normBound, solveTriangular

# What a point's right-hand sides share. `q`: the quadratic solved; `bare`:
# it without its factor groups, 𝒫; `factor`: the columns' factor
# (`_ColumnFactor`); `V`: Q_U in the wide type, on the equalities' directions
# there; `B` = ΠAV with its adjoint `Bt`; `H` = VᴴAV, its LU factorization `F` and its inertia
# (i₊, i₋, i₀); `K`: the quadratic 𝒫 − BH⁻¹Bᴴ held to Q_Eᴴy = 0,
# `restricted` its restricted quadratic and `projector` the projector Π in
# the wide type; `products`: those with A or 𝒫 that it took. K and
# restricted are nothing where H is singular.
struct ComplementSetup{TQ, TP, TF, T, TW, TH, TK, TR, TO}
    q::TQ
    bare::TP
    factor::TF
    V::Matrix{TW}
    B::Matrix{T}
    Bt::Matrix{T}
    H::Matrix{TW}
    F::TH
    inertia::NTuple{3, Int}
    K::TK
    restricted::TR
    projector::TO
    products::Int
end

# What the inner solves of one solve took, and how the last one ended.
mutable struct Tally
    solves::Int
    iterations::Int
    products::Int
    status::Symbol
    direction::Any
end

# =============================================================================
# The setup
# =============================================================================

# The setup of q (the plan's steps 1 and 2). `held`: what a caller keeps of
# the columns' factor from point to point (`_HeldFactor`), or nothing;
# `wall`, `deflation`: the wall's span and the directions to deflate, as
# solve takes them (`_namedColumns`). On the host.
#
# AV is formed from the quadratic as stored in the wide type (beside a rule
# whose products are the working precision's, the rule's term there): with
# a wall in V, H's least eigenvalue is the wall's, which the factor's own
# rounding, ε‖A‖, would hide.
function complementSetup(q::Quadratic; held = nothing, wall = nothing,
                         deflation = nothing)::ComplementSetup
    q = Quad._workingQuadratic(q)
    T = eltype(q)
    TW = extendedType(T)
    form, one = Quad._basisForm(_namedColumns(q, wall, deflation), held)
    factor = Quad._columnFactor(held, form, one)
    factor isa Symbol && error("the columns have no factor: $factor")
    p, k = factor.p, size(factor.QE, 2)
    k > 0 || error("no columns: K is the quadratic itself")
    bare = Quad._explicitPart(q)
    lo = p+1:k
    own = Quad._equalityGroups(q)
    V, projector = isempty(lo) ?
                   (zeros(TW, q.n, 0), Quad._ownEqualities(q)) :
                   Quad._spanOnHost(q, own, factor.QE[:, lo], TW)
    AV = zeros(TW, size(V))
    for j in axes(V, 2)
        AV[:, j] .= .-_quadraticErrors(q, bare, V[:, j], zeros(T, q.n))
    end
    H = Quad.hermitianPart(multiply(Matrix(V'), AV))
    B = T.(Quad._ontoEqualities!(AV, projector, false))
    F = factorLU(H)
    inertia = isempty(lo) ? (0, 0, 0) : hermitianInertia(H)
    made(K, restricted, products)::ComplementSetup =
        ComplementSetup(q, bare, factor, V, B, Matrix(B'), H, F,
                        inertia, K, restricted, projector, products)
    F.info == 0 || return made(nothing, nothing, k - p)
    K = _complementQuadratic(bare, factor.QE, B,
                             Quad._luSolution(F, Matrix{TW}(I, k - p, k - p)))
    # Misfit: `_restricted` takes 𝒫's products with every held column
    # itself, and has no argument for the m of them that AV holds: the setup
    # takes p + 2m products where p + m would do.
    restricted = Quad._restricted(K, Quad._equalityProjector(K))
    return made(K, restricted, k - p + restricted.products)
end

# q with the columns that a caller names in one group more, of a zero core,
# which adds nothing to A: the wall's span on the basis that the package
# makes of it, with its refusals (`_wallBasis`), and the directions to
# deflate as the package's conjugate gradients take them (an orthonormal
# basis on the equalities' directions, dependent ones dropped). The basis
# of all the columns then folds what of them the others span.
# Misfit: the group is on every row, so that it joins the sets of groups
# that share no row (`_columnSets`) into one.
function _namedColumns(q::Quadratic{T}, wall, deflation
                       )::Quadratic{T} where {T}
    wall = Quad._checkWall(q, wall, "complementSetup")
    deflation = Quad._checkDeflation(q, deflation, "complementSetup")
    projector = Quad._equalityProjector(q)
    named = Matrix{T}[]
    wall === nothing || push!(named, Quad._wallBasis(q, wall, projector))
    if deflation !== nothing
        basis = Quad._orthonormalColumns(Quad._ontoEqualities!(
            Matrix{T}(deflation), projector, false))
        basis === nothing || push!(named, basis)
    end
    isempty(named) && return q
    Z = reduce(hcat, named)
    K = size(Z, 2)
    group = LowRank(Z, zeros(T, K), zeros(T, K, K);
                    support = Quad._allBlocks(q.layout))
    return Quadratic{T}(q, q.c, q.b, q.D,
                        [something(q.lowRank, LowRank{T}[]); group],
                        q.couplings, q.offsets, q.rules)
end

# K as a quadratic held to Q_Eᴴy = 0, the shape in which the package holds
# its stiff columns (`_stiffHeld`): 𝒫 with the factor group B(−H⁻¹)Bᴴ,
# which `_restricted` takes onto the directions (B̃ = ΠB), and the columns
# as equalities. H⁻¹ is rounded to the working precision here, where it is
# in the operator that the iteration runs on; the elimination itself has
# H's factors in the wide type.
# Misfit: `Equalities` of the sets that share no row (`_columnSets`) could
# keep each its rows, but `_restricted` lays F out on every row and holds
# the pointwise part's difference as one group on every row. So Q_E is one
# group here, and the sets' structure is lost in the iteration.
function _complementQuadratic(bare::Quadratic{T}, QE::Matrix{T},
                              B::Matrix{T}, inverse::Matrix
                              )::Quadratic{T} where {T}
    groups = LowRank{T}[]
    support = Quad._allBlocks(bare.layout)
    isempty(inverse) ||
        push!(groups, LowRank(B, Quad.hermitianPart(T.(.-inverse)); support))
    push!(groups, Equalities(QE; support))
    return Quadratic{T}(bare, zero(bare.c), nothing, bare.D, groups,
                        bare.couplings, nothing, bare.rules)
end

# =============================================================================
# The solve
# =============================================================================

# solve(q) (`w` nothing) or solve(q, w) for one column on the columns'
# complement. `method`: the conjugate gradients of the inner solves, whose
# tolerance is the inner one; `storedRounds`: the most rounds on the errors
# of the quadratic as stored; `accuracy`: the estimate of x's relative error, the last
# correction's length over x's, at which a refined solve is :converged
# (:unsettled above it; without rounds the status is the inner solve's).
# Returns x with the status, q's certificates, the estimate, and the counts:
# products with 𝒫 or A, the setup's with `countSetup`, and iterations over
# all the inner solves.
function complementSolve(q::Quadratic, w = nothing;
                         setup::ComplementSetup = complementSetup(q),
                         method::ConjugateGradient = innerMethod(eltype(q)),
                         storedRounds::Integer = 3,
                         accuracy::Real = eps(real(eltype(q)))^(2 / 3),
                         countSetup::Bool = true)::NamedTuple
    T = eltype(setup.q)
    TW = extendedType(T)
    own = w === nothing
    workspace = Workspace()
    tally = Tally(0, 0, countSetup ? setup.products : 0, :converged, nothing)
    if setup.inertia[2] > 0 || setup.F.info != 0
        # (H is A on Q_U: a negative eigenvalue there is one of A's.)
        setup.inertia[2] > 0 && (tally.direction = _softDirection(setup))
        tally.status = setup.inertia[2] > 0 ? :negativeCurvature : :singular
        return _result(setup, zeros(T, setup.q.n), w, tally, tally.status,
                       Inf, 0, workspace)
    end
    # What every inner solve shares: the preconditioner of 𝒫 held to the
    # complement (`_heldPreconditioner`, through `_cgSetup`).
    cg = Quad._cgSetup(method, setup.restricted.quadratic, workspace;
                       held = setup.restricted)
    through(errors...)::Vector{T} =
        _throughComplement(setup, cg, method, workspace, tally, errors...)
    rhs = own ? nothing : Vector{T}(w)
    held = Quad._factorEqualities(setup.factor)
    # (The first solve is that of the errors at zero.)
    x = through(_storedErrors(setup, held, rhs, zeros(TW, setup.q.n))...)
    status, estimate, kept = tally.status, Inf, 0
    u = Quad._unitRoundoff(T)
    if status === :converged && storedRounds > 0
        # (The errors at x moved onto the equalities' set in the wide type,
        # the correction with the move: as `_ruleSolve`.)
        x, kept, estimate, formed = Quad._refinedRounds(x, u, storedRounds
                                                        ) do z
            back = Quad._ontoSet(held, TW.(z), own)
            δ = through(_storedErrors(setup, held, rhs, back)...)
            _finished(T.((back .- z) .+ δ), tally)
        end
        tally.products += formed
    end
    tally.status === :negativeCurvature && (status = tally.status)
    if status === :converged && storedRounds > 0
        status = estimate <= accuracy ? :converged : :unsettled
    end
    return _result(setup, x, w, tally, status, estimate, kept, workspace)
end

# The conjugate gradients of the inner solves: the package's, stopped near
# √ε, since the rounds take the rest.
innerMethod(T::Type; tolerance = sqrt(eps(real(T))), o...
            )::ConjugateGradient = ConjugateGradient(T; tolerance, o...)

# The x of Ax + F′μ = r with F′ᴴx + offsets = 0 by the elimination (the
# plan's steps 3 to 5; `offsets` nothing for none), r in the wide type.
#
# The columns' force stays in r, on the columns as stored, and is not taken
# apart onto the factor as the merged solve's rounds have it
# (`_splitErrors`): U′ is Q_U T_E to the working precision alone, and what a
# stiff column's force σ leaves beside it, ε‖U′‖‖σ‖, H⁻¹ would divide by
# the wall's eigenvalue.
function _throughComplement(setup::ComplementSetup, cg, method, workspace,
                            tally::Tally, r::Vector{TW}, offsets
                            )::Vector where {TW}
    (; q, bare, factor, V, B, Bt, F, restricted, projector) = setup
    T, n = eltype(q), q.n
    p, k = factor.p, size(factor.QE, 2)
    # The equalities' part, x_F = Q_F a_F, and r − Ax_F.
    xF = zeros(TW, n)
    if offsets !== nothing && !all(iszero, offsets)
        xF = Quad._timesWide(factor.QE[:, 1:p], .-solveTriangular(
            factor.TEw[1:p, 1:p], TW.(offsets); upper = true, adjoint = true))
        r = r .+ _quadraticErrors(q, bare, xF, zeros(T, n))
        tally.products += 1
    end
    gU = multiply(Matrix(V'), r)
    # K y = Π(r − BH⁻¹g_U), the right-hand side rounded once.
    g = reshape(r .- Quad._timesWide(B, _small(F, gU)), :, 1)
    Quad._ontoEqualities!(g, projector, false)
    Y = zeros(T, n, 1)
    inner = Quad._cgSolve!(Y, cg, method, restricted.quadratic, T.(g),
                           workspace)
    tally.solves += 1
    tally.iterations += inner.iterations
    tally.products += inner.products
    tally.status = inner.status
    inner.direction === nothing ||
        (tally.direction = _complementDirection(setup, inner.direction))
    y = vec(Quad._ontoEqualities!(TW.(Y), projector, false))
    a = _small(F, gU .- Quad._adjointWide(B, Bt, y, TW))
    return T.(xF .+ multiply(V, a) .+ y)
end

# =============================================================================
# The definite check
# =============================================================================

# The definite check by products in the same form: by Haynsworth A's inertia
# on the equalities' directions is H's plus K's on the complement. H's
# eigenvalues are taken in the wide type, K's least one is bounded by
# `method`, a check by products of the package's, on K held to Q_Eᴴy = 0.
# The allowances: H is A on V, of the quadratic as stored, to the rounding
# of its terms in the wide type (`_termsRounding`, as the wall's span
# has it; beside rule parts δ, the rule's products being the working
# precision's), δ_H. K holds the working precision's rounding,
# δ = (units·ε + 2Δ)‖𝒫‖ with Δ = ‖Q_EᴴQ_E − I‖, in 𝒫 and in B, and H's:
# δ_K = δ(1 + 2g) + δ²‖H⁻¹‖ + δ_H g² with g = ‖H⁻¹Bᴴ‖. Not a proof:
# `units` is the split certificate's allowance, not a bound derived for
# these products.
# Returns the verdict, :definite, :notConcave or :singular (not decided),
# with what decided it, H's least eigenvalue, K's bracket and the products.
function complementCheck(q::Quadratic;
                         method::EigenMethod = SplitLanczos(eltype(q)),
                         units::Real = 100, rng = Xoshiro(0),
                         setup::ComplementSetup = complementSetup(q)
                         )::NamedTuple
    (; bare, factor, H, F, B) = setup
    T = eltype(setup.q)
    m, k = size(B, 2), size(factor.QE, 2)
    G = Quad._onHost(multiply(factor.QE', factor.QE))
    δ = Float64((units * eps(real(T)) + 2 * opnorm(G - I)) * normBound(bare))
    TW = eltype(H)
    δH = Quad._spanArithmetic(bare) === T ? δ :
         Float64(Quad._termsRounding(setup.q, setup.V, 8 *
                                     (setup.q.n + k + 10) * eps(real(TW))))
    least = m == 0 ? Inf : Float64(minimum(first(hermitianEigen(H))))
    answer(verdict, by; bracket = (NaN, NaN), products = 0)::NamedTuple =
        (; verdict, by, least, δH, bracket,
         products = setup.products + products)
    least < -δH && return answer(:notConcave, :H)
    least > δH || return answer(:singular, :H)
    k < setup.q.n || return answer(:definite, :H)
    g = m == 0 ? 0.0 :
        Float64(opnorm(T.(_small(F, Matrix{TW}(B')))))
    δK = δ * (1 + 2g) + (m == 0 ? 0.0 : δ^2 / least) + δH * g^2
    check = Quad._definiteCheck(method, setup.K, nothing, rng, Workspace(),
                                setup.restricted)
    bracket = Float64.(check.bracket)
    verdict = bracket[1] > δK ? :definite :
              bracket[2] < -δK ? :notConcave : :singular
    return answer(verdict, :K; bracket, products = check.products)
end

# =============================================================================
# Helpers
# =============================================================================

# H⁻¹G by the kept factors (nothing to solve without columns).
_small(F, G::AbstractVecOrMat)::AbstractVecOrMat =
    isempty(G) ? G : Quad._luSolution(F, G)

# rhs − 𝒫x (nothing: 𝒫's own right-hand side) in the wide type.
# rhs − Ax of the quadratic as stored, in the wide type.
_quadraticErrors(q::Quadratic, bare::Quadratic, x::AbstractVector, rhs
                 )::Vector =
    q.rules === nothing ? _wideErrors(q, x, rhs) :
    Quad._ruleStoredErrors(q, x, rhs; bare)
function _wideErrors(q::Quadratic{T}, x::AbstractVector, rhs
                     )::Vector where {T}
    wide(v)::Matrix = reshape(extendedType(T).(v), :, 1)
    return vec(first(Quad._refinedErrors(
        q, nothing, wide(x), rhs === nothing ? nothing : wide(rhs))))
end

# The errors of x, in the wide type, for the quadratic as stored:
# r = rhs − Ax, and the equalities' (`held`, as `_factorEqualities` has
# them), F′ᴴx, with φ′ for its own right-hand side.
function _storedErrors(setup::ComplementSetup, held, rhs, x::Vector{TW}
                       )::Tuple where {TW}
    r = _quadraticErrors(setup.q, setup.bare, x, rhs)
    held === nothing && return r, nothing
    errors = Quad._adjointWide(held.F, held.Ft, x, TW)
    rhs === nothing && (errors .+= held.φ)
    return r, errors
end

# A correction, or nothing where its inner solve did not converge.
_finished(δ::Vector, tally::Tally)::Union{Nothing, Vector} =
    tally.status === :converged && all(isfinite, δ) ? δ : nothing

# The unit direction Q_U v of A's negative curvature, v H's eigenvector of
# its least eigenvalue.
function _softDirection(setup::ComplementSetup)::Vector
    values, vectors = hermitianEigen(setup.H)
    v = vectors[:, argmin(values)]
    direction = eltype(setup.q).(multiply(setup.V, v))
    return direction ./ norm(direction)
end

# A direction d of negative curvature of K as one of A: Πd − Q_U H⁻¹BᴴΠd.
function _complementDirection(setup::ComplementSetup, d::AbstractVector
                              )::Vector
    (; V, B, Bt, F, projector) = setup
    T = eltype(setup.q)
    TW = extendedType(T)
    y = vec(Quad._ontoEqualities!(reshape(TW.(d), :, 1), projector, false))
    a = _small(F, Quad._adjointWide(B, Bt, y, TW))
    direction = T.(y .- multiply(V, a))
    return direction ./ norm(direction)
end

# A solve's result with q's own certificates (the plan's step 6).
# Misfits: `_negativeCurvatureSolve!` reads the direction off a deflation
# space and leaves the residual unprojected, which with equalities holds
# their multipliers; and `_setupInexact` with `_inexactStatus` give a status
# by a residual relative to ‖A‖, a stiff core's norm, for a `DirectSolve`.
# The status here is the estimate's (`complementSolve`).
function _result(setup::ComplementSetup, x::Vector, w, tally::Tally,
                 status::Symbol, estimate::Real, rounds::Integer, workspace
                 )::NamedTuple
    q = setup.q
    _, residual, equalityError = Quad._solutionCertificates(
        q, reshape(x, :, 1), Quad._columns(q, w), Quad._equalityProjector(q),
        normBound(q), workspace, :complementErrors)
    status === :converged && !isfinite(residual) && (status = :singular)
    return (; x, status, residual, equalityError, estimate, rounds,
            tally.solves, tally.iterations, products = tally.products + 1,
            tally.direction, setup.inertia)
end

end # module
