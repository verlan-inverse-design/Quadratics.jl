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
# where H is of the columns' order and in the wide type, and conjugate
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
# (`_ColumnFactor`), with Q_Uᴴ laid out in `QUt`; `W`, `f`: the core and the
# columns' force; `B` with its adjoint `Bt`; `H`, its LU factorization `F`
# and its inertia (i₊, i₋, i₀); `K`: the quadratic 𝒫 − BH⁻¹Bᴴ held to
# Q_Eᴴy = 0, `restricted` its restricted quadratic and `projector` the
# projector Π in the wide type; `products`: those with 𝒫 that it took.
# K, restricted and projector are nothing where H is singular.
struct ComplementSetup{TQ, TP, TF, T, TW, TH, TK, TR, TO}
    q::TQ
    bare::TP
    factor::TF
    QUt::Matrix{T}
    W::Matrix{TW}
    f::Vector{TW}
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
# the columns' factor from point to point (`_HeldFactor`), or nothing. On
# the host.
function complementSetup(q::Quadratic; held = nothing)::ComplementSetup
    q = Quad._workingQuadratic(q)
    T = eltype(q)
    TW = extendedType(T)
    form, one = Quad._basisForm(q, held)
    factor = Quad._columnFactor(held, form, one)
    factor isa Symbol && error("the columns have no factor: $factor")
    p, k = factor.p, size(factor.QE, 2)
    k > 0 || error("no columns: K is the quadratic itself")
    W, f = Quad._factorCore(form, factor, T)
    bare = Quad._explicitPart(q)
    lo = p+1:k
    QU = factor.QE[:, lo]
    QUt = Matrix(QU')
    B = isempty(lo) ? zeros(T, q.n, 0) : applyA!(similar(QU), bare, QU)
    H = Quad._wideTimes(QUt, TW.(B))
    H = (H .+ H') ./ 2 .+ Quad._wideCongruence(factor.TE[lo, lo], W)
    F = factorLU(H)
    inertia = isempty(lo) ? (0, 0, 0) : hermitianInertia(H)
    made(K, restricted, projector, products)::ComplementSetup =
        ComplementSetup(q, bare, factor, QUt, W, f, B, Matrix(B'), H, F,
                        inertia, K, restricted, projector, products)
    F.info == 0 || return made(nothing, nothing, nothing, k - p)
    K = _complementQuadratic(bare, factor.QE, B,
                             Quad._luSolution(F, Matrix{TW}(I, k - p, k - p)))
    # Misfit: `_restricted` takes 𝒫's products with every held column
    # itself, and has no argument for the m of them that are B: the setup
    # takes p + 2m products where p + m would do.
    restricted = Quad._restricted(K, Quad._equalityProjector(K))
    projector = Quad._projectorIn(TW, restricted.projector)
    return made(K, restricted, projector, k - p + restricted.products)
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
# tolerance is the inner one; `formRounds`, `storedRounds`: the most rounds
# on the errors of the form on the basis and on those of the quadratic as
# stored; `accuracy`: the estimate of x's relative error, the last
# correction's length over x's, at which a refined solve is :converged
# (:unsettled above it; without rounds the status is the inner solve's).
# Returns x with the status, q's certificates, the estimate, and the counts:
# products with 𝒫 or A, the setup's with `countSetup`, and iterations over
# all the inner solves.
function complementSolve(q::Quadratic, w = nothing;
                         setup::ComplementSetup = complementSetup(q),
                         method::ConjugateGradient = innerMethod(eltype(q)),
                         formRounds::Integer = 0, storedRounds::Integer = 3,
                         accuracy::Real = eps(real(eltype(q)))^(2 / 3),
                         countSetup::Bool = true)::NamedTuple
    T = eltype(setup.q)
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
    x = through(own ? Vector(Quad._ownSide(setup.q)) : rhs,
                own ? setup.f : nothing, own ? setup.factor.φ : nothing)
    status, estimate, kept = tally.status, Inf, 0
    u = Quad._unitRoundoff(T)
    held = Quad._factorEqualities(setup.factor)
    if status === :converged && formRounds > 0
        x, kept, estimate, formed = Quad._refinedRounds(x, u, formRounds
                                                        ) do z
            _finished(through(_formErrors(setup, rhs, z)...), tally)
        end
        tally.products += formed
    end
    if status === :converged && storedRounds > 0
        # (The errors at x moved onto the equalities' set in the wide type,
        # the correction with the move: as `_ruleSolve`.)
        x, more, estimate, formed = Quad._refinedRounds(x, u, storedRounds
                                                        ) do z
            back = Quad._ontoSet(held, extendedType(T).(z), own)
            δ = through(_storedErrors(setup, rhs, back)...)
            _finished(T.((back .- z) .+ δ), tally)
        end
        kept += more
        tally.products += formed
    end
    tally.status === :negativeCurvature && (status = tally.status)
    if status === :converged && formRounds + storedRounds > 0
        status = estimate <= accuracy ? :converged : :unsettled
    end
    return _result(setup, x, w, tally, status, estimate, kept, workspace)
end

# The conjugate gradients of the inner solves: the package's, stopped near
# √ε, since the rounds take the rest.
innerMethod(T::Type; tolerance = sqrt(eps(real(T))), o...
            )::ConjugateGradient = ConjugateGradient(T; tolerance, o...)

# The x of 𝒫x + U′(W U′ᴴx + force) + F′μ = rhs with F′ᴴx + offsets = 0 by
# the elimination (the plan's steps 3 to 5; `force`, `offsets` nothing for
# none), as `_throughRules` and `_applyPoint` have it at the other points.
function _throughComplement(setup::ComplementSetup, cg, method, workspace,
                            tally::Tally, rhs::Vector{T}, force, offsets
                            )::Vector{T} where {T}
    (; factor, W, B, Bt, QUt, F, restricted, projector) = setup
    TW = extendedType(T)
    n, p, k = setup.q.n, factor.p, size(factor.QE, 2)
    lo = p+1:k
    # The equalities' part, x_F = Q_F a_F, and rhs − 𝒫x_F.
    a = zeros(TW, k)
    r = TW.(rhs)
    xF = zeros(TW, n)
    if offsets !== nothing && !all(iszero, offsets)
        a[1:p] .= .-solveTriangular(factor.TEw[1:p, 1:p], offsets;
                                    upper = true, adjoint = true)
        xF = Quad._timesWide(factor.QE[:, 1:p], a[1:p])
        r = _explicitErrors(setup.bare, xF, rhs)
        tally.products += 1
    end
    along = multiply(W, multiply(factor.TEw[1:p, lo]', a[1:p]))
    force === nothing || (along .+= force)
    gU = Quad._adjointWide(factor.QE[:, lo], QUt, r, TW) .-
         multiply(factor.TEw[lo, lo], along)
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
    a[lo] .= _small(F, gU .- Quad._adjointWide(B, Bt, y, TW))
    return T.(xF .+ Quad._timesWide(factor.QE[:, lo], a[lo]) .+ y)
end

# =============================================================================
# The definite check
# =============================================================================

# The definite check by products in the same form: by Haynsworth A's inertia
# on the equalities' directions is H's plus K's on the complement. H's
# eigenvalues are taken in the wide type, K's least one is bounded by
# `method`, a check by products of the package's, on K held to Q_Eᴴy = 0.
# The allowances: H is A on Q_U to δ_H = (units·ε + 2Δ)‖𝒫‖, with
# Δ = ‖Q_EᴴQ_E − I‖ (S itself is exact in the coordinates dual to Q_E), and
# K then to δ_H(1 + ‖BH⁻¹‖)². Not a proof: `units` is the split
# certificate's allowance, not a bound derived for these products.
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
    δH = Float64((units * eps(real(T)) + 2 * opnorm(G - I)) *
                 normBound(bare))
    least = m == 0 ? Inf : Float64(minimum(first(hermitianEigen(H))))
    answer(verdict, by; bracket = (NaN, NaN), products = 0)::NamedTuple =
        (; verdict, by, least, δH, bracket,
         products = setup.products + products)
    least < -δH && return answer(:notConcave, :H)
    least > δH || return answer(:singular, :H)
    k < setup.q.n || return answer(:definite, :H)
    grown = m == 0 ? 0.0 :
            Float64(opnorm(T.(_small(F, Matrix{eltype(H)}(B')))))
    δK = δH * (1 + grown)^2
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
# Misfit: `_explicitErrors` is the rule point's and reads `bare.rules` as a
# list; without rule parts the package's `_refinedErrors` is the same.
function _explicitErrors(bare::Quadratic{T}, x::AbstractVector, rhs
                         )::Vector where {T}
    bare.rules === nothing || return Quad._explicitErrors(bare, x, rhs)
    return _wideErrors(bare, x, rhs)
end
function _wideErrors(q::Quadratic{T}, x::AbstractVector, rhs
                     )::Vector where {T}
    wide(v)::Matrix = reshape(extendedType(T).(v), :, 1)
    return vec(first(Quad._refinedErrors(
        q, nothing, wide(x), rhs === nothing ? nothing : wide(rhs))))
end

# The errors of x for the form on the basis, split as `_splitErrors` has
# them: ρ₀, the force and the equalities' errors.
# (Misfit: `_ruleErrors` is this, for a `_RulePoint` alone.)
function _formErrors(setup::ComplementSetup, rhs, x::Vector{T}
                     )::Tuple where {T}
    r = _explicitErrors(setup.bare, x, rhs)
    return Quad._splitErrors(setup.factor, setup.W, setup.f, T.(r), r, x,
                             rhs === nothing)
end

# The errors of x, in the wide type, for the quadratic as stored, split the
# same way: r = rhs − Ax, σ = T_E⁻¹Q_Eᴴr, ρ₀ = r − [F′ U′]σ, the force −σ.
# (Misfit: `_ruleStoredSplit` and `_storedErrors` are this, each for its own
# point's type.)
function _storedErrors(setup::ComplementSetup, rhs, x::Vector{TW}
                       )::Tuple where {TW}
    (; q, bare, factor) = setup
    T, p = eltype(q), factor.p
    r = q.rules === nothing ? _wideErrors(q, x, rhs) :
        Quad._ruleStoredErrors(q, x, rhs; bare)
    (; U, Ut) = Quad._hostColumns(factor)
    σ = solveTriangular(factor.TE, TW.(multiply(factor.QE', T.(r)));
                        upper = true)
    errors = Quad._adjointWide(U[:, 1:p], Ut[1:p, :], x, TW)
    rhs === nothing && (errors .+= factor.φ)
    return T.(r .- Quad._timesWide(U, σ)), .-σ[p+1:end], errors
end

# A correction, or nothing where its inner solve did not converge.
_finished(δ::Vector, tally::Tally)::Union{Nothing, Vector} =
    tally.status === :converged && all(isfinite, δ) ? δ : nothing

# The unit direction Q_U v of A's negative curvature, v H's eigenvector of
# its least eigenvalue.
function _softDirection(setup::ComplementSetup)::Vector
    values, vectors = hermitianEigen(setup.H)
    v = eltype(setup.q).(vectors[:, argmin(values)])
    direction = multiply(setup.factor.QE[:, setup.factor.p+1:end], v)
    return direction ./ norm(direction)
end

# A direction d of negative curvature of K as one of A: Πd − Q_U H⁻¹BᴴΠd.
function _complementDirection(setup::ComplementSetup, d::AbstractVector
                              )::Vector
    (; factor, B, Bt, F, projector) = setup
    T = eltype(setup.q)
    TW = extendedType(T)
    y = vec(Quad._ontoEqualities!(reshape(TW.(d), :, 1), projector, false))
    a = _small(F, Quad._adjointWide(B, Bt, y, TW))
    direction = T.(y .- Quad._timesWide(factor.QE[:, factor.p+1:end], a))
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
