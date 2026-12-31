# The merged solve with rule parts.

# The point of a quadratic with rule parts, A = 𝒫 + Σ U_gC_gU_gᴴ with
# 𝒫 = D + Ξ + R(ϑ) its pointwise part and its rule blocks, held to its
# equalities where it has any. The package's direct method solves 𝒫 (it
# eliminates the other blocks into the rule's parameter and takes the rule
# block by the rule's own factorization, or by MINRES where the rule gives
# products alone: developer notes §11), here for the quadratic without its
# factor groups (`_explicitPart`), from one setup that is kept for every
# right-hand side (`_solveKeepingSetup!`, `_directSolve!`, as a
# Lagrangian's slot keeps its solve's). The columns are what the other
# points have, [F′ U′] = Q_E T_E on the package's basis with W = R̃CR̃ᴴ and
# f = R̃Cβ̃ in the wide type, and they are a border of 𝒫:
#
#     Y = 𝒫⁻¹Q_E,   N = Q_EᴴY,   x = x₀ − Yν,   x₀ = 𝒫⁻¹(b + Σ_t D_t o_t),
#     a = T_Eᴴ(Q_Eᴴx₀ − Nν)                     (the columns' arguments),
#     a_F + φ′ = 0,   ν_U − T₂₂(W a_U + f) = 0   (ν = T_E[μ; ψ]),
#
# a system of the columns' order for ν, which is the other points'
# (I + Ŝ)z₂ where N is the identity: formed and factored (LU) in the wide
# type, with x summed there and rounded once. A realification's rule is the
# package's realified one, so a mixed quadratic takes the same path. The
# package's own direct methods refuse rule parts beside equalities (its
# default there is conjugate gradients on the restricted quadratic); here
# the equalities' columns are part of the border.
#
# 𝒫 is neither diagonal nor definite, so there is no row to raise and no
# Cholesky factor of N to take. What the guard reads in its place is the
# step itself. The package's solves leave residuals of ε‖𝒫‖ times the
# lengths of what they return, so x = x₀ − Yν has a residual, in A's own
# system, of ε‖𝒫‖(‖x₀‖ + Σⱼ‖yⱼ‖|νⱼ|), where a solve that rounded nothing
# but x would leave ε‖𝒫‖‖x‖: the ratio (‖x₀‖ + Σⱼ‖yⱼ‖|νⱼ|)/‖x‖ is what the
# step amplifies of a rounding, the rows' ρ of the other points. Where it
# exceeds the bound (`amplification`) the solve takes a round on its errors
# in factored form (`_ruleErrors`), asked for or not.
# :rules where the package's direct method refuses the bare quadratic (a
# rule over variable fields, couplings that do not compose) or does not
# solve it for the columns; :singular where the small system is. With
# `declines = false` what that method throws is thrown on, for a caller
# whose quadratic the bordered systems will not be asked for, so that the
# refusal reaches its caller by name (a wall's span: `_ruleSpanPoint`).
#
# `method`: the caller's direct method. The solves of 𝒫 are its own by the
# bordered systems (`_ruleMethod`): its factorization of the pointwise
# part, its tolerance, iterations and refinement for a rule block that is
# solved by MINRES, and its `statusCounts`, without which 𝒫 has no count
# and the point none. A rule block solved so makes the point's solves
# inexact (`_isInexact`), and the solve's status is then its residual's.
function _rulePoint(q::Quadratic{T};
                    held::Union{Nothing, _HeldFactor} = nothing,
                    amplification::Real = 16,
                    method::Union{Nothing, DirectSolve} = nothing,
                    declines::Bool = true
                    )::Union{Symbol, _RulePoint} where {T}
    TW, RealT = extendedType(T), real(T)
    n = q.n
    form, one = _basisForm(q, held)
    setup = _columnFactor(held, form, one)
    setup isa Symbol && return setup
    W, f = _factorCore(form, setup, T)
    p, k = setup.p, size(setup.QE, 2)
    bare = _explicitPart(q)
    method = _ruleMethod(T, method)
    workspace = Workspace()
    x₀, Y = zeros(T, n), zeros(T, n, k)
    package = try
        last(_solveKeepingSetup!(x₀, k == 0 ? nothing : Y, bare,
                                 k == 0 ? nothing : setup.QE, method,
                                 workspace, Workspace()))
    catch err
        (declines && err isa Union{RuleUnsupportedError, RuleCouplingError,
                                   ArgumentError}) || rethrow()
        return :rules
    end
    (all(isfinite, x₀) && all(isfinite, Y)) || return :rules
    Qt = Matrix(setup.QE')
    N = _wideTimes(Qt, TW.(Y))
    N = (N .+ N') ./ 2
    # The small system: the equalities' rows of T_EᴴN, and the columns'
    # rows [0 I] + T₂₂W(T_EᴴN).
    B = multiply(setup.TEw', N)
    M = zeros(TW, k, k)
    M[1:p, :] .= B[1:p, :]
    M[p+1:k, :] .= multiply(setup.TEw[p+1:k, p+1:k],
                            multiply(W, B[p+1:k, :]))
    for j in p+1:k
        M[j, j] += 1
    end
    F = factorLU(M)
    F.info == 0 || return :singular
    return _RulePoint{T, RealT, TW}(
        bare, package, method, workspace, setup, Qt, Y,
        Float64[norm(view(Y, :, j)) for j in 1:k], N, W, f, F, x₀,
        package.negativeCount, Float64(amplification),
        (; grams = 0, sweeps = 0, raised = 0, left = NaN, factor = :rules,
         setup = setup.rung))
end

# The direct method of a rule point's solves of 𝒫: the caller's by the
# bordered systems, or the defaults. Its `refinementSteps` are the
# default's in either case, the caller's being the merged solve's rounds:
# with none of them the solves of 𝒫 still refine as the direct method's
# do, which the border's small system is formed from.
(_ruleMethod(::Type{T}, ::Nothing)::DirectSolve) where {T} = DirectSolve(T)
(_ruleMethod(::Type{T}, method::DirectSolve)::DirectSolve) where {T} =
    _withFields(_withoutMerged(method);
                refinementSteps = DirectSolve(T).refinementSteps)

# Whether a point's solves are inexact: those of a rule point whose
# package setup solves a rule block by iterations (`_setupInexact`), and
# of a point that holds one.
_isInexact(point)::Bool = false
_isInexact(point::_RulePoint)::Bool = _setupInexact(point.package)
_isInexact(point::_HostPoint)::Bool = _isInexact(point.point)
_isInexact(point::_SpanPoint)::Bool = _isInexact(point.inner)
_isInexact(point::_SplitPoint)::Bool =
    any(part -> _isInexact(part.point), point.parts)

# 𝒫⁻¹rhs by the point's kept setup, the package's solve with its own
# refinement (not finite where it breaks down).
function _throughPackage(point::_RulePoint{T}, rhs::Vector{T}
                         )::Vector{T} where {T}
    X = zeros(T, length(rhs), 1)
    _directSolve!(X, point.package, point.method, point.bare,
                  reshape(rhs, :, 1), point.workspace)
    return vec(X)
end

# The solution of 𝒫x + U′(W U′ᴴx + force) + F′μ = 𝒫x₀ with F′ᴴx + offsets
# = 0, from x₀ (nothing for no force, no offsets): x, and what the step
# amplifies of the package's roundings, (‖x₀‖ + Σⱼ‖yⱼ‖|νⱼ|)/‖x‖.
function _throughRules(point::_RulePoint{T, RealT, TW}, x₀::Vector{T},
                       force::Union{Nothing, AbstractVector{TW}},
                       offsets::Union{Nothing, AbstractVector{TW}}
                       )::Tuple{Vector{T}, Float64} where {T, RealT, TW}
    (; setup, W) = point
    p, k = setup.p, size(setup.QE, 2)
    (k == 0 || !all(isfinite, x₀)) && return x₀, 1.0
    a = multiply(setup.TEw', vec(_wideTimes(point.Qt, TW.(x₀))))
    rhs = zeros(TW, k)
    rhs[1:p] .= a[1:p]
    offsets === nothing || (rhs[1:p] .+= offsets)
    along = multiply(W, a[p+1:k])
    force === nothing || (along .+= force)
    rhs[p+1:k] .= multiply(setup.TEw[p+1:k, p+1:k], along)
    ν = _luSolution(point.F, rhs)
    x = T.(TW.(x₀) .- vec(_wideTimes(point.Y, ν)))
    length = Float64(norm(x))
    cancelled = iszero(length) ? 1.0 :
                (Float64(norm(x₀)) +
                 sum(point.lengths .* Float64.(abs.(ν)))) / length
    return x, cancelled
end

# Whether a rule's products can be had in the wide type: the package's
# dense reference rules multiply in any type (a realified one as its rule
# does); any other rule gives the working precision's, which is all that a
# rule's products promise (developer notes §6, "The span's part in the
# working precision").
_wideProducts(rule)::Bool =
    rule isa Union{DenseRule, DensePortRule} ||
    (rule isa _RealifiedRule && _wideProducts(rule.rule))

# rhs − 𝒫x for the bare quadratic (nothing: its own right-hand side, with
# the centres of the diagonal's parts) at x in the working precision or in
# the wide type, in the wide type: by the package's
# errors there where every rule's products can be had in it
# (`_refinedErrors`); else the pointwise part in the wide type
# (`_pointwiseErrors!`, `_applyCouplings!`) and the rule terms, with the
# couplings on their ports, in the working precision (`_applyRules!`).
function _explicitErrors(bare::Quadratic{T}, x::AbstractVector,
                         rhs::Union{Nothing, Vector{T}}
                         )::Vector where {T}
    TW = extendedType(T)
    X = reshape(TW.(x), :, 1)
    all(term -> _wideProducts(term.rule), bare.rules) &&
        return vec(first(_refinedErrors(
            bare, nothing, X, rhs === nothing ? nothing :
                              reshape(TW.(rhs), :, 1))))
    E = zeros(TW, bare.n, 1)
    if rhs === nothing
        _pointwiseErrors!(E, bare, X)
        bare.b === nothing || (E .+= Array(bare.b))
    else
        E .= rhs
        bare.D === nothing || (E .-= Array(bare.D.diag) .* X)
        _applyCouplings!(E, bare, X, -1)
    end
    R = zeros(T, bare.n, 1)
    _applyRules!(R, bare, reshape(Vector{T}(x), :, 1), -1)
    return vec(E .+ R)
end

# The errors of a solution x at a rule point in factored form, as
# `_factoredErrors` has them with rhs − 𝒫x in the place of rhs − Dx: ρ₀ over
# the rows, small, the columns' forces in the wide type, and the
# equalities' errors.
function _ruleErrors(point::_RulePoint{T, RealT, TW},
                     rhs::Union{Nothing, Vector{T}}, x::AbstractVector{T}
                     )::Tuple where {T, RealT, TW}
    r = Vector{TW}(_explicitErrors(point.bare, x, rhs))
    return _splitErrors(point.setup, point.W, point.f, T.(r), r, x,
                        rhs === nothing)
end

# The errors of x (in the working precision or the wide type) at a rule
# point for q as stored, split as `_storedErrors` splits the other points':
# r = rhs − Ax of the quadratic as stored (`_ruleStoredErrors`),
# σ = T_E⁻¹Q_Eᴴr and ρ₀ = r − [F′ U′]σ, rounded once, with the force −σ and
# the equalities' errors.
function _ruleStoredSplit(point::_RulePoint{T, RealT, TW}, q::Quadratic,
                          rhs::Union{Nothing, Vector{T}}, x::AbstractVector
                          )::Tuple where {T, RealT, TW}
    (; setup) = point
    p, k = setup.p, size(setup.QE, 2)
    (; U, Ut) = _hostColumns(setup)
    r = Vector{TW}(_ruleStoredErrors(q, x, rhs; bare = point.bare))
    σ = solveTriangular(setup.TE, TW.(multiply(setup.QE', T.(r)));
                        upper = true)
    ρ₀ = r .- vec(_wideTimes(U, σ))
    errors = vec(_wideTimes(Ut[1:p, :], TW.(x)))
    rhs === nothing && (errors .+= setup.φ)
    return T.(ρ₀), .-σ[p+1:k], errors
end

# One right-hand side at a rule point (nothing: q's own, with the force and
# the equalities' offsets): x; the rounds kept on its errors in factored
# form, of the rounds asked for and one where the step cancels more than
# the point's bound; those kept after them, of the rounds asked for, on the
# errors of the quadratic as stored (`_ruleStoredSplit`), which near a wall
# is not the form on the basis to a rounding of the solution, as at the
# other points; the last estimate; what the step cancelled; and the errors
# formed for the rounds.
#
# The stored quadratic's errors are taken at x moved onto the equalities'
# set in the wide type (`_ontoSet`; `held`: the setup's equalities there),
# and the correction is the move with the solve (a complex port rule held
# to two equalities at a wall of 1e-8: 3.1e5 ε left by rounds that kept
# none, 0.19 ε after two with the move).
function _ruleSolve(point::_RulePoint{T, RealT, TW}, q::Quadratic,
                    rhs::Union{Nothing, Vector{T}}, rounds::Integer, held
                    )::Tuple where {T, RealT, TW}
    own = rhs === nothing
    start, cancelled = _throughRules(
        point, own ? point.x₀ : _throughPackage(point, rhs),
        own ? point.f : nothing, own ? point.setup.φ : nothing)
    take = cancelled > point.bound ? max(rounds, 1) : rounds
    (take > 0 && all(isfinite, start)) ||
        return start, 0, 0, Inf, cancelled, 0
    through(ρ₀, force, errors)::AbstractVector =
        first(_throughRules(point, _throughPackage(point, ρ₀), force, errors))
    function onStored(z::AbstractVector)::AbstractVector
        back = _ontoSet(held, TW.(z), own)
        return T.((back .- TW.(z)) .+
                  through(_ruleStoredSplit(point, q, rhs, back)...))
    end
    # (The last of the form's rounds is seen kept by the stored errors'
    # first correction, which their rounds start from: `_refinedRounds`.)
    x, kept, estimate, formed, ahead = _refinedRounds(
        z -> through(_ruleErrors(point, rhs, z)...), start, _unitRoundoff(T),
        take; after = rounds > 0 ? onStored : nothing)
    rounds > 0 || return x, kept, 0, estimate, cancelled, formed
    y, stored, later, more = _refinedRounds(onStored, x, _unitRoundoff(T),
                                            rounds; from = ahead)
    return y, kept, stored, stored > 0 ? later : estimate, cancelled,
           formed + more
end

# x at a rule point (or A⁻¹w on the equalities' directions for a column, or
# a matrix's columns), with the rounds (`_ruleSolve`). `rounds`, `stored`:
# the rounds kept of each kind (the fewest of the columns);
# `cancellation`: the most that a column's step cancelled; `products`: the
# errors formed for the rounds, over all the columns. (`open`: zero, here
# and at a rule's span point: what a factored point's rounds leave open of
# a solution whose sum cancels, `_pointRounds`, is not read beside rule
# parts.)
function _pointSolve(point::_RulePoint{T, RealT, TW}, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing;
                     rounds::Integer = 0, complement::Bool = false,
                     workspace::Workspace = Workspace()
                     )::Tuple where {T, RealT, TW}
    stored = _workingQuadratic(q)
    held = rounds > 0 ? _factorEqualities(point.setup) : nothing
    if w === nothing
        x, kept, later, estimate, cancellation, products =
            _ruleSolve(point, stored, nothing, rounds, held)
    else
        columns = Matrix{T}(reshape(w, size(w, 1), :))
        X = similar(columns)
        kept, later, products = typemax(Int), typemax(Int), 0
        estimate, cancellation = 0.0, 0.0
        for j in axes(columns, 2)
            y, k, k₂, e, c, m = _ruleSolve(point, stored, columns[:, j],
                                           rounds, held)
            X[:, j] .= y
            kept, later, products = min(kept, k), min(later, k₂), products + m
            estimate, cancellation = max(estimate, e), max(cancellation, c)
        end
        x = w isa AbstractMatrix ? X : vec(X)
    end
    return x, (; rounds = kept, stored = later, estimate, cancellation,
               open = 0.0, products, steps = 0, widened = 1)
end

# The count at a rule point (on the equalities' subspace), from the
# package's count for 𝒫 (exact where the rule has a factorization; none
# where it gives products alone, and then none here): by Haynsworth on
# [𝒫 U′ F′; U′ᴴ −W⁻¹ 0; F′ᴴ 0 0], whose Schur complements are A bordered by
# its p equalities and −Γ with Γ = [W⁻¹ + G_UU, G_UF; G_FU, G_FF],
# G = [F′ U′]ᴴ𝒫⁻¹[F′ U′] = T_EᴴNT_E,
#
#     i₋(A on the subspace) = i₋(𝒫) + i₊(Γ) − i₊(W) − p,
#
# for a core W that is not singular, with Γ's inertia read after the
# congruence by diag(W, I). A core holds only its range: with W = VΛVᴴ on
# it (the eigenvalues beyond the wide type's resolution of the largest,
# `_dependenceThreshold`), U′WU′ᴴ = (U′V)Λ(U′V)ᴴ, and the formula is that of
# the columns U′V with the core Λ, so that a direction which the core does
# not hold (a column without a core) is left out, as it adds nothing to A.
# Not certified.
function _pointCount(point::_RulePoint{T, RealT, TW}
                     )::Union{Nothing, Int} where {T, RealT, TW}
    point.count === nothing && return nothing
    (; setup, W) = point
    p, k = setup.p, size(setup.QE, 2)
    k == 0 && return point.count
    G = multiply(multiply(setup.TEw', point.N), setup.TEw)
    hard, soft = 1:p, p+1:k
    λ, V = isempty(soft) ? (real(TW)[], zeros(TW, 0, 0)) :
           hermitianEigen(hermitianPart(W))
    held = findall(>(_dependenceThreshold(real(TW)) *
                     maximum(abs, λ; init = zero(real(TW)))), abs.(λ))
    isempty(held) && p == 0 && return point.count
    Λ = λ[held]
    VΛ = V[:, held] .* transpose(Λ)
    ΛG = multiply(Matrix(VΛ'), G[soft, :])
    Γ = [Diagonal(Λ) .+ multiply(ΛG[:, soft], VΛ)   ΛG[:, hard];
         multiply(G[hard, soft], VΛ)                 G[hard, hard]]
    return point.count + hermitianInertia(hermitianPart(Γ))[1] -
           count(>(0), Λ) - p
end
# (No certificate with rule parts: every count is open, and a solve's
# status is read from the count above, `_mergedStatus`.)
_pointCounter(point::_RulePoint, q::Quadratic; o...)::Function =
    (σ::Real; escalate::Bool = true) ->
        _Count(0, 0, _directionCount(_workingQuadratic(q)))

# The errors of x for a quadratic with rule parts as stored, rhs − Ax
# (nothing: its own right-hand side, the groups' offsets with it), in the
# wide type: the pointwise part and the rule terms as `_explicitErrors` has
# them (the rule's in the working precision where its products are), and
# the factor groups' terms multiplied out in the wide type. `bare`: q
# without its factor groups, where the caller has it.
function _ruleStoredErrors(q::Quadratic{T}, x::AbstractVector,
                           rhs::Union{Nothing, Vector{T}};
                           bare::Quadratic = _explicitPart(q)
                           )::Vector where {T}
    TW = extendedType(T)
    r = Vector{TW}(_explicitErrors(bare, x, rhs))
    X = TW.(x)
    for g in something(q.lowRank, ())
        g.hard && continue
        rows = _supportRows(collect(1:q.n), q.layout, g.support)
        U = Matrix{T}(Array(g.U))
        ζ = vec(_wideTimes(Matrix(U'), X[rows]))
        rhs === nothing && (ζ .+= TW.(Array(g.β)))
        r[rows] .-= vec(_wideTimes(U, multiply(TW.(Array(g.C)), ζ)))
    end
    return r
end

# =============================================================================
# With the wall's span
# =============================================================================

# q's own equalities in the wide type: the package's projector with its
# Gram matrix formed and factored there (`_projectorIn`, as the package's
# refinement takes it for errors in that type), or nothing without
# equalities.
function _ownEqualities(q::Quadratic{T}
                        )::Union{Nothing, EqualityProjector} where {T}
    projector = _equalityProjector(q)
    projector === nothing && return nothing
    return _extended(() -> _projectorIn(extendedType(T), projector),
                     T)
end

# X, in the wide type, moved onto the directions of the equalities `own`,
# X − FG⁻¹FᴴX, or with `offsets` onto the set that they hold,
# x − FG⁻¹(Fᴴx + φ) (the package's `_ontoEqualities!`): a new array, X
# itself without equalities.
function _onOwn(own, X::AbstractVecOrMat, offsets::Bool = false
                )::AbstractVecOrMat
    own === nothing && return X
    moved = copy(reshape(X, size(X, 1), :))
    _ontoEqualities!(moved, own, offsets)
    return reshape(moved, size(X))
end

# The point of a quadratic with rule parts with the span of `wall`'s
# columns eliminated. The package's direct methods refuse this, and its
# span parts take A's products in the working precision beside rule parts
# (`_spanArithmetic`), where a stiff core's terms round at ε times the
# core: around a rule point they left the span coupled to its complement at
# that size, and x wrong to 1e-7 of its length with a core of 1e10. So the
# span's part is formed here, from products that take only the rule's term
# in the working precision (`_ruleStoredErrors`):
#
#     V = Z − B⁺(AZ),   AV = Fμ + ZH,   Θ = VᴴAV,
#     A⁻¹ = B⁺ + VΘ⁻¹Vᴴ,   x = x_B + VΘ⁻¹Vᴴ(h − Ax_B),
#
# with Z the span's basis on the equalities' directions (the package's
# `_wallBasis`), B⁺ the solves of the quadratic held to the span's
# complement (`_heldToSpan`, whose point is the rule's, the span's columns
# in its border), V in the wide type, corrected by B⁺(AV), what is left of
# its coupling to the complement, while that contracts, and Θ diagonalized
# in the extended precision (`_wallVectors`). The span's coefficients at
# the quadratic's own right-hand side are the fluxes Vᴴ(h − Ax_B) at the
# complement's part of the solution, read at each solve. Both AV and
# h − Ax_B hold the equalities' multipliers, Fμ, which V must not see: V is
# moved onto the directions of q's own equalities in the wide type
# (`_ownEqualities`), where a V orthogonal to F in the working precision
# alone left ε‖μ‖ in the fluxes, for Θ⁻¹ to multiply. What the rule's
# term rounds, ε|R||x|, is what is left: through Θ⁻¹ near a wall. The
# corrections of V end as `_RULE_SPAN` says.
function _ruleSpanPoint(q::Quadratic{T}, wall::AbstractVecOrMat;
                        amplification::Real = 16,
                        method::Union{Nothing, DirectSolve} = nothing
                        )::Union{Symbol, _SpanPoint} where {T}
    TW, RealT = extendedType(T), real(T)
    n = q.n
    columns = Matrix{T}(reshape(wall, size(wall, 1), :))
    Z = Matrix{T}(Array(_wallBasis(q, columns,
                                   _equalityProjector(q))))
    K = size(Z, 2)
    held = _heldToSpan(q, Z)
    inner = _rulePoint(held; amplification, method, declines = false)
    inner isa Symbol && return inner
    none = zeros(T, n)
    products(X::Matrix)::Matrix{TW} =
        reduce(hcat, [.-_ruleStoredErrors(q, X[:, j], none; bare = inner.bare)
                      for j in 1:K])
    function onComplement(R::Matrix)::Union{Nothing, Matrix{T}}
        Y = first(_pointSolve(inner, held, T.(R); rounds = 1))
        return all(isfinite, Y) ? Matrix{T}(reshape(Y, n, K)) : nothing
    end
    own = _ownEqualities(q)
    V = _onOwn(own, TW.(Z))
    left = Inf
    for round in 1:_RULE_SPAN.rounds
        Δ = onComplement(products(V))
        Δ === nothing && return :singular
        moved = Float64(norm(Δ))
        round > 1 && moved >= _RULE_SPAN.contraction * left && break
        V = _onOwn(own, V .- TW.(Δ))
        left = moved
        moved <= eps(RealT)^2 * Float64(norm(V)) && break
    end
    Θ = multiply(V', products(V))
    θ, VQ = _extended(RealT) do
        values, vectors = _wallVectors((; λ = nothing,
                                        S = (Θ .+ Θ') ./ 2))
        values, multiply(V, vectors)
    end
    all(x -> isfinite(x) && !iszero(x), θ) || return :singular
    done = merge(inner.done,
                 (; span = K, coupling = left / Float64(norm(V))))
    return _SpanPoint(inner, held, (; Z, own), Matrix(VQ), Vector(θ), TW[],
                      done)
end

# The corrections of a rule's span, V ← V − B⁺(AV): at most `rounds` of
# them, ended by one that is not below `contraction` times the one before
# it (the held solves' own rounding is reached, or the span is not coupled
# to its complement by them), and by one below the wide type's rounding of
# V (ε² of its norm).
const _RULE_SPAN = (; rounds = 5, contraction = 1 / 4)

# B⁺r taken off the span with the span's part of it, VΘ⁻¹Vᴴr, in the wide
# type, for a column r in that type or in the working precision; with what
# the held quadratic's solve cancelled.
function _ruleSpanColumn(point::_SpanPoint, r::AbstractVector, ::Type{T}
                         )::Tuple where {T}
    (; inner, held, span, V, θ) = point
    TW = eltype(V)
    C = _offSpan!(reshape(Vector{T}(r), :, 1), span.Z)
    Y, taken = _pointSolve(inner, held, C)
    _offSpan!(Y, span.Z)
    return TW.(vec(Y)) .+ multiply(V, multiply(V', TW.(r)) ./ θ),
           taken.cancellation
end

# One right-hand side at a rule's span point (nothing: q's own): x, the
# rounds kept, their estimate, what the held quadratic's solve cancelled,
# and the errors formed (the fluxes' at the first pass among them). The
# first pass is the complement's part from the held
# quadratic's point with the span's from its fluxes there, Vᴴ(h − Ax_B)/θ;
# a column's is B⁺w + VΘ⁻¹Vᴴw. The rounds are on the whole of it. A
# solution rounded to the working precision leaves the equalities' set by
# ε of its length, and AV = Fμ + ZΘ holds multipliers μ of the stiff
# cores' size, which turn that into a flux along the span, for Θ⁻¹ to
# multiply (near a wall x is long besides): so the fluxes, and the errors
# of the quadratic as stored (`_ruleStoredErrors`), are taken at x moved
# back onto that set in the wide type; the errors are taken off the
# equalities' columns there (their multipliers are most of them) and
# solved as a column, and the correction is that solve with the move. (The
# bordered systems' span points refine the complement's part alone, their
# span's part being the extended precision's; here what the caller
# names of a wall may leave the held quadratic near it still, and V then
# has the held solves' errors.)
function _ruleSpanOne(point::_SpanPoint, q::Quadratic{T},
                      rhs::Union{Nothing, Vector{T}}, rounds::Integer
                      )::Tuple where {T}
    (; inner, held, span, V, θ) = point
    TW = eltype(V)
    if rhs === nothing
        complement, taken = _pointSolve(inner, held)
        cancelled = taken.cancellation
        Y = _offSpan!(reshape(complement, :, 1), span.Z)
        # (The fluxes at the complement's part on the equalities' set in
        # the wide type: AV = Fμ + ZΘ holds multipliers of the core's size,
        # which what a rounding leaves of Fᴴx + φ would meet.)
        back = _onOwn(span.own, TW.(vec(Y)), true)
        fluxes = multiply(V', _ruleStoredErrors(q, back, nothing;
                                                bare = inner.bare))
        start = T.(back .+ multiply(V, fluxes ./ θ))
    else
        wide, cancelled = _ruleSpanColumn(point, rhs, T)
        start = T.(wide)
    end
    fluxed = rhs === nothing ? 1 : 0
    (rounds > 0 && all(isfinite, start)) ||
        return start, 0, Inf, cancelled, fluxed
    function correction(z::AbstractVector)::Union{Nothing, AbstractVector}
        back = _onOwn(span.own, TW.(z), rhs === nothing)
        errors = _onOwn(span.own, _ruleStoredErrors(q, back, rhs;
                                                    bare = inner.bare))
        δ = T.((back .- TW.(z)) .+ first(_ruleSpanColumn(point, errors, T)))
        return all(isfinite, δ) ? δ : nothing
    end
    x, kept, estimate, formed = _refinedRounds(correction, start,
                                               _unitRoundoff(T), rounds)
    return x, kept, estimate, cancelled, fluxed + formed
end

# x at a rule's span point (or A⁻¹w on the equalities' directions for a
# column, or a matrix's columns): `_ruleSpanOne` for each right-hand side.
function _ruleSpanSolve(point::_SpanPoint, q::Quadratic{T},
                        w::Union{Nothing, AbstractVecOrMat};
                        rounds::Integer = 0)::Tuple where {T}
    if w === nothing
        x, kept, estimate, cancellation, products =
            _ruleSpanOne(point, q, nothing, rounds)
    else
        columns = Matrix{T}(reshape(w, size(w, 1), :))
        X = similar(columns)
        kept, estimate, cancellation, products = typemax(Int), 0.0, 0.0, 0
        for j in axes(columns, 2)
            y, k, e, c, m = _ruleSpanOne(point, q, columns[:, j], rounds)
            X[:, j] .= y
            kept, estimate = min(kept, k), max(estimate, e)
            cancellation, products = max(cancellation, c), products + m
        end
        x = w isa AbstractMatrix ? X : vec(X)
    end
    return x, (; rounds = kept, stored = kept, estimate, cancellation,
               open = 0.0, products, steps = 0, widened = 1)
end
