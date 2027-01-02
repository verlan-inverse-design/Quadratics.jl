# The rule blocks' coupled systems on the merged solve's logic: a prototype
# (the plan's W35; README.md beside this file says what it shows).
#
# 𝒫 = D + Ξ + R(ϑ) is a quadratic's pointwise part and its rule blocks,
# without its factor groups. The package solves and counts with 𝒫 − σ by the
# coupled system of src/rules/coupled.jl, which keeps the rows S of small
# entries dᵢ − σ in a border beside the rules' ports. Here no row is kept:
# in the factor basis of the package side, P − σ = T D Tᴴ, the entries of
# the rows whose elimination amplifies a rounding are raised, D̂ = D + E_SΔE_Sᴴ,
# every row is eliminated into the rules' reduced parameters, and the raise
# is taken back by a system of the raised rows in the wide type. With
# V = TE_S and M̂ = 𝒫 − σ + VΔVᴴ, the raised quadratic,
#
#     (𝒫 − σ)⁻¹ = M̂⁻¹ + M̂⁻¹V K⁻¹ VᴴM̂⁻¹,   K = Δ⁻¹ − VᴴM̂⁻¹V,
#     i₋(𝒫 − σ) = i₋(M̂) + i₋(K) − i₋(Δ).
#
# M̂ is the package's own coupled system with an empty small set
# (`_coupledSystem` at the raised diagonal), so that its closure, its solves
# with the rule's factorization or by MINRES, its counts and its refusals
# are the package's code as it stands.
module MergedRuleBlocks

using LinearAlgebra
import Quadratics as Quad
using Quadratics: Quadratic, DirectSolve, SolveResult, Workspace,
                  extendedType, multiply, factorLU, hermitianInertia,
                  hermitianPart

# =============================================================================
# The point
# =============================================================================

# 𝒫 − σ at a raised diagonal. `systems`, `factor`, `compressed` (its
# diagonal the raised one), `σᵦ` and `system` are the package's: the
# shifted systems, the pointwise factorization at σ, the package side in its
# basis, the shift that it takes, and the coupled system of M̂ with an empty
# small set. `raised`: the rows S, δ their Δ, V = TE_S, X ≈ M̂⁻¹V, E the
# errors V − M̂X in the wide type, and K with its LU factorization. `reach`,
# `inverseNorm`: `_couplingReach` and `_inverseNorms`, which the count's
# certificate reads again. `negativeCount`: the count of 𝒫's eigenvalues
# below σ, not certified (nothing where a rule has none). `done`: what the
# point took.
struct RuleBlockPoint{T<:Number, RealT<:Real, TW<:Number}
    bare::Quadratic
    σ::RealT
    systems::Any
    factor::Any
    compressed::Any
    σᵦ::RealT
    system::Any
    raised::Vector{Int}
    δ::Vector
    V::Matrix{T}
    X::Matrix{T}
    E::Matrix{TW}
    K::Matrix{TW}
    F::Any
    reach::Vector{RealT}
    inverseNorm::RealT
    workspace::Workspace
    negativeCount::Union{Nothing, Int}
    done::NamedTuple
end

# The point of a quadratic without factor groups, `bare`, at the shift σ; or
# :singular (a rule block at its reduced parameter, or K, is), or :dense
# (more than `most` rows would be raised).
#
# Which rows are raised, and to what, is the merged solve's rule: a row is
# raised where dividing by its entry amplifies a rounding by more than
# `amplification`, ρᵢ = 1/(d̂ᵢ(M̂⁻¹)ᵢᵢ) in magnitude, by `_raisedBy(ρᵢ)`, in
# at most `_GUARD_LIMITS.sweeps` sweeps, each a new factorization of the
# rules (`_raisedEntries`). An entry that is zero, or whose elimination
# leaves nothing of the rule's own terms at its pixel, starts at the largest
# (as `_drowningRows` has it). An entry that is only negative stays: the
# rule's factorization has an inertia and M̂ need not be definite;
# `positive = true` raises those too, as the merged point has to.
#
# A reading costs a solve with the rules, where over columns it costs a
# triangular solve. `reading`: which rows are read. `:share`, those that the
# merged solve would read, ‖gᵢ‖²‖(R̂ − σ)⁻¹‖/|d̂ᵢ| > 1/2 with gᵢ the row's
# coupling on the ports: no other row is amplified by more than two.
# `:growth`, those whose elimination adds more than `amplification` times
# the quadratic's scale to the rule's parameter: fewer solves, and no bound
# on ρ for the others.
function ruleBlockPoint(bare::Quadratic{T}; σ::Real = 0,
                        method::DirectSolve = DirectSolve(T),
                        amplification::Real = 16, reading::Symbol = :share,
                        positive::Bool = false,
                        most::Integer = method.ruleSchurLimit,
                        workspace::Workspace = Workspace()
                        )::Union{Symbol, RuleBlockPoint} where {T}
    reading in (:share, :growth) || throw(ArgumentError(
        "reading must be :share or :growth; got :$reading"))
    TW, RealT = extendedType(T), real(T)
    σ = RealT(σ)
    systems = Quad._ShiftedSystems(bare, _withoutSmallSet(method), workspace)
    factor, compressed, σᵦ = Quad._shifted(systems, σ)
    # (The entries that are divided by, dᵢ − σᵦ; the rules' rows have an
    # infinite one and are left alone.)
    given = Array(compressed.d) .- RealT(σᵦ)
    package = findall(isfinite, given)
    level = maximum(abs, given[package]; init = zero(RealT))
    level > 0 || (level = RealT(systems.dMax))
    entries = copy(given)
    # (Before anything is factored the sizes of the couplings say which
    # entries start raised.)
    reach = _couplingReach(systems, factor)
    start = [i for i in package
             if iszero(given[i]) || (positive && given[i] < 0) ||
                8 * eps(RealT) * reach[i] >
                abs(given[i]) * RealT(systems.dMax)]
    entries[start] .= level
    raised = Int[]
    ruleSolves, sweeps = 0, 0
    local at, system, inverseNorm, V, X
    while true
        at = Quad._withFields(compressed; d = Quad._movedTo(
            compressed.d, ifelse.(entries .== given, Array(compressed.d),
                                  entries .+ RealT(σᵦ))))
        raised = findall(entries .!= given)
        length(raised) > most && return :dense
        system = Quad._coupledSystem(systems, factor, at, σᵦ, σ, workspace)
        try
            inverseNorm, taken = _inverseNorms(system, T)
            ruleSolves += taken
            bound = reading === :share ? inverseNorm / RealT(0.5) :
                    inv(RealT(amplification) * RealT(systems.dMax))
            rows = [i for i in package if entries[i] != given[i] ||
                    reach[i] * bound > abs(entries[i])]
            V = _unitLoads(bare, factor, rows)
            X = _raisedSolve(systems, factor, at, system, bare, V, workspace)
            ruleSolves += length(rows)
            higher = sweeps == Quad._GUARD_LIMITS.sweeps ? nothing :
                     _raisedEntries(entries[rows], multiply(Matrix(V'), X);
                                    amplification, level,
                                    final = sweeps + 1 ==
                                            Quad._GUARD_LIMITS.sweeps)
            if higher === nothing
                kept = findall(in(raised), rows)
                V, X = V[:, kept], X[:, kept]
                break
            end
            entries[rows] .= higher
        catch err
            err isa SingularException || rethrow()
            # A rule block singular at the raised diagonal, which 𝒫 need not
            # be: the raise is another one. Without a raise it is the
            # package's breakdown.
            (isempty(raised) || sweeps == Quad._GUARD_LIMITS.sweeps) &&
                return :singular
            entries[raised] .*= 2
        end
        sweeps += 1
    end
    (all(isfinite, X)) || return :singular
    d, d̂ = Array(compressed.d), Array(at.d)
    δ = real(TW).(d̂[raised]) .- real(TW).(d[raised])
    E, K = _raisedRowsSystem(bare, σ, δ, V, X)
    F = factorLU(K)
    F.info == 0 || return :singular
    counts = system.counted && system.perturbed == 0
    negativeCount = !counts ? nothing :
        Quad._inertiaCount(at, system).value +
        (isempty(K) ? 0 : hermitianInertia(K)[2]) - count(<(0), δ)
    done = (; raised = length(raised), sweeps, ruleSolves,
            factorizations = sweeps + 1)
    return RuleBlockPoint{T, RealT, TW}(
        bare, σ, systems, factor, at, RealT(σᵦ), system, raised, δ, V, X, E,
        K, F, reach, inverseNorm, workspace, negativeCount, done)
end

# The raised rows' system: the errors E = V − M̂X of their solutions, from
# the quadratic as stored in the wide type, and
#
#     K = Δ⁻¹ − VᴴM̂⁻¹V = Δ⁻¹ − VᴴX − EᴴX − EᴴM̂⁻¹E,
#
# without its last term, which is of the second order in the errors: the
# rule's solves are the working precision's, and K is right to about that
# precision squared.
function _raisedRowsSystem(bare::Quadratic{T}, σ::Real, δ::Vector,
                           V::Matrix{T}, X::Matrix{T}
                           )::Tuple{Matrix, Matrix} where {T}
    TW = extendedType(T)
    s = length(δ)
    s == 0 && return zeros(TW, bare.n, 0), zeros(TW, 0, 0)
    G = Quad._wideTimes(Matrix(V'), TW.(X))
    E = reduce(hcat, [_shiftedErrors(bare, σ, X[:, j], V[:, j]) for j in 1:s])
    E .-= Quad._wideTimes(V, δ .* G)
    K = Matrix{TW}(Diagonal(inv.(δ))) .- G .-
        Matrix(Quad._wideTimes(Matrix(X'), E)')
    return E, hermitianPart(K)
end

# rhs − (𝒫 − σ)x (nothing: 𝒫's own right-hand side) for the quadratic as
# stored, in the wide type: the merged rule point's errors
# (`_explicitErrors`) with the shift.
function _shiftedErrors(bare::Quadratic{T}, σ::Real, x::Vector{T},
                        rhs::Union{Nothing, Vector{T}}
                        )::Vector where {T}
    TW = extendedType(T)
    e = Vector{TW}(Quad._explicitErrors(bare, x, rhs))
    iszero(σ) || (e .+= real(TW)(σ) .* TW.(x))
    return e
end

# =============================================================================
# The solve
# =============================================================================

# (𝒫 − σ)⁻¹rhs by one pass through the raised quadratic and the way back,
# the two summed in the wide type and rounded once.
function _throughRaised(point::RuleBlockPoint{T, RealT, TW}, rhs::Vector{T}
                        )::Vector{T} where {T, RealT, TW}
    x⁰ = vec(_raisedSolve(point.systems, point.factor, point.compressed,
                          point.system, point.bare, reshape(rhs, :, 1),
                          point.workspace))
    isempty(point.raised) && return x⁰
    there = vec(Quad._wideTimes(Matrix(point.V'), TW.(x⁰)))
    y = Quad._luSolution(point.F, there)
    return T.(TW.(x⁰) .+ vec(Quad._wideTimes(point.X, y)))
end

# x with (𝒫 − σ)x = rhs (nothing: 𝒫's own right-hand side, its centres
# with it), with at most `rounds` rounds on the errors of the quadratic as
# stored, kept while they contract (`_refinedRounds`). Returns x, the rounds
# kept, the estimate of its error and the solves with the rules taken.
function pointSolve(point::RuleBlockPoint{T},
                    rhs::Union{Nothing, Vector{T}} = nothing;
                    rounds::Integer = 2)::Tuple where {T}
    (; bare, σ) = point
    own = rhs === nothing ? Quad._explicitLinear(bare) : rhs
    side = own === nothing ? zeros(T, bare.n) : Vector{T}(Array(own))
    x = _throughRaised(point, side)
    (rounds > 0 && all(isfinite, x)) || return x, 0, Inf, 1
    x, kept, estimate, formed = Quad._refinedRounds(
        z -> _throughRaised(point, T.(_shiftedErrors(bare, σ, z, rhs))), x,
        Quad._unitRoundoff(T), rounds)
    return x, kept, estimate, 1 + formed
end

# The package's name for a solve through a kept setup, by which its merged
# rule point asks for the solves of 𝒫 (`_throughPackage`): a point of 𝒫
# is such a setup, with as many rounds as the method has refinement steps
# (as many as a rule solved by iterations takes, where one is).
function Quad._directSolve!(X::AbstractMatrix, point::RuleBlockPoint{T},
                            method::DirectSolve, ::Quadratic,
                            rhs::AbstractMatrix, ::Workspace
                            )::AbstractMatrix where {T}
    rounds = Quad._setupInexact(point) ? method.ruleRefinementSteps :
                                         method.refinementSteps
    for j in axes(rhs, 2)
        X[:, j] .= first(pointSolve(point, Vector{T}(rhs[:, j]); rounds))
    end
    return X
end
Quad._setupInexact(point::RuleBlockPoint)::Bool = !point.system.counted

# The merged rule point of a quadratic with its columns (`_rulePoint`)
# around a point of 𝒫 in the place of the package's direct setup. It is that
# function's body with one call changed, since the package's method for 𝒫
# there is a DirectSolve and nothing else; the point it returns is the
# package's, and so are its solves (`_pointSolve`) and its count
# (`_pointCount`). `options`: `ruleBlockPoint`'s.
function columnsPoint(q::Quadratic{T}; amplification::Real = 16,
                      method::Union{Nothing, DirectSolve} = nothing,
                      options...)::Union{Symbol, Quad._RulePoint} where {T}
    TW, RealT = extendedType(T), real(T)
    form, one = Quad._basisForm(q, nothing)
    setup = Quad._columnFactor(nothing, form, one)
    setup isa Symbol && return setup
    W, f = Quad._factorCore(form, setup, T)
    p, k = setup.p, size(setup.QE, 2)
    bare = Quad._explicitPart(q)
    method = Quad._ruleMethod(T, method)
    inner = ruleBlockPoint(bare; method, amplification, options...)
    inner isa Symbol && return inner
    x₀ = first(pointSolve(inner; rounds = method.refinementSteps))
    Y = zeros(T, q.n, k)
    Quad._directSolve!(Y, inner, method, bare, setup.QE, inner.workspace)
    (all(isfinite, x₀) && all(isfinite, Y)) || return :rules
    Qt = Matrix(setup.QE')
    N = hermitianPart(Quad._wideTimes(Qt, TW.(Y)))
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
    return Quad._RulePoint{T, RealT, TW}(
        bare, inner, method, inner.workspace, setup, Qt, Y,
        Float64[norm(view(Y, :, j)) for j in 1:k], N, W, f, F, x₀,
        inner.negativeCount, Float64(amplification),
        (; grams = 0, sweeps = 0, raised = length(inner.raised), left = NaN,
         factor = :rules, setup = setup.rung))
end

# =============================================================================
# The count
# =============================================================================

# The count of 𝒫's eigenvalues below σ from a point there (`_Count`: its
# value, and the bounds that are certified), i₋(M̂) + i₋(K) − i₋(Δ), each
# taken at the two ends of an interval.
#
# M̂'s: with the rules' blocks shifted by ±g and the package side by ±e, by
# the package's count of the coupled system. Where the two agree, no
# quadratic between them is singular; g is half the reciprocal of the
# estimate of ‖(R̂ − σ)⁻¹‖, and has to exceed what R̂ is off by, η
# (`_formationErrors`). So the certificate takes two more factorizations of
# the rules, and trusts what a rule promises of one: its inertia, and its
# backward error (or, where it reports none, the package's estimate).
#
# K's: K is off by the term EᴴM̂⁻¹E that its formation leaves out, which the
# gap bounds, and by the errors' own rounding (`_raisedRowsBound`); its
# count is the package's for every matrix within those (`_countWithin`).
#
# Throws the package's refusals where a rule block was solved by iterations
# or its factorization perturbed pivots.
function pointCount(point::RuleBlockPoint{T, RealT})::Quad._Count where
                   {T, RealT}
    (; systems, factor, compressed, σᵦ, σ, system, raised, δ) = point
    atPoint = Quad._inertiaCount(compressed, system).value
    s, free = length(raised), count(<(0), δ)
    η, e = _formationErrors(point)
    g = isfinite(point.inverseNorm) ? inv(2 * point.inverseNorm) :
        zero(RealT)
    value = something(point.negativeCount)
    open = Quad._Count(value, 0, point.bare.n)
    g > 2 * η || return open
    within(sign::Int)::Int = Quad._inertiaCount(compressed, Quad._coupledSystem(
        systems, factor, compressed, σᵦ + sign * RealT(e), σ + sign * g,
        Quad._subWorkspace(point.workspace, :ends))).value
    low, high = within(-1), within(1)
    low == atPoint == high ||
        return Quad._Count(value, max(low - free, 0),
                           min(high + s - free, point.bare.n))
    s == 0 && return Quad._Count(atPoint)
    scaling = Quad._equilibration(point.K, s)
    bound = scaling .* _raisedRowsBound(point, Float64(g - η), Float64(e)) .*
            transpose(scaling)
    found = Quad._countWithin(scaling .* point.K .* transpose(scaling),
                              z -> multiply(bound, z))
    return Quad._offsetCount(found, atPoint - free)
end

# What the reduced form of M̂ − σ may be off by, in the factor basis: η on
# the rules' blocks, the factorization's backward error (the package's
# `factorizationError`) with the closure's rounding, a sum per pixel over
# the rows that touch it; and e on the package side, the pointwise
# factorization's error seen through T⁻¹ (zero without couplings among the
# package's rows), with the rounding of the couplings brought into that
# basis, which counts on both. (‖T⁻¹‖² is estimated, as the package
# estimates a rule's norm.)
function _formationErrors(point::RuleBlockPoint{T, RealT}
                          )::Tuple{Float64, Float64} where {T, RealT}
    (; systems, factor, bare) = point
    u = Quad._boundRoundoff(T)
    width = maximum(rows -> size(rows, 2), bare.ruleStructure.touching)
    own = maximum(zip(bare.rules, systems.rules.norms)) do (term, norms)
        Float64(Quad._termNormBound(term, Quad._typedPrototype(bare), norms))
    end
    whole = own + Float64(systems.scale) + abs(Float64(point.σ)) +
            _closureSize(point, true)
    β = systems.factorizationError[]
    η = (β + (width + 4) * u) * whole
    factor === nothing && return η, 0.0
    inverse² = Float64(Quad._normEstimate(Quad._typedPrototype(bare), bare.n,
                                          T <: Real) do Z
        Quad._transform(factor, bare.pointwise,
                        Quad._transform(factor, bare.pointwise, Z,
                                        :inverseAdjoint), :inverse)
    end)
    across = 8u * sqrt(inverse²) *
             Float64(sqrt(maximum(point.reach; init = zero(RealT))) *
                     sqrt(width))
    return η + across,
           factor.backwardError * Float64(systems.scale) * inverse² + across
end

# A bound, entry by entry, of what K is off by: with e_j the errors E's
# columns in the factor basis, their rows on the package side p and on the
# rules r, EᴴM̂⁻¹E is at most qᵢqⱼ,
#
#     q² = Σ_p |e|²/|d̂| + (‖e_r‖ + c‖D̂⁻¹e_p‖)²/gap,
#
# c² the couplings' largest sum over a pixel (`_closureSize`) and `gap` what
# is left of the rules' distance from singular; and the errors' own
# rounding, ρ, meets the solutions X.
function _raisedRowsBound(point::RuleBlockPoint{T, RealT, TW}, gap::Float64,
                          e::Float64)::Matrix{Float64} where {T, RealT, TW}
    (; bare, systems, factor, compressed, σᵦ, σ, δ, V, X, E, K) = point
    uw = Quad._boundRoundoff(TW)
    terms = bare.n + 8
    lengths(M::AbstractMatrix)::Vector{Float64} =
        [Float64(norm(view(M, :, j))) for j in axes(M, 2)]
    Ez = factor === nothing ? T.(E) :
         Quad._transform(factor, bare.pointwise, T.(E), :inverse)
    d̂ = Float64.(abs.(Array(compressed.d) .- σᵦ)) .- e
    onRules = Array(systems.rules.mask)
    c = sqrt(_closureSize(point, false))
    Ep, Er = Ez[.!onRules, :], Ez[onRules, :]
    d̂p = d̂[.!onRules]
    q = sqrt.(vec(sum(abs2.(Ep) ./ d̂p; dims = 1)) .+
              (lengths(Er) .+ c .* lengths(Ep ./ d̂p)) .^ 2 ./ gap)
    # The errors' rounding: the wide type's, of the terms that E sums; and
    # the working precision's of a rule's products where the rule has no
    # others (`_wideProducts`).
    x, v = lengths(X), lengths(V)
    G = Float64.(abs.(multiply(Matrix(V'), X)))
    ρ = terms * uw .* ((Float64(systems.normA) + abs(Float64(σ))) .* x .+ v .+
                       norm(V) .* vec(maximum(Float64.(abs.(δ)) .* G;
                                              dims = 1)) .* sqrt(length(δ)))
    for (r, term) in enumerate(bare.rules)
        Quad._wideProducts(term.rule) && continue
        ρ .+= (length(systems.rules.rows[r]) + 4) * Quad._boundRoundoff(T) *
              Float64(Quad._termNormBound(term, Quad._typedPrototype(bare),
                                          systems.rules.norms[r])) .* x
    end
    formed = terms * uw .* (v .+ lengths(E)) .* transpose(x)
    B = x .* transpose(ρ) .+ ρ .* transpose(x) .+ q .* transpose(q) .+
        formed .+ transpose(formed) .+ 4uw .* Float64.(abs.(K)) .+
        Diagonal(4uw .* Float64.(abs.(inv.(δ))))
    return (1 + 1e-6) .* B
end

# =============================================================================
# Helpers
# =============================================================================

# The method for the package's coupled systems with an empty small set: no
# threshold, no pivot test and no forced rows.
_withoutSmallSet(method::DirectSolve)::DirectSolve =
    Quad._withFields(Quad._withoutMerged(method); smallDiagonal = 0.0,
                     smallPivot = 0.0, ruleSchurLimit = 0)

# V = TE_S, the unit loads of the rows S of the factor basis on x's rows.
function _unitLoads(bare::Quadratic{T}, factor, rows::Vector{Int}
                    )::Matrix{T} where {T}
    V = zeros(T, bare.n, length(rows))
    for (j, i) in enumerate(rows)
        V[i, j] = 1
    end
    (factor === nothing || isempty(rows)) && return V
    return Matrix{T}(Quad._transform(factor, bare.pointwise, V, :multiply))
end

# M̂⁻¹rhs by the package's coupled system (one solve with each rule a
# column).
function _raisedSolve(systems, factor, compressed, system,
                      bare::Quadratic{T}, rhs::Matrix{T},
                      workspace::Workspace)::Matrix{T} where {T}
    X = zeros(T, size(rhs)...)
    isempty(rhs) && return X
    Quad._shiftedSolve!(X, factor, compressed, system, bare, rhs, false,
                        workspace)
    return X
end

# ‖gᵢ‖² for each row of the package side, gᵢ its coupling on the rules'
# coordinates in the factor basis, by the norms of the ports it is on.
function _couplingReach(systems, factor)::Vector
    (; q, rules) = systems
    V = rules.couplingColumns
    factor === nothing || size(V, 2) == 0 ||
        (V = Quad._transform(factor, q.pointwise, V, :inverse))
    reach = zeros(real(eltype(q)), q.n)
    for (c, (r, J)) in enumerate(rules.columnOf)
        term = q.rules[r]
        j = Quad._portOf(J, Quad._ruleRealFic(term.rule))
        ν = j == 1 ? one(eltype(reach)) :
            Quad._portNorm(term.rule, term.ϑ, j, Quad._typedPrototype(q),
                           rules.norms[r])
        reach .+= ν .* abs.(Array(view(V, :, c)))
    end
    return reach .^ 2
end

# The largest estimate of ‖(R(ϑ_eff) − σ)⁻¹‖ over the rules' blocks, by the
# package's Lanczos estimate of a norm, and the solves it took.
function _inverseNorms(system, ::Type{T})::Tuple{Real, Int} where {T}
    largest, taken = zero(real(T)), Ref(0)
    for block in system.rules
        largest = max(largest, Quad._normEstimate(
            block.Z, length(block.rows), T <: Real) do Z
            taken[] += 1
            ldiv!(similar(Z), block.factorization, Z)
        end)
    end
    return largest, taken[]
end

# The largest sum over the rows that touch a pixel of ‖gᵢ‖², or `divided`
# by the raised entries: what the eliminations add to a rule's parameter.
function _closureSize(point::RuleBlockPoint, divided::Bool)::Float64
    (; systems, compressed, σᵦ, reach) = point
    root = [sqrt.(reach); 0]
    weights = divided ?
              [abs.(inv.(Array(compressed.d) .- σᵦ)); 0] : nothing
    return maximum(systems.q.ruleStructure.touching; init = 0.0) do rows
        Float64(maximum(Quad._pixelSums(Array(rows), root, root, weights, 1);
                        init = zero(eltype(root))))
    end
end

# The entries of the rows that were read, raised until none is amplified
# beyond the bound, or nothing where none is: the merged solve's sweep
# (`_sweptRaise`) on these rows alone. G holds their rows of M̂⁻¹ at the
# entries `before`; with the rows S raised by Δ since, it is
# G − G_:S(Δ⁻¹ + G_SS)⁻¹G_S:, whose diagonal gives each row's reading.
function _raisedEntries(before::Vector{RealT}, G::Matrix;
                        amplification::Real, level::RealT, final::Bool
                        )::Union{Nothing, Vector{RealT}} where {RealT}
    entries = copy(before)
    # (A reading is a difference from one, right to a few roundings.)
    rounding = 8 * size(G, 1) * eps(RealT)
    for _ in 1:Quad._GUARD_LIMITS.raises
        S = findall(entries .!= before)
        now = real.(diag(G))
        if !isempty(S)
            inner = Diagonal(inv.(entries[S] .- before[S])) + G[S, S]
            now .-= real.(vec(sum(Quad._rightDivided(G[:, S], Matrix(inner)) .*
                                  conj.(G[:, S]); dims = 2)))
        end
        readings = entries .* now
        readings[.!isfinite.(readings)] .= 0
        lost = .!(abs.(readings) .> rounding)
        over = findall(lost .| (abs.(inv.(readings)) .> amplification))
        isempty(over) && break
        for i in over
            ρ = inv(readings[i])
            entries[i] = lost[i] ?
                         Quad._restarted(true, zero(RealT), abs(entries[i]),
                                         abs(ρ), level, one(RealT)) :
                         entries[i] * Quad._raisedBy(ρ)
            final && (entries[i] = max(entries[i], level))
        end
    end
    return entries == before ? nothing : entries
end

end # module
