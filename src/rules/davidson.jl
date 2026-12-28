# The minimal eigenpair of a quadratic with rule parts from the rules'
# products and preconditioners (developer notes §11): generalized Davidson
# on the rule side with the package side eliminated exactly, its directions
# from two preconditioners. The type (TwoPathDavidson) is in src/types/.
#
# Write A = [A_xx C; Cᴴ Q] with x the rule blocks and Q the whole package
# side (its pointwise part and the factor groups' rows there, which its own
# direct methods solve and count), and T(σ) = A_xx − σ − C(Q − σ)⁻¹Cᴴ. For
# σ < λ_min(Q), T is decreasing and concave (T′ ⪯ −I, T″ ⪯ 0), and for a
# rule-side orthonormal basis V the smallest root θ of
# g(σ) = λ_min(VᴴT(σ)V) is the Rayleigh–Ritz value of A over V ⊕ ℂ^{n_y}:
# the package side is always fully in the search space (Voss and Werner's
# Rayleigh functional; the projection step of nonlinear Arnoldi). Newton from
# an upper bound decreases to θ, with g′(σ) = −‖ũ‖² for the completed Ritz
# vector ũ = (u_x, −(Q − σ)⁻¹Cᴴu_x). ũ's residual has zero package rows, and
# its rule rows give the directions.

"""
    TwoPathDavidson(T = Float64; tolerance, maxIterations, blockSize,
                    basisSize, restartSize, paths, couplingCorrection,
                    newtonTolerance, newtonSteps, deflatedNewtonSteps,
                    packageTolerance, poleMargin, ownWeight,
                    marginResolution, smallDiagonal, smallPivot,
                    coreTolerance, pointwise, complexSpan)

The minimum eigenvalue of A and its eigenvector for a quadratic with rule
parts, from the rules' products and preconditioners alone (developer notes
§11): generalized Davidson on the rule blocks, with the package side (the
other blocks, their couplings and the factor groups' rows there) eliminated
exactly by its direct methods. For a rule-side basis V, the extraction is the
smallest root θ of λ_min(VᴴT(σ)V) = 0, T(σ) = A_xx − σ − C(Q − σ)⁻¹Cᴴ, found
by Newton from an upper bound: the Rayleigh–Ritz value of A over V ⊕ ℂ^{n_y},
at k package solves per Newton step. The completed Ritz vector's residual has
zero package rows, and its rule rows r_x give up to two directions per step,
by the two paths of `paths`:

- `:reduced` (path 1, the default): the rule's [`rulePreconditioner`](@ref)
  at its reduced parameter ϑ_eff(θ), the package side's pointwise part
  eliminated into it as in the direct methods;
- `:blockwise` (path 2): the rule's preconditioner at its own parameter, and
  with `couplingCorrection` its first coupling correction,
  M⁻¹r_x + M⁻¹C(Q − θ)⁻¹CᴴM⁻¹r_x;
- `:both`: both, so that the extraction is never worse than either path
  alone, at two directions per step (on the photonic toy about 1.6 times
  the solves of `:reduced`: developer notes §11).

λ is the Rayleigh quotient of the returned vector, from a product with A,
and the residual is measured against it. Products cannot certify that
nothing lies lower: `bracket` is (−Inf, λ), so a positive λ verifies
nothing, while a negative one certifies a negative eigenvalue (to the
rounding of one product), and on a Lagrangian's evaluation slot the label
is `:violated` or stays `:unverified` accordingly; use
[`DirectEigen`](@ref) with a rule that has a factorization for the
certified bracket. Newton needs σ < λ_min(Q), which the package's counts
check at every step; where the root lies close to the package's spectrum
(graded multipliers put it there), the exact count of the projected
matrix, by Haynsworth, brackets it on either side of the pole, and where
it sits at the pole itself (the bottom eigenvector of A the package's own)
the package's bottom eigenvector is deflated into the projected problem, or
a block of them where the package's lowest eigenvalues cluster (within
`poleMargin` of its bottom, as a symmetry puts them). Only if neither
converges does the method continue as [`PreconditionedLanczos`](@ref) from
its best vector.

A Ritz vector that is the package's own (the weight ‖u_x‖² of its rule rows
at most `ownWeight`) is an eigenvector of A whatever the basis holds, so its
residual says nothing of the rule blocks: before the method stops there it
verifies them. With q₁ deflated, A has an eigenvalue below θ exactly where
the bordered T̃(θ) over the rule side and q₁ has a negative one; the method
iterates on that matrix's second eigenpair (μ₂, x₂) over V (its first is the
Ritz vector's), with the same directions, until the pair is resolved, or a
negative Ritz value appears and the iteration carries on below θ. Resolved
means a residual at most `marginResolution`·μ₂ through
1 + ⌈log n_x / (2 log(1/`marginResolution`))⌉ expansions in a row, or at
most the tolerance: an eigenvector below θ then lies 1/`marginResolution`
residuals from the pair, each expansion multiplies its weight in the basis
by about that factor squared, and a random start holds 1/n_x of it
(developer notes §11). `details` then has `verificationSteps`,
`ruleMargin` = μ₂ (the rule side holds nothing within about that much of λ)
and `ruleVector`, the pair's vector (unit): beside the eigenvector, a start
for the check of a nearby quadratic (`warmStart = [w ruleVector]`, in a dual
loop), whose verification it shortens.

On a mixed quadratic whose rule blocks are all complex, `complexSpan`
takes the Rayleigh–Ritz value over the complex span of the basis: its
columns are complex primaries P on the rule blocks' coordinates,
orthonormal (PᴴP = I), and the space is the real span of P and iP, the
multiples by i at no rule product of their own (a rule's products commute
with i at its own parameter, and its ports' values too), so that it doubles
where the rule products do not. The multiples are not stored: their
products are P's, multiplied by i, but for the package rows, which are
kept, and the stored parts' commutator with i, kept only where it is not
zero (developer notes §11, "J without copies"). `basisSize` bounds the real
dimension of the space, twice the primaries'; a restart keeps the complex
span of the kept vectors (fewer of them where it and the expansion would
overflow `basisSize`), and a column within the complex span of the others
beside it adds no primary and no product (a complex rule's witnesses come
as pairs v, iv). Every product is formed with a primary or combined from
formed ones by orthonormal maps, as the real basis's are. It needs every
rule's own parameter proper, and is inert elsewhere: the method is then the
real one, bit for bit.

Defaults, with ε = `eps(real(T))`: `tolerance = ε^(2/3)` (on
‖Aw − λw‖/‖A‖), `maxIterations = 200` (outer iterations), `blockSize = 2`
(the start, from the warm start's rule rows, the rules' witnesses and random
vectors), `basisSize = 30` and `restartSize = 4` (restarts keep the lowest
Ritz vectors of the projected T(θ), bordered when deflated),
`couplingCorrection = true`; for the root, `newtonTolerance = 10ε`
(relative to max(|σ|, the scale of A's diagonal)), `newtonSteps = 200` (the
steps of each search, Newton's and the bisection's) and
`deflatedNewtonSteps = 100` (Newton's, deflated); near the pole,
`packageTolerance = 1e-8` (the package's bisection for the lower bound on
λ_min(Q) that Newton starts from, relative, never below `DirectEigen`'s 4ε
of the problem's type) and `poleMargin = 1e-6` (the start lies below that
bound by its bracket's width or by poleMargin·max(|λ_min(Q)|, the scale of
A's diagonal), whichever is larger); `ownWeight = tolerance` (a negative
value never verifies) and `marginResolution = 0.1` (0 resolves the pair to
the tolerance); and the options of the package's direct solves,
`smallDiagonal = √ε`, `smallPivot = 0`, `coreTolerance = 100ε` and
`pointwise = PointwiseFactorization()`; and `complexSpan = true`.
"""
TwoPathDavidson(T::Type{<:Number} = Float64;
                tolerance = eps(real(T))^(2 / 3), maxIterations = 200,
                blockSize = 2, basisSize = 30, restartSize = 4,
                paths = :reduced, couplingCorrection = true,
                newtonTolerance = 10 * eps(real(T)), newtonSteps = 200,
                deflatedNewtonSteps = 100, packageTolerance = 1e-8,
                poleMargin = 1e-6, ownWeight = tolerance,
                marginResolution = 0.1, smallDiagonal = sqrt(eps(real(T))),
                coreTolerance = 100 * eps(real(T)),
                pointwise = PointwiseFactorization(),
                complexSpan = true, smallPivot = 0.0)::TwoPathDavidson =
    TwoPathDavidson(tolerance, maxIterations, blockSize, basisSize,
                    restartSize, paths, couplingCorrection, newtonTolerance,
                    newtonSteps, deflatedNewtonSteps, packageTolerance,
                    poleMargin, ownWeight, marginResolution, smallDiagonal,
                    coreTolerance, pointwise, complexSpan, smallPivot)

_definiteCheck(method::TwoPathDavidson, q::Quadratic, warmStart, rng,
               workspace::Workspace)::EigenResult =
    _twoPathCheck(method, q, warmStart, rng, workspace, nothing)

# The check, from `systems` when they come from an earlier call at the same
# quadratic (`_ShiftedSystems(systems, method, workspace)`:
# ShiftInvertDavidson's, starting it). A function of its own, not a method of
# `_definiteCheck` with the systems as for DirectEigen: with one, the first
# `definiteCheck` of a session spent minutes inferring (thirty on three
# chained blocks, where it takes ten seconds without; developer notes §9).
function _twoPathCheck(method::TwoPathDavidson, q::Quadratic{T}, warmStart,
                       rng, workspace::Workspace,
                       systems::Union{Nothing, _ShiftedSystems}
                       )::EigenResult where {T}
    RealT = real(T)
    q.rules === nothing && throw(ArgumentError(
        "TwoPathDavidson is for quadratics with rule parts; use DirectEigen " *
        "or PreconditionedLanczos"))
    _checkComposable(q, "TwoPathDavidson")
    systems === nothing && (systems = _ShiftedSystems(q, method, workspace))
    normA = systems.normA                  # normBound(q), formed once
    target = RealT(method.tolerance) * normA      # in the problem's precision
    side = _ruleSide(q, systems.rules)
    Qy = side.ny > 0 ? _packageQuadratic(q) : nothing
    Qsystems = Qy === nothing ? nothing :
               _ShiftedSystems(Qy, method,
                               _subWorkspace(workspace, :davidsonPackage))
    scale = systems.dMax

    # The rules' own parameters for path 2, their blocks' rows of D absorbed:
    # they depend on no shift.
    own = method.paths in (:both, :blockwise) ? _ownParameters(q) : nothing
    V = _davidsonStart(q, side, method.blockSize, warmStart, rng)
    # The basis V and its products AV; under the complex span, where every
    # rule block is complex, V is the span of complex primaries and their
    # multiples by i, its products held with it (`_ComplexSpan`), and AV is
    # nothing.
    if method.complexSpan && _hasComplexSpan(q)
        V, products = _spanStart(q, side, V)
        AV = nothing
    else
        AV = _embeddedProducts(q, side, V)
        products = size(V, 2)
    end
    θ = RealT(Inf)
    # A certified lower bound on λ_min(Q) (count 0 there), found once when an
    # upper bound lies in the package's spectrum: Newton starts there, below
    # the pole of (Q − σ)⁻¹.
    belowQ = nothing
    best = nothing
    # The package's bottom eigenpairs (Q₁, Λ: q₁ and λ_Q but for a cluster),
    # deflated once the root sits at the package's pole (the bottom
    # eigenvector of A the package's own).
    deflation = nothing
    # The largest backward error of the package's own direct checks (its
    # lower bound and its bottom eigenpair), for the certificate.
    packageError = Ref(0.0)
    # The verification of the rule side, when the Ritz vector is the
    # package's own: its steps, and the lowest eigenpair it found of the
    # rule side's problem at θ (its eigenvalue and the full vector).
    verificationSteps = 0
    ruleMargin = ruleVector = nothing
    # The verification steps in a row whose pair was resolved to
    # marginResolution of its margin, and how many of them end it (one more
    # than the expansions between them): an expansion multiplies the weight
    # of an eigenvector below zero in the basis by about marginResolution⁻²,
    # and a random start holds 1/n_x of it.
    resolvedSteps = 0
    resolvedNeeded = method.marginResolution > 0 ?
        2 + ceil(Int, log(side.nx) / (2 * log(1 / method.marginResolution))) :
        typemax(Int)
    status = :maxIterations
    iterations = 0
    while iterations < method.maxIterations
        iterations += 1
        H, CV = _projection(V, AV, side)
        H = hermitianPart(H)
        upper = min(θ, RealT(first(hermitianEigenvalues(H))))
        σ₀ = upper
        if Qsystems !== nothing && !_noneBelow(_countBelow(Qsystems, σ₀))
            belowQ === nothing &&
                (belowQ = _packageLowerBound(Qy, method, scale, workspace,
                                             packageError))
            σ₀ = min(σ₀, belowQ)
        end
        root = deflation === nothing ?
               _rayleighFunctionalRoot(H, CV, Qsystems, Qy, σ₀, upper, method,
                                       scale, workspace) :
               _deflatedRoot(H, CV, deflation, Qsystems, Qy, upper, method,
                             scale, workspace)
        if root === nothing && deflation === nothing && Qy !== nothing
            deflation = _packageBottom(Qy, Qsystems, method, scale,
                                       workspace, packageError)
            root = _deflatedRoot(H, CV, deflation, Qsystems, Qy, upper,
                                 method, scale, workspace)
        end
        if root !== nothing && deflation === nothing
            θ₀, c₀, Z₀ = root
            root = (θ₀, c₀,
                    side.ny > 0 ? .-multiply(Z₀, _onDeviceOf(Z₀,
                                                           reshape(c₀, :, 1))) :
                                  nothing, CV, Z₀)
        end
        if root === nothing                   # no convergence: Lanczos
            fallback = definiteCheck(q; method = PreconditionedLanczos(
                T; tolerance = method.tolerance,
                smallPivot = method.smallPivot),
                warmStart = best === nothing ? nothing : best, rng, workspace)
            return EigenResult(fallback.λ, fallback.w, fallback.residual,
                               fallback.status,
                               iterations + fallback.iterations,
                               products + fallback.products, nothing,
                               max(fallback.factorizationError,
                                   _davidsonError(systems, Qsystems,
                                                  deflation, packageError)),
                               nothing, fallback.bracket, (;),
                               fallback.reformations)
        end
        θ, c, y, CVr, Zr = root
        # The completed Ritz vector and its product, from the stored products
        # (A u_x) and one product without the rule terms (A u_y).
        u, Au = _completedVector(q, side, V, AV, c, y)
        ρ = _rayleighQuotient(u, Au)
        r = Au .- ρ .* u
        best = u
        # The rule rows the directions come from: the residual's, or those of
        # the verification pair's.
        rx = nothing
        verifying = false
        if norm(r) <= target
            verified = true
            if Qy !== nothing && _ruleWeight(u, side) <= method.ownWeight
                verifying = true
                # The package's own vector: an eigenvector of A whatever V
                # holds, so its residual says nothing of the rule side, which
                # is verified through the deflated problem before it is
                # accepted (developer notes §11).
                if deflation === nothing
                    deflation = _packageBottom(Qy, Qsystems, method,
                                               scale, workspace,
                                               packageError)
                    iterations -= 1          # the same step again, deflated
                    continue
                end
                ruleMargin, rx, ruleVector = _verificationPair(
                    q, side, V, AV, H, CV, CVr, Zr, θ, deflation)
                verificationSteps += 1
                resolvedSteps = norm(rx) <= method.marginResolution *
                                            ruleMargin ? resolvedSteps + 1 : 0
                verified = norm(rx) <= target ||
                           resolvedSteps >= resolvedNeeded
            end
            if verified
                # Confirmed with a fresh product, which the reported λ uses.
                Au = applyA(q, u)
                products += 1
                norm(Au .- _rayleighQuotient(u, Au) .* u) <= target &&
                    (status = :converged; break)
                r = Au .- _rayleighQuotient(u, Au) .* u
                rx = nothing
            end
        end
        verifying || (resolvedSteps = 0)
        rx === nothing && (rx = _denseRows(r, side.rules))
        directions = _davidsonDirections(method, q, systems, side, Qsystems,
                                         Qy, rx, θ, own, workspace;
                                         deflation)
        # Under the complex span a direction adds two real dimensions, its
        # multiple by i with it, and a kept vector's complex span at a
        # restart, which keeps fewer vectors where those and the expansion
        # would overflow the basis.
        width = V isa _ComplexSpan ? 2 : 1
        if _searchDimension(V) + width * size(directions, 2) > method.basisSize
            # Deflated, the restart keeps the Ritz vector through the
            # border (CVᴴQ₁, Λ) of the projected problem.
            border = deflation === nothing ? nothing :
                     (_onHost(multiply(CV', deflation[1])), deflation[2])
            # Under the complex span each kept vector brings its multiple by
            # i: at most `room` of them, so that the expansion fits (at
            # least one).
            room = width == 1 ? typemax(Int) :
                   max((method.basisSize - 2 * size(directions, 2)) ÷ 2, 1)
            V, AV = _davidsonRestart(V, AV, H, CVr, Zr, θ,
                                     min(method.restartSize, room);
                                     border, room)
        end
        V, AV, formed = _expanded(q, side, V, AV, directions)
        if formed == 0
            status = :stagnated
            break
        end
        products += formed
    end
    Aw = applyA(q, best)
    λ = _rayleighQuotient(best, Aw)
    residual = normA > 0 ? Float64(norm(Aw .- λ .* best) / normA) : 0.0
    status === :stagnated && residual <= method.tolerance &&
        (status = :converged)
    details = verificationSteps == 0 ? NamedTuple() :
              (; verificationSteps, ruleMargin, ruleVector = vec(ruleVector))
    return EigenResult(λ, vec(best), residual, status, iterations,
                       products + 1, nothing,
                       _davidsonError(systems, Qsystems, deflation,
                                      packageError), nothing,
                       (RealT(-Inf), λ), details)
end

# =============================================================================
# Helpers
# =============================================================================

# The rule side and the package side of q: their rows in the flat x (index
# sets on the device), their sizes, and each rule block's rows within the
# rule side.
function _ruleSide(q::Quadratic, base::_RuleBase)::NamedTuple
    # One gather: reduce(vcat, ·) over a vector of ranges allocates once,
    # where over a generator it concatenates pairwise, quadratic in the
    # number of pieces.
    ruleRows = reduce(vcat, base.rows)
    packageRows = setdiff(1:q.n, ruleRows)
    like = _prototype(q)
    positions = UnitRange{Int}[]
    start = 0
    for rows in base.rows
        push!(positions, start+1:start+length(rows))
        start += length(rows)
    end
    return (rules = _indexSet(like, ruleRows),
            package = _indexSet(like, packageRows), nx = length(ruleRows),
            ny = length(packageRows), positions)
end

# The package side of q as a quadratic of its own: its blocks' diagonal and
# couplings, and each factor group's rows on them (support and rows
# restricted; offsets and cores unchanged). Its A is Q.
function _packageQuadratic(q::Quadratic{T})::Quadratic where {T}
    structure = q.ruleStructure
    packageBlocks = findall(==(0), structure.ruleOf)
    newIndex = zeros(Int, blockCount(q.layout))
    newIndex[packageBlocks] .= eachindex(packageBlocks)
    rows = _indexSet(_prototype(q), _globalRows(q.layout, packageBlocks))
    D = q.D === nothing ? nothing : q.D.diag[rows]
    couplings = [(x = q.couplings[c];
                  PointwiseCoupling(newIndex[x.k], newIndex[x.l], x.rows,
                                    x.cols, x.ξ))
                 for c in structure.packageCouplings]
    groups = LowRank[]
    for group in something(q.lowRank, ())
        kept = filter(k -> structure.ruleOf[k] == 0, group.support)
        isempty(kept) && continue
        start, _ = _stackingStarts(q.layout.sizes, group.support)
        local₀ = reduce(vcat, [start[k]+1:start[k]+q.layout.sizes[k]
                               for k in kept])
        U = group.U[_indexSet(group.U, local₀), :]
        push!(groups, _groupLike(T, group, U, group.β, group.C,
                                 newIndex[kept]))
    end
    return Quadratic{T}(length(_globalRows(q.layout, packageBlocks));
                        D, lowRank = isempty(groups) ? nothing : groups,
                        couplings = isempty(couplings) ? nothing : couplings,
                        blockSizes = q.layout.sizes[packageBlocks],
                        completeSquares = false)
end

# The start: the warm start's rule rows, filled up with random vectors to the
# block size, orthonormal (nx × b).
function _davidsonStart(q::Quadratic{T}, side, blockSize, warmStart,
                        rng)::AbstractMatrix where {T}
    proto = _prototype(q)
    target = min(blockSize, side.nx)
    X = warmStart === nothing ? _zerosLike(proto, T, side.nx, 0) :
        _orthonormalize(_copyAs(T, _denseRows(_asMatrix(warmStart),
                                              side.rules)))
    # The rules' witnesses, each on its block's rows of the rule side.
    for (r, term) in enumerate(q.rules)
        size(X, 2) >= target && break
        W = ruleWitnesses(term.rule, term.ϑ, target - size(X, 2))
        (W === nothing || size(W, 2) == 0) && continue
        embedded = _zerosLike(proto, T, side.nx, size(W, 2))
        _rowView(embedded, side.positions[r]) .= W
        X = hcat(X, _orthonormalize(_projectOut(embedded, X)))
    end
    size(X, 2) > target && (X = X[:, 1:target])
    return _randomFill(X, rng, proto, T, side.nx, target)
end

# A·embed(V) for a rule-side block V: the full products (one rule product
# per column), whose rule rows are A_xx V and package rows CᴴV.
function _embeddedProducts(q::Quadratic{T}, side,
                           V::AbstractMatrix)::AbstractMatrix where {T}
    X = fill!(similar(V, T, q.n, size(V, 2)), 0)
    _rowView(X, side.rules) .= V
    return applyA(q, X)
end

# out = (A − the rule terms)·V: the products without any rule term's R(ϑ)
# (the couplings on rule ports stay), for the coupling blocks C and Cᴴ. A V
# zero on the rule side (`ruleRows = false`) or on the package side
# (`packageRows = false`) spares the port products that would form zeros
# (`_applyPortCouplings!`).
function _productWithoutRules!(out::AbstractVecOrMat, q::Quadratic,
                               V::AbstractVecOrMat; ruleRows::Bool = true,
                               packageRows::Bool = true)::AbstractVecOrMat
    _applyStored!(out, q, V)
    _applyPortCouplings!(out, q, V, true; forward = ruleRows,
                         adjoint = packageRows)
    return out
end

# The smallest root θ of g(σ) = λ_min(H − σI − CVᴴ(Q − σ)⁻¹CV), the
# Rayleigh–Ritz value of A over V ⊕ ℂ^{n_y}, as (θ, c, Z) with c the unit
# eigenvector at θ and Z = (Q − θ)⁻¹CV; without a package side, λ_min(H).
# Newton converges monotonically from the right of the root while left of
# the package's pole (g concave and decreasing there); elsewhere the root is
# bracketed by the exact count of the projected matrix
# P = [H CVᴴ; CV Q], which by Haynsworth is #{λ(Q) < σ} + i₋(VᴴT(σ)V) at any
# σ off Q's spectrum, on either side of the pole: Newton from the left
# overshoots and is taken only inside the bracket, and bisection on the count
# does the rest (where θ lies within the package's resolution of λ_min(Q),
# with graded multipliers, the start below the pole can lie left of θ). A
# root is accepted only where g vanishes to the method's tolerance: at the
# pole itself (a bottom eigenvector of A that is the package's own, barely
# coupled to V) the count changes with Q's, g does not vanish, and the
# completed vector is ill-conditioned, so nothing is returned and the caller
# deflates the package's bottom eigenvector (_deflatedRoot). Starts at σ₀
# (left of the pole), with `upper` ≥ θ; nothing if it does not converge.
function _rayleighFunctionalRoot(H::Matrix, CV::AbstractMatrix, Qsystems, Qy,
                                 σ₀::Real, upper::Real,
                                 method::TwoPathDavidson, scale::Real,
                                 workspace::Workspace)::Union{Nothing, Tuple}
    RealT = real(eltype(H))
    if Qsystems === nothing
        values, vectors = hermitianEigen(H)
        return RealT(values[1]), vectors[:, 1], CV
    end
    work = _subWorkspace(workspace, :rayleighFunctional)
    vanishes(g) = abs(g) <= method.tolerance * scale
    lo, hi = RealT(-Inf), RealT(upper)
    σ = RealT(σ₀)
    left = nothing             # the last point left of the root and the pole
    for step in 1:method.newtonSteps
        countQ, Z = _packageSolve(Qsystems, Qy, CV, σ, work)
        # σ on Q's spectrum, to rounding, or to its count's certificate
        # (developer notes §6, "Certified counts").
        (Z === nothing || !_isCertain(countQ)) && return nothing
        M = H - σ * I - _onHost(multiply(CV', Z))
        values, vectors = hermitianEigen(hermitianPart(M))
        countP = countQ.value + count(<(0), values)
        countP == 0 ? (lo = max(lo, σ)) : (hi = min(hi, σ))
        if countQ.value == 0
            g, c = RealT(values[1]), vectors[:, 1]
            σnext, _ = _newtonStep(σ, g, Z, c)
            _newtonResolved(method, σ, σnext, scale) &&
                return vanishes(g) ? (σ, c, Z) : nothing
            countP == 0 && (left = (σ, c, Z, g))
            if lo < σnext < hi
                σ = σnext
                continue
            end
        end
        if hi - lo <= method.newtonTolerance * max(abs(hi), scale)
            (left === nothing || !vanishes(left[4])) && return nothing
            return left[1], left[2], left[3]
        end
        σ = isfinite(lo) ? (lo + hi) / 2 : hi - max(abs(hi), RealT(scale))
    end
    return nothing
end

# The root with the package's bottom cluster deflated (`_packageBottom`:
# Q₁ = [q₁ … q_r] with its eigenvalues Λ, ascending; r = 1 but for a
# cluster), for when the root sits at the package's pole: the projected
# problem keeps Q₁α explicit,
#
#     T̃(σ) = [H − σ − (P⊥CV)ᴴZ⊥   CVᴴQ₁; Q₁ᴴCV   Λ − σ],
#     Z⊥ = P⊥(Q − σ)⁻¹P⊥CV,
#
# whose pole lies at λ_{r+1}(Q). The solves are with Q̃ = Q + τQ₁Q₁ᴴ
# (τ > 0), which acts on Q₁⊥ as Q does and is nonsingular up to λ_{r+1}(Q),
# by the package's own direct method; its count, zero below λ_{r+1}(Q),
# guards each step. θ ≤ λ₁, so Newton from min(upper, λ₁) starts right of
# the root and left of the pole, and converges monotonically
# (g̃′ = −1 − ‖Z⊥c‖²). A step to the right finds σ left of the root, where
# only rounding puts it (the last root, `upper`, can lie a rounding left of
# the root after a restart, which keeps the Ritz vector), and σ is then
# taken as at convergence: where g̃ vanishes to the tolerance. Returns
# (θ, c, y = Q₁α − Z⊥c, P⊥CV, Z⊥), or nothing.
function _deflatedRoot(H::Matrix, CV::AbstractMatrix, deflation, Qsystems,
                       Qy, upper::Real, method::TwoPathDavidson, scale::Real,
                       workspace::Workspace)::Union{Nothing, Tuple}
    RealT = real(eltype(H))
    Q₁, Λ, Qd, Qdsystems = deflation
    k = size(H, 1)
    b = _onHost(multiply(CV', Q₁))                       # CVᴴQ₁, k × r
    PCV = CV .- multiply(Q₁, _onDeviceOf(CV, Matrix(b')))
    work = _subWorkspace(workspace, :deflatedRoot)
    σ = min(RealT(upper), RealT(first(Λ)))
    for step in 1:method.deflatedNewtonSteps
        # Singular: λ_{r+1}(Q) is at σ (a cluster wider than the block).
        count, Z = _packageSolve(Qdsystems, Qd, PCV, σ, work;
                                 belowOnly = true)
        (_noneBelow(count) && Z !== nothing) || return nothing
        Z .-= multiply(Q₁, multiply(Q₁', Z))           # P⊥
        M = _borderedProjection(H - σ * I - _onHost(multiply(PCV', Z)), b, Λ,
                                σ)
        values, vectors = hermitianEigen(hermitianPart(M))
        g, c, α = RealT(values[1]), vectors[1:k, 1], vectors[k+1:end, 1]
        σnext, Zc = _newtonStep(σ, g, Z, c)
        isfinite(σnext) || return nothing
        # Converged, or left of the root (a step to the right).
        if _newtonResolved(method, σ, σnext, scale) || σnext >= σ
            abs(g) <= method.tolerance * scale || return nothing
            return σ, c, _clusterCombination(Q₁, α) .- Zc, PCV, Z
        end
        σ = σnext
    end
    return nothing
end

# The deflated problem's projected matrix [S b; bᴴ Λ − σ]: S the projected
# T(σ) off the cluster, b = CVᴴQ₁, Λ the cluster's eigenvalues.
_borderedProjection(S::Matrix, b::Matrix, Λ::AbstractVector,
                    σ::Real)::Matrix =
    [S b; Matrix(b') Diagonal(Λ .- σ)]

# Q₁α for the cluster's coefficients α (on the host): the broadcast α₁q₁ for
# one vector, a product for a block.
_clusterCombination(Q₁::AbstractMatrix, α::AbstractVector)::AbstractMatrix =
    size(Q₁, 2) == 1 ? only(α) .* Q₁ :
                       multiply(Q₁, _onDeviceOf(Q₁, reshape(α, :, 1)))

# The package's solve at the shift σ, from its shifted systems `systems`
# (of the package quadratic Qy): the count of its eigenvalues below σ and
# Z = (Q − σ)⁻¹B by its direct method, or nothing where Q − σ is singular
# there (σ on Q's spectrum, to rounding). The count is certified where it
# can be (`_inertiaCount`). With `belowOnly` the solve is made only when the
# count is certainly zero (σ below λ_min(Q)), where the callers need it.
function _packageSolve(systems::_ShiftedSystems, Qy::Quadratic,
                       B::AbstractMatrix, σ::Real, workspace::Workspace;
                       belowOnly::Bool = false)::Tuple
    factor, compressed, σᵦ = _shifted(systems, σ, workspace)
    system = _solvingSystem(systems, factor, compressed, σᵦ, σ)
    count = _inertiaCount(compressed, system)
    (belowOnly && !_noneBelow(count)) && return count, nothing
    Z = similar(B, _shiftedEltype(factor, compressed, B))
    try
        _shiftedSolve!(Z, factor, compressed, system, Qy, B, false, workspace)
    catch err
        err isa SingularException || rethrow()
        return count, nothing
    end
    return count, Z
end

# The Newton step of the root from σ, at which g(σ) = λ_min of the projected
# T(σ) has the unit eigenvector c and Z = (Q − σ)⁻¹CV: σ + g/(1 + ‖Zc‖²),
# since g′(σ) = −‖ũ‖² for the completed vector ũ = (c, −Zc); returned with
# Zc.
function _newtonStep(σ::RealT, g::RealT, Z::AbstractMatrix,
                     c::AbstractVector)::Tuple where {RealT<:Real}
    Zc = multiply(Z, _onDeviceOf(Z, reshape(c, :, 1)))
    return σ + g / (1 + RealT(norm(Zc))^2), Zc
end

# Whether Newton's step from σ to σnext lies within the root's resolution,
# `newtonTolerance` relative to max(|σ|, the scale of A's diagonal).
_newtonResolved(method::TwoPathDavidson, σ::Real, σnext::Real,
                scale::Real)::Bool =
    abs(σnext - σ) <= method.newtonTolerance * max(abs(σ), scale)

# The package's bottom cluster (Q₁ = [q₁ … q_r], n_y × r with orthonormal
# columns, and Λ its eigenvalues, ascending), by its direct method, with the
# deflated package Q̃ = Q + τQ₁Q₁ᴴ (τ = the scale, as a factor group across
# the package's blocks) and its shifted systems. One vector, q₁ and λ₁ from
# the package's DirectEigen, unless a count finds the package's lowest
# eigenvalues clustered (`_clusterSize`), whose other members then come one
# at a time (`_packageCluster`).
function _packageBottom(Qy::Quadratic{T}, Qsystems::_ShiftedSystems,
                        method::TwoPathDavidson, scale::Real,
                        workspace::Workspace,
                        packageError::Base.RefValue{Float64})::Tuple where {T}
    RealT = real(T)
    check = _packageEigen(Qy, method,
                          _subWorkspace(workspace, :davidsonPackageBottom))
    packageError[] = max(packageError[], check.factorizationError)
    q₁ = reshape(check.w, :, 1)
    q₁ = q₁ ./ norm(q₁)
    λ₁ = RealT(check.λ)
    τ = max(RealT(scale), one(RealT))
    r = _clusterSize(Qsystems, λ₁, τ, method, scale, workspace,
                     packageError)
    Q₁, Λ = r == 1 ? (q₁, [λ₁]) :
            _packageCluster(Qy, q₁, r, τ, method, workspace, packageError)
    Qd = _deflatedPackage(Qy, Q₁, τ)
    Qdsystems = _ShiftedSystems(Qd, method,
                                _subWorkspace(workspace, :davidsonDeflated))
    return Q₁, Λ, Qd, Qdsystems
end

# The package's bottom eigenpair by its direct method (DirectEigen with the
# method's options for the package).
(_packageEigen(Qy::Quadratic{T}, method::TwoPathDavidson,
               workspace::Workspace)::EigenResult) where {T} =
    definiteCheck(Qy; method = DirectEigen(
        T; smallDiagonal = method.smallDiagonal,
        smallPivot = method.smallPivot,
        coreTolerance = method.coreTolerance, pointwise = method.pointwise),
        workspace)

# Q + τQ₁Q₁ᴴ (τ > 0): the package with the cluster Q₁ deflated, which acts
# on Q₁⊥ as Q does and moves Q₁'s eigenvalues up by τ.
function _deflatedPackage(Qy::Quadratic{T}, Q₁::AbstractMatrix,
                          τ::Real)::Quadratic where {T}
    r = size(Q₁, 2)
    shifted = Quadratic{T}(Qy.n; blockSizes = Qy.layout.sizes,
                           lowRank = LowRank{T}(Q₁, _zerosLike(Q₁, T, r),
                                                _onDeviceOf(Q₁, Matrix{T}(
                                                    T(τ) * I, r, r))))
    return weightedSum([1, 1], [Qy, shifted])
end

# The size r of the package's bottom cluster: the count of its eigenvalues
# below λ₁ + window, the window poleMargin·max(|λ₁|, scale) (the distance
# the method keeps from a pole elsewhere) and below τ/2 (so that the
# deflation's shift moves each member past the others). 1 where the count
# finds more than a restarted basis holds beside its expansions
# (basisSize − restartSize − 1). The count runs in systems of its own, and
# its factorization joins the certificate where a cluster is deflated; where
# it is not certified (developer notes §6, "Certified counts"), its value,
# the extended precision's, sizes the cluster, which the deflated root's own
# counts then guard.
function _clusterSize(Qsystems::_ShiftedSystems, λ₁::RealT, τ::RealT,
                      method::TwoPathDavidson, scale::Real,
                      workspace::Workspace,
                      packageError::Base.RefValue{Float64})::Int where {RealT}
    window = min(RealT(method.poleMargin) * max(abs(λ₁), RealT(scale)),
                 τ / 2)
    systems = _ShiftedSystems(Qsystems, method,
                              _subWorkspace(workspace, :davidsonCluster))
    r = _countBelow(systems, λ₁ + window).value
    2 <= r <= method.basisSize - method.restartSize - 1 || return 1
    packageError[] = max(packageError[], systems.factorizationError[])
    return r
end

# The cluster's other members, q_j (j = 2, …, r) the bottom eigenvector of
# the package with q₁, …, q_{j−1} deflated, by its direct method; then
# Rayleigh–Ritz on Q over them, so that Q₁ has orthonormal columns and
# Q₁ᴴQQ₁ = Λ (diagonal) to rounding. Returns (Q₁, Λ).
function _packageCluster(Qy::Quadratic{T}, q₁::AbstractMatrix, r::Integer,
                         τ::Real, method::TwoPathDavidson,
                         workspace::Workspace,
                         packageError::Base.RefValue{Float64}
                         )::Tuple where {T}
    Q₁ = q₁
    for j in 2:r
        check = _packageEigen(_deflatedPackage(Qy, Q₁, τ), method,
                              _subWorkspace(workspace, :davidsonCluster))
        packageError[] = max(packageError[], check.factorizationError)
        Q₁ = hcat(Q₁, reshape(check.w, :, 1))
    end
    Q₁ = _orthonormalize(Q₁)
    H = _onHost(multiply(Q₁', applyA(Qy, Q₁)))
    Λ, X = hermitianEigen(hermitianPart(H))
    return multiply(Q₁, _onDeviceOf(Q₁, X)), real(T).(Λ)
end

# A start for Newton below λ_min(Q): the lower end of the package's
# bisection bracket (count 0 there; by its direct method to the relative
# `packageTolerance`, never below DirectEigen's default 4ε of the problem's
# type), moved down by the bracket's width and `poleMargin` of the scale,
# since the lower end can lie within rounding of λ_min(Q), where Q − σ is
# singular to working precision and the solves with it are noise. Not a
# certificate of anything reported.
function _packageLowerBound(Qy::Quadratic{T}, method::TwoPathDavidson,
                            scale::Real, workspace::Workspace,
                            packageError::Base.RefValue{Float64}
                            )::real(T) where {T}
    RealT = real(T)
    check = definiteCheck(Qy; method = DirectEigen(
        T; tolerance = max(method.packageTolerance, 4 * eps(RealT)),
        smallDiagonal = method.smallDiagonal,
        smallPivot = method.smallPivot,
        coreTolerance = method.coreTolerance, pointwise = method.pointwise),
        workspace = _subWorkspace(workspace, :davidsonPackageBound))
    packageError[] = max(packageError[], check.factorizationError)
    lo, hi = RealT.(check.bracket)
    return lo - max(hi - lo,
                    RealT(method.poleMargin) * max(abs(lo), RealT(scale)))
end

# The completed Ritz vector ũ = (V c, y), unit, and its product
# A ũ = AV c + (A without rules)·(0, y), with y the package part (−Z c, or
# Q₁α − Z⊥c deflated; nothing without a package side). With `unit = false`
# the vector is left as it is formed.
function _completedVector(q::Quadratic, side, V, AV, c, y;
                          unit::Bool = true)::Tuple
    u, Au = _combination(q, side, V, AV, c)
    if side.ny > 0
        uy = fill!(similar(u), 0)
        _rowView(uy, side.package) .= y
        u .+= uy
        Au .+= _productWithoutRules!(similar(u), q, uy; ruleRows = false)
    end
    unit || return u, Au
    ν = norm(u)
    return u ./ ν, Au ./ ν
end

# The combination V c of the basis, embedded (n × 1), and its product AV c.
function _combination(q::Quadratic{T}, side, V::AbstractMatrix,
                      AV::AbstractMatrix, c)::Tuple where {T}
    coefficients = _onDeviceOf(V, reshape(c, :, 1))
    u = fill!(similar(AV, promote_type(T, eltype(c)), q.n, 1), 0)
    _rowView(u, side.rules) .= multiply(V, coefficients)
    return u, multiply(AV, coefficients)
end

# The weight ‖u_x‖² of a unit vector's rule rows.
_ruleWeight(u::AbstractVecOrMat, side)::Real =
    norm(_denseRows(u, side.rules))^2

# The verification of the rule side for a Ritz vector that is the package's
# own, in deflated mode (developer notes §11). With the package's bottom
# cluster Q₁ kept explicit (q₁ alone but for a cluster), A − θ reduces to
# the bordered T̃(θ) of _deflatedRoot over the whole rule side and Q₁, the
# rest of the package eliminated, and by Haynsworth A has an eigenvalue
# below θ exactly where that matrix has a negative one (θ left of the
# deflated pole). Over V its lowest eigenpair is the Ritz vector's, with
# eigenvalue zero; the verification pair (μ₂, (c₂, α₂)) is the next one,
# past those of the cluster's own vectors (`_verificationIndex`), and the
# rule rows of its residual,
#
#     r₂ = (A_xx − θ − μ₂)Vc₂ + C(Q₁α₂ − Z⊥c₂),
#
# from the stored products and one product without the rule terms, are the
# whole residual (the rows along Q₁ vanish, Q₁ being in the projected
# problem). Returns (μ₂, r₂, the pair's completed vector, unit): the rule
# side is verified once ‖r₂‖ meets the tolerance, and r₂ gives the
# directions until then.
function _verificationPair(q::Quadratic, side, V, AV, H::Matrix,
                           CV::AbstractMatrix, PCV::AbstractMatrix,
                           Z::AbstractMatrix, θ::Real, deflation)::Tuple
    Q₁, Λ = deflation[1], deflation[2]
    k = size(H, 1)
    b = _onHost(multiply(CV', Q₁))
    M = _borderedProjection(H - θ * I - _onHost(multiply(PCV', Z)), b, Λ, θ)
    values, vectors = hermitianEigen(hermitianPart(M))
    j = _verificationIndex(vectors, k)
    μ₂, c₂, α₂ = real(values[j]), vectors[1:k, j], vectors[k+1:end, j]
    y₂ = _clusterCombination(Q₁, α₂) .-
         multiply(Z, _onDeviceOf(Z, reshape(c₂, :, 1)))
    ũ, Aũ = _completedVector(q, side, V, AV, c₂, y₂; unit = false)
    r₂ = _denseRows(Aũ, side.rules) .- (θ + μ₂) .* _denseRows(ũ, side.rules)
    return μ₂, r₂, ũ ./ norm(ũ)
end

# The verification pair's index among the eigenvectors of the bordered
# T̃(θ) (columns; the first k rows over V): with one deflated vector the
# second, whose rule rows carry all but the Ritz vector's share; with a
# cluster, the lowest after the first whose rule rows carry more than half
# its weight. The others are mostly the cluster's own vectors, eigenvectors
# of A on the package whatever V holds (their eigenvalues λⱼ − θ ≥ 0), whose
# residual would vanish without verifying anything.
function _verificationIndex(vectors::Matrix, k::Integer)::Int
    size(vectors, 2) == k + 1 && return 2
    for j in 2:size(vectors, 2)
        2 * sum(abs2, view(vectors, 1:k, j)) > 1 && return j
    end
    return 2
end

# The directions of one step from the rule rows r_x of the residual, by the
# paths of the method, block by block of the rule side (nx × at most 2).
# `own` holds the rules' own parameters (`_ownParameters`), for path 2. Each
# path builds its preconditioners once, at θ: path 2's serve the residual and
# then its coupling correction.
function _davidsonDirections(method::TwoPathDavidson, q::Quadratic{T},
                             systems, side, Qsystems, Qy, rx, θ, own,
                             workspace::Workspace;
                             deflation = nothing)::AbstractMatrix where {T}
    directions = similar(rx, T, side.nx, 0)
    if method.paths in (:both, :reduced)
        reduced = _reducedParameters(systems, θ,
                                     _subWorkspace(workspace, :davidsonReduced))
        directions = hcat(directions, _blockwisePreconditioned(
            side, _blockPreconditioners(q, reduced, θ), rx))
    end
    if method.paths in (:both, :blockwise)
        preconditioners = _blockPreconditioners(q, own, θ)
        t = _blockwisePreconditioned(side, preconditioners, rx)
        if method.couplingCorrection && Qsystems !== nothing
            correction = _couplingCorrection(q, side, Qsystems, Qy, t, θ,
                                             workspace; deflation)
            correction === nothing ||
                (t = t .+ _blockwisePreconditioned(side, preconditioners,
                                                   correction))
        end
        directions = hcat(directions, t)
    end
    return directions
end

# Each rule's own parameter with its block's rows of D absorbed: the
# parameters of path 2's preconditioners, whatever the shift.
function _ownParameters(q::Quadratic)::Vector
    return map(q.rules) do term
        ϑ = copy(term.ϑ)
        q.D === nothing || _absorbDiagonal!(
            ϑ, term.rule, q.D.diag[blockRange(
                q.layout, _termBlock(term, "TwoPathDavidson"))])
        ϑ
    end
end

# Each rule's preconditioner at its parameter in `parameters` and the shift
# θ.
_blockPreconditioners(q::Quadratic, parameters, θ)::Vector =
    [rulePreconditioner(term.rule, parameters[r], θ)
     for (r, term) in enumerate(q.rules)]

# M⁻¹X block by block of the rule side, with each rule's preconditioner.
function _blockwisePreconditioned(side, preconditioners,
                                  X::AbstractMatrix)::AbstractMatrix
    out = similar(X)
    for (r, M) in enumerate(preconditioners)
        positions = side.positions[r]
        block = similar(X, length(positions), size(X, 2))
        ldiv!(block, M, copy(view(X, positions, :)))
        view(out, positions, :) .= block
    end
    return out
end

# C(Q − θ)⁻¹Cᴴt for a rule-side block t (the rule rows of the products
# without rule terms around a package solve at θ); nothing when θ is not
# below λ_min(Q).
function _couplingCorrection(q::Quadratic{T}, side, Qsystems, Qy, t, θ,
                             workspace::Workspace; deflation = nothing
                             )::Union{Nothing, AbstractMatrix} where {T}
    X = fill!(similar(t, T, q.n, size(t, 2)), 0)
    _rowView(X, side.rules) .= t
    CHt = _denseRows(_productWithoutRules!(similar(X), q, X;
                                           packageRows = false),
                     side.package)
    # Deflated, the package's part off Q₁: P⊥(Q̃ − θ)⁻¹P⊥ (θ may be λ₁).
    if deflation !== nothing
        Q₁, _, Qy, Qsystems = deflation
        CHt = CHt .- multiply(Q₁, multiply(Q₁', CHt))
    end
    # Nothing where θ is not below the package's spectrum, or on it.
    count, Z = _packageSolve(Qsystems, Qy, CHt, θ,
                             _subWorkspace(workspace, :couplingCorrection);
                             belowOnly = true)
    (_noneBelow(count) && Z !== nothing) || return nothing
    deflation === nothing ||
        (Z .-= multiply(deflation[1], multiply(deflation[1]', Z)))
    Y = fill!(similar(X), 0)
    _rowView(Y, side.package) .= Z
    return copy(_denseRows(_productWithoutRules!(similar(Y), q, Y;
                                                 ruleRows = false),
                           side.rules))
end

# A restart: the restartSize lowest eigenvectors of the projected T(θ),
# H − θI − CVᴴZ, rotate the basis and its products. Deflated (`border` the
# pair (CVᴴQ₁, Λ) for the unprojected CV, with CV and Z then P⊥CV and Z⊥),
# they are the eigenvectors of the bordered T̃(θ) of _deflatedRoot, of order
# k + r, whose lowest is the Ritz vector's (c, α): their first k rows,
# orthonormalized, keep c in the basis, which the eigenvectors of T(θ)
# without its border need not (developer notes §11); with a cluster, r − 1
# more, since as many of the lowest are the cluster's own vectors, with
# nothing on the rule side. At most `room` vectors are kept in all; under
# the complex span, the complex span of the kept vectors
# (`_spanRestarted`).
function _davidsonRestart(V, AV, H, CV, Z, θ, restartSize;
                          border = nothing, room::Int = typemax(Int))::Tuple
    M = H - θ * I - (size(Z, 1) == 0 ? zero(H) : _onHost(multiply(CV', Z)))
    k = size(M, 1)
    if border === nothing
        _, vectors = hermitianEigen(hermitianPart(M))
        keep = vectors[:, 1:min(restartSize, k)]
    else
        b, Λ = border
        M = _borderedProjection(M, b, Λ, θ)
        _, vectors = hermitianEigen(hermitianPart(M))
        keep = _orthonormalize(
            vectors[1:k, 1:min(restartSize + length(Λ) - 1, k, room)])
    end
    V isa _ComplexSpan && return _spanRestarted(V, keep), nothing
    keep = _onDeviceOf(V, keep)
    return multiply(V, keep), multiply(AV, keep)
end

# The projected problem's matrices over the basis: H = Vᴴ(A_xx V), not yet
# symmetrized, and CV = CᴴV, the package rows of the products.
function _projection(V::AbstractMatrix, AV::AbstractMatrix, side)::Tuple
    return _onHost(multiply(V', _denseRows(AV, side.rules))),
           _denseRows(AV, side.package)
end

# The basis expanded by the directions, orthonormalized against it (fewer of
# them where they depend on it, `_orthonormalAgainst`), with their products,
# and the number of products formed (0: nothing new, and the basis as it
# is). The orthonormalization's further passes: none at the default
# tolerances; in Float32 below its resolution one on 54 to 70% of the
# expansions, never two (developer notes §11).
function _expanded(q::Quadratic, side, V::AbstractMatrix, AV::AbstractMatrix,
                   directions::AbstractMatrix)::Tuple
    new = _orthonormalAgainst(V, directions)
    size(new, 2) == 0 && return V, AV, 0
    return hcat(V, new), hcat(AV, _embeddedProducts(q, side, new)),
           size(new, 2)
end

# The real dimension of the search space: the basis's columns, or twice the
# primaries under the complex span.
_searchDimension(V::AbstractMatrix)::Int = size(V, 2)

# -----------------------------------------------------------------------------
# The complex span (developer notes §11, "J without copies")
# -----------------------------------------------------------------------------

# Whether the method's search space takes complex combinations: every rule
# block complex (so that the rule side is complex coordinates, each on two
# interleaved rows, where i is J: (re, im) ↦ (−im, re)) and every rule's own
# parameter proper, where the rule commutes with i. A rule at an improper
# parameter does not, and beside a real rule block i is not defined on the
# whole rule side.
_hasComplexSpan(q::Quadratic)::Bool =
    !isempty(q.rules) &&
    all(term -> term.rule isa _RealifiedRule && _isProper(term.ϑ), q.rules)

# Whether the stored parts commute with i on the rule side (where
# `_hasComplexSpan`), so that the span's copies need no commutator (`Δ` of
# `_ComplexSpan`): A's diagonal equal on the two rows of each coordinate
# there, and every factor group of the realified form there (exactly,
# `_groupCommutes`). Couplings take no part: between rule blocks they are
# refused (`_checkComposable`), and one between a rule block and the
# package reaches only the package rows from embed(x), which are formed for
# iP as for P. An improper diagonal or a real group on a complex rule block
# (developer notes §3) does not commute.
function _commutesWithJ(q::Quadratic, side)::Bool
    if q.D !== nothing
        d = _denseRows(q.D.diag, side.rules)
        all(_rowView(d, 1:2:side.nx) .== _rowView(d, 2:2:side.nx)) ||
            return false
    end
    ruleBlocks = [_termBlock(term, "TwoPathDavidson") for term in q.rules]
    return all(group -> _groupCommutes(q.layout, group, ruleBlocks),
               something(q.lowRank, ()))
end

# Whether a factor group of a realification commutes with i on the rows of
# `blocks`, complex blocks: there U = [U₁ JU₁] (the columns of a complex
# group's U and iU, `_realifiedGroup`) and its core is
# [C₁₁ C₁₂; −C₁₂ C₁₁], so that UCUᵀ commutes with J; exactly.
function _groupCommutes(layout::BlockLayout, group::LowRank,
                        blocks::Vector{Int})::Bool
    inside = filter(in(blocks), group.support)
    isempty(inside) && return true
    U, C = group.U, group.C
    iseven(size(U, 2)) || return false
    r = size(U, 2) ÷ 2
    start, _ = _stackingStarts(layout.sizes, group.support)
    rows = reduce(vcat, [start[k]+1:start[k]+layout.sizes[k] for k in inside])
    Ux = _denseRows(U, _indexSet(U, rows))
    n = size(Ux, 1)
    return all(view(Ux, 1:2:n, r+1:2r) .== .-view(Ux, 2:2:n, 1:r)) &&
           all(view(Ux, 2:2:n, r+1:2r) .== view(Ux, 1:2:n, 1:r)) &&
           all(view(C, r+1:2r, r+1:2r) .== view(C, 1:r, 1:r)) &&
           all(view(C, 1:r, r+1:2r) .== .-view(C, r+1:2r, 1:r))
end

# The span of the start block V (real, on the rule side's rows), and the
# number of products formed: its columns' complex coordinates
# orthonormalized, so that a column within the complex span of those before
# it (a complex rule's witnesses come as pairs v, iv) adds no primary and
# forms no product, with the products of the primaries (`_spanProducts`).
function _spanStart(q::Quadratic, side, V::AbstractMatrix)::Tuple
    P = _orthonormalize(_complexRows(V))
    return _ComplexSpan(P, _spanProducts(q, side, P,
                                         _commutesWithJ(q, side))...),
           size(P, 2)
end

# The span's projected matrices (`_projection`): over its basis [P iP], H
# from M = Pᴴ·AP and, where the stored parts do not commute with i,
# N = Pᴴ·Δ, by ⟨x, y⟩ = Re(xᴴy) on the coordinates,
#
#     H = [Re M   −Im M + Re N;  Im M   Re M + Im N],
#
# the rule rows of A·embed(iP) being i·AP + Δ; and CV = [CP CiP].
function _projection(S::_ComplexSpan, ::Nothing, side)::Tuple
    M = _onHost(multiply(S.P', S.AP))
    H = [real(M) (-imag(M)); imag(M) real(M)]
    if S.Δ !== nothing
        k = size(M, 1)
        N = _onHost(multiply(S.P', S.Δ))
        view(H, 1:k, k+1:2k) .+= real(N)
        view(H, k+1:2k, k+1:2k) .+= imag(N)
    end
    return H, hcat(S.CP, S.CiP)
end

# The span's real dimension, twice its primaries'.
_searchDimension(S::_ComplexSpan)::Int = 2 * size(S.P, 2)

# The combination of the span's basis [P iP] with real coefficients
# c = (c₁, c₂), Pγ for γ = c₁ + ic₂, embedded (n × 1), and its product: on
# the rule rows AP·γ + Δ·c₂ (`_spanRestarted`), on the package rows
# CP·c₁ + CiP·c₂.
function _combination(q::Quadratic{T}, side, S::_ComplexSpan, ::Nothing,
                      c)::Tuple where {T}
    k = size(S.P, 2)
    c₁, c₂ = c[1:k], c[k+1:2k]
    γ = _onDeviceOf(S.P, reshape(complex.(c₁, c₂), :, 1))
    u = fill!(similar(S.CP, T, q.n, 1), 0)
    _rowView(u, side.rules) .= _realifiedRows(multiply(S.P, γ))
    AP = multiply(S.AP, γ)
    S.Δ === nothing ||
        (AP .+= multiply(S.Δ, _onDeviceOf(S.P, reshape(complex.(c₂), :, 1))))
    Au = fill!(similar(u), 0)
    _rowView(Au, side.rules) .= _realifiedRows(AP)
    _rowView(Au, side.package) .=
        multiply(S.CP, _onDeviceOf(S.CP, reshape(c₁, :, 1))) .+
        multiply(S.CiP, _onDeviceOf(S.CP, reshape(c₂, :, 1)))
    return u, Au
end

# The span expanded by the directions (real, on the rule side's rows): their
# complex coordinates orthonormalized against the primaries and each other
# (`_orthonormalAgainst` over ℂ, so that of directions related by i one is
# kept), with the new primaries' products; and the number of products
# formed, one per new primary (0: the span as it is).
function _expanded(q::Quadratic, side, S::_ComplexSpan, ::Nothing,
                   directions::AbstractMatrix)::Tuple
    new = _orthonormalAgainst(S.P, _complexRows(directions))
    size(new, 2) == 0 && return S, nothing, 0
    AP, CP, CiP, Δ = _spanProducts(q, side, new, S.Δ === nothing)
    return _ComplexSpan(hcat(S.P, new), hcat(S.AP, AP), hcat(S.CP, CP),
                        hcat(S.CiP, CiP),
                        S.Δ === nothing ? nothing : hcat(S.Δ, Δ)),
           nothing, size(new, 2)
end

# The span restarted from the coefficients `keep` of the kept vectors over
# its basis [P iP], real (2k × r): the primaries PΓ, Γ an orthonormal basis
# of the complex span of their complex coefficients, those over P plus i
# times those over iP (fewer columns where kept vectors are multiples of
# each other by i), so that the kept vectors and their multiples by i stay;
# their products combined from the stored ones by Γ, with no product. On
# the coordinates S(Pγ) = S(P)γ + Δ·Im γ for a combination γ, S being only
# real-linear, so that A·embed(PΓ) has the rule rows AP·Γ + Δ·Im Γ, its
# commutator is Δ·conj(Γ), and the package rows of the products of PΓ and
# iPΓ are CP·Re Γ + CiP·Im Γ and CiP·Re Γ − CP·Im Γ.
function _spanRestarted(S::_ComplexSpan, keep::AbstractMatrix)::_ComplexSpan
    k = size(S.P, 2)
    Γ = _orthonormalize(complex.(keep[1:k, :], keep[k+1:2k, :]))
    Γc, Γr, Γi = (_onDeviceOf(S.P, Γ), _onDeviceOf(S.CP, real.(Γ)),
                  _onDeviceOf(S.CP, imag.(Γ)))
    AP = multiply(S.AP, Γc)
    S.Δ === nothing ||
        (AP .+= multiply(S.Δ, _onDeviceOf(S.P, complex.(imag.(Γ)))))
    return _ComplexSpan(multiply(S.P, Γc), AP,
                        multiply(S.CP, Γr) .+ multiply(S.CiP, Γi),
                        multiply(S.CiP, Γr) .- multiply(S.CP, Γi),
                        S.Δ === nothing ? nothing :
                                          multiply(S.Δ, conj.(Γc)))
end

# The products of new primaries N (complex, on the rule side's coordinates)
# for the span: AP, the rule rows of A·embed(N) on the coordinates; CP and
# CiP, the package rows of A·embed(N) and A·embed(iN); and Δ, the stored
# parts' commutator with i on N, S(iN) − iS(N) on the rule rows (nothing
# where `commutes`). One rule product per column: every rule block is
# complex, and R̂(ix) = iR̂x at the rule's own parameter, proper, where its
# port couplings' outputs read its ports' values, Lⱼ(ix) = iLⱼx; embed(N)
# is zero on the package rows, so that no coupling's adjoint has an input.
# The stored parts' products are formed for N and iN.
function _spanProducts(q::Quadratic{T}, side, N::AbstractMatrix,
                       commutes::Bool)::Tuple where {T}
    d = size(N, 2)
    E = fill!(similar(N, T, q.n, 2d), 0)
    _rowView(E, side.rules) .= _realifiedRows(hcat(N, im .* N))
    out = _applyStored!(similar(E), q, E)
    Δ = nothing
    if !commutes
        stored = _gather(out, side.rules)
        Δ = _complexRows(view(stored, :, d+1:2d)) .-
            im .* _complexRows(view(stored, :, 1:d))
    end
    outN, outiN = view(out, :, 1:d), view(out, :, d+1:2d)
    EN = E[:, 1:d]
    for (r, term) in enumerate(q.rules)
        rows = blockRange(q.layout, _termBlock(term, "TwoPathDavidson"))
        Y, values = _productAndPortValues(q, r, _ruleRows(EN, rows))
        _rowView(outN, rows) .+= _realifiedRows(Y)
        for (rule, j, couplings) in _portCouplingGroups(q)
            rule == r || continue
            _addCouplingOutputs!(outN, q, couplings,
                                 _realifiedRows(values[j]))
            _addCouplingOutputs!(outiN, q, couplings,
                                 _realifiedRows(im .* values[j]))
        end
    end
    package = _gather(out, side.package)
    return _complexRows(view(_gather(out, side.rules), :, 1:d)),
           package[:, 1:d], package[:, d+1:2d], Δ
end

# Rule term r's product with Xb, its complex block's rows, on the complex
# coordinates at the rule's own parameter, and the values of its ports that
# have couplings (a Dict by port): from one set of port values where the
# package forms the product (`_portProductWith!`), and otherwise the rule's
# own product and a product with each such port.
function _productAndPortValues(q::Quadratic, r::Integer,
                               Xb::AbstractMatrix)::Tuple
    term = q.rules[r]
    rule = term.rule.rule
    ϑ = first(_portParts(term.ϑ))
    X = _complexRows(Xb)
    values = Dict{Int, AbstractMatrix}()
    if _formsPortProduct(term, Xb, eltype(Xb))
        Y = _portProductWith!(similar(X), rule, ϑ, nothing, X,
                              (j, W, Zj) -> (values[j] = Zj; nothing))
        return Y, values
    end
    Y = _applied(applyRule!, similar(X), rule, ϑ, X)
    for (rule₀, j, _) in _portCouplingGroups(q)
        rule₀ == r || continue
        values[j] = _applied(applyPort!, similar(X), rule, j, X)
    end
    return Y, values
end

# out[package] += a Z[pixels] for each of `couplings`, port couplings of one
# rule port whose values are Z (as their pixels index them).
function _addCouplingOutputs!(out::AbstractMatrix, q::Quadratic,
                              couplings::Vector{Int},
                              Z::AbstractMatrix)::AbstractMatrix
    for c in couplings
        (packageSide, pixels), ξ, conjugated = _portEntries(q, c)
        if conjugated                              # a = conj(ξ)
            _rowView(out, packageSide) .+= conj.(ξ) .* _rowView(Z, pixels)
        else                                       # a = ξ
            _rowView(out, packageSide) .+= ξ .* _rowView(Z, pixels)
        end
    end
    return out
end

# The largest backward error of the factorizations the method used: the
# package's (its pointwise part's, in the solves at the Newton shifts).
_davidsonError(systems, Qsystems, deflation,
               packageError::Base.RefValue{Float64})::Float64 =
    max(systems.factorizationError[],
        Qsystems === nothing ? 0.0 : Qsystems.factorizationError[],
        deflation === nothing ? 0.0 : deflation[4].factorizationError[],
        packageError[])
