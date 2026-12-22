# The Lagrangian of a program held to equalities (src/qcqp/; developer notes
# §10, "Equalities"): the objective's equalities are the program's, every
# evaluation slot is solved, checked and certified on S = {x : Fᴴx + φ = 0},
# the wall sources and the barrier model's directions are kept on S's
# directions, and `embed` and `retract` carry them. The reference is the
# program with the equalities eliminated, in BigFloat from the stored parts:
# the slot's dense homogeneous matrix, summed from the objective's and each
# active term's (`denseHomogeneous`) with the slot's multipliers; the
# equalities' dense columns (`denseEqualities`); and an orthonormal basis Z
# of S's directions, on which the dual, its point, fields, energy, gradient
# and Hessian are those of a program without equalities. Helpers (rnd,
# BACKENDS, levelOne, binaryFamily, solved!, sameEqualities, …) come from
# helpers.jl; internal names are reached as Quadratics._name.

using Quadratics: Equalities, isEquality, equalityCount, equalityErrors,
    equalityProjector, ontoEqualities!, EqualityProjector,
    retract, DifferenceFamily, BarrierOptions, setBarrier!, barrierModel,
    updateBarrier!, recombineWallSources!, wallGrams, wallRitz,
    recentreWalls!, refreshWalls!, shrinkWalls!, observeWall!, wallCoverage,
    wallCapacity

# -----------------------------------------------------------------------------
# Instances and the reference on S
# -----------------------------------------------------------------------------

# Level one of subset sum (helpers.jl) with its objective held to `count`
# equalities, random columns with random offsets: the Lagrangian at the
# multipliers λ, on the device of `to`, and the objective on the host.
function heldLevelOne(rng, T, to; n = 7, count = 2,
                      λ = [1.5, 0.3, 0.2, 0.4, 0.1, 0.05], options...)
    s = Float64.(rand(rng, 1:40, n))
    v = floor(sum(s) / 2) + 1
    _, families = levelOne(rng, T, s, v; l = 2.0, u = 5.0)
    objective = Quadratic{T}(n; lowRank = [
        LowRank(T.(s), T(-v)),
        Equalities(rnd(rng, T, n, count), rnd(rng, T, count))])
    L = Lagrangian(to(objective), families; multipliers = λ, options...)
    return L, objective
end

# A lift in miniature: two blocks of n, x and its copy y. Level one is the
# subset-sum objective on x held to one equality there, with the binary
# family; the lift adds, to the objective, the identities yᵢ = xᵢ for
# i ≤ shared (one equality group on both blocks) and y_{n−1} = y_n (one on
# block 2), and the families on y: its binaries, the products (x₁ − 1)yⱼ on
# both blocks, written on y, and the squared differences (yᵢ − xᵢ)² for
# i > shared, soft duplicates beside the identities, on their support.
# Returns the layout's sizes, level one's objective and family, the lifted
# objective and the families the lift adds.
function liftedPair(rng, T; n = 4, shared = 2)
    RealT = real(T)
    sizes = [n, n]
    s = Float64.(rand(rng, 1:9, n))
    v = sum(s) / 2
    unit(k, i) = (u = zeros(T, 2n); u[(k - 1) * n + i] = 1; u)
    basis(i) = T.(1:n .== i)
    weights() = RealT.(0.5 .+ rand(rng, n))
    within = Equalities(rnd(rng, T, n), T(-1 // 2); support = [1])
    lowRank₁ = [LowRank(T.(s), T(-v)), within]
    objective₁ = Quadratic{T}(n; blockSizes = [n], lowRank = lowRank₁)
    family₁ = binaryFamily(T, n; weights = weights(), into = [1])
    identities = [
        Equalities(reduce(hcat, [unit(2, i) .- unit(1, i) for i in 1:shared]);
                   support = [1, 2]),
        Equalities(basis(n - 1) .- basis(n); support = [2])]
    objective₂ = Quadratic{T}(2n; blockSizes = sizes, lowRank = [
        LowRank(T.(s), T(-v); support = [1]), within, identities...])
    pairs = [((1, i), (2, i)) for i in shared+1:n]
    added = [binaryFamily(T, n; weights = weights(), into = [2]),
             ProductFamily(ones(T, n), zeros(T, n), [basis(1); zeros(T, n)],
                           T(-1); label = :equality, blockSizes = sizes,
                           written = [2], weights = weights(),
                           into = [1, 2]),
             DifferenceFamily{T}(sizes, pairs;
                                 weights = RealT.(0.5 .+ rand(rng,
                                                              length(pairs))))]
    return (; sizes, objective₁, family₁, objective₂, added)
end

# The dense homogeneous matrix of a Lagrangian's quadratic at the
# multipliers m, in BigFloat from the stored parts: the objective's, and
# each written representative's and each folded store's on its family's
# blocks, with its multiplier. Returns the matrix and, for each active
# multiplier, its index in the layout with its term's dense matrix on the
# whole layout.
function denseProgram(L, m)
    layout, n = L.objective.layout, L.objective.n
    W = eltype(L.objective) <: Complex ? Complex{BigFloat} : BigFloat
    Q̂ = Matrix{W}(denseHomogeneous(L.objective)[1])
    M = length(L.representatives)
    terms = Tuple{Int, Matrix{W}}[]
    function add!(index, q, f)
        rows = homogeneousRows(layout, L.into[f])
        placed = zeros(W, n + 1, n + 1)
        placed[rows, rows] .= denseHomogeneous(q)[1]
        Q̂ .+= big(m[index]) .* placed
        push!(terms, (index, placed))
    end
    for f in eachindex(L.families)
        for i in 1:L.instances[f]
            j = L.offsets[f] + i
            L.written[j] && add!(j, L.representatives[j], f)
        end
        for i in 1:L.stores[f]
            k = L.storeOffsets[f] + i
            L.folded[k] && add!(M + k, L.compressed[k], f)
        end
    end
    return Q̂, sort(terms; by = first)
end

# The program of a Lagrangian on S at the multipliers m, with the unit wall
# sources Ŵ (n × K) of magnitudes μ, in BigFloat: the slot's quadratic
# summed from the stored parts (`denseProgram`), reduced to S with the
# equalities F̂ (`denseEqualities`) by `programOnS` (helpers.jl), which
# lists what it returns.
referenceOnS(L, m, F̂, Ŵ, μ) = programOnS(denseProgram(L, m)..., F̂, Ŵ, μ)

# The reference on S of a slot as it is: its multipliers and the stored
# sources.
slotReference(L, k) = referenceOnS(L, big.(multipliers(L, k)),
                                   denseEqualities(L.objective),
                                   storedSources(L)...)

# The maximizer on S of a slot's quadratic as it is assembled, in BigFloat
# from its stored parts: the point that its displacement bounds the
# distance from (`certificates`; developer notes §1, "Rounding"). The
# reference above sums the terms exactly instead, and the assembly's
# rounding moves that maximizer by up to κε, which no bound of the slot's
# covers; the two agree to that.
function slotPointOnS(L, k)
    W = eltype(L.objective) <: Complex ? Complex{BigFloat} : BigFloat
    Q̂ = Matrix{W}(denseHomogeneous(quadratic(L, k))[1])
    A, b = -Q̂[2:end, 2:end], Q̂[2:end, 1]
    F̂ = denseEqualities(L.objective)
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    n, count = size(F)
    Z = (qr(F).Q * Matrix{W}(I, n, n))[:, count+1:n]
    restricted = Z' * A * Z
    restricted = (restricted .+ restricted') ./ 2
    x₀ = -F * ((F' * F) \ φ)
    return x₀ .+ Z * (restricted \ (Z' * (b .- A * x₀)))
end

# The reference on S of a slot's quadratic as it is assembled:
# `slotReference` with the assembled quadratic's dense matrix in place of
# the terms' exact sum (the system of `slotPointOnS`), the terms as they
# are. The assembly rounds the sum at ε of its entries, which moves the
# point and the dual by κε: at a wall, where κε is far above ε, what a
# slot's operations are held to is the quadratic they are given.
function assembledReference(L, k)
    W = eltype(L.objective) <: Complex ? Complex{BigFloat} : BigFloat
    Q̂ = Matrix{W}(denseHomogeneous(quadratic(L, k))[1])
    _, terms = denseProgram(L, big.(multipliers(L, k)))
    return programOnS(Q̂, terms, denseEqualities(L.objective),
                      storedSources(L)...)
end

# How conjugate gradients' preconditioner meets the equalities in the
# testsets by products (`heldPreconditioner`): as it is and held to S's
# directions, and projected onto them in the debugging tier.
const HELD_FORMS = DEBUGGING ? (:asIs, :restricted, :projected) :
                               (:asIs, :restricted)

# How far the columns of V are off S's directions: the largest cosine
# |fᴴv|/(‖f‖‖v‖) between an equality's column and a column of V (0 for no
# columns, and for a zero one).
function offDirections(F, V)
    V = big.(Array(V))
    isempty(V) && return 0.0
    lengths = [norm(f) for f in eachcol(F)] .* [norm(v) for v in eachcol(V)]'
    return Float64(maximum(abs.(F' * V) ./ max.(lengths, floatmin(Float64))))
end

# The condition number of the equalities' Gram matrix FᴴF, which the
# projector onto S's directions solves with.
gramCondition(F) = cond(ComplexF64.(F' * F))

# =============================================================================
# A slot on S
# =============================================================================

@testset "a slot on S: the solve, the check and the certificates against \
          the program reduced to S ($(B.name), $T)" for B in BACKENDS,
                                                        T in precisionTypes(B)
    rng = Xoshiro(8200)
    RealT = real(T)
    n = 7
    L, objective = heldLevelOne(rng, T, B.to; n, wallCapacity = 2)
    given = [rnd(rng, T, n) for _ in 1:2]
    magnitudes = [0.3, 0.1]
    for (w, μ) in zip(given, magnitudes)
        addWallSource!(L, B.to(w); μ)
    end
    assemble!(L, 1)
    # The slot's quadratic keeps the objective's equalities, to the bit, on
    # the sum of the terms.
    F̂ = denseEqualities(objective)
    q = quadratic(L, 1)
    @test equalityCount(q) == 2 &&
          sameEqualities(denseEqualities(q), F̂, T; tol = 0)
    m = multipliers(L, 1)
    @test denseHomogeneous(q)[1] ≈ denseProgram(L, m)[1] rtol = tolerance(T)
    # Two references: the sources as stored (S's directions, the magnitudes
    # scaled), whose fields the slot holds, and the sources as given, whose
    # penalized dual it is all the same.
    ref, user = exactly(T) do
        slotReference(L, 1),
        referenceOnS(L, big.(m), F̂,
                     reduce(hcat, [big.(w) ./ norm(big.(w)) for w in given]),
                     big.(magnitudes))
    end
    (; F, φ, condition, scale) = ref
    @test ref.values[1] > 0
    @test within(RealT(user.R), RealT(ref.R);
                 rtol = 1e3 * condition * ε(T))

    stationary, fields = solve!(L, 1)
    x, Ŷ = moments(L, 1)
    @test B.name == "CPU" || (x isa B.array && parent(Ŷ) isa B.array)
    @test stationary.status === :converged && stationary.negativeCount == 0 &&
          fields.status === :converged
    @test relativeError(x, ref.x) <= 1e3 * condition * ε(T)
    @test relativeError(Ŷ, ref.Ŷ) <= 1e3 * condition * ε(T)
    # The user's fields μŵ ↦ μ A_S⁺ŵ are the stored ones' with their
    # magnitudes.
    @test relativeError(scaledFields(L, 1),
                        user.Ŷ .* transpose(big.(magnitudes))) <=
          1e3 * condition * ε(T)
    # The equalities hold at the point and the fields lie on S's
    # directions, at the size of their terms; the solves report it.
    pointTerms = Float64(maximum(abs.(F)' * abs.(ref.x) .+ abs.(φ)))
    @test maximum(abs, F' * big.(Array(x)) .+ φ) <= 100 * ε(T) * pointTerms
    @test stationary.equalityError <= 100 * ε(T) * pointTerms
    fieldTerms = Float64(maximum(abs.(F)' * abs.(ref.Ŷ)))
    @test offDirections(F, Ŷ) <= 100 * ε(T) &&
          fields.equalityError <= 100 * ε(T) * fieldTerms
    @test stationary.residual <= 100 * ε(T) && fields.residual <= 100 * ε(T)
    # The Lagrangian's projector is its objective's: the point is on S and
    # the fields on its directions, so it moves them by rounding.
    projector = equalityProjector(L)
    @test projector isa EqualityProjector
    @test relativeError(ontoEqualities!(copy(x), projector; offsets = true),
                        big.(Array(x))) <= 100 * condition * ε(T)
    @test relativeError(ontoEqualities!(copy(Ŷ), projector),
                        big.(Array(Ŷ))) <= 100 * condition * ε(T)

    # The check is that of A_λ on S's directions.
    check = definiteCheck!(L, 1)
    λ = ref.values[1]
    @test check.status === :converged && definiteness(L, 1) === :verified
    @test within(check.λ, RealT(λ); rtol = 1e3 * condition * ε(T))
    @test check.bracket[1] <= λ * (1 + 1e3 * ε(T)) &&
          λ <= check.bracket[2] * (1 + 1e3 * ε(T)) && check.bracket[1] > 0
    @test offDirections(F, reshape(Array(check.w), :, 1)) <= 100 * ε(T)

    # The certificates: D lies within the correction and the rounding of
    # the raw dual (a point off S by rounding may lie above D by its part of
    # the correction), the certified dual above it, and the bounds hold.
    c = certificates(L, 1)
    D = ref.D
    @test c.certified && c.dual == c.rawDual + c.dualCorrection +
                                   c.dualRounding
    @test c.rawDual - D <= c.dualRounding + c.dualCorrection && D <= c.dual
    @test within(c.rawDual, RealT(D); atol = 1e3 * condition * ε(T) * scale)
    # The correction is the residual's on S's directions: the part of the
    # gradient along F, the equalities' multipliers, is no error.
    @test c.dualCorrection <= 1e3 * condition * ε(T) * scale
    # The displacement bounds the distance from the slot's own maximizer
    # on S, which the assembly's rounding moves from the program's by up
    # to κε.
    xSlot = exactly(() -> slotPointOnS(L, 1), T)
    @test relativeError(xSlot, ref.x) <= 1e3 * condition * ε(T)
    @test norm(big.(Array(x)) - xSlot) <= c.displacement
    μ = big.(wallSources(L)[2])
    @test maximum(k -> μ[k] * norm(big.(Array(Ŷ)[:, k]) - ref.Ŷ[:, k]), 1:2) <=
          c.fieldDisplacement
    @test abs(c.energy - ref.R) <= c.energyError + 1e3 * ε(T) * ref.R
    @test within(c.energy, RealT(user.R); rtol = 1e3 * condition * ε(T))
    layout = length(m)
    g = gradient!(zeros(RealT, layout), L, 1)
    for i in ref.active
        @test abs(g[i] - ref.g[i]) <=
              c.gradientError + 1e3 * ε(T) * (abs(ref.g[i]) + 1)
    end
    # The identity of developer notes §1 holds on S: the fields lie on its
    # directions, where A_λŶ = Ŵ holds.
    terms = abs(c.rawDual) + abs(c.shor) + abs(c.gap) + abs(c.energy)
    @test c.defect <= 1e3 * ε(T) * terms &&
          c.penalizedDual == c.rawDual + c.energy
    @test within(c.gap, dot(m, g); rtol = 1e3 * ε(T), atol = 1e3 * ε(T) * terms)

    # Refined, in twice the working precision with the projector formed
    # there: never looser, and still bounds.
    r = certificates(L, 1; refine = true)
    @test r.refined && r.refinement isa SolveResult && r.rawDual == c.rawDual
    @test r.dualCorrection <= c.dualCorrection &&
          r.displacement <= c.displacement
    @test r.rawDual - D <= r.dualRounding + r.dualCorrection && D <= r.dual
    @test norm(big.(Array(x)) - xSlot) <= r.displacement
    @test abs(r.energy - ref.R) <= r.energyError + 1e3 * ε(T) * ref.R
    # A slot held to equalities takes the wall's span on S (developer
    # notes §6, "The span on S"; refused until 2026-12-20): the elimination
    # is exact for any span, here the slot's own point, whose part on S's
    # directions it is, and the solve, the Hessian and the check with it
    # are those on S. (The battery at the wall is below.)
    span, direct = copy(x), DirectSolve(T)
    walled, walledFields = solve!(L, 1; wall = span, method = direct)
    xw, Ŷw = moments(L, 1)
    @test walled.status === walledFields.status === :converged &&
          walled.negativeCount == 0 &&
          L.evalSlots[1].setup isa Quadratics._WallSetup
    @test relativeError(xw, ref.x) <= 1e3 * condition * ε(T) &&
          relativeError(Ŷw, ref.Ŷ) <= 1e3 * condition * ε(T)
    @test walled.equalityError <= 100 * ε(T) * pointTerms &&
          offDirections(F, Ŷw) <= 100 * ε(T)
    H = hessian!(zeros(RealT, layout, layout), L, 1; wall = span,
                 method = direct)
    HScale = maximum(abs(ref.H[i, j]) for i in ref.active, j in ref.active)
    @test maximum(abs(H[i, j] - ref.H[i, j])
                  for i in ref.active, j in ref.active) <=
          1e3 * condition * ε(T) * HScale
    bracket = definiteCheck!(L, 1; method = DirectEigen(T),
                             wall = span).bracket
    @test bracket[1] <= λ <= bracket[2] && definiteness(L, 1) === :verified
    @test offDirections(F, reshape(Array(wallDirection(L, 1)), :, 1)) <=
          100 * ε(T)
end

DEBUGGING &&
@testset "a slot singular on S: its solve of a caller's columns" begin
    # A = diag(1, 0, 2, 3) held to x₁ = 0: the null direction is one of S's,
    # the slot's solve is :singular, and so is the solve of a caller's
    # columns, whose solution is not finite: the equalities' error of
    # such a solution is Inf, as the direct solve reports it (0 until
    # 2026-12-21).
    objective = Quadratic(4; b = ones(4), D = Diagonal([1.0, 0.0, 2.0, 3.0]),
                          lowRank = Equalities([1.0, 0.0, 0.0, 0.0]))
    L = Lagrangian(objective, [binaryFamily(Float64, 4; weights = zeros(4))];
                   multipliers = [1.0])
    assemble!(L, 1)
    @test solve!(L, 1)[1].status === :singular
    columns = solve!(zeros(4, 1), L, 1, ones(4, 1))
    @test columns.status === :singular && columns.equalityError == Inf &&
          all(isnan, columns.x)
end

DEBUGGING &&
@testset "a slot indefinite off S and definite on it: verified there, and \
          the bound holds ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A diagonal entry of −30 at a coordinate that an equality pins: A_λ has
    # a negative direction, which is none of S's. The same program without
    # the equalities is past the wall.
    rng = Xoshiro(8201)
    RealT = real(T)
    n = 7
    s = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0]
    d = zeros(RealT, n)
    d[2] = -30
    soft = LowRank(T.(s), T(-12.5))
    pin = Equalities(T.(1:n .== 2), T(-1 // 4))
    other = Equalities((F = rnd(rng, T, n); F[2] = 0; F), T(1 // 3))
    held = Quadratic{T}(n; D = d, lowRank = [soft, pin, other])
    plain = Quadratic{T}(n; D = d, lowRank = soft)
    family = binaryFamily(T, n; weights = RealT.(0.5 .+ rand(rng, n)))
    L = Lagrangian(B.to(held), family; multipliers = [1.5])
    P = Lagrangian(B.to(plain), family; multipliers = [1.5])
    c = solved!(L, 1)
    check = definiteCheck!(L, 1)
    solved!(P, 1)
    definiteCheck!(P, 1)
    @test definiteness(P, 1) === :violated
    @test definiteness(L, 1) === :verified && check.λ > 0 &&
          L.evalSlots[1].stationary.negativeCount == 0
    ref = exactly(() -> slotReference(L, 1), T)
    @test ref.values[1] > 0 &&
          minimum(hermitianEigen(JuliaBackend(),
                                 (ref.A .+ ref.A') ./ 2)[1]) < 0
    @test within(check.λ, RealT(ref.values[1]);
                 rtol = 1e3 * ref.condition * ε(T))
    c = certificates(L, 1)
    x, _ = moments(L, 1)
    @test c.certified && ref.D <= c.dual &&
          c.rawDual - ref.D <= c.dualRounding + c.dualCorrection
    @test relativeError(x, ref.x) <= 1e3 * ref.condition * ε(T)
    @test within(Array(x)[2], T(1 // 4); atol = 100 * ε(T))
    # An inertia count certifies the same on S.
    count = definiteCheck!(L, 1; method = InertiaCount(T))
    @test definiteness(L, 1) === :verified && count.negativeCount == 0
end

# =============================================================================
# Derivatives
# =============================================================================

DEBUGGING &&
@testset "derivatives on S: the gradient, the Hessian, its products and \
          its columns' solves ($(B.name), $T)" for B in BACKENDS,
                                                  T in precisionTypes(B)
    rng = Xoshiro(8202)
    RealT = real(T)
    n = 7
    L, objective = heldLevelOne(rng, T, B.to; n, wallCapacity = 2)
    # Two stores active beside the written representatives.
    compress!(L; families = [1, 3])
    m = multipliers(L, 1)
    m[1:6] .= [0.9, 0.2, 0.3, 0.35, 0.12, 0.04]
    setMultipliers!(L, 1, m)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.2)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.1)
    c = solved!(L, 1)
    @test definiteCheck!(L, 1).status === :converged &&
          definiteness(L, 1) === :verified
    ref = exactly(() -> slotReference(L, 1), T)
    (; F, condition, active) = ref
    layout = length(m)
    @test active == findall(activeMultipliers(L)) && length(active) == 8
    g = gradient!(zeros(RealT, layout), L, 1)
    H = hessian!(zeros(RealT, layout, layout), L, 1)
    gScale = maximum(i -> abs(ref.g[i]), active)
    HScale = maximum(abs(ref.H[i, j]) for i in active, j in active)
    @test maximum(i -> abs(g[i] - ref.g[i]), active) <=
          1e3 * condition * ε(T) * max(1, gScale)
    @test maximum(abs(H[i, j] - ref.H[i, j]) for i in active, j in active) <=
          1e3 * condition * ε(T) * HScale
    inactive = setdiff(1:layout, active)
    @test all(iszero, g[inactive]) && all(iszero, H[inactive, :]) &&
          all(iszero, H[:, inactive]) && H == H'
    # Positive semidefinite, as the Hessian of a convex function: its least
    # eigenvalue in Float64 (LAPACK's), which resolves it to Float64's
    # rounding whatever T is (in Double64 it was −1.2·10⁻¹⁶ on an
    # i9-12900K, beyond the Double64 bound that CI's runners had met).
    @test eigmin(Symmetric(Float64.(H[active, active]))) >=
          -1e3 * condition * max(ε(T), eps(Float64)) * HScale
    # Matrix-free.
    for _ in 1:2
        v = randn(rng, layout)
        Hv = hessianTimes!(zeros(RealT, layout), L, 1, v)
        expected = H * ifelse.(activeMultipliers(L), v, 0.0)
        @test maximum(abs, Hv - expected) <=
              1e3 * condition * ε(T) * HScale * norm(v)
    end
    # The columns, and their solves at the slot: on S's directions,
    # A_S⁺ĝ, and H from them.
    K, count = 2, length(active)
    G = hessianColumns!(B.to(zeros(T, n, count * (1 + K))), L, 1)
    @test B.name == "CPU" || G isa B.array
    Ĝ = reduce(hcat, [ref.bodies[i][:, k] for k in 1:1+K for i in active])
    @test relativeError(G, Ĝ) <= 1e3 * condition * ε(T)
    Z = B.to(zeros(T, size(G)))
    solved = solve!(Z, L, 1, G)
    @test solved.status === :converged && solved.residual <= 100 * ε(T)
    @test relativeError(Z, ref.inverse * Ĝ) <= 1e3 * condition * ε(T)
    @test offDirections(F, Z) <= 100 * condition * ε(T) &&
          solved.equalityError <= 100 * condition * ε(T) * norm(Array(Z))
    fromSolves = 2 .* real.(Array(G)' * Array(Z))
    Hsolved = sum(fromSolves[(k*count+1):(k+1)*count,
                             (k*count+1):(k+1)*count] for k in 0:K)
    @test maximum(abs, Hsolved - H[active, active]) <=
          1e3 * condition * ε(T) * HScale
end

DEBUGGING &&
@testset "the reference's formulas for the derivatives on S against \
          central differences of its penalized dual" begin
    # The gradient and the Hessian that `referenceOnS` forms, from the
    # moment and A_S⁺, against differences of D + R in BigFloat: the
    # reference checked by itself.
    rng = Xoshiro(8203)
    n = 6
    L, objective = heldLevelOne(rng, Float64, identity; n, wallCapacity = 2)
    compress!(L; families = [2])
    addWallSource!(L, randn(rng, n); μ = 0.2)
    F̂ = denseEqualities(objective)
    Ŵ, μ = storedSources(L)
    m = big.(multipliers(L, 1))
    ref = referenceOnS(L, m, F̂, Ŵ, μ)
    penalized(mm) = (r = referenceOnS(L, mm, F̂, Ŵ, μ); r.D + r.R)
    h = big(2.0)^-60
    step(i) = (e = zeros(BigFloat, length(m)); e[i] = h; e)
    for i in ref.active
        @test abs((penalized(m .+ step(i)) - penalized(m .- step(i))) / 2h -
                  ref.g[i]) <= 1e-25 * (1 + abs(ref.g[i]))
        for j in ref.active
            j < i && continue
            second = (penalized(m .+ step(i) .+ step(j)) -
                      penalized(m .+ step(i) .- step(j)) -
                      penalized(m .- step(i) .+ step(j)) +
                      penalized(m .- step(i) .- step(j))) / 4h^2
            @test abs(second - ref.H[i, j]) <= 1e-25 * (1 + abs(ref.H[i, j]))
        end
    end
end

# =============================================================================
# With the wall's span
# =============================================================================

# A Lagrangian held to equalities whose slot is at the wall of A_λ on S:
# `wallLagrangian`'s program (test_lagrangian.jl: a diagonal and a factor
# group on each of six blocks of four, binary families on blocks 2 and 5)
# with its objective held to `count` equalities on every block, random
# columns with random offsets, the first family's multiplier −t lowering
# block 2's diagonal until the least eigenvalue of A_λ on S's directions is
# sign·target times the largest (Newton's iteration on the concave
# λ_min(t) of the restriction, in BigFloat). Two wall sources, the first
# with a share of the wall's direction v. Returns the Lagrangian with slot
# 1 assembled, and v, a unit direction of S, on the host.
function heldWallLagrangian(rng, T, to; sign = 1, target = 1e3 * ε(T),
                            count = 2)
    RealT = real(T)
    n, sizes = 24, fill(4, 6)
    groups = [LowRank(rnd(rng, T, 4, 1), [zero(T)],
                      fill(T(1 + 9rand(rng)), 1, 1); support = [k])
              for k in 1:6]
    held = Equalities(rnd(rng, T, n, count), rnd(rng, T, count))
    objective = Quadratic(n; b = rnd(rng, T, n),
                          D = Diagonal(RealT.(1 .+ 9 .* rand(rng, n))),
                          lowRank = [groups; held], blockSizes = sizes)
    t, v = exactly(T) do
        on(k) = Diagonal([i in 4k-3:4k for i in 1:n])
        A₀ = exactSystem(objective)[1] + on(5) / 2
        F = denseEqualities(objective)[2:end, :]
        Z = (qr(F).Q * Matrix{eltype(F)}(I, n, n))[:, count+1:n]
        restricted(t) = (M = Z' * (A₀ - t * on(2)) * Z; (M + M') / 2)
        t = hermitianEigenvalues(JuliaBackend(),
                                 Hermitian(A₀[5:8, 5:8]))[1]
        vector = nothing
        for _ in 1:200
            values, vectors = hermitianEigen(JuliaBackend(), restricted(t))
            vector = Z * vectors[:, 1]
            gap = values[1] - sign * target * values[end]
            abs(gap) <= target * values[end] / 1e8 && break
            t += gap / sum(abs2, vector[5:8])
        end
        t, vector
    end
    # In T's precision: a BigFloat computed at a higher one is rounded by a
    # sum, not by T's constructor.
    v = T.(v) .+ zero(T)
    families = (binaryFamily(T, 4; into = [2]), binaryFamily(T, 4; into = [5]))
    L = Lagrangian(to(objective), families;
                   multipliers = [RealT(-t) + zero(RealT), RealT(1 // 2)],
                   wallCapacity = 2)
    addWallSource!(L, to(v .+ T(3 // 10) .* rnd(rng, T, n)); μ = 0.7)
    addWallSource!(L, to(rnd(rng, T, n)); μ = 0.4)
    assemble!(L, 1)
    return L, v
end

# What slot 1 of a held Lagrangian at the wall gives with the wall's span
# named (`wall`, or nothing), against its assembled quadratic's program
# reduced to S in BigFloat (`assembledReference`), each error relative to
# the exact value: whether the check's bracket holds λ_min of A_λ on S's
# directions; the errors of the point, of the fields and of their energies
# ŵₖᴴŷₖ; of the gradient, of the Hessian on the scale of its diagonal and
# of its product; of the Hessian's columns; and, for the slot's solve of
# those columns as it has them, of the solutions and of their energies
# gⱼᴴzⱼ.
function heldWallSlotErrors(L, T, to, wall; method = DirectSolve(T),
                            check = DirectEigen(T))
    RealT = real(T)
    n, layout = L.objective.n, length(multipliers(L, 1))
    assemble!(L, 1)
    checked = definiteCheck!(L, 1; method = check, wall)
    stationary, fields = solve!(L, 1; method, wall)
    x, Ŷ = moments(L, 1)
    g = gradient!(zeros(RealT, layout), L, 1)
    H = hessian!(zeros(RealT, layout, layout), L, 1; method, wall)
    report = hessianReport(L, 1)
    u = RealT.(1:layout) ./ layout
    Hu = hessianTimes!(zeros(RealT, layout), L, 1, u; method, wall)
    ref = exactly(() -> assembledReference(L, 1), T)
    active, K = ref.active, length(wallSources(L)[2])
    G = hessianColumns!(to(zeros(T, n, length(active) * (1 + K))), L, 1)
    solved = solve!(similar(G), L, 1, G; method, wall)
    exact = exactly(T) do
        energy(X, Z) = real.(vec(sum(conj.(X) .* Z; dims = 1)))
        Ŵ, _ = storedSources(L)
        Gb = big.(Array(G))
        Z = ref.inverse * Gb
        (; energies = energy(Ŵ, ref.Ŷ), found = energy(Ŵ, big.(Array(Ŷ))),
         Z, gz = energy(Gb, Z), gzFound = energy(Gb, big.(Array(solved.x))),
         H = [ref.H[i, j] for i in active, j in active],
         columns = reduce(hcat, [ref.bodies[i][:, k]
                                 for k in 1:1+K for i in active]))
    end
    relative(found, reference) =
        Float64(maximum(abs.(found .- reference) ./ abs.(reference)))
    scale = sqrt.(abs.(diag(exact.H)))
    Hu₀ = exact.H * big.(u[active])
    return (; checked, stationary, fields, solved, report, H, x, Ŷ, ref,
            λmin = ref.values[1], normA = ref.values[end],
            holds = checked.bracket[1] <= ref.values[1] <= checked.bracket[2],
            xError = relativeError(x, ref.x),
            fieldError = relativeError(Ŷ, ref.Ŷ),
            energyError = relative(exact.found, exact.energies),
            gradientError = Float64(maximum(
                abs(g[i] - ref.g[i]) / (abs(ref.g[i]) + 1) for i in active)),
            hessianError = Float64(maximum(
                abs.(big.(H[active, active]) .- exact.H) ./
                (scale .* scale'))),
            productError = Float64(norm(big.(Hu[active]) .- Hu₀) /
                                   norm(Hu₀)),
            columnError = relativeError(G, exact.columns),
            solveError = max(relativeError(solved.x, exact.Z),
                             relative(exact.gzFound, exact.gz)))
end

DEBUGGING &&
@testset "a slot on S at the wall: the solves, the checks, the Hessian \
          and the refined certificates with the span named, against the \
          program reduced to S ($(B.name), $T)" for B in BACKENDS,
                                                    T in precisionTypes(B)
    # A_λ on S's directions at the wall, λ_min = ±10³ε of its norm, and the
    # wall's span named (developer notes §6, "The span on S"): every
    # operation of the slot keeps the precision of its type, where the
    # plain solve on S loses that of the wall's 1/λ_min (the point and the
    # fields to 10⁻⁷ and worse, with a cancellation factor of 10¹⁰ in the
    # Hessian). The spans: the wall's direction on S; that turned by 10⁻⁶
    # and by a tenth of a radian toward directions that are none of S's,
    # which the span drops; with a third of an equality's column added;
    # and the coarse one beside a column that the wall does not need.
    rng = Xoshiro(8205)
    tol = tolerance(T)
    for sign in (1, -1)
        L, v = heldWallLagrangian(rng, T, B.to; sign)
        F = denseEqualities(L.objective)[2:end, :]
        coarse = turned(rng, v, 0.1)
        beside = normalize(rnd(rng, T, length(v)))
        for span in (v, turned(rng, v, 1e-6), coarse,
                     v .+ (T.(F[:, 1]) .+ zero(T)) ./ 3, [coarse beside])
            wall = B.to(span)
            r = heldWallSlotErrors(L, T, B.to, wall)
            # The wall of A_λ on S, on its side.
            @test 0 < sign * r.λmin <= 2e3 * ε(T) * r.normA
            @test r.holds &&
                  definiteness(L, 1) === (sign > 0 ? :verified : :violated)
            @test r.checked.bracket[2] - r.checked.bracket[1] <=
                  10 * ε(T) * r.normA
            @test r.stationary.negativeCount == (sign > 0 ? 0 : 1) &&
                  r.stationary.status === r.fields.status ===
                  (sign > 0 ? :converged : :notConcave)
            @test L.evalSlots[1].setup isa Quadratics._WallSetup
            @test B.name == "CPU" || (r.x isa B.array && r.Ŷ isa B.array)
            @test r.xError <= tol && r.fieldError <= tol &&
                  r.energyError <= tol
            @test r.gradientError <= tol && r.columnError <= tol
            @test r.report.form === :energy && r.report.status === :converged
            @test r.hessianError <= tol * r.report.cancellation
            @test r.H == r.H' && r.productError <= tol * r.report.cancellation
            @test r.solved.status === :converged && r.solved.residual <= tol &&
                  r.solveError <= tol
            # The point on S and the fields on its directions, at the size
            # of their terms, the point's the wall's 1/λ_min.
            pointTerms = Float64(maximum(abs.(F)' * abs.(r.ref.x) .+
                                         abs.(r.ref.φ)))
            @test r.stationary.equalityError <= 100 * ε(T) * pointTerms &&
                  offDirections(F, r.Ŷ) <= 100 * ε(T)
            # The refined certificates take the span for their solve:
            # inside the wall the dual within its bounds, and the
            # displacement a bound on the distance to the slot's own
            # maximizer on S.
            c = certificates(L, 1; refine = true, wall)
            @test c.certified == (sign > 0)
            @test abs(c.energy - r.ref.R) <=
                  c.energyError + tol * abs(r.ref.R)
            sign > 0 || continue
            @test c.refined && r.ref.D <= c.dual &&
                  c.rawDual - r.ref.D <= c.dualRounding + c.dualCorrection
            @test norm(big.(Array(r.x)) - r.ref.x) <= c.displacement
        end
    end
end

# =============================================================================
# Wall sources and the barrier model
# =============================================================================

DEBUGGING &&
@testset "wall sources on S: each kept on its directions, its term kept \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8204)
    RealT = real(T)
    n = 7
    L, objective = heldLevelOne(rng, T, B.to; n, wallCapacity = 4)
    F̂ = denseEqualities(objective)
    F = F̂[2:end, :]
    onDirections(v) = (v = big.(v); v .- F * ((F' * F) \ (F' * v)))
    conditionF = gramCondition(F)
    # A source acts through its part on S's directions: the direction
    # stored is Pw/‖Pw‖ and the magnitude μ‖Pw‖/‖w‖; by default μ = ‖w‖.
    w = [rnd(rng, T, n) for _ in 1:3]
    addWallSource!(L, B.to(w[1]); μ = 0.3)
    addWallSource!(L, B.to(w[2]))
    Ŵ, μ = wallSources(L)
    @test B.name == "CPU" || parent(Ŵ) isa B.array
    for (k, magnitude) in ((1, big(0.3)), (2, norm(big.(w[2]))))
        part = onDirections(w[k])
        @test relativeError(Array(Ŵ)[:, k], part ./ norm(part)) <=
              1e3 * conditionF * ε(T)
        @test within(μ[k], RealT(magnitude * norm(part) / norm(big.(w[k])));
                     rtol = 1e3 * conditionF * ε(T))
    end
    @test offDirections(F, Ŵ) <= 100 * conditionF * ε(T)
    @test within(norm(Array(Ŵ)[:, 1]), 1; rtol = 100 * ε(T))
    # A source on S's directions already is kept to rounding, with its
    # magnitude.
    inside = T.(onDirections(w[3]))
    addWallSource!(L, B.to(inside); μ = 0.25)
    Ŵ, μ = wallSources(L)
    @test relativeError(Array(Ŵ)[:, 3], big.(inside) ./ norm(big.(inside))) <=
          1e3 * conditionF * ε(T)
    @test within(μ[3], RealT(0.25); rtol = 1e3 * conditionF * ε(T))

    # The penalized dual is that of the sources as given.
    c = solved!(L, 1)
    definiteCheck!(L, 1)
    c = certificates(L, 1)
    m = multipliers(L, 1)
    user = exactly(T) do
        given = reduce(hcat, [big.(v) ./ norm(big.(v))
                              for v in (w[1], w[2], inside)])
        referenceOnS(L, big.(m), F̂, given,
                     [big(0.3), norm(big.(w[2])), big(0.25)])
    end
    @test within(c.energy, RealT(user.R);
                 rtol = 1e3 * user.condition * ε(T))
    @test within(c.penalizedDual, RealT(user.D + user.R);
                 atol = 1e3 * user.condition * ε(T) * (user.scale + user.R))
    # The Grams' relation holds on S: ŴᴴŶ = ŶᴴA_λŶ for fields on S's
    # directions, which the Ritz pairs of the fields' span rest on, whose
    # residuals are those of A_λ on S's directions.
    x, Ŷ = moments(L, 1)
    G, _, _ = wallGrams(L, 1)
    Ybig = big.(Array(Ŷ))
    @test G ≈ Ybig' * user.A * Ybig rtol = 1e3 * user.condition * ε(T)
    ritz = wallRitz(L, 1)
    Q = Ybig * big.(ritz.C)
    @test ritz.θ ≈ real.(diag(Q' * user.A * Q)) rtol =
        1e3 * user.condition * ε(T)
    expected = [norm(onDirections(user.A * Q[:, i]) .- ritz.θ[i] .* Q[:, i])
                for i in 1:3]
    @test maximum(abs.(ritz.residuals .- expected)) <=
          1e3 * user.condition * ε(T) * norm(Float64.(abs.(user.A)))

    # A recombination keeps the sources on S's directions, and the energy
    # that of the recombined sources.
    C = rnd(rng, T, 3, 3) + 2I
    recombineWallSources!(L, C)
    @test offDirections(F, wallSources(L)[1]) <= 1e3 * conditionF * ε(T)
    after = certificates(L, 1)
    ref = exactly(() -> slotReference(L, 1), T)
    @test abs(after.energy - ref.R) <=
          after.energyError + 1e3 * ref.condition * ε(T) * ref.R
    @test offDirections(F, moments(L, 1)[2]) <= 1e3 * ref.condition * ε(T)
    # Removal and the magnitudes need nothing of the equalities.
    removeWallSource!(L, 2)
    setWallMagnitudes!(L, [0.2, 0.1])
    @test wallSources(L)[2] == [0.2, 0.1] &&
          offDirections(F, wallSources(L)[1]) <= 1e3 * conditionF * ε(T)

    # A source with no part on S's directions is refused, and nothing is
    # written: here the one equality pins x₂, and the source is e₂.
    pinned = Quadratic{T}(n; D = ones(RealT, n),
                          lowRank = Equalities(T.(1:n .== 2), T(1 // 4)))
    Lp = Lagrangian(B.to(pinned), binaryFamily(T, n); multipliers = [1.0],
                    wallCapacity = 2)
    @test_throws ArgumentError addWallSource!(Lp, B.to(T.(1:n .== 2)))
    @test isempty(wallSources(Lp)[2])
    addWallSource!(Lp, B.to(T.(1:n .<= 2)); μ = 1.0)
    @test Array(wallSources(Lp)[1])[:, 1] == T.(1:n .== 1) &&
          within(wallSources(Lp)[2][1], RealT(1 / sqrt(big(2)));
                 rtol = 10 * ε(T))
end

DEBUGGING &&
@testset "the barrier model on S: the update at a wall, the coverage, the \
          re-centring and the refresh ($(B.name), $T)" for B in BACKENDS,
                                                           T in B.eltypes
    rng = Xoshiro(8205)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 9
    L, objective = heldLevelOne(
        rng, T, B.to; n, λ = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
        evalSlots = 2, wallCapacity = 3)
    F = denseEqualities(objective)[2:end, :]
    conditionF = gramCondition(F)
    for _ in 1:2
        addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.1 + 0.3 * rand(rng))
    end
    solved!(L, 1)
    definiteCheck!(L, 1)
    setBarrier!(L, BarrierOptions(budget = 1e-2, memoryCapacity = 7))
    recentreWalls!(L, 1)
    model = barrierModel(L)
    memory() = model.memory[:, 1:model.columns]
    # The sources, the memory's directions and the fields lie on S's
    # directions, here and after every operation below.
    kept() = offDirections(F, wallSources(L)[1]) <= 100 * conditionF * tol &&
             offDirections(F, memory()) <= 100 * conditionF * tol
    @test kept() && definiteness(L, 1) === :verified
    @test within(certificates(L, 1).energy, 1e-2; rtol = 1e2 * tol)

    # A trial point past the wall on S: the update's eigenpair is that of
    # A_λ on S's directions, and the new source lies there.
    trial = multipliers(L, 1)
    trial[1] = -3
    setMultipliers!(L, 2, trial)
    assemble!(L, 2)
    solve!(L, 2)
    @test definiteness(L, 2) === :violated
    past = exactly(() -> slotReference(L, 2), T)
    update = updateBarrier!(L, 2)
    @test update.wall && !update.covered && update.appended &&
          update.anchor == 1
    @test update.check.λ < 0 &&
          within(update.check.λ, RealT(past.values[1]);
                 rtol = 1e3 * tol * Float64(past.values[end] /
                                            abs(past.values[1])))
    Ŵ = Array(wallSources(L)[1])
    v = Array(wallDirection(L, 2))
    @test size(Ŵ, 2) == 3 && offDirections(F, reshape(v, :, 1)) <= 100 * tol
    @test within(abs(dot(Ŵ[:, 3], v)), 1; rtol = 1e2 * conditionF * tol)
    @test kept() && L.evalSlots[1].stage === :solved &&
          definiteness(L, 1) === :verified
    # Equal shares of the budget, from fields that are the sources' on S.
    G, _, _ = wallGrams(L, 1)
    @test wallSources(L)[2] .^ 2 .* real.(diag(G)) ≈
          fill(RealT(1e-2) / 3, 3) rtol = 1e2 * tol
    c = certificates(L, 1)
    ref = exactly(() -> slotReference(L, 1), T)
    @test within(c.energy, 1e-2; rtol = 1e2 * tol) &&
          abs(c.energy - ref.R) <=
          c.energyError + 1e3 * ref.condition * ε(T) * ref.R
    @test memory() * model.coordinates[1:model.columns, :] ≈ Ŵ atol =
        1e2 * conditionF * tol

    # The coverage of a direction is that of its part on S's directions; a
    # direction with no part there is refused.
    @test wallCoverage(L, B.to(v)) >= 0.75
    off = v .+ T.(F * ((F' * F) \ (F' * big.(rnd(rng, T, n)))))
    @test within(wallCoverage(L, B.to(off)), wallCoverage(L, B.to(v));
                 atol = 1e3 * conditionF * tol)
    @test_throws ArgumentError wallCoverage(L, B.to(T.(F[:, 1])))
    solve!(L, 2)
    again = updateBarrier!(L, 2)
    @test again.wall && again.covered && length(wallSources(L)[2]) == 3

    # The refresh: its new sources are the images' parts on S's directions,
    # of which the Ritz vectors are the fields without a solve.
    refreshed = refreshWalls!(L, 1)
    @test refreshed.sources == 3 && all(>(0), refreshed.ritzAfter) && kept()
    @test offDirections(F, moments(L, 1)[2]) <= 100 * conditionF * tol
    c = certificates(L, 1)
    ref = exactly(() -> slotReference(L, 1), T)
    @test L.evalSlots[1].fields.residual <= 100 * tol
    @test within(c.energy, 1e-2; rtol = 1e2 * tol) &&
          abs(c.energy - ref.R) <=
          c.energyError + 1e3 * ref.condition * ε(T) * ref.R
    x, Ŷ = moments(L, 1)
    @test relativeError(Ŷ, ref.Ŷ) <= 1e3 * ref.condition * ε(T)
    # The schedule's shrink scales the energy with the budget.
    shrinkWalls!(L, 0.5)
    @test within(certificates(L, 1).energy, 0.5e-2; rtol = 1e2 * tol)

    # A direction given off S's directions is observed as its part there.
    L, objective = heldLevelOne(
        rng, T, B.to; n, λ = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
        wallCapacity = 3)
    F = denseEqualities(objective)[2:end, :]
    conditionF = gramCondition(F)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.2)
    solved!(L, 1)
    definiteCheck!(L, 1)
    setBarrier!(L, BarrierOptions(budget = 1e-2, memoryCapacity = 7))
    direction = rnd(rng, T, n)
    observed = observeWall!(L, 1; direction = B.to(direction))
    part = big.(direction) .- F * ((F' * F) \ (F' * big.(direction)))
    model = barrierModel(L)
    @test observed.appended && length(wallSources(L)[2]) == 2
    @test relativeError(Array(wallSources(L)[1])[:, 2], part ./ norm(part)) <=
          1e3 * conditionF * ε(T)
    @test offDirections(F, model.memory[:, 1:model.columns]) <=
          100 * conditionF * tol
    @test_throws ArgumentError observeWall!(L, 1;
                                            direction = B.to(T.(F[:, 2])))
end

# =============================================================================
# Embedding and retraction
# =============================================================================

@testset "a lift: embedding with the identities' objective, the program on \
          S, and the retraction back ($(B.name), $T)" for B in BACKENDS,
                                                         T in B.eltypes
    rng = Xoshiro(8206)
    RealT = real(T)
    n = 4
    lift = liftedPair(rng, T; n)
    (; sizes, objective₁, family₁, objective₂, added) = lift
    L₁ = Lagrangian(B.to(objective₁), family₁; multipliers = [4.0],
                    wallCapacity = 2)
    w = rnd(rng, T, n)
    addWallSource!(L₁, B.to(w); μ = 0.2)
    c₁ = solved!(L₁, 1)
    definiteCheck!(L₁, 1)
    ref₁ = exactly(() -> slotReference(L₁, 1), T)
    c₁ = certificates(L₁, 1)
    @test definiteness(L₁, 1) === :verified && ref₁.D <= c₁.dual &&
          within(c₁.rawDual, RealT(ref₁.D);
                 atol = 1e3 * ref₁.condition * ε(T) * ref₁.scale)

    # The lift: level one's block becomes block 1 of two, the objective the
    # lifted one, held to the identities, and the families of the copy are
    # added. The equalities are the given objective's.
    E = embed(L₁, sizes, [1]; objective = B.to(objective₂), families = added,
              multipliers = [4.0, 0.01, 0.5])
    F̂ = denseEqualities(objective₂)
    F = F̂[2:end, :]
    @test equalityCount(E.objective) == 4 &&
          sameEqualities(denseEqualities(E.objective), F̂, T; tol = 0)
    @test [(group.support, isEquality(group))
           for group in E.objective.lowRank] ==
          [([1], false), ([1], true), ([1, 2], true), ([2], true)]
    # The carried source, padded, acts through its part on the lifted S's
    # directions, which the identities turn towards the copy.
    padded = [big.(Array(wallSources(L₁)[1])[:, 1]); zeros(BigFloat, n)]
    part = padded .- F * ((F' * F) \ (F' * padded))
    Ŵ, μ = wallSources(E)
    @test B.name == "CPU" || parent(Ŵ) isa B.array
    @test relativeError(Array(Ŵ)[:, 1], part ./ norm(part)) <= 1e3 * ε(T)
    @test within(μ[1], RealT(wallSources(L₁)[2][1] * norm(part));
                 rtol = 1e3 * ε(T))
    @test offDirections(F, Ŵ) <= 100 * ε(T)

    # The lifted program on S, against its reduction: the slot's quadratic
    # with the soft differences beside the identities on their support.
    c = solved!(E, 1)
    check = definiteCheck!(E, 1)
    c = certificates(E, 1)
    ref = exactly(() -> slotReference(E, 1), T)
    @test sort([group.support for group in quadratic(E, 1).lowRank
                if isEquality(group)]) == [[1], [1, 2], [2]]
    @test sameEqualities(denseEqualities(quadratic(E, 1)), F̂, T; tol = 0)
    x, Ŷ = moments(E, 1)
    @test definiteness(E, 1) === :verified &&
          within(check.λ, RealT(ref.values[1]);
                 rtol = 1e3 * ref.condition * ε(T))
    @test relativeError(x, ref.x) <= 1e3 * ref.condition * ε(T) &&
          relativeError(Ŷ, ref.Ŷ) <= 1e3 * ref.condition * ε(T)
    @test c.certified && ref.D <= c.dual &&
          c.rawDual - ref.D <= c.dualRounding + c.dualCorrection
    @test within(c.rawDual, RealT(ref.D);
                 atol = 1e3 * ref.condition * ε(T) * ref.scale)
    @test abs(c.energy - ref.R) <=
          c.energyError + 1e3 * ref.condition * ε(T) * ref.R
    # The identities hold at the point: the copy is the original where they
    # say so.
    xh = Array(x)
    @test maximum(abs, xh[n+1:n+2] .- xh[1:2]) <= 100 * ε(T) * norm(xh) &&
          abs(xh[2n-1] - xh[2n]) <= 100 * ε(T) * norm(xh)
    g = gradient!(zeros(RealT, length(multipliers(E, 1))), E, 1)
    for i in ref.active
        @test abs(g[i] - ref.g[i]) <=
              c.gradientError + 1e3 * ε(T) * (abs(ref.g[i]) + 1)
    end
    H = hessian!(zeros(RealT, length(g), length(g)), E, 1)
    HScale = maximum(abs(ref.H[i, j]) for i in ref.active, j in ref.active)
    @test maximum(abs(H[i, j] - ref.H[i, j])
                  for i in ref.active, j in ref.active) <=
          1e3 * ref.condition * ε(T) * HScale

    # Held exactly, the identities bound below what their squares do with
    # any multiplier: the same program with the squares (yᵢ − xᵢ)², i ≤ 2,
    # as a family in the stead of the identities across the blocks.
    squared = Quadratic{T}(2n; blockSizes = sizes, lowRank = [
        objective₂.lowRank[1], objective₂.lowRank[2], objective₂.lowRank[4]])
    squares = DifferenceFamily{T}(sizes, [((1, 1), (2, 1)), ((1, 2), (2, 2))];
                                  weights = ones(RealT, 2))
    for ν in (0.0, 1.0, 100.0)
        S = Lagrangian(B.to(squared), [family₁, added..., squares];
                       multipliers = [4.0, 4.0, 0.01, 0.5, ν])
        solved!(S, 1)
        definiteCheck!(S, 1)
        cS = certificates(S, 1)
        @test definiteness(S, 1) === :verified
        @test c.rawDual <= cS.rawDual + cS.dualCorrection + cS.dualRounding +
                           c.dualCorrection + c.dualRounding
    end

    # The retraction onto level one's block: the families on it, and the
    # objective with the equalities on it alone, the identities dropped
    # with the moments that leave. It is level one's program again.
    R = retract(E, [1])
    @test length(R.families) == 1 && equalityCount(R.objective) == 1 &&
          sameEqualities(denseEqualities(R.objective),
                         denseEqualities(objective₁), T; tol = 0)
    @test denseHomogeneous(R.objective)[1] ==
          denseHomogeneous(objective₁)[1]
    @test multipliers(R, 1) == multipliers(L₁, 1)
    cR = solved!(R, 1)
    definiteCheck!(R, 1)
    cR = certificates(R, 1)
    @test definiteness(R, 1) === :verified &&
          within(cR.rawDual, c₁.rawDual;
                 atol = 1e3 * ref₁.condition * ε(T) * ref₁.scale)
    # Its source is the lifted one's rows on the block kept, on the
    # directions of the equalities kept.
    F₁ = denseEqualities(objective₁)[2:end, :]
    rows = big.(Array(wallSources(E)[1])[1:n, 1])
    kept = rows .- F₁ * ((F₁' * F₁) \ (F₁' * rows))
    @test relativeError(Array(wallSources(R)[1])[:, 1], kept ./ norm(kept)) <=
          1e3 * ε(T)
    @test within(wallSources(R)[2][1], RealT(μ[1] * norm(kept));
                 rtol = 1e3 * ε(T))
    # Held instead, the identities that reach the copy stay, with the copy
    # at zero: another program, whose equalities the sources follow.
    heldObjective = retract(E.objective, [1])
    @test equalityCount(heldObjective) == 3
    Rh = retract(E, [1]; objective = heldObjective)
    Fh = denseEqualities(heldObjective)[2:end, :]
    @test equalityCount(Rh.objective) == 3 &&
          offDirections(Fh, wallSources(Rh)[1]) <= 100 * ε(T)
end

DEBUGGING &&
@testset "embedding and retraction carry the equalities and keep the \
          sources on S ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8207)
    RealT = real(T)
    n = 4
    (; sizes, objective₁, family₁, objective₂, added) = liftedPair(rng, T; n)
    L = Lagrangian(B.to(objective₂), [family₁, added...];
                   multipliers = [4.0, 4.0, 0.01, 0.5], wallCapacity = 2)
    addWallSource!(L, B.to(rnd(rng, T, 2n)); μ = 0.2)
    addWallSource!(L, B.to(rnd(rng, T, 2n)); μ = 0.1)
    F̂ = denseEqualities(objective₂)
    # Into a larger layout, the blocks in another order, with a family on
    # the block that is new: the equalities' rows move with their blocks,
    # and the sources stay on S's directions, to rounding (they are
    # projected again).
    larger, into = [n, 3, n], [3, 1]
    r = RealT.(0.5 .+ rand(rng, 3))
    extra = binaryFamily(T, 3; weights = r, into = [2])
    E = embed(L, larger, into; families = [extra], multipliers = [4.0])
    rows = homogeneousRows(E.objective.layout, into)
    placed = zeros(eltype(F̂), sum(larger) + 1, size(F̂, 2))
    placed[rows, :] .= F̂
    @test sameEqualities(denseEqualities(E.objective), placed, T; tol = 0)
    Ŵ, μ = wallSources(E)
    padded = zeros(BigFloat, sum(larger), 2) .+ zero(eltype(F̂))
    padded[rows[2:end] .- 1, :] .= big.(Array(wallSources(L)[1]))
    @test relativeError(Array(Ŵ), padded) <= 1e3 * ε(T)
    @test μ ≈ wallSources(L)[2] rtol = 1e3 * ε(T)
    @test offDirections(placed[2:end, :], Ŵ) <= 100 * ε(T)
    # The program is the same beside the new block's, whose family adds
    # its own maximum, 4Σᵢrᵢ/4 at its multiplier 4: the dual at the slot's
    # multipliers, and the energy.
    c = solved!(L, 1)
    cE = solved!(E, 1)
    @test within(cE.rawDual, c.rawDual + sum(r);
                 atol = 1e3 * ε(T) * (abs(c.rawDual) + c.dualScale))
    @test within(cE.energy, c.energy; rtol = 1e5 * ε(T))
    # And back: the families, the multipliers and the equalities, bit for
    # bit; the sources to rounding.
    back = retract(E, into)
    @test length(back.families) == 4 && length(E.families) == 5 &&
          multipliers(back, 1) == multipliers(L, 1)
    @test sameEqualities(denseEqualities(back.objective), F̂, T; tol = 0) &&
          denseHomogeneous(back.objective)[1] ==
          denseHomogeneous(L.objective)[1]
    @test relativeError(Array(wallSources(back)[1]),
                        big.(Array(wallSources(L)[1]))) <= 1e3 * ε(T)
    @test wallSources(back)[2] ≈ wallSources(L)[2] rtol = 1e3 * ε(T)
    # A barrier model's options are carried, and its memory adopts the
    # sources on S's directions; a memory holds no more directions than S
    # has, n less the equalities' number.
    @test_throws ArgumentError setBarrier!(
        L, BarrierOptions(budget = 1e-2, memoryCapacity = 5))
    setBarrier!(L, BarrierOptions(budget = 1e-2, memoryCapacity = 4))
    Eb = embed(L, larger, into; families = [extra], multipliers = [4.0])
    model = barrierModel(Eb)
    @test model.columns == 2 &&
          offDirections(placed[2:end, :],
                        model.memory[:, 1:model.columns]) <= 100 * ε(T)
end

# =============================================================================
# By products
# =============================================================================

# With conjugate gradients' preconditioner as it is and held to S's
# directions (`heldPreconditioner`; its battery is test_equalities.jl's):
# every claim below is the solve's own, whatever preconditions it.
@testset "a slot on S by products: conjugate gradients, the split \
          certificate, the certificates and the Hessian \
          ($(B.name), $T, preconditioner :$form)" for B in BACKENDS,
                                                      T in precisionTypes(B),
                                                      form in HELD_FORMS
    rng = Xoshiro(8209)
    RealT = real(T)
    n = 7
    cg = ConjugateGradient(T; heldPreconditioner = form)
    lanczos = SplitLanczos(T)
    tolerance = cg.tolerance
    L, objective = heldLevelOne(rng, T, B.to; n, wallCapacity = 2,
                                solveMethod = cg, eigenMethod = lanczos)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.3)
    addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.1)
    assemble!(L, 1)
    stationary, fields = solve!(L, 1)
    ref = exactly(() -> slotReference(L, 1), T)
    (; F, φ, condition, scale, active) = ref
    @test ref.values[1] > 0
    x, Ŷ = moments(L, 1)
    @test B.name == "CPU" || (x isa B.array && parent(Ŷ) isa B.array)
    @test stationary.status === :converged && fields.status === :converged
    @test relativeError(x, ref.x) <= 1e3 * condition * tolerance &&
          relativeError(Ŷ, ref.Ŷ) <= 1e3 * condition * tolerance
    # The form the preconditioner took, in both solves' details.
    @test all(form === :asIs ? isempty(result.details) :
              result.details.heldPreconditioner === form
              for result in (stationary, fields))
    # On S, as the direct solves leave them.
    pointTerms = Float64(maximum(abs.(F)' * abs.(ref.x) .+ abs.(φ)))
    @test stationary.equalityError <= 100 * ε(T) * pointTerms &&
          maximum(abs, F' * big.(Array(x)) .+ φ) <= 100 * ε(T) * pointTerms
    @test offDirections(F, Ŷ) <= 100 * ε(T)

    # The check: the split certificate of A_λ on S's directions.
    check = definiteCheck!(L, 1)
    λ = ref.values[1]
    normA = normBound(quadratic(L, 1))
    @test check.status === :converged && definiteness(L, 1) === :verified
    @test abs(check.λ - λ) <= 10 * lanczos.lanczos.tolerance * normA
    @test 0 < check.bracket[1] <= λ * (1 + 1e3 * ε(T)) &&
          haskey(check.details, :split)
    @test offDirections(F, reshape(Array(check.w), :, 1)) <= 100 * ε(T)

    # The certificates bound, the correction now that of conjugate
    # gradients' residual (by the split, with what a point off S leaves).
    c = certificates(L, 1)
    D = ref.D
    @test c.certified && D <= c.dual &&
          c.rawDual - D <= c.dualRounding + c.dualCorrection
    @test within(c.rawDual, RealT(D);
                 atol = 1e3 * condition * tolerance * scale)
    @test c.dualCorrection <= 1e3 * condition * tolerance * scale
    # From the slot's own maximizer on S, as for the direct methods.
    xSlot = exactly(() -> slotPointOnS(L, 1), T)
    @test relativeError(xSlot, ref.x) <= 1e3 * condition * ε(T)
    @test norm(big.(Array(x)) - xSlot) <= c.displacement
    @test abs(c.energy - ref.R) <= c.energyError + 1e3 * ε(T) * ref.R
    layout = length(multipliers(L, 1))
    g = gradient!(zeros(RealT, layout), L, 1)
    for i in active
        @test abs(g[i] - ref.g[i]) <=
              c.gradientError + 1e3 * ε(T) * (abs(ref.g[i]) + 1)
    end
    # Refined, by conjugate gradients on the restricted quadratic with the
    # second solve in twice the working precision: never looser.
    r = certificates(L, 1; refine = true)
    @test r.refined && r.refinement isa SolveResult &&
          r.dualCorrection <= c.dualCorrection && D <= r.dual &&
          r.rawDual - D <= r.dualRounding + r.dualCorrection
    @test norm(big.(Array(x)) - xSlot) <= r.displacement

    # The Hessian by quadrature, its bounds certified by a count of the
    # restricted quadratic, and without a node; its products, and a solve
    # at the slot.
    HScale = maximum(abs(ref.H[i, j]) for i in active, j in active)
    H = hessian!(zeros(RealT, layout, layout), L, 1;
                 eigenMethod = InertiaCount(T))
    report = hessianReport(L, 1)
    @test report.form === :quadrature && report.status === :converged &&
          report.eigenvalueBound > 0 && report.errorBound <= tolerance
    # The bounds are the quadrature's at the factor it is given, the
    # slot's own, whose point and fields are conjugate gradients': the
    # reference's Hessian there, from the slot's moment. Against the
    # Hessian at the exact point the solve's tolerance shows.
    atSlot = exactly(T) do
        W = eltype(ref.A)
        scaled = scaledFields(L, 1)
        moment = hcat(vcat(1, W.(Array(x))),
                      vcat(zeros(W, 1, size(scaled, 2)), W.(scaled)))
        bodies = Dict(index => (Q̂ⱼ * moment)[2:end, :]
                      for (index, Q̂ⱼ) in
                          denseProgram(L, big.(multipliers(L, 1)))[2])
        Dict((i, j) => 2 * real(tr(bodies[i]' * ref.inverse * bodies[j]))
             for i in active, j in active)
    end
    rounding = 1e3 * condition * ε(T) * HScale * report.cancellation
    @test all(abs(H[i, j] - atSlot[(i, j)]) <=
              sqrt(report.bounds[i] * report.bounds[j]) + rounding
              for i in active, j in active)
    @test maximum(abs(H[i, j] - ref.H[i, j]) for i in active, j in active) <=
          1e3 * condition * tolerance * HScale
    plain = hessian!(zeros(RealT, layout, layout), L, 1)
    @test hessianReport(L, 1).eigenvalueBound == 0 &&
          maximum(abs(plain[i, j] - ref.H[i, j])
                  for i in active, j in active) <=
          1e3 * condition * tolerance * HScale
    v = randn(rng, layout)
    Hv = hessianTimes!(zeros(RealT, layout), L, 1, v)
    expected = [i in active ? sum(ref.H[i, j] * v[j] for j in active) :
                              zero(BigFloat) for i in 1:layout]
    @test maximum(abs, Hv .- expected) <=
          1e3 * condition * tolerance * HScale * norm(v)
    G = rnd(rng, T, n, 2)
    Z = B.to(zeros(T, n, 2))
    solved = solve!(Z, L, 1, B.to(G))
    @test solved.status === :converged &&
          relativeError(Z, ref.inverse * big.(G)) <=
          1e3 * condition * tolerance
    @test offDirections(F, Z) <= 100 * condition * ε(T)

    # The same slot of a Lagrangian of direct methods, a method given to
    # one call: by products to the direct methods' point and eigenvalue.
    M, _ = heldLevelOne(Xoshiro(8209), T, B.to; n, wallCapacity = 2)
    addWallSource!(M, wallSources(L)[1][:, 1]; μ = wallSources(L)[2][1])
    addWallSource!(M, wallSources(L)[1][:, 2]; μ = wallSources(L)[2][2])
    assemble!(M, 1)
    byProducts = solve!(M, 1; method = cg)
    @test byProducts[1].status === :converged &&
          relativeError(moments(M, 1)[1], ref.x) <=
          1e3 * condition * tolerance
    @test abs(definiteCheck!(M, 1; method = lanczos).λ - λ) <=
          10 * lanczos.lanczos.tolerance * normA
    direct = solve!(M, 1)
    @test relativeError(moments(M, 1)[1], ref.x) <= 1e3 * condition * ε(T)

    # The slot keeps its restricted quadratic, formed with the Lagrangian's
    # projector, while it is assembled: its solves and checks by products
    # are its quadratic's own, bit for bit, and assembling drops it.
    kept = L.evalSlots[1].restricted
    @test kept isa Quadratics._Restricted
    q₁ = copy(quadratic(L, 1))
    Ŵ = wallSources(L)[1]
    x₁, Y₁ = B.to(zeros(T, n)), B.to(zeros(T, size(Ŵ)...))
    alone = solve!(x₁, Y₁, q₁, Ŵ; method = cg)
    again = solve!(L, 1)
    @test L.evalSlots[1].restricted === kept
    @test isequal(Array(moments(L, 1)[1]), Array(x₁)) &&
          isequal(Array(moments(L, 1)[2]), Array(Y₁))
    # (The two certificates are sums over the solutions' columns, and the
    # slot's fields are a view of its storage: where bounds checks are
    # forced, as `Pkg.test()` forces them, Julia sums a view's columns and
    # a matrix's in other orders, a last bit apart on some data. Found on
    # 2026-12-21; without the flag they are the same to the bit.)
    sums = (:residual, :equalityError)
    @test all(name in sums ?
              within(getfield(again[k], name), getfield(alone[k], name);
                     rtol = 4 * eps(Float64)) :
              sameStructure(getfield(again[k], name),
                            getfield(alone[k], name))
              for k in 1:2, name in fieldnames(SolveResult) if name !== :x)
    checked = definiteCheck!(L, 1; warmStart = nothing)
    checkAlone = definiteCheck(q₁; method = lanczos)
    @test all(sameStructure(getfield(checked, name),
                            getfield(checkAlone, name))
              for name in fieldnames(EigenResult))
    assemble!(L, 1)
    @test L.evalSlots[1].restricted === nothing
    solve!(L, 1)
    @test L.evalSlots[1].restricted !== nothing
    setMultipliers!(L, 1, multipliers(L, 1))
    @test L.evalSlots[1].restricted === nothing
end

# =============================================================================
# What is refused
# =============================================================================

DEBUGGING &&
@testset "a Lagrangian holds its objective's equalities by its methods, or \
          refuses ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(8208)
    RealT = real(T)
    n = 7
    refused(f) = try
        f()
        false
    catch err
        err isa ArgumentError && occursin("Equalities", err.msg)
    end
    L, objective = heldLevelOne(rng, T, B.to; n, wallCapacity = 1)
    _, families = levelOne(rng, T, Float64.(1:n), 14.0; l = 2.0, u = 5.0)
    λ = [1.5, 0.3, 0.2, 0.4, 0.1, 0.05]
    held = B.to(objective)
    # At construction: the methods made for rule parts hold none; the
    # quadratic's own do, the direct ones and the iterative ones.
    @test refused(() -> Lagrangian(held, families; multipliers = λ,
                                   eigenMethod = TwoPathDavidson(T)))
    @test refused(() -> Lagrangian(held, families; multipliers = λ,
                                   eigenMethod = ShiftInvertDavidson(T)))
    for options in ((; eigenMethod = InertiaCount(T)),
                    (; solveMethod = ConjugateGradient(T)),
                    (; eigenMethod = PreconditionedLanczos(T)),
                    (; eigenMethod = SplitLanczos(T)))
        @test Lagrangian(held, families; multipliers = λ, options...) isa
              Lagrangian
    end
    # At a slot: a method given to one call.
    solved!(L, 1)
    definiteCheck!(L, 1)
    @test refused(() -> definiteCheck!(L, 1; method = TwoPathDavidson(T)))
    solved!(L, 1)
    definiteCheck!(L, 1)
    @test certificates(L, 1; refine = true).refined
    # The block path: by default a program with equalities is solved
    # whole, and asked for, one block has nothing to split ("a held
    # program on the block path", below).
    @test length(blockPlan(L).chunks) == 1
    @test !Quadratics._isChunked(blockPlan(Lagrangian(
        held, families; multipliers = λ, blockPath = :blocks)))
end

# -----------------------------------------------------------------------------
# The block path
# -----------------------------------------------------------------------------

# K copies of a block of n chained by identities, the shape of a lift: the
# subset-sum objective on each copy (a factor group on its block), one
# equality within block 1, the identities x_{k+1,i} = x_{k,i} for
# i ≤ shared between neighbours (an equality group on both blocks), and a
# binary family on each copy. Nothing joins the blocks but the equalities,
# so that the block path has a chunk for each copy and the equality groups
# (K + 1 to 2K) in its border. Returns the objective and the families.
function chainLift(rng, T; n = 4, K = 4, shared = 2)
    RealT = real(T)
    s = Float64.(rand(rng, 1:9, n))
    v = sum(s) / 2
    column(i) = (c = zeros(T, 2n); c[i] = -1; c[n+i] = 1; c)
    identities = [Equalities(reduce(hcat, [column(i) for i in 1:shared]);
                             support = [k, k + 1]) for k in 1:K-1]
    objective = Quadratic{T}(n * K; blockSizes = fill(n, K), lowRank = [
        [LowRank(T.(s) ./ K, T(-v / K); support = [k]) for k in 1:K];
        Equalities(rnd(rng, T, n), T(-1 // 2); support = [1]); identities])
    families = [binaryFamily(T, n; weights = RealT.(0.5 .+ rand(rng, n)),
                             into = [k]) for k in 1:K]
    return objective, families
end

@testset "a held program on the block path: its slot against the whole \
          path's and the reference on S ($(B.name), $T)" for B in BACKENDS,
                                                             T in B.eltypes
    # The block path of a program held to equalities (developer notes §6,
    # "Equalities on the block path"): the plan sets the equality groups
    # aside in its border, each copy a chunk, and the slot's point, fields,
    # check, certificates and derivatives are those of the whole path and
    # of the program on S in BigFloat.
    rng = Xoshiro(8212)
    RealT = real(T)
    objective, families = chainLift(rng, T)
    n = objective.n
    W = rnd(rng, T, n, 2)
    whole, blocks = map((:whole, :blocks)) do blockPath
        L = Lagrangian(B.to(objective), families; multipliers = fill(4.0, 4),
                       wallCapacity = 2, blockPath)
        addWallSource!(L, B.to(W[:, 1]); μ = 0.2)
        addWallSource!(L, B.to(W[:, 2]); μ = 0.1)
        L
    end
    plan = blockPlan(blocks)
    @test !Quadratics._isChunked(blockPlan(whole)) &&
          length(plan.chunks) == 4 && plan.border == [5, 6, 7, 8]
    # By default the whole path.
    @test !Quadratics._isChunked(blockPlan(Lagrangian(
        B.to(objective), families; multipliers = fill(4.0, 4))))
    foreach(L -> solved!(L, 1), (whole, blocks))
    ref = exactly(() -> slotReference(blocks, 1), T)
    (; condition, scale, active) = ref
    layout = length(multipliers(blocks, 1))
    gScale = maximum(i -> abs(ref.g[i]), active)
    HScale = maximum(abs(ref.H[i, j]) for i in active, j in active)
    for L in (whole, blocks)
        check = definiteCheck!(L, 1)
        c = certificates(L, 1)
        x, Ŷ = moments(L, 1)
        @test B.name == "CPU" || (x isa B.array && parent(Ŷ) isa B.array)
        @test c.status === :converged && c.certified &&
              definiteness(L, 1) === :verified
        @test relativeError(x, ref.x) <= 1e3 * condition * ε(T) &&
              relativeError(Ŷ, ref.Ŷ) <= 1e3 * condition * ε(T)
        @test c.stationary.residual <= 100 * ε(T) &&
              c.fields.residual <= 100 * ε(T)
        @test ref.D <= c.dual &&
              within(c.rawDual, RealT(ref.D);
                     atol = 1e3 * condition * ε(T) * scale) &&
              within(c.energy, RealT(ref.R);
                     rtol = 1e3 * condition * ε(T))
        @test within(check.λ, RealT(ref.values[1]);
                     rtol = 1e3 * condition * ε(T))
        g = gradient!(zeros(RealT, layout), L, 1)
        H = hessian!(zeros(RealT, layout, layout), L, 1)
        @test hessianReport(L, 1).form === :energy
        @test maximum(i -> abs(g[i] - ref.g[i]), active) <=
              1e3 * condition * ε(T) * max(1, gScale)
        @test maximum(abs(H[i, j] - ref.H[i, j])
                      for i in active, j in active) <=
              1e3 * condition * ε(T) * HScale
        DEBUGGING || continue
        # The Hessian's products, the refined certificates, and the wall's
        # span on S, its equalities in the border beside the program's.
        v = randn(rng, layout)
        Hv = hessianTimes!(zeros(RealT, layout), L, 1, v)
        @test maximum(abs, Hv - H * ifelse.(activeMultipliers(L), v, 0.0)) <=
              1e3 * condition * ε(T) * HScale * norm(v)
        refined = certificates(L, 1; refine = true)
        @test refined.refined && ref.D <= refined.dual &&
              refined.dualCorrection <= c.dualCorrection
        restricted = ref.Z' * ref.A * ref.Z
        span = B.to(T.(ref.Z * hermitianEigen(
            JuliaBackend(), (restricted .+ restricted') ./ 2)[2][:, 1:2]))
        stationary, fields = solve!(L, 1; wall = span)
        x, Ŷ = moments(L, 1)
        @test stationary.status === fields.status === :converged &&
              relativeError(x, ref.x) <= 1e3 * condition * ε(T) &&
              relativeError(Ŷ, ref.Ŷ) <= 1e3 * condition * ε(T)
        walled = definiteCheck!(L, 1; wall = span)
        @test walled.bracket[1] <= ref.values[1] * (1 + 1e3 * ε(T)) &&
              ref.values[1] <= walled.bracket[2] * (1 + 1e3 * ε(T))
        Hw = hessian!(zeros(RealT, layout, layout), L, 1; wall = span)
        @test maximum(abs(Hw[i, j] - ref.H[i, j])
                      for i in active, j in active) <=
              1e3 * condition * ε(T) * HScale
    end
end
