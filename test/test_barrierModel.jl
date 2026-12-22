# Tests for the wall sources' recombination, Grams, Ritz pairs, cross
# pairings and pairings per constraint (src/qcqp/walls.jl) and the barrier
# model (src/qcqp/barrierModel.jl). References: dense Rayleigh–Ritz, the
# dense moment Z = YYᴴ, fresh solves with the recombined sources, the
# underlying constraints' quadratic parts formed one by one and their
# homogeneous matrices formed densely in BigFloat (densePairings), and a dual
# program's default loop whose certified bracket must contain an SDP optimum
# computed independently by a dense log barrier.
# Helpers (rnd, BACKENDS, levelOne, binaryFamily, solved!, …) come from
# helpers.jl; internal names are reached as Quadratics._name.

using Quadratics: BarrierOptions, BarrierModel, BarrierReport, setBarrier!,
    barrierModel, updateBarrier!, recombineWallSources!, wallGrams, wallRitz,
    wallRitzVectors, slotCrossGram, crossPairings!, recentreWalls!,
    refreshWalls!, shrinkWalls!, barrierBudget, setBarrierBudget!,
    deflationReport, truncateWalls!, packingReport, packWalls!, observeWall!,
    observeStep!, consolidateWalls!, consolidateMemory!, barrierReport,
    growWalls!, wallCapacity, wallCoverage

# -----------------------------------------------------------------------------
# Instances and references
# -----------------------------------------------------------------------------

# Level one of subset sum with K random sources, two slots, slot 1 solved and
# checked.
function wallInstance(rng, T, to; n = 7, K = 3, capacity = 4, evalSlots = 2)
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    L = Lagrangian(to(objective), families;
                   multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                   evalSlots, wallCapacity = capacity)
    for _ in 1:K
        addWallSource!(L, to(rnd(rng, T, n)); μ = 0.1 + 0.3 * rand(rng))
    end
    solved!(L, 1)
    definiteCheck!(L, 1)
    return L, objective, families
end

# Give the Lagrangian a barrier model with these options, and return it.
attach!(L; options...) = (setBarrier!(L, BarrierOptions(; options...));
                          barrierModel(L))

# The dense A_λ of an assembled slot.
denseA(L, k) = (q = adapt(Array, quadratic(L, k));
                Matrix(applyA(q, Matrix{eltype(q)}(I, q.n, q.n))))

# max xᵀWx subject to xᵢ² = 1 (the Shor relaxation of Max-Cut's form): the
# objective q₀ = xᵀWx, A₀ = −W, as a factor group, and one diagonal family
# per coordinate, qᵢ = 1 − xᵢ². With b = 0 the moment is all fields: the
# wall sources build every rank of the optimum.
function maxCutInstance(rng, n)
    W = randn(rng, n, n)
    W = (W + W') / 2
    W -= Diagonal(diag(W))
    λ, V = eigen(Symmetric(W))
    objective = Quadratic(n; lowRank = LowRank(V, Matrix(Diagonal(-λ))))
    families = [DiagonalFamily(ones(n), zeros(n), ones(n); label = :equality,
                               weights = Float64.(1:n .== i)) for i in 1:n]
    return objective, families, W
end

# The SDP min Σλ subject to diag(λ) − W ⪰ 0 by a dense log barrier and
# Newton's method: an independent reference for the Max-Cut instances.
function denseSDPDual(W; t = 1.0, tEnd = 1e-13)
    n = size(W, 1)
    λ = (opnorm(W) + 1) .* ones(n)
    function f(λ, t)
        C = cholesky(Symmetric(Diagonal(λ) - W); check = false)
        return issuccess(C) ? sum(λ) - t * logdet(C) : Inf
    end
    while t > tEnd
        for _ in 1:100
            Ai = inv(Symmetric(Diagonal(λ) - W))
            g = ones(n) .- t .* diag(Ai)
            step = -((t .* Ai .^ 2) \ g)
            decrement = -dot(g, step)
            decrement < 1e-15 && break
            α = 1.0
            while f(λ .+ α .* step, t) > f(λ, t) - α * decrement / 4 &&
                  α > 1e-30
                α /= 2
            end
            λ .+= α .* step
        end
        t /= 5
    end
    return sum(λ), λ
end

# The Max-Cut form translated by a and shifted by a constant, in the
# element type T: max (x − a)ᴴW(x − a) − shift subject to |xᵢ − aᵢ|² = 1.
# Its dual is Σλ − shift on diag(λ) − W ≻ 0, the SDP's dual shifted,
# attained at x = a whatever λ, so that its value is 0 where `shift` is the
# SDP's value. At the multipliers λ, inside the wall, it is given K sources
# A_λQR, Q the K lowest eigenvectors of the dense A_λ = diag(λ) − W and R a
# random mixing: their fields span those eigenvectors, the face's and the
# next ones. Slot 1 is solved and checked. Returns the Lagrangian and a.
function shiftedCut(rng, T, to, W, λ, shift; K)
    n = size(W, 1)
    a = rnd(rng, T, n) ./ 2
    F = eigen(Symmetric(W))
    objective = Quadratic{T}(n; c = real(dot(a, W * a)) - shift,
                             b = -(W * a),
                             lowRank = LowRank(F.vectors,
                                               Matrix(Diagonal(-F.values))))
    families = [DiagonalFamily{T}(1 .- abs2.(a), a, ones(n);
                                  label = :equality,
                                  weights = Float64.(1:n .== i)) for i in 1:n]
    L = Lagrangian(to(objective), families; multipliers = λ,
                   wallCapacity = K + 1)
    A = Diagonal(λ) - W
    sources = A * eigen(Symmetric(A)).vectors[:, 1:K] * rnd(rng, T, K, K)
    foreach(w -> addWallSource!(L, to(Vector{T}(w))), eachcol(sources))
    solved!(L, 1)
    definiteCheck!(L, 1)
    return L, a
end

# The field rule's droppable tail at slot 1 from dense quantities on the
# host: the candidates are the eigenvectors of YᴴY for the scaled fields Y,
# from the smallest; a prefix is droppable when the largest point error it
# moves, maxᵢ Σⱼ|yⱼᵢ|² for the constraints |xᵢ − aᵢ|² = 1, is within
# `feas`, and its Σσ² is within τ of 1 + ‖a‖² + Σσ² over every candidate,
# with the square norms as they are and with each at the share R⋆/K, where
# it is (R⋆/K)σ²/Rₖ for the candidate's energy Rₖ = vᴴ(WᴴY)v. Returns the
# tail with the candidates' square norms and those at an equal share, each
# over its trace.
function fieldTail(L, a, τ, feas)
    Ŵ, μ = wallSources(L)
    Y = scaledFields(L, 1)
    σ², V = eigen(Hermitian(Y' * Y))
    candidates = Y * V
    energy = real.(diag(V' * ((Array(Ŵ) .* transpose(μ))' * Y) * V))
    shared = barrierBudget(L) / length(μ) .* σ² ./ energy
    trace(squares) = 1 + sum(abs2, a) + sum(squares)
    tail = 0
    while tail < length(σ²) &&
          maximum(sum(abs2, candidates[:, 1:tail+1]; dims = 2)) <= feas &&
          sum(σ²[1:tail+1]) <= τ * trace(σ²) &&
          sum(shared[1:tail+1]) <= τ * trace(shared)
        tail += 1
    end
    return (; tail, shares = σ² ./ trace(σ²),
            equalShares = shared ./ trace(shared))
end

# A dual program's inner minimization: damped Newton on the penalized dual
# with frozen sources and magnitudes, on three evaluation slots: the current
# point k, the trial, and the last trial past the wall. A trial whose solve
# alerts that it is past the wall (its label, `:violated`) is refused and the
# step backtracks; once the line search ends, the barrier model updates at
# the last trial past the wall, deciding and solving again at the current
# point (accepted or not). A wall the barrier saw already (`covered`) changes
# nothing: the step overshot. The sufficient-decrease test allows the
# rounding of the two values it compares, `valueRounding` of the dual:
# without it the search stalls where a step's decrease falls under one ulp
# of the dual, at a gradient of about its square root (2.5 × 10⁻⁶ in point
# errors on the Max-Cut loop below, or 10⁻¹⁰, by the last bits). Returns the
# slot of the last point accepted and the number of updates that added
# sources.
function newtonInner!(L, k; iterations = 60, tolerance = 1e-10,
                      valueRounding = 4 * eps())
    m2 = length(multipliers(L, k))
    updates = 0
    for _ in 1:iterations
        trial, past = setdiff(1:3, k)
        c = certificates(L, k)
        active = activeMultipliers(L)
        g = gradient!(zeros(m2), L, k)[active]
        norm(g) <= tolerance * max(1, abs(c.rawDual)) && return k, updates
        H = Symmetric(hessian!(zeros(m2, m2), L, k)[active, active])
        step = -((H + 1e-14 * max(opnorm(H), 1) * I) \ g)
        dot(step, g) < 0 || (step = -g)
        α, accepted, outside = 1.0, false, false
        for _ in 1:60
            m = multipliers(L, k)
            m[active] .+= α .* step
            setMultipliers!(L, trial, m)
            assemble!(L, trial)
            solve!(L, trial)
            if definiteness(L, trial) === :violated          # the alert
                outside = true
                setMultipliers!(L, past, m)
                α /= 2
                continue
            end
            if certificates(L, trial).penalizedDual <=
               c.penalizedDual + 1e-4 * α * dot(g, step) +
               valueRounding * abs(c.penalizedDual)
                accepted = true
                break
            end
            α /= 2
        end
        if accepted
            observeStep!(L, k, trial)
            accept!(L, trial)
            k = trial
        end
        if outside
            assemble!(L, past)
            update = updateBarrier!(L, past)
            if update.wall && !update.covered
                @assert update.anchor == k                # solved again
                updates += 1
                continue
            end
        end
        accepted || return k, updates
    end
    return k, updates
end

# =============================================================================
# The Lagrangian's primitives
# =============================================================================

DEBUGGING &&
@testset "recombination: a unitary T keeps the certificates, the gradient \
          and the Hessian; a general T is a fresh solve \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(501)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    L, objective, families = wallInstance(rng, T, B.to)
    setMultipliers!(L, 2, multipliers(L, 1) .* 1.01)
    assemble!(L, 2)                               # slot 2 left unsolved
    before = certificates(L, 1)
    g = gradient!(zeros(RealT, 12), L, 1)
    H = hessian!(zeros(RealT, 12, 12), L, 1)
    changes = L.wallChanges
    Q = Matrix(qr(rnd(rng, T, 3, 3)).Q)
    recombineWallSources!(L, Q)
    after = certificates(L, 1)
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        @test within(getfield(after, name),
                     getfield(before, name)) rtol = tol atol =
            tol * (abs(before.rawDual) + abs(before.shor) + before.energy)
    end
    @test gradient!(zeros(RealT, 12), L, 1) ≈ g rtol = 1e2 * tol atol =
        1e2 * tol * norm(g)
    @test hessian!(zeros(RealT, 12, 12), L, 1) ≈ H rtol = 1e3 * tol
    # The slots keep their stages, labels and kept setups; the fields' record
    # is marked and its residual computed afresh.
    s = L.evalSlots[1]
    @test s.stage === :solved && definiteness(L, 1) === :verified &&
          s.setup !== nothing
    @test L.evalSlots[2].stage === :assembled
    @test after.fields.status === :recombined &&
          after.fields.residual < 1e2 * tol && after.status === :recombined
    @test L.wallChanges == changes + 1
    Ŵ = Array(wallSources(L)[1])
    @test all(k -> norm(Ŵ[:, k]) ≈ 1, 1:3)
    # A general T: the sources WT, against a Lagrangian built with them.
    W = Ŵ .* transpose(wallSources(L)[2])
    Tg = rnd(rng, T, 3, 2)
    recombineWallSources!(L, Tg)
    fresh = Lagrangian(B.to(objective), families;
                       multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                       evalSlots = 1, wallCapacity = 4)
    WT = W * Tg
    foreach(k -> addWallSource!(fresh, B.to(WT[:, k])), 1:2)
    reference = solved!(fresh, 1)
    recombined = certificates(L, 1)
    scale = abs(reference.rawDual) + abs(reference.shor) + reference.energy
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        @test within(getfield(recombined, name),
                     getfield(reference, name)) rtol =
            1e2 * tol atol = 1e2 * tol * scale
    end
    @test Array(moments(L, 1)[2]) ≈ Array(moments(fresh, 1)[2]) rtol = 1e2 * tol
    @test wallSources(L)[2] ≈ wallSources(fresh)[2] rtol = tol
    # Checks: rows, capacity, a complex T for a real Lagrangian, and a column
    # that is rounding (two equal sources subtracted).
    @test_throws DimensionMismatch recombineWallSources!(L, ones(T, 3, 1))
    @test_throws ArgumentError recombineWallSources!(L, ones(T, 2, 5))
    T <: Real &&
        @test_throws ArgumentError recombineWallSources!(L, ones(ComplexF64,
                                                              2, 2))
    w = rnd(rng, T, 7)
    twins = Lagrangian(B.to(objective), families;
                       multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                       evalSlots = 1, wallCapacity = 2)
    addWallSource!(twins, B.to(w); μ = 0.5)
    addWallSource!(twins, B.to(w); μ = 0.5)
    @test_throws ArgumentError recombineWallSources!(twins, reshape(
                                                         T[1, -1], 2, 1))
    # To no sources at all: the fields' record goes.
    solved!(twins, 1)
    recombineWallSources!(twins, zeros(T, 2, 0))
    @test isempty(wallSources(twins)[2]) && certificates(twins, 1).fields ===
                                            nothing
end

DEBUGGING &&
@testset "recombination: a T that cancels refines the fields it spoils \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(507)
    RealT = real(T)
    _, objective, families = wallInstance(rng, T, B.to)
    # Two sources 10⁻⁶ apart: their difference is a source whose field
    # carries the fields' errors times 10⁶.
    w, v = rnd(rng, T, 7), rnd(rng, T, 7)
    δ = RealT(1e-6)
    difference = reshape(T[1, -1], 2, 1)
    # The fields' residuals ‖ŵₖ − Aŷₖ‖, from the dense A.
    function fieldErrors(L)
        A, Ŷ = denseA(L, 1), Array(moments(L, 1)[2])
        Ŵ = Array(wallSources(L)[1])
        return [norm(Ŵ[:, k] - A * Ŷ[:, k]) for k in axes(Ŵ, 2)]
    end
    for method in (DirectSolve(T), ConjugateGradient(T))
        make() = Lagrangian(B.to(objective), families;
                            multipliers = [3.0, 0.02, 0.01, 0.03, 0.01,
                                           0.001],
                            evalSlots = 1, wallCapacity = 2,
                            solveMethod = method)
        built = map(1:2) do _
            L = make()
            addWallSource!(L, B.to(w); μ = 0.5)
            addWallSource!(L, B.to(w .+ δ .* v); μ = 0.5)
            solved!(L, 1)
            L
        end
        before = maximum(fieldErrors(built[1]))
        Ŵ, μ = wallSources(built[1])
        WT = Array(Ŵ) * (Array(μ) .* difference)
        # Without refinement the new field's residual is the old ones' times
        # the cancellation; with it, a fresh solve's.
        recombineWallSources!(built[1], difference; refineFactor = Inf)
        recombineWallSources!(built[2], difference)
        spoiled, refined = only(fieldErrors(built[1])),
                           only(fieldErrors(built[2]))
        fresh = make()
        addWallSource!(fresh, B.to(WT[:, 1]))
        solved!(fresh, 1)
        @test spoiled > 1e3 * max(before, eps(RealT))
        @test refined < 1e-2 * spoiled
        @test refined <= 16 * max(only(fieldErrors(fresh)), before)
        record = certificates(built[2], 1).fields
        @test record.status === :recombined && record.products > 1 &&
              record.residual < certificates(built[1], 1).fields.residual
        # Against the fresh solve, to the rounding of forming WT, ε/δ.
        tol = 1e4 * eps(RealT) / δ
        @test Array(moments(built[2], 1)[2]) ≈
              Array(moments(fresh, 1)[2]) rtol = tol
        @test wallSources(built[2])[2] ≈ wallSources(fresh)[2] rtol = tol
    end
    @test_throws ArgumentError recombineWallSources!(
        wallInstance(rng, T, B.to)[1], Matrix{T}(I, 3, 3); refineFactor = 0.5)
end

DEBUGGING &&
@testset "wallGrams, wallRitz and slotCrossGram against dense Rayleigh–Ritz \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(502)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    L, _, _ = wallInstance(rng, T, B.to)
    A = denseA(L, 1)
    Ŵ, Ŷ = Array(wallSources(L)[1]), Array(moments(L, 1)[2])
    G, M, N = wallGrams(L, 1)
    @test G ≈ Ŷ' * A * Ŷ rtol = 1e2 * tol
    @test M ≈ Ŷ' * Ŷ rtol = tol
    @test N ≈ Ŵ' * Ŵ rtol = tol
    @test G == G' && M == M' && N == N'
    ritz = wallRitz(L, 1)
    basis = Matrix(qr(Ŷ).Q)[:, 1:3]
    @test ritz.θ ≈ eigvals(Hermitian(basis' * A * basis)) rtol = 1e2 * tol
    @test ritz.C' * M * ritz.C ≈ I atol = 1e2 * tol
    @test ritz.dependent == 0 && issorted(ritz.θ)
    Q = Array(wallRitzVectors(L, 1))
    @test Q' * Q ≈ I atol = 1e2 * tol
    @test ritz.residuals ≈ [norm(Ŵ * ritz.C[:, i] - ritz.θ[i] * Q[:, i])
                            for i in 1:3] rtol = 1e-6 atol = 1e2 * tol
    # The true residuals ‖A q − θq‖, to the fields' accuracy.
    @test maximum(i -> norm(A * Q[:, i] - ritz.θ[i] * Q[:, i]) -
                       ritz.residuals[i], 1:3) < 1e4 * tol * opnorm(A)
    # A subset of the sources.
    sub = wallRitz(L, 1; sources = [3, 1])
    basis = Matrix(qr(Ŷ[:, [3, 1]]).Q)[:, 1:2]
    @test sub.θ ≈ eigvals(Hermitian(basis' * A * basis)) rtol = 1e2 * tol
    @test size(sub.C) == (2, 2)
    @test_throws ArgumentError wallRitz(L, 1; sources = [1, 1])
    @test_throws ArgumentError wallRitz(L, 1; sources = [4])
    # A repeated source is dependent: dropped and reported.
    addWallSource!(L, B.to(Ŵ[:, 2]); μ = 0.2)
    solved!(L, 1)
    twin = wallRitz(L, 1)
    @test twin.dependent == 1 && length(twin.θ) == 3
    @test twin.θ ≈ ritz.θ rtol = 1e-6
    # The cross Gram of two solved slots, and stale ones.
    setMultipliers!(L, 2, multipliers(L, 1) .* 1.02)
    solved!(L, 2)
    @test slotCrossGram(L, 1, 2) ≈
          Array(moments(L, 1)[2])' * Array(moments(L, 2)[2]) rtol = tol
    setMultipliers!(L, 2, multipliers(L, 1))
    @test_throws StaleEvalSlotError slotCrossGram(L, 1, 2)
    @test_throws StaleEvalSlotError wallGrams(L, 2)
end

DEBUGGING &&
@testset "wallRitz where the fields' norms are graded" begin
    # Sources along eigenvectors of eigenvalues 10⁻⁹ to 1: the fields' norms
    # span nine orders, and none is dependent.
    n = 6
    d = [1e-9, 1e-6, 1e-3, 1.0, 2.0, 3.0]
    objective = Quadratic(n; D = d)
    family = DiagonalFamily(zeros(n), zeros(n), ones(n); label = :equality)
    L = Lagrangian(objective, family; multipliers = [0.0], evalSlots = 1,
                   wallCapacity = 4)
    for k in 1:4
        addWallSource!(L, Float64.(1:n .== k) .+ 1e-3 .* (1:n) ./ n)
    end
    solved!(L, 1)
    ritz = wallRitz(L, 1)
    A = denseA(L, 1)
    Ŷ = Array(moments(L, 1)[2])
    basis = Matrix(qr(Ŷ).Q)[:, 1:4]
    reference = eigvals(Hermitian(basis' * A * basis))
    @test ritz.dependent == 0
    @test ritz.θ ≈ reference rtol = 1e-8
end

DEBUGGING &&
@testset "crossPairings!: the closed forms against the polarization and the \
          constraints one by one ($(B.name), $T)" for B in BACKENDS,
                                                       T in B.eltypes
    rng = Xoshiro(503)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 7
    L, _, families = wallInstance(rng, T, B.to; n)
    Y = scaledFields(L, 1)
    x = Array(moments(L, 1)[1])
    # Each family's underlying constraints' quadratic parts A_{f,i}, densely.
    ones_ = ones(T, n)
    function parts(f)
        family = L.families[f]
        errors = family.errors!
        if family isa DiagonalFamily
            return [Matrix(Diagonal(RealT.(Array(errors.d₀) .* (1:n .== i))))
                    for i in 1:n]
        elseif family isa ProductFamily
            s, a = Array(errors.s), Array(errors.a)
            return [(Bᵢ = conj(s[i]) * (1:n .== i) * a'; -(Bᵢ + Bᵢ') / 2)
                    for i in 1:n]
        else
            return [denseA(L, 1) * 0 + Matrix(applyA(adapt(Array, errors.q),
                                                     Matrix{T}(I, n, n)))]
        end
    end
    for f in eachindex(families)
        P = crossPairings!(zeros(RealT, 3, 3), L, 1, f)
        dense = [maximum(Ai -> abs(real(Y[:, k]' * Ai * Y[:, l])), parts(f))
                 for k in 1:3, l in 1:3]
        @test P ≈ dense rtol = 1e2 * tol atol = 1e2 * tol * maximum(dense)
        # The polarization of the point errors gives the same.
        family = L.families[f]
        xf, Yf = Quadratics._familyRows(L, f, moments(L, 1)[1],
                                        B.to(Matrix{T}(Y)), L.workspaces[1])
        polarized = invoke(Quadratics._crossPairings!,
                           Tuple{AbstractMatrix, Any, Any, AbstractVector,
                                 AbstractMatrix, Quadratics.Workspace},
                           zeros(RealT, 3, 3), family.errors!, family, xf, Yf,
                           L.workspaces[1])
        @test polarized ≈ dense rtol = 1e-8 atol = 1e-8 * maximum(dense)
    end
    # Given fields, K′ of them.
    fields = rnd(rng, T, n, 2)
    P = crossPairings!(zeros(RealT, 2, 2), L, 1, 1; fields = B.to(fields))
    dense = [maximum(Ai -> abs(real(fields[:, k]' * Ai * fields[:, l])),
                     parts(1)) for k in 1:2, l in 1:2]
    @test P ≈ dense rtol = 1e2 * tol
    @test_throws DimensionMismatch crossPairings!(zeros(RealT, 2, 2), L, 1, 1)
    @test_throws DimensionMismatch crossPairings!(zeros(RealT, 2, 2), L, 1, 1;
                                                  fields = zeros(T, 3, 2))
    # errors! with given fields: the slot's own fields give its errors, and a
    # unitary recombination keeps their sum (the moment is unchanged).
    E = Array(errors!(B.to(zeros(RealT, n, 4)), L, 1, 2))
    @test Array(errors!(B.to(zeros(RealT, n, 4)), L, 1, 2;
                        fields = B.to(Matrix{T}(Y)))) == E
    Qr = Matrix(qr(rnd(rng, T, 3, 3)).Q)
    rotated = Array(errors!(B.to(zeros(RealT, n, 4)), L, 1, 2;
                            fields = B.to(Matrix{T}(Y * Qr))))
    @test vec(sum(rotated[:, 2:4]; dims = 2)) ≈
          vec(sum(E[:, 2:4]; dims = 2)) rtol = 1e2 * tol atol =
        1e2 * tol * maximum(abs, E)
    @test_throws DimensionMismatch errors!(zeros(RealT, n, 4), L, 1, 2;
                                           fields = B.to(Matrix{T}(Y[:, 1:2])))
    # errors! at a given point: the slot's own point gives its errors, the
    # fields' columns do not see the point, and the point's column holds the
    # constraints' values there, quadratics with the parts A_{f,i}, whose
    # second differences along δ are −2δᴴA_{f,i}δ.
    for f in eachindex(families)
        count = L.families[f].count
        at(point) = Array(errors!(B.to(zeros(RealT, count, 4)), L, 1, f;
                                  point = B.to(Vector{T}(point))))
        Ef = Array(errors!(B.to(zeros(RealT, count, 4)), L, 1, f))
        @test at(x) == Ef
        δ = rnd(rng, T, n)
        up, down = at(x .+ δ), at(x .- δ)
        @test up[:, 2:4] == Ef[:, 2:4]
        second = up[:, 1] .+ down[:, 1] .- 2 .* Ef[:, 1]
        dense = [-2 * real(δ' * Ai * δ) for Ai in parts(f)]
        scale = maximum(abs, [up[:, 1]; down[:, 1]; Ef[:, 1]])
        @test second ≈ dense rtol = 1e2 * tol atol = 1e2 * tol * scale
    end
    @test_throws DimensionMismatch errors!(zeros(RealT, n, 4), L, 1, 2;
                                           point = B.to(zeros(T, n + 1)))
end

DEBUGGING &&
@testset "a family's own crossPairings! is the one called" begin
    n = 5
    calls = Ref(0)
    own(P, x, Y) = (calls[] += 1; fill!(P, 7.0))
    base = binaryFamily(Float64, n)
    family = ConstraintFamily(base.representative, base.update!, base.combine!,
                              base.errors!; count = n, label = :equality,
                              crossPairings = own)
    @test family.crossPairings! === own
    s = Float64.(1:n)
    L = Lagrangian(subsetSumObjective(Float64, s, 7.0), family;
                   multipliers = [5.0], wallCapacity = 2)
    addWallSource!(L, ones(n))
    addWallSource!(L, Float64.(1:n))
    solved!(L, 1)
    @test crossPairings!(zeros(2, 2), L, 1, 1) == fill(7.0, 2, 2) &&
          calls[] == 1
    # It moves with the family (adapt) and survives embedding.
    @test Quadratics.adapt(Array, family).crossPairings! === own
    @test embed(L, [n, 2], [1]).families[1].crossPairings! === own
end

DEBUGGING &&
@testset "pairings!: the closed forms against the underlying constraints \
          formed densely, and the polarization ($(B.name), $T)" for B in
                                                                   BACKENDS,
                                                               T in B.eltypes
    rng = Xoshiro(531)
    RealT = real(T)
    n, K = 7, 3
    s = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0,
                                   u = 5.0)
    # Level one, and a diagonal and a product family of random data (complex
    # where T is), at multiplier zero.
    families = ConstraintFamily[
        families;
        DiagonalFamily(rnd(rng, RealT, n), rnd(rng, T, n), rnd(rng, RealT, n);
                       label = :equality);
        ProductFamily(rnd(rng, T, n), rnd(rng, T, n), rnd(rng, T, n),
                      rnd(rng, T); label = :equality)]
    sources, μ = [rnd(rng, T, n) for _ in 1:K], 0.1 .+ 0.3 .* rand(rng, K)
    function build(families)
        built = Lagrangian(B.to(objective), families;
                           multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001,
                                          0, 0],
                           evalSlots = 2, wallCapacity = K)
        foreach(k -> addWallSource!(built, B.to(sources[k]); μ = μ[k]), 1:K)
        solved!(built, 1)
        return built
    end
    L = build(families)
    x, Y = Array(moments(L, 1)[1]), scaledFields(L, 1)
    tol = 1e2 * eps(RealT)
    for f in eachindex(families)
        family = L.families[f]
        count = family.count
        P = Array(pairings!(B.to(zeros(RealT, count, 1 + K, 1 + K)), L, 1, f))
        reference, terms = exactly(
            () -> densePairings(underlyingConstraints(family), x, Y), T)
        # Each pairing to rounding relative to the terms it sums.
        @test all(abs.(big.(P) .- reference) .<= tol .* terms)
        # Symmetric, with the point errors on its diagonal, to the bit.
        @test P == permutedims(P, (1, 3, 2))
        E = Array(errors!(B.to(zeros(RealT, count, 1 + K)), L, 1, f))
        @test all(k -> P[:, k, k] == E[:, k], 1:1+K)
        # The wall–wall block's largest magnitudes are the cross pairings.
        cross = crossPairings!(zeros(RealT, K, K), L, 1, f)
        @test dropdims(maximum(abs, P[:, 2:end, 2:end]; dims = 1);
                       dims = 1) ≈ cross rtol = tol atol = tol * maximum(cross)
        # The polarization of the point errors, which a family without a
        # closed form takes, against the same reference: it rounds at the
        # constraints' terms at the points it evaluates.
        xf, Yf = Quadratics._familyRows(L, f, moments(L, 1)[1],
                                        B.to(Matrix{T}(Y)), L.workspaces[1])
        polarized = Array(Quadratics._pairings!(
            B.to(zeros(RealT, count, 1 + K, 1 + K)),
            (E, x, Y) -> family.errors!(E, x, Y), family, xf, Yf,
            Workspace()))
        @test all(abs.(big.(polarized) .- reference) .<=
                  1e3 * eps(RealT) .* maximum(terms; dims = (2, 3)))
        @test polarized == permutedims(polarized, (1, 3, 2)) &&
              all(k -> polarized[:, k, k] == E[:, k], 1:1+K)
        # At fields a millionth of these, as a barrier's late in a solve,
        # the scaled polarization still rounds near each pairing's own terms
        # (an unscaled one loses about 10¹⁰ of them).
        small = RealT(1e-6) .* Y
        xs, Ys = Quadratics._familyRows(L, f, moments(L, 1)[1],
                                        B.to(Matrix{T}(small)),
                                        L.workspaces[1])
        tiny = Array(Quadratics._pairings!(
            B.to(zeros(RealT, count, 1 + K, 1 + K)),
            (E, x, Y) -> family.errors!(E, x, Y), family, xs, Ys,
            Workspace()))
        reference, terms = exactly(
            () -> densePairings(underlyingConstraints(family), x, small), T)
        @test all(abs.(big.(tiny) .- reference) .<= 1e3 * eps(RealT) .* terms)
    end

    # A family of its own without a pairings! function takes the
    # polarization through the Lagrangian.
    opaque = [ConstraintFamily(family.representative, family.update!,
                               family.combine!, OpaqueErrors(family.errors!);
                               count = family.count, label = family.label,
                               fixedColumns = family.fixedColumns)
              for family in families[[1:5; 7:8]]]
    Lo = build(ConstraintFamily[opaque[1:5]; families[6]; opaque[6:7]])
    xo, Yo = Array(moments(Lo, 1)[1]), scaledFields(Lo, 1)
    for f in [1:5; 7:8]
        count = Lo.families[f].count
        P = Array(pairings!(B.to(zeros(RealT, count, 1 + K, 1 + K)), Lo, 1, f))
        reference, terms = exactly(
            () -> densePairings(underlyingConstraints(L.families[f]), xo, Yo),
            T)
        @test all(abs.(big.(P) .- reference) .<=
                  1e3 * eps(RealT) .* maximum(terms; dims = (2, 3)))
    end

    # Given fields and a given point: the pairings at the factor [x′ Y′].
    fields, point = rnd(rng, T, n, 2), x .+ rnd(rng, T, n)
    for f in eachindex(families)
        count = L.families[f].count
        P = Array(pairings!(B.to(zeros(RealT, count, 3, 3)), L, 1, f;
                            fields = B.to(fields), point = B.to(point)))
        reference, terms = exactly(
            () -> densePairings(underlyingConstraints(L.families[f]), point,
                                fields), T)
        @test all(abs.(big.(P) .- reference) .<= tol .* terms)
        E = Array(errors!(B.to(zeros(RealT, count, 3)), L, 1, f;
                          fields = B.to(fields), point = B.to(point)))
        @test all(k -> P[:, k, k] == E[:, k], 1:3)
    end

    # A P on the other device receives a copy of the same bits.
    P = Array(pairings!(B.to(zeros(RealT, 7, 4, 4)), L, 1, 2))
    if B.name == "CPU"
        jlArraysHold(T) && @test Array(pairings!(adapt(JLArray,
                                                       zeros(RealT, 7, 4, 4)),
                                                 L, 1, 2)) == P
    else
        @test pairings!(zeros(RealT, 7, 4, 4), L, 1, 2) == P
    end
    # Checks: the size of P, the fields' rows, the point's length, the stage.
    @test_throws DimensionMismatch pairings!(B.to(zeros(RealT, 7, 4, 3)), L,
                                             1, 1)
    @test_throws DimensionMismatch pairings!(B.to(zeros(RealT, 7, 4)), L, 1, 1)
    @test_throws DimensionMismatch pairings!(B.to(zeros(RealT, 7, 3, 3)), L,
                                             1, 1;
                                             fields = B.to(zeros(T, n + 1, 2)))
    @test_throws DimensionMismatch pairings!(B.to(zeros(RealT, 7, 4, 4)), L,
                                             1, 1;
                                             point = B.to(zeros(T, n + 1)))
    @test_throws StaleEvalSlotError pairings!(B.to(zeros(RealT, 7, 4, 4)), L,
                                              2, 1)
end

DEBUGGING &&
@testset "a family's own pairings! is the one called, and gives \
          crossPairings!" begin
    n = 5
    calls = Ref(0)
    function own(P, x, Y)
        calls[] += 1
        fill!(P, 7.0)
        P[:, 2, 3] .= P[:, 3, 2] .= -9.0
        return P
    end
    base = binaryFamily(Float64, n)
    family = ConstraintFamily(base.representative, base.update!, base.combine!,
                              base.errors!; count = n, label = :equality,
                              pairings = own)
    @test family.pairings! === own && family.crossPairings! === nothing
    s = Float64.(1:n)
    L = Lagrangian(subsetSumObjective(Float64, s, 7.0), family;
                   multipliers = [5.0], wallCapacity = 2)
    addWallSource!(L, ones(n))
    addWallSource!(L, Float64.(1:n))
    solved!(L, 1)
    P = pairings!(zeros(n, 3, 3), L, 1, 1)
    @test calls[] == 1 && P[:, 1, 1] == fill(7.0, n) &&
          P[:, 2, 3] == fill(-9.0, n)
    # Without a crossPairings! of its own, the cross pairings are the
    # largest magnitudes of its wall–wall block; with one, that one.
    @test crossPairings!(zeros(2, 2), L, 1, 1) == [7.0 9.0; 9.0 7.0] &&
          calls[] == 2
    both = ConstraintFamily(base.representative, base.update!, base.combine!,
                            base.errors!; count = n, label = :equality,
                            crossPairings = (P, x, Y) -> fill!(P, 1.0),
                            pairings = own)
    Lb = Lagrangian(subsetSumObjective(Float64, s, 7.0), both;
                    multipliers = [5.0], wallCapacity = 2)
    addWallSource!(Lb, ones(n))
    solved!(Lb, 1)
    @test crossPairings!(zeros(1, 1), Lb, 1, 1) == ones(1, 1) && calls[] == 2
    # It moves with the family (adapt), survives embedding, and is kept
    # where a Lagrangian converts its families to its element type.
    @test L.families[1].pairings! === own
    @test Quadratics.adapt(Array, family).pairings! === own
    @test embed(L, [n, 2], [1]).families[1].pairings! === own
    @test Quadratics._familyInEltype(Float32, family).pairings! === own
end

DEBUGGING &&
@testset "the weighted cross Grams from the terms' sum, with instances and \
          stores ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(523)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 7
    # Level one with two instances and two stores per family, every store
    # folded into: 21 active terms at nonzero multipliers.
    L, _, _ = instancePair(rng, T, B.to, 2; n, stores = 2, evalSlots = 1,
                           wallCapacity = 3)
    function atMultipliers!(stores::Bool)
        m = zeros(RealT, length(multipliers(L, 1)))
        for f in 1:6
            idx = multiplierIndices(L, f)
            m[idx.λ] .= f == 1 ? [3.0, 2.0] :
                        f == 6 ? 0.001 : 0.005 .+ 0.01 .* rand(rng, 2)
            stores && f < 6 && (m[idx.ν] .= 0.5 .+ rand(rng, 2))
        end
        setMultipliers!(L, 1, m)
        return m
    end
    atMultipliers!(false)
    compress!(L)                     # instance i into store i
    m = atMultipliers!(true)
    foreach(_ -> addWallSource!(L, B.to(rnd(rng, T, n)); μ = 0.3), 1:3)
    solved!(L, 1)
    terms = Quadratics._activeTerms(L)
    @test length(terms) == 21 && all(t -> !iszero(m[t[3]]), terms)
    s, ws = L.evalSlots[1], L.workspaces[1]
    Y = Quadratics._scaledFields(L, s, ws)
    Hλ, H₀ = Quadratics._termCrossGrams(L, s, Y, ws)
    # The reference: Σⱼ mⱼ YᴴA_jY from each term's dense matrix.
    Yh = Array(Y)
    termA(q) = -denseHomogeneous(q)[1][2:end, 2:end]
    reference = sum(m[j] .* (Yh' * termA(q) * Yh) for (_, q, j) in terms)
    scale = sum(abs(m[j]) * opnorm(termA(q)) for (_, q, j) in terms) *
            opnorm(Yh)^2
    @test Hλ ≈ (reference + reference') / 2 atol = 1e2 * tol * scale
    A₀ = termA(L.objective)
    @test H₀ ≈ Yh' * A₀ * Yh atol = 1e2 * tol * opnorm(A₀) * opnorm(Yh)^2
    # Without the objective: the same Hλ, bit for bit.
    @test Quadratics._termCrossGrams(L, s, Y, ws; objective = false)[1] == Hλ
    # The sum is assembled in hessianTimes!'s storage, which assembles it
    # again at every call: its products are the same bits around a report.
    v = rand(rng, length(m))
    before = hessianTimes!(zeros(RealT, length(m)), L, 1, v)
    attach!(L; budget = 1e-2, memoryCapacity = 6)
    report = deflationReport(L, 1)
    @test hessianTimes!(zeros(RealT, length(m)), L, 1, v) == before
    # The report's gap moves are Hλ's along its candidates.
    V = report.coefficients
    @test report.gap ≈ [real(dot(V[:, j], Hλ * V[:, j])) for j in axes(V, 2)]
end

# =============================================================================
# The barrier model
# =============================================================================

DEBUGGING &&
@testset "re-centring: equal shares, the fields Ritz vectors, the shrink \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(504)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    L, _, _ = wallInstance(rng, T, B.to)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6, slack = true)
    @test barrierBudget(L) == RealT(1e-2) && bm.columns == 3
    recentreWalls!(L, 1)
    G, M, _ = wallGrams(L, 1)
    μ = wallSources(L)[2]
    @test μ .^ 2 .* real.(diag(G)) ≈ fill(RealT(1e-2) / 3, 3) rtol = tol
    @test norm(M - Diagonal(diag(M))) <= 1e2 * tol * norm(M)
    c = certificates(L, 1)
    @test within(c.energy, 1e-2) rtol = tol
    @test c.status === :recombined && definiteness(L, 1) === :verified
    # The sources are A_λqᵢ for the Ritz vectors qᵢ: the fields' span is
    # unchanged, and the slack r Σ(θε − 1) on the sources' span (dense).
    A = denseA(L, 1)
    Ŵ = Array(wallSources(L)[1])
    basis = Matrix(qr(Ŵ).Q)[:, 1:3]
    θ, U = eigen(Hermitian(basis' * A * basis))
    ε = [real(u' * basis' * (A \ (basis * u))) for u in eachcol(U)]
    @test within(bm.slack,
                 1e-2 / 3 * sum(θ .* ε .- 1)) rtol = 1e-6 atol = 1e2 * tol
    @test bm.slack >= -1e2 * tol
    # The memory holds the sources: EC = Ŵ.
    E = bm.memory[:, 1:bm.columns]
    @test E * bm.coordinates[1:bm.columns, :] ≈ Ŵ atol = 1e2 * tol
    @test E' * E ≈ I atol = 1e2 * tol
    # Shrinking: magnitudes only.
    shrinkWalls!(L, 0.25)
    @test within(certificates(L, 1).energy, 0.25e-2) rtol = tol
    @test barrierBudget(L) ≈ 0.25e-2 && bm.shrinkSince == 0.25
    @test L.evalSlots[1].stage === :solved
    # Checks.
    @test_throws ArgumentError shrinkWalls!(L, 0)
    @test_throws ArgumentError recentreWalls!(L, 1; only = :some)
    other, _, _ = wallInstance(rng, T, B.to)
    @test_throws ArgumentError recentreWalls!(other, 1)
    setMultipliers!(L, 2, multipliers(L, 1))
    @test_throws StaleEvalSlotError recentreWalls!(L, 2)
end

DEBUGGING &&
@testset "the barrier model as the Lagrangian's option" begin
    rng = Xoshiro(520)
    n = 7
    weights = Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, Float64, weights,
                                   floor(sum(weights) / 2) + 1; l = 2.0,
                                   u = 5.0)
    λ = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001]
    options = BarrierOptions(budget = 1e-2, memoryCapacity = 6)
    L = Lagrangian(objective, families; multipliers = λ, wallCapacity = 3,
                   barrier = options)
    @test barrierModel(L) isa BarrierModel &&
          barrierModel(L).configuration === options
    @test occursin("with a barrier model", sprint(show, L))
    @test barrierBudget(L) == 1e-2
    # Without one, the operations say how to give one.
    plain = Lagrangian(objective, families; multipliers = λ, wallCapacity = 3)
    @test barrierModel(plain) === nothing
    @test_throws ArgumentError barrierBudget(plain)
    @test_throws ArgumentError recentreWalls!(plain, 1)
    @test_throws ArgumentError updateBarrier!(plain, 1)
    @test setBarrier!(plain, options) === plain &&
          barrierModel(plain) !== nothing
    setBarrier!(plain, nothing)
    @test barrierModel(plain) === nothing
    # The options, checked; the update's eigenpair method.
    @test_throws ArgumentError BarrierOptions(budget = 1, coveredFraction = 0)
    @test_throws ArgumentError BarrierOptions(budget = 1,
                                              eigenMethod = InertiaCount())
    @test_throws ArgumentError setBarrier!(L, BarrierOptions(
        budget = 1, memoryCapacity = 4))               # 3 + a reserve of 2
    counting = Lagrangian(objective, families; multipliers = λ,
                          wallCapacity = 3, eigenMethod = InertiaCount(),
                          barrier = options)
    @test barrierModel(counting).options.eigenMethod isa DirectEigen
    @test barrierModel(L).options.eigenMethod === L.eigenMethod
    # Embedding carries it, at the budget it has reached, with the sources.
    addWallSource!(L, randn(rng, n))
    solved!(L, 1)
    recentreWalls!(L, 1)
    shrinkWalls!(L, 0.5)
    E = embed(L, [n, 2], [1])
    @test barrierModel(E) !== nothing && barrierBudget(E) == 0.5e-2 &&
          length(barrierModel(E).states) == 1
    @test barrierModel(embed(L, [n, 2], [1]; barrier = nothing)) === nothing
end

@testset "the update at a wall: the eigenpair, the model, then the sources \
          and fields ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(521)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 9
    L, _, _ = wallInstance(rng, T, B.to; n, K = 2, capacity = 3)
    setBarrier!(L, BarrierOptions(budget = 1e-2, memoryCapacity = 7))
    recentreWalls!(L, 1)
    @test definiteness(L, 1) === :verified && currentEvalSlot(L) == 1
    # No wall: nothing changes.
    none = updateBarrier!(L, 1)
    @test !none.wall && none.anchor == 0 && length(wallSources(L)[2]) == 2
    # A trial point past the wall: its solve's label is the alert, and
    # nothing more happens until the program asks for the update.
    trial = multipliers(L, 1)
    trial[1] = -3
    setMultipliers!(L, 2, trial)
    assemble!(L, 2)
    solve!(L, 2)
    @test definiteness(L, 2) === :violated && length(wallSources(L)[2]) == 2
    update = updateBarrier!(L, 2)
    @test update.wall && !update.covered && update.appended
    @test update.check.λ < 0 && update.anchor == 1
    # The new source is the trial's bottom eigenvector; the current slot is
    # solved again with it, and every share is R⋆/3, the old two shrunk by
    # 2/3.
    Ŵ = Array(wallSources(L)[1])
    v = Array(wallDirection(L, 2))
    @test size(Ŵ, 2) == 3
    @test within(abs(dot(Ŵ[:, 3], v)), 1) rtol = 1e2 * tol
    @test L.evalSlots[1].stage === :solved && definiteness(L, 1) === :verified
    @test L.evalSlots[2].stage === :assembled
    G, _, _ = wallGrams(L, 1)
    @test wallSources(L)[2] .^ 2 .* real.(diag(G)) ≈
          fill(RealT(1e-2) / 3, 3) rtol = 1e2 * tol
    @test within(certificates(L, 1).energy, 1e-2) rtol = 1e2 * tol
    model = barrierModel(L)
    @test model.memory[:, 1:model.columns] *
          model.coordinates[1:model.columns, :] ≈ Ŵ atol = 1e2 * tol
    # The same wall again: the barrier sees it now, and nothing changes.
    solve!(L, 2)
    again = updateBarrier!(L, 2)
    @test again.wall && again.covered && again.anchor == 0
    @test length(wallSources(L)[2]) == 3 && L.evalSlots[1].stage === :solved
    # The current point past the wall: nothing inside to solve again, and
    # the new source keeps magnitude zero until the program restarts.
    L, _, _ = wallInstance(rng, T, B.to; n, K = 1, capacity = 3)
    setBarrier!(L, BarrierOptions(budget = 1e-2, memoryCapacity = 7))
    setMultipliers!(L, 1, trial)
    solved!(L, 1)
    @test definiteness(L, 1) === :violated
    stuck = updateBarrier!(L, 1)
    @test stuck.wall && !stuck.covered && stuck.anchor == 0
    @test length(wallSources(L)[2]) == 2 && wallSources(L)[2][2] == 0
    @test barrierModel(L).states[2].fresh
    # At capacity the decisions that read fields are made at the anchor,
    # inside the wall: the source replaced is the weakest there, the anchor
    # alone is solved again, and the shares sum to R⋆ (a replacement keeps
    # P, so no share shrinks).
    L, _, _ = wallInstance(rng, T, B.to; n, K = 3, capacity = 3,
                           evalSlots = 3)
    setBarrier!(L, BarrierOptions(budget = 1e-2, memoryCapacity = 7))
    recentreWalls!(L, 1)
    bm = barrierModel(L)
    weakest = Quadratics._weakestSource(bm, L, L.evalSlots[1], 1,
                                        Quadratics._workspace(L, 1))
    setMultipliers!(L, 2, multipliers(L, 1) .* 1.01)
    solved!(L, 2)                                 # a third point, inside
    setMultipliers!(L, 3, trial)
    solved!(L, 3)
    @test definiteness(L, 3) === :violated
    full = @test_logs (:warn, r"at capacity") match_mode = :any (
        updateBarrier!(L, 3))
    @test full.consolidated.truncation.tail == 0 &&
          length(bm.states) == 3
    @test full.replaced == weakest && full.anchor == 1 && full.grown == 0
    @test L.evalSlots[1].stage === :solved && definiteness(L, 1) === :verified
    @test L.evalSlots[2].stage === :assembled
    @test within(certificates(L, 1).energy, 1e-2) rtol = 1e2 * tol
    # Past the wall everywhere, at capacity: no slot to choose the weakest.
    setMultipliers!(L, 1, trial)
    solved!(L, 1)
    @test_throws ArgumentError observeWall!(L, 1;
                                            direction = B.to(rnd(rng, T, n)))
end

DEBUGGING &&
@testset "re-centring at eigenvector sources: the log barrier's weights, \
          and the majorizer tangent" begin
    # A_λ diagonal: eigenvector sources, μₖ² = rθₖ, slack zero, and the
    # majorizer's value and derivative the log barrier's at the anchor.
    n = 6
    d = [0.5, 0.8, 1.5, 3.0, 4.0, 5.0]
    objective = Quadratic(n; D = d)
    family = DiagonalFamily(zeros(n), zeros(n), ones(n); label = :equality)
    L = Lagrangian(objective, family; multipliers = [0.1], evalSlots = 1,
                   wallCapacity = 3)
    foreach(k -> addWallSource!(L, Float64.(1:n .== k)), 1:3)
    solved!(L, 1)
    bm = attach!(L; budget = 0.3, memoryCapacity = 5, slack = true)
    recentreWalls!(L, 1)
    ℓ = d[1:3] .+ 0.1
    μ = wallSources(L)[2]
    @test sort(μ .^ 2) ≈ 0.1 .* ℓ rtol = 1e-14
    @test abs(bm.slack) < 1e-14
    # The majorizer tangency: Tr(A_λ⁻¹S) against −r log det(PᴴA_λP) + const
    # along a ray of λ, value and derivative at the anchor (dense).
    S = (Ŵ = Array(wallSources(L)[1]); Ŵ * Diagonal(μ .^ 2) * Ŵ')
    P = Ŵ
    barrier(t) = tr((Diagonal(d .+ t)) \ S)
    logBarrier(t) = -0.1 * logdet(P' * Diagonal(d .+ t) * P)
    h = 1e-6
    @test barrier(0.1) ≈ 0.3 rtol = 1e-14
    @test (barrier(0.1 + h) - barrier(0.1 - h)) / 2h ≈
          (logBarrier(0.1 + h) - logBarrier(0.1 - h)) / 2h rtol = 1e-7
    @test all(t -> barrier(t) >= logBarrier(t) - logBarrier(0.1) + 0.3 - 1e-12,
              range(-0.4, 3; length = 50))
end

DEBUGGING &&
@testset "truncation: the dropped outer products, point errors and energy \
          exactly ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(505)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 7
    L, _, _ = wallInstance(rng, T, B.to; n, K = 2)
    # A third source nearly the sum of the first two: one small σ.
    Ŵ = Array(wallSources(L)[1])
    addWallSource!(L, B.to(Ŵ[:, 1] + Ŵ[:, 2] + 1e-3 * rnd(rng, T, n)))
    solved!(L, 1)
    definiteCheck!(L, 1)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 7,
                      feasTolerance = 1e-30, gapTolerance = 1e-30)
    recentreWalls!(L, 1)
    report = deflationReport(L, 1)
    Y = scaledFields(L, 1)
    σ² = eigvals(Hermitian(Y' * Y))
    @test report.σ .^ 2 ≈ σ² rtol = 1e-8 atol = 1e2 * tol * σ²[end]
    @test report.tail == 0 && report.sources == [0, 0, 0]
    # Each candidate's error column and energy, against the rotated fields.
    V = report.coefficients
    Yc = Y * V
    E = zeros(RealT, n, 4)
    worst = zeros(RealT, 3)
    for f in eachindex(L.families)
        count_ = L.families[f].count
        Ef = Array(errors!(B.to(zeros(RealT, count_, 4)), L, 1, f;
                           fields = B.to(Matrix{T}(Yc))))
        worst .= max.(worst, vec(maximum(abs, Ef[:, 2:4]; dims = 1)))
    end
    @test report.errors ≈ worst rtol = 1e2 * tol
    G, _, _ = wallGrams(L, 1)
    μ = wallSources(L)[2]
    @test report.energy ≈ real.(diag(V' * (μ .* G .* transpose(μ)) * V)) rtol =
        1e2 * tol
    @test within(sum(report.energy), certificates(L, 1).energy) rtol = 1e2 * tol
    # The gap term's move when the smallest goes, against two certificates.
    gap = certificates(L, 1).gap
    # Tolerances that drop exactly the smallest: the effects, exactly.
    bm2 = attach!(L; budget = 1e-2, memoryCapacity = 7,
                       feasTolerance = (report.cumulativeErrors[1] +
                                        report.cumulativeErrors[2]) / 2,
                       gapTolerance = 1e10)
    Z = Y * Y'
    errorsBefore = [Array(errors!(B.to(zeros(RealT, L.families[f].count, 4)),
                                  L, 1, f)) for f in eachindex(L.families)]
    dropped = truncateWalls!(L, 1)
    @test dropped.tail == 1 && length(wallSources(L)[2]) == 2
    Y1 = scaledFields(L, 1)
    @test within(opnorm(Z - Y1 * Y1'), σ²[1]) rtol = 1e-6
    # The point errors move by the dropped column, each family's.
    for f in eachindex(L.families)
        count_ = L.families[f].count
        after = Array(errors!(B.to(zeros(RealT, count_, 3)), L, 1, f))
        Ef = Array(errors!(B.to(zeros(RealT, count_, 2)), L, 1, f;
                           fields = B.to(Matrix{T}(Yc[:, 1:1]))))
        @test sum(after[:, 2:3]; dims = 2) ≈
              sum(errorsBefore[f][:, 2:4]; dims = 2) - Ef[:, 2:2] rtol =
            1e-6 atol = 1e2 * tol * maximum(abs, errorsBefore[f])
    end
    @test within(certificates(L, 1).energy,
                 sum(report.energy[2:3])) rtol = 1e2 * tol
    @test within(certificates(L, 1).gap - gap, report.gap[1]) rtol = 1e-6 atol =
        1e3 * tol * abs(gap)
    # The memory follows: EC = Ŵ.
    E = bm2.memory[:, 1:bm2.columns]
    @test E * bm2.coordinates[1:bm2.columns, :] ≈
          Array(wallSources(L)[1]) atol = 1e2 * tol
    # rotate = false: the candidates are the sources.
    single = deflationReport(L, 1; rotate = false)
    @test sort(single.sources) == [1, 2]
end

DEBUGGING &&
@testset "the truncation's allowance, a switch: off by default; on a \
          program of value 0 the floor and the fields' share drop what \
          lies beyond the dense face ($(B.name), $T)" for B in BACKENDS,
                                                          T in B.eltypes
    # The option: off by default, and its values and parameters checked.
    @test BarrierOptions(budget = 1).allowance === :dual
    refused(; options...) =
        @test_throws ArgumentError BarrierOptions(; budget = 1, options...)
    refused(allowance = :energy)
    refused(allowance = :floor)
    refused(dualFloor = 1)
    refused(allowance = :floor, dualFloor = -1)
    refused(allowance = :floor, dualFloor = Inf)
    refused(allowance = :field)
    refused(fieldTolerance = 1e-6)
    refused(allowance = :floor, dualFloor = 1, fieldTolerance = 1e-6)
    refused(allowance = :field, fieldTolerance = 1)
    refused(allowance = :field, fieldTolerance = -1e-6)
    refused(allowance = :field, fieldTolerance = NaN)
    # A Max-Cut relaxation shifted to the value 0, at multipliers inside
    # the wall. The dense face, from the data alone: the eigenvectors of
    # diag(λ) − W below its spectrum's gap, three of them.
    n, K, face = 12, 5, 3
    _, _, W = maxCutInstance(Xoshiro(3), n)
    value, _ = denseSDPDual(W)
    _, λ = denseSDPDual(W; tEnd = 1e-9)
    θ, N = eigen(Symmetric(Diagonal(λ) - W))
    @test 0 < 1e6 * θ[face] < θ[face+1]
    N = N[:, 1:face]
    onFace(Y) = [sum(abs2, N' * y) / sum(abs2, y) for y in eachcol(Y)]
    # Five sources whose fields span the face and two directions beyond
    # it, at equal shares of a budget that puts the face's fields at
    # square norms of order one: the model at a solve's end.
    feas, gap = 1e-6, 1e-7
    options = (; budget = K * θ[face], memoryCapacity = 10,
               feasTolerance = feas, gapTolerance = gap)
    L, a = shiftedCut(Xoshiro(41), T, B.to, W, λ, value; K)
    bm = attach!(L; options...)
    @test bm.options.allowance === :dual && bm.options.dualFloor == 0 &&
          bm.options.fieldTolerance == 0
    recentreWalls!(L, 1)
    reportWith(L; changes...) = (attach!(L; options..., changes...);
                                 deflationReport(L, 1))
    # Off: the two candidates beyond the face are scanned first and move
    # no point error past ε_feas, and the allowance ε_gap|D| refuses them,
    # |D| being of the order of the sources' energy.
    off = deflationReport(L, 1)
    @test (onFace(scaledFields(L, 1) * off.coefficients) .< 0.5) ==
          [true, true, false, false, false]
    @test off.cumulativeErrors[2] < feas / 100 < feas < off.errors[3]
    @test off.dual < 10 * certificates(L, 1).energy
    @test off.cumulativeEnergy[1] > 1e3 * gap * off.dual
    @test off.tail == 0
    # The same sources on the same program at its own value, the SDP's:
    # the rule as it is drops the two.
    control, _ = shiftedCut(Xoshiro(41), T, B.to, W, λ, 0.0; K)
    attach!(control; options...)
    recentreWalls!(control, 1)
    @test deflationReport(control, 1).tail == 2
    # A floor under |D|, at the program's scale, does on the program of
    # value 0 what the rule does on the control; a floor of 0 is the rule
    # as it is.
    @test reportWith(L; allowance = :floor, dualFloor = value).tail == 2
    @test reportWith(L; allowance = :floor, dualFloor = 0).tail == 0
    # The fields' share of the moment's trace: at the experiment's two
    # thresholds the two candidates beyond the face go and none of it,
    # whose fields the point errors' test holds whatever τ; around the
    # candidates' shares the tail is the dense rule's.
    dense = fieldTail(L, a, 1e-6, feas)
    @test dense.tail == 2 && dense.shares[2] < 1e-8 < 1e-2 < dense.shares[3]
    one = sqrt(dense.shares[1] * (dense.shares[1] + dense.shares[2]))
    for (τ, tail) in ((1e-6, 2), (1e-4, 2), (0.5, 2), (one, 1),
                      (dense.shares[1] / 4, 0), (0, 0))
        report = reportWith(L; allowance = :field, fieldTolerance = τ)
        @test report.tail == tail == fieldTail(L, a, τ, feas).tail
        @test count(onFace(scaledFields(L, 1) *
                           report.coefficients[:, 1:tail]) .>= 0.5) == 0
    end
    # Without the point errors' test a share of a half takes two fields of
    # the face: that test is what holds them at a loose τ.
    loose = reportWith(L; allowance = :field, fieldTolerance = 0.5,
                       feasTolerance = 1e10)
    @test loose.tail == fieldTail(L, a, 0.5, 1e10).tail > 2
    # The equal share: with the two sources beyond the face at a hundredth
    # of their magnitudes, as within an inner solve, their fields as they
    # are pass a threshold that their fields at an equal share do not.
    μ = copy(wallSources(L)[2])
    μ[onFace(scaledFields(L, 1)) .< 0.5] ./= 100
    setWallMagnitudes!(L, μ)
    low = fieldTail(L, a, dense.shares[1] / 4, feas)
    @test sum(low.shares[1:2]) < dense.shares[1] / 400 &&
          low.equalShares[1] > dense.shares[1] / 2 && low.tail == 0
    @test reportWith(L; allowance = :field,
                     fieldTolerance = dense.shares[1] / 4).tail == 0
    @test reportWith(L; allowance = :field, fieldTolerance = 1e-6).tail ==
          2 == fieldTail(L, a, 1e-6, feas).tail
    # The truncation under the rule: the two go, and the fields kept are
    # the face.
    @test truncateWalls!(L, 1).tail == 2 && length(wallSources(L)[2]) == face
    kept = Matrix(qr(scaledFields(L, 1)).Q)[:, 1:face]
    @test opnorm(N - kept * (kept' * N)) < 1e-6
    # A pack of p constituents holds p shares: its square norm at an equal
    # share is p·r/ρ; a field of norm zero stays zero, and one whose
    # energy is not positive stays as it is.
    RealT = real(T)
    model = barrierModel(L)
    model.states[1] = Quadratics._WallState(2, model.states[1].constituents,
                                            false)
    r = barrierBudget(L) / (face + 1)
    @test Quadratics._equalShareSquares(
        model, RealT[2, 3, 0, 5], RealT[1, 6, 0, -1], [1, 0, 2, 3]) ≈
          [2 * r * 4, r * 9 / 6, 0, 25]
end

DEBUGGING &&
@testset "packing: exact on decoupled blocks; on coupled ones the gradient \
          kept at the anchor and the value offset by the objective's \
          pairing ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(506)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    m = 4
    λAnchor = [9.0, 8.0]
    # Two blocks with constraints of their own.
    families = [DiagonalFamily{T}(zeros(m), fill(1 // 2, m), ones(m);
                                  label = :equality, into = [b])
                for b in 1:2]
    function build(objective, sources)
        built = Lagrangian(B.to(objective), families; multipliers = λAnchor,
                           evalSlots = 1, wallCapacity = 2)
        foreach(w -> addWallSource!(built, B.to(w); μ = norm(w)), sources)
        solved!(built, 1)
        definiteCheck!(built, 1)
        return built
    end
    at(Lx, λ) = (setMultipliers!(Lx, 1, vcat(λ, [0.0, 0.0])); assemble!(Lx, 1);
                 solve!(Lx, 1); Lx)
    # Fields on separate blocks, and their sources at the anchor λAnchor:
    # w = A_λAnchor y. A decoupled objective keeps the fields apart at every λ,
    # a coupled one (a factor group across the blocks) only at λAnchor.
    y₁ = vcat(rnd(rng, T, m), zeros(T, m))
    y₂ = vcat(zeros(T, m), rnd(rng, T, m))
    decoupled = Quadratic{T}(2m; D = rand(rng, 2m) .+ 1, b = rnd(rng, T, 2m),
                             blockSizes = [m, m])
    coupled = Quadratic{T}(2m; D = rand(rng, 2m) .+ 1, b = rnd(rng, T, 2m),
                           blockSizes = [m, m],
                           lowRank = LowRank(rnd(rng, T, 2m), T(0), 0.5))
    for (objective, exact) in ((decoupled, true), (coupled, false))
        AAnchor = denseA(build(objective, []), 1)
        sources = [AAnchor * y₁, AAnchor * y₂]
        L = build(objective, sources)
        @test scaledFields(L, 1) ≈ hcat(y₁, y₂) rtol = 1e2 * tol
        bm = attach!(L; budget = 1e-2, memoryCapacity = 5)
        report = packingReport(L, 1)
        A₀ = Matrix(applyA(adapt(Array, objective), Matrix{T}(I, 2m, 2m)))
        offset = 2 * real(y₁' * A₀ * y₂)
        @test report.pairings[1, 2] <= 1e2 * tol * norm(y₁) * norm(y₂)
        @test abs(report.gap[1, 2]) <= 1e2 * tol * norm(y₁) * norm(y₂) *
                                       opnorm(AAnchor)
        @test within(report.valueOffsets[1, 2], offset) rtol = 1e-8 atol =
            1e2 * tol * opnorm(A₀) * norm(y₁) * norm(y₂)
        # The penalized dual moves by 2Re(w₁ᴴA⁻¹w₂) = 2Re(y₁ᴴA_λAnchory₂), which
        # is the objective's pairing when the constraints' vanish.
        @test within(report.energyOffsets[1, 2], offset) rtol = 1e-8 atol =
            1e2 * tol * opnorm(AAnchor) * norm(y₁) * norm(y₂)
        @test !report.graph[1, 2] && report.packable == 1 &&
              report.colours[1] == report.colours[2]
        before = certificates(L, 1)
        g = gradient!(zeros(RealT, 4), L, 1)
        packWalls!(L, 1)
        @test length(wallSources(L)[2]) == 1 &&
              barrierReport(L).packSizes == [2]
        after = certificates(L, 1)
        scale = abs(before.penalizedDual) + before.energy
        @test within(after.penalizedDual - before.penalizedDual, offset) atol =
            1e2 * tol * scale
        # At the anchor the gradient is unchanged: the trajectory, to first
        # order.
        @test gradient!(zeros(RealT, 4), L, 1) ≈ g rtol = 1e2 * tol atol =
            1e2 * tol * norm(g)
        if exact
            # Decoupled: the packed source and the two apart agree at every
            # λ, value and gradient.
            W = Array(wallSources(L)[1]) .* transpose(wallSources(L)[2])
            apart = build(objective, sources)
            packed = build(objective, [W[:, 1]])
            for λ in ([7.5, 8.5], [10.0, 6.0])
                at(apart, λ)
                at(packed, λ)
                ga = gradient!(zeros(RealT, 4), apart, 1)
                @test gradient!(zeros(RealT, 4), packed, 1) ≈ ga rtol =
                    1e2 * tol atol = 1e2 * tol * norm(ga)
                @test within(certificates(packed, 1).penalizedDual,
                             certificates(apart, 1).penalizedDual) rtol =
                    1e2 * tol
            end
        end
        # Re-centring gives the pack two shares: all of R⋆.
        recentreWalls!(L, 1)
        G, _, _ = wallGrams(L, 1)
        @test within(wallSources(L)[2][1]^2 * real(G[1, 1]), 1e-2) rtol = tol
    end
    # Fields that overlap on a block interact: no pack.
    L = build(decoupled, [vcat(rnd(rng, T, m), zeros(T, m)),
                          vcat(rnd(rng, T, m), zeros(T, m))])
    bm = attach!(L; budget = 1e-2, memoryCapacity = 5)
    report = packingReport(L, 1)
    @test report.graph[1, 2] && report.colours[1] != report.colours[2]
    @test packWalls!(L, 1).packable == 0 && length(wallSources(L)[2]) == 2
end

DEBUGGING &&
@testset "a pack dissolved at its blind spot, its constituents returned \
          ($(B.name))" for B in REAL_BACKENDS
    rng = Xoshiro(513)
    m = 4
    families = [DiagonalFamily(zeros(m), fill(0.5, m), ones(m);
                               label = :equality, into = [b]) for b in 1:2]
    objective = Quadratic(2m; D = rand(rng, 2m) .+ 1, b = randn(rng, 2m),
                          blockSizes = [m, m])
    L = Lagrangian(B.to(objective), families; multipliers = [9.0, 8.0],
                   evalSlots = 1, wallCapacity = 3)
    w₁ = vcat(randn(rng, m), zeros(m))
    w₂ = vcat(zeros(m), randn(rng, m))
    addWallSource!(L, B.to(w₁); μ = 0.3)
    addWallSource!(L, B.to(w₂); μ = 0.2)
    solved!(L, 1)
    definiteCheck!(L, 1)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6)
    recentreWalls!(L, 1)
    packWalls!(L, 1)
    @test barrierReport(L).packSizes == [2]
    # A direction in the constituents' span, orthogonal to the pack.
    pack = Array(wallSources(L)[1])[:, 1]
    u₁, u₂ = w₁ / norm(w₁), w₂ / norm(w₂)
    blind = (u₁ * dot(pack, u₂) - u₂ * dot(pack, u₁))
    @test abs(dot(blind, pack)) < 1e-12 * norm(blind)
    columns = bm.columns
    out = observeWall!(L, 1; direction = B.to(blind))
    @test out.dissolved == 1 && !out.appended && bm.columns == columns
    Ŵ = Array(wallSources(L)[1])
    @test size(Ŵ, 2) == 3 && barrierReport(L).packSizes == [1, 1, 1]
    # The constituents are back, with the crash direction, all fresh.
    @test abs(dot(Ŵ[:, 1], u₁)) ≈ 1 || abs(dot(Ŵ[:, 1], u₂)) ≈ 1
    @test all(st -> st.fresh, bm.states) && all(iszero, wallSources(L)[2])
    E = bm.memory[:, 1:bm.columns]
    @test E * bm.coordinates[1:bm.columns, :] ≈ Ŵ atol = 1e-12
    solve!(L, 1)
    recentreWalls!(L, 1; only = :new)
    G, _, _ = wallGrams(L, 1)
    @test wallSources(L)[2] .^ 2 .* real.(diag(G)) ≈ fill(1e-2 / 3, 3) rtol =
        1e-12
    # A crash along the pack itself would not have dissolved it, nor one
    # along a constituent: the pack sees each constituent's direction as
    # the constituent would, whatever its weight in the pack. Such a wall is
    # one the barrier sees already.
    function packedPair()
        L2 = Lagrangian(B.to(objective), families; multipliers = [9.0, 8.0],
                        evalSlots = 1, wallCapacity = 3)
        addWallSource!(L2, B.to(w₁); μ = 0.3)
        addWallSource!(L2, B.to(w₂); μ = 0.2)
        solved!(L2, 1)
        definiteCheck!(L2, 1)
        bm2 = attach!(L2; budget = 1e-2, memoryCapacity = 6)
        recentreWalls!(L2, 1)
        packWalls!(L2, 1)
        return L2, bm2
    end
    L2, bm2 = packedPair()
    along = Array(wallSources(L2)[1])[:, 1]
    # The pack's coefficients on its constituents: ĉ = a₁u₁ + a₂u₂, unequal.
    a = Quadratics._packWeights(bm2.states[1].constituents,
                                bm2.coordinates[:, 1])
    @test sort(abs.(a)) ≈ sort(abs.([dot(u₁, along), dot(u₂, along)])) rtol =
        1e-10
    @test abs(abs2(a[1]) - abs2(a[2])) > 0.01
    coordinates(v) = (x = zeros(size(bm2.coordinates, 1));
                      x[1:bm2.columns] .= bm2.memory[:, 1:bm2.columns]' * v; x)
    for (direction, blindWeight, coverage) in
        ((along, 0, 1), (u₁, 0, 1), (u₂, 0, 1), (blind ./ norm(blind), 1, 0))
        @test Quadratics._blindWeight(bm2, 1, coordinates(direction)) ≈
              blindWeight atol = 1e-10
        @test Quadratics._coverage(bm2, L2, B.to(direction)) ≈ coverage atol =
            1e-10
    end
    @test observeWall!(L2, 1; direction = B.to(along)).dissolved == 0
    for u in (u₁, u₂)
        L2, bm2 = packedPair()
        out = observeWall!(L2, 1; direction = B.to(u))
        @test out.dissolved == 0 && barrierReport(L2).packSizes == [2, 1]
    end
end

DEBUGGING &&
@testset "a memory full of the packs' constituents: the largest pack \
          frozen ($(B.name))" for B in REAL_BACKENDS
    rng = Xoshiro(522)
    m = 3
    families = [DiagonalFamily(zeros(m), fill(0.5, m), ones(m);
                               label = :equality, into = [b]) for b in 1:3]
    objective = Quadratic(3m; D = rand(rng, 3m) .+ 1, b = randn(rng, 3m),
                          blockSizes = [m, m, m])
    sources = [vcat(zeros((b - 1) * m), randn(rng, m), zeros((3 - b) * m))
               for b in 1:3]
    crashes = [randn(rng, 3m) for _ in 1:2]
    # Three decoupled sources packed into one, then a crash beside it: the
    # memory (4 columns, reserve 1) holds the aggregate of rank 4.
    function packed(onFull)
        L = Lagrangian(B.to(objective), families;
                       multipliers = [9.0, 8.0, 7.0], evalSlots = 1,
                       wallCapacity = 3)
        foreach(w -> addWallSource!(L, B.to(w); μ = 0.2), sources)
        solved!(L, 1)
        definiteCheck!(L, 1)
        bm = attach!(L; budget = 1e-2, memoryCapacity = 4, reserve = 1,
                     onFull)
        recentreWalls!(L, 1)
        packWalls!(L, 1)
        out = observeWall!(L, 1; direction = B.to(crashes[1]))
        solve!(L, 1)
        recentreWalls!(L, 1; only = :new)
        return L, bm, out
    end
    L, bm, out = packed(:replaceWeakest)
    @test out.appended && out.frozen == 0 && bm.columns == 4
    @test barrierReport(L).packSizes == [3, 1]
    # The next crash: the aggregate alone fills the memory, so the pack
    # forgets its constituents, keeps its share, and the memory keeps the
    # sources exactly.
    out = @test_logs (:warn, r"packs' constituents") match_mode = :any (
        observeWall!(L, 1; direction = B.to(crashes[2])))
    @test out.frozen == 1 && out.appended && out.dissolved == 0
    @test bm.columns == 4 && size(bm.states[1].constituents, 2) == 0
    @test barrierReport(L).packSizes == [3, 1, 1]
    Ŵ = Array(wallSources(L)[1])
    @test bm.memory[:, 1:4] * bm.coordinates[1:4, :] ≈ Ŵ atol = 1e-12
    solve!(L, 1)
    recentreWalls!(L, 1; only = :new)
    G, _, _ = wallGrams(L, 1)
    @test wallSources(L)[2] .^ 2 .* real.(diag(G)) ≈
          [3, 1, 1] .* (1e-2 / 5) rtol = 1e-10
    # A frozen pack stands for itself: never dissolved, packed whole.
    @test Quadratics._constituentsOf(bm, 1) == bm.coordinates[:, 1:1]
    # With onFull = :error the same crash throws.
    L, bm, _ = packed(:error)
    @test_throws ArgumentError observeWall!(L, 1;
                                            direction = B.to(crashes[2]))
    @test_throws ArgumentError attach!(L; budget = 1, reserve = 0)
end

DEBUGGING &&
@testset "the proactive rank-up: a cluster beyond K brings the memory's \
          bottom direction in" begin
    n = 8
    e(k) = Float64.(1:n .== k)
    triple = [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0]
    d = vcat([1e-3, 2e-3, 3e-3], [10.0, 11, 12, 13, 14])
    objective = Quadratic(n; D = d)
    coupling = ScalarConstraint(Quadratic(n; lowRank = LowRank(
        Matrix(1.0I, n, 3), triple)); label = :equality)
    L = Lagrangian(objective, coupling; multipliers = [0.0], evalSlots = 2,
                   wallCapacity = 3)
    addWallSource!(L, e(1) + e(3))
    addWallSource!(L, e(2) - e(3))
    bm = attach!(L; budget = 1.0, memoryCapacity = 6, proactive = true)
    # The memory holds directions beyond the sources: the third level, and
    # a far one.
    Quadratics._absorb!(bm, e(1) + e(2) + e(3) ./ sqrt(3), :crash)
    Quadratics._absorb!(bm, e(8), :crash)
    solved!(L, 1)
    setMultipliers!(L, 2, [8e-4, 0.0])
    solved!(L, 2)
    μ₀ = copy(wallSources(L)[2])
    @test observeStep!(L, 1, 2) == 3
    # The bottom Ritz direction of the memory outside the sources, a fresh
    # source with no magnitude yet: the cluster's third level, not e₈.
    Ŵ = Array(wallSources(L)[1])
    @test size(Ŵ, 2) == 3 && bm.states[3].fresh && wallSources(L)[2][3] == 0
    @test abs(Ŵ[8, 3]) < 1e-12
    @test norm(Ŵ[1:3, 3]) ≈ 1
    # The other shares shrank by 2/3, as at a crash.
    @test wallSources(L)[2][1:2] ≈ sqrt(2 / 3) .* μ₀ rtol = 1e-14
end

DEBUGGING &&
@testset "the budgeted colouring: proper, and within the budgets" begin
    rng = Xoshiro(507)
    for _ in 1:20
        K = 8
        pairings = rand(rng, K, K)
        pairings = (pairings + pairings') / 2
        gap = zeros(K, K)
        graph = [k != l && pairings[k, l] > 0.6 for k in 1:K, l in 1:K]
        colours = Quadratics._budgetedColouring(graph, pairings, gap, 1:K,
                                                1.0, 1.0)
        for c in unique(colours)
            members = findall(==(c), colours)
            @test !any(graph[k, l] for k in members, l in members)
            @test sum(pairings[k, l] for k in members, l in members
                      if k < l; init = 0.0) <= 1.0
        end
    end
    # Vertices outside the candidates keep colours of their own.
    colours = Quadratics._budgetedColouring(falses(3, 3), zeros(3, 3),
                                            zeros(3, 3), [1, 2], 1.0, 1.0)
    @test colours[1] == colours[2] != colours[3]
end

DEBUGGING &&
@testset "crashes: the memory, the rank-up and its shares, the capacity \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(508)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 9
    L, _, _ = wallInstance(rng, T, B.to; n, K = 2, capacity = 3)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6, reserve = 2)
    recentreWalls!(L, 1)
    w = rnd(rng, T, n)
    out = observeWall!(L, 1; direction = B.to(w))
    @test out.appended && out.replaced == 0 && bm.columns == 3
    @test wallSources(L)[2][3] == 0 && L.evalSlots[1].stage === :assembled
    @test Array(wallSources(L)[1])[:, 3] ≈ w / norm(w) rtol = tol
    solve!(L, 1)
    recentreWalls!(L, 1; only = :new)
    G, _, _ = wallGrams(L, 1)
    μ = wallSources(L)[2]
    # The rank-up shrank the shares by 2/3: the energy sums to R⋆ again.
    @test μ .^ 2 .* real.(diag(G)) ≈ fill(RealT(1e-2) / 3, 3) rtol = 1e2 * tol
    E = bm.memory[:, 1:bm.columns]
    @test E * bm.coordinates[1:bm.columns, :] ≈
          Array(wallSources(L)[1]) atol = 1e2 * tol
    # At capacity with nothing to compact, :error throws, and
    # :replaceWeakest replaces, with the alert.
    definiteCheck!(L, 1)
    attach!(L; budget = 1e-2, memoryCapacity = 6, onFull = :error)
    recentreWalls!(L, 1)
    @test_logs (@test_throws ArgumentError observeWall!(
        L, 1; direction = B.to(rnd(rng, T, n))))
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6)
    recentreWalls!(L, 1)
    out = @test_logs (:warn, r"at capacity") match_mode = :any observeWall!(
        L, 1; direction = B.to(rnd(rng, T, n)))
    @test out.replaced in 1:3 && length(wallSources(L)[2]) == 3
    @test bm.warned
    # A direction in the memory's span is not appended.
    solve!(L, 1)
    recentreWalls!(L, 1; only = :new)
    definiteCheck!(L, 1)
    Ŵ = Array(wallSources(L)[1])
    columns = bm.columns
    removeWallSource!(L, 3)                      # without the model
    out = observeWall!(L, 1; direction = B.to(Ŵ[:, 3]))
    @test !out.appended && bm.columns == columns
    @test_throws ArgumentError observeWall!(L, 1; direction = nothing)
end

DEBUGGING &&
@testset "a full model: its compaction try, then growth, then the alert \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(531)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    # Sources on decoupled blocks, at capacity. Between inner solves the
    # consolidation packs nothing; at a wall direction the full model's
    # compaction try packs them, and the direction takes the room, without
    # a word.
    m = 4
    families = [DiagonalFamily{T}(zeros(m), fill(1 // 2, m), ones(m);
                                  label = :equality, into = [b])
                for b in 1:2]
    objective = Quadratic{T}(2m; D = rand(rng, 2m) .+ 1, b = rnd(rng, T, 2m),
                             blockSizes = [m, m])
    L = Lagrangian(B.to(objective), families; multipliers = [9.0, 8.0],
                   evalSlots = 1, wallCapacity = 2)
    addWallSource!(L, B.to(vcat(rnd(rng, T, m), zeros(T, m))); μ = 0.3)
    addWallSource!(L, B.to(vcat(zeros(T, m), rnd(rng, T, m))); μ = 0.2)
    solved!(L, 1)
    definiteCheck!(L, 1)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 5)
    recentreWalls!(L, 1)
    @test consolidateWalls!(L, 1).packing === nothing &&
          length(wallSources(L)[2]) == 2
    out = @test_logs observeWall!(L, 1; direction = B.to(rnd(rng, T, 2m)))
    @test out.consolidated.packing.packable == 1
    @test out.replaced == 0 && out.grown == 0 && !bm.warned
    r = barrierReport(L)
    @test r.packSizes == [2, 1] && r.replacements == 0 && r.growths == 0
    # With pack = true the consolidation packs between inner solves too.
    L = Lagrangian(B.to(objective), families; multipliers = [9.0, 8.0],
                   evalSlots = 1, wallCapacity = 2)
    addWallSource!(L, B.to(vcat(rnd(rng, T, m), zeros(T, m))); μ = 0.3)
    addWallSource!(L, B.to(vcat(zeros(T, m), rnd(rng, T, m))); μ = 0.2)
    solved!(L, 1)
    definiteCheck!(L, 1)
    attach!(L; budget = 1e-2, memoryCapacity = 5)
    recentreWalls!(L, 1)
    @test consolidateWalls!(L, 1; pack = true).packing.packable == 1 &&
          barrierReport(L).packSizes == [2]

    # Coupled sources at capacity: nothing to compact.
    n = 9
    function coupled(; options...)
        Lc, _, _ = wallInstance(rng, T, B.to; n, K = 3, capacity = 3)
        model = attach!(Lc; budget = 1e-2, memoryCapacity = 6, options...)
        recentreWalls!(Lc, 1)
        return Lc, model
    end
    crash!(Lc) = observeWall!(Lc, 1; direction = B.to(rnd(rng, T, n)))
    again!(Lc) = (solve!(Lc, 1); recentreWalls!(Lc, 1; only = :new);
                  definiteCheck!(Lc, 1))
    shares(Lc) = wallSources(Lc)[2] .^ 2 .* real.(diag(wallGrams(Lc, 1)[1]))
    # Without growth the model alerts the program, once, and replaces its
    # weakest source each time; the report counts the replacements.
    L, bm = coupled()
    out = @test_logs (:warn, r"made room.*Grow the model"s) crash!(L)
    @test out.replaced in 1:3 && out.grown == 0
    @test out.consolidated.truncation.tail == 0
    @test bm.warned && barrierReport(L).replacements == 1
    again!(L)
    out = @test_logs crash!(L)
    @test out.replaced in 1:3 && barrierReport(L).replacements == 2
    # The alert is withdrawn once K is below the capacity, and given again
    # the next time the model is full.
    again!(L)
    removeWallSource!(L, 1)
    out = @test_logs crash!(L)
    @test out.replaced == 0 && !bm.warned
    again!(L)
    @test_logs (:warn, r"at capacity") crash!(L)
    @test barrierReport(L).replacements == 3
    # With onFull = :error the full model throws, without the alert.
    L, bm = coupled(onFull = :error)
    @test_logs (@test_throws ArgumentError crash!(L))

    # With a growth limit the model grows instead: the capacity doubles, up
    # to the limit, the memory in proportion (at most n columns), with a
    # note in the log, and nothing is replaced: the sources, the anchor's
    # fields and its certificates are those before.
    L, bm = coupled(growthLimit = 5)
    before = certificates(L, 1)
    Ŵ₀, Y₀ = Array(wallSources(L)[1]), Array(moments(L, 1)[2])
    out = @test_logs (:info, r"grown to wallCapacity = 5") crash!(L)
    @test out.grown == 5 && out.replaced == 0 && !bm.warned
    @test out.consolidated.truncation.tail == 0
    r = barrierReport(L)
    @test r.wallCapacity == 5 && r.memoryCapacity == 9 && r.sources == 4
    @test r.growths == 1 && r.replacements == 0
    @test Array(wallSources(L)[1])[:, 1:3] == Ŵ₀
    @test Array(moments(L, 1)[2])[:, 1:3] == Y₀
    again!(L)
    @test shares(L) ≈ fill(RealT(1e-2) / 4, 4) rtol = 1e2 * tol
    @test within(certificates(L, 1).rawDual, before.rawDual) rtol = 1e2 * tol
    # At the limit the model is full for good, and the alert says so.
    @test (@test_logs crash!(L)).grown == 0
    again!(L)
    out = @test_logs (:warn, r"growthLimit = 5 is reached") crash!(L)
    @test out.replaced in 1:5 && out.grown == 0 &&
          barrierReport(L).replacements == 1
    # The update at a wall grows the model alike.
    L, bm = coupled(growthLimit = 6)
    trial = multipliers(L, 1)
    trial[1] = -3
    setMultipliers!(L, 2, trial)
    assemble!(L, 2)
    solve!(L, 2)
    update = @test_logs (:info, r"grown to wallCapacity = 6") (
        updateBarrier!(L, 2))
    @test update.wall && !update.covered && update.grown == 6 &&
          update.replaced == 0 && update.anchor == 1
    @test shares(L) ≈ fill(RealT(1e-2) / 4, 4) rtol = 1e2 * tol
    # A limit beyond n − reserve stops there: 3 → 6 → 7 sources for n = 9
    # and a reserve of 2, and then the alert says that the model cannot
    # grow.
    L, bm = coupled(growthLimit = 100)
    @test (@test_logs (:info, r"wallCapacity = 6") crash!(L)).grown == 6
    for _ in 1:2
        again!(L)
        @test (@test_logs crash!(L)).grown == 0
    end
    again!(L)
    @test (@test_logs (:info, r"wallCapacity = 7") crash!(L)).grown == 7
    again!(L)
    out = @test_logs (:warn, r"It cannot grow") crash!(L)
    @test out.replaced in 1:7 && barrierReport(L).growths == 2
    # At a slot past the wall nothing can be compacted or chosen: the model
    # grows where it may, and else the call throws.
    L, bm = coupled(growthLimit = 4)
    setMultipliers!(L, 1, trial)
    solved!(L, 1)
    @test definiteness(L, 1) === :violated
    out = @test_logs (:info, r"grown") crash!(L)
    @test out.grown == 4 && out.consolidated === nothing
    @test_throws ArgumentError crash!(L)
end

DEBUGGING &&
@testset "growing the room for wall sources keeps the sources, the fields \
          and the model ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    RealT = real(T)
    n = 9
    # Without a model: a Lagrangian grown from two sources' room to four,
    # against one built with that room, the same data, to the last bit.
    L, _, _ = wallInstance(Xoshiro(532), T, B.to; n, K = 2, capacity = 2)
    reference, _, _ = wallInstance(Xoshiro(532), T, B.to; n, K = 2,
                                   capacity = 4)
    w = rnd(Xoshiro(533), T, n)
    @test_throws ArgumentError addWallSource!(L, B.to(w))
    @test_throws ArgumentError growWalls!(L, 1)
    @test_throws ArgumentError growWalls!(L, 4; memoryCapacity = 6)
    before = certificates(L, 1)
    m₂ = length(multipliers(L, 1))
    g = gradient!(zeros(RealT, m₂), L, 1)
    Y = Array(moments(L, 1)[2])
    @test wallCapacity(L) == 2
    @test growWalls!(L, 4) === L
    @test wallCapacity(L) == 4 && wallCapacity(reference) == 4
    after = certificates(L, 1)
    @test L.evalSlots[1].stage === :solved && definiteness(L, 1) === :verified
    @test after.penalizedDual == before.penalizedDual &&
          after.energy == before.energy &&
          after.pointErrors == before.pointErrors
    @test Array(moments(L, 1)[2]) == Y && Array(after.fields.x) == Y
    @test gradient!(zeros(RealT, m₂), L, 1) == g
    @test growWalls!(L, 4) === L                      # nothing to grow
    for built in (L, reference)
        addWallSource!(built, B.to(w); μ = 0.25)
        solved!(built, 1)
    end
    @test Array(wallSources(L)[1]) == Array(wallSources(reference)[1])
    @test certificates(L, 1).penalizedDual ==
          certificates(reference, 1).penalizedDual
    @test Array(moments(L, 1)[2]) == Array(moments(reference, 1)[2])

    # With a model: its memory grows with the sources' room, in proportion
    # and at most to n columns, and keeps its directions, the sources'
    # coordinates and the shares.
    rng = Xoshiro(534)
    L, _, _ = wallInstance(rng, T, B.to; n, K = 3, capacity = 3)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6)
    recentreWalls!(L, 1)
    E₀ = bm.memory[:, 1:bm.columns]
    C₀ = bm.coordinates[1:bm.columns, :]
    before = certificates(L, 1)
    @test_throws ArgumentError growWalls!(L, 8)      # n − reserve = 7 at most
    @test_throws ArgumentError growWalls!(L, 4; memoryCapacity = 5)
    @test_throws ArgumentError growWalls!(L, 5; memoryCapacity = 6)
    @test_throws ArgumentError growWalls!(L, 5; memoryCapacity = 10)
    bm.warned = true                                 # as after an alert
    growWalls!(L, 5)
    r = barrierReport(L)
    @test barrierModel(L) === bm && !bm.warned
    @test r.wallCapacity == 5 && r.memoryCapacity == 9 && r.sources == 3
    @test size(bm.memory, 2) == 9 && size(bm.coordinates) == (9, 3)
    @test bm.memory[:, 1:bm.columns] == E₀ &&
          bm.coordinates[1:bm.columns, :] == C₀
    @test all(iszero, bm.memory[:, bm.columns+1:end])
    @test certificates(L, 1).penalizedDual == before.penalizedDual
    @test r.energies ≈ fill(1e-2 / 3, 3) rtol = 1e-10
    # The room is real: two more sources, no replacement and no alert.
    for K in 4:5
        out = @test_logs observeWall!(L, 1; direction = B.to(rnd(rng, T, n)))
        @test out.replaced == 0 && out.grown == 0
        solve!(L, 1)
        recentreWalls!(L, 1; only = :new)
        definiteCheck!(L, 1)
        @test length(wallSources(L)[2]) == K
    end
    E = bm.memory[:, 1:bm.columns]
    @test E * bm.coordinates[1:bm.columns, :] ≈ Array(wallSources(L)[1]) atol =
        1e5 * eps(RealT)
    # The memory alone can grow, and an embedding carries the capacities
    # the model has reached.
    growWalls!(L, 5; memoryCapacity = 9)
    embedded = embed(L, [n, 2], [1])
    re = barrierReport(embedded)
    @test re.wallCapacity == 5 && re.memoryCapacity == 9

    # A pack keeps its constituents through a growth: its blind spot still
    # dissolves it.
    m = 4
    families = [DiagonalFamily{T}(zeros(m), fill(1 // 2, m), ones(m);
                                  label = :equality, into = [b])
                for b in 1:2]
    objective = Quadratic{T}(2m; D = rand(rng, 2m) .+ 1, b = rnd(rng, T, 2m),
                             blockSizes = [m, m])
    L = Lagrangian(B.to(objective), families; multipliers = [9.0, 8.0],
                   evalSlots = 1, wallCapacity = 2)
    w₁ = vcat(rnd(rng, T, m), zeros(T, m))
    w₂ = vcat(zeros(T, m), rnd(rng, T, m))
    addWallSource!(L, B.to(w₁); μ = 0.3)
    addWallSource!(L, B.to(w₂); μ = 0.2)
    solved!(L, 1)
    definiteCheck!(L, 1)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 4)
    recentreWalls!(L, 1)
    packWalls!(L, 1)
    growWalls!(L, 4)
    @test barrierReport(L).packSizes == [2] &&
          size(bm.states[1].constituents) == (8, 2)
    pack = Array(wallSources(L)[1])[:, 1]
    u₁, u₂ = w₁ ./ norm(w₁), w₂ ./ norm(w₂)
    blind = u₁ .* dot(u₂, pack) .- u₂ .* dot(u₁, pack)
    out = observeWall!(L, 1; direction = B.to(blind))
    @test out.dissolved == 1 && barrierReport(L).packSizes == [1, 1, 1]
end

DEBUGGING &&
@testset "the memory's consolidation keeps the sources and ranks the rest \
          by Ritz values ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(509)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 10
    L, _, _ = wallInstance(rng, T, B.to; n, K = 2, capacity = 3)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 7, reserve = 2,
                      panelColumns = 2)
    recentreWalls!(L, 1)
    # Crash directions fill the memory beyond the sources.
    for _ in 1:4
        Quadratics._absorb!(bm, Quadratics._hostUnit(bm, L, rnd(rng, T, n)),
                            :crash)
    end
    @test bm.columns == 6
    E₀ = bm.memory[:, 1:bm.columns]
    report = consolidateMemory!(L, 1)
    @test report.kept == 2 && report.products == 4
    @test bm.columns == 5 && length(report.ritz) == 3
    E = bm.memory[:, 1:bm.columns]
    @test E' * E ≈ I atol = 1e2 * tol
    @test E * bm.coordinates[1:bm.columns, :] ≈
          Array(wallSources(L)[1]) atol = 1e2 * tol
    # The Ritz values: dense Rayleigh–Ritz of A_λ on the memory's part
    # orthogonal to the sources.
    A = denseA(L, 1)
    Ŵ = Array(wallSources(L)[1])
    Pw = Matrix(qr(Ŵ).Q)[:, 1:2]
    Eperp = E₀ - Pw * (Pw' * E₀)                 # rank 4: its range by SVD
    basis = svd(Eperp).U[:, 1:4]
    θ = eigvals(Hermitian(basis' * A * basis))
    @test report.ritz ≈ θ[1:3] rtol = 1e-8
    @test issorted(report.ritz) && barrierReport(L).outsideRitz ==
                                   report.ritz
    @test all(==(:ritz), bm.origins[3:5]) && all(==(:source), bm.origins[1:2])
    # The kept span contains the bottom Ritz directions.
    bottom = basis * eigen(Hermitian(basis' * A * basis)).vectors[:, 1:3]
    @test norm(bottom - E * (E' * bottom)) < 1e2 * tol
end

DEBUGGING &&
@testset "a coarser memory: ComplexF32 for a ComplexF64 Lagrangian" begin
    rng = Xoshiro(510)
    L, _, _ = wallInstance(rng, ComplexF64, identity; K = 3)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6,
                      memoryType = ComplexF32)
    recentreWalls!(L, 1)
    E = bm.memory[:, 1:bm.columns]
    @test eltype(E) === ComplexF32
    @test E * bm.coordinates[1:bm.columns, :] ≈
          ComplexF32.(Array(wallSources(L)[1])) atol = 1e-5
    out = observeWall!(L, 1; direction = rnd(rng, ComplexF64, 7))
    @test out.appended && bm.columns == 4
    @test_throws ArgumentError attach!(L; budget = 1.0,
                                            memoryType = Float64)
end

DEBUGGING &&
@testset "changes made without the model are adopted" begin
    rng = Xoshiro(511)
    L, _, _ = wallInstance(rng, Float64, identity; K = 2, capacity = 4)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 7)
    recentreWalls!(L, 1)
    addWallSource!(L, randn(rng, 7))
    recombineWallSources!(L, randn(rng, 3, 3))
    solved!(L, 1)
    recentreWalls!(L, 1)
    @test length(bm.states) == 3
    E = bm.memory[:, 1:bm.columns]
    @test E * bm.coordinates[1:bm.columns, :] ≈
          Array(wallSources(L)[1]) atol = 1e-12
    @test bm.changes == L.wallChanges
end

# =============================================================================
# The refresh and the budget in place
# =============================================================================

# The largest principal angle, in degrees, between the spans of the columns
# of X₁ and X₂, from orthonormal bases by QR: a dense reference.
function principalAngle(X₁, X₂)
    Q₁ = Matrix(qr(X₁).Q)[:, 1:size(X₁, 2)]
    Q₂ = Matrix(qr(X₂).Q)[:, 1:size(X₂, 2)]
    O = Q₁' * Q₂
    return Float64(acosd(clamp(sqrt(max(eigvals(Hermitian(O' * O))[1], 0)),
                               0, 1)))
end

DEBUGGING &&
@testset "the refresh: Rayleigh–Ritz over the memory and the fields, the \
          fields by products, equal shares ($(B.name), $T)" for B in BACKENDS,
                                                                 T in B.eltypes
    rng = Xoshiro(530)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    reported = max(tol, 1e-12)             # the report is in Float64
    n, K = 16, 3
    L, objective, families = wallInstance(rng, T, B.to; n, K, capacity = 4)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 12, panelColumns = 2)
    recentreWalls!(L, 1)
    # Directions that only the memory holds, and a second solved slot.
    for _ in 1:3
        Quadratics._absorb!(bm, Quadratics._hostUnit(bm, L, rnd(rng, T, n)),
                            :crash)
    end
    setMultipliers!(L, 2, multipliers(L, 1) .* 1.01)
    solved!(L, 2)
    A = denseA(L, 1)
    E₀ = bm.memory[:, 1:bm.columns]
    Ŵ₀, Ŷ₀ = Array(wallSources(L)[1]), Array(moments(L, 1)[2])
    changes, solves = L.wallChanges, L.evalSlots[1].solves
    @test bm.columns == 6
    report = refreshWalls!(L, 1)

    # K and the budget are kept; the shares are equal and sum to R⋆.
    Ŵ, μ = Array(wallSources(L)[1]), wallSources(L)[2]
    Ŷ = Array(moments(L, 1)[2])
    G, M, N = wallGrams(L, 1)
    @test report.sources == K == length(μ) && report.products == 6 + K
    @test barrierBudget(L) == RealT(1e-2)
    @test μ .^ 2 .* real.(diag(G)) ≈ fill(RealT(1e-2) / K, K) rtol = tol
    @test within(certificates(L, 1).energy, 1e-2) rtol = tol
    # The fields hold to the products' rounding, without a solve, and are
    # Ritz vectors: both Grams are diagonal.
    @test all(k -> norm(Ŵ[:, k]) ≈ 1, 1:K)
    @test norm(A * Ŷ - Ŵ) <= 1e2 * tol * opnorm(A) * norm(Ŷ)
    @test norm(M - Diagonal(diag(M))) <= 1e2 * tol * norm(M)
    @test norm(G - Diagonal(diag(G))) <= 1e2 * tol * norm(G)
    @test L.evalSlots[1].solves == solves
    c = certificates(L, 1)
    @test c.fields.status === :recombined && c.fields.residual < 1e2 * tol

    # Against dense Rayleigh–Ritz on the trial space, the span of the memory
    # and of the old fields: the K lowest Ritz values, and their vectors'
    # span.
    basis = Matrix(qr(hcat(E₀, Ŷ₀)).Q)[:, 1:6+K]
    θ, U = eigen(Hermitian(basis' * A * basis))
    @test report.ritzAfter ≈ θ[1:K] rtol = 1e2 * reported
    bottom = basis * U[:, 1:K]
    unit = Ŷ ./ sqrt.(real.(diag(M)))'
    @test norm(unit - bottom * (bottom' * unit)) <= 1e5 * tol
    @test wallRitz(L, 1).θ ≈ θ[1:K] rtol = 1e2 * tol

    # What moved: the Ritz values on the fields' span before, which can only
    # fall; the angles between the old and new spans; the memory's own Ritz
    # values.
    before = Matrix(qr(Ŷ₀).Q)[:, 1:K]
    @test report.ritzBefore ≈ eigvals(Hermitian(before' * A * before)) rtol =
        1e2 * reported
    @test all(report.ritzAfter .<= report.ritzBefore .* (1 + 1e2 * reported))
    @test report.ritzAfter[1] < report.ritzBefore[1]
    @test report.angle ≈ principalAngle(Ŵ₀, Ŵ) rtol = 1e-6
    @test report.fieldAngle ≈ principalAngle(Ŷ₀, Ŷ) rtol = 1e-6
    @test report.memoryRitz ≈ eigvals(Hermitian(E₀' * A * E₀)) rtol =
        1e2 * reported

    # The slot keeps its stage and label; the other solved slot waits for a
    # solve, as after addWallSource!.
    @test L.evalSlots[1].stage === :solved && definiteness(L, 1) === :verified
    @test L.evalSlots[2].stage === :assembled &&
          L.evalSlots[2].setup === nothing
    @test L.wallChanges == changes + 1 && bm.changes == L.wallChanges

    # The model: single sources, an orthonormal memory that holds them, the
    # reserve free.
    E = bm.memory[:, 1:bm.columns]
    @test all(st -> st.packSize == 1 && !st.fresh, bm.states) &&
          length(bm.states) == K
    @test E' * E ≈ I atol = 1e2 * tol
    @test norm(E * bm.coordinates[1:bm.columns, :] - Ŵ) <=
          2 * bm.options.memoryTolerance
    @test bm.columns <= bm.options.memoryCapacity - bm.options.reserve

    # A fresh Lagrangian with the same sources agrees: certificates, fields
    # and gradient.
    fresh = Lagrangian(B.to(objective), families;
                       multipliers = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001],
                       evalSlots = 1, wallCapacity = 4)
    foreach(k -> addWallSource!(fresh, B.to(Ŵ[:, k]); μ = μ[k]), 1:K)
    reference = solved!(fresh, 1)
    scale = abs(reference.rawDual) + abs(reference.shor) + reference.energy
    for name in (:rawDual, :energy, :penalizedDual, :shor, :gap,
                 :pointErrors)
        @test within(getfield(c, name), getfield(reference, name)) rtol =
            1e3 * tol atol = 1e3 * tol * scale
    end
    @test Ŷ ≈ Array(moments(fresh, 1)[2]) rtol = 1e4 * tol
    g = gradient!(zeros(RealT, 12), fresh, 1)
    @test gradient!(zeros(RealT, 12), L, 1) ≈ g rtol = 1e3 * tol atol =
        1e3 * tol * norm(g)

    # A re-centring after it changes nothing: the fields are already the Ritz
    # vectors of their span, at equal shares.
    recentreWalls!(L, 1)
    @test wallSources(L)[2] ≈ μ rtol = 1e3 * tol
    again = Array(wallSources(L)[1])
    @test all(k -> norm(again[:, k] - Ŵ[:, k] * dot(Ŵ[:, k], again[:, k])) <=
                   1e5 * tol, 1:K)
    @test within(certificates(L, 1).energy, 1e-2) rtol = tol
end

DEBUGGING &&
@testset "the refresh reaches a wall direction that only the memory holds; \
          over the memory alone ($(B.name), $T)" for B in BACKENDS,
                                                    T in B.eltypes
    rng = Xoshiro(531)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    reported = max(tol, 1e-12)
    n, K = 9, 2
    function build()
        Lx, _, _ = wallInstance(Xoshiro(531), T, B.to; n, K, capacity = 3)
        return Lx
    end
    L = build()
    A = denseA(L, 1)
    λmin, V = eigen(Hermitian(A))
    v = V[:, 1]
    # The bottom eigenvector enters the memory as a source, which is then
    # removed: the memory keeps it, the sources do not.
    addWallSource!(L, B.to(v); μ = 0.1)
    solved!(L, 1)
    definiteCheck!(L, 1)
    bm = attach!(L; budget = 1e-3, memoryCapacity = 8)
    removeWallSource!(L, 3)
    recentreWalls!(L, 1)
    @test bm.columns == 3 && length(wallSources(L)[2]) == 2
    E₀ = bm.memory[:, 1:bm.columns]
    @test norm(v - E₀ * (E₀' * v)) <= 1e2 * tol
    recentred = wallRitz(L, 1).θ
    @test recentred[1] > λmin[1] * (1 + 1e-6)     # not within the fields' span
    report = refreshWalls!(L, 1)
    @test report.ritzBefore ≈ recentred rtol = 1e2 * reported
    @test within(report.ritzAfter[1], λmin[1]) rtol = 1e3 * reported
    @test report.sources == 2 && barrierBudget(L) == RealT(1e-3)
    Ŷ = Array(moments(L, 1)[2])
    @test within(abs(dot(Ŷ[:, 1], v)) / norm(Ŷ[:, 1]), 1) rtol = 1e3 * tol
    # The source of an eigenvector is the eigenvector, and its share the log
    # barrier's weight rθ.
    Ŵ, μ = Array(wallSources(L)[1]), wallSources(L)[2]
    @test within(abs(dot(Ŵ[:, 1], v)), 1) rtol = 1e3 * tol
    @test within(μ[1]^2, RealT(1e-3) / 2 * λmin[1]) rtol = 1e3 * tol

    # Over the memory alone the fields are the memory's bottom Ritz vectors,
    # whatever the fields were. A memory that holds the sources' span and
    # nothing else then raises the bottom Ritz value: its Rayleigh quotients
    # are those of the sources, and a source's is at least its field's (the
    # field is a step of inverse iteration from it).
    L = build()
    bm = attach!(L; budget = 1e-3, memoryCapacity = 8)
    recentreWalls!(L, 1)
    A = denseA(L, 1)
    for planted in (false, true)
        planted && Quadratics._absorb!(
            bm, Quadratics._hostUnit(bm, L, rnd(rng, T, n)), :crash)
        E₀ = bm.memory[:, 1:bm.columns]
        report = refreshWalls!(L, 1; trial = :memory)
        θ, U = eigen(Hermitian(E₀' * A * E₀))
        @test report.memoryRitz ≈ θ rtol = 1e2 * reported
        @test report.ritzAfter ≈ θ[1:2] rtol = 1e2 * reported
        @test report.products == size(E₀, 2) + 2
        Ŷ = Array(moments(L, 1)[2])
        @test norm(Ŷ - E₀ * (E₀' * Ŷ)) <= 1e2 * tol * norm(Ŷ)
        Ŵ, μ = Array(wallSources(L)[1]), wallSources(L)[2]
        @test norm(A * Ŷ - Ŵ) <= 1e2 * tol * opnorm(A) * norm(Ŷ)
        G, _, _ = wallGrams(L, 1)
        @test μ .^ 2 .* real.(diag(G)) ≈ fill(RealT(1e-3) / 2, 2) rtol = tol
        planted || @test report.ritzAfter[1] > report.ritzBefore[1]
    end
end

DEBUGGING &&
@testset "the refresh: room made in a full memory, packs dissolved, a \
          coarser memory, the indicators, checks" begin
    rng = Xoshiro(532)
    n, K = 10, 3
    # A memory with no room for K more columns keeps its bottom Ritz
    # directions, as many as leave that room, and takes the new sources.
    L, _, _ = wallInstance(rng, Float64, identity; n, K, capacity = 3)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 7, reserve = 2)
    recentreWalls!(L, 1)
    for _ in 1:2
        Quadratics._absorb!(bm, Quadratics._hostUnit(bm, L, randn(rng, n)),
                            :crash)
    end
    A = denseA(L, 1)
    E₀ = bm.memory[:, 1:bm.columns]
    θ, U = eigen(Hermitian(E₀' * A * E₀))
    report = refreshWalls!(L, 1)
    @test bm.columns == 2 + 3          # 7 − 2 − 3 kept, and the three sources
    E = bm.memory[:, 1:bm.columns]
    @test E' * E ≈ I atol = 1e-12
    @test abs.(E[:, 1:2]' * (E₀ * U[:, 1:2])) ≈ I atol = 1e-10
    @test bm.origins[1:2] == [:ritz, :ritz] && bm.ritzValues[1:2] ≈ θ[1:2]
    @test all(==(:source), bm.origins[3:5])
    @test E * bm.coordinates[1:5, :] ≈ Array(wallSources(L)[1]) atol = 1e-12
    @test report.sources == 3 && certificates(L, 1).energy ≈ 1e-2

    # A pack is dissolved into the re-formed sources: K is kept, as single
    # sources at equal shares.
    m = 4
    families = [DiagonalFamily(zeros(m), fill(0.5, m), ones(m);
                               label = :equality, into = [b]) for b in 1:2]
    objective = Quadratic(2m; D = rand(rng, 2m) .+ 1, b = randn(rng, 2m),
                          blockSizes = [m, m])
    P = Lagrangian(objective, families; multipliers = [9.0, 8.0],
                   evalSlots = 1, wallCapacity = 3)
    addWallSource!(P, vcat(randn(rng, m), zeros(m)); μ = 0.3)
    addWallSource!(P, vcat(zeros(m), randn(rng, m)); μ = 0.2)
    solved!(P, 1)
    definiteCheck!(P, 1)
    pm = attach!(P; budget = 1e-2, memoryCapacity = 6)
    recentreWalls!(P, 1)
    packWalls!(P, 1)
    @test barrierReport(P).packSizes == [2]
    report = refreshWalls!(P, 1)
    @test report.sources == 1 && barrierReport(P).packSizes == [1]
    @test certificates(P, 1).energy ≈ 1e-2 && barrierBudget(P) == 1e-2
    Ap = denseA(P, 1)
    @test norm(Ap * Array(moments(P, 1)[2]) - Array(wallSources(P)[1])) <=
          1e-12 * opnorm(Ap)

    # A coarser memory selects the span; the fields still hold in the
    # Lagrangian's precision.
    C, _, _ = wallInstance(rng, ComplexF64, identity; n, K = 3, capacity = 3)
    cm = attach!(C; budget = 1e-2, memoryCapacity = 8,
                      memoryType = ComplexF32)
    recentreWalls!(C, 1)
    Quadratics._absorb!(
        cm, Quadratics._hostUnit(cm, C, randn(rng, ComplexF64, n)), :crash)
    report = refreshWalls!(C, 1)
    Ac = denseA(C, 1)
    Ŷ, Ŵ = Array(moments(C, 1)[2]), Array(wallSources(C)[1])
    @test norm(Ac * Ŷ - Ŵ) <= 1e-12 * opnorm(Ac) * norm(Ŷ)
    @test certificates(C, 1).energy ≈ 1e-2 rtol = 1e-12
    @test all(report.ritzAfter .<= report.ritzBefore .* (1 + 1e-5))
    @test eltype(cm.memory) === ComplexF32 && report.sources == 3

    # No indicators are formed across a refresh; the next shrink and
    # re-centring form them against it.
    shrinkWalls!(L, 0.5)
    indicators = copy(bm.ritzIndicators)
    refreshWalls!(L, 1)
    @test bm.ritzIndicators == indicators && bm.shrinkSince == 1.0
    shrinkWalls!(L, 0.5)
    recentreWalls!(L, 1)
    @test length(bm.ritzIndicators) == 3 && bm.ritzIndicators != indicators

    # Without sources there is nothing to re-form.
    bare, _, _ = wallInstance(rng, Float64, identity; n, K = 0, capacity = 2)
    attach!(bare; budget = 1e-2, memoryCapacity = 5)
    empty = refreshWalls!(bare, 1)
    @test empty.sources == 0 && isempty(empty.ritzAfter) && empty.angle == 0

    # Checks: the option, a slot that is not solved, one past the wall, and
    # a Lagrangian without a model.
    @test_throws ArgumentError refreshWalls!(L, 1; trial = :fields)
    setMultipliers!(L, 2, multipliers(L, 1))
    @test_throws StaleEvalSlotError refreshWalls!(L, 2)
    plain, _, _ = wallInstance(rng, Float64, identity; n, K = 1)
    @test_throws ArgumentError refreshWalls!(plain, 1)
    past = multipliers(L, 1)
    past[1] = -3
    setMultipliers!(L, 2, past)
    solved!(L, 2)
    @test definiteness(L, 2) === :violated
    @test_throws ArgumentError refreshWalls!(L, 2)
end

DEBUGGING &&
@testset "the refresh at an unverified point past the wall: a negative \
          Ritz value throws and nothing changes" begin
    # A_λ = D with one negative entry: conjugate gradients from sources that
    # miss it see nothing, the memory holds it, and the trial space finds it.
    n = 6
    d = [-0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    objective = Quadratic(n; D = d)
    family = DiagonalFamily(zeros(n), zeros(n), ones(n); label = :equality)
    L = Lagrangian(objective, family; multipliers = [0.0], evalSlots = 1,
                   wallCapacity = 2,
                   solveMethod = ConjugateGradient(Float64))
    addWallSource!(L, Float64.(1:n .== 2) .+ 0.5 .* (1:n .== 3))
    addWallSource!(L, Float64.(1:n .== 4))
    solved!(L, 1)
    @test definiteness(L, 1) === :unverified
    bm = attach!(L; budget = 1e-2, memoryCapacity = 5)
    recentreWalls!(L, 1)
    Quadratics._absorb!(bm, Float64.(1:n .== 1), :crash)
    Ŵ, μ = copy(Array(wallSources(L)[1])), wallSources(L)[2]
    Ŷ = copy(Array(moments(L, 1)[2]))
    E, columns, changes = copy(bm.memory), bm.columns, L.wallChanges
    @test_throws ArgumentError refreshWalls!(L, 1)
    @test Array(wallSources(L)[1]) == Ŵ && wallSources(L)[2] == μ
    @test Array(moments(L, 1)[2]) == Ŷ
    @test bm.memory == E && bm.columns == columns &&
          L.wallChanges == changes
    @test L.evalSlots[1].stage === :solved
end

DEBUGGING &&
@testset "the budget in place: raised by a factor, and set \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(533)
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    L, _, _ = wallInstance(rng, T, B.to)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6)
    recentreWalls!(L, 1)
    s = L.evalSlots[1]
    μ, solves, changes = wallSources(L)[2], s.solves, L.wallChanges
    Ŵ, E, columns = copy(Array(wallSources(L)[1])), copy(bm.memory), bm.columns
    # A factor above one: R⋆ and every μ² scale by it, exactly for a power of
    # two; no solve, and the sources, the memory, the stage and the label
    # stay.
    shrinkWalls!(L, 4)
    @test barrierBudget(L) == RealT(1e-2) * 4
    @test wallSources(L)[2] == 2 .* μ
    @test within(certificates(L, 1).energy, 4e-2) rtol = tol
    @test s.stage === :solved && definiteness(L, 1) === :verified &&
          s.solves == solves && L.wallChanges == changes
    @test Array(wallSources(L)[1]) == Ŵ && bm.memory == E &&
          bm.columns == columns && length(bm.states) == 3
    # One stage undone: R⋆/ω, by exactly the factor 1/ω.
    ω = RealT(3) / 10
    shrinkWalls!(L, ω)
    staged = barrierBudget(L)
    shrinkWalls!(L, 1 / ω)
    @test barrierBudget(L) == staged * (1 / ω)
    @test within(barrierBudget(L), RealT(1e-2) * 4) rtol = 8 * eps(RealT)
    @test within(certificates(L, 1).energy, 4e-2) rtol = tol
    # The setter restores a stored budget to the last bit, and scales μ by
    # the square root of the ratio.
    before = wallSources(L)[2]
    old = barrierBudget(L)
    @test setBarrierBudget!(L, 1e-2) === L
    @test barrierBudget(L) == RealT(1e-2)
    @test wallSources(L)[2] ≈ before .* sqrt(RealT(1e-2) / old) rtol = tol
    @test within(certificates(L, 1).energy, 1e-2) rtol = tol
    @test s.stage === :solved && s.solves == solves &&
          L.wallChanges == changes
    # A back-off, then the re-centring the program follows it with: equal
    # shares of the raised budget.
    setBarrierBudget!(L, 5e-2)
    recentreWalls!(L, 1)
    G, _, _ = wallGrams(L, 1)
    @test wallSources(L)[2] .^ 2 .* real.(diag(G)) ≈
          fill(RealT(5e-2) / 3, 3) rtol = tol
    # The indicators are formed only when the budget shrank since the last
    # re-centring.
    @test isempty(bm.ritzIndicators)
    shrinkWalls!(L, 2)
    recentreWalls!(L, 1)
    @test isempty(bm.ritzIndicators)
    shrinkWalls!(L, 2)
    shrinkWalls!(L, 0.25)                      # net 1/2
    @test bm.shrinkSince == 0.5
    recentreWalls!(L, 1)
    @test length(bm.ritzIndicators) == 3
    # Checks.
    @test_throws ArgumentError shrinkWalls!(L, 0)
    @test_throws ArgumentError shrinkWalls!(L, -1)
    @test_throws ArgumentError shrinkWalls!(L, Inf)
    @test_throws ArgumentError shrinkWalls!(L, NaN)
    @test_throws ArgumentError setBarrierBudget!(L, 0)
    @test_throws ArgumentError setBarrierBudget!(L, -1e-2)
    @test_throws ArgumentError setBarrierBudget!(L, Inf)
    plain, _, _ = wallInstance(rng, T, B.to)
    @test_throws ArgumentError setBarrierBudget!(plain, 1e-2)
end

# The cluster test between λ = 0 and λ₂ for A_λ = D + λJ, J coupling the
# coordinates of the bottom levels, whose gaps set what the step rotates.
function clusterStep(d, J, λ₂, sources)
    n = length(d)
    objective = Quadratic(n; D = d)
    coupling = ScalarConstraint(Quadratic(n; lowRank = LowRank(
        Matrix(1.0I, n, size(J, 1)), J)); label = :equality)
    L = Lagrangian(objective, coupling; multipliers = [0.0], evalSlots = 2,
                   wallCapacity = length(sources))
    foreach(w -> addWallSource!(L, w), sources)
    bm = attach!(L; budget = 1.0, memoryCapacity = length(sources) + 2)
    solved!(L, 1)
    setMultipliers!(L, 2, [λ₂, 0.0])
    solved!(L, 2)
    return observeStep!(L, 1, 2), bm, L
end

DEBUGGING &&
@testset "the cluster test on constructed spectra: an isolated bottom, an \
          avoided crossing, a triple cluster" begin
    e(k, n) = Float64.(1:n .== k)
    n = 8
    pair = [0.0 1.0; 1.0 0.0]
    tail = [10.0, 11, 12, 13, 14, 15]
    # Isolated: a gap of 1 against a coupling of 0.01.
    d, bm, L = clusterStep(vcat([1.0, 2.0], tail), pair, 0.01,
                    [e(1, n) + 0.1e(3, n), e(2, n) + 0.1e(4, n)])
    @test d == 1 && bm.angles[1] < 1
    # An avoided crossing: a gap of 10⁻³ against a coupling of 10⁻³ rotates
    # the bottom vector by 22.5°, and the pair's span not at all.
    d, bm, L = clusterStep(vcat([1.0, 1.001], tail), pair, 1e-3,
                    [e(1, n) + 0.1e(3, n), e(2, n) + 0.1e(4, n)])
    @test d == 2 && bm.angles[1] > 15 && bm.angles[2] < 1
    # A triple cluster near the wall seen by two sources: A_λ⁻¹ amplifies the
    # three levels, and a coupling comparable to their gaps turns the fields'
    # span among them, so no bottom subspace of at most two is rigid (32° and
    # 25°, computed densely when the test was written).
    triple = [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0]
    d, bm, L = clusterStep(vcat([1e-3, 2e-3, 3e-3], tail[1:5]), triple, 8e-4,
                        [e(1, n) + e(3, n), e(2, n) - e(3, n)])
    @test d == 3 && minimum(bm.angles) > 15
    @test barrierReport(L).dimension == 3
    # The next test reuses the last one's coefficients for its previous slot
    # (still holding the same fields), with the result of a fresh start.
    angles = copy(bm.angles)
    @test bm.lastStep.slot == 2
    back = observeStep!(L, 2, 1)
    reused = copy(bm.angles)
    bm.lastStep = nothing
    @test observeStep!(L, 2, 1) == back && bm.angles == reused
    # The cache's key: coefficients planted in it (zeros, which would give
    # angles of 90°) are used only while the slot holds the fields they were
    # computed for, so a slot solved again (at any multipliers, with any
    # representative) or new sources compute afresh.
    bm.lastStep = nothing
    observeStep!(L, 2, 1)
    fresh = copy(bm.angles)
    planted(solves, changes) = (slot = 2, solves, changes,
                                coefficients = zeros(2, 2))
    bm.lastStep = planted(L.evalSlots[2].solves - 1, L.wallChanges)
    observeStep!(L, 2, 1)
    @test bm.angles ≈ fresh
    bm.lastStep = planted(L.evalSlots[2].solves, L.wallChanges - 1)
    observeStep!(L, 2, 1)
    @test bm.angles ≈ fresh
    bm.lastStep = planted(L.evalSlots[2].solves, L.wallChanges)
    observeStep!(L, 2, 1)
    @test all(==(90), bm.angles)
    solved!(L, 2)                                # the same quadratic, again
    bm.lastStep = planted(L.evalSlots[2].solves - 1, L.wallChanges)
    observeStep!(L, 2, 1)
    @test bm.angles ≈ fresh
end

DEBUGGING &&
@testset "the cluster test across a representative update: the fields held \
          from the quadratic before ($(B.name), $T)" for B in BACKENDS,
                                                         T in B.eltypes
    RealT = real(T)
    tol = 1e3 * eps(RealT)
    n = 8
    e(k) = T.(1:n .== k)
    # A = D + C + λ diag(r) at λ = 1: two bottom levels 10⁻³ apart coupled
    # by C = 10⁻³(e₁e₂ᴴ + e₂e₁ᴴ), the avoided crossing of the test above;
    # the update lowers the second level by 2·10⁻³, past the first, which
    # turns the bottom vector and leaves the pair's span where it was.
    levels = [1.0, 1.001, 10, 11, 12, 13, 14, 15] .- 1
    objective = Quadratic{T}(n; D = levels, lowRank = LowRank(
        Matrix{T}(I, n, 2), T[0 1e-3; 1e-3 0]))
    family = DiagonalFamily{T}(zeros(n), fill(1 // 2, n), ones(n);
                               label = :equality, weights = ones(n))
    rNew = ones(n)
    rNew[2] -= 2e-3
    function updated()
        L = Lagrangian(B.to(objective), family; multipliers = [1.0],
                       evalSlots = 2, wallCapacity = 3)
        foreach(w -> addWallSource!(L, B.to(w)),
                [e(1) + e(3) / 10, e(2) + e(4) / 10])
        bm = attach!(L; budget = 1.0, memoryCapacity = 5)
        solved!(L, 1)
        Ŷ₀ = Array(moments(L, 1)[2])
        A₀ = denseA(L, 1)
        updateRepresentative!(L, 1, B.to(rNew))
        return L, bm, Ŷ₀, A₀
    end
    L, bm, Ŷ₀, A₀ = updated()
    @test Quadratics._holdsFields(L, L.evalSlots[1]) &&
          !Quadratics._holdsFields(L, L.evalSlots[2])
    @test_throws StaleEvalSlotError wallGrams(L, 1)
    solved!(L, 2)                    # the new quadratic, in the other slot
    A₁ = denseA(L, 2)
    Ŵ = Array(wallSources(L)[1])
    Ŷ₁ = Array(moments(L, 2)[2])
    @test Ŷ₁ ≈ A₁ \ Ŵ rtol = 1e2 * tol
    @test Ŷ₀ ≈ A₀ \ Ŵ rtol = 1e2 * tol
    # The held fields are those of the quadratic before, and the overlaps
    # theirs with the new.
    @test slotCrossGram(L, 1, 2) ≈ Ŷ₀' * Ŷ₁ rtol = 1e2 * tol
    d = observeStep!(L, 1, 2)
    # The reference: dense Rayleigh–Ritz on each quadratic's fields.
    function ritzVectors(A, Y)
        Q = Matrix(qr(Y).Q)[:, 1:size(Y, 2)]
        return Q * eigen(Hermitian(Q' * A * Q)).vectors
    end
    Q₀, Q₁ = ritzVectors(A₀, Ŷ₀), ritzVectors(A₁, Ŷ₁)
    angles = [acosd(clamp(minimum(svdvals(Q₀[:, 1:j]' * Q₁[:, 1:j])), 0, 1))
              for j in 1:2]
    @test bm.angles ≈ angles atol = 1e-6
    @test d == 2 && bm.angles[1] > 15 && bm.angles[2] < 1
    @test barrierReport(L).dimension == 2
    # The hold lasts through further updates and new multipliers, and through
    # growth; it ends when the slot is assembled again.
    L, bm, Ŷ₀, A₀ = updated()
    updateRepresentative!(L, 1, B.to(rNew))
    setMultipliers!(L, 1, [1.0, 0.0])
    growWalls!(L, 4)
    solved!(L, 2)
    @test observeStep!(L, 1, 2) == 2
    @test bm.angles ≈ angles atol = 1e-6
    assemble!(L, 1)
    @test !Quadratics._holdsFields(L, L.evalSlots[1])
    @test_throws StaleEvalSlotError slotCrossGram(L, 1, 2)
    @test observeStep!(L, 1, 2) == 0 && isempty(bm.angles)
    # A change of the sources ends it: the recombination transforms the
    # solved slot's fields, not the held ones.
    L, bm, _, _ = updated()
    solved!(L, 2)
    recombineWallSources!(L, [1.0 0.5; 0.0 1.0])
    @test !Quadratics._holdsFields(L, L.evalSlots[1])
    @test observeStep!(L, 1, 2) == 0
    # The current slot must be solved: two held slots measure nothing.
    L, bm, _, _ = updated()
    solved!(L, 2)
    updateRepresentative!(L, 1, B.to(ones(n)))
    @test all(s -> Quadratics._holdsFields(L, s), L.evalSlots)
    @test observeStep!(L, 1, 2) == 0
end

DEBUGGING &&
@testset "reports and checks" begin
    rng = Xoshiro(512)
    L, _, _ = wallInstance(rng, Float64, identity; K = 3, capacity = 4)
    @test_throws ArgumentError attach!(L; budget = 0)
    @test_throws ArgumentError attach!(L; budget = 1, memoryCapacity = 5)
    @test_throws ArgumentError attach!(L; budget = 1, memoryCapacity = 8)
    @test_throws ArgumentError attach!(L; budget = 1, onFull = :ignore)
    @test_throws ArgumentError attach!(L; budget = 1, rigidAngle = 90)
    @test_throws ArgumentError attach!(L; budget = 1, growthLimit = -1)
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6)
    @test occursin("BarrierModel{Float64}(3 wall sources, memory 3 of 6",
                   sprint(show, bm))
    recentreWalls!(L, 1)
    r = barrierReport(L)
    @test r isa BarrierReport && r.sources == 3 && r.memoryColumns == 3
    @test r.energies ≈ fill(1e-2 / 3, 3) rtol = 1e-12
    @test length(r.singularValues) == 3 && issorted(r.singularValues)
    @test r.share ≈ 1e-2 / 3 && r.budget == 1e-2 && r.dimension == 0
    # Pataki's p for 6 active multipliers: p(p + 1)/2 ≤ 7, so 3.
    @test r.pataki == 3 && r.packSizes == [1, 1, 1]
    @test Quadratics._patakiRank(1, false) == 1 &&
          Quadratics._patakiRank(5, false) == 3 &&
          Quadratics._patakiRank(3, true) == 2 &&
          Quadratics._patakiRank(0, false) == 1
    @test r.diagnosis === :ok && occursin(":ok", sprint(show, r))
    @test r.growths == 0 && r.replacements == 0
    # A source that fills the model says nothing: the alert waits for a
    # wall direction that finds it full.
    out = @test_logs observeWall!(L, 1; direction = randn(rng, 7))
    @test !bm.warned && length(wallSources(L)[2]) == 4
    solved!(L, 1)
    recentreWalls!(L, 1; only = :new)
    @test_logs consolidateWalls!(L, 1)
    # Re-centring refuses a violated slot.
    setMultipliers!(L, 2, [-50.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    solved!(L, 2)
    @test definiteness(L, 2) === :violated
    @test_throws ArgumentError recentreWalls!(L, 2)
end

DEBUGGING &&
@testset "with rule parts: the model through the rules' products" begin
    rng = Xoshiro(514)
    n = 6
    R₀ = randn(rng, n, n)
    R₀ = (R₀ + R₀') / 2
    rule = Quadratics.DenseRule(R₀)
    ϑ = Quadratics.DiagonalParameter(0.1, fill(3.0, n))
    objective = Quadratic(n; b = randn(rng, n),
                          rules = Quadratics.RuleTerm(1, rule, ϑ))
    family = binaryFamily(Float64, n)
    sources = [randn(rng, n) for _ in 1:3]
    function built()
        Lr = Lagrangian(objective, family; multipliers = [1.0], evalSlots = 1,
                        wallCapacity = 4)
        foreach(w -> addWallSource!(Lr, w; μ = 0.2), sources)
        solved!(Lr, 1)
        definiteCheck!(Lr, 1)
        return Lr
    end
    L = built()
    @test definiteness(L, 1) === :verified
    A = denseA(L, 1)
    # Ritz pairs and a recombination, against dense references.
    ritz = wallRitz(L, 1)
    Ŷ = Array(moments(L, 1)[2])
    basis = Matrix(qr(Ŷ).Q)[:, 1:3]
    @test ritz.θ ≈ eigvals(Hermitian(basis' * A * basis)) rtol = 1e-10
    W = Array(wallSources(L)[1]) .* transpose(wallSources(L)[2])
    T = randn(rng, 3, 2)
    recombineWallSources!(L, T)
    fresh = Lagrangian(objective, family; multipliers = [1.0], evalSlots = 1,
                       wallCapacity = 4)
    foreach(k -> addWallSource!(fresh, (W * T)[:, k]), 1:2)
    reference = solved!(fresh, 1)
    @test certificates(L, 1).penalizedDual ≈ reference.penalizedDual rtol =
        1e-10
    @test certificates(L, 1).fields.residual < 1e-12
    # The model's operations: re-centring, the reports, the memory.
    L = built()
    bm = attach!(L; budget = 1e-2, memoryCapacity = 6)
    recentreWalls!(L, 1)
    G, _, _ = wallGrams(L, 1)
    @test wallSources(L)[2] .^ 2 .* real.(diag(G)) ≈ fill(1e-2 / 3, 3) rtol =
        1e-12
    @test deflationReport(L, 1).tail == 0
    report = packingReport(L, 1)
    @test size(report.pairings) == (3, 3)
    for _ in 1:2
        Quadratics._absorb!(bm, Quadratics._hostUnit(bm, L, randn(rng, n)),
                            :crash)
    end
    E₀ = bm.memory[:, 1:bm.columns]
    memory = consolidateMemory!(L, 1)
    @test memory.kept == 3 && memory.products == 2 &&
          length(memory.ritz) == 1                  # room for one: 6 − 2 − 3
    E = bm.memory[:, 1:bm.columns]
    @test E * bm.coordinates[1:bm.columns, :] ≈
          Array(wallSources(L)[1]) atol = 1e-12
    # Dense Rayleigh–Ritz on the memory's part orthogonal to the sources,
    # before the consolidation (rank 2).
    Ŵ = Array(wallSources(L)[1])
    Pw = Matrix(qr(Ŵ).Q)[:, 1:3]
    span = svd(E₀ - Pw * (Pw' * E₀)).U[:, 1:2]
    @test memory.ritz ≈ eigvals(Hermitian(span' * A * span))[1:1] rtol = 1e-8
end

@testset "the default loop on a Max-Cut SDP: certified against a dense \
          reference" begin
    rng = Xoshiro(3)
    n = 12
    objective, families, W = maxCutInstance(rng, n)
    reference, λOptimal = denseSDPDual(W)
    face = count(<(1e-8), eigvals(Symmetric(Diagonal(λOptimal) - W)))
    L = Lagrangian(objective, families;
                   multipliers = (opnorm(W) + 1) .* ones(n), evalSlots = 3,
                   wallCapacity = 6,
                   barrier = BarrierOptions(budget = 1.0, memoryCapacity = 10,
                                            feasTolerance = 1e-7,
                                            gapTolerance = 1e-7))
    k = 1
    assemble!(L, k)
    solve!(L, k)
    definiteCheck!(L, k)
    updates, best, lastGood = 0, nothing, multipliers(L, k)
    for _ in 1:60
        k, added = newtonInner!(L, k)
        updates += added
        definiteCheck!(L, k)
        if definiteness(L, k) !== :verified              # the alert
            update = updateBarrier!(L, k)
            updates += update.wall && !update.covered
            if definiteness(L, k) === :violated
                # Nothing inside was solved: the program restarts from the
                # last point it verified, and sets the new shares there.
                setMultipliers!(L, k, lastGood)
                assemble!(L, k)
                solve!(L, k)
                recentreWalls!(L, k; only = :new)
            end
            continue
        end
        lastGood = multipliers(L, k)
        best = certificates(L, k; refine = true)     # at the inner optimum
        @test best.certified && best.pointErrors < 1e-6
        @test best.dual >= reference - 1e-9
        consolidateWalls!(L, k)
        recentreWalls!(L, k)
        @test certificates(L, k).energy ≈ barrierBudget(L) rtol = 1e-10
        @test length(wallSources(L)[2]) <= 6
        barrierBudget(L) <= 1e-6 * abs(best.rawDual) && break
        shrinkWalls!(L, 0.3)
    end
    # The bracket [P̆, D] holds the SDP's optimum, and closes with R⋆.
    @test updates >= 3
    @test best.shor <= reference + 1e-9 <= best.dual + 2e-9
    @test best.dual - best.shor < 1e-4
    # The indicators count the optimal face: dim ker A_λOptimal.
    report = barrierReport(L)
    @test report.faceCount == face
    @test report.pataki == 4                          # p(p + 1)/2 ≤ 13
end

DEBUGGING &&
@testset "wallCoverage: the barrier model's test, asked from outside \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(1217)
    RealT = real(T)
    n, K = 8, 3
    objective = Quadratic{T}(n; b = rnd(rng, T, n),
                             D = 4 .+ rand(rng, RealT, n))
    family = DiagonalFamily(zeros(RealT, n), fill(T(0.5), n), ones(RealT, n);
                            label = :equality)
    L = Lagrangian(B.to(objective), family; multipliers = [0.3],
                   wallCapacity = K + 2,
                   barrier = BarrierOptions(budget = 1.0, memoryCapacity = n))
    @test_throws DimensionMismatch wallCoverage(L, zeros(T, n - 1))
    # No source: nothing is covered.
    @test wallCoverage(L, B.to(rnd(rng, T, n))) == 0
    # Sources through the model: an orthonormal set, so that the reference
    # is the weight in their span.
    U = Matrix(qr(rnd(rng, T, n, K)).Q)[:, 1:K]
    assemble!(L, 1)
    for k in 1:K
        observeWall!(L, 1; direction = B.to(U[:, k]))
        solved!(L, 1)
    end
    @test length(wallSources(L)[2]) == K
    tol = 1e3 * eps(RealT)
    for _ in 1:4
        w = rnd(rng, T, n)
        reference = Float64(sum(abs2, big.(U)' * big.(w)) / sum(abs2, big.(w)))
        @test within(wallCoverage(L, B.to(w)), reference; atol = tol)
        # A host vector and a device vector alike, at any length.
        @test wallCoverage(L, w) == wallCoverage(L, B.to(w))
        @test within(wallCoverage(L, 3 .* w), reference; atol = tol)
    end
    @test within(wallCoverage(L, B.to(U[:, 2])), 1; atol = tol)
    @test within(wallCoverage(L, B.to(U * rnd(rng, T, K))), 1; atol = tol)
    outside = (I - U * U') * rnd(rng, T, n)
    @test within(wallCoverage(L, B.to(outside)), 0; atol = tol)
    # Without a barrier model there is no memory to ask.
    bare = Lagrangian(B.to(objective), family; multipliers = [0.3])
    @test_throws ArgumentError wallCoverage(bare, B.to(rnd(rng, T, n)))
    @test_throws ArgumentError wallCoverage(L, zeros(T, n))
end
