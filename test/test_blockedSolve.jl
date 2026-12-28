# Tests for solve and definiteCheck on blocked quadratics: factor groups on
# block supports and pointwise couplings, where the direct methods work in the
# factor basis of P − σ = T D_T Tᴴ (developer notes §5 and §6) and the
# iterative ones use
# the factorization in their preconditioners. References are dense and exact
# for the stored data (BigFloat), as in test_solve.jl.

DEBUGGING &&
@testset "blocked direct methods against exact \
          references: $(B.name), $T" for B in BACKENDS,
                                         T in machineTypes(B)
    rng = Xoshiro(70)
    for build in (coupledQuadratic, sparseCoupledQuadratic),
        shift in (8.0, 0.0, -1.0)
        q = B.to(build(rng, T, shift))
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))
        separated = minimum(abs, λexact) > 1e6 * ε(T) * normBound(q)

        result = solve(q)
        @test B.name == "CPU" || result.x isa B.array
        @test relativeError(result.x, A \ rhs) <= 1e3 * condition * ε(T)
        @test result.residual <= 100 * ε(T)
        @test 0 < result.factorizationError <= 100 * ε(T)
        if separated
            @test result.negativeCount == count(<(0), λexact)
            @test result.status ===
                  (result.negativeCount > 0 ? :notConcave : :converged)
        end
        Wc = rnd(rng, T, q.n, 2)
        fields = solve(q, B.to(Wc))
        @test relativeError(fields.x, A \ big.(Wc)) <= 1e3 * condition * ε(T)
        @test fields.residual <= 100 * ε(T)

        eigen = definiteCheck(q)
        @test eigen.status === :converged
        @test abs(eigen.λ - λexact[1]) <= 1e3 * ε(T) * normBound(q)
        @test eigen.residual <= 1e3 * ε(T)
        @test norm(Array(eigen.w)) ≈ 1 rtol = 100 * ε(T)
        @test 0 < eigen.factorizationError <= 100 * ε(T)
        separated && @test eigen.negativeCount == count(<(0), λexact)

        # Inertia counts at random shifts (away from the eigenvalues), each in
        # the factor basis of its own factorization.
        normA, scale = normBound(q), Quadratics._pointwiseNorm(q)
        threshold = sqrt(ε(T)) * scale
        for σ in
            Float64(λexact[1]) .+
            (Float64(λexact[end] - λexact[1]) + 2) .* rand(rng, 4) .- 1
            minimum(abs, λexact .- σ) > 1e-8 * normA || continue
            factor = Quadratics._factorPointwise(q, σ, PointwiseFactorization())
            compressed = Quadratics._compress(q, 100 * ε(T), factor, normA,
                                              scale)
            @test Quadratics._certainValue(Quadratics._inertiaCount(
                      compressed, 0.0, threshold)) == count(<(σ), λexact)
        end
    end
end

DEBUGGING &&
@testset "results show the factorization error" begin
    q = coupledQuadratic(Xoshiro(77), Float64, 8.0)
    @test occursin("factorizationError = ", sprint(show, solve(q)))
    @test occursin("factorizationError = ", sprint(show, definiteCheck(q)))
    plain = Quadratic(4; b = ones(4), D = ones(4), blockSizes = [2, 2])
    @test solve(plain).factorizationError == 0 &&
          !occursin("factorizationError", sprint(show, solve(plain)))
    @test solve(q; method = ConjugateGradient(; preconditioner = :none)
                ).factorizationError == 0
end

DEBUGGING &&
@testset "blocked iterative methods against direct: $(B.name), \
          $T" for B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(71)
    for build in (coupledQuadratic, sparseCoupledQuadratic)
        q = B.to(build(rng, T, 8.0))
        direct = solve(q)
        for preconditioner in (:diagonal, :none)
            method = ConjugateGradient(T; preconditioner)
            cg = solve(q; method)
            @test cg.status === :converged
            @test norm(Array(cg.x) - Array(direct.x)) <=
                  10 * method.tolerance * norm(Array(direct.x))
            @test (preconditioner === :diagonal) == (cg.factorizationError > 0)
        end
        eigen = definiteCheck(q)
        for method in
            (PreconditionedLanczos(T), PreconditionedLanczos(T; blockSize = 1),
             PreconditionedLanczos(T; preconditioner = :none))
            lanczos = definiteCheck(q; method)
            @test lanczos.status === :converged
            @test -100 * ε(T) * normBound(q) <=
                  lanczos.λ - eigen.λ <=
                  10 * method.tolerance * normBound(q)
            @test lanczos.residual <= 10 * method.tolerance
            @test B.name == "CPU" || lanczos.w isa B.array
        end
        # Indefinite: the iterative check finds the negative minimum too.
        qi = B.to(build(rng, T, -1.0))
        @test abs(definiteCheck(qi; method = PreconditionedLanczos(T)).λ -
                  definiteCheck(qi).λ) <=
              10 * PreconditionedLanczos(T).tolerance * normBound(qi)
    end
end

DEBUGGING &&
@testset "Lanczos on the factored congruence: sign plus rank r" begin
    # With F_σ = T⁻ᴴ|D_T|^(−1/2) from P − σ = T D_T Tᴴ, F_σᴴ(A − σ)F_σ is
    # sign(D_T) + (rank r): at most 2r + 2 distinct eigenvalues at any shift, so
    # a run from one vector is invariant within 2r + 2 products below the
    # spectrum (rounding splits the ±1 clusters slightly near eigenvalues of P).
    rng = Xoshiro(72)
    for T in (Float64, ComplexF64),
        build in (coupledQuadratic, sparseCoupledQuadratic)
        q = build(rng, T, 0.5)
        r = Quadratics._rank(q.lowRank)
        pointwise = Quadratic{T}(q.n; D = q.D, couplings = q.couplings,
                                 blockSizes = q.layout.sizes)
        λP = eigvals(Hermitian(ComplexF64.(exactSystem(pointwise)[1])))
        for (σ, below) in ((λP[1] - 1.0, true),
                           ((λP[1] + λP[end]) / 2 + 0.01 * randn(rng), false))
            factor = Quadratics._factorPointwise(q, σ, PointwiseFactorization())
            s = inv.(sqrt.(abs.(factor.d)))
            F(X) = Quadratics._applyTInverseAdjoint(factor, q, s .* X)
            Fᴴ(Y) = s .* Quadratics._transform(factor, q.pointwise, Y,
                                               :inverse)
            applyN(X̃) = (X = F(X̃); Fᴴ(applyA(q, X) .- σ .* X))
            N = applyN(Matrix{T}(I, q.n, q.n))
            values = sort(eigvals(Hermitian((N + N') / 2)))
            distinct = 1 + count(diff(values) .> 1e-8 * maximum(abs, values))
            @test distinct <= 2r + 2
            _, _, _, _, products = Quadratics._lanczosRun(
                applyN,
                rnd(rng, T, q.n, 1),
                PreconditionedLanczos(T; blockSize = 1);
                exhaustive = true)
            @test products <= (below ? 2r + 2 : 2(2r + 2))
        end
    end
end

DEBUGGING &&
@testset "multipliers updated in place ($(B.name))" for B in REAL_BACKENDS
    # A Lagrangian reassembled with weightedSum! at new multipliers: the
    # structure is kept, and every solve factors the current values.
    rng = Xoshiro(73)
    T = Float64
    base = B.to(coupledQuadratic(rng, T, 6.0))
    localTerm = B.to(Quadratic{T}(base.n; D = Diagonal(vcat(zeros(8), ones(6))),
                                  blockSizes = base.layout.sizes))
    terms = [base, localTerm]
    lagrangian = weightedSum([1.0, 0.0], terms)
    structure = lagrangian.pointwise
    for α in (0.0, 0.5, 2.0)
        weightedSum!(lagrangian, [1.0, α], terms)
        @test lagrangian.pointwise === structure
        A, rhs = exactSystem(lagrangian)
        @test relativeError(solve(lagrangian).x, A \ rhs) <= 1e-12
        @test abs(definiteCheck(lagrangian).λ -
                  hermitianEigen(JuliaBackend(), A)[1][1]) <=
              1e-12 * normBound(lagrangian)
    end
end

DEBUGGING &&
@testset "graded subset sum with an auxiliary block" begin
    # Subset sum at κ = 1 (weights up to 2⁴⁰) with an auxiliary copy y of x,
    # coupled entrywise: A = [diag(λ) + ssᵀ, diag(ξ); diag(ξ), diag(μ)], the
    # objective a group on x only. ‖A‖ ≈ 2⁸⁰ against multipliers of order one;
    # the direct methods in the factor basis keep the relative accuracy of the
    # uncoupled case (developer notes §6).
    rng = Xoshiro(74)
    n = 40
    s = Float64.(rand(rng, 1:2^40, n))
    v = floor(sum(s) / 2) + 1
    for (scale, coupling) in
        (EXTENDED ? [(s, c) for s in (1.0, 1e-6) for c in (0.1, 0.9)] :
         [(1e-6, 0.9)])
        λ = scale .* (0.5 .+ rand(rng, n))
        μ = scale .* (0.5 .+ rand(rng, n))
        # |ξ|² < λμ: A ≻ 0
        ξ = coupling .* sqrt.(λ .* μ) .* sign.(randn(rng, n))
        objective = Quadratic(n; lowRank = LowRank(s, -v))
        constraints = Quadratic(n; b = λ ./ 2, D = Diagonal(λ))
        q = weightedSum([1, 1, 1],
                        [place(objective, [1]), place(constraints, [1]),
                         auxiliaryBlock(Float64, μ, ξ)])
        @test q.layout.sizes == [n, n] && only(q.lowRank).support == [1]
        A, rhs = exactSystem(q)
        exact = hermitianEigen(JuliaBackend(), A)[1][1]
        result = definiteCheck(q)
        @test result.negativeCount == 0
        # relative, where ε‖A‖ is 1e8
        @test abs(result.λ - exact) <= 100 * eps() * abs(exact)
        x = solve(q)
        @test x.status === :converged && x.residual <= 10 * eps()
        @test relativeError(x.x, A \ rhs) <= 1e-12
    end
end

DEBUGGING &&
@testset "delayed pivots and root blocks in the solvers" begin
    # The strictest pivot threshold delays pivots to the roots, where they are
    # diagonalized: the solvers stay exact.
    rng = Xoshiro(78)
    strict = PointwiseFactorization(; pivotThreshold = 1.0)
    for shift in (8.0, -1.0)
        q = sparseCoupledQuadratic(rng, Float64, shift)
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))
        @test relativeError(solve(q;
                                  method = DirectSolve(; pointwise = strict)).x,
                            A \ rhs) <= 1e3 * condition * eps()
        @test abs(
            definiteCheck(q; method = DirectEigen(; pointwise = strict)).λ -
            λexact[1]) <= 1e3 * eps() * normBound(q)
    end
end

DEBUGGING &&
@testset "blocked solves in the high-precision tiers \
          ($T)" for T in (EXTENDED ? (Double64, Complex{Double64}, BigFloat) :
                          (Double64, BigFloat))
    rng = Xoshiro(75)
    for build in (coupledQuadratic, sparseCoupledQuadratic)
        q = build === coupledQuadratic ? build(rng, T, 4.0; n₁ = 3) :
            build(rng, T, 4.0; m = 6)
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(λexact[end] / λexact[1])
        result = solve(q)
        @test relativeError(result.x, A \ rhs) <= 1e3 * condition * ε(T)
        @test result.residual <= 100 * ε(T)
        @test 0 < result.factorizationError <= 100 * ε(T)
        eigen = definiteCheck(q)
        @test abs(eigen.λ - λexact[1]) <= 1e3 * ε(T) * normBound(q)
        @test eigen.negativeCount == 0
    end
end

# One workspace serves every call below (methods, shapes and structures mixed,
# each round twice), and each call agrees bit for bit with the same call on a
# fresh workspace; no returned array lives in the workspace. The structures:
# no couplings, pairs only (shift-invariant), components of 2 to 5 at a
# definite and an indefinite shift, and random components.
DEBUGGING &&
@testset "workspaces: reuse is bit for bit ($(B.name), $T)" for B in BACKENDS,
                                                                T in B.eltypes
    rng = Xoshiro(79)
    pairsOnly = Quadratic{T}(8; b = rnd(rng, T, 8),
                             D = Diagonal(real(T).(2 .+ rand(rng, 8))),
                             lowRank = LowRank(rnd(rng, T, 8, 1),
                                               rnd(rng, T, 1),
                                               ones(real(T), 1, 1)),
                             couplings = [PointwiseCoupling(1, 2,
                                                            rnd(rng, T, 4))],
                             blockSizes = [4, 4])
    quadratics = [definiteQuadratic(rng, T, 12), pairsOnly,
                  coupledQuadratic(rng, T, 8.0), coupledQuadratic(rng, T, 0.0),
                  sparseCoupledQuadratic(rng, T, 8.0)]
    sameResult(a, b) = all(fieldnames(typeof(a))) do name
        x, y = getfield(a, name), getfield(b, name)
        x isa AbstractArray ?
        (y isa AbstractArray && isequal(Array(x), Array(y))) : isequal(x, y)
    end
    stored(workspace) = Iterators.flatten(value isa Workspace ? stored(value) :
                                          (value,)
    # nested ones too
                                          for value in values(workspace.arrays))
    inWorkspace(result, workspace) = any(fieldnames(typeof(result))) do name
        x = getfield(result, name)
        x isa AbstractArray &&
            any(array -> array isa AbstractArray && Base.mightalias(x, array),
                stored(workspace))
    end
    workspace = Workspace()
    for q in B.to.(quadratics), round in 1:2
        W = B.to(rnd(rng, T, q.n, 3))
        calls = [w -> solve(q; workspace = w), w -> solve(q, W; workspace = w),
                 w -> solve(q, W[:, 1]; workspace = w),
                 w -> solve(q; method = ConjugateGradient(), workspace = w),
                 w -> solve(q, W; method = ConjugateGradient(), workspace = w),
                 w -> definiteCheck(q; workspace = w),
                 w -> definiteCheck(q; method = PreconditionedLanczos(T),
                                    workspace = w)]
        for call in calls
            reused = call(workspace)
            @test sameResult(call(Workspace()), reused)
            @test !inWorkspace(reused, workspace)
        end
    end
    @test sprint(show, workspace) ==
          "Workspace($(length(workspace.arrays)) arrays)"
    @test isempty(empty!(workspace).arrays)
    # Arrays are kept by the device of the data: a view shares its parent's,
    # and views of host and device arrays do not meet.
    A = B.to(zeros(T, 4, 3))
    @test workspaceArray(workspace, :probe, view(A, :, 1:2), T, 5) ===
          workspaceArray(workspace, :probe, A, T, 5)
    host = workspaceArray(workspace, :probe, view(zeros(T, 4, 3), [1, 3], :),
                          T, 6)
    @test host isa Vector{T}
    if jlArraysHold(T)
        device = workspaceArray(workspace, :probe,
                                view(JLArray(zeros(T, 4, 3)), [1, 3], :), T,
                                6)
        @test device isa JLArray{T}
    end
end

# The LAPACK route on its own: with it selected, every solver path runs
# without calling faer and without copying an operand that BLAS cannot read
# (structures built under it included, which take SuiteSparse's ordering), and
# its results agree with faer's to rounding, where faer's library is built.
@testset "the LAPACK route: no faer, no copies, faer's results" begin
    rng = Xoshiro(81)
    for T in (Float64, ComplexF64)
        build() = (definiteQuadratic(rng, T, 12), coupledQuadratic(rng, T, 8.0),
                   coupledQuadratic(rng, T, 0.0),
                   sparseCoupledQuadratic(rng, T, 8.0))
        runAll(q) = (W = rnd(Xoshiro(5), T, q.n, 3); workspace = Workspace();
                     (solve(q; workspace), solve(q, W; workspace),
                      definiteCheck(q; workspace),
                      solve(q; method = ConjugateGradient(), workspace),
                      definiteCheck(q; method = PreconditionedLanczos(T),
                                    workspace)))
        seed = rand(rng, UInt)
        previous = setCPUBackend!(LapackBackend())
        lapack = try
            faerCalls, copies = Quadratics._faerCalls[],
                                Quadratics._blasCopies[]
            results = map(runAll, (Random.seed!(rng, seed); build()))
            @test Quadratics._faerCalls[] == faerCalls
            @test Quadratics._blasCopies[] == copies
            results
        finally
            setCPUBackend!(previous)
        end
        FaerBackend() in CPU_BACKENDS || continue
        setCPUBackend!(FaerBackend())
        faer = try
            map(runAll, (Random.seed!(rng, seed); build()))
        finally
            setCPUBackend!(previous)
        end
        for (l, f) in zip(lapack, faer)
            (direct, fields, eigen, cg, lanczos) = l
            (directF, fieldsF, eigenF, cgF, lanczosF) = f
            @test direct.status === directF.status &&
                  direct.negativeCount == directF.negativeCount
            @test direct.x ≈ directF.x rtol = 1e-8
            @test fields.x ≈ fieldsF.x rtol = 1e-8
            @test eigen.λ ≈ eigenF.λ atol = 1e-12 * max(1, abs(eigenF.λ))
            @test eigen.negativeCount == eigenF.negativeCount
            # the same eigenvector, up to phase
            @test abs(dot(eigen.w, eigenF.w)) ≈ 1 atol = 1e-6
            @test cg.status === cgF.status
            cg.status === :converged && @test cg.x ≈ cgF.x rtol = 1e-6
            @test lanczos.status === lanczosF.status
            lanczos.status === :converged &&
                @test abs(lanczos.λ - lanczosF.λ) <=
                      1e-8 * max(1, abs(lanczosF.λ))
        end
    end
end

# Several duals at once on one machine: each task with its own workspace, the
# results bit for bit those of the same calls one after another. One quadratic
# has components enough for several chunks, so the sparse engine also runs on
# threads inside the calls (CI runs the tests with two threads).
@testset "several duals at once" begin
    rng = Xoshiro(82)
    # 6000 coupled coordinates: two chunks
    width, K = 1500, 4
    chains = Quadratic(width * K; b = randn(rng, width * K),
                       D = Diagonal(1 .+ rand(rng, width * K)),
                       couplings = [PointwiseCoupling(k, k + 1,
                                                      0.4 .* randn(rng, width))
                                    for k in 1:K-1],
                       lowRank = LowRank(randn(rng, width * K, 2) ./ 50,
                                         randn(rng, 2), [2.0 0.5; 0.5 1.0]),
                       blockSizes = fill(width, K))
    @test length(chains.pointwise.sparse.chunks) > 1
    quadratics = [chains, coupledQuadratic(rng, Float64, 8.0),
                  sparseCoupledQuadratic(rng, ComplexF64, 0.0),
                  definiteQuadratic(rng, ComplexF64, 30)]
    calls(q, workspace) = (
        solve(q; workspace),
        definiteCheck(q; workspace),
        solve(q; method = ConjugateGradient(), workspace),
        definiteCheck(q; method = PreconditionedLanczos(eltype(q)), workspace))
    oneByOne = [calls(q, Workspace()) for q in quadratics]
    atOnce = fetch.([Threads.@spawn calls(q, Workspace()) for q in quadratics])
    for (a, b) in zip(oneByOne, atOnce), (x, y) in zip(a, b)
        @test all(isequal(getfield(x, f), getfield(y, f))
                  for f in fieldnames(typeof(x)))
    end
end

DEBUGGING &&
@testset "a large toy, end to end" begin
    # 2400 coordinates in 20 blocks of 120, chained block to block by identity
    # couplings: 120 components of 20 coordinates, through the sparse
    # factorization; groups on two blocks and on every block.
    rng = Xoshiro(76)
    width, K = 120, 20
    n = width * K
    couplings = [PointwiseCoupling(k, k + 1, 0.3 .* randn(rng, width))
                 for k in 1:K-1]
    groups = [LowRank(randn(rng, 2width, 2), randn(rng, 2), [2.0 0.5; 0.5 1.0];
                      support = [1, K]),
              LowRank(randn(rng, n) ./ sqrt(n), 0.5, 3.0)]
    q = Quadratic(n; b = randn(rng, n), D = Diagonal(1 .+ rand(rng, n)),
                  lowRank = groups, couplings, blockSizes = fill(width, K))
    @test q.pointwise.largest == K && q.pointwise.sparse.components == width
    Q = homogeneousMatrix(q)
    A, rhs = -Q[2:end, 2:end], Q[2:end, 1]
    x = solve(q)
    @test x.status === :converged && x.residual <= 10 * eps()
    @test norm(x.x - A \ rhs) <= 1e-12 * norm(A \ rhs)
    λmin = eigmin(Hermitian(A))
    eigen = definiteCheck(q)
    @test abs(eigen.λ - λmin) <= 1e-12 * normBound(q) &&
          eigen.negativeCount == 0
    lanczos = definiteCheck(q; method = PreconditionedLanczos())
    @test lanczos.status === :converged &&
          abs(lanczos.λ - λmin) <= 1e-9 * normBound(q)
    cg = solve(q; method = ConjugateGradient())
    @test cg.status === :converged && norm(cg.x - x.x) <= 1e-8 * norm(x.x)
end

@testset "normBound of a chain past the order of all its eigenvalues" begin
    # A chain of 181 blocks, three columns a link: 540 stacked columns, whose
    # Gram matrix is a band, past the order where the factored term is a
    # bound proven by a factorization (`_gramNorm²`; developer notes §9,
    # "The scale of a long chain"). The bound against the largest eigenvalue
    # of A formed densely from the parts, and the solve against that system.
    rng = Xoshiro(38)
    rows, links = 4, 180
    n = rows * (links + 1)
    d = 1 .+ rand(rng, n)
    A = Matrix(Diagonal(d))
    groups = map(1:links) do link
        U, c = randn(rng, 2rows, 3), 1 .+ rand(rng, 3)
        range = rows*(link-1)+1:rows*(link+1)
        A[range, range] .+= U * Diagonal(c) * U'
        LowRank(U, zeros(3), Matrix(Diagonal(c)); support = [link, link + 1])
    end
    b = randn(rng, n)
    q = Quadratic(n; b, D = Diagonal(d), lowRank = groups,
                  blockSizes = fill(rows, links + 1))
    gram = Quadratics._stackedGram(q.layout, q.lowRank)
    @test size(gram, 1) == 3 * links > Quadratics._PROVEN_ORDER
    @test Quadratics._halfBand(gram) == 5
    λ = eigmax(Hermitian(A .- Diagonal(d)))
    scale = Quadratics._factoredScale(q.lowRank, gram)
    @test λ * (1 - 1e-12) <= scale <= λ * (1 + 1e-10)
    @test opnorm(A) * (1 - 1e-12) <= normBound(q) <= maximum(d) + scale
    result = solve(q)
    @test result.status === :converged
    @test norm(A * result.x .- b) <= 1e-12 * norm(b)
end
