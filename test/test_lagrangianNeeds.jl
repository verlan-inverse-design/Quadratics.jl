# Tests for the solver features the Lagrangian builds on (developer notes §10):
# in-place solves and the combined solve of x⊛ and the fields,
# definiteCheck!, sum plans with the exact merging of fixed columns, core
# compression per connected component, the numerical rank, the direct solve
# without its status counts, and the definite check by inertia counts alone.
# Helpers (rnd, BACKENDS, exactSystem, exactEigen, definiteQuadratic,
# coupledQuadratic, sparseCoupledQuadratic, subsetSumLagrangian) come from
# helpers.jl.


# Every field of two results, arrays compared on the host, exactly.
sameFields(a, b) = all(fieldnames(typeof(a))) do name
    x, y = getfield(a, name), getfield(b, name)
    x isa AbstractArray ? (y isa AbstractArray && isequal(Array(x), Array(y))) :
    isequal(x, y)
end

# The structures of the solver tests: no couplings, pairs only, components of
# sizes 2 to 5 (definite and indefinite), larger irregular components, and the
# trivial ones (no diagonal; A = 0, where the direct solve breaks down).
function solverQuadratics(rng, T)
    pairsOnly = Quadratic{T}(8; b = rnd(rng, T, 8),
                             D = Diagonal(real(T).(2 .+ rand(rng, 8))),
                             lowRank = LowRank(rnd(rng, T, 8, 1),
                                               rnd(rng, T, 1),
                                               ones(real(T), 1, 1)),
                             couplings = [PointwiseCoupling(1, 2,
                                                            rnd(rng, T, 4))],
                             blockSizes = [4, 4])
    noDiagonal = Quadratic{T}(5; b = rnd(rng, T, 5),
                              lowRank = LowRank(rnd(rng, T, 5, 5), zeros(T, 5),
                                                Matrix{real(T)}(I, 5, 5)))
    return [definiteQuadratic(rng, T, 10), pairsOnly,
            coupledQuadratic(rng, T, 8.0), coupledQuadratic(rng, T, 0.0),
            sparseCoupledQuadratic(rng, T, 8.0),
            sparseCoupledQuadratic(rng, T, -1.0), noDiagonal,
            Quadratic{T}(3; b = rnd(rng, T, 3))]
end

# =============================================================================
# In-place solves and the combined solve
# =============================================================================

@testset "solve!: the combined solve is bit for bit solve(q) \
          and solve(q, W) ($(B.name), $T)" for B in BACKENDS,
                                               T in B.eltypes
    rng = Xoshiro(201)
    # Every method in Float64 on the CPU (and in the extended tier), the two
    # kinds elsewhere: the time is compilation, per method and element type.
    methods = (EXTENDED || (B.name == "CPU" && T === Float64)) ?
              [DirectSolve(T), DirectSolve(T; statusCounts = false),
               DirectSolve(T; smallDiagonal = Inf), ConjugateGradient(T),
               ConjugateGradient(T; preconditioner = :none)] :
              [DirectSolve(T), ConjugateGradient(T)]
    for q in B.to.(solverQuadratics(rng, T)), method in methods
        W = B.to(rnd(rng, T, q.n, 3))
        stationary, fields = solve(q; method), solve(q, W; method)
        x, Y = B.to(zeros(T, q.n)), similar(W)
        both = solve!(x, Y, q, W; method)
        @test both[1].x === x && both[2].x === Y
        @test sameFields(both[1], stationary) && sameFields(both[2], fields)
        # One at a time, a vector W, and a reused workspace.
        @test sameFields(solve!(similar(x), q; method), stationary)
        @test sameFields(solve!(similar(W), q, W; method), fields)
        @test sameFields(solve!(similar(x), q, W[:, 2]; method),
                         solve(q, W[:, 2]; method))
        workspace = Workspace()
        for round in 1:2
            again = solve!(similar(x), similar(W), q, W; method, workspace)
            @test sameFields(again[1], stationary) &&
                  sameFields(again[2], fields)
        end
        # Views of one matrix, a caller's moment factor [x Ŷ] (a
        # Lagrangian's evaluation slot hands in its fields as a view).
        moments = B.to(zeros(T, q.n, 5))
        viewed = solve!(view(moments, :, 1), view(moments, :, 2:4), q, W;
                        method)
        @test isequal(Array(viewed[1].x), Array(stationary.x)) &&
              isequal(Array(viewed[2].x), Array(fields.x))
        @test isequal(Array(moments[:, 2:4]), Array(fields.x))
    end
end

@testset "solve!: the breakdown, the checks and other devices" begin
    # A = 0: the direct solve breaks down and writes NaN into the caller's
    # array.
    q = Quadratic(3; b = [1.0, 2.0, 3.0])
    x = zeros(3)
    result = solve!(x, q)
    @test result.x === x &&
          all(isnan, x) &&
          result.status === :singular &&
          result.residual == Inf
    stationary, fields = solve!(zeros(3), zeros(3, 2), q, ones(3, 2))
    @test stationary.status === fields.status === :singular &&
          all(isnan, fields.x)

    rng = Xoshiro(202)
    q = definiteQuadratic(rng, Float64, 6)
    W = randn(rng, 6, 2)
    @test_throws DimensionMismatch solve!(zeros(5), q)
    @test_throws DimensionMismatch solve!(zeros(6, 3), q, W)
    # a matrix W needs a matrix
    @test_throws DimensionMismatch solve!(zeros(6), q, W)
    @test_throws ArgumentError solve!(zeros(Float32, 6), q)
    @test_throws ArgumentError solve!(zeros(ComplexF64, 6), q)
    # the fields of complex sources are complex
    @test_throws ArgumentError solve!(zeros(6, 2), q, ComplexF64.(W))
    shared = zeros(6, 3)
    @test_throws ArgumentError solve!(view(shared, :, 1), view(shared, :, 1:2),
                                      q, W)
    # in place over the sources
    @test_throws ArgumentError solve!(W, q, W)
    # over the right-hand side
    @test_throws ArgumentError solve!(q.b, q)
    @test_throws ArgumentError solve!(zeros(6), W, q, W)
    # Integer sources promote, as in solve.
    @test sameFields(solve!(zeros(6, 2), q, [1 0; 0 1; 1 1; 0 0; 2 1; 0 3]),
                     solve(q, [1 0; 0 1; 1 1; 0 0; 2 1; 0 3]))

    # Outputs on the host for a quadratic on the device: formed there, copied
    # into the caller's arrays, with a warning; the results name the caller's.
    qd, Wd = adapt(JLArray, q), adapt(JLArray, W)
    x, Y = zeros(6), zeros(6, 2)
    both = @test_logs (:warn, r"solve!: an output is on the host") match_mode =
        :any solve!(x, Y, qd, Wd)
    @test both[1].x === x && both[2].x === Y
    @test x == Array(solve(qd).x) && Y == Array(solve(qd, Wd).x)
    y = zeros(6)
    @test solve!(y, qd).x === y && y == Array(solve(qd).x)
end

@testset "definiteCheck!: the eigenvector into the \
          caller's vector ($(B.name), $T)" for B in BACKENDS,
                                               T in B.eltypes
    rng = Xoshiro(203)
    for q in B.to.(solverQuadratics(rng, T)[1:6]),
        method in (DirectEigen(T), PreconditionedLanczos(T),
                   PreconditionedLanczos(T; preconditioner = :none))
        reference = definiteCheck(q; method, rng = Xoshiro(7))
        w = B.to(zeros(T, q.n))
        result = definiteCheck!(w, q; method, rng = Xoshiro(7))
        @test result.w === w && isequal(Array(w), Array(reference.w))
        @test sameFields(Quadratics._withEigenvector(result, reference.w),
                         reference)
    end
    # The warm start may be the vector that receives the eigenvector.
    q = B.to(definiteQuadratic(rng, T, 8))
    w = B.to(rnd(rng, T, 8))
    reference = definiteCheck(q; method = PreconditionedLanczos(T),
                              warmStart = copy(w))
    @test isequal(Array(definiteCheck!(w, q; method = PreconditionedLanczos(T),
                                       warmStart = w).w), Array(reference.w))
    # InertiaCount has no eigenvector and leaves the vector alone.
    untouched = B.to(fill(T(7), 8))
    counts = definiteCheck!(untouched, q; method = InertiaCount(T))
    @test counts.w === nothing && all(==(T(7)), Array(untouched))
end

@testset "definiteCheck!: checks and other devices" begin
    rng = Xoshiro(204)
    q = definiteQuadratic(rng, Float64, 6)
    @test_throws DimensionMismatch definiteCheck!(zeros(5), q)
    @test_throws ArgumentError definiteCheck!(zeros(ComplexF64, 6), q)
    qd = adapt(JLArray, q)
    w = zeros(6)
    result = @test_logs((:warn, r"definiteCheck!: w is on the host"),
                        match_mode = :any, definiteCheck!(w, qd))
    @test result.w === w && w == Array(definiteCheck(qd).w)
end

# =============================================================================
# Sum plans and the exact merging of fixed columns
# =============================================================================

# The components of a quadratic on the host, for exact comparisons.
hostParts(q) = (q.c, q.b === nothing ? nothing : Array(q.b),
                q.D === nothing ? nothing : Array(q.D.diag),
                q.lowRank === nothing ? nothing :
                [(Array(g.U), Array(g.β), Array(g.C), g.support)
                 for g in q.lowRank],
                q.couplings === nothing ? nothing :
                [(x.k, x.l, x.rows, x.cols, Array(x.ξ)) for x in q.couplings])

# Level one of subsetSum.tex on n coordinates: the objective, the four interval
# product families (λR + νQ already combined into one term each: one written
# column, the fixed side as the second) and the scalar interval constraint,
# with the binary constraints' diagonal as a last term.
function levelOneTerms(rng, T, n; l = 3.0, u = 6.0)
    s = Float64.(rand(rng, 1:100, n))
    objective = Quadratic{T}(n; lowRank = LowRank(s, -(floor(sum(s) / 2) + 1)))
    product(side, t, a, α) = (r = rand(rng, n);
        Quadratic{T}(n;
                     lowRank = LowRank([((r .* side, sum(r .* t)), (a, α))];
                                       weights = [-1])))
    allOnes = ones(n)
    return [objective, product(allOnes, zeros(n), allOnes, -l),
            product(allOnes, zeros(n), -allOnes, u),
            product(-allOnes, allOnes, allOnes, -l),
            product(-allOnes, allOnes, -allOnes, u),
            Quadratic{T}(n;
                         lowRank = LowRank([((allOnes, -l), (-allOnes, u))];
                                           weights = [-1])),
            Quadratic{T}(n; b = rnd(rng, T, n),
                         D = Diagonal(real(T).(rand(rng, n))))]
end

@testset "sumPlan: without fixed columns, bit for bit the \
          sums of the terms ($(B.name), $T)" for B in BACKENDS,
                                                 T in B.eltypes
    rng = Xoshiro(205)
    # Placed terms with groups and couplings (test_blocks.jl's placement), and
    # level one.
    x₁ = randomQuadratic(rng, T, 3)
    y = Quadratic{T}(4; b = rnd(rng, T, 4), D = Diagonal(rnd(rng, real(T), 4)),
                     lowRank = LowRank(rnd(rng, T, 4, 2), rnd(rng, T, 2),
                                       Hermitian(rnd(rng, T, 2, 2) + 2I)))
    coupled = Quadratic{T}(7; D = Diagonal(rnd(rng, real(T), 7)),
                           couplings = PointwiseCoupling(1, 2, [1, 3], [2, 4],
                                                         rnd(rng, T, 2)),
                           lowRank = LowRank(rnd(rng, T, 7, 1), rnd(rng, T, 1),
                                             ones(real(T), 1, 1)),
                           blockSizes = [3, 4])
    cases = [([place(x₁, [1]), place(y, [3]), place(coupled, [1, 3])],
              [3, 2, 4]),
             # the coupling reversed
             ([place(coupled, [3, 1]), place(y, [1]), place(x₁, [3])],
              [4, 2, 3]), (levelOneTerms(rng, T, 6), nothing)]
    for (terms, blockSizes) in cases
        terms = [t isa Quadratic ? B.to(t) : place(B.to(t.q), t.into)
                 for t in terms]
        α = rnd(rng, real(T), length(terms))
        plan = sumPlan(terms; blockSizes)
        @test hostParts(weightedSum(α, plan)) ==
              hostParts(weightedSum(α, terms; blockSizes))
        dest, destTerms = weightedSum(α, plan),
                          weightedSum(α, terms; blockSizes)
        β = rnd(rng, real(T), length(terms))
        weightedSum!(dest, β, plan)
        weightedSum!(destTerms, β, terms)
        @test isequal(hostParts(dest), hostParts(destTerms))
        @test occursin("SumPlan($(length(terms)) terms", sprint(show, plan))
    end
    # The plan refers to the terms: values written into them later are summed.
    terms = B.to.(levelOneTerms(rng, T, 5))
    plan = sumPlan(terms)
    dest = weightedSum(ones(7), plan)
    terms[7].b .*= 3
    terms[2].lowRank[1].U[:, 1:1] .*= -2
    weightedSum!(dest, ones(7), plan)
    @test isequal(hostParts(dest), hostParts(weightedSum(ones(7), terms)))
end

@testset "sumPlan: fixed columns merge exactly \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(206)
    n = 6
    terms = B.to.(levelOneTerms(rng, T, n))
    fixedColumns = [:all, [2], [2], [2], [2], :all, nothing]
    α = [1.0, 0.7, 1.3, 0.2, 2.1, 0.9, 1.0]
    plain = weightedSum(α, terms)
    plan = sumPlan(terms; fixedColumns)
    merged = weightedSum(α, plan)
    # 7 columns instead of 11: s, the four written columns, (1, −l) and (−1, u).
    @test size(only(plain.lowRank).U, 2) == 11 &&
          size(only(merged.lowRank).U, 2) == 7
    @test occursin("ranks [7] (1 with merged columns)", sprint(show, plan))
    # U and β copied, never rounded: each merged column is its source's.
    U, Ūplain, β = Array(only(merged.lowRank).U), Array(only(plain.lowRank).U),
                   Array(only(merged.lowRank).β)
    @test U == Ūplain[:, [1, 2, 3, 4, 5, 6, 8]] &&
          β == Array(only(plain.lowRank).β)[[1, 2, 3, 4, 5, 6, 8]]
    # C = Pᵀ blockdiag(αₜCₜ) P, and the same quadratic as the plain sum to
    # rounding.
    stacked = Array(only(plain.lowRank).C)
    P = zeros(11, 7)
    for (i, k) in enumerate([1, 2, 3, 4, 5, 6, 3, 7, 5, 3, 5])
        P[i, k] = 1
    end
    @test Array(only(merged.lowRank).C) ≈
          P' * stacked * P rtol = 10 * eps(real(T))
    Qm, Qp = homogeneousMatrix(merged), homogeneousMatrix(plain)
    @test norm(Array(Qm) - Array(Qp)) <= 10 * eps(real(T)) * norm(Array(Qp))
    xv, Yv = B.to(rnd(rng, T, n)), B.to(rnd(rng, T, n, 2))
    @test within(pair(merged, xv, Yv),
                 pair(plain, xv, Yv)) rtol = 1e3 * eps(real(T))
    # In place, at other weights, through the plan.
    weightedSum!(merged, 2 .* α, plan)
    @test isequal(hostParts(merged), hostParts(weightedSum(2 .* α, plan)))
    @test norm(Array(homogeneousMatrix(merged)) - 2 .* Array(Qp)) <=
          20 * eps(real(T)) * norm(Array(Qp))
    # A destination of the unmerged structure does not fit.
    @test_throws ArgumentError weightedSum!(plain, α, plan)
end

@testset "sumPlan: what merges and what does not" begin
    rng = Xoshiro(207)
    n = 5
    u, a = randn(rng, n), randn(rng, n)
    product(side, offset) = Quadratic(n;
                                      lowRank = LowRank([((side, offset),
                                                          (a, -1.0))];
                                                        weights = [-1]))
    terms = [product(u, 0.5), product(copy(u), 0.5), product(copy(u), 0.25)]
    # Columns not declared fixed never merge, equal or not.
    @test size(
        only(
            weightedSum(
                ones(3), sumPlan(terms; fixedColumns = [[2], [2], [2]])
            ).lowRank
        ).U,
        2) == 4
    # Declared fixed: the equal sides (u, 0.5) merge, (u, 0.25) has another
    # offset.
    plan = sumPlan(terms; fixedColumns = [[1, 2], [1, 2], [1, 2]])
    merged = weightedSum([1.0, -1.0, 2.0], plan)
    @test size(only(merged.lowRank).U, 2) == 3
    @test homogeneousMatrix(merged) ≈
          homogeneousMatrix(weightedSum([1.0, -1.0, 2.0], terms)) atol = 1e-14
    # Cancelling weights cancel exactly in the core: R − R is the zero form.
    cancelled = weightedSum([1.0, -1.0],
                            sumPlan(terms[1:2]; fixedColumns = [:all, :all]))
    @test size(only(cancelled.lowRank).U, 2) == 2 &&
          all(iszero, only(cancelled.lowRank).C)
    # Equal columns in the stacking of the container merge across placements
    # that reorder blocks: a side on blocks (1, 2) placed reversed meets the
    # same side stored on blocks (2, 1)'s order.
    v₁, v₂, w₁, w₂ = randn(rng, 2), randn(rng, 3), randn(rng, 2), randn(rng, 3)
    p1 = Quadratic(5;
                   lowRank = LowRank([((1 => v₁, 0.0), (2 => w₂, 1.0))];
                                     weights = [-1]), blockSizes = [2, 3])
    p2 = Quadratic(5;
                   lowRank = LowRank([((1 => v₂, 0.0), (2 => w₁, 1.0))];
                                     weights = [-1]), blockSizes = [3, 2])
    terms = [place(p1, [1, 2]), place(p2, [2, 1])]
    # p1's (v₁ on block 1, 0) and p2's (v₂ on its block 1 = container block 2,
    # 0) differ; nothing equal: no merge.
    @test sumPlan(terms; blockSizes = [2, 3],
                  fixedColumns = [:all, :all]).merges == [nothing]
    p3 = Quadratic(5;
                   lowRank = LowRank([(((2 => v₁), 0.0), (1 => w₂, 2.0))];
                                     weights = [1]), blockSizes = [3, 2])
    plan = sumPlan([place(p1, [1, 2]), place(p3, [2, 1])]; blockSizes = [2, 3],
                   fixedColumns = [:all, :all])
    # (v₁ on container block 1, 0) merged
    @test Quadratics._planRank(plan, 1) == 3
    merged = weightedSum([1.0, 1.0], plan)
    plain = weightedSum([1.0, 1.0], [place(p1, [1, 2]), place(p3, [2, 1])];
                        blockSizes = [2, 3])
    @test homogeneousMatrix(merged) ≈ homogeneousMatrix(plain) atol = 1e-14

    # Checks of fixedColumns.
    q = terms[1].q
    groups = Quadratic(7;
                       lowRank = [LowRank(randn(rng, 3, 1), [0.0], ones(1, 1);
                                          support = [1]),
                                  LowRank(randn(rng, 4, 1), [0.0], ones(1, 1);
                                          support = [2])], blockSizes = [3, 4])
    @test_throws DimensionMismatch sumPlan([q]; fixedColumns = [:all, :all])
    @test_throws ArgumentError sumPlan([q]; fixedColumns = [:some])
    # a rank-2 group has columns 1:2
    @test_throws ArgumentError sumPlan([q]; fixedColumns = [[3]])
    @test_throws ArgumentError sumPlan([q]; fixedColumns = [[1, 1]])
    # two groups need two lists
    @test_throws ArgumentError sumPlan([groups]; fixedColumns = [[1]])
    @test sumPlan([groups]; fixedColumns = [[[1], Int[]]]).merges ==
          [nothing, nothing]
    @test sumPlan([groups]; fixedColumns = [Int[]]).merges == [nothing, nothing]
    @test_throws DimensionMismatch weightedSum(ones(2), sumPlan([q]))
    @test_throws DimensionMismatch weightedSum!(copy(q), ones(2), sumPlan([q]))

    # A plan of device terms reassembles a host destination, with a warning.
    terms = levelOneTerms(rng, Float64, 4)
    plan = sumPlan(adapt.(JLArray, terms))
    dest = weightedSum(ones(7), terms)
    @test_logs((:warn,
                r"weightedSum!: the plan's terms are on another device"),
               match_mode = :any, weightedSum!(dest, 2 .* ones(7), plan))
    @test isequal(hostParts(dest), hostParts(weightedSum(2 .* ones(7), terms)))
end

@testset "weightedSum: a new sum is the quadratic the constructor makes of \
          its parts, each formed once ($(B.name), $T)" for B in BACKENDS,
                                                           T in B.eltypes
    # Until 2026-12-12 the parts of a new sum went through the keyword
    # constructor, which copied them again (developer notes §4): the sum is
    # that quadratic, field by field and type by type (`sameStructure`,
    # test_pointwise.jl), and weightedSum! into it gives the new sum.
    rng = Xoshiro(207)
    RealT = real(T)
    # A narrower term, whose parts are formed in its type and converted.
    S = T in (Float64, ComplexF64) ? (T <: Complex ? ComplexF32 : Float32) : T
    m = 4
    M = rnd(rng, T, 2, 2)
    wide = Quadratic{T}(
        3m; c = randn(rng), b = rnd(rng, T, 3m),
        D = [OffsetDiagonal(RealT.(1 .+ rand(rng, 3m)), rnd(rng, T, 3m)),
             OffsetDiagonal(RealT.(rand(rng, 3m)), rnd(rng, T, 3m);
                            support = [2])],
        lowRank = [LowRank(rnd(rng, T, 2m, 2), rnd(rng, T, 2), M + M';
                           support = [1, 3]),
                   LowRank(rnd(rng, T, 3m, 1), rnd(rng, T, 1),
                           ones(T, 1, 1))],
        blockSizes = [m, m, m],
        couplings = [PointwiseCoupling(1, 2, rnd(rng, T, m)),
                     PointwiseCoupling(2, 3, [1, 3], [2, 4],
                                       rnd(rng, T, 2))])
    narrow = Quadratic{S}(
        2m; b = rnd(rng, S, 2m), D = real(S).(rand(rng, 2m)),
        lowRank = LowRank(rnd(rng, S, m, 1), rnd(rng, S, 1), ones(S, 1, 1);
                          support = [2]),
        blockSizes = [m, m],
        couplings = PointwiseCoupling(1, 2, [2, 4], [1, 3], rnd(rng, S, 2)))
    H = rnd(rng, T, m, m)
    rule = Quadratics.DenseRule((H + H') / 2)
    ruled(weight) = Quadratic{T}(
        2m; D = RealT.(randn(rng, 2m)), blockSizes = [m, m],
        couplings = PointwiseCoupling(1, 2, [1, 2, 4], [1, 2, 3],
                                      rnd(rng, T, 3)),
        rules = Quadratics.RuleTerm(
            1, rule, Quadratics.DiagonalParameter(RealT(weight),
                                                  RealT.(randn(rng, m)))))
    # Placed, the narrow term's blocks reversed (its coupling conjugated).
    cases = [[wide, place(narrow, [3, 1])], [ruled(1.5), ruled(0.5)]]
    for terms in cases
        terms = [t isa Quadratic ? B.to(t) : place(B.to(t.q), t.into)
                 for t in terms]
        α = rnd(rng, RealT, length(terms))
        sum = weightedSum(α, terms)
        @test eltype(sum) == T
        built = Quadratic{T}(
            sum.n; c = sum.c, b = sum.b,
            D = sum.offsets === nothing ? sum.D : sum.offsets,
            lowRank = sum.lowRank, blockSizes = sum.layout.sizes,
            couplings = sum.couplings, rules = sum.rules,
            completeSquares = false)
        @test sameStructure(sum, built)
        plan = sumPlan(terms)
        @test sameStructure(weightedSum(α, plan), sum)
        β = rnd(rng, RealT, length(terms))
        @test sameStructure(weightedSum!(weightedSum(α, plan), β, plan),
                            weightedSum(β, plan))
    end
end

# =============================================================================
# Core compression per connected component, and the numerical rank
# =============================================================================

@testset "core components: the pattern and the kept factorization" begin
    @test Quadratics._coreComponents([1.0 0 0; 0 2 0; 0 0 3]) == [[1], [2], [3]]
    @test Quadratics._coreComponents([1.0 0 1; 0 2 0; 1 0 3]) == [[1, 3], [2]]
    @test Quadratics._coreComponents([1.0 1 0; 1 2 1; 0 1 3]) == [[1, 2, 3]]
    @test Quadratics._coreComponents([0.0 0 0 0; 0 0 0 1; 0 0 5 0; 0 1 0 0]) ==
          [[1], [2, 4], [3]]
    @test Quadratics._coreComponents(zeros(0, 0)) == Vector{Int}[]
    tolerance = 100 * eps()
    # Every column alone: its diagonal entry, exactly, a zero one dropped.
    @test Quadratics._keptDecomposition([2.0 0 0; 0 0 0; 0 0 -1], ones(3),
                                        tolerance) ==
          ([2.0, -1.0], nothing, [1, 3])
    # Mixed: the columns alone keep their diagonal entries, unrotated, and a
    # pair is diagonalized by a rotation.
    M = [4.0 0 0 0; 0 0 -0.5 0; 0 -0.5 0 0; 0 0 0 -2]
    values, Q, pieces = Quadratics._keptDecomposition(M, ones(4), tolerance)
    @test values == [4.0, -0.5, 0.5, -2.0]
    @test Q[:, 1] == [1, 0, 0, 0] && Q[:, 4] == [0, 0, 0, 1]
    @test Q' * M * Q ≈ Diagonal(values) atol = 1e-15
    @test [p[1] for p in pieces] == [[1], [2, 3], [4]] &&
          pieces[1][2] === nothing &&
          pieces[3][2] === nothing
    # Balanced, with scales 2⁻¹⁰ and 2¹⁰ on the joined columns: the columns
    # alone untouched, and C = TΛTᴴ for the factor T = N⁻¹Q̃.
    values, T, _ = Quadratics._keptDecomposition(M, [1.0, 2.0^-10, 2.0^10, 1],
                                                 tolerance)
    @test values == [4.0, -0.5, 0.5, -2.0] && T[:, [1, 4]] == Q[:, [1, 4]]
    # T is not orthogonal: TΛTᴴ rounds on the scale ‖T‖²‖Λ‖ (2²⁰ here).
    @test T * Diagonal(values) * T' ≈ M atol = 1e3 * eps() *
          opnorm(T)^2 * maximum(abs, values)
    # A connected core: its inertia, its values in order, and C = TΛTᴴ.
    M = [1.0 2 0; 2 1 3; 0 3 1]
    values, T, pieces = Quadratics._keptDecomposition(M, [4.0, 0.25, 1.0],
                                                      tolerance)
    @test count(>(0), values) == count(>(0), eigvals(M)) &&
          count(<(0), values) == count(<(0), eigvals(M))
    @test issorted(values) && length(pieces) == 1
    @test T * Diagonal(values) * T' ≈ M atol = 1e3 * eps() *
          opnorm(T)^2 * maximum(abs, values)
    @test Quadratics._columnScales([9.0 0; 0 0.0]) == [2.0, 1.0]
end

@testset "core components are factored to the accuracy of their entries: \
          $T" for T in (Float64, ComplexF64, Double64)
    RealT = real(T)
    tolerance = 100 * eps(RealT)
    phase = T <: Complex ? cis(RealT(0.7)) : one(T)
    # A pair: a fixed side with a diagonal entry beside a written side at a
    # tiny multiplier, H = [4 b; b̄ 0]. Its small eigenvalue,
    # −2|b|²/(4 + √(16 + 4|b|²)), lies far below ε times the large one, which
    # a normwise eigensolver returns as rounding noise or zero (developer
    # notes §6); it is kept to a few ε of itself.
    # (Double64 holds its low word in Float64's range, so its precision
    # fades below about 10⁻²⁷⁰: its smallest b is larger.)
    for b in RealT.((-4.7e-10, 1e-30, precision(RealT) > 53 ? 3e-130 : 3e-150))
        H = T[4 b * phase; b * conj(phase) 0]
        values, Q = Quadratics._pivotedFactor(H, tolerance)
        small = -2 * big(b)^2 / (4 + sqrt(16 + 4 * big(b)^2))
        @test length(values) == 2
        @test abs(values[1] - small) <= 4 * eps(RealT) * abs(small)
        @test abs(values[2] - (4 - small)) <= 4 * eps(RealT) * 4
        # The pair's rotation is unitary.
        @test Q' * Q ≈ I atol = 10 * eps(RealT)
    end
    # Kahan's determinant where ac and |ξ|² cancel to 2⁻⁸⁰ of their size.
    a, c, ξ = 1 + RealT(2)^-40, 1 - RealT(2)^-40, one(T)
    @test Quadratics._determinant2(a, c, ξ) == -RealT(2)^-80
    μ₁, μ₂ = Quadratics._accurateEigen2(a, c, ξ)
    # Each to a few ε of itself (the larger from the rotation, the other as
    # det/μ₁), against 1 ± √(1 + 2⁻⁸⁰): 2 and −2⁻⁸¹ to 2⁻⁸², which is below
    # Float64's ε but not Double64's.
    exact₁ = 1 + sqrt(1 + big(2)^-80)
    @test within(μ₁, exact₁) rtol = 4 * eps(RealT)
    @test within(μ₂, -big(2)^-80 / exact₁) rtol = 4 * eps(RealT)
    # A star: the fixed side joined to three written sides, rank two. The
    # factorization keeps two values, and the matrix they represent has the
    # star's small eigenvalue to a few ε of itself and its null space to
    # its rounding.
    rng = Xoshiro(211)
    b = RealT.([4.7e-10, -1e-9, 3e-10]) .* phase
    H = zeros(T, 4, 4)
    H[1, 1] = 4
    H[2:4, 1] .= conj.(b)
    H[1, 2:4] .= b
    values, Q = Quadratics._pivotedFactor(H, tolerance)
    @test length(values) == 2 && count(<(0), values) == 1
    represented = setprecision(BigFloat, 512) do
        R = big.(Q) * Diagonal(big.(values)) * big.(Q)'
        hermitianEigen(JuliaBackend(), (R + R') / 2)[1]
    end
    small = -2 * sum(abs2, big.(b)) / (4 + sqrt(16 + 4 * sum(abs2, big.(b))))
    @test abs(represented[1] - small) <= 10 * eps(RealT) * abs(small)
    @test maximum(abs, represented[2:3]) <= 10 * eps(RealT) * abs(small)
    # Leaves comparable to the hub take a 2 × 2 pivot; the factor is exact to
    # rounding on the scale of the entries.
    H = T[0 3 2 0.5; 3 0 0 0; 2 0 0 0; 0.5 0 0 0]
    values, Q = Quadratics._pivotedFactor(H, tolerance)
    @test length(values) == 2 && count(<(0), values) == 1
    @test Q * Diagonal(values) * Q' ≈ H atol = 100 * eps(RealT) * 3
end

@testset "a product core rotates in a balanced basis: its columns stay \
          apart ($(B.name))" for B in REAL_BACKENDS
    # A product of a small written side u (norm about 10⁻³) and the fixed
    # side 1 (norm √n): rotated by the core's own eigenvectors they gave
    # (u ± 1)/√2, nearly parallel; in the balanced basis (û ± 1̂)/√2.
    rng = Xoshiro(209)
    n = 400
    u = 1e-3 .* rand(rng, n) ./ sqrt(n)
    q = B.to(Quadratic(n; D = Diagonal(1 .+ rand(rng, n)),
                       lowRank = LowRank([((u, 0.1), (ones(n), -2.0))];
                                         weights = [-1])))
    compressed = Quadratics._compress(q, 100 * eps())
    U₊ = Array(only(compressed.groups).U)
    G = U₊' * U₊
    @test abs(G[1, 2]) / sqrt(G[1, 1] * G[2, 2]) < 0.9
    @test sign.(compressed.Λhost) == [-1, 1]
    A, rhs = exactSystem(q)
    @test relativeError(solve(q).x, A \ rhs) <= 1e3 * eps()
end

# A Lagrangian's factor group: the objective's column, a product constraint's
# two joined columns, and a rank-one constraint's column with a weight, so the
# core has three components; plus a diagonal, and with `coupled` an auxiliary
# block coupled entrywise (the factor-basis path).
function mixedCoreQuadratic(rng, T; coupled = false)
    n = 8
    s = Float64.(rand(rng, 1:30, n))
    objective = Quadratic{T}(n; lowRank = LowRank(s, -(sum(s) / 2 + 1)))
    product = Quadratic{T}(n;
                           lowRank = LowRank([((rnd(rng, T, n), rnd(rng, T)),
                                               (ones(T, n), -T(3)))];
                                             weights = [-1]))
    rankOne = Quadratic{T}(n;
                           lowRank = LowRank(rnd(rng, T, n), rnd(rng, T), 0.25))
    constraints = Quadratic{T}(n; b = rnd(rng, T, n),
                               D = Diagonal(real(T).(20 .+ rand(rng, n))))
    terms, α = [objective, product, rankOne, constraints], [1.0, 0.5, -1.0, 1.0]
    coupled || return weightedSum(α, terms)
    auxiliary = auxiliaryBlock(T, 20 .+ rand(rng, n), rnd(rng, T, n))
    return weightedSum(vcat(α, 1.0),
                       vcat([place(t, [1]) for t in terms], auxiliary))
end

@testset "core compression per component: exact columns, \
          exact results ($(B.name), $T)" for B in BACKENDS,
                                             T in B.eltypes
    rng = Xoshiro(208)
    for coupled in (false, true)
        q = B.to(mixedCoreQuadratic(rng, T; coupled))
        group = only(q.lowRank)
        @test Quadratics._coreComponents(Array(group.C)) == [[1], [2, 3], [4]]
        compressed = Quadratics._compress(q, 100 * ε(T))
        U₊ = Array(only(compressed.groups).U)
        # The objective's column and the rank-one column are copied, not
        # rotated.
        @test U₊[:, 1] == Array(group.U)[:, 1] &&
              U₊[:, 4] == Array(group.U)[:, 4]
        @test compressed.Λhost[[1, 4]] ==
              real.(Array(group.C)[[1, 4], [1, 4]][[1, 4]])
        # The solvers on it, against the exact references.
        A, rhs = exactSystem(q)
        result = solve(q)
        @test result.status === :converged && result.coreRank == 4
        @test relativeError(result.x, A \ rhs) <= 1e4 * ε(T)
        W = B.to(rnd(rng, T, q.n, 2))
        @test relativeError(solve(q, W).x, A \ big.(Array(W))) <= 1e4 * ε(T)
        λexact = exactEigen(q)[1][1]
        eigen = definiteCheck(q)
        @test abs(eigen.λ - λexact) <= 1e3 * ε(T) * max(abs(λexact), 1) &&
              eigen.coreRank == 4
        @test definiteCheck(q; method = InertiaCount(T)).status ===
              (λexact > 0 ? :definite : :notConcave)
    end
end

@testset "parallel columns are folded into one: exact columns, exact \
          results ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # A column twice with different offsets, the objective's −(sᵀx − v)² and
    # a constraint's −(sᵀx + 1)², and three times, beside an interval on sᵀx
    # whose sides are s and −s in one core component: the basis of each
    # group's columns is one column, the stored s times the power of two that
    # brings its norm into [1/2, 1), with the core RCRᴴ and offsets that keep
    # the linear part (developer notes §6), and the solvers agree with the
    # exact references.
    rng = Xoshiro(210)
    n = 10
    s = Float64.(rand(rng, 1:2^20, n))
    v = sum(s) / 2 + 1
    objective = Quadratic{T}(n; lowRank = LowRank(T.(s), T(-v)))
    diagonal = Quadratic{T}(n; b = rnd(rng, T, n),
                            D = Diagonal(real(T).(1 .+ rand(rng, n))))
    shifted = Quadratic{T}(n; lowRank = LowRank(T.(s), T(1)))
    l, u = v - sum(s) / 10, v + sum(s) / 10
    interval = Quadratic{T}(n; lowRank = LowRank([((T.(s), T(-l)),
                                                    (T.(-s), T(u)))];
                                                 weights = [-1]))
    for q₀ in (weightedSum([1.0, 1.0, 0.25], [objective, diagonal, shifted]),
               weightedSum([1.0, 1.0, 0.01], [objective, diagonal, interval]))
        q = B.to(q₀)
        @test size(only(q.lowRank).U, 2) > 1
        compressed = Quadratics._compress(Quadratics._onColumnBasis(q),
                                          100 * ε(T))
        @test length(compressed.Λhost) == 1
        stored = Array(only(q.lowRank).U)[:, 1]
        @test Array(only(compressed.groups).U)[:, 1] ==
              stored ./ real(T)(2)^(exponent(norm(stored)) + 1)
        result = solve(q)
        @test result.status === :converged && result.coreRank == 1
        W = B.to(rnd(rng, T, q.n, 2))
        # A is stiff (κ ≈ sᵀs ≈ 10¹² over a diagonal near 1): a reference at
        # BigFloat's own precision would be off by κε.
        xExact, YExact, λexact = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs, A \ big.(Array(W)), exactEigen(q)[1][1]
        end
        @test relativeError(result.x, xExact) <= 1e3 * ε(T)
        @test relativeError(solve(q, W).x, YExact) <= 1e3 * ε(T)
        @test abs(definiteCheck(q).λ - λexact) <=
              1e3 * ε(T) * max(abs(λexact), 1)
    end
    # A core that cancels on the basis, s(1 − 1)sᴴ, adds nothing to A: it
    # leaves, and its linear part, UCβ = −s, goes into the right-hand side of
    # solve(q). Kept, the pair reached the bordered system with rows that
    # differ only through Λ⁻¹, and the counts were wrong. The refinement's
    # errors come from the raw q, whose UC(Uᴴx + β) is a difference of
    # s(sᴴx) and s(sᴴx + 1), accurate to ε‖s‖²‖x‖: the first solve is held to
    # a few ε, the refined one where that is as small (s of small integers,
    # D near 1).
    s = Float64.(rand(rng, 1:3, n))
    d = real(T).(1 .+ rand(rng, n))
    for scale in (1.0, 1e-8)
        cancelling = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                                       D = Diagonal(real(T).(scale .* d)),
                                       lowRank = LowRank(T.(hcat(s, s)),
                                                         T[0, 1],
                                                         T[1 0; 0 -1])))
        folded = Quadratics._onColumnBasis(cancelling)
        @test isempty(Quadratics._compress(folded, 100 * ε(T)).Λhost)
        @test Array(folded.b) ≈ Array(cancelling.b) .+ s
        A, rhs = exactSystem(cancelling)
        unrefined = solve(cancelling; method = DirectSolve(T;
                                                          refinementSteps = 0))
        @test relativeError(unrefined.x, A \ rhs) <= 10 * ε(T)
        result = solve(cancelling)
        @test result.status === :converged && result.coreRank == 0
        scale == 1 && @test relativeError(result.x, A \ rhs) <= 1e3 * ε(T)
        eigen = definiteCheck(cancelling)
        @test eigen.negativeCount == 0 &&
              eigen.λ == minimum(real(T).(scale .* d))
        @test definiteCheck(cancelling;
                            method = InertiaCount(T)).status === :definite
    end
end

@testset "columns that add nothing to A leave the compression, their \
          linear part kept ($(B.name), $T)" for B in BACKENDS,
                                                 T in B.eltypes
    # Three product families' sides whose written sides are exactly zero
    # (with offsets, as a combine rule's λu_R + νu_Q = 0 can leave), next to
    # D = tI: A = D. The zero columns leave, the fixed sides' cores are then
    # zero, and the linear part, U_KC_KZβ_Z = 1 + 0.65a, goes into the
    # right-hand side of solve(q). Kept, each pair rotated into two
    # columns with cores of opposite signs, cancelling in A, and the counts
    # were wrong for most a₂ (λ_min −2.8·10⁻⁹ with two negative eigenvalues
    # counted for a definite A; developer notes §6).
    for seed in 1:12, t in (4e-19, 1.0)
        rng = Xoshiro(seed)
        n = 10
        a = T.(normalize(randn(rng, n)))
        U = hcat(-ones(T, n), zeros(T, n), a, -a, zeros(T, n), zeros(T, n))
        core = T[0 -0.5 0 0 0 0; -0.5 0 0 0 0 0; 0 0 0 0 -0.5 0;
                 0 0 0 0 0 -0.5; 0 0 -0.5 0 0 0; 0 0 0 -0.5 0 0]
        q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                              D = fill(real(T)(t), n),
                              lowRank = LowRank(U,
                                                T[7.5, 2, 0.6, 1.1, -0.4, 0.9],
                                                core)))
        compressed = Quadratics._compress(q, 100 * ε(T))
        @test isempty(compressed.Λhost) && compressed.remainder !== nothing
        result = definiteCheck(q)
        @test result.λ == real(T)(t) && result.negativeCount == 0
        @test definiteCheck(q; method = InertiaCount(T)).status === :definite
        A, rhs = exactSystem(q)
        solved = solve(q)
        @test solved.status === :converged
        @test relativeError(solved.x, A \ rhs) <= 10 * ε(T)
    end
    # Zero columns beside columns that stay: the rest keep their stored core
    # and offsets, exactly, and the zero columns' offsets reach solve(q)
    # through the core, ρ_K = C_KZβ_Z.
    rng = Xoshiro(212)
    n = 9
    U = hcat(rnd(rng, T, n), zeros(T, n), rnd(rng, T, n))
    M = rnd(rng, T, 3, 3)
    core = M + M' + 6I
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          D = Diagonal(real(T).(1 .+ rand(rng, n))),
                          lowRank = LowRank(U, rnd(rng, T, 3), core)))
    compressed = Quadratics._compress(q, 100 * ε(T))
    @test length(compressed.Λhost) == 2 && compressed.remainder !== nothing
    A, rhs = exactSystem(q)
    @test relativeError(solve(q).x, A \ rhs) <= 100 * ε(T)
    @test abs(definiteCheck(q).λ - exactEigen(q)[1][1]) <=
          100 * ε(T) * max(abs(exactEigen(q)[1][1]), 1)
end

@testset "coreRank: the core eigenvalues the direct methods keep" begin
    rng = Xoshiro(209)
    q = definiteQuadratic(rng, Float64, 10)                           # rank 2
    @test solve(q).coreRank ==
          definiteCheck(q).coreRank ==
          definiteCheck(q; method = InertiaCount()).coreRank ==
          2
    @test solve(q; method = ConjugateGradient()).coreRank === nothing
    @test definiteCheck(q; method = PreconditionedLanczos()).coreRank ===
          nothing
    @test solve!(zeros(10), zeros(10, 2), q, randn(rng, 10, 2))[2].coreRank == 2
    # A term of weight zero keeps its columns, and its core eigenvalues are
    # dropped.
    p = definiteQuadratic(rng, Float64, 10; rank = 3)
    @test solve(weightedSum([1.0, 0.0], [q, p])).coreRank == 2
    # A tiny weight is still exact data: each component's values are
    # resolved on its own scale, not the other terms'.
    @test solve(weightedSum([1.0, 1e-30], [q, p])).coreRank == 5
    @test solve(weightedSum([1.0, 0.5], [q, p])).coreRank == 5
    # The trivial structures, and the coupled paths (shift-invariant and not).
    @test definiteCheck(Quadratic(4; D = [1.0, 2, 3, 4])).coreRank == 0
    @test solve(Quadratic(4; b = ones(4), D = [1.0, 2, 3, 4])).coreRank == 0
    noDiagonal = Quadratic(5;
                           lowRank = LowRank(randn(rng, 5, 3), zeros(3),
                                             Matrix(1.0I, 3, 3)))
    @test definiteCheck(noDiagonal).coreRank == 3
    for q in (coupledQuadratic(rng, Float64, 8.0),
              sparseCoupledQuadratic(rng, Float64, 8.0))
        r = sum(g -> size(g.U, 2), q.lowRank)
        @test solve(q).coreRank ==
              definiteCheck(q).coreRank ==
              definiteCheck(q; method = InertiaCount()).coreRank ==
              r
    end
    @test occursin("coreRank = 2", sprint(show, solve(q)))
end

# =============================================================================
# The direct solve without its status counts
# =============================================================================

@testset "DirectSolve(statusCounts = false): the same x and \
          count at zero ($(B.name), $T)" for B in BACKENDS,
                                             T in B.eltypes
    rng = Xoshiro(210)
    quick = DirectSolve(T; statusCounts = false)
    @test DirectSolve(T).statusCounts && !quick.statusCounts
    for q in B.to.(solverQuadratics(rng, T))
        W = B.to(rnd(rng, T, q.n, 2))
        for (full, fast) in ((solve(q), solve(q; method = quick)),
                             (solve(q, W), solve(q, W; method = quick)))
            @test isequal(Array(full.x), Array(fast.x))
            @test full.negativeCount == fast.negativeCount &&
                  full.coreRank == fast.coreRank
            @test full.residual == fast.residual &&
                  full.iterations == fast.iterations
            # Only a breakdown makes it :singular; it classifies nothing else.
            @test fast.status ===
                  (full.residual == Inf ? :singular : :converged)
        end
    end
end

@testset "DirectSolve(statusCounts = false): what it does not classify" begin
    # Singular to the tolerance, and indefinite: the count at zero still says
    # how many eigenvalues are negative, the status no longer does.
    q = Quadratic(3; b = ones(3), D = [1.0, 1.0, 1e-17],
                  lowRank = LowRank([1.0, 1.0, 0.0]))
    @test solve(q).status === :singular
    fast = solve(q; method = DirectSolve(statusCounts = false))
    @test fast.status === :converged && fast.negativeCount == 0
    indefinite = Quadratic(4; b = [1.0, 2, 3, 4], D = [1.0, 2, -4, 8])
    @test solve(indefinite).status === :notConcave
    fast = solve(indefinite; method = DirectSolve(statusCounts = false))
    @test fast.status === :converged &&
          fast.negativeCount == 1 &&
          fast.x ≈ [1.0, 1, -0.75, 0.5]
end

# =============================================================================
# The definite check by inertia counts alone
# =============================================================================

# The verdict of InertiaCount against λ_min from DirectEigen, with the window
# read off the counts' bracket: where λ_min is clear of ±window by more than
# DirectEigen's resolution (a tenth of the window, generously), the verdict
# must follow it.
function verdictAgrees(counts, λ)
    window = counts.status === :definite ? counts.bracket[1] :
             counts.status === :singular ? counts.bracket[2] :
             -counts.bracket[2]
    margin = window / 10
    λ > window + margin && return counts.status === :definite
    λ < -window - margin && return counts.status === :notConcave
    abs(λ) < window - margin && return counts.status === :singular
    return true                                          # too close to call
end

@testset "InertiaCount: verdicts against \
          DirectEigen on the precision suite" begin
    rng = Xoshiro(211)
    cases = Tuple{String, Quadratic}[]
    # Graded subset sum (n = 40), multipliers of order one and 10⁻⁶, with and
    # without an auxiliary block coupled entrywise.
    for κ in (0.5, 1.0), scale in (1.0, 1e-6), auxiliary in (false, true)
        s = Float64.(rand(rng, 1:2^round(Int, 40κ), 40))
        λ = scale .* (0.5 .+ rand(rng, 40))
        q = subsetSumLagrangian(s, floor(sum(s) / 2) + 1, λ)
        if auxiliary
            μ = scale .* (0.5 .+ rand(rng, 40))
            ξ = 0.9 .* sqrt.(λ .* μ) .* sign.(randn(rng, 40))
            q = weightedSum([1.0, 1.0],
                            [place(q, [1]), auxiliaryBlock(Float64, μ, ξ)])
        end
        push!(cases,
              ("graded κ=$κ scale=$scale$(auxiliary ? " auxiliary" : "")", q))
    end
    # Near the wall (1 + v_λ⁽ᵏ⁾)λₖ + sₖ² = 0 of the negative branch, on both
    # sides and on it.
    s = Float64.(rand(rng, 1:2^20, 12))
    λ = 0.5 .+ rand(rng, 12)
    wall = -s[1]^2 / (1 + sum(s[2:end] .^ 2 ./ λ[2:end]))
    for δ in (-1e-3, -1e-9, 0.0, 1e-9, 1e-3)
        λδ = copy(λ)
        λδ[1] = wall * (1 + δ)
        push!(cases,
              ("wall δ=$δ", subsetSumLagrangian(s, floor(sum(s) / 2) + 1, λδ)))
    end
    # Couplings: components of sizes 2 to 5, and larger ones, definite and not.
    for shift in (8.0, 0.0, -1.0), T in (Float64, ComplexF64)
        push!(cases,
              ("coupled shift $shift $T", coupledQuadratic(rng, T, shift)))
        push!(cases,
              ("sparse shift $shift $T", sparseCoupledQuadratic(rng, T, shift)))
    end
    for (name, q) in cases
        eigen = definiteCheck(q)
        counts = definiteCheck(q; method = InertiaCount())
        @test verdictAgrees(counts, eigen.λ)
        counts.status === :definite &&
            @test counts.iterations == 1 && counts.negativeCount == 0
        counts.status !== :definite && @test counts.iterations == 2
        counts.status === :notConcave &&
            @test 1 <= counts.negativeCount <= eigen.negativeCount
        # On the device, the same verdict.
        @test definiteCheck(adapt(JLArray, q);
                            method = InertiaCount()).status === counts.status
    end
end

@testset "InertiaCount: each outcome, and the wall" begin
    rng = Xoshiro(212)
    q = definiteQuadratic(rng, Float64, 10)
    counts = definiteCheck(q; method = InertiaCount())
    @test counts.status === :definite &&
          counts.λ === nothing &&
          counts.w === nothing &&
          isnan(counts.residual)
    @test counts.bracket[1] > 0 &&
          counts.bracket[2] == Inf &&
          counts.products == 0
    @test occursin("status = :definite", sprint(show, counts))
    # −q: every eigenvalue negative.
    counts = definiteCheck(-q; method = InertiaCount())
    @test counts.status === :notConcave &&
          counts.negativeCount == 10 &&
          counts.bracket[2] < 0
    # A = 0, and a rank-deficient factored part without a diagonal: zero
    # eigenvalues.
    @test definiteCheck(Quadratic(3; b = ones(3));
                        method = InertiaCount()).status === :singular
    noDiagonal = Quadratic(5;
                           lowRank = LowRank(randn(rng, 5, 3), zeros(3),
                                             Matrix(1.0I, 3, 3)))
    counts = definiteCheck(noDiagonal; method = InertiaCount())
    @test counts.status === :singular && counts.negativeCount == 0
    # At the wall λ_min = 0: singular at the default tolerance; a window of zero
    # cannot resolve it either way, and a wide one calls even a definite A
    # singular.
    s, λ = [10.0, 1.0], [0.0, 8.0]
    λ[1] = -s[1]^2 / (1 + s[2]^2 / λ[2])
    atWall = subsetSumLagrangian(s, 5.0, λ)
    @test definiteCheck(atWall; method = InertiaCount()).status === :singular
    @test definiteCheck(q; method = InertiaCount(; singularTolerance = 1e6)
                        ).status === :singular
    # The tiers: the same verdicts in Double64 and BigFloat.
    for T in (Double64, BigFloat)
        qT = definiteQuadratic(Xoshiro(213), T, 6)
        @test definiteCheck(qT; method = InertiaCount(T)).status === :definite
        @test definiteCheck(-qT; method = InertiaCount(T)).status ===
              :notConcave
    end
    @test_throws ArgumentError InertiaCount(; singularTolerance = -1)
    @test InertiaCount(Double64).singularTolerance <
          InertiaCount().singularTolerance
    # A shift asked for (`above`): λ_min of q reaches it or not, and a slot
    # is labelled by that; under the window it asks nothing more, a negative
    # eigenvalue is found as without it, and A = 0 reaches none.
    λ = exactEigen(q)[1][1]
    @test countsAbove(method -> definiteCheck(q; method), λ, Float64)
    L = Lagrangian(q, ConstraintFamily[]; multipliers = Float64[])
    assemble!(L, 1)
    for (share, label) in ((0.5, :verified), (1.5, :singular))
        definiteCheck!(L, 1; method = InertiaCount(; above = share *
                                                   Float64(λ)))
        @test definiteness(L, 1) === label
    end
    plain = definiteCheck(q; method = InertiaCount())
    @test definiteCheck(q; method = InertiaCount(; above = 1e-300)).bracket ==
          plain.bracket
    @test definiteCheck(-q; method = InertiaCount(; above = 1.0)).status ===
          :notConcave
    @test definiteCheck(Quadratic(3; b = ones(3));
                        method = InertiaCount(; above = 1.0)).status ===
          :singular
    # In single precision the number is rounded up, not below what was asked.
    single = Quadratic{Float32}(3; D = [2, 1, 1])
    for above in (0.7, 0.3)
        reached = definiteCheck(single; method = InertiaCount(Float32; above))
        @test reached.status === :definite && reached.bracket[1] >= above
    end
    @test_throws ArgumentError InertiaCount(; above = -1.0)
end

@testset "the certified bracket of λ_min" begin
    rng = Xoshiro(214)
    for q in (definiteQuadratic(rng, Float64, 10),
              coupledQuadratic(rng, Float64, 0.0),
              sparseCoupledQuadratic(rng, ComplexF64, -1.0),
              subsetSumLagrangian([10.0, 1.0], 5.0, [-120.0, 8.0]))
        λexact = Float64(exactEigen(q)[1][1])
        slack = 1e3 * eps() * max(abs(λexact), normBound(q))
        direct = definiteCheck(q)
        lo, hi = direct.bracket
        @test lo - slack <= λexact <= hi + slack && direct.λ == (lo + hi) / 2
        lanczos = definiteCheck(q; method = PreconditionedLanczos())
        @test lanczos.status === :converged && lanczos.bracket[2] == lanczos.λ
        @test lanczos.bracket[1] <= λexact + slack &&
              λexact <= lanczos.λ + slack
        # A Lanczos run without a confirmed fixed point certifies nothing below.
        @test definiteCheck(
            q; method = PreconditionedLanczos(; maxIterations = 1)
        ).bracket[1] == -Inf
    end
    # The trivial structures: λ itself.
    @test definiteCheck(Quadratic(3; D = [3.0, 1.0, 2.0])).bracket == (1.0, 1.0)
    # Float32: Lanczos confirms in Float64 and returns its quotient there; the
    # bracket is in that precision (the bit-identity harness found the mixed
    # tuple), and every method gives one.
    q32 = definiteQuadratic(Xoshiro(215), Float32, 10)
    for method in (DirectEigen(Float32), PreconditionedLanczos(Float32),
                   PreconditionedLanczos(Float32; preconditioner = :none),
                   InertiaCount(Float32))
        result = definiteCheck(q32; method)
        lo, hi = result.bracket
        @test lo <= hi && (result.λ === nothing || lo <= result.λ <= hi)
        method isa PreconditionedLanczos && @test hi == result.λ && lo > -Inf
    end
end
