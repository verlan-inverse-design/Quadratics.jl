# Conjugate gradients on the complement of the columns (`complement` of
# `ConjugateGradient`; src/solve/iterative/complement.jl; developer notes
# §7, "The columns' complement"): the solutions against dense references in
# BigFloat, the wall's span and the directions to deflate as columns, what
# the form declines, and a Lagrangian's slot. The prototype whose checks
# these are is experimental/complementProducts.
using Quadratics: recombineWallSources!

onComplement(T; options...) = ConjugateGradient(T; complement = true,
                                                options...)
# The details that say that the form took the solve.
taken(result)::Bool = haskey(result.details, :complement)

# A program of the form's subject: n rows whose diagonal is spread over
# `decades` decades, three groups of two columns with cores between 1 and
# `stiffness`, `equalities` columns, and the entries `below` of the
# diagonal and the first group's core (`indefinite`) negative.
function complementProgram(rng, T, n; decades = 6, stiffness = 1e8,
                           equalities = 0, below = Int[],
                           indefinite = false)
    RealT = real(T)
    d = RealT.(10.0 .^ (-decades .* rand(rng, n)))
    d[below] .= RealT(-0.2)
    groups = LowRank[
        LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                Matrix{T}(Diagonal(RealT.(
                    indefinite && g == 1 ? [-2, -3] :
                                           stiffness .^ rand(rng, 2)))))
        for g in 1:3]
    equalities > 0 &&
        push!(groups, Equalities(rnd(rng, T, n, equalities),
                                 rnd(rng, T, equalities)))
    return Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                        lowRank = groups, completeSquares = false)
end

# The solution and the fields of two columns, solved together and apart,
# against the reference, within `units` of T's ε, on the quadratic's
# device; `options`: `wall` and `deflation`.
function checkComplement(q, host, B, T; units = 64,
                         method = onComplement(T), options...)
    ref = heldReference(host)
    rng = Xoshiro(7)
    W = rnd(rng, T, host.n, 2)
    x, Y = solve(q; method, options...), solve(q, B.to(W); method, options...)
    for (result, reference) in ((x, onS(ref)), (Y, fieldsOnS(ref, W)))
        @test taken(result)
        @test result.status === :converged
        @test relativeError(result.x, reference) <= units * ε(T)
        @test B.name == "CPU" || result.x isa B.array
    end
    @test x.equalityError <= units * ε(T) * max(1, norm(onS(ref))) *
                             max(1, Float64(norm(ref.F)))
    both = solve!(similar(x.x), similar(Y.x), q, B.to(W); method, options...)
    @test all(taken, both)
    @test relativeError(both[1].x, onS(ref)) <= units * ε(T)
    @test relativeError(both[2].x, fieldsOnS(ref, W)) <= units * ε(T)
    # (One set-up, whose products the first result counts.)
    made = x.details.complement.products
    @test both[1].products - x.products == 0
    @test both[2].products == Y.products - made
    return x, Y
end

@testset "columns' complement, any core: $(B.name), $T" for B in BACKENDS,
                                                     T in machineTypes(B)
    rng = Xoshiro(3201)
    for stiffness in (1e2, 1e8, 1e14), equalities in (0, 2)
        host = complementProgram(rng, T, 30; stiffness, equalities)
        x, _ = checkComplement(B.to(host), host, B, T)
        @test x.details.complement.columns == 6 + equalities
        @test x.details.complement.named == 0
        @test x.negativeCount === nothing && x.direction === nothing
    end
    # In single precision, in the same form, its columns' block in double.
    S = T <: Complex ? ComplexF32 : Float32
    host = complementProgram(rng, S, 30; decades = 2, stiffness = 1e4,
                             equalities = 1)
    checkComplement(B.to(host), host, B, S)
    # Equalities alone; columns that span every row, on which nothing is
    # left to iterate.
    n = 9
    host = Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(1 .+ rand(rng, n)),
                        lowRank = [Equalities(rnd(rng, T, n, 2),
                                              rnd(rng, T, 2))])
    checkComplement(B.to(host), host, B, T)
    host = Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(1 .+ rand(rng, n)),
                        lowRank = [LowRank(rnd(rng, T, n, n), rnd(rng, T, n),
                                           Matrix{T}(1e6I, n, n))])
    x, _ = checkComplement(B.to(host), host, B, T)
    @test x.iterations == 0
    # A zero column has a zero field.
    q = B.to(complementProgram(rng, T, 20))
    Y = solve(q, B.to([rnd(rng, T, 20) zeros(T, 20)]);
              method = onComplement(T))
    @test Y.status === :converged && all(iszero, Array(Y.x)[:, 2])
end

@testset "columns' complement, couplings and rule parts: $T" for
        T in machineTypes(BACKENDS[1])
    rng = Xoshiro(3202)
    B = BACKENDS[1]
    held(sizes) = [Equalities(rnd(rng, T, sum(sizes), 2), rnd(rng, T, 2))]
    for q in (coupledQuadratic(rng, T, 8.0),
              ruleQuadratic(rng, T; shift = 6.0),
              ruleQuadratic(rng, T; kind = :ports, shift = 6.0),
              ruleQuadratic(rng, T; shift = 6.0, extra = held),
              # a rule known by its products alone
              ruleQuadratic(rng, T; shift = 6.0, extra = held,
                            factorization = false,
                            preconditioner = :identity))
        checkComplement(q, q, B, T)
    end
end

@testset "columns' complement, indefinite: $(B.name), $T" for B in BACKENDS,
                                                       T in machineTypes(B)
    rng = Xoshiro(3203)
    # In the columns' block, before any iteration, and off the columns.
    for (host, iterates) in (
            (complementProgram(rng, T, 30; indefinite = true,
                               equalities = 2), false),
            (complementProgram(rng, T, 30; decades = 1, below = [4, 7],
                               equalities = 2), true))
        ref = heldReference(host)
        @test first(ref.values) < 0
        result = solve(B.to(host); method = onComplement(T))
        @test taken(result) && result.status === :negativeCurvature
        @test (result.iterations > 0) == iterates
        @test B.name == "CPU" || result.direction isa B.array
        d = big.(Array(result.direction))
        @test within(norm(d), 1; rtol = 10ε(T))
        @test real(d' * ref.A * d) < 0
        @test norm(ref.F' * d) <= 1e3 * ε(T) * norm(ref.F)
    end
end

@testset "columns' complement, named columns: $(B.name), $T" for
        B in BACKENDS, T in machineTypes(B)
    rng = Xoshiro(3204)
    for equalities in (0, 2), turn in (0.0, 1e-3)
        L, v = wallLagrangian(rng, T, identity; target = 1e-8,
                              everyBlock = true, equalities)
        host = Quadratics.quadratic(L, 1)
        q = B.to(host)
        wall = B.to(turn == 0 ? v : turned(rng, v, turn))
        directions = B.to(rnd(rng, T, host.n, 2))
        x, _ = checkComplement(q, host, B, T; wall)
        @test x.details.complement.named == 1
        checkComplement(q, host, B, T; wall, deflation = directions)
        x, _ = checkComplement(q, host, B, T;
                               deflation = [reshape(wall, :, 1) directions])
        @test x.details.complement.named == 3
    end
    # Beyond the wall the columns' block has the direction.
    L, v = wallLagrangian(rng, T, identity; target = 1e-8, sign = -1)
    host = Quadratics.quadratic(L, 1)
    result = solve(B.to(host); method = onComplement(T), wall = B.to(v))
    @test result.status === :negativeCurvature && result.iterations == 0
    d = big.(Array(result.direction))
    @test real(d' * heldReference(host).A * d) < 0
    # The span's refusals are those of every solve; a dependent direction
    # to deflate is dropped.
    q, method = B.to(host), onComplement(T)
    @test_throws DimensionMismatch solve(q; method, wall = B.to(v[2:end]))
    @test_throws ArgumentError solve(q; method, wall = B.to([v v]))
    deflated = solve(q; method, deflation = B.to([v v]))
    @test deflated.details.complement.named == 1
end

@testset "columns' complement, declined: $(B.name), $T" for B in BACKENDS,
                                                     T in machineTypes(B)
    rng = Xoshiro(3205)
    n = 14
    d = Diagonal(real(T).(1 .+ rand(rng, n)))
    group = LowRank(rnd(rng, T, n, 1), Matrix{T}(I, 1, 1))
    why(q; options...) = Quadratics._complementSetup(
        onComplement(eltype(q)), q, Workspace(); options...)
    bare = B.to(Quadratic{T}(n; b = rnd(rng, T, n), D = d))
    # An equality twice: the solve's own refusal, with the option or not.
    f = rnd(rng, T, n)
    twice = B.to(Quadratic{T}(n; b = rnd(rng, T, n), D = d,
                              lowRank = [group, Equalities([f f],
                                                           zeros(T, 2))]))
    @test why(bare) === :noColumns
    @test why(twice) === :equalities
    @test_throws Exception solve(twice; method = onComplement(T))
    # The columns' block singular, and the quadratic with it or not.
    u = zeros(T, n); u[1] = 1
    hollow = B.to(Quadratic{T}(
        n; b = rnd(rng, T, n), D = Diagonal([zero(real(T)); d.diag[2:end]]),
        lowRank = [LowRank(reshape(u, :, 1), zeros(T, 1, 1))]))
    @test why(hollow) === :singular
    # As many columns as are held, 4 on each block of 5 rows; one named with
    # them, or a group more, is too many.
    most = ConjugateGradient(T).complementColumns
    blocks = most ÷ 4
    groups = [LowRank(rnd(rng, T, 5, 4), rnd(rng, T, 4),
                      Matrix{T}(I, 4, 4); support = [k]) for k in 1:blocks]
    many(groups) = B.to(Quadratic{T}(
        5blocks; b = rnd(Xoshiro(3206), T, 5blocks),
        D = Diagonal(ones(real(T), 5blocks)), lowRank = groups,
        blockSizes = fill(5, blocks)))
    full = many(groups)
    crowded = many([groups; LowRank(rnd(rng, T, 5blocks, 1),
                                    Matrix{T}(I, 1, 1))])
    @test why(full) isa Quadratics._ComplementSetup
    @test why(full; deflation = B.to(rnd(rng, T, 5blocks))) === :manyColumns
    @test why(crowded) === :manyColumns
    # The limit is an option: raised, it takes them, and lowered, it
    # declines one column, as without the option.
    raised = solve(crowded; method = onComplement(
        T; complementColumns = most + 1))
    @test raised.status === :converged
    @test raised.details.complement.columns == most + 1
    one = B.to(Quadratic{T}(n; b = rnd(rng, T, n), D = d, lowRank = [group]))
    @test taken(solve(one; method = onComplement(T; complementColumns = 1)))
    lowered = solve(one; method = onComplement(T; complementColumns = 0))
    @test !taken(lowered)
    @test isequal(Array(lowered.x),
                  Array(solve(one; method = ConjugateGradient(T)).x))
    cases = Any[(bare, nothing), (hollow, nothing), (crowded, nothing)]
    if B.name == "CPU"
        TW = Quadratics.extendedType(T)
        wide = Quadratic{TW}(n; b = TW.(rnd(rng, T, n)), D = d,
                             lowRank = [group])
        @test why(wide) === :eltype
        push!(cases, (wide, nothing))
        # Complex columns of a real quadratic.
        T <: Real && push!(cases, (Quadratic{T}(n; D = d, lowRank = [group]),
                                   rnd(rng, ComplexF64, n, 2)))
    else
        coupled = B.to(coupledQuadratic(rng, T, 8.0))
        @test why(coupled) === :device
        push!(cases, (coupled, nothing))
    end
    for (q, W) in cases
        own = W === nothing ? () : (B.to(W),)
        plain = solve(q, own...; method = ConjugateGradient(eltype(q)))
        asked = solve(q, own...; method = onComplement(eltype(q)))
        @test !taken(asked)
        @test isequal(Array(asked.x), Array(plain.x))
        @test asked.status === plain.status
        @test (asked.iterations, asked.products, asked.residual) ==
              (plain.iterations, plain.products, plain.residual)
    end
end

@testset "columns' complement, its limits" begin
    for options in ((; complementRounds = 0), (; complementRounds = -1),
                    (; complementContraction = -0.1),
                    (; complementContraction = 1.1),
                    (; complementContraction = NaN),
                    (; complementColumns = -1))
        @test_throws ArgumentError ConjugateGradient(; options...)
    end
    # A copy keeps them.
    method = onComplement(Float64; complementRounds = 1,
                          complementContraction = 0.25,
                          complementColumns = 7)
    bare = Quadratics._withoutComplement(method)
    @test !bare.complement
    @test (bare.complementRounds, bare.complementContraction,
           bare.complementColumns) == (1, 0.25, 7)
    # One round, and as many as settle.
    q = complementProgram(Xoshiro(3210), Float64, 30)
    once, more = solve(q; method), solve(q; method = onComplement(Float64))
    @test once.details.complement.rounds == 1
    @test more.details.complement.rounds == 2
    @test more.products >= once.products
end

@testset "columns' complement, a slot: $(B.name), $T" for B in BACKENDS,
                                                   T in machineTypes(B)
    rng = Xoshiro(3206)
    for equalities in (0, 2)
        method = onComplement(T)
        L, v = wallLagrangian(rng, T, B.to; target = 1e-6, everyBlock = true,
                              equalities)
        # (The same with the option in its own method, which the fields'
        # refinement takes.)
        L = embed(L, fill(4, 6), 1:6; solveMethod = method)
        assemble!(L, 1)
        host = B.name == "CPU" ? quadratic(L, 1) :
               adapt(Array, quadratic(L, 1))
        ref = heldReference(host)
        for wall in (nothing, B.to(turned(rng, v, 1e-3)))
            Ŵ = Array(wallSources(L)[1])
            found = wallSlotOperations(L, T, B.to, wall; method,
                                       check = DirectEigen(T))
            for result in (found.stationary, found.fields, found.solved)
                @test taken(result) && result.status === :converged
            end
            @test relativeError(found.x, onS(ref)) <= 64ε(T)
            @test relativeError(found.Ŷ, fieldsOnS(ref, Ŵ)) <= 64ε(T)
            @test relativeError(found.solved.x,
                                fieldsOnS(ref, Array(found.G))) <= 64ε(T)
            # Through the setup that the slot's solve left: the solve of a
            # setup made anew, without its products.
            @test found.setup.setup isa Quadratics._ComplementSetup
            again = keptAgainstFresh(L, found.G, found.setup; method)
            @test again.same && again.kept.status === :converged
            @test again.fresh.products - again.kept.products ==
                  again.kept.details.complement.products
            # A refinement's correction beside a span is the solve's without
            # the option (`_refineFields!`).
            corrected(m, setup) = Quadratics._slotSolve!(
                similar(found.G), L, L.evalSlots[1], found.G, m, Workspace(),
                nothing, wallSpan(found.setup), setup; correction = true)
            wall === nothing ||
                @test isequal(Array(corrected(method, found.setup).x),
                              Array(corrected(ConjugateGradient(T),
                                              nothing).x))
            # The operations that read a kept setup of another kind pass
            # over it: the certificates, the recombined fields' refinement,
            # and a solve by the method without the option.
            sure = certificates(L, 1; setup = found.setup, refine = true,
                                refineMethod = method)
            @test isfinite(sure.dual)
            K = size(Ŵ, 2)
            turn = Matrix{T}(qr(rnd(rng, T, K, K)).Q)
            recombineWallSources!(L, turn; setups = (found.setup,))
            @test certificates(L, 1).fields.status === :recombined
            @test relativeError(moments(L, 1)[2],
                                fieldsOnS(ref, Array(wallSources(L)[1]))) <=
                  64ε(T)
            plain = solve!(similar(found.G), L, 1, found.G; wall = nothing,
                           method = ConjugateGradient(T),
                           setup = found.setup)
            @test !taken(plain)
            # A kept setup serves other rounds, and no lower limit.
            own = SolveSetup()
            through(options...) = solve!(similar(found.G), L, 1, found.G;
                                         method = onComplement(T; options...),
                                         setup = own)
            @test taken(through())
            made = own.setup
            @test taken(through(:complementRounds => 1)) &&
                  own.setup === made
            @test !taken(through(:complementColumns => 0))
        end
    end
end

@testset "columns' complement, a poor span: $T, seed $seed" for
        T in machineTypes(BACKENDS[1]), seed in 1:2
    # The wall at 10⁻¹⁴ of the norm. Of a span turned by 0.1 the columns
    # miss a hundredth of the wall's energy, which leaves K an eigenvalue
    # near 10⁻¹² of its norm: runs stopped at √ε leave up to 1500ε there,
    # and the runs stopped by K's curvature a few roundings
    # (`_innerTolerance`; developer notes §9).
    draw(θ) = wallQuadratic(Xoshiro(7000 + seed), T, 24, 3, θ)
    q, (values, vectors) = draw(1e-14 * Float64(draw(1.0)[2][1][end]))
    @test 0 < values[1] < 2e-14 * values[end]
    ref = heldReference(q)
    span = turned(Xoshiro(100seed + 1), T.(vectors[:, 1]), 0.1)
    W = rnd(Xoshiro(seed), T, 24, 2)
    method = onComplement(T)
    x, Y = solve(q; method, wall = span), solve(q, W; method, wall = span)
    @test x.status === Y.status === :converged
    @test relativeError(x.x, onS(ref)) <= 16ε(T)
    @test relativeError(Y.x, fieldsOnS(ref, W)) <= 16ε(T)

    # Without a span the wall is K's own, which the working precision does
    # not resolve: the solve is to the accuracy that its estimate says, or
    # is not `:converged`.
    L, _ = wallLagrangian(Xoshiro(7000 + seed), T, identity; target = 1e-14,
                          everyBlock = true)
    host = quadratic(L, 1)
    bare = solve(host; method)
    @test bare.status !== :converged ||
          relativeError(bare.x, onS(heldReference(host))) <=
          2 * bare.details.complement.estimate + ε(T)
end

@testset "columns' complement, by the chunks: $(B.name), $T" for
        B in BACKENDS, T in machineTypes(B)
    # Blocks that nothing joins: each chunk takes the form with its own
    # columns (developer notes §7, "Held columns by the chunks").
    rng = Xoshiro(3207)
    for offsets in (false, true)
        host = stiffBlocksQuadratic(rng, T; offsets)
        q = B.to(host)
        A, rhs = exactSystem(host)
        W = rnd(rng, T, q.n, 2)
        x = solve(q; method = onComplement(T))
        Y = solve(q, B.to(W); method = onComplement(T))
        both = solve!(similar(x.x), similar(Y.x), q, B.to(W);
                      method = onComplement(T))
        for (result, reference) in ((x, A \ rhs), (Y, A \ big.(W)),
                                    (both[1], A \ rhs),
                                    (both[2], A \ big.(W)))
            @test taken(result) && result.status === :converged
            @test relativeError(result.x, reference) <= 64ε(T)
            @test B.name == "CPU" || result.x isa B.array
        end
        @test x.details.chunks > 1
        @test x.details.complement.chunks == x.details.chunks
        @test x.details.complement.columns == 25
        @test x.details.complement.named == 0
        @test x.residual <= 16ε(T)
        # The limit of the columns is each chunk's. By the components, 8
        # chunks, the one without a group has no column to hold, and the one
        # of 5 columns too many: both go on without the form.
        plan = blockPlan(q; path = :blocks, border = Int[])
        for (complementColumns, chunks, columns) in ((128, 7, 25), (4, 6, 20))
            method = onComplement(T; complementColumns)
            for (result, reference) in zip(
                    solve!(similar(x.x), similar(x.x, q.n, 2), q, B.to(W);
                           method, plan), (A \ rhs, A \ big.(W)))
                @test result.status === :converged
                @test result.details.chunks == 8
                @test result.details.complement.chunks == chunks
                @test result.details.complement.columns == columns
                @test relativeError(result.x, reference) <=
                      1e4 * method.tolerance
            end
        end
        # Named columns lie over every row, and the solve stays whole.
        directions = B.to(rnd(rng, T, q.n, 1))
        for options in ((; deflation = directions), (; wall = directions),
                        (; plan = blockPlan(q; path = :whole)))
            whole, _ = checkComplement(q, host, B, T; options...)
            @test !haskey(whole.details, :chunks)
        end
    end
end
