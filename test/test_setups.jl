# The conformance of a solve's setups (src/solve/setups.jl; developer notes
# §6): what each verb of the seam means, checked for every setup that
# answers it against the quadratic's reference in BigFloat from its stored
# parts (`heldReference`), never against another setup, so that a setup
# whose numbers differ from the bordered systems' in the last digits is
# held to the same contract. The setups are the entries of `SETUPS`, each
# with the verbs that it answers written out: a new setup enters by one
# entry, and a verb that an entry leaves out is one that somebody decided
# it does not answer. The table is checked against the methods there are,
# both ways. The table, `SETUPS`, comes after what it names: the verbs, the
# cases and the references.
#
# Not in the table: the setup that eliminates a span by products
# (`_WallSetup{<:_ComplementProducts}`, src/solve/wallProducts.jl), which
# no direct solve is made through (`_wallSolve!` drives it; its tests are
# test_solve.jl's and test_lagrangian.jl's).

# -----------------------------------------------------------------------------
# The verbs
# -----------------------------------------------------------------------------

# The verbs of the seam, as src/solve/setups.jl declares them.
const SEAM_VERBS =
    [Symbol(m[1])
     for m in eachmatch(r"^function (\w+!?) end$"m,
                        read(joinpath(pkgdir(Quadratics), "src", "solve",
                                      "setups.jl"), String))]

# The verbs whose setup is their second argument, after the array they
# fill.
const FILLING_VERBS = (:_setupSolve!, :_setupCorrection!, :_splitSolve!)

# What a caller that keeps a setup asks of any (a Lagrangian's evaluation
# slot, src/qcqp/setups.jl).
const KEPT_VERBS = (:_setupMethod, :_setupCheckStart, :_setupSpan, :_sameSpan)

# The whole seam: what the package's own driver (`_directSolve!`) and its
# split solve (`_splitSolveCertified!`) ask of the setups they run on.
const DRIVEN_VERBS =
    (:_setupNormA, :_setupEltype, :_setupSolve!, :_setupCorrection!,
     :_setupInexact, :_isResolved, :_splitSolve!, :_setupFactorizationError,
     :_setupCoreRank, :_setupReformations, :_setupZeroShiftError,
     KEPT_VERBS...)

# What a direct setup of a quadratic with rule parts does not answer,
# though its type has the methods: whether the working precision resolves
# its system (asked of a solve whose terms may cancel, which one with rule
# parts is not refined for), and a caller's columns by the split (a slot's
# solve of columns with rule parts is the direct solve's,
# src/qcqp/slots.jl).
const RULE_DECLINES = (:_isResolved, :_splitSolve!)

# The tolerance of the direct setups' status in the battery, wide enough
# that an eigenvalue a hundredth of the window from zero, and one a hundred
# windows from it, are both far above the rounding of A.
const WINDOW = 1e-8

# Whether a verb has a method for a setup.
answers(verb::Symbol, setup)::Bool =
    !isempty(methods(getfield(Quadratics, verb),
                     verb in FILLING_VERBS ?
                     Tuple{AbstractMatrix, typeof(setup), Vararg{Any}} :
                     Tuple{typeof(setup), Vararg{Any}}))

# A verb asked of a setup as the package asks it, with columns G.
function ask(verb::Symbol, setup, q, G, workspace)
    f = getfield(Quadratics, verb)
    verb === :_setupSolve! &&
        return f(similar(G), setup, q, copy(G), false, workspace)
    verb in FILLING_VERBS &&
        return f(similar(G), setup, q, copy(G), workspace)
    verb === :_setupEltype && return f(setup, G)
    verb === :_sameSpan && return f(setup, nothing)
    verb === :_setupCheckStart &&
        return f(setup, InertiaCount(eltype(G)), workspace)
    return f(setup)
end

# -----------------------------------------------------------------------------
# The cases
# -----------------------------------------------------------------------------

# A case of a setup: a quadratic on the host with its reference, the
# columns of the wall's span that the setup is made with (nothing without
# one), whether the case is tame (every eigenvalue far outside the
# status's window), the options of the method that it is solved with
# beside the entry's, and whether those starve a rule block's iterations,
# so that its solves do not reach the rule's tolerance.
function setupCase(label, host; wall = nothing, tame = true, options = (;),
                   starved = false)
    ref = heldReference(host)
    return (; label, host, wall, ref, tame, options, starved)
end

# The largest magnitude of the diagonal, the scale of the status's window
# (the manual, `DirectSolve`).
diagonalScale(host)::Float64 = Float64(maximum(abs, host.D.diag))

# Quadratics whose least eigenvalue is placed (`wallQuadratic`): far from
# zero on either side, a hundred windows from it, and a hundredth of the
# window from it; and with `spans`, each with the span of its least
# eigenvector, as the solve's caller names it, the far ones also with a
# span of two columns that are neither orthogonal nor of one length.
function placedCases(rng, T; spans = false)
    cases = NamedTuple[]
    for (label, θ, tame) in (("definite", 1e-2, true),
                             ("with a negative eigenvalue", -1e-2, true),
                             ("beyond the window", 1e2 * WINDOW, true),
                             ("beyond it, negative", -1e2 * WINDOW, true),
                             ("in the window", 1e-2 * WINDOW, false),
                             ("in it, negative", -1e-2 * WINDOW, false))
        probe, _ = wallQuadratic(rng, T, 24, 3, 1.0)
        scale = diagonalScale(probe)
        host, (_, vectors) = wallQuadratic(rng, T, 24, 3, θ * scale)
        v = T.(vectors[:, 1])
        push!(cases, setupCase(label, host; tame,
                               wall = spans ? reshape(v, :, 1) : nothing))
        spans && abs(θ) == 1e-2 &&
            push!(cases, setupCase(
                label * ", a span of two columns", host; tame,
                wall = [1e-3 .* v  v .+ T.(vectors[:, 2]) ./ 3]))
    end
    return cases
end

# A quadratic held to equalities, definite on S's directions and not off
# them: a diagonal of both signs, a factor group, and the two coordinates
# of the negative entries held.
function heldQuadratic(rng, T; n = 20)
    RealT = real(T)
    d = RealT.(1 .+ rand(rng, n))
    d[1:2] .= RealT[-3, -2]
    F = zeros(T, n, 2)
    F[1, 1] = F[2, 2] = 1
    F[3:n, :] .= rnd(rng, T, n - 2, 2) ./ 8
    return Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                        lowRank = [LowRank(rnd(rng, T, n, 2), rnd(rng, T, 2),
                                           Matrix{T}(Diagonal(RealT[2, 1]))),
                                   Quadratics.Equalities(F, rnd(rng, T, 2))])
end

# The whole quadratic's cases: the placed ones, a quadratic with couplings
# (definite, and with negative eigenvalues), and one held to equalities.
wholeCases(rng, T) =
    [placedCases(rng, T);
     setupCase("with couplings", coupledQuadratic(rng, T, 8.0));
     setupCase("with couplings, indefinite", coupledQuadratic(rng, T, -1.0));
     setupCase("held to equalities", heldQuadratic(rng, T))]

# A quadratic that a block plan splits into two chunks: six blocks of five
# coordinates in two clusters of three, a factor group on every block and
# one on each pair of neighbours of a cluster, all of positive cores, so
# that A ⪰ D; with `flips`, that many diagonal entries negative and beyond
# what the columns add, and A has exactly that many negative eigenvalues.
function clusteredQuadratic(rng, T; flips = 0)
    RealT = real(T)
    blocks, size = 6, 5
    n = blocks * size
    groups = LowRank[]
    for k in 1:blocks
        push!(groups, LowRank(rnd(rng, T, size, 2), rnd(rng, T, 2),
                              Matrix{T}(Diagonal(RealT[3, 2]));
                              support = [k]))
    end
    for k in (1, 2, 4, 5)
        push!(groups, LowRank(rnd(rng, T, 2 * size, 1), zeros(T, 1),
                              fill(T(2), 1, 1); support = [k, k + 1]))
    end
    d = RealT.(1 .+ rand(rng, n))
    d[size .* (1:flips)] .= RealT(-1000)
    return Quadratic{T}(n; b = rnd(rng, T, n), D = Diagonal(d),
                        blockSizes = fill(size, blocks), lowRank = groups)
end

# Quadratics with a rule part (`ruleQuadratic`: a rule on block 1, package
# blocks coupled to it, factor groups across both): an operator rule and a
# port rule, definite, and an operator rule with negative eigenvalues.
# `factorization`: whether the rule gives one, or its blocks are solved by
# iterations; among the latter the last is starved: no preconditioner, and
# one iteration in one step of refinement.
ruleCases(rng, T; factorization = true) =
    [setupCase("an operator rule",
               ruleQuadratic(rng, T; kind = :operator, shift = 8.0,
                             factorization, preconditioner = :spectral)),
     setupCase("a port rule",
               ruleQuadratic(rng, T; kind = :ports, shift = 8.0,
                             factorization, preconditioner = :diagonal)),
     factorization ?
     setupCase("an operator rule, indefinite",
               ruleQuadratic(rng, T; kind = :operator)) :
     setupCase("an operator rule, its iterations starved",
               ruleQuadratic(rng, T; kind = :operator, m = 20,
                             factorization, preconditioner = :identity);
               options = (; ruleIterations = 1, ruleRefinementSteps = 1),
               starved = true)]
iterativeCases(rng, T) = ruleCases(rng, T; factorization = false)

chunkedCases(rng, T) =
    [setupCase("definite", clusteredQuadratic(rng, T)),
     setupCase("with two negative eigenvalues",
               clusteredQuadratic(rng, T; flips = 2))]

wallCases(rng, T) = placedCases(rng, T; spans = true)

keptCases(rng, T) = [setupCase("definite", clusteredQuadratic(rng, T))]

# -----------------------------------------------------------------------------
# The references
# -----------------------------------------------------------------------------

# The status and the count of negative eigenvalues that a direct setup's
# counts give, by their rule (the manual, `DirectSolve`; `_solveStatus`)
# on the exact eigenvalues, ascending, with the window's half width: with
# a negative eigenvalue, whether one lies below the window; without,
# whether one lies in it.
function ruledStatus(values, window)::Tuple{Int, Symbol}
    negative = count(<(0), values)
    negative > 0 &&
        return negative, first(values) < -window ? :notConcave : :singular
    return 0, first(values) < window ? :singular : :converged
end

# The columns of a quadratic's factor groups, the equalities' among them,
# placed on its rows, with the columns of a span beside them: the columns
# whose rank a compressed core has where the groups' cores are of full
# rank, as the cases' are.
function coreColumns(case)
    q = case.host
    columns = Vector{eltype(case.ref.A)}[]
    for group in something(q.lowRank, ())
        rows = reduce(vcat, (collect(blockRange(q.layout, k))
                             for k in group.support))
        for j in axes(group.U, 2)
            column = zeros(eltype(case.ref.A), q.n)
            column[rows] .= big.(group.U[:, j])
            push!(columns, column)
        end
    end
    case.wall === nothing ||
        append!(columns, eachcol(big.(case.wall)))
    return reduce(hcat, columns)
end
exactRank(M)::Int =
    (σ = svdvals(M); count(>(σ[1] * big(2.0)^-100), σ))

# The solution of AX = G held to the complement of a span's columns, the
# complement's part of A⁻¹G: by the saddle-point matrix with an orthonormal
# basis of the span beside the equalities' columns.
function complementSolve(case, G)
    ref = case.ref
    Z = Matrix(qr(big.(case.wall)).Q)[:, 1:size(case.wall, 2)]
    F = [ref.F Z]
    m = size(F, 2)
    K = [ref.A F; F' zeros(eltype(F), m, m)]
    return (K \ [big.(G); zeros(eltype(K), m, size(G, 2))])[1:ref.n, :]
end

# The condition number that a setup's solve of a case is held to: the
# saddle-point matrix's, and with the wall's span eliminated that of A off
# the span, where the span is of eigenvectors (the least ones, in the
# cases).
function solveCondition(case)::Float64
    case.wall === nothing && return case.ref.condition
    values = case.ref.values[size(case.wall, 2)+1:end]
    return Float64(maximum(abs, values) / minimum(abs, values))
end

# An error against its reference, relative to the reference's size.
errorOf(X, reference)::Float64 =
    Float64(norm(big.(Array(X)) .- reference) / norm(reference))

# The residual of solutions X of AX = G as the solves report it: the
# largest of the columns', ‖g − Ax‖ over ‖A‖‖x‖ + ‖g‖ with the setup's
# bound of ‖A‖, the errors projected onto S's directions.
function trueResidual(case, X, G, normA)::Float64
    ref = case.ref
    E = ref.Z * (ref.Z' * (big.(Array(G)) .- ref.A * big.(Array(X))))
    return Float64(maximum(
        norm(E[:, j]) / (normA * norm(big.(Array(X)[:, j])) +
                         norm(big.(Array(G)[:, j])))
        for j in axes(E, 2)))
end

# Whether two methods have the same options, the status counts aside
# (which a setup made for a caller that keeps it leaves out).
sameOptions(a, b)::Bool =
    typeof(a) === typeof(b) &&
    all(name === :statusCounts ||
        isequal(getfield(a, name), getfield(b, name))
        for name in fieldnames(typeof(a)))

# -----------------------------------------------------------------------------
# The setups
# -----------------------------------------------------------------------------

# The table. An entry: the setup's type; the method that it is made with
# in element type T, with a case's options; its cases; how it is made of a
# case; the functions of
# the level above the verbs, the solve from the setup with its result and a
# caller's columns with theirs (nothing for a setup that no direct solve,
# or no split solve of columns, is made through); the verbs that it
# answers; those that it declines, though its type has their methods; and
# whether its solves are inexact (a rule block solved by iterations), so
# that the solve's status follows the residual.
directMethod(T; options...) =
    DirectSolve(T; singularTolerance = WINDOW, options...)
const SETUPS = [
    (name = "the whole quadratic", type = Quadratics._DirectSetup,
     method = directMethod,
     cases = wholeCases,
     make = (case, method, workspace) ->
         Quadratics._directSetup(method, case.q, workspace),
     solve = Quadratics._directSolve!,
     columns = Quadratics._splitSolveCertified!,
     verbs = DRIVEN_VERBS, declines = (), inexact = false),
    (name = "a block plan's chunks", type = Quadratics._ChunkedSetup,
     method = directMethod,
     cases = chunkedCases,
     make = (case, method, workspace) ->
         Quadratics._directSetup(method, case.q, workspace,
                                 blockPlan(case.q; path = :blocks)),
     solve = Quadratics._directSolve!,
     columns = Quadratics._splitSolveCertified!,
     verbs = DRIVEN_VERBS, declines = (), inexact = false),
    (name = "the wall's span eliminated", type = Quadratics._WallSetup,
     method = directMethod,
     cases = wallCases,
     make = (case, method, workspace) ->
         Quadratics._wallSetup(method, case.q, case.wall, workspace,
                               blockPlan(case.q; path = :whole)),
     solve = Quadratics._directSolve!,
     columns = Quadratics._splitSolveCertified!,
     verbs = DRIVEN_VERBS, declines = (), inexact = false),
    (name = "a quadratic with a rule part, factored",
     type = Quadratics._DirectSetup,
     method = directMethod,
     cases = ruleCases,
     make = (case, method, workspace) ->
         Quadratics._directSetup(method, case.q, workspace),
     solve = Quadratics._directSolve!, columns = nothing,
     verbs = Tuple(setdiff(DRIVEN_VERBS, RULE_DECLINES)),
     declines = RULE_DECLINES, inexact = false),
    (name = "a quadratic with a rule part solved by iterations",
     type = Quadratics._DirectSetup,
     method = directMethod,
     cases = iterativeCases,
     make = (case, method, workspace) ->
         Quadratics._directSetup(method, case.q, workspace),
     solve = Quadratics._directSolve!, columns = nothing,
     verbs = Tuple(setdiff(DRIVEN_VERBS, RULE_DECLINES)),
     declines = RULE_DECLINES, inexact = true),
    (name = "conjugate gradients' set-up, kept", type = Quadratics._CGKept,
     method = (T; options...) -> ConjugateGradient(T; options...),
     cases = keptCases,
     make = (case, method, workspace) ->
         Quadratics._cgKept(method, workspace, nothing),
     solve = nothing, columns = nothing,
     verbs = KEPT_VERBS, declines = (), inexact = false)]

# -----------------------------------------------------------------------------
# The battery
# -----------------------------------------------------------------------------

# What the battery's bounds are, in units of ε and of the solve's
# condition number κ, with what was measured on these cases (2026-12-30):
# a solve's forward error (measured up to 0.2 κε); the reported residual
# (up to 1 ε) and how far the residual from the stored parts may lie above
# it; a factorization's backward error (0 without couplings).
const FORWARD = 4
const RESIDUAL = 16
const FACTORIZATION = 64
# And where a rule block is solved by iterations, in units of the rule's
# tolerance and of κ: a solve's forward error.
const ITERATED = 4

@testset "the seam's table: every verb is a column, and a setup answers \
          the verbs that its entry lists and no other" begin
    @test !isempty(SEAM_VERBS) && allunique(SEAM_VERBS)
    @test issetequal(SEAM_VERBS, DRIVEN_VERBS)
    for entry in SETUPS
        @test issubset(entry.verbs, SEAM_VERBS)
        @test issubset(entry.declines, SEAM_VERBS)
        @test isempty(intersect(entry.verbs, entry.declines))
        @test entry.columns === nothing || entry.solve !== nothing
        T = Float64
        method = entry.method(T)
        case = first(entry.cases(Xoshiro(1), T))
        q = case.host
        setup = entry.make((; case..., q), method, Workspace())
        @test setup isa entry.type
        for verb in SEAM_VERBS
            @test answers(verb, setup) ==
                  (verb in entry.verbs || verb in entry.declines)
        end
        # A verb that the entry declines is not answered in silence.
        G = rnd(Xoshiro(2), T, q.n, 2)
        for verb in entry.declines
            @test_throws Exception ask(verb, setup, q, G, Workspace())
        end
    end
end

# A caller keeps a setup in a `SolveSetup`, marked as an evaluation slot's
# as it is assembled then (src/qcqp/setups.jl): the mark, not the setup,
# says whether it still serves, so that every setup of the table is held
# and served alike, and none after the slot's next assembly, when the
# quadratic may have changed.
@testset "a caller's SolveSetup holds every setup of the table, and \
          serves it until its slot is assembled again" begin
    T = Float64
    rng = Xoshiro(3)
    L, _ = wallLagrangian(rng, T, identity)
    slot = L.evalSlots[1]
    for entry in SETUPS
        case = first(entry.cases(rng, T))
        made = entry.make((; case..., q = case.host), entry.method(T),
                          Workspace())
        kept = SolveSetup()
        @test Quadratics._keepSetup!(kept, slot, made) === kept
        @test Quadratics._isSetupOf(kept, slot)
        @test Quadratics._keptSetup(slot, kept) === made
        @test Quadratics._setupSpan(kept) === Quadratics._setupSpan(made)
        assemble!(L, 1)
        @test kept.setup === made && !Quadratics._isSetupOf(kept, slot)
        @test Quadratics._keptSetup(slot, kept) === nothing
    end
end

@testset "the seam, verb by verb, against the stored parts in BigFloat: \
          $(entry.name) ($(B.name), $T)" for entry in SETUPS, B in BACKENDS,
                                              T in machineTypes(B)
    rng = Xoshiro(20261230)
    RealT = real(T)
    asks(verb) = verb in entry.verbs
    (; inexact) = entry
    for hostCase in entry.cases(rng, T)
        case = (; hostCase..., q = B.to(hostCase.host),
                wall = hostCase.wall === nothing ? nothing :
                       B.to(hostCase.wall))
        (; q, ref, tame, starved) = case
        @test !starved || inexact
        n = q.n
        workspace = Workspace()
        method = entry.method(T; case.options...)
        setup = entry.make(case, method, workspace)
        @test setup isa entry.type
        κ = solveCondition(hostCase)
        # What one solve through the setup is held to: the rounding of a
        # factorization, or the tolerance of a rule block's iterations.
        accuracy = inexact ? ITERATED * κ * method.ruleTolerance :
                             FORWARD * κ * eps(RealT)
        normA = Float64(opnorm(ref.A))
        G = B.to(rnd(rng, T, n, 2))
        fields = fieldsOnS(ref, Array(G))
        count, status = ruledStatus(ref.values,
                                    WINDOW * diagonalScale(case.host))

        # ‖A‖'s bound: a bound, and within twice the norm of the
        # magnitudes of A's terms.
        if asks(:_setupNormA)
            bound = Quadratics._setupNormA(setup)
            _, M = denseHomogeneous(case.host)
            @test normA <= bound * (1 + 8 * eps(RealT))
            @test bound <= 2 * Float64(opnorm(M[2:end, 2:end]))
        end

        # The counts' status and count of negative eigenvalues, by the
        # rule on the exact eigenvalues at the window's two ends; without
        # a count where a rule block has no factorization to count by.
        if entry.solve !== nothing && !inexact
            @test setup.status === status
            @test setup.negativeCount == count
        elseif entry.solve !== nothing
            @test setup.status === :converged
            @test setup.negativeCount === nothing
        end

        # The element type of a solve: the quadratic's and the columns'.
        if asks(:_setupEltype)
            for E in (G, B.to(rnd(rng, RealT, n, 2)),
                      B.to(rnd(rng, complex(RealT), n, 2)))
                @test Quadratics._setupEltype(setup, E) ===
                      promote_type(T, eltype(E))
            end
        end

        # AX = G, to the setup's accuracy; the same a second time
        # (`again`).
        if asks(:_setupSolve!)
            for again in (false, true)
                X = B.to(zeros(T, n, 2))
                @test Quadratics._setupSolve!(X, setup, q, copy(G), false,
                                              workspace; again) === X
                starved || @test errorOf(X, fields) <= accuracy
                @test B.name == "CPU" || X isa B.array
            end
        end

        # A refinement's correction for errors E: A⁻¹E, and through a
        # setup with the span the complement's part alone.
        if asks(:_setupCorrection!)
            Δ = B.to(zeros(T, n, 2))
            @test Quadratics._setupCorrection!(Δ, setup, q, copy(G),
                                               workspace) === Δ
            reference = case.wall === nothing ? fields :
                        complementSolve(hostCase, Array(G))
            starved || @test errorOf(Δ, reference) <= accuracy
        end

        # Whether a rule block is solved by iterations; and where the
        # working precision resolves the system, the solutions have digits
        # in every direction.
        asks(:_setupInexact) &&
            @test Quadratics._setupInexact(setup) == inexact
        if asks(:_isResolved)
            resolved = Quadratics._isResolved(setup)
            @test resolved || !tame
            if resolved && asks(:_setupSolve!)
                X = B.to(zeros(T, n, 2))
                Quadratics._setupSolve!(X, setup, q, copy(G), false,
                                        workspace)
                @test errorOf(X, fields) <= 1 / 4
            end
        end

        # A caller's columns by the split: the solutions, and their
        # products with the columns.
        if asks(:_splitSolve!)
            Z = B.to(zeros(T, n, 2))
            @test Quadratics._splitSolve!(Z, setup, q, copy(G),
                                          workspace) === Z
            @test errorOf(Z, fields) <= FORWARD * κ * eps(RealT)
            products = big.(Array(G))' * fields
            @test errorOf(Array(G)' * Array(Z), products) <=
                  FORWARD * κ * eps(RealT)
        end

        # The factorizations' backward errors: none without couplings, and
        # at σ = 0 no more than the largest.
        coupled = case.host.couplings !== nothing
        backward = inexact ? method.ruleTolerance :
                             FACTORIZATION * eps(RealT)
        if asks(:_setupFactorizationError)
            error = Quadratics._setupFactorizationError(setup)
            # Starved iterations show in it: the certificate of a setup
            # whose rule block was not solved.
            @test error isa Float64 && error >= 0 &&
                  (error <= backward) == !starved
            @test coupled || error == 0
        end
        if asks(:_setupZeroShiftError)
            error = Quadratics._setupZeroShiftError(setup)
            @test error isa Float64 && 0 <= error <= backward
            @test coupled || error == 0
            asks(:_setupFactorizationError) &&
                @test error <= Quadratics._setupFactorizationError(setup)
        end

        # The compressed core's rank: that of the groups' columns, with
        # the span's.
        asks(:_setupCoreRank) && !coupled &&
            @test Quadratics._setupCoreRank(setup) ==
                  exactRank(coreColumns(hostCase))

        # No count's matrix is formed again where every eigenvalue is far
        # from the window.
        if asks(:_setupReformations)
            reformations = Quadratics._setupReformations(setup)
            @test reformations isa Int && reformations >= 0
            @test !tame || reformations == 0
        end

        # What a caller that keeps the setup reads of it: the method, the
        # span as its columns were named, and whether a later call names
        # the same span.
        if asks(:_setupMethod)
            @test sameOptions(Quadratics._setupMethod(setup), method)
        end
        if asks(:_setupSpan)
            span = Quadratics._setupSpan(setup)
            @test case.wall === nothing ? span === nothing :
                                          isequal(span, case.wall)
        end
        if asks(:_sameSpan)
            other = B.to(rnd(rng, T, n, 1))
            @test Quadratics._sameSpan(setup, case.wall)
            @test !Quadratics._sameSpan(setup, other)
            if case.wall !== nothing
                @test Quadratics._sameSpan(setup, copy(case.wall))
                @test !Quadratics._sameSpan(setup, nothing)
                @test !Quadratics._sameSpan(setup, [case.wall other])
            end
        end

        # What a direct check of the same quadratic starts from: nothing,
        # or a start from which the check brackets the least eigenvalue
        # and counts the negative ones.
        if asks(:_setupCheckStart) && inexact
            # A rule block without a factorization gives no count to
            # start from, and the checks by counts say so.
            @test_throws RuleUnsupportedError Quadratics._setupCheckStart(
                setup, DirectEigen(T), Workspace())
        elseif asks(:_setupCheckStart)
            for check in (DirectEigen(T), InertiaCount(T))
                start = Quadratics._setupCheckStart(setup, check,
                                                    Workspace())
                entry.solve === nothing && @test start === nothing
                start === nothing && continue
                result = Quadratics._checkedDefiniteCheck(
                    q, check, nothing, Xoshiro(7), Workspace(), start;
                    wall = case.wall)
                λ = Float64(first(ref.values))
                slack = 8 * eps(RealT) * normA
                @test result.bracket[1] - slack <= λ <=
                      result.bracket[2] + slack
                @test result.negativeCount === nothing ||
                      result.negativeCount == count
            end
        end

        entry.solve === nothing && continue
        # The level above the verbs. The solve from the setup, of the
        # quadratic's own right-hand side and of columns, with its result:
        # the solutions, the status and the count as the setup's, a
        # residual that the stored parts bear out, and what the verbs say.
        projector = Quadratics._equalityProjector(q)
        for W in (nothing, G)
            out = W === nothing ? B.to(zeros(T, n)) : B.to(zeros(T, n, 2))
            result = entry.solve(out, setup, method, q, W, workspace;
                                 projector)
            reference = W === nothing ? onS(ref) : fields
            @test result.x === out
            if inexact
                # The status follows the residual (the manual,
                # `DirectSolve`): converged where the iterations reached
                # the rule's tolerance, with solutions to that accuracy,
                # and out of iterations where they were starved.
                @test (result.residual <= method.ruleTolerance) == !starved
                @test result.status ===
                      (starved ? :maxIterations : :converged)
                @test result.negativeCount === nothing
                starved || @test errorOf(out, reference) <= accuracy
            else
                @test errorOf(out, reference) <= accuracy
                @test result.status === status
                @test result.negativeCount == count
                @test result.residual <= RESIDUAL * eps(RealT)
            end
            if W !== nothing && asks(:_setupNormA)
                @test trueResidual(hostCase, out, G,
                                   Quadratics._setupNormA(setup)) <=
                      result.residual + RESIDUAL * eps(RealT)
            end
            @test result.equalityError <= RESIDUAL * eps(RealT) * κ
            asks(:_setupFactorizationError) &&
                @test result.factorizationError ==
                      Quadratics._setupFactorizationError(setup)
            asks(:_setupCoreRank) &&
                @test result.coreRank == Quadratics._setupCoreRank(setup)
            asks(:_setupReformations) &&
                @test result.reformations ==
                      Quadratics._setupReformations(setup)
        end

        # A caller's columns from the setup, with their result; and for a
        # refinement's correction, where a setup with the span solves the
        # complement's part alone.
        entry.columns === nothing && continue
        for correction in (false, true)
            Z = B.to(zeros(T, n, 2))
            result = entry.columns(Z, setup, method, q, copy(G), workspace;
                                   projector, correction)
            reference = correction && case.wall !== nothing ?
                        complementSolve(hostCase, Array(G)) : fields
            @test result.x === Z
            @test errorOf(Z, reference) <= FORWARD * κ * eps(RealT)
            @test result.status === :converged
            correction && case.wall !== nothing ||
                @test result.residual <= RESIDUAL * eps(RealT)
            asks(:_setupZeroShiftError) &&
                @test result.factorizationError ==
                      Quadratics._setupZeroShiftError(setup)
        end
    end
end
