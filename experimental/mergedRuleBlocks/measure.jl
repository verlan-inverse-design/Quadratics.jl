# The measurements of this folder (README.md has the tables and what they
# say). `julia measure.jl OUT [sections]`: each section writes a plain table
# to the directory OUT and prints it. Every seed is in the calls below.
include("instances.jl")

const OUT = mkpath(get(ARGS, 1, mktempdir()))
const SECTIONS = length(ARGS) > 1 ? ARGS[2:end] :
                 ["smallSet", "solves", "columns", "counts", "closest",
                  "limits", "cost"]
const TYPES = (Float64, ComplexF64)
const STRESS = 1:40                       # the stress campaign's seeds

middle(v)::Float64 = isempty(v) ? NaN : sort(Float64.(v))[cld(length(v), 2)]
worst(v)::Float64 = isempty(v) ? NaN : Float64(maximum(v))
short(x::Real)::String = !isfinite(x) ? string(x) :
    x == round(x) && abs(x) < 1e5 ? string(Int(x)) :
    string(round(Float64(x); sigdigits = 3))
spread(v)::String = short(middle(v)) * " / " * short(worst(v))

# A table: its rows as they come, to the file and the output.
function table(f, name::String, header::Vector{String})::Nothing
    name in SECTIONS || return nothing
    open(joinpath(OUT, name * ".txt"), "w") do io
        function row(cells...)
            line = join(string.(cells), " | ")
            println(io, line); flush(io)
            println(name, ": ", line); flush(stdout)
        end
        row(header...)
        f(row)
    end
    return nothing
end

# The families of an element type, by name.
function families(T)::Vector
    return ["tests" => reduce(vcat, [testQuadratics(T, s)
                                     for s in 3510:3511]),
            "stress" => stressQuadratics(T, STRESS),
            "small" => reduce(vcat, [smallQuadratics(T, s)
                                     for s in 3520:3521])]
end

# q moved so that its least eigenvalue in magnitude is δ of ‖A‖.
function nearSingular(q::Quadratic{T}, δ::Real)::Quadratic where {T}
    values = exactValues(q)
    near = values[argmin(abs.(values))]
    c = Float64(δ * maximum(abs, values) - near)
    return Quadratic(q.n; c = q.c, b = q.b, D = q.D.diag .+ c,
                     lowRank = q.lowRank, couplings = q.couplings,
                     blockSizes = q.layout.sizes, rules = q.rules,
                     completeSquares = false)
end

# =============================================================================
# 1. Where the small set comes from
# =============================================================================

# Of q at the shift σ: |S|, its rows that touch a rule's pixel, the
# columns of the coupled system's border (a solve with each rule a
# column), and the rows that the prototype raises and the solves that its
# point takes (`missing` where it makes none).
function smallSetAt(q::Quadratic{T}, σ::Real)::NamedTuple where {T}
    systems = Quad._ShiftedSystems(q, DirectEigen(T), Workspace())
    _, compressed, σᵦ = Quad._shifted(systems, real(T)(σ))
    S = Array(Quad._rulePartition(systems, compressed, σᵦ).S)
    structure = q.ruleStructure
    touching = count(i -> any(r -> structure.pixelOf[r][i] <=
                                   size(structure.touching[r], 1),
                              eachindex(q.rules)), S)
    bare = Quad._explicitPart(q)
    made = [ruleBlockPoint(bare; σ, reading) for reading in (:share, :growth)]
    of(point, what) = point isa Symbol ? missing :
                      getfield(point.done, what)
    return (; small = length(S), touching,
            border = length(S) + length(compressed.Λhost),
            raised = of(made[1], :raised), solves = of(made[1], :ruleSolves),
            grown = of(made[2], :raised), fewer = of(made[2], :ruleSolves))
end

table("smallSet", ["family", "T", "where", "instances", "points",
                   "points with S", "|S| (median / worst)", "S touching",
                   "border columns", "raised :share", "solves :share",
                   "raised :growth", "solves :growth", "no point"]) do row
    for T in TYPES, (name, family) in families(T)
        checked = NamedTuple[]
        zeroes = [smallSetAt(q, 0.0) for q in family]
        for q in family
            told, tally = withTally(q)
            definiteCheck(told; method = DirectEigen(T))
            append!(checked, [smallSetAt(q, σ)
                              for σ in unique(tally.shifts)])
        end
        for (place, found) in (("σ = 0", zeroes), ("the check", checked))
            take(what) = collect(skipmissing(getfield.(found, what)))
            row(name, T, place, length(family), length(found),
                count(>(0), take(:small)), spread(take(:small)),
                spread(take(:touching)), spread(take(:border)),
                spread(take(:raised)), spread(take(:solves)),
                spread(take(:grown)), spread(take(:fewer)),
                count(f -> f.raised === missing || f.grown === missing,
                      found))
        end
    end
end

# =============================================================================
# 2. The solve with 𝒫
# =============================================================================

table("solves", ["family", "T", "way", "instances", "no solution",
                 "error in ε (median / worst)", "raised", "rule solves",
                 "factorizations", "rounds kept"]) do row
    for T in TYPES
        sets = families(T)
        push!(sets, "wall 1e-8" => [nearSingular(Quad._explicitPart(q), 1e-8)
                                    for q in last(sets[1])],
                    "small wall 1e-8" =>
                        [nearSingular(Quad._explicitPart(q), 1e-8)
                         for q in last(sets[3])])
        for (name, family) in sets
            cases = map(family) do q
                bare = Quad._explicitPart(q)
                exact = denseRuleA(bare; W = BigFloat) \
                        denseLinear(bare; W = BigFloat)
                (bare, exact)
            end
            function report(way, solveOne)
                found = [solveOne(withTally(bare)..., exact)
                         for (bare, exact) in cases]
                good = filter(f -> isfinite(f.error), found)
                row(name, T, way, length(found), length(found) - length(good),
                    spread([f.error for f in good]),
                    spread([f.raised for f in good]),
                    spread([f.solves for f in good]),
                    spread([f.factorizations for f in good]),
                    spread([f.rounds for f in good]))
            end
            for steps in (1, 2)
                report("coupled, $steps step(s)", (q, tally, exact) -> begin
                    r = solve(q; method = DirectSolve(
                        T; merged = false, statusCounts = false,
                        refinementSteps = steps))
                    (; error = roundings(r.x, exact, T), raised = 0,
                     tally.solves, tally.factorizations,
                     rounds = r.iterations)
                end)
            end
            # The control: the coupled system, its border and all, with the
            # prototype's rounds on the wide type's errors.
            for rounds in (1, 2)
                report("coupled, $rounds wide round(s)",
                       (q, tally, exact) -> begin
                    method = DirectSolve(T; statusCounts = false,
                                         refinementSteps = 0)
                    setup = Quad._directSetup(method, q, Workspace())
                    function through(b)
                        X = zeros(T, q.n, 1)
                        Quad._directSolve!(X, setup, method, q,
                                           reshape(b, :, 1), Workspace())
                        return vec(X)
                    end
                    x, kept, _, _ = Quad._refinedRounds(
                        z -> through(T.(Quad._explicitErrors(q, z, nothing))),
                        through(Vector{T}(Quad._explicitLinear(q))),
                        Quad._unitRoundoff(T), rounds)
                    (; error = roundings(x, exact, T),
                     raised = length(setup.system.package.S),
                     tally.solves, tally.factorizations, rounds = kept)
                end)
            end
            for (reading, rounds) in ((:share, 0), (:share, 1), (:share, 2),
                                      (:growth, 2))
                report("raised $reading, $rounds round(s)",
                       (q, tally, exact) -> begin
                    point = ruleBlockPoint(q; reading)
                    point isa Symbol &&
                        return (; error = Inf, raised = 0, solves = 0,
                                factorizations = 0, rounds = 0)
                    x, kept, _, _ = pointSolve(point; rounds)
                    (; error = roundings(x, exact, T),
                     point.done.raised, tally.solves, tally.factorizations,
                     rounds = kept)
                end)
            end
        end
    end
end

# =============================================================================
# 3. The whole solve with the columns
# =============================================================================

# q with its cores times `core` and its rules' parameters times `weight`.
function stiffened(q::Quadratic{T}; core::Real = 1, weight::Real = 1
                   )::Quadratic where {T}
    times(ϑ::DiagonalParameter) =
        DiagonalParameter(weight * ϑ.weight, weight .* ϑ.d)
    times(ϑ::PortParameter) = PortParameter(weight .* ϑ.blocks)
    groups = q.lowRank === nothing ? nothing :
             [LowRank(g.U, g.β, core .* g.C; support = g.support)
              for g in q.lowRank]
    return Quadratic(q.n; c = q.c, b = q.b, D = q.D, lowRank = groups,
                     couplings = q.couplings, blockSizes = q.layout.sizes,
                     rules = [RuleTerm(t.blocks, t.rule, times(t.ϑ))
                              for t in q.rules], completeSquares = false)
end

table("columns", ["family", "T", "way", "instances", "no solution",
                  "not converged", "error in ε (median / worst)",
                  "worst among converged", "rule solves"]) do row
    for T in TYPES
        sets = families(T)
        grouped = filter(q -> q.lowRank !== nothing,
                         [last(sets[1]); last(sets[3])])
        for core in (1e6, 1e9, 1e12)
            push!(sets, "cores × $core" => [stiffened(q; core)
                                            for q in grouped])
        end
        for weight in (1e6, 1e12)
            push!(sets, "rule × $weight" => [stiffened(q; weight)
                                             for q in grouped])
        end
        for (name, family) in sets
            exacts = [denseRuleA(q; W = BigFloat) \
                      denseLinear(q; W = BigFloat) for q in family]
            function report(way, solveOne)
                found = [solveOne(withTally(q)..., exact)
                         for (q, exact) in zip(family, exacts)]
                good = filter(f -> isfinite(f.error), found)
                sure = filter(f -> f.converged, good)
                row(name, T, way, length(found), length(found) - length(good),
                    length(good) - length(sure),
                    spread([f.error for f in good]),
                    short(worst([f.error for f in sure])),
                    spread([f.solves for f in good]))
            end
            for merged in (false, true)
                report("merged = $merged", (q, tally, exact) -> begin
                    r = solve(q; method = DirectSolve(T; merged))
                    (; error = roundings(r.x, exact, T),
                     converged = r.status in (:converged, :notConcave),
                     tally.solves)
                end)
            end
            for rounds in (1, 2)
                report("raised, $rounds round(s)", (q, tally, exact) -> begin
                    point = columnsPoint(q)
                    point isa Symbol &&
                        return (; error = Inf, converged = false, solves = 0)
                    x, taken = Quad._pointSolve(point, q; rounds)
                    # (Converged by the rounds' own estimate: no status is
                    # built here.)
                    (; error = roundings(x, exact, T),
                     converged = taken.estimate <= 4eps(real(T)),
                     tally.solves)
                end)
            end
        end
    end
end

# =============================================================================
# 4. The count
# =============================================================================

# Shifts that ask of a count what is hard: between the eigenvalues, a few
# distances beside each, and at the package's own entries; or, with
# `closest`, within a few roundings of each eigenvalue, where a count that
# claims to be certain has to be proven.
function askedShifts(values::Vector{BigFloat}, q::Quadratic, T;
                     closest::Bool = false)::Vector
    spread = maximum(abs, values)
    v = Float64.(values)
    beside = [Float64(λ + s * δ * spread) for λ in values
              for δ in (1e-6, 1e-10, 1e-13) for s in (-1, 1)]
    closest && return unique(
        real(T).([Float64(λ + s * δ * spread) for λ in values
                  for δ in (1e-14, 1e-15, 1e-16) for s in (-1, 1)]))
    rows = findall(isfinite, q.D.diag)
    return unique(real(T).([(v[1:end-1] .+ v[2:end]) ./ 2; beside;
                            q.D.diag[rows]; 0.0]))
end

for closest in (false, true)
    table(closest ? "closest" : "counts",
          ["family", "T", "of", "instances", "counts", "right", "wrong",
           "open", "open beyond 1e-12‖𝒫‖", "refused",
           "residual in ε (median / worst)", "open with bounds",
           "factorizations", "rule solves"]) do row
        for T in TYPES, (name, family) in families(T)
            cases = [(bare = Quad._explicitPart(q);
                      (bare, exactValues(bare))) for q in family]
            for way in ("coupled", "raised")
                right = wrong = open = far = refused = differ = 0
                residuals, factored, solved = Float64[], Int[], Int[]
                for (bare, values) in cases
                    told, tally = withTally(bare)
                    ν = Float64(maximum(abs, values))
                    for σ in askedShifts(values, bare, T; closest)
                        reset!(tally)
                        found = if way == "coupled"
                            systems = Quad._ShiftedSystems(
                                told, InertiaCount(T), Workspace())
                            Quad._countBelow(systems, σ)
                        else
                            point = ruleBlockPoint(told; σ)
                            if point isa Symbol
                                refused += 1
                                continue
                            end
                            isempty(point.raised) || push!(residuals, maximum(
                                Float64(norm(view(point.E, :, j)) /
                                        (ν * norm(view(point.X, :, j)) + 1))
                                for j in axes(point.E, 2)) / eps(real(T)))
                            pointCount(point)
                        end
                        push!(factored, tally.factorizations)
                        push!(solved, tally.solves)
                        below = count(<(big(σ)), values)
                        if Quad._isCertain(found)
                            found.value == below ? (right += 1) : (wrong += 1)
                        else
                            open += 1
                            found.low <= below <= found.high || (wrong += 1)
                            far += minimum(abs, values .- big(σ)) > 1e-12ν
                            differ += found.high - found.low < bare.n
                        end
                    end
                end
                row(name, T, way, length(cases), right + wrong + open + refused,
                    right, wrong, open, far, refused, spread(residuals), differ,
                    spread(factored), spread(solved))
            end
        end
    end
end

# =============================================================================
# 5. The limits
# =============================================================================

# The outcome of f(): its value, or the error's type and message.
function outcome(f)::String
    try
        return string(f())
    catch err
        return string(nameof(typeof(err)), ": ",
                      first(split(sprint(showerror, err), '\n')))
    end
end
# A count as certain, or its bounds.
told(c::Quad._Count)::String =
    Quad._isCertain(c) ? "$(c.value), certain" : "open in $(c.low):$(c.high)"

# q with every rule replaced by `change(rule)`.
withRules(change, q::Quadratic{T}) where {T} =
    Quadratic{T}(q, q.c, q.b, q.D, q.lowRank, q.couplings, q.offsets,
                 [RuleTerm(t.blocks, change(t.rule), t.ϑ) for t in q.rules])

table("limits", ["limit", "T", "instances", "way", "no solution",
                 "error in ε (median / worst)", "count or refusal",
                 "right / wrong / open / refused"]) do row
    # The quadratics without their groups, each with its dense A and linear
    # part in BigFloat: `denseRuleA`'s, or those that come with it. (An
    # instance that is singular exactly, as a zero row that nothing is
    # coupled to makes it, has no solution to compare with and is left out.)
    function both(limit, T, given)
        cases = map(given) do q
            q isa Tuple && return q
            bare = Quad._explicitPart(q)
            return bare, denseRuleA(bare; W = BigFloat),
                   denseLinear(bare; W = BigFloat)
        end
        family = [(bare, A \ b, values) for (bare, A, b) in cases
                  for values in (spectrum(A),)
                  if minimum(abs, values) > 1e-60]
        for way in ("coupled", "raised")
            errors, tallies, words = Float64[], zeros(Int, 4), ""
            for (bare, exact, values) in family
                below = count(<(0), values)
                x = way == "coupled" ?
                    solve(bare; method = DirectSolve(T; merged = false)).x :
                    (point = ruleBlockPoint(bare);
                     point isa Symbol ? fill(T(NaN), bare.n) :
                     first(pointSolve(point; rounds =
                         Quad._setupInexact(point) ? 10 : 2)))
                push!(errors, roundings(x, exact, T))
                try
                    systems = Quad._ShiftedSystems(bare, InertiaCount(T),
                                                   Workspace())
                    c = way == "coupled" ?
                        Quad._countBelow(systems, zero(real(T))) :
                        pointCount(ruleBlockPoint(bare))
                    tallies[!Quad._isCertain(c) ? 3 :
                            c.value == below ? 1 : 2] += 1
                    words == "" && (words = told(c))
                catch err
                    err isa RuleUnsupportedError || err isa MethodError ||
                        rethrow()
                    tallies[4] += 1
                    words = first(sprint(showerror, err), 60) * "…"
                end
            end
            good = filter(isfinite, errors)
            row(limit, T, length(family), way,
                length(errors) - length(good), spread(good), words,
                join(tallies, " / "))
        end
    end
    for T in TYPES
        both("no factorization", T,
             [ruleQuadratic(Xoshiro(3540 + s), T; kind, n₄ = 2, shift,
                            factorization = false, groups = false)
              for s in 1:4 for kind in (:operator, :ports)
              for shift in (0.0, 6.0)])
        both("no factorization, small entries", T,
             [Quad._explicitPart(withRules(Quad._WithoutFactorization, q))
              for q in smallQuadratics(T, 3520)
              if only(q.rules).rule isa DenseRule])
        both("perturbed pivots", T,
             [withRules(PerturbingRule, q) for q in testQuadratics(T, 3550)
              if only(q.rules).rule isa DenseRule])
    end
    for T in (Float32, ComplexF32)
        both("single precision", T,
             [testQuadratics(T, 3560); smallQuadratics(T, 3561)])
    end
    # Mixed quadratics (real, their complex rules realified), as they are
    # and with small entries on the real density; the same with a rule that
    # factors proper parameters only.
    for (name, wrap) in (("mixed", identity),
                         ("mixed, proper parameters only", ProperOnlyRule))
        both(name, Float64, map(Iterators.product(1:4, (0.0, 4.0),
                                                  (false, true))) do (s, shift,
                                                                      small)
            data = photonicData(Xoshiro(3570 + s), 5; shift)
            small && (data.D[6:10] .*= [1, 1e-9, 1e-13, 0, 1])
            data = merge(data, (; groups = []))
            Q, _ = denseMixed(data)
            (Quad._realification(mixedQuadratic(data; wrap)),
             -Q[2:end, 2:end], Q[2:end, 1])
        end |> vec)
    end
    # The refusals, the package's and the prototype's.
    rng = Xoshiro(3580)
    m = 4
    rule = DenseRule(randomHermitian(rng, Float64, m))
    ϑ = DiagonalParameter(randn(rng, m))
    two = Quadratic(2m; D = ones(2m), blockSizes = [m, m],
                    rules = [RuleTerm(1, rule, ϑ), RuleTerm(2, rule, ϑ)],
                    couplings = PointwiseCoupling(1, 2, ones(m)))
    twice = Quadratic(m + 2; D = ones(m + 2), blockSizes = [m, 2],
                      rules = RuleTerm(1, rule, ϑ),
                      couplings = [PointwiseCoupling(2, 1, [1], [1], [1.0]),
                                   PointwiseCoupling(2, 1, [1], [2], [1.0])])
    fields = Quadratic(3m; D = [ones(m); fill(9.0, 2m)],
                       blockSizes = [m, m, m],
                       rules = RuleTerm(2:3, DensePortRule(randn(rng, m, m)),
                                        PortParameter(randomPortBlocks(
                                            rng, Float64, m, 4))))
    for (limit, q) in (("two rules coupled", two),
                       ("a component on two pixels", twice),
                       ("variable fields", fields))
        for (way, f) in (("coupled", () -> solve(q; method = DirectSolve())),
                         ("raised", () -> ruleBlockPoint(q)))
            row(limit, Float64, 1, way, "", "", outcome(f), "")
        end
    end
end

# =============================================================================
# 6. The cost of many rows, and of the readings
# =============================================================================

# A rule of m pixels beside n₂ package rows on them, `small` of these zero.
function manyRows(T, m::Integer, small::Integer; κ = 0.5)::Quadratic
    rng = Xoshiro(3590 + small)
    q = ruleQuadratic(rng, T; kind = :operator, m, n₂ = m, n₃ = 1,
                      pairs = false, groups = false, couplingScale = κ)
    return withPackageDiagonal((i, d) -> i <= m + small ? zero(d) :
                                         1 + abs(d), q)
end

table("cost", ["pixels", "zero rows", "coupling", "way", "seconds (setup)",
               "seconds (a solve)", "rule solves", "factorizations",
               "raised", "error in ε", "count"]) do row
    T = Float64
    for κ in (0.05, 0.5), small in (0, 10, 50, 150)
        m = 200
        q, tally = withTally(manyRows(T, m, small; κ))
        exact = denseRuleA(q; W = BigFloat) \ denseLinear(q; W = BigFloat)
        method = DirectSolve(T; statusCounts = false)
        # (Alternately, three times, the least of each.)
        times = Dict(way => (Inf, Inf) for way in ("coupled", ":share",
                                                   ":growth"))
        last = Dict{String, Any}()
        for _ in 1:3, way in keys(times)
            reset!(tally)
            x = zeros(T, q.n)
            if way == "coupled"
                a = @elapsed setup = Quad._directSetup(method, q, Workspace())
                spent = (tally.solves, tally.factorizations)
                b = @elapsed Quad._directSolve!(x, setup, method, q, nothing,
                                                Workspace())
                counted = "$(setup.negativeCount)"
                raised = length(setup.system.package.S)
            else
                a = @elapsed point = ruleBlockPoint(
                    q; reading = Symbol(way[2:end]))
                spent = (tally.solves, tally.factorizations)
                b = @elapsed x = first(pointSolve(point; rounds = 1))
                counted = told(pointCount(point))
                raised = length(point.raised)
            end
            times[way] = min.(times[way], (a, b))
            last[way] = (; spent, counted, raised,
                         error = roundings(x, exact, T))
        end
        for way in ("coupled", ":share", ":growth")
            (; spent, counted, raised, error) = last[way]
            row(m, small, κ, way, short.(times[way])..., spent..., raised,
                short(error), counted)
        end
    end
end
