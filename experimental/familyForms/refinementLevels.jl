# The second level of refinement tried outside the package (the plan's
# §5.10, "Explored beside the restructuring"; Sean's note of 2026-12-27 that
# refinement is a lever of the families' forms too). The errors of the
# quadratic as given, in more than the working precision, are taken off by
# corrections made of the form's own solves: one solve a round, as the
# package's rounds (src/solve/refinement.jl), or a flexible GMRES whose
# preconditioner is that solve (Saad's FGMRES; the refinement of Carson and
# Higham, 2017, with the preconditioner on the right). From the
# repository's root:
#
#     julia --project=. --threads=4 \
#         experimental/familyForms/refinementLevels.jl SET...
#
# with the sets `stress` (measureFast.jl's quadratics with the hard features
# at once, by what the package's refinement did with each), `lines`
# (measure.jl's tables), `skew` (one heavy direction inside a lighter
# family, basisConditioning.jl's), `families` (basisYardstick.jl's, 16 and
# 50 of them) and `heavier` (the tables' lines across blocks at weights of
# 10¹⁴ to 10¹⁶, where the form's solve leaves an error of the size of the
# solution). `SEEDS` in the environment: the programs of a line; `STEPS`:
# the most steps of a restart (8).
#
# Every vector that is rounded to the working precision is of the size of
# the errors: with the preconditioner on the right the Krylov vectors are
# A(S v) for the solve S, a product in the wide type whose heavy terms
# cancel before it is rounded. (On the left they would be S(A v), and the
# rounding of A v, at ε times the heaviest weight, would come back from the
# light directions as large as that.) The wide type here is BigFloat, so
# that what is measured is the iteration and not a type's last digits.
include(joinpath(@__DIR__, "measureFast.jl"))
using Quadratics: _borderedSolve!, _borderedSystem, _compress, _solvedForm,
                  DirectSolve, Workspace

const ROUNDS = 20            # the most rounds, and restarts
const STEPS = parse(Int, get(ENV, "STEPS", "8"))    # the most of a restart

# The errors of z for q as given, b − Dz − Σ U C (Uᴴz + β), and the product
# Av, in BigFloat.
function wideErrors(q::Quadratic, z::Vector{BigFloat})::Vector{BigFloat}
    e = big.(q.b) .- big.(q.D.diag) .* z
    for (; U, C, β, support) in q.lowRank
        rows = rowsOf(q.layout.sizes, support)
        e[rows] .-= big.(U) * (big.(C) * (big.(U)' * z[rows] .+ big.(β)))
    end
    return e
end
function wideTimes(q::Quadratic, v::Vector{Float64})::Vector{BigFloat}
    w = big.(q.D.diag) .* big.(v)
    for (; U, C, support) in q.lowRank
        rows = rowsOf(q.layout.sizes, support)
        w[rows] .+= big.(U) * (big.(C) * (big.(U)' * big.(v[rows])))
    end
    return w
end

# The form's solve of q for right-hand sides without offsets, in two passes
# (`_borderedSolve!`, `again`): v ↦ A⁻¹v in the working precision, or
# nothing where its small system is singular.
function formSolve(q::Quadratic)
    solved = _solvedForm(q)
    method = DirectSolve()
    compressed = _compress(solved, method.coreTolerance)
    workspace = Workspace()
    system = _borderedSystem(compressed, 0.0,
                             method.smallDiagonal * compressed.dMax,
                             workspace)
    return function (v::Vector{Float64})
        X = zeros(length(v), 1)
        try
            _borderedSolve!(X, compressed, system, reshape(copy(v), :, 1),
                            false, workspace; again = true)
        catch err
            err isa SingularException || rethrow()
            return nothing
        end
        return all(isfinite, X) ? vec(X) : nothing
    end
end

# The correction d of at most `most` steps that leaves the least of
# r − A d, from the solves z_j = S v_j and the products A z_j, orthogonalized
# as they come: flexible GMRES. Stops where what is left is `drop` of r.
# Returns d and the steps taken (nothing where no solve came back).
function flexible(times, solve, r::Vector{Float64}; most = STEPS,
                  drop = 1e-3)::Tuple
    β = norm(r)
    V, Z = [r ./ β], Vector{Float64}[]
    H, y = zeros(most + 1, most), Float64[]
    for j in 1:most
        z = solve(V[j])
        z === nothing && break
        push!(Z, z)
        w = times(z)
        for i in 1:j
            H[i, j] = dot(V[i], w)
            w .-= H[i, j] .* V[i]
        end
        H[j+1, j] = norm(w)
        rhs = [β; zeros(j)]
        y = H[1:j+1, 1:j] \ rhs
        left = norm(rhs .- H[1:j+1, 1:j] * y)
        (left <= drop * β || H[j+1, j] <= eps() * β) && break
        push!(V, w ./ H[j+1, j])
    end
    isempty(Z) && return nothing, 0
    return sum(y[i] .* Z[i] for i in eachindex(y)), length(y)
end

# x refined from x₀: by rounds of one solve each (`steps` 1: z ← z + S e),
# or by restarts of the flexible GMRES. A round ends the refinement where
# its step is under ε/4 of z, and after `ROUNDS`. Returns x, the rounds,
# the solves (each with one wide product, and each round one more for its
# errors), and whether the last step was that small.
function refined(q::Quadratic, x₀::Vector{Float64}, solve;
                 steps::Int)::NamedTuple
    z = big.(x₀)
    times(v) = Float64.(wideTimes(q, v))
    rounds = solves = 0
    arrived = false
    while rounds < ROUNDS && !arrived
        r = Float64.(wideErrors(q, z))
        iszero(norm(r)) && (arrived = true; break)
        if steps == 1
            d, used = solve(r), 1
        else
            d, used = flexible(times, solve, r; most = steps)
        end
        d === nothing && break
        rounds += 1
        solves += used
        z .+= d
        arrived = norm(d) <= eps() * Float64(norm(z)) / 4
    end
    return (; x = Float64.(z), rounds, solves, arrived)
end

# One line for the quadratics `made` with their exact solutions: the errors
# of the form's solve alone, median and worst; of solve(q), with how many it
# refined; of the rounds and of the flexible GMRES from the form's solve,
# with those that did not arrive and the solves each took, median and most.
function levelsLine(name::String, made::Vector)::Nothing
    isempty(made) && return nothing
    plain = DirectSolve(; refinementSteps = 0)
    errors = fill(Inf, length(made), 4)
    refinedBy, missed = 0, [0, 0]
    solves = [Int[], Int[]]
    for (s, (q, x)) in enumerate(made)
        first_ = solve(q; method = plain)
        now = solve(q)
        refinedBy += haskey(now.details, :refinement)
        errors[s, 1:2] .= apart.((first_.x, now.x), Ref(x))
        all(isfinite, first_.x) || (missed .+= 1; continue)
        form = formSolve(q)
        for (way, steps) in enumerate((1, STEPS))
            out = refined(q, vec(first_.x), form; steps)
            errors[s, 2+way] = apart(out.x, x)
            out.arrived || (missed[way] += 1)
            push!(solves[way], out.solves)
        end
    end
    two(e) = (s = sort(e); @sprintf("%8.1e %8.1e", s[max(1, end ÷ 2)], s[end]))
    count(v) = isempty(v) ? "  -   -" :
               @sprintf("%3d %3d", sort(v)[max(1, end ÷ 2)], maximum(v))
    @printf("%-52s %4d | %s | %s %4d | %s %3d %s | %s %3d %s\n", name,
            length(made), two(errors[:, 1]), two(errors[:, 2]), refinedBy,
            two(errors[:, 3]), missed[1], count(solves[1]),
            two(errors[:, 4]), missed[2], count(solves[2]))
    flush(stdout)
    return nothing
end

programs(make, seeds)::Vector =
    [(q = make(Xoshiro(seed)); (q, exact(q))) for seed in seeds]

# The stress test's quadratics with a condition number under 10²⁵, by what
# the package's refinement did with each.
function stressLevels(seeds)::Nothing
    sets = Dict{Symbol, Vector}()
    for seed in seeds
        q = hard(Xoshiro(seed))
        x, κ = conditioned(q)
        κ < 1e25 || continue
        details = solve(q).details
        outcome = haskey(details, :refinement) ?
                  details.refinement.outcome : :none
        push!(get!(sets, outcome, []), (q, x))
    end
    for outcome in (:none, :settled, :extended, :unsettled)
        levelsLine("stress, the package's refinement: $outcome",
                   get(sets, outcome, []))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    many = something(SEEDS, 100)
    println("errors of x in ε, median and worst: the form's solve alone | ",
            "solve(q), and how many it refined | rounds of one solve, ",
            "those that did not arrive, and the solves, median and most | ",
            "the flexible GMRES, the same")
    line(name, make) = levelsLine(name, programs(make, 1:many))
    sets = ["stress", "lines", "skew", "families", "heavier"]
    for set in (isempty(ARGS) ? sets : ARGS)
        if set == "stress"
            stressLevels(1:something(SEEDS, 2000))
        elseif set == "lines"
            oneBlock(line)
            acrossBlocks(line)
        elseif set == "heavier"
            acrossBlocks(line; weights = (1e14, 1e15, 1e16))
        elseif set == "skew"
            for (n, r, share) in ((8, 3, 1), (64, 16, 2), (192, 48, 5))
                levelsLine("one of 1e15 in a family of 1e4, $n rows, $r",
                           programs(inside(1e4, 1e15; n, r),
                                    1:max(1, many ÷ share)))
            end
        elseif set == "families"
            for (F, n, share) in ((16, 32, 1), (50, 32, 1), (50, 128, 3))
                levelsLine("$F families on $n rows",
                           programs(grown(F; n), 1:max(1, many ÷ share)))
            end
        end
    end
end
