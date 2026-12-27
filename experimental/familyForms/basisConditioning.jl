# What the skew of a group's basis costs the package's solve (developer notes
# §6, "What the basis's skew costs"): one direction of a heavy weight inside
# a lighter family, measure.jl's two lines that stay at tens to hundreds of
# ε, by the weights, by the family's size, and with a second pass of the
# bordered solve in the working precision. From the repository's root:
#
#     julia --project=. --threads=4 \
#         experimental/familyForms/basisConditioning.jl SET...
#
# with the sets
#
# - `weights` (the default with `sizes`): 8 rows and three directions, the
#   family's weight from 1 to 10¹⁵ beside a direction of 10¹⁵, and the
#   direction's from 10⁶ to 10³⁰ beside a family of 10⁴;
# - `sizes`: the family of 10⁴ and the direction of 10¹⁵ from 8 rows and 3
#   directions to 128 and 24 (`large` adds 192 and 48, 384 and 96, whose
#   exact solutions take minutes): the errors of `solve(q)` and of the
#   second pass, and the condition number of what the small system stands
#   on.
#
# `SEEDS` in the environment: the programs of a line (300, fewer for the
# large ones). Each error is against the exact solution of the quadratic as
# stored, in BigFloat, in units of ε‖x‖.
include(joinpath(@__DIR__, "measure.jl"))
using Quadratics: _borderedSystem, _compress, _factorTimes!,
                  _fromSmallSolution!, _lessRemainder, _linearColumn,
                  _smallSolution!, _solvedForm, _weightedGram, DirectSolve,
                  Workspace

const SEEDS = parse(Int, get(ENV, "SEEDS", "300"))

# The single direction V a of weight `one` inside the family of weight w on
# the columns V, n rows and r directions (measure.jl's line).
inside(w, one; n = 8, r = 3) = rng -> begin
    V = directions(rng, n, r)
    quadratic(rng, [n], [heavy(rng, V, w),
                         single(rng, V * randn(rng, r), one)])
end

# The solution of q by the bordered solve with a second pass in the working
# precision, from the package's own pieces: the first pass is solve(q)'s
# (`_smallSolution!`, `_fromSmallSolution!`); the second takes its forces η
# off the right-hand side over the rows, W = b − U₊η, and solves the small
# system again for what is left of them, with Λ⁻¹η beside the offsets
# (`_borderedSolve!`'s `again`, which has no offsets). With it the
# condition number of the Gram matrix of the factors' columns under D⁻¹,
# each at unit length: what the small system stands on.
function secondPass(q::Quadratic)::Tuple{Vector, Float64}
    solved = _solvedForm(q)
    method = DirectSolve()
    compressed = _compress(solved, method.coreTolerance)
    workspace = Workspace()
    system = _borderedSystem(compressed, 0.0,
                             method.smallDiagonal * compressed.dMax,
                             workspace)
    rhs = _lessRemainder(Matrix(_linearColumn(solved)), compressed, true,
                         workspace)
    X = similar(rhs)
    first_ = _smallSolution!(X, compressed, system, rhs, true, workspace)
    p = length(compressed.Λhost)
    η = only(first_)[end-p+1:end, :]
    W = similar(rhs)
    W .= rhs .- _factorTimes!(W, compressed, η)
    β = zeros(eltype(η), p, 1)
    for group in compressed.groups
        β[group.columns, 1] .= group.β
    end
    second = _smallSolution!(X, compressed, system, W,
                             β .- η ./ compressed.Λhost, workspace)
    x = vec(copy(_fromSmallSolution!(X, compressed, system, second...,
                                     workspace)))
    G = _weightedGram(compressed, [group.U ./ compressed.d
                                   for group in compressed.groups])
    lengths = sqrt.(abs.(diag(G)))
    scaled = Hermitian((G .+ G') ./ 2 ./ lengths ./ lengths')
    return x, cond(scaled)
end

middle(v)::Float64 = sort(v)[max(1, end ÷ 2)]
# The correlation of the logarithms of two lists (errors under 0.1 as 0.1).
function correlated(a::Vector, b::Vector)::Float64
    x, y = log.(max.(a, 0.1)), log.(b)
    x, y = x .- sum(x) / length(x), y .- sum(y) / length(y)
    return dot(x, y) / (norm(x) * norm(y))
end
shown(e)::String = (s = sort(e);
                    @sprintf("%6.2f %7.1f %8.1f", s[max(1, end ÷ 2)],
                             s[ceil(Int, 0.99 * end)], s[end]))

# One line: the errors of solve(q) and of the second pass, the median, the
# 99th of 100 and the worst; how many solve(q) refined; the condition
# numbers, median and largest, and how the errors follow them.
function line(name::String, make; seeds = 1:SEEDS)::Nothing
    errors, conditions = zeros(length(seeds), 2), zeros(length(seeds))
    refined = 0
    for (s, seed) in enumerate(seeds)
        q = make(Xoshiro(seed))
        x, now = exact(q), solve(q)
        refined += haskey(now.details, :refinement)
        second, conditions[s] = secondPass(q)
        errors[s, :] .= apart.((now.x, second), Ref(x))
    end
    @printf("%-34s %s | %s | %3d | %7.0f %8.0f | %5.2f\n", name,
            shown(errors[:, 1]), shown(errors[:, 2]), refined,
            middle(conditions), maximum(conditions),
            correlated(errors[:, 1], conditions))
    flush(stdout)
    return nothing
end

function weights()::Nothing
    println("8 rows, three directions; the family's weight beside a ",
            "direction of 1e15")
    for w in (1.0, 1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14, 1e15)
        line(@sprintf("family %.0e, one of 1e15", w), inside(w, 1e15))
    end
    println("the direction's weight beside a family of 1e4")
    for one in (1e6, 1e8, 1e10, 1e12, 1e20, 1e30)
        line(@sprintf("family 1e4, one of %.0e", one), inside(1e4, one))
    end
    return nothing
end

function sizes(large::Bool)::Nothing
    println("a family of 1e4 and a direction of 1e15, by rows and ",
            "directions")
    grid = [(8, 3, SEEDS), (32, 8, SEEDS), (64, 16, SEEDS ÷ 2),
            (128, 24, SEEDS ÷ 3)]
    large && append!(grid, [(192, 48, SEEDS ÷ 5), (384, 96, SEEDS ÷ 12)])
    for (n, r, programs) in grid
        line("$n rows, $r directions", inside(1e4, 1e15; n, r);
             seeds = 1:max(programs, 1))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("errors of x in ε, median, 99th of 100 and worst: solve(q) | ",
            "with a second pass | refined by solve(q) | the condition ",
            "number of the factors' Gram matrix, median and largest | the ",
            "correlation of the logarithms of solve(q)'s errors and it")
    all_ = isempty(ARGS) || ARGS == ["large"]
    (all_ || "weights" in ARGS) && weights()
    (all_ || "sizes" in ARGS) && sizes("large" in ARGS)
end
