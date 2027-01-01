# What each stage of a merged solve's rounds buys (README.md of this
# folder): the error of the solution against a BigFloat reference after the
# point's first solve, after one correction by the errors in factored form,
# and after one more by those of the quadratic as stored, beside what the
# solve itself can read at each stage without a reference.
#
#     julia --project=ENV --threads=2 experimental/mergedScaling/stages.jl OUT
#
# from the repository's root, ENV an environment with the package by this
# tree's path and the tests' dependencies. The quadratics are the
# batteries' own (test/test_mergedSolve.jl's programs, read from that file
# without its testsets), without couplings, those that a factored point
# takes; each with its own right-hand side and three columns. A line a
# right-hand side in OUT/stages.txt, and the summary at the end of it and
# on the output.
#
# The columns of a line, in roundings of the solution's length (ε of the
# working precision times ‖x‖) where they are errors or corrections:
#   e0, e1, e2   the error after the first solve, after the correction by
#                the factored errors, and after the one by the stored
#                errors (rounded once, as a solve returns it);
#   c1, v1, c2   the size of the first correction, of the factored errors'
#                next one (what a solve forms to see the round contract),
#                and of the stored errors' correction;
#   cancels      what the sum that forms the first solution cancels;
#   soft         the norm of (I + Ŝ)⁻¹, what the small system amplifies;
#   left, tied, raised   the point's own (`details.merged`).
using Printf

let preamble = read(joinpath(pwd(), "test", "runtests.jl"), String)
    include_string(Main, first(split(preamble, "include(\"helpers.jl\")")))
end
include(joinpath(pwd(), "test", "helpers.jl"))
include(ex -> occursin("@testset", string(ex)) ? nothing : ex,
        joinpath(pwd(), "test", "test_mergedSolve.jl"))
BLAS.set_num_threads(4)
const Quad = Quadratics

const OUT = ARGS[1]
const ROWS = NamedTuple[]

# The stages of one right-hand side (w: a column, or nothing for the
# quadratic's own) at a factored point, as `_pointSolve` and `_pointRounds`
# take them, each kept.
function stages(name::String, setup, ref, w, ::Type{T})::Nothing where {T}
    TW = extendedType(T)
    point, q = setup.point, setup.quadratic
    own = w === nothing
    given = own ? Quad._ownSide(q) : Array{T}(w)
    exact = own ? onS(ref) : vec(fieldsOnS(ref, reshape(w, :, 1)))
    long = norm(exact)
    (isfinite(long) && long > 0) || return nothing
    arrays = Quad._roundArrays(Quad.Workspace(), given, TW)
    through(errors)::Vector{T} = Quad._applyPoint(point, errors..., arrays)
    x₀ = Quad._applyPoint(point, given, own ? point.f : nothing,
                          own ? point.setup.φ : nothing, arrays)
    inRoundings(v)::Float64 = Float64(norm(big.(v)) / long) / ε(T)
    reach = maximum(abs, given ./ point.d̂)
    δ₁ = through(Quad._factoredErrors(point, given, x₀, own, arrays))
    x₁ = x₀ .+ δ₁
    next = through(Quad._factoredErrors(point, given, x₁, own, arrays))
    held = Quad._factorEqualities(point.setup)
    back = Quad._ontoSet(held, TW.(x₁), own, arrays.column)
    ρ₀, force, errors, _ =
        Quad._storedErrors(point, q, given, back, own, held, arrays)
    δ₂ = T.((back .- TW.(x₁)) .+ through((ρ₀, force, errors)))
    x₂ = T.(TW.(x₁) .+ δ₂)
    soft = last(Quad._heldAgainst(point.small))
    push!(ROWS, (; name, T,
                 e0 = mergedError(x₀, exact, T),
                 e1 = mergedError(x₁, exact, T),
                 e2 = mergedError(x₂, exact, T),
                 c1 = inRoundings(δ₁), v1 = inRoundings(next),
                 c2 = inRoundings(δ₂),
                 cancels = Float64(reach / maximum(abs, x₀)),
                 soft = isempty(soft) ? 1.0 : Float64(opnorm(soft, 1)),
                 left = Float64(point.done.left),
                 tied = Float64(point.done.tied),
                 raised = point.done.raised))
    return nothing
end

# The right-hand sides of one quadratic: its own and three columns. Only
# what a factored point takes without couplings.
function rightSides(name::String, q, ::Type{T})::Nothing where {T}
    method = DirectSolve(T; merged = true, statusCounts = false)
    setup = try
        Quad._mergedSetup(method, q)
    catch
        return nothing
    end
    (setup isa Quad._MergedSetup && setup.point isa Quad._FactoredPoint &&
     setup.point.pointwise === nothing) || return nothing
    ref = heldReference(q)
    isfinite(ref.condition) || return nothing
    W = rnd(Xoshiro(77), T, q.n, 3)
    stages(name, setup, ref, nothing, T)
    for j in axes(W, 2)
        stages(name * " w$j", setup, ref, W[:, j], T)
    end
    return nothing
end

for T in (Float64, ComplexF64)
    for seed in 1:40, n in (12, 40)
        rng = Xoshiro(seed)
        options = ((;), (; decades = 0), (; equalities = 2),
                   (; negative = 1), (; nonpositive = [3, n - 1]),
                   (; dependent = 1), (; families = 1, width = 1),
                   (; decades = 0, stiffness = 1e12, equalities = 1),
                   (; decades = 12), (; stiffness = 1e14))[mod1(seed, 10)]
        rightSides("program $T n=$n seed=$seed",
                  mergedProgram(rng, T, n; options...), T)
    end
    for seed in (HELD_SEEDS..., UNREFINED_SEEDS..., 401:520...)
        rightSides("held $T seed=$seed", heldDraw(Xoshiro(seed), T), T)
    end
    for (name, q) in (
            ("tied", tiedProgram(Xoshiro(6), T)),
            ("tied entry", tiedProgram(Xoshiro(6), T; entry = 1e-6)),
            ("tied stiff", tiedProgram(Xoshiro(6), T; stiff = 1e6,
                                       offsets = true)),
            ("pinned", pinnedProgram(Xoshiro(2), T)),
            ("pinned lever", pinnedProgram(Xoshiro(2), T; η = 1e-3)),
            ("folded", foldedStiffProgram(Xoshiro(3), T, 30)),
            ("unguarded", unguardedProgram(T)))
        rightSides("$name $T", q, T)
    end
    # Near a wall: the least eigenvalue on the equalities' directions set.
    for least in (1e-4, 1e-8, 1e-11), seed in 1:6
        rightSides("wall $T least=$least seed=$seed",
                  mergedProgramAt(Xoshiro(seed), T, 24, least;
                                  equalities = isodd(seed) ? 0 : 1), T)
    end
end

# The summary: how the errors are spread at each stage, and for a few rules
# that read only what the solve has, how many right-hand sides each would
# leave without the next stage and the largest error among those.
function summary(io::IO)::Nothing
    spread(v)::String = isempty(v) ? "none" : @sprintf(
        "median %.2g, 90 %% %.2g, 99 %% %.2g, largest %.3g",
        sort(v)[cld(end, 2)], sort(v)[cld(9 * end, 10)],
        sort(v)[cld(99 * end, 100)], maximum(v))
    println(io, length(ROWS), " right-hand sides")
    for key in (:e0, :e1, :e2, :c1, :v1, :c2)
        println(io, "  ", key, ": ",
                spread([getproperty(r, key) for r in ROWS]))
    end
    function rule(title::String, keep::Function, error::Symbol)::Nothing
        kept = filter(keep, ROWS)
        @printf(io, "  %-58s %5d of %d, largest %s %.3g\n", title,
                length(kept), length(ROWS), error,
                maximum(r -> getproperty(r, error), kept; init = 0.0))
        return nothing
    end
    println(io, "without any round (e0), where:")
    for bound in (2.0, 16.0, 256.0)
        rule("the sum cancels by at most $bound", r -> r.cancels <= bound, :e0)
        rule("  and no row raised, soft at most $bound",
             r -> r.cancels <= bound && r.raised == 0 && r.soft <= bound,
             :e0)
    end
    println(io, "after the factored round alone (e1), where:")
    for bound in (4.0, 64.0, 1024.0)
        rule("its correction is at most $bound roundings",
             r -> r.c1 <= bound, :e1)
        rule("  and soft at most 2^10", r -> r.c1 <= bound && r.soft <= 1024,
             :e1)
    end
    println(io, "the round's check by the stored errors in place of ",
            "the factored (c2 against v1), where the factored says kept:")
    rule("both at most half the correction",
         r -> r.v1 <= r.c1 / 2 && r.c2 <= r.c1 / 2, :e2)
    rule("the stored one above half the correction",
         r -> r.v1 <= r.c1 / 2 && r.c2 > r.c1 / 2, :e2)
    return nothing
end

mkpath(OUT)
open(joinpath(OUT, "stages.txt"), "w") do io
    for r in ROWS
        @printf(io, "%-44s e %9.3g %9.3g %9.3g  c %9.3g %9.3g %9.3g",
                r.name, r.e0, r.e1, r.e2, r.c1, r.v1, r.c2)
        @printf(io, "  cancels %8.3g soft %8.3g left %6.3g tied %6.3g",
                r.cancels, r.soft, r.left, r.tied)
        println(io, " raised ", r.raised)
    end
    summary(io)
end
summary(stdout)
