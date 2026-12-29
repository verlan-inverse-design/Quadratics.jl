# The diagonal spread over decades (cases.jl's `grownCase` with `spread`):
# the proposal (two Gram matrices, small system in two words) with x formed
# in the working precision and in the wide type, beside solve(q), the
# notes' second pass and each program's sensitivity. From the repository's
# root:
#
#     julia --project=ENV experimental/columnFactor/spreadCheck.jl n F SPREAD FIRST LAST OUT
include(joinpath(@__DIR__, "cases.jl"))

function spreadRecord(q::Quadratic{Float64})::NamedTuple
    x = exact(q)
    d, b = q.D.diag, q.b
    form = reducedForm(q)
    ef = exactOnForm(form, d, b)
    σ = sensitivity(ef, d, b; samples = 3, rng = Xoshiro(1))
    W, f = wideCore(form, Double64)
    e(; o...) = errorOf(proposalSolve(form, d, b, W, f; o...).x, x)
    return (; σAll = σ, solve = errorOf(solve(q).x, x),
            second = errorOf(attempt(() -> secondPass(q)[1])[1], x),
            cholQR2 = e(factor = :cholQR2),
            cholQR2xWide = e(factor = :cholQR2, xWide = true),
            exactQR = e(factor = :exactQR))
end

if abspath(PROGRAM_FILE) == @__FILE__
    n, F, spread, first_, last_ = parse.(Int, ARGS[1:5])
    make = grownCase(F; n, spread)
    open(ARGS[6], "a") do io
        for seed in first_:last_
            q = make(Xoshiro(seed))
            record, why = attempt(() -> spreadRecord(q))
            record === nothing && (println(io, "# threw ", why); continue)
            position(io) == 0 &&
                println(io, join(["n", "F", "spread", "seed",
                                  string.(keys(record))...], '\t'))
            row = [n, F, spread, seed, values(record)...]
            println(io, join([v isa AbstractFloat ? @sprintf("%.4g", v) :
                              string(v) for v in row], '\t'))
            flush(io)
        end
    end
end
