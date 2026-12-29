# The factor made at the point against one held (the note's claim f): the
# proposal's small system in the wide type after two Gram matrices at the
# point (`cholQR2`), after the columns' own factor held and one Gram matrix
# at the point (`held1`), and with a second one there (`held2`); with the
# diagonal in [1, 2] and spread over four decades. From the repository's
# root:
#
#     julia --project=ENV experimental/columnFactor/heldFactor.jl n F SPREAD FIRST LAST OUT
include(joinpath(@__DIR__, "cases.jl"))

function heldRecord(q::Quadratic{Float64})::NamedTuple
    x = exact(q)
    d, b = q.D.diag, q.b
    form = reducedForm(q)
    W, f = wideCore(form, Double64)
    e(; o...) = errorOf(proposalSolve(form, d, b, W, f; o...).x, x)
    B = form.U′ ./ sqrt.(d)
    QE = something(ColumnFactor.cholQR(form.U′), (nothing, nothing))[1]
    κG = QE === nothing ? NaN : cond(Hermitian((QE ./ sqrt.(d))' *
                                               (QE ./ sqrt.(d))))
    return (; solve = errorOf(solve(q).x, x), cholQR2 = e(factor = :cholQR2),
            held1 = e(factor = :held1), held2 = e(factor = :held2),
            house = e(factor = :householder), κG)
end

if abspath(PROGRAM_FILE) == @__FILE__
    n, F, spread, first_, last_ = parse.(Int, ARGS[1:5])
    make = grownCase(F; n, spread)
    open(ARGS[6], "a") do io
        for seed in first_:last_
            q = make(Xoshiro(seed))
            record, why = attempt(() -> heldRecord(q))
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
