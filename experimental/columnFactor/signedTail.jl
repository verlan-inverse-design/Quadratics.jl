# Cores of both signs (cases.jl, `signed`): the proposal's tail against each
# program's sensitivity, and GMRES in the wide type with the working
# precision's factorization as its preconditioner, where the refinement by
# products diverges (A indefinite). From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/signedTail.jl CASE n F FIRST LAST OUT
include(joinpath(@__DIR__, "cases.jl"))

function tail(case::String, n::Int, F::Int, seeds, out::String)::Nothing
    make = makeCase(case, F, n)
    open(out, "a") do io
        println(io, join(["case", "n", "F", "seed", "negatives", "σAll",
                          "solve", "second", "chol2", "chol2Refined",
                          "refinedIt", "gmres", "gmresIt", "houseGmres",
                          "houseGmresIt"], '\t'))
        for seed in seeds
            q = make(Xoshiro(seed))
            x, A = exactDense(q)
            d, b = q.D.diag, q.b
            form = reducedForm(q)
            ef = exactOnForm(form, d, b)
            σ = sensitivity(ef, d, b; samples = 3, rng = Xoshiro(1))
            W, f = wideCore(form, Double64)
            run(; o...) = proposalSolve(form, d, b, W, f; o...)
            c2 = run(; factor = :cholQR2)
            cr = run(; factor = :cholQR2, small = :refined, formed = false)
            cg = run(; factor = :cholQR2, small = :gmres, rounds = 60)
            hg = run(; factor = :householder, small = :gmres, rounds = 60)
            negatives = setprecision(() -> exactInertia(A)[1], BigFloat, 256)
            e(y) = errorOf(y, x)
            row = [case, n, F, seed, negatives, σ,
                   e(solve(q).x), e(attempt(() -> secondPass(q)[1])[1]),
                   e(c2.x), e(cr.x), cr.iterations, e(cg.x), cg.iterations,
                   e(hg.x), hg.iterations]
            println(io, join([v isa AbstractFloat ? @sprintf("%.4g", v) :
                              string(v) for v in row], '\t'))
            flush(io)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    n, F, first_, last_ = parse.(Int, ARGS[2:5])
    tail(ARGS[1], n, F, first_:last_, ARGS[6])
end
