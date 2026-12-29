# A diagonal spread over decades (D = 10^(−decades·rand), all positive)
# under the grown families: at what spread each rung of the factor fails
# (Cholesky QR's Gram matrix not positive definite) and what each costs in
# accuracy, without the small set (smallDiagonal = 1e-300: every entry is
# divided by) and with it (the default √ε). From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/dSpread.jl OUT
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnSolve
const CS = ColumnSolve

shown(v)::String = v isa AbstractFloat ? @sprintf("%.4g", v) : string(v)

function study(io::IO)::Nothing
    println(io, join(["n", "F", "decades", "seed", "cholQR2ok", "shiftedOk",
                      "offCholQR2", "offShifted", "offHouse", "offAuto",
                      "offAutoRung", "onAuto", "onAutoRung", "onSmallSet",
                      "onRounds", "onCount", "exact", "solve"], '\t'))
    for (n, F) in ((32, 8), (64, 16)), decades in (4, 8, 12, 16),
        seed in 1:5

        rng = Xoshiro(seed)
        g = only(grown(F; n)(rng).lowRank)
        d = 10.0 .^ (-decades .* rand(rng, n))
        q = Quadratic{Float64}(n; b = randn(rng, n), D = Diagonal(d),
                               lowRank = [g])
        ref, _ = attempt(() -> exactDense(q))
        ref === nothing && continue
        x, A = ref
        k = setprecision(() -> exactInertia(A)[1], BigFloat, 256)
        form = CS.stackedForm(q)
        p = sortperm(real.(diag(form.W)); rev = true)
        X = form.U′[:, p] ./ sqrt.(d)
        okC = CS.cholQR(X, 2) !== nothing
        okS = CS.cholQR(X, 2; shifted = true) !== nothing
        e(found) = found === nothing || found.x === nothing ? NaN :
                   errorIn(found.x, x, Float64)
        off = 1e-300
        r = Any[]
        for rung in (:cholQR2, :shiftedCholQR3, :householder)
            found, _ = attempt(() -> columnSolve(q; factor = rung,
                                                 count = false,
                                                 smallDiagonal = off))
            push!(r, found === nothing ? NaN :
                     (found.done.factor === rung ? e(found) : NaN))
        end
        auto, _ = attempt(() -> columnSolve(q; count = false,
                                            smallDiagonal = off))
        on, _ = attempt(() -> columnSolve(q))
        s, _ = attempt(() -> solve(q))
        println(io, join(shown.([n, F, decades, seed, okC, okS, r...,
                                 e(auto),
                                 auto === nothing ? "threw" :
                                 auto.done.factor,
                                 e(on),
                                 on === nothing ? "threw" : on.done.factor,
                                 on === nothing ? -1 : on.done.smallSet,
                                 on === nothing ? -1 : on.done.rounds,
                                 on === nothing ? "threw" :
                                 string(on.negativeCount), k,
                                 s === nothing ? NaN :
                                 errorIn(s.x, x, Float64)]), '\t'))
        flush(io)
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && open(study, ARGS[1], "w")
