# The large cases' exact reference (cases.jl's exactWoodbury) against the
# dense one (exactDense) on programs of grown(F; n) where both run. From the
# repository's root:
#
#     julia --project=ENV experimental/columnFactor/woodburyCheck.jl
include(joinpath(@__DIR__, "cases.jl"))

if abspath(PROGRAM_FILE) == @__FILE__
    for (n, F) in ((32, 32), (128, 32), (128, 50), (300, 60)), seed in 1:3
        q = grown(F; n)(Xoshiro(seed))
        xd, _ = exactDense(q)
        xw = exactWoodbury(q)
        gap = setprecision(() -> Float64(norm(xd .- xw) / norm(xd)),
                           BigFloat, 256)
        @printf("%4d rows, %3d families, seed %d: ", n, F, seed)
        @printf("‖x_dense − x_Woodbury‖/‖x‖ = %.2e\n", gap)
    end
end
