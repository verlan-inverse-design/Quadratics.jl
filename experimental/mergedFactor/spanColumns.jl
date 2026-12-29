# Solves of a caller's columns with a wall's span named, against exact
# solutions: the package's as a Lagrangian's slot returned it (kept in the
# file), the package's from `solve(q, G; wall)`, and the merged solve's.
# From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/spanColumns.jl [FILE]
#
# FILE (default results/spanColumns.jls: eight of the solves sampled in the
# set `own` at width 1e-5 where the two differ, and two where they agree):
# what dualSolves.jl keeps with MERGED_SAMPLES=FILE, each a quadratic (n,
# sizes, d, b, groups), the span (`wall`), the columns `G` and the slot's
# solution `package`, as plain arrays. Errors are ‖Ŷ − Y‖/(ε‖Y‖), the
# largest over a solve's columns, with Y = A⁻¹G in BigFloat for the columns
# as stored; `turn`: 1/‖Zᴴg‖ for the column g (of length one) nearest
# orthogonal to the span's basis Z; `sensitivity`: the largest
# ‖A⁻¹‖‖g‖/‖A⁻¹g‖ over the columns, what a change of a column in its last
# place can move its solution by, in ε.
#
# What it shows (README, "Inside dual solves"): the slot's solution takes
# the columns' measure along the span's vectors in the working precision
# (`_spanMeasure` in `_splitSolve!`, src/solve/wall.jl), which for a column
# nearly orthogonal to them is rounding that Θ⁻¹ multiplies.
include(joinpath(@__DIR__, "accuracy.jl"))
using Serialization

function spanColumns(file::String)::Nothing
    println("difference   span   least eigenvalue   turn      sensitivity   ",
            "slot's solution   solve(q, G; wall)   merged solve")
    for c in sort(deserialize(file); by = c -> -c.δ)
        lowRank = [g.hard ? Quadratics.Equalities(g.U, g.β; support = g.support) :
                   LowRank{Float64}(g.U, g.β, g.C; support = g.support)
                   for g in c.groups]
        q = Quadratic{Float64}(c.n; b = c.b, D = Diagonal(c.d),
                               blockSizes = c.sizes, lowRank)
        setprecision(BigFloat, BITS) do
            _, A = exactDense(q; bits = BITS)
            X = A \ big.(c.G)
            worst(Y) = maximum(errorIn(Y[:, j], X[:, j], Float64)
                               for j in axes(Y, 2))
            again = solve(q, c.G; wall = c.wall)
            mine = first(MF.solveAt(MF.pointOf(q; wall = c.wall), q, c.G))
            Z = c.wall === nothing ? zeros(c.n, 0) : Matrix(qr(c.wall).Q)
            turn = isempty(Z) ? 1.0 :
                   maximum(norm(g) / norm(Z' * g) for g in eachcol(c.G))
            least = eigvals(Symmetric(Float64.(A)))[1]
            sensitivity = maximum(norm(c.G[:, j]) / (abs(least) *
                                                     Float64(norm(X[:, j])))
                                  for j in axes(c.G, 2))
            @printf("%.1e      %2d     %9.2e       %.1e   %.1e    %12.3g      %12.3g     %10.3g\n",
                    c.δ, size(Z, 2), least, turn, sensitivity,
                    worst(c.package), worst(again.x), worst(mine))
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    spanColumns(isempty(ARGS) ? joinpath(@__DIR__, "results",
                                         "spanColumns.jls") : ARGS[1])
end
