# Shifted systems as the definite checks build them, on the dual solves'
# joint points: D − σ with σ inside the diagonal's range, so that D − σ has
# entries of both signs (σ the median of d), one entry within rounding of
# zero (σ = d_k(1 + 4ε)), and one exactly zero (σ = d_k). The solve by
# columnSolve.jl (A indefinite: its GMRES path), the package's solve, and
# the count: exact, the package's, and the K route of columnSolve's notes,
# i₋(A) = i₋(J) − i₋(K) + i₋(K⁻¹ + S) (in the wide type, counted by the
# package's `_countWithin` without a formation bound: a diagnostic, not a
# certificate). From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/shiftedPoints.jl OUT FILE...
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnSolve
using Serialization

# The K route's count, from columnSolve's own pieces.
function kRouteCount(q::Quadratic{Float64})::Union{Nothing, Int}
    d = q.D.diag
    form = ColumnSolve.stackedForm(q)
    p = sortperm(real.(diag(form.W)); rev = true)
    X = form.U′[:, p] ./ sqrt.(abs.(d))
    Q, T̂, _ = ColumnSolve.factorOf(X)
    size(T̂, 1) == size(T̂, 2) || return nothing
    J = sign.(d)
    TW = ColumnSolve.wideType(Float64)
    K = TW.(Q' * (J .* Q))
    S = ColumnSolve.congruence(T̂, form.W[p, p])
    F = lu(K; check = false)
    issuccess(F) || return nothing
    H = inv(K) .+ S
    H = (H .+ H') ./ 2
    kK = Quadratics._countWithin(Matrix(K), nothing)
    kH = Quadratics._countWithin(Matrix(H), nothing)
    return count(<(0), d) - kK.value + kH.value
end

if abspath(PROGRAM_FILE) == @__FILE__
    open(ARGS[1], "w") do io
        println(io, join(["file", "index", "shift", "negativeD", "status",
                          "err", "factor", "small", "steps", "solveErr",
                          "exact", "package", "kRoute"], '\t'))
        for file in ARGS[2:end], (i, r) in enumerate(deserialize(file))
            i % 4 == 1 || continue
            length(r.groups) == 1 || continue
            g = only(r.groups)
            d = r.d
            k = argmin(abs.(d .- sum(d) / length(d)))
            for (name, σ) in (("median", sort(d)[cld(length(d), 2)] *
                                         (1 + 1e-3)),
                              ("nearEntry", d[k] * (1 + 4 * eps())),
                              ("onEntry", d[k]))
                dσ = d .- σ
                q = Quadratic{Float64}(r.n; b = r.b, D = Diagonal(dσ),
                                       blockSizes = r.sizes,
                                       lowRank = [LowRank{Float64}(g.U, g.β,
                                                                   g.C;
                                                                   support = g.support)])
                ref, why = attempt(() -> exactDense(q))
                ref === nothing && continue
                x, A = ref
                exactK = setprecision(() -> exactInertia(A)[1], BigFloat,
                                      256)
                found, _ = attempt(() -> columnSolve(q))
                s, _ = attempt(() -> solve(q))
                kr, _ = attempt(() -> kRouteCount(q))
                e(y) = y === nothing ? NaN : errorIn(y, x, Float64)
                println(io, join(string.([basename(file), i, name,
                                          count(<(0), dσ),
                                          found === nothing ? "threw" :
                                          found.status,
                                          @sprintf("%.4g", found === nothing ?
                                                   NaN : e(found.x)),
                                          found === nothing ? "-" :
                                          found.done.factor,
                                          found === nothing ? "-" :
                                          found.done.small,
                                          found === nothing ? 0 :
                                          found.done.steps,
                                          @sprintf("%.4g", s === nothing ?
                                                   NaN : e(s.x)),
                                          exactK,
                                          s === nothing ? "threw" :
                                          string(s.negativeCount),
                                          string(kr)]), '\t'))
                flush(io)
            end
        end
    end
end
