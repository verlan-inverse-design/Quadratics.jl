# The anatomy of sampled quadratics (dualSolves.jl's samples) where the
# factor and the package disagree: the shape (rows, groups, stacked columns,
# the factor taken), the guard's measures, the conditions of X = |D|^(-1/2)U′,
# of the small system I + S and of A, and the error of the factor's x before
# its rounds and after each of four rounds taken without the contraction
# test, beside the package's. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/dualSolveCase.jl \
#         REGEX SAMPLE...
#
# (REGEX selects samples by label.)
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnFactorOf, columnSolve, formSolve, packageErrors
using Printf, Serialization

conditionOf(A::AbstractMatrix)::Float64 =
    (σ = svdvals(Float64.(A)); σ[1] / σ[end])

function anatomy(io::IO, label::String, q::Quadratic{T},
                 dualX::AbstractVector)::Nothing where {T}
    x, A = exactDense(q)
    e(y)::Float64 = errorIn(y, x, Float64)
    fac = columnFactorOf(q)
    println(io, "== ", label)
    fac.declined === nothing ||
        (println(io, "  declined: ", fac.declined); return nothing)
    d = Array(q.D.diag)
    b = q.b === nothing ? zero(d) : Array(q.b)
    S = fac.T̂ * T.(fac.W) * fac.T̂'
    println(io, "  rows ", q.n, ", groups ", length(q.lowRank),
            ", stacked columns ", size(fac.U′, 2), ", factor ", fac.taken,
            ", negative ", fac.negative)
    @printf(io, "  spread %.3g, cancellation max|b/d|/‖x‖∞ %.3g\n",
            minimum(abs, d) / maximum(abs, d),
            maximum(abs.(b ./ d)) / Float64(maximum(abs, x)))
    @printf(io, "  cond: X %.3g, I + S %.3g (‖S‖ %.3g), A %.3g\n",
            conditionOf(fac.X), conditionOf(I + (S .+ S') ./ 2),
            opnorm(Float64.(S)), conditionOf(A))
    y, path, steps = formSolve(fac.d̃, b, fac.U′, fac.W, fac.f, fac.Q, fac.T̂,
                               fac.J, fac.K)
    @printf(io, "  small system: %s in %d steps; x before rounds %.4g ε\n",
            path, steps, e(y))
    zeroForce = zero(fac.f)
    previous = Inf
    for round in 1:4
        δ = first(formSolve(fac.d̃, packageErrors(q, y), fac.U′, fac.W,
                            zeroForce, fac.Q, fac.T̂, fac.J, fac.K))
        ν = norm(δ) / norm(y)
        y = y .+ δ
        Printf.format(io, Printf.Format("  round %d: correction %.3g of x " *
                                        "(%.3g of the last), error after " *
                                        "%.4g ε\n"),
                      round, ν, ν / previous, e(y))
        previous = ν
    end
    found = columnSolve(q; count = false)
    s = solve(q)
    Printf.format(io, Printf.Format("  columnSolve %.4g ε (%s, %d rounds " *
                                    "kept); package solve(q) %.4g ε; the " *
                                    "dual solve's x %.4g ε; x rounded " *
                                    "%.4g ε\n"),
                  e(found.x), found.done.small, found.done.rounds, e(s.x),
                  e(dualX), e(T.(x)))
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    pattern = Regex(ARGS[1])
    for file in ARGS[2:end], r in deserialize(file)
        occursin(pattern, r.label) || continue
        any(g -> g.hard, r.q.lowRank) && continue
        anatomy(stdout, r.label, r.q, r.x)
        flush(stdout)
    end
end
