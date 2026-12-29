# Groups on several blocks (the dual-solve points `own`: a form on each
# block and their sum, three groups): each group on its own basis, stacked
# on all rows, solved by the proposal (Householder; two Gram matrices fail
# on the stacked columns, which depend on each other across groups), alone
# and inside rounds of refinement whose errors are those of the quadratic
# as given, in Double64 (`_refineCancelled!`'s level, as the package refines
# what depends across groups). From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/acrossGroups.jl OUT FILE...
include(joinpath(@__DIR__, "references.jl"))
using Serialization

# The errors b − Dx − Σ U C (Uᴴx + β) of q at x, in Double64 (the parts
# as stored, exactly converted), rounded once.
function wideErrors(q::Quadratic{Float64}, x::Vector{Float64}
                    )::Vector{Float64}
    X = Double64
    e = X.(q.b) .- X.(q.D.diag) .* X.(x)
    for g in q.lowRank
        rows = rowsOf(q.layout.sizes, g.support)
        U = X.(g.U)
        e[rows] .-= U * (X.(g.C) * (U' * X.(x[rows]) .+ X.(g.β)))
    end
    return Float64.(e)
end

function acrossRecord(q::Quadratic{Float64})::NamedTuple
    x = exact(q)
    d, b = q.D.diag, q.b
    form = stackedForm(q)
    W, f = wideCore(form, Double64)
    solveWith(rhs, force) = proposalSolve(form, d, rhs, W, force;
                                          factor = :householder).x
    y = solveWith(b, f)
    errors = [errorOf(y, x)]
    for _ in 1:4
        δ = solveWith(wideErrors(q, y), zero(f))
        y = y .+ δ
        push!(errors, errorOf(y, x))
    end
    now = solve(q)
    return (; solve = errorOf(now.x, x),
            refined = haskey(now.details, :refinement),
            house = errors[1], round1 = errors[2], round2 = errors[3],
            round3 = errors[4], round4 = errors[5])
end

if abspath(PROGRAM_FILE) == @__FILE__
    open(ARGS[1], "a") do io
        for file in ARGS[2:end], r in deserialize(file)
            lowRank = [LowRank{Float64}(g.U, g.β, g.C; support = g.support)
                       for g in r.groups]
            q = Quadratic{Float64}(r.n; b = r.b, D = Diagonal(r.d),
                                   blockSizes = r.sizes, lowRank)
            record, why = attempt(() -> acrossRecord(q))
            record === nothing && (println(io, "# threw ", why); continue)
            if position(io) == 0
                println(io, join(["file", "n", "w", "seed", "step",
                                  string.(keys(record))...], '\t'))
            end
            row = [basename(file), r.n, r.w, r.seed, r.step, values(record)...]
            println(io, join([v isa AbstractFloat ? @sprintf("%.4g", v) :
                              string(v) for v in row], '\t'))
            flush(io)
        end
    end
end
