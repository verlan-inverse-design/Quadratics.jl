# Is the orthonormal factor needed, or is it the core in two words? The
# reduced form handed to the package as a quadratic of its own: its unit
# columns U′, its core W formed in two words and rounded once, and its
# offsets W⁻¹f formed in two words and rounded once (so that the force
# stays factored), solved by the package's `solve` (its bordered small
# system on the Gram matrix of its compressed factors, with its refinement),
# without refinement, and with the notes' second pass; beside the
# proposal's two Gram matrices. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/formVariants.jl n F FIRST LAST OUT
#     julia --project=ENV experimental/columnFactor/formVariants.jl points OUT FILE...
include(joinpath(@__DIR__, "references.jl"))
using Serialization

# The reduced form of q (one group) as a quadratic: U′ with the core W and
# offsets β′ = W⁻¹f, each formed in two words and rounded once.
function formQuadratic(q::Quadratic{Float64})::Quadratic{Float64}
    form = reducedForm(q)
    W, f = wideCore(form, Double64)
    β′ = W \ f
    U = zeros(q.n, size(form.U′, 2))
    U[form.rows, :] .= form.U′
    core = Float64.((W .+ W') ./ 2)
    return Quadratic{Float64}(q.n; b = q.b, D = q.D,
                              lowRank = [LowRank{Float64}(U, Float64.(β′),
                                                          core)])
end

function formRecord(q::Quadratic{Float64})::NamedTuple
    x = exact(q)
    d, b = q.D.diag, q.b === nothing ? zeros(q.n) : q.b
    err(y) = y === nothing ? NaN : errorOf(y, x)
    fq = formQuadratic(q)
    onForm, _ = attempt(() -> solve(fq))
    onFormRaw, _ = attempt(() -> rawSolve(fq))
    onFormSecond, _ = attempt(() -> secondPass(fq)[1])
    exactOfForm, _ = attempt(() -> exact(fq))
    form = reducedForm(q)
    W, f = wideCore(form, Double64)
    chol2 = proposalSolve(form, d, b, W, f; factor = :cholQR2)
    return (; solve = err(solve(q).x),
            second = err(attempt(() -> secondPass(q)[1])[1]),
            onFormExact = exactOfForm === nothing ? NaN :
                          err(Float64.(exactOfForm)),
            onForm = onForm === nothing ? NaN : err(onForm.x),
            onFormRefined = onForm === nothing ? false :
                            haskey(onForm.details, :refinement),
            onFormRaw = err(onFormRaw), onFormSecond = err(onFormSecond),
            chol2 = err(chol2.x))
end

function writeRecord(io::IO, head::Vector, record::NamedTuple)::Nothing
    position(io) == 0 &&
        println(io, join([string.(first.(head))..., string.(keys(record))...],
                         '\t'))
    row = [last.(head)..., values(record)...]
    println(io, join([v isa AbstractFloat ? @sprintf("%.4g", v) : string(v)
                      for v in row], '\t'))
    flush(io)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    if ARGS[1] == "points"
        open(ARGS[2], "a") do io
            for file in ARGS[3:end], r in deserialize(file)
                length(r.groups) == 1 || continue
                lowRank = [LowRank{Float64}(g.U, g.β, g.C;
                                            support = g.support)
                           for g in r.groups]
                q = Quadratic{Float64}(r.n; b = r.b, D = Diagonal(r.d),
                                       blockSizes = r.sizes, lowRank)
                record, why = attempt(() -> formRecord(q))
                record === nothing && (println(io, "# threw ", why); continue)
                writeRecord(io, ["file" => basename(file), "w" => r.w,
                                 "seed" => r.seed, "step" => r.step,
                                 "negativeD" => count(<(0), r.d)], record)
            end
        end
    else
        n, F, first_, last_ = parse.(Int, ARGS[1:4])
        open(ARGS[5], "a") do io
            for seed in first_:last_
                q = grown(F; n)(Xoshiro(seed))
                writeRecord(io, ["n" => n, "F" => F, "seed" => seed],
                            formRecord(q))
            end
        end
    end
end
