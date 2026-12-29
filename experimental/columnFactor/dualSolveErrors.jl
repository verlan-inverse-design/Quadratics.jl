# The errors on the quadratics that dualSolves.jl sampled (in the guard's
# open range, the diagonal's spread between √ε and 1e-4, or where the factor
# moved x by more than 1e-12): the factor's, the package's solve(q), and the
# dual solve's own x at that point (the package's, before any substitution),
# each against the exact solution (BigFloat, cases.jl's exactDense), in ε of
# Float64; for the samples of column solves (A z = w, a column w of the
# Hessian's or Newton's), the factor's z and the package's against A⁻¹w.
# `rounded`: the error of the exact solution rounded to the quadratic's
# type, the least any answer in that type can have (far below 1 where the
# exact solution is representable). `estimate`: the factor's rounds' own
# estimate of its error (columnSolveWith's last value), in ε. From the
# repository's root:
#
#     julia --project=ENV experimental/columnFactor/dualSolveErrors.jl \
#         OUT SAMPLE...
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: columnFactorOf, columnSolve, columnSolveWith
using Serialization

function sampleErrors(io::IO, files)::Nothing
    println(io, join(["file", "label", "n", "spread", "factor", "path",
                      "rounds", "status", "solve", "dualX", "rounded",
                      "estimate"], '\t'))
    for file in files, r in deserialize(file)
        q = r.q
        # exactDense takes every group as soft (U C Uᴴ): no reference for
        # equality groups (the lifted programs; the dual solve's factor
        # declines their slots, :equalities).
        any(g -> g.hard, q.lowRank) &&
            (println(io, basename(file), "\t", r.label,
                     "\tno reference: equality groups"); continue)
        ref, why = attempt(() -> exactDense(q))
        ref === nothing && (println(io, basename(file), "\t", r.label,
                                    "\tno reference: ", why); continue)
        x, A = ref
        d = Array(q.D.diag)
        fac = columnFactorOf(q)
        column = hasproperty(r, :w)
        if column
            x = setprecision(() -> A \ big.(r.w), BigFloat, 256)
            z, path, _, rounds, left = columnSolveWith(fac, q, r.w)
            found = (; x = z, status = :column,
                     done = (; small = path, rounds))
            s = nothing
            estimate = left / eps(Float64)
        else
            found, _ = attempt(() -> columnSolve(q; count = false))
            s, _ = attempt(() -> solve(q))
            estimate = fac.declined === nothing ?
                       last(columnSolveWith(fac, q)) / eps(Float64) : NaN
        end
        e(y) = y === nothing ? NaN : errorIn(y, x, Float64)
        println(io, join(Any[basename(file), r.label, q.n,
                             @sprintf("%.3g", minimum(abs, d) /
                                              maximum(abs, d)),
                             @sprintf("%.4g", found === nothing ? NaN :
                                              e(found.x)),
                             found === nothing ? "threw" : found.done.small,
                             found === nothing ? -1 : found.done.rounds,
                             found === nothing ? "threw" : found.status,
                             @sprintf("%.4g", s === nothing ? NaN : e(s.x)),
                             @sprintf("%.4g", e(r.x)),
                             @sprintf("%.4g", e(eltype(q).(x))),
                             @sprintf("%.3g", estimate)], '\t'))
        flush(io)
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) &&
    open(io -> sampleErrors(io, ARGS[2:end]), ARGS[1], "w")
