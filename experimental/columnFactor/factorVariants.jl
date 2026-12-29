# Why Householder's reflections leave about twice what two Gram matrices
# leave (lines.jl): the same small system in the wide type after each
# factor, with the measurements g taken from the columns (U′ᴴD⁻¹b) or from
# the factor (T̂ᴴQᴴD^(-1/2)b), and after an exact QR rounded once. From the
# repository's root:
#
#     julia --project=ENV experimental/columnFactor/factorVariants.jl n F FIRST LAST OUT
include(joinpath(@__DIR__, "references.jl"))

function variants(n::Int, F::Int, seeds, out::String)::Nothing
    open(out, "a") do io
        println(io, join(["n", "F", "seed", "house", "houseG", "chol2",
                          "chol2G", "exactQR", "exactQRG", "orthHouse",
                          "orthChol2", "consistHouse", "consistChol2"], '\t'))
        for seed in seeds
            q = grown(F; n)(Xoshiro(seed))
            x = exact(q)
            d, b = q.D.diag, q.b
            form = reducedForm(q)
            W, f = wideCore(form, Double64)
            e(; o...) = errorOf(proposalSolve(form, d, b, W, f; o...).x, x)
            # How far each factor's Q is from orthonormal, and X from QT̂,
            # in ε.
            X = form.U′ ./ sqrt.(d)
            p = sortperm(real.(diag(W)); rev = true)
            Xp = X[:, p]
            Qh, Th = ColumnFactor.householderQR(Xp)
            Qc, Tc = something(ColumnFactor.cholQR(Xp), (Qh, Th))
            orth(Q) = opnorm(Q' * Q - I) / eps()
            consist(Q, T̂) = maximum(norm(Xp[:, j] - Q * T̂[:, j]) /
                                    norm(Xp[:, j]) for j in axes(Xp, 2)) /
                            eps()
            row = [e(factor = :householder), e(factor = :householder,
                                               gFrom = :factor),
                   e(factor = :cholQR2), e(factor = :cholQR2, gFrom = :factor),
                   e(factor = :exactQR), e(factor = :exactQR, gFrom = :factor),
                   orth(Qh), orth(Qc), consist(Qh, Th), consist(Qc, Tc)]
            println(io, join(string.([n, F, seed]), '\t'), '\t',
                    join([@sprintf("%.4g", v) for v in row], '\t'))
            flush(io)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    n, F, first_, last_ = parse.(Int, ARGS[1:4])
    variants(n, F, first_:last_, ARGS[5])
end
