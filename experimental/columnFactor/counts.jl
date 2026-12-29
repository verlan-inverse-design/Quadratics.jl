# "For D ≻ 0 the count is the inertia of I + S" (the note's item 2), on
# programs with an eigenvalue near zero on either side, and a bound that
# lets the form certify its count. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/counts.jl n F FIRST LAST OUT
#
# Programs of cores of both signs (cases.jl's `grownCase`, half of them
# negative). For each, the eigenvalue of A below the diagonal's least entry
# that lies nearest zero is found to 1e-35 by bisection on the exact
# inertia (BigFloat), and the program is shifted to D − σ with σ that far
# above or below it: 1e-4 to 1e-15 of d_max. At each shift, as stored in
# Float64 (the diagonal D − σ rounded), the exact count of negative
# eigenvalues; the package's certified count (`solve(q).negativeCount`,
# `nothing` where it is not certified); and the inertia of I + S in two
# words from the factor X = D^(-1/2)U′ = QT̂ by two Gram matrices, with the
# certificate:
#
#     I + S = G(I + S̃ + Φ)Gᴴ,  G = T̂T̃⁻¹,  ‖Φ‖ = ‖Ψ‖,
#     I + Ψ = T̂⁻ᴴXᴴXT̂⁻¹,
#     ‖Ψ‖ ≤ ‖QᴴQ − I‖ + 2‖Q‖‖X − QT̂‖‖T̂⁻¹‖ + (‖X − QT̂‖‖T̂⁻¹‖)²,
#
# with S̃ = T̃WT̃ᴴ on the exact R factor T̃ of X, whose inertia is A's
# (Sylvester). By Ostrowski's theorem I + S's eigenvalues are those of
# I + S̃ + Φ times factors within 1 ± ‖Ψ‖, and by Weyl's those move from
# I + S̃'s by ‖Ψ‖ at most: where I + S has none within τ = ‖Ψ‖(1 + ‖Ψ‖) of
# zero, its count is A's. That is two more inertias, of I + S ∓ τ. The norms
# are taken here in BigFloat, as a diagnostic: a package would bound them a
# priori or with rounding errors carried.
include(joinpath(@__DIR__, "cases.jl"))

# The k-th eigenvalue of A (Hermitian, BigFloat), k = count below `low` + 1,
# by bisection on the exact inertia between `low` and `high`.
function eigenvalueAbove(A::AbstractMatrix, low::BigFloat, high::BigFloat;
                         tolerance = big"1e-35")::Tuple{BigFloat, Int}
    countAt(σ) = exactInertia(A - σ * I)[1]
    k = countAt(low) + 1
    countAt(high) >= k || error("no eigenvalue in the interval")
    while high - low > tolerance * max(1, abs(high))
        middle = (low + high) / 2
        countAt(middle) >= k ? (high = middle) : (low = middle)
    end
    return (low + high) / 2, k
end

# The count certificate of I + S for the factor (Q, T̂) of X, in BigFloat:
# ‖Ψ‖'s bound and τ.
function certificate(X::Matrix{Float64}, Q::Matrix{Float64},
                     T̂::Matrix{Float64})::Tuple{Float64, Float64}
    setprecision(BigFloat, 256) do
        Xb, Qb, Tb = big.(X), big.(Q), big.(T̂)
        F = norm(Qb' * Qb - I)                      # Frobenius bounds 2-norms
        E = norm(Xb - Qb * Tb)
        Tinv = norm(inv(UpperTriangular(Tb)))
        Qn = sqrt(1 + F)
        ψ = F + 2 * Qn * E * Tinv + (E * Tinv)^2
        Float64(ψ), Float64(ψ * (1 + ψ))
    end
end

function countsOf(n::Int, F::Int, seeds, out::String)::Nothing
    make = grownCase(F; n, negative = 0.5)
    open(out, "a") do io
        println(io, join(["n", "F", "seed", "k", "lambda", "delta", "exact",
                          "package", "small", "certified", "psi", "tau",
                          "unresolved"], '\t'))
        for seed in seeds
            q = make(Xoshiro(seed))
            g = only(q.lowRank)
            d = q.D.diag
            _, A = exactDense(q)
            λ, k = setprecision(BigFloat, 256) do
                values = eigvals(Symmetric(Float64.(A)))
                below = filter(<(minimum(d) - 0.1), values)
                isempty(below) && return big(NaN), 0
                guess = below[argmin(abs.(below))]
                width = 1 + 1e-12 * maximum(abs, values)
                eigenvalueAbove(A, big(guess - width), big(guess + width))
            end
            (k == 0 || !(λ < minimum(d) - 1e-3)) && continue
            for δ in (1e-4, 1e-8, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15),
                side in (-1, 1)

                σ = Float64(λ + side * δ * maximum(d))
                dσ = d .- σ                           # rounded, as stored
                qσ = Quadratic{Float64}(n; b = q.b, D = Diagonal(dσ),
                                        lowRank = [LowRank{Float64}(g.U, g.β,
                                                                    g.C)])
                _, Aσ = exactDense(qσ)
                exactCount = setprecision(() -> exactInertia(Aσ)[1],
                                          BigFloat, 256)
                package = solve(qσ).negativeCount
                form = reducedForm(qσ)
                W, _ = wideCore(form, Double64)
                p = sortperm(real.(diag(W)); rev = true)
                X = form.U′[:, p] ./ sqrt.(dσ)
                found = ColumnFactor.cholQR(X)
                found === nothing && (found = ColumnFactor.householderQR(X))
                Qf, T̂ = found
                T̂w = Double64.(T̂)
                S = T̂w * W[p, p] * T̂w'
                S = (S .+ S') ./ 2
                small, unresolved = smallInertia(S)
                ψ, τ = certificate(X, Qf, T̂)
                # (I + S ∓ τ: the wide arithmetic's rounding, some 1e-30 of
                # ‖S‖, is added to τ.)
                τ += 1e-30 * opnorm(Float64.(S))
                kτ = Double64(τ)
                below, left₁ = smallInertia(S - kτ * I)
                above, left₂ = smallInertia(S + kτ * I)
                certified = below == above && left₁ == 0 && left₂ == 0 &&
                            unresolved == 0
                println(io, join(string.([n, F, seed, k]), '\t'), '\t',
                        @sprintf("%.6g", Float64(λ)), '\t',
                        @sprintf("%.0e", side * δ), '\t', exactCount, '\t',
                        package === nothing ? "none" : string(package), '\t',
                        small, '\t', certified, '\t',
                        @sprintf("%.3g", ψ), '\t', @sprintf("%.3g", τ), '\t',
                        unresolved)
                flush(io)
            end
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    n, F, first_, last_ = parse.(Int, ARGS[1:4])
    countsOf(n, F, first_:last_, ARGS[5])
end
