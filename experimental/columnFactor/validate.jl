# The references checked on programs whose answers are known, before they
# are believed to find errors (the brief's rule, and the lesson of the
# earlier sessions: an exact side that left out the offsets once). From the
# repository's root, with an environment that has Quadratics:
#
#     julia --project=ENV experimental/columnFactor/validate.jl
#
# Each line prints what was checked and passes or fails.
include(joinpath(@__DIR__, "references.jl"))

check(name, ok, value)::Bool =
    (@printf("%-66s %s  (%s)\n", name, ok ? "pass" : "FAIL", value);
     flush(stdout); ok)

# A program with whole numbers throughout, its solution xKnown chosen first
# and b made from it exactly: one group of a family of three columns V of
# weight `w` and a family V M of two in their directions, exactly, of
# weight `w` too, with offsets that disagree; or, with `agree`, offsets that
# hold at xKnown (β = −Uᵀ xKnown, so that b = D xKnown, a right-hand side of
# the solution's size). Every product below is exact in Float64.
function knownProgram(w::Float64; agree::Bool = false)::Tuple
    V = Float64[1 0 2; 0 1 1; 2 1 0; 1 1 1; 0 2 1; 1 0 0]
    M = Float64[1 2; -1 0; 1 1]
    U = [V V * M]
    C = zeros(5, 5)
    C[1:3, 1:3] .= w .* Float64[2 1 0; 1 2 1; 0 1 2]
    C[4:5, 4:5] .= w .* Float64[3 1; 1 2]
    β = Float64[1, -1, 2, 3, -2]
    d = Float64[1, 2, 3, 1, 2, 3]
    xKnown = Float64[1, -2, 3, 0, 1, -1]
    agree && (β = -(U' * xKnown))
    b = Vector{Float64}(big.(d) .* big.(xKnown) .+
                        big.(U) * (big.(C) * (big.(U)' * big.(xKnown) .+
                                              big.(β))))
    q = Quadratic{Float64}(6; b, D = Diagonal(d),
                           lowRank = [LowRank{Float64}(U, β, C)])
    return q, big.(xKnown), d, b
end

function validate()::Bool
    ok = true
    for w in (1.0, 2.0^20, 2.0^40), agree in (false, true)
        q, xKnown, d, b = knownProgram(w; agree)
        w = agree ? "$w, offsets agree" : w
        # b must be exact, or xKnown is not the program's solution.
        exactB = big.(d) .* xKnown .+ big.(q.lowRank[1].U) *
                 (big.(q.lowRank[1].C) * (big.(q.lowRank[1].U)' * xKnown .+
                                          big.(q.lowRank[1].β)))
        ok &= check("w = $w: b as stored is A xKnown + UCβ exactly",
                    exactB == big.(b), Float64(norm(exactB .- big.(b))))
        e = Float64(norm(exact(q) .- xKnown) / norm(xKnown))
        ok &= check("w = $w: exact(q) is xKnown", e < 1e-90, e)
        form = reducedForm(q)
        ok &= check("w = $w: the basis folds the dependent family",
                    form.folded && size(form.U′, 2) == 3,
                    "m = $(size(form.U′, 2)), remainders $(form.remainders)")
        ef = exactOnForm(form, d, b)
        e = Float64(norm(ef.x .- xKnown) / norm(xKnown))
        ok &= check("w = $w: the reduced form, exact after it, is xKnown",
                    e < 1e-60, e)
        # The program's own sensitivity to a rounding over the rows: what
        # any method in the working precision there may lose.
        σ = sensitivity(ef, d, b; samples = 3, rng = Xoshiro(7))
        ok &= check("w = $w: a sensitivity was found", isfinite(σ) && σ > 0,
                    @sprintf("%.3g", σ))
        W, f = wideCore(form, Double64)
        for factor in (:householder, :cholQR2)
            p = proposalSolve(form, d, b, W, f; factor)
            e = errorOf(p.x, xKnown)
            ok &= check("w = $w: the proposal ($factor), within 10 + 10σ",
                        e < 10 + 10σ, @sprintf("%.3g ε, σ %.3g", e, σ))
        end
        e = errorOf(solve(q).x, xKnown)
        ok &= check("w = $w: solve(q), within 10 + 10σ", e < 10 + 10σ,
                    @sprintf("%.3g ε", e))
        # The measure reports an error that is planted.
        δ = zeros(6)
        δ[2] = 1e-12
        e = errorOf(Float64.(xKnown) .+ δ, xKnown)
        expected = 1e-12 / Float64(norm(xKnown)) / eps()
        ok &= check("w = $w: a planted error of 1e-12 reads as such",
                    abs(e / expected - 1) < 1e-3, @sprintf("%.4g ε", e))
        # A reduced form that is wrong must show: R̃ moved by 1e-10 of
        # itself.
        wrong = merge(form, (R̃ = form.R̃ .* (1 + 1e-10),))
        e = errorOf(Float64.(exactOnForm(wrong, d, b).x), xKnown)
        ok &= check("w = $w: a form off by 1e-10 shows", e > 1e3,
                    @sprintf("%.3g ε", e))
    end
    # The first-order change against a finite one, on a random program of
    # the yardstick: perturb the columns by 1e-20 of themselves (far below
    # the working precision, in BigFloat) and compare with the derivative.
    q = grown(8; n = 32)(Xoshiro(3))
    form = reducedForm(q)
    d, b = q.D.diag, q.b
    ef = exactOnForm(form, d, b)
    setprecision(BigFloat, 256) do
        rng = Xoshiro(11)
        n, m = size(ef.U)
        ΔU = big.(randn(rng, n, m)) .* 1e-20
        A = Matrix{BigFloat}(Diagonal(big.(d))) .+
            (ef.U .+ ΔU) * ef.W * (ef.U .+ ΔU)'
        x₁ = A \ (big.(b) .- (ef.U .+ ΔU) * ef.f)
        ΔAx = ΔU * (ef.W * (ef.U' * ef.x)) .+ ef.U * (ef.W * (ΔU' * ef.x))
        Δx = ef.F \ (.-ΔU * ef.f .- ΔAx)
        e = Float64(norm((x₁ .- ef.x) .- Δx) / norm(Δx))
        ok &= check("first-order change agrees with a finite one",
                    e < 1e-6, e)
    end
    println(ok ? "all checks pass" : "SOME CHECKS FAIL")
    return ok
end

validate()
