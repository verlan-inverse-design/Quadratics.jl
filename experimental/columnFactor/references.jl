# The references and the stages that the measurements of this folder share:
# the exact solution of a quadratic as stored (measure.jl's `exact`, in
# BigFloat of 400 bits), the exact solution of a reduced form, each
# program's sensitivity to a rounding over the rows, and the errors of the
# package's solves and of the earlier prototypes. Included by the scripts.
include(joinpath(@__DIR__, "..", "familyForms", "basisConditioning.jl"))
include(joinpath(@__DIR__, "..", "familyForms", "fastForms.jl"))
include(joinpath(@__DIR__, "columnFactor.jl"))
using .FastForms: formsSetup, solveFast
using .ColumnFactor: ColumnFactor, reducedForm, stackedForm, storedForm,
                     wideCore, proposalSolve
using Quadratics: Double64, _solvedForm

# The exact solution of a form, (D + U′WU′ᴴ)x = b − U′f on its rows, in
# BigFloat of `bits` bits, with W and f formed there from its coefficients
# (with their low words, or without: `low`), and the factorization of the
# matrix, for the sensitivities.
function exactOnForm(form::NamedTuple, d::Vector{Float64},
                     b::Vector{Float64}; low::Bool = true,
                     bits::Integer = 256)::NamedTuple
    setprecision(BigFloat, bits) do
        W, f = wideCore(form, BigFloat; low)
        n = length(d)
        U = zeros(BigFloat, n, size(form.U′, 2))
        U[form.rows, :] .= big.(form.U′)
        A = Matrix{BigFloat}(Diagonal(big.(d))) .+ U * W * U'
        h = big.(b) .- U * f
        F = lu(A)
        x = F \ h
        (; x, F, U, W, f)
    end
end

# The exact solution of a form's columns with a given W and f (of any
# type, converted to BigFloat exactly), in BigFloat of `bits` bits.
function exactWith(form::NamedTuple, d::Vector{Float64}, b::Vector{Float64},
                   W::AbstractMatrix, f::AbstractVector;
                   bits::Integer = 256)::Vector{BigFloat}
    setprecision(BigFloat, bits) do
        n = length(d)
        U = zeros(BigFloat, n, size(form.U′, 2))
        U[form.rows, :] .= big.(form.U′)
        Wb, fb = ColumnFactor._widened(BigFloat, W),
                 ColumnFactor._widened(BigFloat, f)
        A = Matrix{BigFloat}(Diagonal(big.(d))) .+ U * Wb * U'
        lu(A) \ (big.(b) .- U * fb)
    end
end

# How far the exact solution of a form moves, in ε‖x‖, under random
# changes of what a method over the rows works on in the working
# precision: each column of X = D^(-1/2)U′ by ε of its norm in a random
# direction, and (for `all`) each entry of D and b by ε of itself, with W
# and f as they are (they are the wide type's). The largest of `samples`
# first-order changes, from the factorization that `exactOnForm` kept.
function sensitivity(exactForm::NamedTuple, d::Vector{Float64},
                     b::Vector{Float64}; samples::Integer = 3,
                     all::Bool = true, rng = Xoshiro(1),
                     bits::Integer = 256)::Float64
    setprecision(BigFloat, bits) do
        (; x, F, U, W, f) = exactForm
        n, m = size(U)
        sd = sqrt.(abs.(big.(d)))
        worst = 0.0
        for _ in 1:samples
            ΔU = zeros(BigFloat, n, m)
            for j in 1:m
                column = view(U, :, j) ./ sd
                ν = norm(column)
                iszero(ν) && continue
                r = randn(rng, n)
                ΔU[:, j] .= sd .* big.(r ./ norm(r)) .* ν
            end
            Δd = all ? big.(d .* (2 .* rand(rng, n) .- 1)) : zeros(BigFloat, n)
            Δb = all ? big.(b .* (2 .* rand(rng, n) .- 1)) : zeros(BigFloat, n)
            # (D + UWUᴴ)Δx = Δb − ΔU f − (ΔD + ΔU W Uᴴ + U W ΔUᴴ) x
            ΔAx = Δd .* x .+ ΔU * (W * (U' * x)) .+ U * (W * (ΔU' * x))
            Δx = F \ (Δb .- ΔU * f .- ΔAx)
            worst = max(worst, Float64(norm(Δx) / norm(x)))
        end
        worst
    end
end

# The error of x in ε‖x‖ against y (Inf for one that is not finite).
errorOf(x, y)::Float64 = apart(x, y)

# The package's solve without either level of refinement: the bordered
# solve of the solved form alone.
rawSolve(q::Quadratic)::Vector{Float64} =
    solve(q; method = DirectSolve(; refinementSteps = 0)).x

# What a call returns, or nothing where it throws (with what it threw).
function attempt(f)::Tuple
    try
        return f(), ""
    catch err
        err isa InterruptException && rethrow()
        return nothing, first(sprint(showerror, err), 120)
    end
end
