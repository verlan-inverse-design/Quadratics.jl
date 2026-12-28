# Cores of opposite signs that cancel on a column that leaves the basis
# (developer notes §9, "The core where its terms cancel" and "Columns alike in
# stiffness, taken by their distance"): small programs of whole numbers, with
# more columns than rows, whose last column is in the span of the others and
# whose cores, of a weight up to 2⁴⁹, leave a part of them down to 2⁻³⁹. How
# far the solved form's matrix is from the stored quadratic's, in ε of A's
# largest entry and of the largest sum of the terms' magnitudes, and the
# definite check's count. From the repository's root:
#
#     julia --project=. experimental/familyForms/coreLeaves.jl [SET...]
#
# with the sets
#
# - `summary` (the default): the record's lines, in Float64 and Float32, of
#   `SEEDS` programs each (3000);
# - `tails`: in Float64, how many forms of `SEEDS` programs (30 000) are off
#   by more than 30, 100, 300 and 1000 ε of A's largest entry, the same for
#   `solve(q)` where it is not refined, and the worst twelve with their
#   seeds (a quarter of an hour: the references are in BigFloat);
# - `seed N`: one program's basis, which columns it keeps, how far their
#   coefficients are from the exact ones with what their rounding lost
#   (`_ColumnBasis`, `lowR`) and without it, and the form's error.
#
# The errors of the tail were of one cause (2026-12-28): `_projectedOff`
# kept what the rounding of a coefficient lost only where it was above what
# the correction is taken to round, 100 ε times `_leftRounding` of the
# column, and a coefficient's lost part can be below that. A core of weight
# w then moved by w times what was dropped. Since that day the lost parts
# come from the column's remainder where a coefficient is not exact by its
# bits (developer notes §6, "What a coefficient's rounding lost"), and
# `tails` finds no form off by more than 300 ε.
using Quadratics, LinearAlgebra, Random
using Quadratics: LowRank, Quadratic, definiteCheck, solve

# Program `seed`: n rows, p columns U of whole numbers, the last one in the
# span of the others (Uz = 0), a core C = w ccᵀ − w(1 − τ)(c + z)(c + z)ᵀ
# and a light multiple of the identity, and a diagonal d of the size wτ or
# less.
function program(seed::Integer, ::Type{T})::NamedTuple where {T}
    rng = Xoshiro(seed)
    R = real(T)
    n = rand(rng, 1:4)
    p = n + rand(rng, 1:3)
    U = zeros(Int, n, p)
    U[:, 1:p-1] = rand(rng, -3:3, n, p - 1)
    k = rand(rng, -2:2, p - 1)
    U[:, p] = U[:, 1:p-1] * k
    z = [k; -1]
    c = rand(rng, -3:3, p)
    w = R(2)^rand(rng, 4:(precision(R) - 4))
    τ = R(2)^(-rand(rng, 1:(precision(R) - 14)))
    light = R(rand(rng, (-1, 1))) * rand(rng, 1:8) / 8
    C = w .* (c * c') .- (w * (1 - τ)) .* ((c .+ z) * (c .+ z)') .+
        light .* Matrix(I, p, p)
    d = (w * τ) * R(2)^(-rand(rng, 0:20)) .* (1 .+ rand(rng, n))
    return (; n, U = T.(U), C = T.(C), d = R.(d), z)
end

quadratic(P::NamedTuple, ::Type{T}) where {T} =
    Quadratic{T}(P.n; b = ones(T, P.n), D = Diagonal(P.d),
                 lowRank = [LowRank(P.U, zeros(T, size(P.U, 2)), P.C)])

# The stored quadratic's matrix and the solved form's, in BigFloat.
stored(P::NamedTuple) =
    Diagonal(big.(P.d)) + big.(P.U) * big.(P.C) * big.(P.U)'
function formed(q::Quadratic)::Matrix{BigFloat}
    form = Quadratics._solvedForm(q)
    A = Matrix(Diagonal(big.(form.D.diag)))
    for g in form.lowRank
        A += big.(Array(g.U)) * big.(Array(g.C)) * big.(Array(g.U))'
    end
    return A
end

# The number of negative eigenvalues, by the leading minors; nothing where
# one is zero.
function negatives(A::AbstractMatrix)::Union{Nothing, Int}
    minors = [det(A[1:i, 1:i]) for i in axes(A, 1)]
    any(iszero, minors) && return nothing
    signs = sign.([one(eltype(A)); real.(minors)])
    return count(i -> signs[i] != signs[i+1], 1:length(minors))
end

function summary(::Type{T}, seeds)::Nothing where {T}
    ofA, ofTerms, wrong, counted = Float64[], Float64[], 0, 0
    for seed in seeds
        P = program(seed, T)
        all(isfinite, P.C) || continue
        q, A = quadratic(P, T), stored(P)
        terms = Diagonal(big.(P.d)) +
                abs.(big.(P.U)) * abs.(big.(P.C)) * abs.(big.(P.U))'
        lost = maximum(abs, formed(q) - A)
        push!(ofA, Float64(lost / maximum(abs, A) / eps(real(T))))
        push!(ofTerms, Float64(lost / maximum(abs, terms) / eps(real(T))))
        exact = negatives(A)
        exact === nothing && continue
        counted += 1
        wrong += definiteCheck(q).negativeCount != exact
    end
    q99(v) = sort(v)[cld(99 * length(v), 100)]
    short(x) = round(x; sigdigits = 2)
    println(T, ": ", length(ofA), " programs; the form off by, in ε of ",
            "the terms' largest sum: 99 of 100 under ", short(q99(ofTerms)),
            ", largest ", short(maximum(ofTerms)), "; in ε of A's largest ",
            "entry: 99 of 100 under ", short(q99(ofA)), ", largest ",
            short(maximum(ofA)), "; over 100: ", count(>(100), ofA),
            "; wrong counts ", wrong, " of ", counted)
end

function tails(seeds)::Nothing
    form, solution, refined = Tuple{Float64, Int}[], Float64[], 0
    for seed in seeds
        P = program(seed, Float64)
        all(isfinite, P.C) || continue
        q, A = quadratic(P, Float64), stored(P)
        push!(form, (Float64(maximum(abs, formed(q) - A) / maximum(abs, A) /
                             eps()), seed))
        x, r = A \ big.(ones(P.n)), solve(q)
        marked = get(r.details, :refinement, nothing) !== nothing
        refined += marked
        push!(solution, marked ? 0.0 : Float64(
            maximum(abs, big.(r.x) - x) / maximum(abs, x) / eps()))
    end
    over(v, limits) = join((count(>(t), v) for t in limits), " | ")
    sort!(form; rev = true)
    println(length(form), " programs; the form off by more than 30 | 100 | ",
            "300 | 1000 ε of A's largest entry: ",
            over(first.(form), (30, 100, 300, 1000)), "; largest ",
            round(form[1][1]; sigdigits = 3))
    println("solve(q) where it is not refined, off by more than 30 | 100 | ",
            "300 | 1000 | 1e5 ε: ", over(solution, (30, 100, 300, 1000, 1e5)),
            "; refined: ", refined)
    println("the worst forms (ε, seed): ",
            [(round(e; sigdigits = 3), s) for (e, s) in first(form, 12)])
end

function oneSeed(seed::Integer)::Nothing
    P = program(seed, Float64)
    q, A = quadratic(P, Float64), stored(P)
    U = P.U
    basis = Quadratics._madeBasis(U, U' * U, P.C, zeros(size(U, 2)))
    println("seed ", seed, ": ", P.n, " rows, ", size(U, 2), " columns; Uz = 0",
            " with z = ", P.z)
    println("the core's diagonal: ", round.(diag(P.C); sigdigits = 3))
    if basis === nothing
        println("nothing is folded")
    else
        kept = U[:, basis.own]
        unit = kept ./ sqrt.(sum(abs2, kept; dims = 1))
        exact = big.(kept) \ big.(U)
        withLost = big.(basis.R) .+ big.(basis.lowR)
        println("kept: ", basis.own, " (condition number of the unit ",
                "columns' Gram matrix ", round(cond(unit' * unit);
                                               sigdigits = 3), ")")
        println("R off the exact coefficients by ",
                Float64(maximum(abs, big.(basis.R) - exact)),
                "; R with what its rounding lost by ",
                Float64(maximum(abs, withLost - exact)))
        println("the dependence on the basis, (R + lowR)z: ",
                Float64.(withLost * big.(P.z)))
    end
    x, r = A \ big.(ones(P.n)), solve(q)
    println("the form off by ",
            round(Float64(maximum(abs, formed(q) - A) / maximum(abs, A) /
                          eps()); sigdigits = 3),
            " ε of A's largest entry; solve(q), ", r.status, ", off by ",
            round(Float64(maximum(abs, big.(r.x) - x) / maximum(abs, x) /
                          eps()); sigdigits = 3), " ε")
end

function main(arguments::Vector{String})::Nothing
    sets = isempty(arguments) ? ["summary"] : arguments
    seeds(default) = 1:parse(Int, get(ENV, "SEEDS", string(default)))
    setprecision(BigFloat, 1024) do
        i = 1
        while i <= length(sets)
            if sets[i] == "summary"
                summary(Float64, seeds(3000))
                summary(Float32, seeds(3000))
            elseif sets[i] == "tails"
                tails(seeds(30000))
            elseif sets[i] == "seed"
                oneSeed(parse(Int, sets[i += 1]))
            else
                error("unknown set: $(sets[i])")
            end
            i += 1
        end
    end
end

main(ARGS)
