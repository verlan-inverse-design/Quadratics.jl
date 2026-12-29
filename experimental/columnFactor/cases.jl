# What the note's check did not cover (its claim g, the brief's item 4):
# cores of both signs and cores that cancel, complex numbers, Float32 as the
# working precision with Float64 as the wide one, sizes to thousands of
# rows and hundreds of columns; with the counts beside the solutions. From
# the repository's root:
#
#     julia --project=ENV experimental/columnFactor/cases.jl CASE n F FIRST LAST OUT
#
# CASE: signed, cancel, complex, single, large. One line a program to OUT.
include(joinpath(@__DIR__, "references.jl"))
using Quadratics: _pivotedFactor, _extendedType

# =============================================================================
# Generators, after measure.jl's `grown(F; n)`
# =============================================================================

# F families on n rows of the field T (real or complex): a family of three
# random directions; or, two in five from the second on, a family in the
# directions of an earlier one's columns (V M, rounded products); or, one in
# five, a single direction there. Weights 10⁰ to 10¹⁵; each core is
# w(GGᴴ/3 + I). `negative`: the chance that a family after the first has
# the opposite sign; `cancel`: the chance that a family is one on an
# earlier family's columns whose core is the opposite of that one's plus
# GGᴴ/3 + I, so that the two leave a core of order one.
function grownCase(F::Int; n::Int, T::Type = Float64, negative = 0.0,
                   cancel = 0.0, spread = 0)::Function
    return rng -> begin
        families = Tuple{Matrix{T}, Matrix{T}, Vector{T}}[]
        directions(r) = Matrix(qr(randn(rng, T, n, r)).Q)[:, 1:r]
        core(w, r) = (G = randn(rng, T, r, r); M = w .* (G * G' ./ 3 + I);
                      (M + M') ./ 2)
        for f in 1:F
            w, kind = 10.0^(15 * rand(rng)), rand(rng)
            sign = f > 1 && rand(rng) < negative ? -1 : 1
            if f > 1 && rand(rng) < cancel
                V, C₀, _ = families[rand(rng, 1:f-1)]
                G = randn(rng, T, size(C₀)...)
                M = -C₀ .+ (G * G' ./ 3 + I)
                push!(families, (V, (M + M') ./ 2, randn(rng, T, size(V, 2))))
            elseif f == 1 || kind < 0.4
                push!(families, (directions(3), sign .* core(w, 3),
                                 randn(rng, T, 3)))
            else
                V = families[rand(rng, 1:f-1)][1]
                k = kind < 0.8 ? 3 : 1
                push!(families, (V * randn(rng, T, size(V, 2), k),
                                 sign .* core(w, k), randn(rng, T, k)))
            end
        end
        b = randn(rng, T, n)   # drawn before the diagonal, as before
        d = spread == 0 ? 1 .+ rand(rng, n) : 10.0 .^ (spread .* rand(rng, n))
        Quadratic{T}(n; b, D = Diagonal(d),
                     lowRank = [LowRank{T}(U, β, C) for (U, C, β) in families])
    end
end

# A program of measure.jl's grown(F; n) with every number rounded to
# Float32: the dependent families' columns then lie off the span of the
# others by Float32's rounding.
function grownSingle(F::Int; n::Int)::Function
    return rng -> begin
        q = grown(F; n)(rng)
        g = only(q.lowRank)
        Quadratic{Float32}(n; b = Float32.(q.b),
                           D = Diagonal(Float32.(q.D.diag)),
                           lowRank = [LowRank{Float32}(Float32.(g.U),
                                                       Float32.(g.β),
                                                       Float32.(g.C))])
    end
end

# =============================================================================
# References for any field and size
# =============================================================================

# The exact solution of q as stored (one block, its groups' D, b, U, C, β),
# in BigFloat or its complex numbers, densely; and the matrix A.
function exactDense(q::Quadratic{T}; bits::Integer = 256)::Tuple where {T}
    setprecision(BigFloat, bits) do
        B = T <: Complex ? Complex{BigFloat} : BigFloat
        A = Matrix{B}(Diagonal(big.(q.D.diag)))
        h = B.(q.b === nothing ? zeros(T, q.n) : q.b)
        for g in q.lowRank
            rows = rowsOf(q.layout.sizes, g.support)
            UC = B.(g.U) * B.(g.C)
            A[rows, rows] .+= UC * B.(g.U)'
            h[rows] .-= UC * B.(g.β)
        end
        A = (A .+ A') ./ 2
        (A \ h, A)
    end
end

# The same by Woodbury's identity, for one group whose core is invertible,
# on any number of rows: (C⁻¹ + UᴴD⁻¹U)η = UᴴD⁻¹b + β, x = D⁻¹(b − Uη).
function exactWoodbury(q::Quadratic{T}; bits::Integer = 256
                       )::Vector where {T}
    setprecision(BigFloat, bits) do
        B = T <: Complex ? Complex{BigFloat} : BigFloat
        g = only(q.lowRank)
        d = big.(q.D.diag)
        U = B.(g.U)
        b = B.(q.b)
        DU = U ./ d
        η = (inv(B.(g.C)) .+ U' * DU) \ (DU' * b .+ B.(g.β))
        (b .- U * η) ./ d
    end
end

# The number of negative eigenvalues of a Hermitian A in BigFloat, from the
# signs of the pivots of its LDLᴴ without pivoting (Jacobi's rule; none of
# the leading minors vanishes for these random programs), with the
# smallest pivot's size against A's largest entry.
function exactInertia(A::AbstractMatrix)::Tuple{Int, Float64}
    M = copy(A)
    n = size(M, 1)
    negatives, smallest = 0, Inf
    largest = maximum(abs, M)
    for k in 1:n
        p = real(M[k, k])
        negatives += p < 0
        smallest = min(smallest, Float64(abs(p) / largest))
        for j in k+1:n
            l = conj(M[j, k]) / p
            for i in k+1:n
                M[i, j] -= M[i, k] * l
            end
        end
    end
    return negatives, smallest
end

# The inertia of I + S, from the package's elimination with complete
# pivoting in the wide type (`_pivotedFactor`), its values resolved to
# 100ε of their terms: the negatives, and the count left unresolved.
function smallInertia(S::Matrix{TW})::Tuple{Int, Int} where {TW}
    k = size(S, 1)
    M = Matrix{TW}(I, k, k) .+ (S .+ S') ./ 2
    Λ, _ = _pivotedFactor(M, 100 * eps(real(TW)))
    return count(<(0), Λ), k - length(Λ)
end

function errorIn(x, y, ::Type{T})::Float64 where {T}
    all(isfinite, x) || return Inf
    return Float64(norm(big.(x) .- y) / norm(y)) / eps(real(T))
end

# =============================================================================
# One program
# =============================================================================

# Everything measured of q (one group): the package's solves and count, the
# proposal on the package's basis (Householder and two Gram matrices, the
# small system in the wide type, rounded once, and refined by products),
# the basis with all after it exact, and the counts: exact, the package's,
# and I + S's in the wide type. `dense`: the references are dense (else by
# Woodbury, with no count and no exact form).
function measureCase(q::Quadratic{T}; dense::Bool = true)::NamedTuple where {T}
    RealT = real(T)
    TW = _extendedType(T)
    x, A = dense ? exactDense(q) : (exactWoodbury(q), nothing)
    d = q.D.diag
    b = q.b
    err(y) = y === nothing ? NaN : errorIn(y, x, T)
    now = solve(q)
    raw, _ = attempt(() -> solve(q; method = DirectSolve(T;
                                     refinementSteps = 0)).x)
    second, _ = attempt(() -> secondPass(q)[1])
    form = reducedForm(q)
    m = size(form.U′, 2)
    W, f = wideCore(form, TW)
    run(; options...) = proposalSolve(form, d, b, W, f; options...)
    house = run(; factor = :householder)
    chol2 = run(; factor = :cholQR2)
    chol2Rounded = run(; factor = :cholQR2, small = :rounded)
    chol2Refined = run(; factor = :cholQR2, small = :refined, formed = false)
    houseRefined = run(; factor = :householder, small = :refined,
                       formed = false)
    exactForm = nothing
    negatives, smallest, smallNeg, smallLeft = -1, NaN, -1, -1
    if dense
        B = ColumnFactor.bigType(form)
        exactForm = setprecision(BigFloat, 256) do
            Wb, fb = wideCore(form, B)
            U = zeros(B, q.n, m)
            U[form.rows, :] .= B.(form.U′)
            (Matrix{B}(Diagonal(big.(d))) .+ U * Wb * U') \
                (B.(b) .- U * fb)
        end
        negatives, smallest = setprecision(() -> exactInertia(A), BigFloat,
                                           256)
        T̂ = (chol2.done === :solved ? chol2 : house).T̂
        T̂w = TW.(T̂)
        p = sortperm(real.(diag(W)); rev = true)
        S = T̂w * W[p, p] * T̂w'
        smallNeg, smallLeft = smallInertia(S)
    end
    X = form.U′ ./ sqrt.(d[form.rows])
    X .*= transpose(ColumnFactor.columnUnits(X))
    s = svdvals(X)
    return (; r = form.r, m, remainders = form.remainders,
            κ = s[1] / s[min(size(X)...)],
            refined = haskey(now.details, :refinement),
            status = now.status,
            solve = err(now.x), raw = err(raw), second = err(second),
            exactForm = exactForm === nothing ? NaN :
                        Float64(norm(exactForm .- x) / norm(x)) /
                        eps(RealT),
            house = err(house.x), chol2 = err(chol2.x),
            chol2Rounded = err(chol2Rounded.x),
            chol2Refined = err(chol2Refined.x),
            chol2RefinedIt = chol2Refined.iterations,
            houseRefined = err(houseRefined.x),
            negatives, smallestPivot = smallest,
            packageCount = something(now.negativeCount, -1),
            smallCount = smallNeg, smallUnresolved = smallLeft)
end

function makeCase(case::String, F::Int, n::Int)::Function
    case == "signed" && return grownCase(F; n, negative = 0.5)
    case == "cancel" && return grownCase(F; n, cancel = 0.3)
    case == "signedCancel" && return grownCase(F; n, negative = 0.5,
                                               cancel = 0.3)
    case == "complex" && return grownCase(F; n, T = ComplexF64)
    case == "single" && return grownSingle(F; n)
    case == "large" && return grown(F; n)
    error("case $case")
end

function measureCases(case::String, n::Int, F::Int, seeds, out::String
                      )::Nothing
    make = makeCase(case, F, n)
    open(out, "a") do io
        for seed in seeds
            q = make(Xoshiro(seed))
            t = time()
            record, why = attempt(() -> measureCase(q;
                                                    dense = case != "large"))
            if record === nothing
                println(io, "# seed ", seed, ": threw ", why)
                flush(io)
                continue
            end
            if position(io) == 0
                println(io, join(["case", "n", "F", "seed",
                                  string.(keys(record))..., "seconds"], '\t'))
            end
            row = [case, n, F, seed, values(record)...,
                   round(time() - t; digits = 2)]
            println(io, join([v isa AbstractFloat ? @sprintf("%.4g", v) :
                              string(v) for v in row], '\t'))
            flush(io)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    case = ARGS[1]
    n, F, first_, last_ = parse.(Int, ARGS[2:5])
    measureCases(case, n, F, first_:last_, ARGS[6])
end
