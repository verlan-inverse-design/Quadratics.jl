# Which rows may be eliminated through the diagonal: the column factor with
# a small set of rows kept out of the elimination, chosen by what the factor
# and the small system say of each row between them. From the repository's
# root:
#
#     julia --project=ENV experimental/mergedFactor/rowsStudy.jl OUT [SEEDS]
#
# The form: with S the rows kept and S̄ the others, X̄ = D̄^(-1/2)Ū′ = QT̂
# (k × m, on the rows of S̄ alone) and Ũ = [T̂; U′_S],
#
#     M[z; x_S] = [0; b_S] − Ũ(Wg + f),   M = diag(I_k, D_S) + ŨWŨᴴ,
#     g = Ū′ᴴD̄⁻¹b̄,   x̄ = D̄⁻¹b̄ + D̄^(-1/2)Qz:
#
# the quadratic with the rows of S̄ compressed to k rows by the factor, and
# the rows of S as they are. S empty is the column factor; S every row is
# the dense system. A row of S̄ is divided by its dᵢ, and what that
# amplifies is 1/(dᵢ(A⁻¹)ᵢᵢ) = 1/(1 − qᵢᴴPqᵢ), P = I − (M⁻¹)₁₁ (its first k
# rows and columns), qᵢ row i of Q: the row's leverage in the factor,
# weighted by what the small system holds stiffly. The rule: a row whose
# amplification exceeds τ goes to S.
#
# Columns of a line: the kinds of anatomy.jl, then for each τ the rows kept,
# the largest cancellation left on S̄, and the error with the small system
# exact (BigFloat) and in the wide type.
include(joinpath(@__DIR__, "anatomy.jl"))

# The compressed solve for the rows `kept` (S), the factor of X̄ as the
# column factor makes it (`CS.factorOf`); the small system in BigFloat
# (`exact`) or in the wide type. Returns x and what was done.
function compressedSolve(U′::Matrix{T}, W::Matrix{TW}, f::Vector{TW},
                         d::Vector, b::Vector, kept::Vector{Int};
                         exact::Bool = false)::NamedTuple where {T, TW}
    n, m = size(U′)
    rest = setdiff(1:n, kept)
    d̄, b̄ = d[rest], b[rest]
    X̄ = U′[rest, :] ./ sqrt.(d̄)
    Q, T̂, rung = isempty(rest) ? (zeros(T, 0, 0), zeros(T, 0, m), :none) :
                 CS.factorOf(X̄)
    k = size(T̂, 1)
    Ũ = [T̂; U′[kept, :]]
    g = U′[rest, :]' * (b̄ ./ d̄)
    B = exact ? BigFloat : TW
    Wb, Ũb = B.(W), B.(Ũ)
    M = Matrix(Diagonal(B.([ones(k); d[kept]]))) .+ Ũb * Wb * Ũb'
    M = (M .+ M') ./ 2
    h = [zeros(B, k); B.(b[kept])] .- Ũb * (Wb * B.(g) .+ B.(f))
    F = lu(M)
    y = F \ h
    z, xS = y[1:k], y[k+1:end]
    x = zeros(T, n)
    x[kept] .= T.(xS)
    isempty(rest) || (x[rest] .= b̄ ./ d̄ .+ (Q * T.(z)) ./ sqrt.(d̄))
    # What each row of S̄ amplifies, 1/|1 − qᵢᴴPqᵢ|, P = I − (M⁻¹)₁₁.
    P = I - T.(inv(F)[1:k, 1:k])
    amplified = isempty(rest) ? T[] :
                [1 / abs(1 - real(dot(q, P, q))) for q in eachrow(Q)]
    return (; x, rest, amplified, k, rung)
end

# The rows to keep at the bound τ: those with dᵢ ≤ 0, and those that the
# factor of the others amplifies beyond τ (found once, from the solve
# without them).
function keptRows(U′, W, f, d, b, τ::Real)::Vector{Int}
    kept = findall(<=(0), d)
    first_ = compressedSolve(U′, W, f, d, b, kept)
    return sort([kept; first_.rest[first_.amplified .> τ]])
end

function measureRows(q::Quadratic{Float64})::NamedTuple
    setprecision(BigFloat, BITS) do
        d, b = q.D.diag, q.b
        x, A = exactDense(q; bits = BITS)
        err(y) = y === nothing ? NaN : errorIn(y, x, Float64)
        form = CS.stackedForm(q)
        p = sortperm(real.(diag(form.W)); rev = true)
        U′, W, f = form.U′[:, p], form.W[p, p], form.f[p]
        cancelOn(rows) = isempty(rows) ? 0.0 :
            Float64(maximum(abs, big.(b[rows]) ./ big.(d[rows])) /
                    maximum(abs, x))
        plain = compressedSolve(U′, W, f, d, b, Int[])
        record = (; m = size(U′, 2), cancel = cancelOn(1:q.n),
                  amp = maximum(plain.amplified), plain = err(plain.x))
        for τ in (2, 4, 16)
            kept = keptRows(U′, W, f, d, b, τ)
            wide = compressedSolve(U′, W, f, d, b, kept)
            exact = compressedSolve(U′, W, f, d, b, kept; exact = true)
            left = isempty(wide.amplified) ? 0.0 : maximum(wide.amplified)
            record = merge(record, NamedTuple{(Symbol("kept", τ),
                Symbol("k", τ), Symbol("left", τ), Symbol("cancel", τ),
                Symbol("exact", τ), Symbol("wide", τ))}(
                (length(kept), wide.k, left, cancelOn(wide.rest),
                 err(exact.x), err(wide.x))))
        end
        package, _ = attempt(() -> solve(q))
        merge(record, (; package = package === nothing ? NaN :
                                   err(package.x)))
    end
end

function studyRows(io::IO, seeds)::Nothing
    first_ = true
    for (kind, n, F, s) in ((:flat, 32, 8, 0), (:flat, 64, 16, 0),
                            (:down, 32, 8, 4), (:down, 32, 8, 8),
                            (:down, 32, 8, 12), (:down, 32, 8, 16),
                            (:down, 64, 16, 4), (:down, 64, 16, 8),
                            (:down, 64, 16, 12), (:down, 64, 16, 16),
                            (:up, 32, 8, 8), (:up, 32, 8, 16),
                            (:up, 64, 16, 8), (:up, 64, 16, 16),
                            (:down, 256, 8, 8), (:down, 256, 8, 16)),
        seed in seeds

        record, why = attempt(() -> measureRows(program(kind, n, F, s,
                                                        seed)))
        if record === nothing
            println(io, "# ", join([kind, n, F, s, seed], ' '), ": threw ",
                    why)
            continue
        end
        if first_
            println(io, join(["kind", "n", "F", "s", "seed",
                              string.(keys(record))...], '\t'))
            first_ = false
        end
        println(io, join(shown.([kind, n, F, s, seed, values(record)...]),
                         '\t'))
        flush(io)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    seeds = length(ARGS) > 1 ? eval(Meta.parse(ARGS[2])) : 1:5
    open(io -> studyRows(io, seeds), ARGS[1], "w")
end
