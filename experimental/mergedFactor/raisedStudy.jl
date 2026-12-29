# The rows that the diagonal does not hold, by a raised diagonal and a small
# correction: a first check of the form, before the solver proper
# (mergedFactor.jl). From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/raisedStudy.jl OUT [SEEDS]
#
# With S the rows whose amplification 1/(dᵢ(A⁻¹)ᵢᵢ) exceeds τ (and those
# with dᵢ ≤ 0), D̂ = D + E_SΔE_Sᵀ raises their entries (δᵢ > 0) so that
# Â = D̂ + U′WU′ᴴ amplifies none, and A = Â − E_SΔE_Sᵀ. The factor is
# X̂ = D̂^(-1/2)U′ = Q̂T̂ on every row, Ŝ = T̂WT̂ᴴ, P̂ = (I + Ŝ)⁻¹Ŝ, and
#
#     K y = x⁰_S,   K = diag(dᵢ/(d̂ᵢδᵢ)) + D̂_S^(-1/2)Q̂_S P̂ Q̂_SᴴD̂_S^(-1/2),
#     x⁰ = Â⁻¹(b − U′f),   x = Â⁻¹(b + E_S y − U′f),   x_S = Δ⁻¹y:
#
# K is Δ⁻¹ − (Â⁻¹)_SS with the two terms that cancel taken together by
# hand, so that it is a sum of what dᵢ holds and what the columns hold, each
# to its own rounding. No row is removed, so the factor keeps its rank.
include(joinpath(@__DIR__, "rowsStudy.jl"))

# Â⁻¹(rhs − U′force) through the factor (Q̂, T̂) of X̂ at the raised diagonal
# d̂, the small system I + Ŝ factored once (`F`, in the type B of Ŝ).
function raisedApply(rhs::Vector, force::Vector, d̂::Vector, U′::Matrix,
                     W::Matrix, Q̂::Matrix, T̂::Matrix, F)::Vector
    B = eltype(W)
    g = U′' * (rhs ./ d̂)
    z = F \ (-(B.(T̂) * (W * B.(g) .+ force)))
    return rhs ./ d̂ .+ (Q̂ * Float64.(z)) ./ sqrt.(d̂)
end

# What each row amplifies at the diagonal d̂ (all positive):
# 1/|1 − q̂ᵢᴴP̂q̂ᵢ|; and the factor, P̂ and I + Ŝ's factorization.
function amplification(U′::Matrix, W::Matrix, d̂::Vector)::NamedTuple
    B = eltype(W)
    Q̂, T̂, rung = CS.factorOf(U′ ./ sqrt.(d̂))
    k = size(T̂, 1)
    Ŝ = B.(T̂) * W * B.(T̂)'
    Ŝ = (Ŝ .+ Ŝ') ./ 2
    F = lu(Matrix{B}(I, k, k) .+ Ŝ)
    P̂ = F \ Ŝ
    P₁ = Float64.(P̂)
    α = [1 / abs(1 - real(dot(q, P₁, q))) for q in eachrow(Q̂)]
    return (; Q̂, T̂, P̂, F, α, rung)
end

# The raised diagonal for the bound τ: entries dᵢ ≤ 0 start at the largest
# entry; then, at most `sweeps` times, each row that is amplified beyond τ
# is raised by what it is amplified by, less one (to about what the columns
# hold it by, where they hold it alone), at most 2^40 a sweep.
function raisedDiagonal(U′::Matrix, W::Matrix, d::Vector, τ::Real;
                        sweeps::Integer = 4)::Tuple
    d̂ = copy(d)
    top = maximum(d)
    d̂[d .<= 0] .= top
    found = amplification(U′, W, d̂)
    for sweep in 1:sweeps
        over = findall(>(τ), found.α)
        isempty(over) && return d̂, found, sweep - 1
        d̂[over] .*= min.(found.α[over] .- 1, 2.0^40)
        found = amplification(U′, W, d̂)
    end
    return d̂, found, sweeps
end

# The solve by a raised diagonal: x and what was done. `exact`: the small
# systems in BigFloat, else in W's wide type.
function raisedSolve(U′::Matrix{T}, W::Matrix{TW}, f::Vector{TW}, d::Vector,
                     b::Vector, τ::Real; exact::Bool = false
                     )::NamedTuple where {T, TW}
    B = exact ? BigFloat : TW
    Wb, fb = B.(W), B.(f)
    d̂, found, sweeps = raisedDiagonal(U′, Wb, d, τ)
    (; Q̂, T̂, P̂, F) = found
    kept = findall(d̂ .!= d)
    x⁰ = raisedApply(b, fb, d̂, U′, Wb, Q̂, T̂, F)
    left = maximum(found.α)
    isempty(kept) && return (; x = x⁰, kept, left, sweeps, κK = 1.0)
    δ = d̂[kept] .- d[kept]
    scaled = B.(Q̂[kept, :]) ./ sqrt.(B.(d̂[kept]))
    K = Matrix(Diagonal(B.(d[kept]) ./ (B.(d̂[kept]) .* B.(δ)))) .+
        scaled * P̂ * scaled'
    K = (K .+ K') ./ 2
    y = K \ B.(x⁰[kept])
    rhs = copy(b)
    rhs[kept] .+= T.(y)
    x = raisedApply(rhs, fb, d̂, U′, Wb, Q̂, T̂, F)
    x[kept] .= T.(y ./ B.(δ))
    return (; x, kept, left, sweeps, κK = Float64(cond(Float64.(K))))
end

function measureRaised(q::Quadratic{Float64})::NamedTuple
    setprecision(BigFloat, BITS) do
        d, b = q.D.diag, q.b
        x, A = exactDense(q; bits = BITS)
        err(y) = y === nothing ? NaN : errorIn(y, x, Float64)
        form = CS.stackedForm(q)
        p = sortperm(real.(diag(form.W)); rev = true)
        U′, W, f = form.U′[:, p], form.W[p, p], form.f[p]
        cancel = Float64(maximum(abs, big.(b) ./ big.(d)) / maximum(abs, x))
        plain = compressedSolve(U′, W, f, d, b, Int[])
        record = (; m = size(U′, 2), cancel, amp = maximum(plain.amplified),
                  plain = err(plain.x))
        for τ in (2, 4, 16)
            wide, why = attempt(() -> raisedSolve(U′, W, f, d, b, τ))
            exact, _ = attempt(() -> raisedSolve(U′, W, f, d, b, τ;
                                                 exact = true))
            wide === nothing && println(stderr, "τ = $τ threw: ", why)
            names = Symbol.(["kept", "sweeps", "left", "κK", "exact",
                             "wide"] .* string(τ))
            record = merge(record, NamedTuple{Tuple(names)}(
                wide === nothing ? (-1, -1, NaN, NaN, NaN, NaN) :
                (length(wide.kept), wide.sweeps, wide.left, wide.κK,
                 exact === nothing ? NaN : err(exact.x), err(wide.x))))
        end
        package, _ = attempt(() -> solve(q))
        merge(record, (; package = package === nothing ? NaN :
                                   err(package.x)))
    end
end

function studyRaised(io::IO, seeds)::Nothing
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

        record, why = attempt(() -> measureRaised(program(kind, n, F, s,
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
    open(io -> studyRaised(io, seeds), ARGS[1], "w")
end
