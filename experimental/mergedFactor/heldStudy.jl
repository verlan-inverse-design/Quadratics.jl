# The factor held with the basis, and one Gram matrix at a point: a first
# check of what it keeps, before the solver proper. From the repository's
# root:
#
#     julia --project=ENV experimental/mergedFactor/heldStudy.jl OUT [SEEDS]
#
# Made once of the columns alone, U′ = Q_E T_E in the plain inner product
# (Q_E orthonormal). At a point with the (raised) diagonal d̂, one Gram
# matrix N = Q_EᴴD̂⁻¹Q_E and its Cholesky factor N = T_DᴴT_D give
# X̂ = D̂^(-1/2)U′ = Q̂T̂ with T̂ = T_D T_E and Q̂ = D̂^(-1/2)Q_E T_D⁻¹, which
# is not formed: a product with Q̂ is one with Q_E and a small solve. Beside
# it the factor made at the point (Cholesky QR twice of X̂: two Gram matrices
# and two recombinations over the rows), and what N says of the diagonal on
# the columns: κN, its condition number.
#
# Columns: the kinds; κN at the diagonal as given and as raised (τ = 16);
# the errors of the plain solve (nothing raised) and of the raised one with
# each factor.
include(joinpath(@__DIR__, "raisedStudy.jl"))

# The factor of X̂ = D̂^(-1/2)U′ from the held one of U′ and one Gram
# matrix at the point; Q̂ is formed here for the measurement only.
function heldFactor(QE::Matrix, TE::Matrix, d̂::Vector;
                    second::Bool = false)::Tuple
    N = QE' * (QE ./ d̂)
    F = cholesky(Hermitian((N .+ N') ./ 2); check = false)
    issuccess(F) || return nothing
    TD = Matrix(F.U)
    Q̂ = (QE ./ sqrt.(d̂)) / UpperTriangular(TD)
    if second
        G = Q̂' * Q̂
        F₂ = cholesky(Hermitian((G .+ G') ./ 2); check = false)
        issuccess(F₂) || return nothing
        Q̂ = Q̂ / F₂.U
        TD = F₂.U * TD
    end
    return Q̂, TD * TE, cond(N)
end

# `amplification` (raisedStudy.jl) with the factor given.
function amplificationWith(Q̂::Matrix, T̂::Matrix, W::Matrix)::NamedTuple
    B = eltype(W)
    k = size(T̂, 1)
    Ŝ = B.(T̂) * W * B.(T̂)'
    Ŝ = (Ŝ .+ Ŝ') ./ 2
    F = lu(Matrix{B}(I, k, k) .+ Ŝ)
    P̂ = F \ Ŝ
    P₁ = Float64.(P̂)
    α = [1 / abs(1 - real(dot(q, P₁, q))) for q in eachrow(Q̂)]
    return (; Q̂, T̂, P̂, F, α)
end

# `raisedSolve` with the factor made by `make(d̂)` at each raised diagonal.
function raisedSolveWith(make, U′::Matrix{T}, W::Matrix{TW}, f::Vector{TW},
                         d::Vector, b::Vector, τ::Real; sweeps::Integer = 4
                         )::Union{Nothing, NamedTuple} where {T, TW}
    d̂ = copy(d)
    d̂[d .<= 0] .= maximum(d)
    made = make(d̂)
    made === nothing && return nothing
    found = amplificationWith(made[1], made[2], W)
    done = 0
    for sweep in 1:sweeps
        τ == Inf && break
        over = findall(>(τ), found.α)
        isempty(over) && break
        d̂[over] .*= min.(found.α[over] .- 1, 2.0^40)
        made = make(d̂)
        made === nothing && return nothing
        found = amplificationWith(made[1], made[2], W)
        done = sweep
    end
    (; Q̂, T̂, P̂, F) = found
    kept = findall(d̂ .!= d)
    x⁰ = raisedApply(b, f, d̂, U′, W, Q̂, T̂, F)
    isempty(kept) && return (; x = x⁰, kept, sweeps = done)
    δ = d̂[kept] .- d[kept]
    scaled = TW.(Q̂[kept, :]) ./ sqrt.(TW.(d̂[kept]))
    K = Matrix(Diagonal(TW.(d[kept]) ./ (TW.(d̂[kept]) .* TW.(δ)))) .+
        scaled * P̂ * scaled'
    y = ((K .+ K') ./ 2) \ TW.(x⁰[kept])
    rhs = copy(b)
    rhs[kept] .+= T.(y)
    x = raisedApply(rhs, f, d̂, U′, W, Q̂, T̂, F)
    x[kept] .= T.(y ./ TW.(δ))
    return (; x, kept, sweeps = done)
end

function measureHeld(q::Quadratic{Float64})::NamedTuple
    setprecision(BigFloat, BITS) do
        d, b = q.D.diag, q.b
        x, A = exactDense(q; bits = BITS)
        err(found) = found === nothing ? NaN : errorIn(found.x, x, Float64)
        form = CS.stackedForm(q)
        p = sortperm(real.(diag(form.W)); rev = true)
        U′, W, f = form.U′[:, p], form.W[p, p], form.f[p]
        held = CS.cholQR(U′, 2)
        held === nothing && error("the held factor: no Cholesky QR")
        QE, TE = held
        κE = cond(U′ .* transpose(CS.columnUnits(U′)))
        point(d̂) = (found = CS.factorOf(U′ ./ sqrt.(d̂));
                    size(found[2], 1) == size(U′, 2) ?
                    (found[1], found[2]) : nothing)
        one(d̂) = heldFactor(QE, TE, d̂)
        two(d̂) = heldFactor(QE, TE, d̂; second = true)
        κN = one(d) === nothing ? Inf : one(d)[3]
        run(make, τ) = first(attempt(() -> raisedSolveWith(make, U′, W, f,
                                                           d, b, τ)))
        raised = run(point, 16)
        d̂ = copy(d)
        raised === nothing || (d̂[raised.kept] .= NaN)
        record = (; m = size(U′, 2), κE, κN,
                  plainPoint = err(run(point, Inf)),
                  plainHeld1 = err(run(one, Inf)),
                  plainHeld2 = err(run(two, Inf)),
                  kept = raised === nothing ? -1 : length(raised.kept),
                  raisedPoint = err(raised),
                  raisedHeld1 = err(run(one, 16)),
                  raisedHeld2 = err(run(two, 16)))
        package, _ = attempt(() -> solve(q))
        merge(record, (; package = package === nothing ? NaN :
                                   errorIn(package.x, x, Float64)))
    end
end

function studyHeld(io::IO, seeds)::Nothing
    first_ = true
    for (kind, n, F, s) in ((:flat, 32, 8, 0), (:flat, 64, 16, 0),
                            (:flat, 256, 8, 0),
                            (:down, 32, 8, 2), (:down, 32, 8, 4),
                            (:down, 32, 8, 8), (:down, 32, 8, 16),
                            (:down, 64, 16, 2), (:down, 64, 16, 4),
                            (:down, 64, 16, 8), (:down, 64, 16, 16),
                            (:up, 32, 8, 8), (:up, 64, 16, 8),
                            (:down, 256, 8, 2), (:down, 256, 8, 4),
                            (:down, 256, 8, 8), (:down, 256, 8, 16)),
        seed in seeds

        record, why = attempt(() -> measureHeld(program(kind, n, F, s,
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
    open(io -> studyHeld(io, seeds), ARGS[1], "w")
end
