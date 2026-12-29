# Where a spread diagonal costs the column factor its digits
# (experimental/columnFactor: the families' basis, then an orthonormal factor
# of its columns under D⁻¹): each program is solved with one piece after
# another made exact, beside what the basis and the factor say of the
# diagonal between them. From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/anatomy.jl OUT [SEEDS]
#
# One line a program to OUT. The programs: the families of
# experimental/familyForms/measure.jl's `grown(F; n)` on a diagonal that is
# flat (in [1, 2]), spread down (10^(−s·rand), as columnFactor/dSpread.jl's)
# or spread up (10^(s·rand)).
#
# The columns of a line:
#   κX        the condition number of X = D^(-1/2)U′ at unit columns
#   κN        that of N = Q_EᴴD⁻¹Q_E, Q_E an orthonormal basis of U′'s span in
#             the plain inner product: the diagonal's spread as the columns
#             see it (1 for a flat one)
#   lev       the largest row norm² of the exact Q (a row's leverage), and
#   lev>.5    the number of rows whose leverage is over a half
#   cancel    max|bᵢ/dᵢ| / max|xᵢ|: what x = D⁻¹b + … cancels
#   amp       max 1/(dᵢ(A⁻¹)ᵢᵢ): what eliminating row i through dᵢ amplifies
#   form      the error of the reduced form's exact solution (the basis's)
#   factor    the column factor as it is, no rounds, every entry divided by
#   rounds    the same with its rounds
#   exactQ    the factor exact (BigFloat), rounded once; the rest as it is
#   exactRest the factor as computed (Cholesky QR twice); the small system
#             and x exact for it (K = I taken)
#   withK     the same with K = QᴴQ exact in the identity's place
#   wideX     the factor and z as computed, x summed exactly
#   package   solve(q)
# Errors are ‖x̂ − x‖/(ε‖x‖) against the quadratic as stored.
include(joinpath(@__DIR__, "..", "columnFactor", "cases.jl"))
include(joinpath(@__DIR__, "..", "columnFactor", "columnSolve.jl"))
using GenericLinearAlgebra
using .ColumnSolve: ColumnSolve, columnSolve
const CS = ColumnSolve

const BITS = 320

# The families of `grown(F; n)` (seed) on a diagonal of the kind named.
function program(kind::Symbol, n::Int, F::Int, s::Real, seed::Int)::Quadratic
    rng = Xoshiro(seed)
    g = only(grown(F; n)(rng).lowRank)
    d = kind === :down ? 10.0 .^ (-s .* rand(rng, n)) :
        kind === :up ? 10.0 .^ (s .* rand(rng, n)) : 1 .+ rand(rng, n)
    return Quadratic{Float64}(n; b = randn(rng, n), D = Diagonal(d),
                              lowRank = [g])
end

# The exact solution for a factor (Q, T̂) as given (any matrices): of
# (I + SK)z = −T̂(Wg + f), S = T̂WT̂ᴴ, g = U′ᴴD⁻¹b, and x = D⁻¹b + D^(-1/2)Qz,
# every operation in BigFloat; K the identity, or QᴴQ.
function exactFor(Q::Matrix, T̂::Matrix, U′::Matrix, W::Matrix, f::Vector,
                  d::Vector, b::Vector; gram::Bool)::Vector{BigFloat}
    Qb, Tb, Wb, fb = big.(Q), big.(T̂), big.(W), big.(f)
    db, bb = big.(d), big.(b)
    g = big.(U′)' * (bb ./ db)
    S = Tb * Wb * Tb'
    K = gram ? Qb' * Qb : Matrix{BigFloat}(I, size(S)...)
    z = (I + S * K) \ (-(Tb * (Wb * g .+ fb)))
    return bb ./ db .+ (Qb * z) ./ sqrt.(db)
end

function measure(q::Quadratic{Float64})::NamedTuple
    setprecision(BigFloat, BITS) do
        d, b = q.D.diag, q.b
        x, A = exactDense(q; bits = BITS)
        err(y) = y === nothing ? NaN : errorIn(y, x, Float64)
        form = CS.stackedForm(q)
        p = sortperm(real.(diag(form.W)); rev = true)
        U′, W, f = form.U′[:, p], form.W[p, p], form.f[p]
        m = size(U′, 2)
        X = U′ ./ sqrt.(d)
        # What the two pieces say of the diagonal.
        unit = X .* transpose(CS.columnUnits(X))
        σ = svdvals(big.(unit))
        QE = Matrix(qr(big.(U′)).Q)[:, 1:m]
        σN = svdvals(QE ./ sqrt.(big.(d)))
        Qx = Matrix(qr(big.(X)).Q)[:, 1:m]
        leverage = Float64.(vec(sum(abs2, Qx; dims = 2)))
        inverse = inv(A)
        amp = maximum(Float64(1 / (big(d[i]) * inverse[i, i]))
                      for i in eachindex(d))
        cancel = Float64(maximum(abs, big.(b) ./ big.(d)) / maximum(abs, x))
        # The reduced form, exact after the basis.
        formX = (Matrix{BigFloat}(Diagonal(big.(d))) .+
                 big.(U′) * big.(W) * big.(U′)') \
                (big.(b) .- big.(U′) * big.(f))
        off = 1e-300
        plain, _ = attempt(() -> columnSolve(q; count = false, rounds = 0,
                                             smallDiagonal = off))
        rounds, _ = attempt(() -> columnSolve(q; count = false,
                                              smallDiagonal = off))
        # The factor exact, rounded once.
        Fb = qr(big.(X))
        Qe, Te = Float64.(Matrix(Fb.Q)[:, 1:m]), Float64.(Fb.R[1:m, :])
        exactQ, _ = attempt(() -> first(CS.formSolve(d, b, U′, W, f, Qe, Te,
                                                     nothing, nothing)))
        # The factor as computed.
        Q, T̂, rung = CS.factorOf(X)
        square = size(T̂, 1) == size(T̂, 2) == m
        exactRest = square ? exactFor(Q, T̂, U′, W, f, d, b; gram = false) :
                             nothing
        withK = square ? exactFor(Q, T̂, U′, W, f, d, b; gram = true) :
                         nothing
        TW = eltype(W)
        g = U′' * (b ./ d)
        v = -(TW.(T̂) * (W * TW.(g) .+ f))
        z, path, _ = CS.smallSolve(T̂, W, v, nothing)
        wideX = z === nothing ? nothing :
                big.(b) ./ big.(d) .+ (big.(Q) * big.(z)) ./ sqrt.(big.(d))
        package, _ = attempt(() -> solve(q))
        (; m, rung, path,
         κX = Float64(σ[1] / σ[end]), κN = Float64((σN[1] / σN[end])^2),
         lev = maximum(leverage), levHalf = count(>(0.5), leverage),
         cancel, amp,
         form = err(formX),
         factor = plain === nothing ? NaN : err(plain.x),
         rounds = rounds === nothing ? NaN : err(rounds.x),
         roundsKept = rounds === nothing ? -1 : rounds.done.rounds,
         exactQ = err(exactQ), exactRest = err(exactRest),
         withK = err(withK), wideX = err(wideX),
         package = package === nothing ? NaN : err(package.x))
    end
end

shown(v)::String = v isa AbstractFloat ? @sprintf("%.3g", v) : string(v)

function study(io::IO, seeds)::Nothing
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

        record, why = attempt(() -> measure(program(kind, n, F, s, seed)))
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
    open(io -> study(io, seeds), ARGS[1], "w")
end
