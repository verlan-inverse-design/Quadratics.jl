# What the proposal's pieces cost beside the package's solve, in one process
# (developer notes §9's sizes: 32 columns of 1000 rows, 100 of 20 000, 300
# of 4000), on `grown(F; n)` programs of those sizes. From the repository's
# root:
#
#     julia --project=ENV experimental/columnFactor/cost.jl [SIZES...]
#
# with SIZES of the form n:F (default 1000:12 20000:38 4000:115). Times are
# the least of a few calls, in ms, on whatever cores the process has: read
# them as ratios within a line.
include(joinpath(@__DIR__, "references.jl"))
using Quadratics: _addTwiceTimes!

function best(f::Function; reps::Integer = 5)::Float64
    f()
    return 1000 * minimum(_ -> @elapsed(f()), 1:reps)
end

# S = T̂WT̂ᴴ for T̂ in the working precision and W in two words, by the
# package's kernel for products in twice the precision (`_addTwiceTimes!`):
# Y = T̂W, then S = (T̂Yᴴ)ᴴ.
function congruence(T̂::Matrix{Float64}, W::Matrix{Double64}
                    )::Matrix{Double64}
    k, m = size(T̂)
    Y = zeros(Double64, k, m)
    _addTwiceTimes!(Y, T̂, W)
    Z = zeros(Double64, k, k)
    _addTwiceTimes!(Z, T̂, Matrix(Y'))
    return Matrix(Z')
end

# W = R̃CR̃ᴴ with R̃ = R + R_low in two words and C stored in the working
# precision: R C Rᴴ by the kernel in two words, the terms with R_low once,
# in the working precision (they are the low words' size).
function coreWide(R̃::Matrix{Double64}, C::Matrix{Float64})::Matrix{Double64}
    R = getfield.(R̃, :hi)
    Rlow = getfield.(R̃, :lo)
    m, r = size(R)
    Y = zeros(Double64, r, m)
    _addTwiceTimes!(Y, C, Matrix{Double64}(R'))      # C Rᴴ
    W = zeros(Double64, m, m)
    _addTwiceTimes!(W, R, Y)                           # R C Rᴴ
    cross = Rlow * (C * R')
    return W .+ Double64.(cross .+ cross')
end

function costLine(n::Int, F::Int; seed::Int = 1)::Nothing
    q = grown(F; n)(Xoshiro(seed))
    d, b = q.D.diag, q.b
    form = reducedForm(q)
    m, r = size(form.U′, 2), form.r
    W, f = wideCore(form, Double64)
    sd = sqrt.(d)
    X = form.U′ ./ sd
    times = Pair{String, Float64}[]
    add!(name, ms) = push!(times, name => ms)
    add!("solve(q)", best(() -> solve(q); reps = 3))
    add!("solve(q), no refinement", best(() -> rawSolve(q); reps = 3))
    add!("the basis (_solvedForm)", best(() -> _solvedForm(q); reps = 3))
    add!("the proposal's basis (reducedForm)", best(() -> reducedForm(q);
                                                      reps = 3))
    # Over the rows.
    add!("one Gram matrix XᴴX", best(() -> X' * X))
    add!("Cholesky QR, two passes", best(() -> ColumnFactor.cholQR(X)))
    add!("Householder, Q formed", best(() -> ColumnFactor.householderQR(X)))
    factor = something(ColumnFactor.cholQR(X), ColumnFactor.householderQR(X))
    Qf, T̂ = factor
    add!("g = U′ᴴD⁻¹b and x from z", best(() -> (form.U′' * (b ./ d),
                                                  b ./ d .+
                                                  (Qf * ones(size(Qf, 2))) ./
                                                  sd)))
    # The small space in two words.
    add!("W = R̃CR̃ᴴ, generic Double64", best(() -> wideCore(form, Double64);
                                              reps = 2))
    add!("W = R̃CR̃ᴴ, by the kernel", best(() -> coreWide(form.R̃, form.C)))
    T̂w = Double64.(T̂)
    add!("S = T̂WT̂ᴴ, generic Double64", best(() -> T̂w * W * T̂w'; reps = 2))
    add!("S = T̂WT̂ᴴ, by the kernel", best(() -> congruence(T̂, W)))
    S = congruence(T̂, W)
    k = size(S, 1)
    M = Matrix{Double64}(I, k, k) .+ (S .+ S') ./ 2
    add!("Cholesky of I + S, Double64", best(() -> cholesky(Hermitian(M);
                                                            check = false);
                                              reps = 2))
    add!("LU of I + S, Double64", best(() -> lu(M); reps = 2))
    # The small space in the working precision, refined by products in two
    # words.
    R = getfield.(form.R̃, :hi)
    add!("fl(W) = RCRᴴ, Float64", best(() -> R * form.C * R'))
    W₁ = R * form.C * R'
    add!("fl(S) = T̂ fl(W) T̂ᴴ, Float64", best(() -> T̂ * W₁ * T̂'))
    M₁ = Matrix{Float64}(I, k, k) .+ T̂ * W₁ * T̂'
    M₁ = (M₁ .+ M₁') ./ 2
    add!("Cholesky of I + S, Float64", best(() -> cholesky(Hermitian(M₁);
                                                           check = false)))
    z = Double64.(randn(Xoshiro(2), k))
    # (I + S)z by products with T̂ and W (as the refinement and GMRES of
    # proposalSolve take it): generic Double64, and with the kernel for the
    # two products with T̂ (Float64 times two words).
    apply(y) = y .+ T̂w * (W * (T̂w' * y))
    T̂ᴴ = Matrix(T̂')
    function applyKernel(y::Vector{Double64})::Vector{Double64}
        u = zeros(Double64, size(T̂, 2), 1)
        _addTwiceTimes!(u, T̂ᴴ, reshape(y, :, 1))
        w = zeros(Double64, k, 1)
        _addTwiceTimes!(w, T̂, W * u)
        return y .+ vec(w)
    end
    add!("a residual (I + S)z by products, Double64", best(() -> apply(z)))
    add!("a residual by products, T̂ by the kernel",
         best(() -> applyKernel(z)))
    F₁ = cholesky(Hermitian(M₁); check = false)
    add!("a step: residual (kernel) and Float64 solve",
         best(() -> F₁ \ Float64.(applyKernel(z))))
    # One step of GMRES beyond the residual and the preconditioner: the
    # Gram–Schmidt against j earlier vectors, here j = 10, in Double64.
    V = [Double64.(randn(Xoshiro(3 + i), k)) for i in 1:10]
    function orthogonalize(w::Vector{Double64})::Vector{Double64}
        for v in V
            w = w .- dot(v, w) .* v
        end
        return w
    end
    add!("GMRES's Gram–Schmidt against 10 vectors, Double64",
         best(() -> orthogonalize(z)))
    # Whole paths of the small space, the factor's and W's costs aside: the
    # system in two words (S by the kernel, Cholesky, solve), and the
    # Float64 factorization refined twice by products.
    v = Double64.(randn(Xoshiro(4), k))
    add!("path: S, Cholesky and solve in Double64",
         best(() -> (Sk = congruence(T̂, W);
                     cholesky(Hermitian(Matrix{Double64}(I, k, k) .+
                                        (Sk .+ Sk') ./ 2);
                              check = false) \ v); reps = 2))
    function refinedPath(steps::Integer)::Vector{Double64}
        Sf = T̂ * W₁ * T̂'
        Fr = cholesky(Hermitian(Matrix{Float64}(I, k, k) .+ (Sf .+ Sf') ./ 2);
                      check = false)
        y = Double64.(Fr \ Float64.(v))
        for _ in 1:steps
            y = y .+ Double64.(Fr \ Float64.(v .- applyKernel(y)))
        end
        return y
    end
    add!("path: fl(S), Float64 Cholesky, two steps", best(() ->
                                                          refinedPath(2)))
    # The prototype's whole solve after the basis (its products generic
    # Double64, the kernel unused: an upper bound).
    add!("proposalSolve, CholQR2, wide small system",
         best(() -> proposalSolve(form, d, b, W, f; factor = :cholQR2);
              reps = 2))
    add!("proposalSolve, CholQR2, refined by products",
         best(() -> proposalSolve(form, d, b, W, f; factor = :cholQR2,
                                  small = :refined, formed = false); reps = 2))
    @printf("\n%d rows, %d families: %d stored columns, %d reduced %s\n",
            n, F, r, m, "($(form.remainders) remainders)")
    reference = times[1].second
    for (name, ms) in times
        @printf("  %-44s %10.3f ms  %8.3f × solve(q)\n", name, ms,
                ms / reference)
    end
    flush(stdout)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    wanted = isempty(ARGS) ? ["1000:12", "20000:38", "4000:115"] : ARGS
    println("threads: Julia ", Threads.nthreads(), ", BLAS ",
            LinearAlgebra.BLAS.get_num_threads(), "; times in ms, the least ",
            "of a few calls")
    for s in wanted
        n, F = parse.(Int, split(s, ':'))
        costLine(n, F)
    end
end
