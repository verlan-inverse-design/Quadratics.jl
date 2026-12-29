# The nine lines of the developer notes' table "As the families grow in
# number" (basisYardstick.jl's programs, `grown(F; n)` of measure.jl in its
# default mode), each program solved by the package, by the earlier
# prototypes and by the proposal on the package's basis, with the stages
# apart and the program's own sensitivity. From the repository's root:
#
#     julia --project=ENV experimental/columnFactor/lines.jl n F FIRST LAST OUT
#
# writes one line a program to OUT (tab-separated, a header first): the
# errors of x in ε‖x‖ against the exact solution of the quadratic as stored
# (BigFloat of 400 bits), and what each method did. `summary.jl` reads them.
include(joinpath(@__DIR__, "references.jl"))

# Everything measured of one program q: of one group, or of several (each
# on its basis, stacked on all rows, with no basis across groups).
function measureProgram(q::Quadratic{Float64})::NamedTuple
    x = exact(q)
    d, b = q.D.diag, q.b === nothing ? zeros(q.n) : q.b
    err(y) = y === nothing ? NaN : errorOf(y, x)
    timeIt(f) = (t = time(); y = f(); (y, time() - t))
    one = length(q.lowRank) == 1
    # The package.
    (now, tSolve) = timeIt(() -> solve(q))
    refined = haskey(now.details, :refinement)
    raw = rawSolve(q)
    secondFound, _ = attempt(() -> secondPass(q))
    second, condition = secondFound === nothing ? (nothing, NaN) :
                        secondFound
    forms, why1 = attempt(() -> solveForms(q).x)
    fast, why2 = attempt(() -> solveFast(formsSetup(q), q).x)
    # The package's basis, and the stages after it.
    form = one ? reducedForm(q) : stackedForm(q)
    m = size(form.U′, 2)
    exactForm = exactOnForm(form, d, b)
    noLow = exactOnForm(form, d, b; low = false).x
    solvedForm, why3 = attempt(() -> exact(_solvedForm(q)))
    σAll = sensitivity(exactForm, d, b; samples = 3, rng = Xoshiro(1))
    σU = sensitivity(exactForm, d, b; samples = 3, all = false,
                     rng = Xoshiro(2))
    # The proposal on that basis: W and f in the wide type.
    W, f = wideCore(form, Double64)
    # W and f rounded once to the working precision, and formed in it term
    # by term (R C Rᴴ and R C β with R alone, as the package's core is but
    # for its entries that cancel), each solved exactly after.
    roundedW = exactWith(form, d, b, Float64.(W), Float64.(f))
    R₁ = form.R₁
    W₁ = R₁ * form.C * R₁'
    f₁ = R₁ * (form.C * Float64.(form.β̃))
    form64 = exactWith(form, d, b, (W₁ .+ W₁') ./ 2, f₁)
    run(; options...) = proposalSolve(form, d, b, W, f; options...)
    house = run(; factor = :householder)
    houseX = run(; factor = :householder, xWide = true)
    chol2 = run(; factor = :cholQR2)
    chol1 = run(; factor = :cholQR1)
    rounded = run(; factor = :householder, small = :rounded)
    chol2Rounded = run(; factor = :cholQR2, small = :rounded)
    refFormed = run(; factor = :householder, small = :refined,
                    formed = true)
    refProducts = run(; factor = :householder, small = :refined,
                      formed = false)
    chol2Refined = run(; factor = :cholQR2, small = :refined,
                       formed = false)
    basisOrder = run(; factor = :householder, order = false)
    # The same on the stored columns, no basis (one group).
    onStored = nothing
    if one
        stored = storedForm(q)
        Ws, fs = wideCore(stored, Double64)
        onStored = proposalSolve(stored, d, b, Ws, fs;
                                 factor = :householder).x
    end
    # The condition number of the reduced columns at unit norms under D⁻¹.
    X = form.U′ ./ sqrt.(abs.(d[form.rows]))
    X .*= transpose(ColumnFactor.columnUnits(X))
    s = svdvals(X)
    κ = s[1] / s[min(size(X)...)]
    counts = countsOf(q, d, chol2.done === :solved ? chol2 : house, W)
    return (; r = form.r, m, kept = form.kept, remainders = form.remainders,
            folded = form.folded, κ, condition, refined,
            solve = err(now.x), raw = err(raw), second = err(second),
            forms = err(forms), fast = err(fast),
            exactForm = err(Float64.(exactForm.x)),
            noLow = err(Float64.(noLow)),
            solvedForm = solvedForm === nothing ? NaN :
                         err(Float64.(solvedForm)),
            roundedW = err(Float64.(roundedW)), form64 = err(Float64.(form64)),
            σAll, σU,
            house = err(house.x), houseX = err(houseX.x),
            chol2 = err(chol2.x), chol1 = err(chol1.x),
            rounded = err(rounded.x), chol2Rounded = err(chol2Rounded.x),
            refFormed = err(refFormed.x), refFormedIt = refFormed.iterations,
            refProducts = err(refProducts.x),
            refProductsIt = refProducts.iterations,
            chol2Refined = err(chol2Refined.x),
            chol2RefinedIt = chol2Refined.iterations,
            basisOrder = err(basisOrder.x), stored = err(onStored),
            negatives = counts.exact, packageCount = something(
                now.negativeCount, -1),
            smallCount = counts.small, smallUnresolved = counts.unresolved,
            negativeD = count(<(0), d),
            tSolve, notes = join(filter(!isempty, [why1, why2, why3]), "; "))
end

# The counts of negative eigenvalues of q's A: exact (the signs of the
# pivots of LDLᴴ without pivoting, in BigFloat of 256 bits), and the
# proposal's from the small system of `solved` (proposalSolve's result) in
# two words: the inertia of I + S for D ≻ 0, and otherwise, with S = MΔMᴴ
# and K = QᴴJQ, i₋(J) + i₊(Δ⁻¹ + MᴴKM) − i₊(Δ) (Haynsworth); with the
# count of values that the wide elimination left unresolved.
function countsOf(q::Quadratic, d::AbstractVector, solved::NamedTuple,
                  W::AbstractMatrix)::NamedTuple
    A = setprecision(BigFloat, 256) do
        M = Matrix{BigFloat}(Diagonal(big.(d)))
        for g in q.lowRank
            rows = rowsOf(q.layout.sizes, g.support)
            M[rows, rows] .+= big.(g.U) * big.(g.C) * big.(g.U)'
        end
        (M .+ M') ./ 2
    end
    exactCount = setprecision(BigFloat, 256) do
        M = copy(A)
        n = size(M, 1)
        negatives = 0
        for k in 1:n
            p = M[k, k]
            negatives += p < 0
            for j in k+1:n
                l = M[j, k] / p
                for i in k+1:n
                    M[i, j] -= M[i, k] * l
                end
            end
        end
        negatives
    end
    solved.done === :solved || return (exact = exactCount, small = -1,
                                       unresolved = -1)
    TW = eltype(W)
    S = (solved.S .+ solved.S') ./ 2
    k = size(S, 1)
    tolerance = 100 * eps(real(TW))
    if !solved.indefinite
        Λ, _ = Quadratics._pivotedFactor(Matrix{TW}(I, k, k) .+ S,
                                         tolerance)
        return (exact = exactCount, small = count(<(0), Λ),
                unresolved = k - length(Λ))
    end
    Δ, M = Quadratics._pivotedFactor(S, tolerance)
    G = Diagonal(inv.(Δ)) .+ M' * TW.(solved.K) * M
    Γ, _ = Quadratics._pivotedFactor((G .+ G') ./ 2, tolerance)
    return (exact = exactCount,
            small = count(<(0), d) + count(>(0), Γ) - count(>(0), Δ),
            unresolved = (k - length(Δ)) + (length(Δ) - length(Γ)))
end

function measureLine(n::Int, F::Int, seeds, out::String)::Nothing
    open(out, "a") do io
        for seed in seeds
            q = grown(F; n)(Xoshiro(seed))
            t = time()
            record = measureProgram(q)
            if position(io) == 0
                println(io, join(["n", "F", "seed", string.(keys(record))...,
                                  "seconds"], '\t'))
            end
            row = [n, F, seed, values(record)...,
                   round(time() - t; digits = 2)]
            println(io, join([v isa AbstractFloat ? @sprintf("%.4g", v) :
                              string(v) for v in row], '\t'))
            flush(io)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    n, F, first_, last_ = parse.(Int, ARGS[1:4])
    measureLine(n, F, first_:last_, ARGS[5])
end
