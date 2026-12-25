# Randomized stress campaigns against exact references (developer notes §9,
# "The audit of 2026-12-07"). Small random quadratics with the hard features
# at once (graded and zero diagonals, diagonal parts with offsets, parallel,
# opposite, graded and partly zero factor columns, cores that are singular,
# indefinite, graded or products, couplings between blocks, scales from
# 10⁻¹⁰⁰ to 10¹⁰⁰), the same on mixed real and complex quadratics, with and
# without rule parts, subset-sum Lagrangians tuned to the wall, level one
# and level one lifted along a direction, a complex program lifted by the
# complex lift there too, and quadratics with rule parts.
# The references are independent of the package: the dense homogeneous
# matrix built from the stored parts by loops, in BigFloat (for mixed
# quadratics the realified one built from their data, denseMixed), and its
# exact eigenvalues and solves.
#
# Each campaign collects findings, and must find none: a failure prints them
# with their seeds, so that `stressProbe(seed, T; …)` reproduces one. The
# standard and debugging tiers run a dozen instances of each, a check that the
# campaigns themselves still run; the extended tier runs the audit's counts, on
# Julia 1.11 and later (`STRESS_EXTENDED`). Helpers (rnd, levelOne,
# ruleQuadratic, denseHomogeneous, denseRuleA, …) come from helpers.jl.

using Quadratics: LiftedFamily, DefinitionFamily, realified, Equalities

struct StressFinding
    kind::String
    seed::Int
    detail::String
end

# A finding's detail from a template whose conversions (%.3e, %.17g, %s) take
# the values in turn, numbers to the digits asked for (after the first one
# for e, in all for g): all of Printf that these messages need, which the
# tests do not depend on.
function detail(template::String, values...)
    specs = collect(eachmatch(r"%\.?(\d*)([egs])", template))
    length(specs) == length(values) || throw(ArgumentError(
        "$(length(specs)) conversions for $(length(values)) values"))
    text, position = "", 1
    for (spec, value) in zip(specs, values)
        digits = isempty(spec.captures[1]) ? 6 : parse(Int, spec.captures[1])
        sigdigits = max(digits + (spec.captures[2] == "e"), 1)
        shown = value isa Real ? string(round(Float64(value); sigdigits)) :
                string(value)
        text *= template[position:prevind(template, spec.offset)] * shown
        position = spec.offset + ncodeunits(spec.match)
    end
    return text * template[position:end]
end

# The findings of a campaign, by kind, with the seeds that reproduce them.
function printFindings(findings::Vector{StressFinding}, label)
    isempty(findings) && return nothing
    println("stress campaign \"", label, "\": ", length(findings), " findings")
    for kind in unique(f.kind for f in findings)
        these = filter(f -> f.kind == kind, findings)
        println("  ", kind, " (", length(these), "): seed ", these[1].seed,
                ": ", these[1].detail)
        length(these) > 1 && println(
            "      also seeds ", join([f.seed for f in these[2:min(end, 8)]],
                                      ", "))
    end
    return nothing
end

# Run `probe(seed)` over the seeds; a probe that throws is a finding.
function stressCampaign(probe, seeds)
    findings = StressFinding[]
    for seed in seeds
        try
            append!(findings, probe(seed))
        catch err
            push!(findings, StressFinding(
                "the probe threw", seed, first(sprint(showerror, err), 300)))
        end
    end
    return findings
end

# Most of a campaign's time is the compilation of its instances' structures,
# once more on a device, and Julia 1.10 takes about three times as long over
# it as the current release: there the extended tier keeps the default
# counts, so that CI's nightly job, the longest, stays inside its six hours.
const STRESS_EXTENDED = EXTENDED && VERSION >= v"1.11"

# Instances per campaign, and those whose operations also run on JLArrays.
const STRESS_COUNT = STRESS_EXTENDED ? 300 : 12
const STRESS_DEVICE_COUNT = STRESS_EXTENDED ? 300 : 3

# =============================================================================
# Random quadratics
# =============================================================================

function stressSizes(rng, n)
    K = rand(rng, 1:min(n, 4))
    cuts = sort(randperm(rng, n - 1)[1:K-1])
    return diff(vcat(0, cuts, n))
end

# A random quadratic on blocks of the given sizes, every part multiplied by
# `scale` where it enters A linearly. With `spread`, many groups on one or
# two blocks each and few couplings, so that the blocks fall into several
# chunks of a block plan (developer notes §6, "Block plans"); with `border`,
# drawn after the rest, one or two groups over three blocks or more and, on
# four blocks or more, three groups that share a block with one other block
# each, the border of a plan (§6, "The border"). With `equalities`, drawn
# last so that a seed's quadratic is the same without them, it is held to
# one or two equality groups (`stressEqualities`).
function stressQuadratic(rng, T, sizes; scale = 1.0, couple = true,
                         spread = false, border = false, equalities = false)
    n, K = sum(sizes), length(sizes)
    mode = rand(rng, 1:7)
    d = mode == 1 ? randn(rng, n) :
        mode == 2 ? abs.(randn(rng, n)) .+ 0.1 :
        mode == 3 ? 10.0 .^ (rand(rng, n) .* 16 .- 8) .*
                    rand(rng, [-1, 1, 1, 1], n) :
        mode == 4 ? [rand(rng) < 0.3 ? 0.0 : randn(rng) for _ in 1:n] :
        mode == 5 ? fill(randn(rng), n) :
        mode == 6 ? randn(rng, n) : nothing
    D = d === nothing ? nothing :
        mode == 6 ? [OffsetDiagonal(scale .* d, rnd(rng, T, n)),
                     OffsetDiagonal(scale .* abs.(randn(rng, n)),
                                    rnd(rng, T, n))] : scale .* d
    groups = LowRank[]
    function addGroup(support)
        rows = sum(sizes[support])
        r = rand(rng, 1:3)
        U = rnd(rng, T, rows, r)
        kind = rand(rng, 1:6)
        kind == 2 && r >= 2 && (U[:, 2] .= U[:, 1])
        kind == 3 && r >= 2 && (U[:, 2] .= .-U[:, 1])
        kind == 4 && (U .*= 10.0 .^ (rand(rng, 1, r) .* 12 .- 6))
        kind == 5 && (U[rand(rng, 1:rows), :] .= 0)
        M = rnd(rng, T, r, r)
        C = Matrix(M + M')
        core = rand(rng, 1:6)
        core == 2 && (C = Matrix{T}(Diagonal(randn(rng, r))))
        core == 3 && (v = rnd(rng, T, r); C = Matrix(Hermitian(v * v')))
        core == 4 && (C = C .* 10.0^(rand(rng) * 16 - 8))
        if core == 5 && r >= 2
            C = zeros(T, r, r)
            C[1, 2] = C[2, 1] = 0.5
            r == 3 && (C[3, 3] = randn(rng))
        end
        if core == 6 && r >= 2
            C = Matrix{T}(Diagonal(randn(rng, r)))
            C[2, 2] = -C[1, 1]
        end
        push!(groups, LowRank{T}(U, rnd(rng, T, r), scale .* C;
                                 support = length(support) == K ? nothing :
                                           support))
    end
    for _ in 1:rand(rng, spread ? (2:2K) : (0:3))
        addGroup(sort(unique(rand(rng, 1:K, rand(rng, 1:(spread ? 2 : K))))))
    end
    couplings = PointwiseCoupling[]
    if couple && K >= 2
        for k in 1:K, l in k+1:K
            rand(rng) < (spread ? 0.1 : 0.5) || continue
            m = rand(rng, 1:min(sizes[k], sizes[l]))
            rows = randperm(rng, sizes[k])[1:m]
            cols = randperm(rng, sizes[l])[1:m]
            push!(couplings, PointwiseCoupling(k, l, rows, cols,
                                               scale .* rnd(rng, T, m)))
        end
    end
    if border && K >= 3
        for _ in 1:rand(rng, 1:2)
            addGroup(sort(randperm(rng, K)[1:rand(rng, 3:K)]))
        end
        if K >= 4
            shared, others = rand(rng, 1:K), randperm(rng, K)
            for l in filter(!=(shared), others)[1:3]
                addGroup(sort([shared, l]))
            end
        end
    end
    c, b = randn(rng), rnd(rng, T, n)
    equalities && append!(groups, stressEqualities(rng, T, sizes))
    return Quadratic{T}(n; c, b, D,
                        lowRank = isempty(groups) ? nothing : groups,
                        blockSizes = sizes,
                        couplings = isempty(couplings) ? nothing : couplings)
end

# One or two equality groups on blocks of the given sizes, each on a random
# set of blocks with one or two columns, their offsets random or, one time
# in three, zero, and one time in three the columns graded over six orders;
# fewer than n columns in all, and independent: a group that would bring
# the smallest singular value of the columns, scaled to unit length, under
# 10⁻³ is left out, as the direct methods would refuse it.
function stressEqualities(rng, T, sizes)
    n, K = sum(sizes), length(sizes)
    starts = cumsum(sizes) .- sizes
    groups, F = LowRank[], zeros(T, n, 0)
    for _ in 1:rand(rng, 1:2)
        support = sort(unique(rand(rng, 1:K, rand(rng, 1:K))))
        rows = reduce(vcat, (starts[k] .+ (1:sizes[k]) for k in support))
        m = rand(rng, 1:2)
        U = rnd(rng, T, length(rows), m)
        rand(rng, 1:3) == 1 && (U .*= 10.0 .^ (rand(rng, 1, m) .* 6 .- 3))
        φ = rand(rng, 1:3) == 1 ? zeros(T, m) : rnd(rng, T, m)
        stacked = hcat(F, zeros(T, n, m))
        stacked[rows, end-m+1:end] .= U
        unit = stacked ./ transpose(norm.(eachcol(stacked)))
        (size(stacked, 2) < n && minimum(svdvals(unit)) >= 1e-3) || continue
        F = stacked
        push!(groups, Equalities(U, φ; support = length(support) == K ?
                                                 nothing : support))
    end
    return groups
end

# Whether |value − reference| ≤ 10³ε·magnitude, entrywise; a zero magnitude
# asks for exact agreement.
function stressClose(value, reference, magnitude, ε)
    difference = abs.(big.(Array(value)) .- reference)
    return all(difference .<= 1e3 .* ε .* magnitude)
end
stressClose(value::Number, reference::Number, magnitude::Number, ε) =
    abs(big(value) - reference) <= 1e3 * ε * magnitude

# The operations of a quadratic against its dense homogeneous matrix.
function foundationProbe!(findings, seed, rng, q, T)
    report(kind, detail = "") = push!(findings,
                                      StressFinding(kind, seed, detail))
    ε = eps(real(T))
    n, sizes = q.n, q.layout.sizes
    Q, M = denseHomogeneous(q)
    x, Y = rnd(rng, T, n), rnd(rng, T, n, 2)
    productsProbe!(report, seed, q, Q, M, x, Y)
    stressClose(constantTerm(q), real(Q[1, 1]), M[1, 1], ε) ||
        report("constantTerm")
    stressClose(linearTerm(q), Q[2:end, 1], M[2:end, 1], ε) ||
        report("linearTerm")
    stressClose(homogeneousMatrix(q), Q, M, ε) || report("homogeneousMatrix")
    # A second quadratic on the same blocks: sums, scaling, the trace inner
    # product.
    q₂ = stressQuadratic(rng, T, sizes)
    Q₂, M₂ = denseHomogeneous(q₂)
    α, β = randn(rng), randn(rng)
    S, MS = denseHomogeneous(weightedSum([α, β], [q, q₂]))
    stressClose(S, α .* Q .+ β .* Q₂, abs(α) .* M .+ abs(β) .* M₂ .+ MS, ε) ||
        report("weightedSum")
    S, MS = denseHomogeneous(Quadratics.scale(α, q))
    stressClose(S, α .* Q, abs(α) .* M .+ MS, ε) || report("scale")
    stressClose(traceInner(q, q₂), real(tr(Q * Q₂)), sum(M .* transpose(M₂)),
                ε) || report("traceInner")
    # Placed into a container with the blocks permuted.
    K = length(sizes)
    into = randperm(rng, K)
    containerSizes = zeros(Int, K)
    containerSizes[into] .= sizes
    placed = weightedSum([1.0], [place(q, into)];
                         blockSizes = containerSizes)
    starts = cumsum(containerSizes) .- containerSizes
    index = vcat(1, 1 .+ reduce(vcat, (starts[into[k]] .+ (1:sizes[k])
                                       for k in 1:K)))
    P, MP = denseHomogeneous(placed)
    stressClose(P[index, index], Q, M .+ MP[index, index], ε) ||
        report("place")
    return findings
end

# The pairings and products of q at the point x and the fields Y against its
# dense homogeneous matrix Q̂ with the magnitudes M: on the host, and for the
# first seeds on JLArrays too.
function productsProbe!(report, seed, q, Q, M, x, Y)
    T = eltype(x)
    ε = eps(real(T))
    F̂ = vcat(transpose(T[1, 0, 0]), hcat(x, Y))         # [x̂ ŷ₁ ŷ₂]
    Fb, Fa = big.(F̂), abs.(big.(F̂))
    column(k) = (real(Fb[:, k]' * Q * Fb[:, k]), Fa[:, k]' * M * Fa[:, k])
    value, magnitude = column(1)
    paired = value + column(2)[1] + column(3)[1]
    pairedMagnitude = magnitude + column(2)[2] + column(3)[2]
    devices = seed <= STRESS_DEVICE_COUNT ?
              (("the host", identity), ("JLArrays", z -> adapt(JLArray, z))) :
              (("the host", identity),)
    for (name, device) in devices
        qd, xd, Yd = device(q), device(x), device(Y)
        stressClose(evaluate(qd, xd), value, magnitude, ε) ||
            report("evaluate on $name")
        stressClose(pair(qd, xd, Yd), paired, pairedMagnitude, ε) ||
            report("pair on $name")
        stressClose(hPair(qd, lift(xd, Yd)), paired, pairedMagnitude, ε) ||
            report("hPair on $name")
        stressClose(applyA(qd, hcat(xd, Yd)), -Q[2:end, 2:end] * Fb[2:end, :],
                    M[2:end, 2:end] * Fa[2:end, :], ε) ||
            report("applyA on $name")
        Ĝ = hMul(qd, lift(xd, Yd))
        (stressClose(Ĝ.top, (Q*Fb)[1, :], (M*Fa)[1, :], ε) &&
         stressClose(Ĝ.body, (Q*Fb)[2:end, :], (M*Fa)[2:end, :], ε)) ||
            report("hMul on $name")
    end
    return nothing
end

# A quadratic's exact system and spectrum, in BigFloat from its dense
# reference: A and the right-hand side, the eigenvalues of A with its norm,
# the window τ = 10³ε‖A‖ within which an eigenvalue's sign is rounding, and
# the eigenvalues below it and within it. A count of negative eigenvalues is
# right to that resolution when it lies in negatives:negatives + ambiguous
# (`counted`): an eigenvalue within τ of zero, such as the exactly zero
# ones of a singular A, may be counted either way, and only then may the
# count be `nothing`, one that the direct methods could not certify
# (developer notes §6, "Certified counts").
exactSpectrum(q, T) = exactSpectrum(denseHomogeneous(q)[1], T)

# The same from a dense homogeneous matrix Q̂ (a matrix: the reference's).
function exactSpectrum(Q::AbstractMatrix, T)
    A, rhs = -Q[2:end, 2:end], Q[2:end, 1]
    λ = real.(hermitianEigen(JuliaBackend(), (A + A') / 2)[1])
    normA = maximum(abs, λ)
    τ = 1e3 * eps(real(T)) * max(normA, big(floatmin(Float64)))
    negatives, ambiguous = count(v -> v < -τ, λ), count(v -> abs(v) <= τ, λ)
    counted(count) = count === nothing ? ambiguous > 0 :
                     negatives <= count <= negatives + ambiguous
    return (; A, rhs, λ, normA, τ, negatives, ambiguous, counted)
end

# The solvers and definite checks of a quadratic against its exact system
# (`exactSpectrum`, which a caller that reads it too passes in), the direct
# ones on the block plan `plan` (the default's where none is given).
function solverProbe!(findings, seed, q, T; exact = exactSpectrum(q, T),
                      plan = nothing)
    report(kind, detail) = push!(findings, StressFinding(kind, seed, detail))
    (; A, rhs, λ, normA, τ, negatives, ambiguous, counted) = exact
    λmin = λ[1]
    ε = eps(real(T))
    bound = big(normBound(q))
    tiny = big(floatmin(Float64))
    bound >= normA * (1 - 1e-12) || report(
        "normBound below ‖A‖", detail("%.3e < %.3e", bound, normA))
    attempt(name, check) = try
        check()
    catch err
        report("$name threw", first(sprint(showerror, err), 200))
    end
    attempt("DirectEigen", () -> begin
        r = definiteCheck(q; method = DirectEigen(T), plan)
        lo, hi = big.(r.bracket)
        (lo <= λmin + τ && hi >= λmin - τ) || report(
            "DirectEigen's bracket misses λ_min",
            detail("(%.17g, %.17g), λ_min %.17g, ‖A‖ %.3e", r.bracket[1],
                     r.bracket[2], λmin, normA))
        counted(r.negativeCount) || report(
            "DirectEigen's negativeCount",
            "$(r.negativeCount) for $negatives (+$ambiguous unresolved)")
        r.status === :converged ||
            report("DirectEigen's status", string(r.status))
        w = big.(Array(r.w))
        residual = norm(A * w - big(r.λ) * w) / max(bound, tiny)
        residual <= 1e4 * ε + 10 * big(r.residual) || report(
            "DirectEigen's residual understated",
            detail("%.3e reported, %.3e", r.residual, residual))
    end)
    attempt("InertiaCount", () -> begin
        r = definiteCheck(q; method = InertiaCount(T), plan)
        r.status === :definite && λmin < -τ && report(
            "InertiaCount :definite with λ_min < 0", detail("%.3e", λmin))
        r.status === :notConcave && λmin > τ && report(
            "InertiaCount :notConcave with λ_min > 0", detail("%.3e", λmin))
        r.status === :notConcave && !counted(r.negativeCount) && report(
            "InertiaCount's negativeCount",
            "$(r.negativeCount) for $negatives (+$ambiguous unresolved)")
    end)
    condition = iszero(normA) ? big(Inf) :
                normA / max(minimum(abs, λ), tiny)
    attempt("DirectSolve", () -> begin
        r = solve(q; method = DirectSolve(T), plan)
        (r.negativeCount === nothing || counted(r.negativeCount)) || report(
            "DirectSolve's negativeCount",
            "$(r.negativeCount) for $negatives (+$ambiguous unresolved)")
        condition < 1e10 || return
        x = A \ rhs
        error = norm(big.(Array(r.x)) - x) / max(norm(x), big(1e-300))
        error <= 1e4 * ε * condition || report(
            "DirectSolve's error",
            detail("%.3e at condition %.3e, residual %.3e, :%s", error,
                     condition, r.residual, r.status))
        r.status === :singular && condition < 1e6 && report(
            "DirectSolve :singular at a modest condition",
            detail("%.3e", condition))
    end)
    resolvable = max(big(ε)^(2 // 3), 100ε) * bound
    # Lanczos's λ is a Rayleigh quotient from a product, which rounds at ε
    # times the magnitude of A's terms: where they cancel (A = 0 from columns
    # of opposite cores, say), that is far above ε‖A‖.
    product = 1e2 * ε * bound
    attempt("PreconditionedLanczos", () -> begin
        r = definiteCheck(q; method = PreconditionedLanczos(T))
        big(r.λ) >= λmin - τ - product || report(
            "Lanczos's λ below λ_min", detail("%.17g < %.17g", r.λ, λmin))
        r.status === :converged && big(r.λ) - λmin > 10 * resolvable &&
            report("Lanczos converged above λ_min",
                   detail("%.10g for %.10g, ‖A‖ %.3e", r.λ, λmin, normA))
        lo, hi = big.(r.bracket)
        (lo <= λmin + 10 * resolvable && hi >= λmin - τ - product) || report(
            "Lanczos's bracket misses λ_min",
            detail("(%.10g, %.10g) for %.10g, :%s", r.bracket[1],
                     r.bracket[2], λmin, r.status))
    end)
    attempt("ConjugateGradient", () -> begin
        r = solve(q; method = ConjugateGradient(T))
        if r.status === :negativeCurvature
            p = big.(Array(r.direction))
            real(dot(p, A * p)) < τ || report(
                "the direction of negative curvature has none",
                detail("%.3e", real(dot(p, A * p))))
            λmin < τ || report(
                "ConjugateGradient :negativeCurvature on a definite A",
                detail("λ_min %.3e", λmin))
        elseif r.status === :converged && condition < 1e6 && λmin > τ
            x = A \ rhs
            error = norm(big.(Array(r.x)) - x) / max(norm(x), big(1e-300))
            error <= 1e3 * condition * ε^(2 / 3) || report(
                "ConjugateGradient's error",
                detail("%.3e at condition %.3e", error, condition))
        end
    end)
    return findings
end

# The exact system of a quadratic held to equalities, on S: A and the
# right-hand side from the dense homogeneous matrix, the equalities' F and φ
# (`denseEqualities`), an orthonormal basis Z of S's directions, the
# eigenvalues λ of ZᴴAZ in ascending order, ‖A‖, and the tolerance and the
# counts of `exactSpectrum`, on the directions. `point()` solves the
# saddle-point system for the maximizer over S and gives it with the
# system's condition number in the 1-norm, the equalities' columns scaled
# to unit length (nothing where the restriction is singular to
# `floor`·‖A‖, 10⁻¹⁰ unless given).
function exactOnS(q, T)
    Q, _ = denseHomogeneous(q)
    F̂ = denseEqualities(q)
    A, rhs = -Q[2:end, 2:end], Q[2:end, 1]
    A = (A + A') / 2
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    n, m = size(F)
    Z = (qr(F).Q * Matrix{eltype(F)}(I, n, n))[:, m+1:n]
    restricted = Z' * A * Z
    λ = real.(hermitianEigen(JuliaBackend(),
                             (restricted + restricted') / 2)[1])
    normA = maximum(abs, real.(hermitianEigen(JuliaBackend(), A)[1]))
    τ = 1e3 * eps(real(T)) * max(normA, big(floatmin(Float64)))
    negatives, ambiguous = count(v -> v < -τ, λ), count(v -> abs(v) <= τ, λ)
    counted(count) = count === nothing ? ambiguous > 0 :
                     negatives <= count <= negatives + ambiguous
    function point(; floor = 1e-10)
        minimum(abs, λ) > floor * normA || return nothing
        scales = norm.(eachcol(F))
        Fs = F ./ transpose(scales)
        K = [A Fs; Fs' zeros(eltype(F), m, m)]
        x = (K \ [rhs; -φ ./ scales])[1:n]
        return (; x, condition = opnorm(K, 1) * opnorm(inv(K), 1))
    end
    return (; A, rhs, F, φ, Z, λ, normA, τ, negatives, ambiguous, counted,
            point)
end

# The solvers and definite checks of a quadratic held to equalities against
# its exact system on S (`exactOnS`), as `solverProbe!` has them on the
# whole space: the direct ones on the block plan `plan` (the default's
# where none is given), and those by products with the switches that hold
# a preconditioner or a congruence to S's directions (developer notes §7,
# "The preconditioner held to the directions", "Columns in the
# preconditioner", "Lanczos's congruence held"). A vector a method returns
# is checked to be a direction of S, to the rounding of its terms.
function heldSolverProbe!(findings, seed, q, T; exact = exactOnS(q, T),
                          plan = nothing)
    report(kind, detail) = push!(findings, StressFinding(kind, seed, detail))
    (; A, rhs, F, φ, Z, λ, normA, τ, negatives, ambiguous, counted) = exact
    λmin = λ[1]
    ε = eps(real(T))
    bound = big(normBound(q))
    tiny = big(floatmin(Float64))
    attempt(name, check) = try
        check()
    catch err
        report("$name threw", first(sprint(showerror, err), 200))
    end
    # (Against the columns' lengths times the vector's: entry by entry the
    # terms of a column on one row are themselves at rounding.)
    columnNorms = norm.(eachcol(F))
    function onDirections(name, w)
        off = maximum(abs.(F' * w) ./ max.(columnNorms .* norm(w), tiny))
        off <= 1e3 * ε ||
            report("$name's vector off S's directions", detail("%.3e", off))
    end
    attempt("DirectEigen", () -> begin
        r = definiteCheck(q; method = DirectEigen(T), plan)
        lo, hi = big.(r.bracket)
        (lo <= λmin + τ && hi >= λmin - τ) || report(
            "DirectEigen's bracket misses λ_min on S",
            detail("(%.17g, %.17g), λ_min %.17g, ‖A‖ %.3e", r.bracket[1],
                     r.bracket[2], λmin, normA))
        counted(r.negativeCount) || report(
            "DirectEigen's negativeCount on S",
            "$(r.negativeCount) for $negatives (+$ambiguous unresolved)")
        r.status === :converged ||
            report("DirectEigen's status", string(r.status))
        w = big.(Array(r.w))
        onDirections("DirectEigen", w)
        residual = norm(Z' * (A * w - big(r.λ) * w)) / max(bound, tiny)
        residual <= 1e4 * ε + 10 * big(r.residual) || report(
            "DirectEigen's residual on S understated",
            detail("%.3e reported, %.3e", r.residual, residual))
    end)
    attempt("InertiaCount", () -> begin
        r = definiteCheck(q; method = InertiaCount(T), plan)
        r.status === :definite && λmin < -τ && report(
            "InertiaCount :definite with λ_min < 0 on S",
            detail("%.3e", λmin))
        r.status === :notConcave && λmin > τ && report(
            "InertiaCount :notConcave with λ_min > 0 on S",
            detail("%.3e", λmin))
        r.status === :notConcave && !counted(r.negativeCount) && report(
            "InertiaCount's negativeCount on S",
            "$(r.negativeCount) for $negatives (+$ambiguous unresolved)")
    end)
    solved = exact.point()
    condition = solved === nothing ? big(Inf) : solved.condition
    function pointError(name, r, allowance)
        x = big.(Array(r.x))
        error = norm(x - solved.x) / max(norm(solved.x), big(1e-300))
        error <= allowance || report(
            "$name's error on S",
            detail("%.3e at condition %.3e, residual %.3e, :%s", error,
                     condition, r.residual, r.status))
        off = maximum(abs.(F' * x .+ φ) ./
                      max.(columnNorms .* norm(x) .+ abs.(φ), tiny))
        off <= 1e3 * ε ||
            report("$name's point off S", detail("%.3e", off))
    end
    attempt("DirectSolve", () -> begin
        r = solve(q; method = DirectSolve(T), plan)
        (r.negativeCount === nothing || counted(r.negativeCount)) || report(
            "DirectSolve's negativeCount on S",
            "$(r.negativeCount) for $negatives (+$ambiguous unresolved)")
        condition < 1e10 || return
        pointError("DirectSolve", r, 1e4 * ε * condition)
        r.status === :singular && condition < 1e6 && report(
            "DirectSolve :singular on S at a modest condition",
            detail("%.3e", condition))
    end)
    # (The restricted operator of a zero A is 1 on the equalities' span,
    # and its rounding that of 1.)
    scale = iszero(bound) ? one(bound) : bound
    resolvable = max(big(ε)^(2 // 3), 100ε) * scale
    product = 1e2 * ε * scale
    attempt("Lanczos", () -> begin
        r = definiteCheck(q; method = PreconditionedLanczos(T))
        big(r.λ) >= λmin - τ - product || report(
            "Lanczos's λ below λ_min on S",
            detail("%.17g < %.17g", r.λ, λmin))
        r.status === :converged && big(r.λ) - λmin > 10 * resolvable &&
            report("Lanczos converged above λ_min on S",
                   detail("%.10g for %.10g, ‖A‖ %.3e", r.λ, λmin, normA))
        lo, hi = big.(r.bracket)
        (lo <= λmin + 10 * resolvable && hi >= λmin - τ - product) ||
            report("Lanczos's bracket misses λ_min on S",
                   detail("(%.10g, %.10g) for %.10g, :%s", r.bracket[1],
                            r.bracket[2], λmin, r.status))
        r.w === nothing || onDirections("Lanczos", big.(Array(r.w)))
    end)
    for (name, method) in (
            ("ConjugateGradient", ConjugateGradient(T)),
            ("ConjugateGradient, columns", ConjugateGradient(
                T; preconditionerColumns = :positive)))
        attempt(name, () -> begin
            r = solve(q; method)
            if r.status === :negativeCurvature
                p = big.(Array(r.direction))
                onDirections(name, p)
                real(dot(p, A * p)) < τ || report(
                    "$name's direction of negative curvature has none",
                    detail("%.3e", real(dot(p, A * p))))
                λmin < τ || report(
                    "$name :negativeCurvature on an A definite on S",
                    detail("λ_min %.3e", λmin))
            elseif r.status === :converged && condition < 1e6 && λmin > τ
                pointError(name, r, 1e3 * condition * ε^(2 / 3))
            end
        end)
    end
    return findings
end

function stressProbe(seed, T; scale = 1.0, couple = true)
    rng = Xoshiro(seed)
    q = stressQuadratic(rng, T, stressSizes(rng, rand(rng, 1:10)); scale,
                        couple)
    findings = StressFinding[]
    foundationProbe!(findings, seed, rng, q, T)
    solverProbe!(findings, seed, q, T)
    return findings
end

# The same held to equalities (`stressEqualities`): the solvers and checks
# on S (`heldSolverProbe!`). A draw that leaves no equality (columns too
# near dependence) has nothing to probe.
function heldStressProbe(seed, T; scale = 1.0, couple = true)
    rng = Xoshiro(seed)
    q = stressQuadratic(rng, T, stressSizes(rng, rand(rng, 2:10)); scale,
                        couple, equalities = true)
    findings = StressFinding[]
    Quadratics._hasEqualities(q) && heldSolverProbe!(findings, seed, q, T)
    return findings
end

# (The standard and debugging tiers take half as many complex instances.)
@testset "stress: random quadratics, $label" for (label, T, options) in (
        ("Float64", Float64, (;)),
        ("ComplexF64", ComplexF64, (;)),
        ("Float64 scaled by 10¹⁰⁰", Float64, (; scale = 1e100)),
        ("Float64 scaled by 10⁻¹⁰⁰", Float64, (; scale = 1e-100)),
        ("ComplexF64 scaled by 10⁶⁰", ComplexF64, (; scale = 1e60)),
        ("Float64 without couplings", Float64, (; couple = false)))
    count = STRESS_EXTENDED || T <: Real ? STRESS_COUNT : STRESS_COUNT ÷ 2
    findings = stressCampaign(seed -> stressProbe(seed, T; options...),
                              1:count)
    printFindings(findings, label)
    @test isempty(findings)
end

@testset "stress: random quadratics held to equalities, $label" for
        (label, T, options) in (
            ("Float64", Float64, (;)),
            ("ComplexF64", ComplexF64, (;)),
            ("Float64 scaled by 10⁶⁰", Float64, (; scale = 1e60)),
            ("Float64 scaled by 10⁻⁶⁰", Float64, (; scale = 1e-60)),
            ("Float64 without couplings", Float64, (; couple = false)))
    count = STRESS_EXTENDED || T <: Real ? STRESS_COUNT : STRESS_COUNT ÷ 2
    findings = stressCampaign(seed -> heldStressProbe(seed, T; options...),
                              1:count)
    printFindings(findings, "held to equalities, " * label)
    @test isempty(findings)
end

# =============================================================================
# Mixed real and complex quadratics
# =============================================================================

# The mixed reference's random data (mixedReference.jl: every part in both
# fields, on coordinates and on rows) with the hard features of
# stressQuadratic: the diagonals graded over 16 decades, partly zero, of one
# value or definite; a group's columns parallel, opposite, graded or with a
# zero row, its core singular, graded, or indefinite with a zero diagonal;
# and every part that enters A linearly multiplied by `scale`.
function hardMixedData(rng, data, scale)
    mode = rand(rng, 1:5)
    hard(d) = mode == 1 ? 10.0 .^ (rand(rng, length(d)) .* 16 .- 8) .*
                          rand(rng, [-1, 1, 1, 1], length(d)) :
              mode == 2 ? [rand(rng) < 0.3 ? 0.0 : v for v in d] :
              mode == 3 ? fill(d[1], length(d)) :
              mode == 4 ? abs.(d) .+ 0.1 : d
    function hardGroup(g)
        U, C, r = copy(g.U), copy(g.C), size(g.U, 2)
        kind = rand(rng, 1:6)
        kind == 2 && r >= 2 && (U[:, 2] .= U[:, 1])
        kind == 3 && r >= 2 && (U[:, 2] .= .-U[:, 1])
        kind == 4 && (U .*= 10.0 .^ (rand(rng, 1, r) .* 12 .- 6))
        kind == 5 && (U[rand(rng, 1:size(U, 1)), :] .= 0)
        core = rand(rng, 1:5)
        core == 2 && (v = C[:, 1]; C = v * v')
        core == 3 && (C = C .* 10.0^(rand(rng) * 16 - 8))
        if core == 4 && r >= 2
            C = zero(C)
            C[1, 2] = C[2, 1] = 0.5
        end
        return merge(g, (U = U, C = scale .* C))
    end
    scaled(parts) = parts === nothing ? nothing :
                    [merge(p, (d = scale .* hard(p.d),)) for p in parts]
    # A rule's blocks and improper part scaled; its ports, which enter A
    # twice, as they are.
    rules = [merge(rule, (Θ = scale .* rule.Θ,
                          K = rule.K === nothing ? nothing : scale .* rule.K))
             for rule in something(mixedPart(data, :rules), [])]
    return merge(data, (
        D = scale .* hard(data.D),
        DRows = data.DRows === nothing ? nothing : scale .* hard(data.DRows),
        offsets = scaled(data.offsets), offsetsRows = scaled(data.offsetsRows),
        groups = [hardGroup(g) for g in data.groups],
        groupsRows = [hardGroup(g) for g in data.groupsRows],
        couplings = [merge(x, (ξ = scale .* x.ξ,)) for x in data.couplings],
        rules = rules))
end

# The data with D equal on the two rows of each complex coordinate: a pair
# with a complex coordinate then takes the phases (developer notes §5),
# where unequal rows make the realification fall back to the plain
# structure.
function properRows(data)
    data.DRows === nothing && return data
    DRows = copy(data.DRows)
    for rows in mixedLayout(data).rows
        length(rows) == 2 && (DRows[rows[2]] = DRows[rows[1]])
    end
    return merge(data, (DRows = DRows,))
end

# The operations and the solvers of a mixed quadratic against the
# reference's realified homogeneous matrix (denseMixed), which is built from
# the data alone, and its exact spectrum: as for one field, with a second
# quadratic on the same blocks for the sum and the trace inner product.
# Every other seed with parts on the rows keeps D proper (`properRows`).
function mixedStressProbe(seed; scale = 1.0)
    rng = Xoshiro(seed)
    data = hardMixedData(rng, randomMixedData(rng; rows = isodd(seed)), scale)
    seed % 4 == 1 && (data = properRows(data))
    q = mixedQuadratic(data)
    Q, M = denseMixed(data)
    findings = StressFinding[]
    report(kind, detail = "") = push!(findings,
                                      StressFinding(kind, seed, detail))
    ε = eps(Float64)
    x, Y = randn(rng, q.n), randn(rng, q.n, 2)
    productsProbe!(report, seed, q, Q, M, x, Y)
    stressClose(constantTerm(q), Q[1, 1], M[1, 1], ε) ||
        report("constantTerm")
    stressClose(linearTerm(q), Q[2:end, 1], M[2:end, 1], ε) ||
        report("linearTerm")
    stressClose(homogeneousMatrix(q), Q, M, ε) || report("homogeneousMatrix")
    data₂ = hardMixedData(rng, randomMixedData(rng; sizes = data.sizes,
                                               fields = data.fields,
                                               rows = iseven(seed)), 1.0)
    q₂ = mixedQuadratic(data₂)
    Q₂, M₂ = denseMixed(data₂)
    α, β = randn(rng), randn(rng)
    stressClose(homogeneousMatrix(weightedSum([α, β], [q, q₂])),
                α .* Q .+ β .* Q₂, abs(α) .* M .+ abs(β) .* M₂, ε) ||
        report("weightedSum")
    stressClose(traceInner(q, q₂), sum(Q .* Q₂), sum(M .* M₂), ε) ||
        report("traceInner")
    solverProbe!(findings, seed, q, Float64; exact = exactSpectrum(Q, Float64))
    return findings
end

@testset "stress: mixed quadratics, $label" for (label, scale) in (
        ("unscaled", 1.0), ("scaled by 10¹⁰⁰", 1e100),
        ("scaled by 10⁻¹⁰⁰", 1e-100))
    findings = stressCampaign(seed -> mixedStressProbe(seed; scale),
                              1:STRESS_COUNT)
    printFindings(findings, "mixed quadratics, $label")
    @test isempty(findings)
end

# Mixed quadratics with rules (mixedReference.jl's: a port rule on a
# complex block, with its improper part, and one on a real block), made
# composable for the direct methods: the couplings are the complex rule's,
# from its ports beyond 1 to the blocks without a rule, so that every other
# coordinate touches one pixel of one rule, and the real coordinates'
# eliminations make its reduced parameter improper. The operations, a sum
# with a second quadratic of the same rules at other parameters, and the
# solvers (the reference rule factors improper parameters: counts in real
# dimensions), against the reference.
function mixedRuleStressProbe(seed; scale = 1.0)
    rng = Xoshiro(seed)
    data = hardMixedData(rng, randomMixedData(rng; rows = isodd(seed),
                                              rules = true), scale)
    field = only(rule.block for rule in data.rules
                 if data.fields[rule.block] == :complex)
    data = merge(data, (couplings = [x for x in data.couplings
                                     if couplingPorts(x)[1] > 1 &&
                                        x.k == field],))
    q = mixedQuadratic(data)
    Q, M = denseMixed(data)
    findings = StressFinding[]
    report(kind, detail = "") = push!(findings,
                                      StressFinding(kind, seed, detail))
    ε = eps(Float64)
    x, Y = randn(rng, q.n), randn(rng, q.n, 2)
    productsProbe!(report, seed, q, Q, M, x, Y)
    stressClose(linearTerm(q), Q[2:end, 1], M[2:end, 1], ε) ||
        report("linearTerm")
    stressClose(homogeneousMatrix(q), Q, M, ε) || report("homogeneousMatrix")
    # The second term: the same rules (their ports) at new blocks, without
    # an improper part, and new parts elsewhere.
    rules₂ = [merge(rule, (Θ = scale .* randomPortBlocks(
                               rng, eltype(rule.Θ), size(rule.Θ, 1),
                               size(rule.Θ, 2)), K = nothing))
              for rule in data.rules]
    data₂ = merge(data, (D = scale .* randn(rng, length(data.D)),
                         rules = rules₂))
    q₂ = mixedQuadratic(data₂)
    Q₂, M₂ = denseMixed(data₂)
    α, β = randn(rng), randn(rng)
    stressClose(homogeneousMatrix(weightedSum([α, β], [q, q₂])),
                α .* Q .+ β .* Q₂, abs(α) .* M .+ abs(β) .* M₂, ε) ||
        report("weightedSum")
    solverProbe!(findings, seed, q, Float64; exact = exactSpectrum(Q, Float64))
    return findings
end

@testset "stress: mixed quadratics with rules, $label" for (label, scale) in (
        ("unscaled", 1.0), ("scaled by 10¹⁰⁰", 1e100),
        ("scaled by 10⁻¹⁰⁰", 1e-100))
    findings = stressCampaign(seed -> mixedRuleStressProbe(seed; scale),
                              1:STRESS_COUNT)
    printFindings(findings, "mixed quadratics with rules, $label")
    @test isempty(findings)
end

# Many groups on many blocks: the block path, with a border on the odd
# seeds (groups over many blocks, groups sharing a block; the plan's own
# choice of border, by its cost model), its components merged on the seeds
# 2 and 3 modulo 4 (`:grouped`), against the dense reference
# (`solverProbe!`) and against the whole quadratic as one chunk: λ_min and
# the stationary point within rounding, the statuses the same where λ_min is
# resolved, and both paths' counts right to the exact spectrum's resolution
# (`exactSpectrum`), which makes them equal where no eigenvalue lies within
# rounding of zero. (Equal counts wherever λ_min was resolved failed on the
# zero eigenvalues of the spread groups' singular instances, which either
# path counts either way: 10 such findings in 300 seeds in Float64, 8 in
# ComplexF64.)
function blockStressProbe(seed, T)
    rng = Xoshiro(seed)
    K = rand(rng, 3:8)
    sizes = rand(rng, 1:4, K)
    q = stressQuadratic(rng, T, sizes; spread = true, border = isodd(seed))
    findings = StressFinding[]
    report(kind, detail) = push!(findings, StressFinding(kind, seed, detail))
    exact = exactSpectrum(q, T)
    plan = blockPlan(q; path = seed % 4 in (2, 3) ? :grouped : :blocks)
    whole = blockPlan(q; path = :whole)
    solverProbe!(findings, seed, q, T; exact, plan)
    ε = eps(real(T))
    normA = normBound(q)
    eigen, reference = definiteCheck(q; plan), definiteCheck(q; plan = whole)
    abs(eigen.λ - reference.λ) <= 1e3 * ε * normA || report(
        "the block path's λ_min", detail("%.17g for %.17g, ‖A‖ %.3e",
                                          eigen.λ, reference.λ, normA))
    resolved = abs(reference.λ) > 1e6 * ε * normA
    (exact.counted(eigen.negativeCount) &&
     exact.counted(reference.negativeCount)) || report(
        "the block path's negativeCount",
        "$(eigen.negativeCount), whole $(reference.negativeCount), for " *
        "$(exact.negatives) (+$(exact.ambiguous) unresolved)")
    counts = definiteCheck(q; method = InertiaCount(T), plan)
    wholeCounts = definiteCheck(q; method = InertiaCount(T), plan = whole)
    resolved && counts.status !== wholeCounts.status && report(
        "the block path's InertiaCount", "$(counts.status) for " *
                                         "$(wholeCounts.status)")
    x, y = solve(q; plan), solve(q; plan = whole)
    if resolved && y.status === :converged
        x.status === :converged ||
            report("the block path's solve status", string(x.status))
        condition = normA / abs(reference.λ)
        error = norm(Array(x.x) - Array(y.x)) / max(norm(Array(y.x)), 1e-300)
        error <= 1e4 * ε * condition || report(
            "the block path's solve", detail("%.3e at condition %.3e",
                                              error, condition))
    end
    return findings
end

@testset "stress: many groups on many blocks, $T" for T in (Float64,
                                                            ComplexF64)
    count = STRESS_EXTENDED || T <: Real ? STRESS_COUNT : STRESS_COUNT ÷ 2
    findings = stressCampaign(seed -> blockStressProbe(seed, T), 1:count)
    printFindings(findings, "many groups on many blocks, $T")
    @test isempty(findings)
end

# The same held to equalities, on the block path (developer notes §6,
# "Equalities on the block path"): asked for, the plan sets the equality
# groups aside in its border, and the direct methods there give what the
# exact system on S gives (`heldSolverProbe!`) and what the whole path
# gives.
function heldBlockStressProbe(seed, T)
    rng = Xoshiro(seed)
    K = rand(rng, 3:8)
    sizes = rand(rng, 1:4, K)
    q = stressQuadratic(rng, T, sizes; spread = true, border = isodd(seed),
                        equalities = true)
    findings = StressFinding[]
    Quadratics._hasEqualities(q) || return findings
    report(kind, detail) = push!(findings, StressFinding(kind, seed, detail))
    exact = exactOnS(q, T)
    plan = blockPlan(q; path = seed % 4 in (2, 3) ? :grouped : :blocks)
    whole = blockPlan(q; path = :whole)
    heldSolverProbe!(findings, seed, q, T; exact, plan)
    ε = eps(real(T))
    normA = normBound(q)
    eigen, reference = definiteCheck(q; plan), definiteCheck(q; plan = whole)
    abs(eigen.λ - reference.λ) <= 1e3 * ε * normA || report(
        "the block path's λ_min on S", detail("%.17g for %.17g, ‖A‖ %.3e",
                                               eigen.λ, reference.λ, normA))
    resolved = abs(reference.λ) > 1e6 * ε * normA
    counts = definiteCheck(q; method = InertiaCount(T), plan)
    wholeCounts = definiteCheck(q; method = InertiaCount(T), plan = whole)
    resolved && counts.status !== wholeCounts.status && report(
        "the block path's InertiaCount on S", "$(counts.status) for " *
                                              "$(wholeCounts.status)")
    x, y = solve(q; plan), solve(q; plan = whole)
    solved = exact.point()
    if resolved && solved !== nothing && y.status === :converged
        x.status === :converged ||
            report("the block path's solve status on S", string(x.status))
        error = norm(Array(x.x) - Array(y.x)) / max(norm(Array(y.x)), 1e-300)
        error <= 1e4 * ε * solved.condition || report(
            "the block path's solve on S",
            detail("%.3e at condition %.3e", error, solved.condition))
    end
    return findings
end

@testset "stress: many groups on many blocks, held to equalities, $T" for
        T in (Float64, ComplexF64)
    count = STRESS_EXTENDED || T <: Real ? STRESS_COUNT : STRESS_COUNT ÷ 2
    findings = stressCampaign(seed -> heldBlockStressProbe(seed, T), 1:count)
    printFindings(findings, "many groups on many blocks, held, $T")
    @test isempty(findings)
end

# =============================================================================
# Subset-sum Lagrangians at the wall
# =============================================================================

# The quadratic of level one's Lagrangian (subsetSum.tex) on n = 3 to 9
# coordinates with graded multipliers, the binary family's multiplier tuned
# by bisection so that the exact λ_min is `target`·d_max; with `large`, weights
# of 10⁵ to 10⁶, and with `fold`, two families folded and written again; with
# `lifted`, level one lifted along a direction instead (`liftedWallCase`),
# and with `complexLift` a complex program lifted by the complex lift
# (`complexLiftedWallCase`).
function wallCase(seed, T; target = 1e-10, large = false, fold = false,
                  lifted = false, complexLift = false)
    lifted && return liftedWallCase(seed, T; target)
    complexLift && return complexLiftedWallCase(seed, T; target)
    rng = Xoshiro(seed)
    n = rand(rng, 3:9)
    s = large ? Float64.(rand(rng, 10^5:10^6, n)) :
                Float64.(rand(rng, 1:40, n))
    objective, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1;
                                   l = 2.0, u = 5.0)
    λ = vcat(1.0, 10.0 .^ (rand(rng, 5) .* 10 .- 9))
    L = Lagrangian(objective, families; multipliers = λ, evalSlots = 1)
    if fold
        compress!(L; families = [2, 4])
        updateRepresentative!(L, 2, rand(rng, n))
        updateRepresentative!(L, 4, rand(rng, n))
        m = multipliers(L, 1)
        m[[2, 4]] .= 10.0 .^ (rand(rng, 2) .* 10 .- 9)
        setMultipliers!(L, 1, m)
    end
    function at(λ₁)
        m = multipliers(L, 1)
        m[1] = λ₁
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        q = quadratic(L, 1)
        Q, _ = denseHomogeneous(q)
        A = -Q[2:end, 2:end]
        values = real.(hermitianEigen(JuliaBackend(), (A + A') / 2)[1])
        return q, Q, values, maximum(abs, Array(q.D.diag))
    end
    lo, hi = -1e3, 1e9
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        _, _, values, dMax = at(mid)
        values[1] > target * dMax ? (hi = mid) : (lo = mid)
    end
    return at(hi)
end

# Level one on n = 3 to 6 coordinates lifted along a unit direction w, a
# coordinate or dense (developer notes §10, "Lifted copies"): the variable
# [x; y] with y = x(wᵀx), the objective and level one's families on x, the
# binary family's copies between the point's column and the field's and of
# the field's column with itself, and the field's definitions, at graded
# multipliers. As in `wallCase` the binary family's multiplier λ₁ is tuned
# so that the exact λ_min is `target`·d_max, the square copy's multiplier
# tied to it as λ₁/n: the two add λ₁ times [diag(r) −w1ᵀ/(2n); −1wᵀ/(2n)
# I/n], whose Schur complement on x, diag(r) − wwᵀ/4 with r ≥ ½, is
# definite, so that raising λ₁ raises λ_min without bound.
function liftedWallCase(seed, T; target = 1e-10)
    rng = Xoshiro(seed)
    n = rand(rng, 3:6)
    s = Float64.(rand(rng, 1:40, n))
    v = floor(sum(s) / 2) + 1
    _, levelFamilies = levelOne(rng, T, s, v; l = 2.0, u = 5.0)
    w = rand(rng, Bool) ? T.(1:n .== rand(rng, 1:n)) : rnd(rng, T, n)
    w = w ./ norm(w)
    objective = Quadratic{T}(2n; blockSizes = [n, n],
                             lowRank = LowRank(T.(s), T(-v); support = [1]))
    binary = levelFamilies[1]
    placed(family, into) = Quadratics._familyWith(family; into)
    families = [[placed(f, [1]) for f in levelFamilies];
                placed(LiftedFamily(binary, nothing, w), [1, 2]);
                placed(LiftedFamily(binary, w, w), [1, 2]);
                placed(DefinitionFamily(w), [1, 2])]
    graded() = rand(rng, (-1, 1)) * 10.0^(rand(rng) * 10 - 9)
    λ = [1.0; 10.0 .^ (rand(rng, 5) .* 10 .- 9); graded(); 1.0 / n; graded()]
    L = Lagrangian(objective, families; multipliers = λ, evalSlots = 1)
    function at(λ₁)
        m = multipliers(L, 1)
        m[1], m[8] = λ₁, λ₁ / n
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        q = quadratic(L, 1)
        Q, _ = denseHomogeneous(q)
        A = -Q[2:end, 2:end]
        values = real.(hermitianEigen(JuliaBackend(), (A + A') / 2)[1])
        return q, Q, values, maximum(abs, Array(q.D.diag))
    end
    lo, hi = -1e3, 1e9
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        _, _, values, dMax = at(mid)
        values[1] > target * dMax ? (hi = mid) : (lo = mid)
    end
    return at(hi)
end

# A complex program on n = 3 to 6 coordinates lifted by the complex lift
# along a unit direction w, a coordinate's times a phase or dense (developer
# notes §10, "Lifted copies"): the binary constraint's complex form, the
# circles |xᵢ − bᵢ|² = |bᵢ|² with |bᵢ| = ½ at random phases,
# 2Re(conj(bᵢ)xᵢ) − |xᵢ|² = 0, the objective −|sᴴx − v|², the variable
# [x; y] with y = x(xᴴw) on complex blocks, and as in `liftedWallCase` the
# base family, its copies between the point's column and the field's and of
# the field's column with itself, and the field's definitions, at graded
# multipliers, the base's multiplier λ₁ tuned so that the exact λ_min of the
# realified quadratic is `target`·d_max, the square copy's tied to it as
# λ₁/n. The two add λ₁ times [diag(r) −M/n; −Mᵀ/n I/n] on the rows, with
# r ≥ ½ the base's weights and M the improper coupling of
# 2Re((wᴴx)(bᴴy)), ‖M‖ = ‖w‖‖b‖ = √n/2, whose Schur complement on x,
# diag(r) − MMᵀ/n ⪰ I/4, is definite. At the extended tier's count the
# probe found seed 32, at every target: DirectEigen's bracket off by
# 7.3·10³ ε·d_max, the rounding of the bordered matrix's formation, which
# the counts' certificate now covers (developer notes §6, "The bordered
# matrix's formation"; the testset after the campaigns below).
function complexLiftedWallCase(seed, T; target = 1e-10)
    rng = Xoshiro(seed)
    C = complex(T)
    n = rand(rng, 3:6)
    s = Float64.(rand(rng, 1:40, n))
    v = floor(sum(s) / 2) + 1
    b = cis.(2π .* rand(rng, n)) ./ 2
    base = DiagonalFamily{C}(zeros(T, n), C.(b), ones(T, n);
                             label = :equality,
                             weights = 0.5 .+ rand(rng, n))
    w = rand(rng, Bool) ? cis(2π * rand(rng)) .* C.(1:n .== rand(rng, 1:n)) :
                          rnd(rng, C, n)
    w = w ./ norm(w)
    objective = realified(Quadratic{C}(
        2n; blockSizes = [n, n],
        lowRank = LowRank(C.(s), C(-v); support = [1])))
    placed(family, into) = Quadratics._familyWith(family; into)
    families = [placed(base, [1]),
                placed(LiftedFamily(base, nothing, w), [1, 2]),
                placed(LiftedFamily(base, w, w), [1, 2]),
                placed(DefinitionFamily(w), [1, 2])]
    graded() = rand(rng, (-1, 1)) * 10.0^(rand(rng) * 10 - 9)
    λ = [1.0, graded(), 1.0 / n, graded()]
    L = Lagrangian(objective, families; multipliers = λ, evalSlots = 1)
    function at(λ₁)
        m = multipliers(L, 1)
        m[1], m[3] = λ₁, λ₁ / n
        setMultipliers!(L, 1, m)
        assemble!(L, 1)
        q = quadratic(L, 1)
        Q, _ = directMixed(mixedDataOf(q))
        Q = (Q + transpose(Q)) / 2
        A = -Q[2:end, 2:end]
        values = real.(hermitianEigen(JuliaBackend(), A)[1])
        return q, Q, values, maximum(abs, Array(q.D.diag))
    end
    lo, hi = -1e3, 1e9
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        _, _, values, dMax = at(mid)
        values[1] > target * dMax ? (hi = mid) : (lo = mid)
    end
    # The case's own matrix by the reference's checked route.
    q, _, values, dMax = at(hi)
    return q, first(denseMixed(mixedDataOf(q))), values, dMax
end

# The direct methods resolve the sign of λ_min relative to d_max, not ‖A‖,
# and Lanczos's sign counts with them. Where a count's certificate fails on
# its rounding, which scales with ‖A‖ (the four cases at ±10⁻¹² d_max with
# ‖A‖/d_max from 1.1·10⁵ to 3.1·10¹⁹), the bordered system, of order at most
# 200 here, is formed again in Double64 (developer notes §6, "B formed
# again"), which decides it.
function wallProbe(seed, T; options...)
    findings = StressFinding[]
    report(kind, detail) = push!(findings, StressFinding(kind, seed, detail))
    q, Q, λ, dMax = wallCase(seed, T; options...)
    A, rhs = -Q[2:end, 2:end], Q[2:end, 1]
    ε = eps(real(T))
    λmin, normA = λ[1], maximum(abs, λ)
    τ = 1e3 * ε * big(dMax)                # the methods' own resolution
    window = 100 * ε * big(dMax)           # singularTolerance·d_max
    negatives = count(v -> v < -τ, λ)
    ambiguous = count(v -> abs(v) <= τ, λ)
    counted(count) = count === nothing ? ambiguous > 0 :
                     negatives <= count <= negatives + ambiguous
    ratio = detail("λ_min/d_max %.3e, ‖A‖/d_max %.1e", λmin / dMax,
                     normA / dMax)
    r = definiteCheck(q; method = DirectEigen(T))
    lo, hi = big.(r.bracket)
    max(lo - λmin, λmin - hi) <= τ || report(
        "DirectEigen's bracket off by more than 10³ε·d_max", ratio)
    counted(r.negativeCount) || report("DirectEigen's negativeCount", ratio)
    r = definiteCheck(q; method = InertiaCount(T))
    r.status === :definite && λmin < window - τ &&
        report("InertiaCount :definite below its window", ratio)
    r.status === :notConcave && λmin > -window + τ &&
        report("InertiaCount :notConcave above its window", ratio)
    r.status === :singular && abs(λmin) > window + τ &&
        report("InertiaCount :singular outside its window", ratio)
    for shift in (abs(λmin) / 2, 2 * abs(λmin))
        r = definiteCheck(q; method = InertiaCount(T; above = shift))
        r.status === :definite && λmin < shift - τ &&
            report("InertiaCount :definite below its shift", ratio)
        r.status === :singular && λmin > shift + τ &&
            report("InertiaCount :singular above its shift", ratio)
    end
    r = solve(q; method = DirectSolve(T))
    counted(r.negativeCount) || report("DirectSolve's negativeCount", ratio)
    expected = λmin > window + τ ? :converged :
               λmin < -window - τ ? :notConcave : nothing
    (expected === nothing || r.status === expected) ||
        report("DirectSolve's status", "$(r.status), " * ratio)
    if abs(λmin) > 1e-6 * dMax
        x = A \ rhs
        error = norm(big.(Array(r.x)) - x) / max(norm(x), big(1e-300))
        error <= 1e4 * ε * normA / minimum(abs, λ) ||
            report("DirectSolve's error", detail("%.2e, ", error) * ratio)
    end
    r = definiteCheck(q; method = PreconditionedLanczos(T))
    big(r.λ) >= λmin - 1e3 * ε * normA ||
        report("Lanczos's λ below λ_min", ratio)
    lo, hi = big.(r.bracket)
    # With the sign counts the bracket claims d_max's resolution near zero.
    slack = r.negativeCount === nothing ? 1e3 * ε^(2 / 3) * normA : 0
    lo <= λmin + τ + slack ||
        report("Lanczos's bracket's lower end above λ_min", ratio)
    hi >= λmin - 1e3 * ε * normA ||
        report("Lanczos's bracket's upper end below λ_min", ratio)
    return findings
end

@testset "stress: subset-sum Lagrangians, and lifted ones, real and \
          complex, at the wall" begin
    count = STRESS_EXTENDED ? 40 : 3
    targets = STRESS_EXTENDED ?
              (1e-3, 1e-8, 1e-12, 3e-14, 0.0, -3e-14, -1e-12, -1e-8, -1e-3) :
              (1e-8, 3e-14, 0.0, -3e-14, -1e-8)
    cases = vcat([(; target) for target in targets],
                 [(; target, large = true) for target in (1e-12, -1e-12)],
                 [(; target, fold = true) for target in (1e-12, -1e-12)],
                 [(; target, lifted = true) for target in targets],
                 [(; target, complexLift = true) for target in targets])
    for options in cases
        findings = stressCampaign(seed -> wallProbe(seed, Float64; options...),
                                  1:count)
        printFindings(findings, "the wall, $options")
        @test isempty(findings)
    end
end

# Level one's Lagrangian as `wallCase` has it, on n = 4 to 9 coordinates,
# its objective held to one or two equalities with offsets: the binary
# family's multiplier is tuned by bisection so that the exact λ_min of A on
# S's directions is `target`·d_max. Returns the slot's quadratic, its exact
# system on S (`exactOnS`) and d_max.
function heldWallCase(seed, T; target = 1e-10)
    rng = Xoshiro(seed)
    n = rand(rng, 4:9)
    s = Float64.(rand(rng, 1:40, n))
    v = floor(sum(s) / 2) + 1
    _, families = levelOne(rng, T, s, v; l = 2.0, u = 5.0)
    m = rand(rng, 1:2)
    objective = Quadratic{T}(n; lowRank = [
        LowRank(T.(s), T(-v)),
        Equalities(rnd(rng, T, n, m), rnd(rng, T, m))])
    λ = vcat(1.0, 10.0 .^ (rand(rng, 5) .* 10 .- 9))
    L = Lagrangian(objective, families; multipliers = λ, evalSlots = 1)
    F = denseEqualities(objective)[2:end, :]
    Z = (qr(F).Q * Matrix{eltype(F)}(I, n, n))[:, m+1:n]
    function at(λ₁)
        multiplier = multipliers(L, 1)
        multiplier[1] = λ₁
        setMultipliers!(L, 1, multiplier)
        assemble!(L, 1)
        q = quadratic(L, 1)
        A = -denseHomogeneous(q)[1][2:end, 2:end]
        restricted = Z' * ((A + A') / 2) * Z
        values = real.(hermitianEigen(JuliaBackend(),
                                      (restricted + restricted') / 2)[1])
        return q, values, maximum(abs, Array(q.D.diag))
    end
    lo, hi = -1e3, 1e9
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        _, values, dMax = at(mid)
        values[1] > target * dMax ? (hi = mid) : (lo = mid)
    end
    q, _, dMax = at(hi)
    return q, exactOnS(q, T), dMax
end

# The methods on such a quadratic, at the wall of A on S: the direct ones
# as `wallProbe` has them, with the exact system on S; Lanczos; and, the
# wall's span named (the lowest direction of S turned by 10⁻⁶), the direct
# check, the check on the wall's complement, and inside the wall the
# solves, direct and by conjugate gradients (developer notes §6, "The span
# on S"; §7, "The wall's span by products").
function heldWallProbe(seed, T; target = 1e-10)
    findings = StressFinding[]
    report(kind, detail) = push!(findings, StressFinding(kind, seed, detail))
    q, exact, dMax = heldWallCase(seed, T; target)
    (; A, Z, λ, normA) = exact
    ε = eps(real(T))
    λmin = λ[1]
    τ = 1e3 * ε * big(dMax)                # the methods' own resolution
    window = 100 * ε * big(dMax)           # singularTolerance·d_max
    negatives = count(v -> v < -τ, λ)
    ambiguous = count(v -> abs(v) <= τ, λ)
    counted(count) = count === nothing ? ambiguous > 0 :
                     negatives <= count <= negatives + ambiguous
    ratio = detail("λ_min/d_max %.3e on S, ‖A‖/d_max %.1e", λmin / dMax,
                     normA / dMax)
    r = definiteCheck(q; method = DirectEigen(T))
    lo, hi = big.(r.bracket)
    max(lo - λmin, λmin - hi) <= τ || report(
        "DirectEigen's bracket off by more than 10³ε·d_max on S", ratio)
    counted(r.negativeCount) ||
        report("DirectEigen's negativeCount on S", ratio)
    r = definiteCheck(q; method = InertiaCount(T))
    r.status === :definite && λmin < window - τ &&
        report("InertiaCount :definite below its window on S", ratio)
    r.status === :notConcave && λmin > -window + τ &&
        report("InertiaCount :notConcave above its window on S", ratio)
    r.status === :singular && abs(λmin) > window + τ &&
        report("InertiaCount :singular outside its window on S", ratio)
    for shift in (abs(λmin) / 2, 2 * abs(λmin))
        r = definiteCheck(q; method = InertiaCount(T; above = shift))
        r.status === :definite && λmin < shift - τ &&
            report("InertiaCount :definite below its shift on S", ratio)
        r.status === :singular && λmin > shift + τ &&
            report("InertiaCount :singular above its shift on S", ratio)
    end
    r = solve(q; method = DirectSolve(T))
    counted(r.negativeCount) ||
        report("DirectSolve's negativeCount on S", ratio)
    expected = λmin > window + τ ? :converged :
               λmin < -window - τ ? :notConcave : nothing
    (expected === nothing || r.status === expected) ||
        report("DirectSolve's status on S", "$(r.status), " * ratio)
    relative(x, exactX) = norm(big.(Array(x)) - exactX) /
                          max(norm(exactX), big(1e-300))
    if abs(λmin) > 1e-6 * dMax
        solved = exact.point(; floor = 0)
        relative(r.x, solved.x) <= 1e4 * ε * solved.condition || report(
            "DirectSolve's error on S",
            detail("%.2e, ", relative(r.x, solved.x)) * ratio)
    end
    # (The restricted operator's bound exceeds ‖A‖'s by its correction's.)
    scale = 2 * big(normBound(q))
    r = definiteCheck(q; method = PreconditionedLanczos(T))
    big(r.λ) >= λmin - 1e3 * ε * scale ||
        report("Lanczos's λ below λ_min on S", ratio)
    lo, hi = big.(r.bracket)
    slack = r.negativeCount === nothing ? 1e3 * ε^(2 / 3) * scale : 0
    lo <= λmin + τ + slack ||
        report("Lanczos's bracket's lower end above λ_min on S", ratio)
    hi >= λmin - 1e3 * ε * scale ||
        report("Lanczos's bracket's upper end below λ_min on S", ratio)
    # With the wall's span named.
    restricted = Z' * A * Z
    lowest = hermitianEigen(JuliaBackend(),
                            (restricted + restricted') / 2)[2][:, 1]
    span = reshape(turned(Xoshiro(seed), T.(Z * lowest), 1e-6), :, 1)
    r = definiteCheck(q; method = DirectEigen(T), wall = span)
    lo, hi = big.(r.bracket)
    max(lo - λmin, λmin - hi) <= τ || report(
        "DirectEigen's bracket with the span off by more than 10³ε·d_max",
        ratio)
    r = definiteCheck(q; method = WallComplement(T), wall = span)
    lo, hi = big.(r.bracket)
    (lo <= λmin + 1e3 * ε * scale && hi >= λmin - 1e3 * ε * scale) || report(
        "WallComplement's bracket misses λ_min on S",
        detail("(%.10g, %.10g) for %.10g, :%s, ", r.bracket[1],
                 r.bracket[2], λmin, r.status) * ratio)
    # (The span's part is formed from products in twice the working
    # precision, so that its eigenvalue is resolved to ε²‖A‖, 8(n + m + 10)
    # of them: beyond ‖A‖/d_max of about 10¹⁵ that passes the window.)
    if λmin > window + τ && λmin > 1e3 * ε^2 * normA && length(λ) >= 2
        solved = exact.point(; floor = 0)
        # The condition of the complement's system, the span held beside
        # the equalities: the saddle-point matrix of both, columns scaled.
        held = [exact.F big.(span)]
        held = held ./ transpose(norm.(eachcol(held)))
        saddle = [A held; held' zeros(eltype(held), size(held, 2),
                                      size(held, 2))]
        complement = opnorm(saddle, 1) * opnorm(inv(saddle), 1)
        for (name, method, allowance) in (
                ("DirectSolve", DirectSolve(T), 1e6 * ε * complement),
                ("ConjugateGradient", ConjugateGradient(T),
                 1e3 * ε^(2 / 3) * complement))
            r = solve(q; method, wall = span)
            r.status === :converged || report(
                "$name's status with the span on S", "$(r.status), " * ratio)
            relative(r.x, solved.x) <= allowance || report(
                "$name's error with the span on S",
                detail("%.2e for %.2e, ", relative(r.x, solved.x),
                         allowance) * ratio)
        end
    end
    return findings
end

@testset "stress: subset-sum Lagrangians held to equalities, at the wall \
          on S" begin
    count = STRESS_EXTENDED ? 40 : 3
    targets = STRESS_EXTENDED ?
              (1e-3, 1e-8, 1e-12, 3e-14, 0.0, -3e-14, -1e-12, -1e-8, -1e-3) :
              (1e-8, 3e-14, 0.0, -3e-14, -1e-8)
    for target in targets
        findings = stressCampaign(
            seed -> heldWallProbe(seed, Float64; target), 1:count)
        printFindings(findings, "the wall on S, target $target")
        @test isempty(findings)
    end
end

@testset "stress: at the wall, seed 1: DirectEigen's bracket holds λ_min to \
          a few ε·d_max" begin
    # Four of its seven columns are combinations of the others, and leave
    # the basis: with their coefficients good to some ε, not to their own
    # rounding, the brackets were off by 170 ε·d_max at every target
    # (developer notes §6, "What a certificate covers").
    for target in (1e-3, 0.0, -1e-8)
        q, _, λ, dMax = wallCase(1, Float64; target)
        lo, hi = definiteCheck(q; method = DirectEigen(Float64)).bracket
        @test max(lo - λ[1], λ[1] - hi) <= 10 * eps() * dMax
    end
end

@testset "stress: the complex lift at the wall, seed 32: DirectEigen's \
          bracket holds the compressed form's λ_min" begin
    # The extended tier's finding of 2026-12-17: the brackets missed λ_min by
    # 7.3·10³ ε·d_max at every target, the rounding of the bordered matrix's
    # formation in its cancelling core. With the formation in the counts'
    # certificate the bracket holds λ_min of the compressed form as stored
    # (diag(d) + UΛUᴴ from the stored pieces, of the quadratic on its
    # columns' basis, which the check runs on), and A's to within the
    # compression's own rounding, which reaches 40 ε·d_max at −10⁻³; the
    # counts within about ε‖A‖ of zero are left with bounds, and the bracket
    # is that wide (developer notes §6, "The bordered matrix's formation",
    # "Without the extended precision").
    targets = STRESS_EXTENDED ?
              (1e-3, 1e-8, 1e-12, 3e-14, 0.0, -3e-14, -1e-12, -1e-8, -1e-3) :
              (1e-8, 0.0, -1e-3)
    for target in targets
        q, _, λ, dMax = complexLiftedWallCase(32, Float64; target)
        for x in (q, Quadratics._realification(q))
            systems = Quadratics._ShiftedSystems(Quadratics._solvedForm(x),
                                                 DirectEigen(Float64),
                                                 Quadratics.Workspace())
            _, compressed, _ = Quadratics._shifted(systems, 0.0)
            (; layout, d, groups, Λhost) = compressed
            μ = setprecision(BigFloat, 256) do
                M = Matrix{BigFloat}(Diagonal(big.(Array(d))))
                for g in groups
                    rows = Quadratics._globalRows(layout, g.support)
                    U = big.(Array(g.U))
                    M[rows, rows] .+= U * Diagonal(big.(Λhost[g.columns])) * U'
                end
                minimum(hermitianEigenvalues(JuliaBackend(), (M + M') / 2))
            end
            lo, hi = definiteCheck(x; method = DirectEigen(Float64)).bracket
            @test lo <= μ <= hi
            @test max(lo - λ[1], λ[1] - hi) <= 1e2 * eps() * dMax
        end
    end
end

# =============================================================================
# Quadratics with rule parts
# =============================================================================

function ruleStressCase(seed, T)
    rng = Xoshiro(seed)
    kind = rand(rng, (:operator, :ports))
    shift = rand(rng, (0.0, 1.0, 3.0, 6.0, 10.0))
    return ruleQuadratic(rng, T; kind, m = rand(rng, 3:8), n₂ = rand(rng, 1:5),
                         n₃ = rand(rng, 1:4), n₄ = rand(rng, (0, 0, 3)),
                         pairs = rand(rng, Bool), shift,
                         factorization = rand(rng, (true, true, false)),
                         couplingScale = rand(rng, (0.1, 0.5, 2.0)),
                         rank = rand(rng, (0, 2)),
                         ruleCouplings = rand(rng, (true, true, false)))
end

# Every eigen method with rule parts against the dense eigenvalues: λ is its
# vector's Rayleigh quotient, the residual is not understated, the bracket
# holds λ_min, and a converged run is at λ_min; the direct methods where
# every rule has a factorization, and the solve.
function ruleStressProbe(seed, T)
    findings = StressFinding[]
    report(kind, detail) = push!(findings, StressFinding(kind, seed, detail))
    q = ruleStressCase(seed, T)
    A = denseRuleA(q; W = BigFloat)
    λ = real.(hermitianEigen(JuliaBackend(), (A + A') / 2)[1])
    λmin, normA = λ[1], maximum(abs, λ)
    ε = eps(real(T))
    τ = 1e3 * ε * normA
    bound = big(normBound(q))
    bound >= normA * (1 - 1e-10) || report(
        "normBound below ‖A‖", detail("%.3e < %.3e", bound, normA))
    resolvable = max(big(ε)^(2 // 3), 100ε) * bound
    factored = all(term -> hasRuleFactorization(term.rule), q.rules)
    for (name, method) in (("TwoPathDavidson", TwoPathDavidson(T)),
                           ("ShiftInvertDavidson", ShiftInvertDavidson(T)),
                           ("PreconditionedLanczos",
                            PreconditionedLanczos(T)))
        r = definiteCheck(q; method)
        w = big.(Array(r.w))
        quotient = real(dot(w, A * w)) / real(dot(w, w))
        abs(big(r.λ) - quotient) <= 1e2 * ε * bound || report(
            "$name: λ is not its vector's quotient",
            detail("%.12e against %.12e", r.λ, quotient))
        residual = norm(A * w - quotient * w) / norm(w) / bound
        big(r.residual) >= residual / 10 - 1e2 * ε || report(
            "$name: the residual is understated",
            detail("%.3e reported, %.3e", r.residual, residual))
        lo, hi = big.(r.bracket)
        hi >= λmin - τ || report("$name: the bracket's upper end is below \
                                  λ_min", detail("%.6e", r.bracket[2]))
        lo <= λmin + 10 * resolvable || report(
            "$name: the bracket's lower end is above λ_min",
            detail("%.6e for %.6e, :%s", r.bracket[1], λmin, r.status))
        r.status === :converged && big(r.λ) - λmin > 10 * resolvable &&
            report("$name converged above λ_min",
                   detail("%.10g for %.10g", r.λ, λmin))
    end
    if factored
        r = definiteCheck(q; method = DirectEigen(T))
        lo, hi = big.(r.bracket)
        (lo <= λmin + τ && hi >= λmin - τ) || report(
            "DirectEigen's bracket misses λ_min, with rules",
            detail("(%.12e, %.12e) for %.12e", r.bracket[1], r.bracket[2],
                     λmin))
        negatives = count(v -> v < -τ, λ)
        ambiguous = count(v -> abs(v) <= τ, λ)
        (r.negativeCount === nothing ? ambiguous > 0 :
         negatives <= r.negativeCount <= negatives + ambiguous) || report(
            "DirectEigen's negativeCount, with rules",
            "$(r.negativeCount) for $negatives (+$ambiguous unresolved)")
    end
    r = solve(q; method = DirectSolve(T))
    condition = normA / minimum(abs, λ)
    if condition < 1e8
        x = A \ denseLinear(q; W = BigFloat)
        error = norm(big.(Array(r.x)) - x) / norm(x)
        limit = factored ? 1e4 * ε * condition : 1e2 * sqrt(ε) * condition
        error <= limit || report(
            "DirectSolve's error, with rules",
            detail("%.2e at condition %.2e, :%s", error, condition,
                     r.status))
    end
    return findings
end

@testset "stress: quadratics with rule parts, $T" for T in (Float64,
                                                           ComplexF64)
    findings = stressCampaign(seed -> ruleStressProbe(seed, T),
                              1:(STRESS_EXTENDED ? 120 : 4))
    printFindings(findings, "rule parts, $T")
    @test isempty(findings)
end

# The package's own bottom eigenvector (developer notes §11): rule blocks of
# 8 to 150 pixels, each preconditioner, couplings from none to 0.3, the
# package's bottom above, beside and below the rule block's.
if STRESS_EXTENDED
    @testset "stress: the package's own vector, $T" for T in (Float64,
                                                             ComplexF64)
        rng = Xoshiro(540)
        missed = String[]
        for m in (8, 40, 150),
            preconditioner in (:spectral, :diagonal, :identity),
            κ in (0.0, 1e-13, 1e-9, 1e-6, 1e-3, 0.3),
            δ in (0.6, 1e-5, -1e-5, -0.6), trial in 1:5

            q = ownVectorCase(rng, T; m, κ, δ, preconditioner)
            values = eigvals(Hermitian(denseRuleA(q)))
            for method in (TwoPathDavidson(T), ShiftInvertDavidson(T))
                r = definiteCheck(q; method)
                (r.status === :converged && r.λ - values[1] <=
                 1e-9 * maximum(abs, values)) || push!(
                    missed, "$(nameof(typeof(method))): m = $m, " *
                            "$preconditioner, κ = $κ, δ = $δ: :$(r.status)")
            end
        end
        isempty(missed) || foreach(println, missed)
        @test isempty(missed)
    end
end
