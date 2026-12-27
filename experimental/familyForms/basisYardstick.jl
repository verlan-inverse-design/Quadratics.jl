# What a basis of the families' own columns costs as the families grow in
# number, and what an orthonormal basis of all their columns would give in
# its place (developer notes §6, "What the basis's skew costs"; Sean's
# question of 2026-12-27, with at most some 50 families in view). One
# block; F families of three directions and of single ones, of weights
# from 1 to 10¹⁵, three in five of them in the directions of earlier ones.
# From the repository's root:
#
#     julia --project=. --threads=4 \
#         experimental/familyForms/basisYardstick.jl [exact]
#
# Each quadratic is solved by `solve(q)` and with a second pass of the
# bordered solve (basisConditioning.jl). With `exact` the columns are whole
# multiples of a power of two and those in the directions of others whole
# combinations of them, so that they depend on each other exactly as they
# are stored; the quadratic is then solved again with its families as one
# group on an orthonormal basis of all their columns (`onQR`), made in
# BigFloat and rounded once: the yardstick, which no basis of the families'
# own columns can pass. (As they come from a product in the working
# precision, columns in the span of others are off it by their rounding,
# and with offsets that disagree that part of a stiff column moves the
# solution by its stiffness times ε: an orthonormal basis then holds a
# direction for each, with offsets of the size of 1/ε, and is no yardstick.)
#
# The package's basis is whatever the version that runs has, so that a copy
# of the source with another order of the columns is measured by the same
# script. `SEEDS` in the environment: the programs of a line of 32 rows
# (100; a line of 128 rows has two fifths as many). Each error is against
# the exact solution of the quadratic as stored, in BigFloat, in units of
# ε‖x‖.
include(joinpath(@__DIR__, "basisConditioning.jl"))

const PROGRAMS = parse(Int, get(ENV, "SEEDS", "100"))

# The families of q, all on its one block, as one group on an orthonormal
# basis of their columns: U = QR by Gram–Schmidt in BigFloat, the columns
# taken by stiffness (the package's, ‖u_j‖ Σᵢ |C_ij| ‖u_i‖), those within
# `ratio` of each other by their distance to the span of those taken, the
# farthest first; a unit column within `tiny` of that span, which is zero
# where the dependence is exact, adds no direction. The core is R C Rᴴ and
# the offsets (R C Rᴴ)⁻¹ R C β, each rounded once (cores that are
# definite: the core on the basis is then).
function onQR(q::Quadratic; ratio = 16, tiny = big"1e-60")::Quadratic
    U = reduce(hcat, [big.(group.U) for group in q.lowRank])
    n, p = size(U)
    C, β, at = zeros(BigFloat, p, p), zeros(BigFloat, p), 0
    for group in q.lowRank
        columns = at+1:at+size(group.U, 2)
        C[columns, columns] .= big.(group.C)
        β[columns] .= big.(group.β)
        at = last(columns)
    end
    norms = [norm(view(U, :, j)) for j in 1:p]
    stiffness = [norms[j] * sum(abs(C[i, j]) * norms[i] for i in 1:p)
                 for j in 1:p]
    order = filter(j -> norms[j] > 0, sortperm(stiffness; rev = true))
    Q = Vector{BigFloat}[]
    start = 1
    while start <= length(order)
        stop = start
        while stop < length(order) &&
              stiffness[order[stop+1]] * ratio >= stiffness[order[start]]
            stop += 1
        end
        left = [outside(U[:, j] ./ norms[j], Q) for j in order[start:stop]]
        while !isempty(left)
            distance, at = findmax(norm, left)
            distance > tiny || break
            push!(Q, outside(left[at], Q) ./ distance)
            Q[end] ./= norm(Q[end])
            deleteat!(left, at)
            for v in left
                v .-= Q[end] .* dot(Q[end], v)
            end
        end
        start = stop + 1
    end
    basis = reduce(hcat, Q)
    R = basis' * U
    core = R * C * R'
    core = (core .+ core') ./ 2
    offsets = core \ (R * (C * β))
    return Quadratic{Float64}(
        n; b = q.b, D = q.D, blockSizes = q.layout.sizes,
        lowRank = [LowRank{Float64}(Float64.(basis), Float64.(offsets),
                                    Float64.(core); support = [1])])
end

# What is left of v outside the span of the orthonormal vectors of Q.
function outside(v::Vector{BigFloat},
                 Q::Vector{Vector{BigFloat}})::Vector{BigFloat}
    v = copy(v)
    for q in Q
        v .-= q .* dot(q, v)
    end
    return v
end

# One line: the errors of solve(q) and of its second pass, and the
# condition numbers of what the small system stands on; with `whole`, the
# same on the orthonormal basis, and how far that basis's exact solution is
# from the quadratic's own (what its rounding costs); how many solve(q)
# refined.
function yardstick(F::Int, n::Int, whole::Bool; seeds = 1:PROGRAMS)::Nothing
    make = grown(F; n, whole)
    errors, conditions = zeros(length(seeds), 5), zeros(length(seeds), 2)
    refined, columns, ranks = 0, 0, 0
    for (s, seed) in enumerate(seeds)
        q = make(Xoshiro(seed))
        x, now = exact(q), solve(q)
        refined += haskey(now.details, :refinement)
        second, conditions[s, 1] = secondPass(q)
        columns += sum(group -> size(group.U, 2), q.lowRank)
        errors[s, 1:2] .= apart.((now.x, second), Ref(x))
        whole || continue
        onBasis = onQR(q)
        again, conditions[s, 2] = secondPass(onBasis)
        ranks += size(only(onBasis.lowRank).U, 2)
        errors[s, 3:5] .= apart.((solve(onBasis).x, again, exact(onBasis)),
                                 Ref(x))
    end
    many = length(seeds)
    @printf("%3d rows, %2d families, %3.0f columns | %s | %s | %7.0f %9.0f",
            n, F, columns / many, shown(errors[:, 1]), shown(errors[:, 2]),
            middle(conditions[:, 1]), maximum(conditions[:, 1]))
    whole && @printf(" | rank %3.0f | %s | %s | %5.1f | %4.1f %5.1f",
                     ranks / many, shown(errors[:, 3]), shown(errors[:, 4]),
                     maximum(errors[:, 5]), middle(conditions[:, 2]),
                     maximum(conditions[:, 2]))
    @printf(" | %3d\n", refined)
    flush(stdout)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    whole = "exact" in ARGS
    println("errors of x in ε, median, 99th of 100 and worst: solve(q) | ",
            "with a second pass | the condition number of the factors' ",
            "Gram matrix, median and largest",
            whole ? " | the rank | on an orthonormal basis | that with a " *
                    "second pass | the worst of that basis's exact " *
                    "solution | its condition number" : "",
            " | refined by solve(q)")
    for F in (4, 8, 16, 32, 50)
        yardstick(F, 32, whole)
    end
    for F in (8, 16, 32, 50)
        yardstick(F, 128, whole; seeds = 1:max(1, 2 * PROGRAMS ÷ 5))
    end
end
