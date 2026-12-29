# The direct methods' passes over the rows in runs (src/solve/stages.jl;
# developer notes §6, "The passes over the rows in runs"): the bordered
# system, the bound of its formation and a solve's two halves, taken a run
# of rows at a time on Julia's threads, against the same by whole arrays and
# against the dense reference in BigFloat. And, where the passes go in
# runs, a group's columns as they are stored, with the rotation of its
# compression beside them (src/solve/compression.jl; §6, "Factors not
# formed"): against the same with the factors formed and against the exact
# bordered matrix.

# A quadratic on blocks of the given sizes, with a factor group of rank two
# on each of the supports (dense cores), a diagonal graded over four orders
# and one coordinate of it at zero, in a block that the first group meets:
# a small set at the shift 0, on which A is not singular.
function runsQuadratic(rng, T, sizes, supports)
    n = sum(sizes)
    d = real(T).(randn(rng, n) .* 10.0 .^ rand(rng, -2:2, n))
    k = first(first(supports))
    d[sum(sizes[1:k-1]) + rand(rng, 1:sizes[k])] = 0
    groups = map(supports) do support
        M = rnd(rng, T, 2, 2)
        LowRank(rnd(rng, T, sum(sizes[support]), 2), rnd(rng, T, 2), M + M';
                support)
    end
    return Quadratic{T}(n; b = rnd(rng, T, n), D = d, blockSizes = sizes,
                        lowRank = groups)
end

# The layouts of the battery: one block; four blocks with groups on
# different supports, so that the stretches differ in the groups that meet
# them; eight short blocks that join into stretches; and one with a block
# that no group meets.
const RUNS_LAYOUTS = [
    ([40], [[1]]),
    ([7, 30, 12, 25], [[1, 2, 3, 4], [2, 3], [1, 4], [3]]),
    ([5, 5, 5, 5, 5, 5, 5, 5], [[1, 2, 3, 4, 5, 6, 7, 8], [3, 4, 5]]),
    ([9, 6, 20, 11], [[1, 3], [3, 4]])]

# `f()` with runs of `rows` rows, the module's setting put back after it.
function withRunRows(f, rows::Integer)
    kept = Quadratics._RUN_ROWS[]
    Quadratics._RUN_ROWS[] = rows
    try
        return f()
    finally
        Quadratics._RUN_ROWS[] = kept
    end
end

@testset "sums of runs in a fixed order, on any number of tasks" begin
    rng = Xoshiro(81)
    for count in (1, 2, 3, 7, 8, 13, 64, 100)
        parts = [randn(rng, 3, 2) .* 10.0^rand(rng, -8:8) for _ in 1:count]
        sums = map((1, 2, 4, 8)) do slots
            slots = min(slots, prevpow(2, count))
            Quadratics._sumOfRuns(Matrix{Float64}, 1:count, 1, slots) do k, s
                copy(parts[k])
            end
        end
        # The same bits however many tasks take the runs, and the sum
        # itself to its rounding.
        @test all(==(first(sums)), sums)
        @test first(sums) ≈ sum(big.(p) for p in parts) rtol = 1e-12 atol =
              1e-12 * maximum(maximum(abs, p) for p in parts)
        # Every run once, each slot's runs by one task.
        for slots in (1, 2, 4, 8)
            slots = min(slots, prevpow(2, count))
            seen, bySlot = zeros(Int, count), [Int[] for _ in 1:slots]
            Quadratics._eachRun(1:count, 1, slots) do k, s
                seen[k] += 1
                push!(bySlot[s], k)
            end
            @test all(==(1), seen)
            @test all(issorted, bySlot) && sum(length, bySlot) == count
        end
    end
    # A task's exception is the caller's, as it is without tasks.
    @test_throws DomainError Quadratics._eachRun(1:8, 1, 4) do k, s
        k == 6 && throw(DomainError(k))
    end
end

@testset "the bordered system in runs: $(B.name), $T" for B in BACKENDS,
                                                         T in precisionTypes(B)
    rng = Xoshiro(82)
    RealT = real(T)
    for (sizes, supports) in RUNS_LAYOUTS
        q = B.to(runsQuadratic(rng, T, sizes, supports))
        compressed = Quadratics._compress(Quadratics._solvedForm(q),
                                          100 * ε(T))
        if B.name != "CPU"
            # On a device the passes go by whole arrays.
            @test Quadratics._rowRuns(compressed, 4) === nothing
            continue
        end
        @test Quadratics._rowRuns(compressed, sum(sizes)) === nothing
        longest = maximum(stretch -> length(stretch.rows),
                          Quadratics._groupStretches(compressed.layout,
                                                     compressed.groups))
        # The stacked columns on the host, for the magnitudes of the terms
        # of the weighted Gram matrix's sums.
        p = length(compressed.Λhost)
        U = zeros(T, sum(sizes), p)
        for group in compressed.groups
            rows = Quadratics._globalRows(compressed.layout, group.support)
            U[rows, group.columns] .= group.U
        end
        for σ in (zero(RealT), RealT(0.37)), forSolving in (true, false)
            part = Quadratics._partition(compressed, σ,
                                         sqrt(ε(T)) * compressed.dMax)
            whole = Quadratics._borderedSystem(compressed, σ, part;
                                               forSolving,
                                               runRows = typemax(Int))
            N = size(whole.B, 1)
            m = N - p
            unscaled(system) = system.B ./ system.equilibration ./
                               transpose(system.equilibration)
            # S's rows are copied, and exact; a core entry is a sum whose
            # terms have these magnitudes.
            w = [small ? zero(RealT) : inv(abs(dᵢ - σ))
                 for (small, dᵢ) in zip(part.small, compressed.d)]
            scale = zeros(RealT, N, N)
            scale[m+1:N, m+1:N] .= abs.(U)' * (w .* abs.(U))
            z = abs.(rnd(rng, RealT, N, 2))
            bound(system) = Quadratics._formationBound(
                system.formation, system.equilibration, collect(1:N), T)(z)
            for runRows in (3, 7, 16)
                runs = Quadratics._rowRuns(compressed, runRows)
                # In runs where some stretch is longer than one.
                @test (runs === nothing) == (longest <= runRows)
                runs === nothing && continue
                # The stretches and the rows that no group meets are all
                # the rows, once.
                covered = sort!(vcat(collect.(getfield.(runs.stretches,
                                                        :rows))...,
                                     collect.(runs.bare)...))
                @test covered == 1:sum(sizes)
                inRuns = Quadratics._borderedSystem(compressed, σ, part;
                                                    forSolving, runRows)
                # The same matrix to the rounding of its sums, whose
                # terms' magnitudes the diagonal's bound from above.
                @test all(abs.(unscaled(inRuns) .- unscaled(whole)) .<=
                          100 * sum(sizes) * ε(T) .* scale)
                @test inRuns.negativeRest == whole.negativeRest
                @test inRuns.formation.terms >= whole.formation.terms
                # The bound of the formation: the same products, with the
                # runs' sums counted among the rounded terms.
                ratio = inRuns.formation.terms / whole.formation.terms
                @test all(bound(inRuns) .>= bound(whole) .* (1 - 1e-8))
                @test all(bound(inRuns) .<=
                          bound(whole) .* (2 * ratio) .+ floatmin(RealT))
                @test Quadratics._inertiaCount(compressed, inRuns).value ==
                      Quadratics._inertiaCount(compressed, whole).value
            end
        end
    end
end

@testset "a solve in runs against exact references: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(83)
    for (sizes, supports) in RUNS_LAYOUTS, trial in 1:2
        n = sum(sizes)
        q = B.to(runsQuadratic(rng, T, sizes, supports))
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))
        Wc = rnd(rng, T, n, 3)
        whole = solve(q)
        wholeFields = solve(q, B.to(Wc))
        for runRows in (3, 7, 16)
            result = withRunRows(() -> solve(q), runRows)
            fields = withRunRows(() -> solve(q, B.to(Wc)), runRows)
            if B.name != "CPU"
                # A device's passes are the whole arrays', to the bit.
                @test isequal(Array(result.x), Array(whole.x))
                @test isequal(Array(fields.x), Array(wholeFields.x))
                continue
            end
            @test relativeError(result.x, A \ rhs) <= 1e3 * condition * ε(T)
            @test result.residual <= 100 * ε(T)
            @test result.status === whole.status
            @test result.negativeCount == whole.negativeCount
            @test relativeError(fields.x, A \ big.(Wc)) <=
                  1e3 * condition * ε(T)
            @test fields.residual <= 100 * ε(T)
            @test fields.negativeCount == wholeFields.negativeCount
        end
        # The minimum eigenvalue and the count by the same systems.
        B.name == "CPU" || continue
        check = definiteCheck(q)
        inRuns = withRunRows(() -> definiteCheck(q), 5)
        @test inRuns.status === check.status
        @test inRuns.negativeCount == check.negativeCount
        @test abs(inRuns.λ - check.λ) <= 1e3 * ε(T) * normBound(q)
    end
end

# The batteries above run complex arithmetic on a device, where the passes
# go by whole arrays: one complex quadratic in runs on the host.
@testset "a complex solve in runs on the host" begin
    rng = Xoshiro(84)
    T = ComplexF64
    sizes, supports = RUNS_LAYOUTS[2]
    q = runsQuadratic(rng, T, sizes, supports)
    A, rhs = exactSystem(q)
    λexact = hermitianEigen(JuliaBackend(), A)[1]
    condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))
    Wc = rnd(rng, T, sum(sizes), 2)
    whole = solve(q)
    for runRows in (3, 16)
        result = withRunRows(() -> solve(q), runRows)
        fields = withRunRows(() -> solve(q, Wc), runRows)
        @test relativeError(result.x, A \ rhs) <= 1e3 * condition * ε(T)
        @test result.residual <= 100 * ε(T)
        @test result.negativeCount == whole.negativeCount
        @test relativeError(fields.x, A \ big.(Wc)) <= 1e3 * condition * ε(T)
        @test fields.residual <= 100 * ε(T)
    end
end

# =============================================================================
# Factors not formed
# =============================================================================

# A quadratic as `runsQuadratic`'s whose groups' cores are dense, of rank
# three, so that the compression rotates their columns; with `hollow` the
# second column of each group is zero, and leaves: two factors on three
# stored columns.
function storedQuadratic(rng, T, sizes, supports; hollow = false)
    n = sum(sizes)
    d = real(T).(randn(rng, n) .* 10.0 .^ rand(rng, -2:2, n))
    k = first(first(supports))
    d[sum(sizes[1:k-1]) + rand(rng, 1:sizes[k])] = 0
    groups = map(supports) do support
        U = rnd(rng, T, sum(sizes[support]), 3)
        hollow && (U[:, 2] .= 0)
        M = rnd(rng, T, 3, 3)
        LowRank(U, rnd(rng, T, 3), M + M'; support)
    end
    return Quadratic{T}(n; b = rnd(rng, T, n), D = d, blockSizes = sizes,
                        lowRank = groups)
end

# The bordered matrix of a compressed structure at σ with the small set S,
# exactly: from its diagonal, its core and its factors, which are a group's
# columns, or its columns as stored times its rotation, multiplied out in
# BigFloat.
function exactBordered(compressed, σ, S)
    (; layout, d, groups, Λhost) = compressed
    n, p, m = length(d), length(Λhost), length(S)
    T = eltype(compressed.prototype) <: Complex ? Complex{BigFloat} : BigFloat
    U = zeros(T, n, p)
    for g in groups
        L = Quadratics._factorsOn(g)
        stored = big.(Array(Quadratics._storedColumns(g)))
        U[Quadratics._globalRows(layout, g.support), g.columns] .=
            L === nothing ? stored : stored * big.(L)
    end
    dd = big.(Array(d)) .- big(σ)
    rest = setdiff(1:n, S)
    B = zeros(T, m + p, m + p)
    B[1:m, 1:m] .= Diagonal(dd[S])
    B[1:m, m+1:end] .= U[S, :]
    B[m+1:end, 1:m] .= U[S, :]'
    G = U[rest, :]' * Diagonal(inv.(dd[rest])) * U[rest, :]
    for i in 1:p
        G[i, i] += inv(big(Λhost[i]))
    end
    B[m+1:end, m+1:end] .= .-G
    return B
end

@testset "a compression that leaves the columns as stored: $(B.name), \
          $T" for B in BACKENDS, T in precisionTypes(B)
    rng = Xoshiro(85)
    for (sizes, supports) in RUNS_LAYOUTS, hollow in (false, true)
        q = B.to(storedQuadratic(rng, T, sizes, supports; hollow))
        form = Quadratics._solvedForm(q)
        # The direct methods leave them where the passes go in runs: on
        # the host, with more rows than a run holds.
        @test Quadratics._rotatesColumns(form)
        @test withRunRows(() -> Quadratics._rotatesColumns(form), 3) ==
              (B.name != "CPU")
        formed = Quadratics._compress(form, 100 * ε(T))
        stored = Quadratics._compress(form, 100 * ε(T); rotate = false)
        @test !Quadratics._hasStored(formed)
        # On a device the columns are rotated whatever is asked, and so are
        # those of a group with fewer factors than columns, here one with a
        # column of zeros: a shift's products over the rows would pay for
        # the columns.
        @test Quadratics._hasStored(stored) == (B.name == "CPU" && !hollow)
        (B.name == "CPU" && !hollow) || continue
        # The same structure: the diagonal, the core, the offsets and the
        # columns' ranges, and factors that are the formed ones to the
        # rounding of their product.
        @test stored.d === formed.d && stored.Λhost == formed.Λhost
        @test length(stored.groups) == length(formed.groups)
        for (g, (held, group)) in enumerate(zip(stored.groups,
                                                formed.groups))
            @test held isa Quadratics._StoredGroup
            # Nothing is copied: the columns are the form's own.
            @test Quadratics._storedColumns(held) === form.lowRank[g].U
            @test held.columns == group.columns &&
                  held.support == group.support
            @test size(held.L) == (3, 3) && length(group.columns) == 3
            @test norm(held.β .- group.β) <= 16 * ε(T) * norm(group.β)
            made = Quadratics._formedGroup(held)
            @test norm(made.U .- group.U) <= 16 * ε(T) * norm(group.U)
        end
        @test !Quadratics._hasStored(Quadratics._formed(stored))
    end
    B.name == "CPU" || return
    # A group whose columns are each a factor stays as it is, and so does
    # one whose rotation cancels among its columns: two columns 10⁻⁴
    # apart with a core that takes their difference, whose products
    # through the rotation would sum terms 10⁸ times the factor's own.
    n = 30
    alone = Quadratic{T}(n; D = ones(real(T), n),
                         lowRank = LowRank(rnd(rng, T, n, 2), zeros(T, 2),
                                           Diagonal(T[2, 3])))
    @test !Quadratics._hasStored(Quadratics._compress(
        Quadratics._solvedForm(alone), 100 * ε(T); rotate = false))
    for (apart, kept) in ((1, true), (1e-4, false))
        u = rnd(rng, T, n)
        U = [u u .+ real(T)(apart) .* rnd(rng, T, n)]
        skew = Quadratic{T}(n; D = ones(real(T), n),
                            lowRank = LowRank(U, zeros(T, 2), T[2 1; 1 2]))
        compressed = Quadratics._compress(skew, 100 * ε(T); rotate = false)
        @test Quadratics._hasStored(compressed) == kept
    end
    # A group whose rotation leaves one factor is formed: one column, whose
    # products the energy split fuses.
    v = rnd(rng, T, 2)
    single = Quadratic{T}(n; D = ones(real(T), n),
                          lowRank = LowRank(rnd(rng, T, n, 2), zeros(T, 2),
                                            v * v'))
    compressed = Quadratics._compress(single, 100 * ε(T); rotate = false)
    @test length(compressed.Λhost) == 1 && !Quadratics._hasStored(compressed)
    # And so is one with fewer factors than columns, a core of rank two on
    # three columns.
    V = rnd(rng, T, 3, 2)
    M = V * Diagonal(real(T)[2, -1]) * V'
    low = Quadratic{T}(n; D = ones(real(T), n),
                       lowRank = LowRank(rnd(rng, T, n, 3), zeros(T, 3),
                                         (M + M') / 2))
    compressed = Quadratics._compress(low, 100 * ε(T); rotate = false)
    @test length(compressed.Λhost) == 2 && !Quadratics._hasStored(compressed)
end

@testset "the bordered matrix on columns as stored, and the bound of its \
          formation: $(B.name), $T" for B in BACKENDS,
                                        T in precisionTypes(B)
    B.name == "CPU" || continue
    rng = Xoshiro(86)
    RealT = real(T)
    TE = Quadratics._extendedType(T)
    for (sizes, supports) in RUNS_LAYOUTS
        q = storedQuadratic(rng, T, sizes, supports)
        form = Quadratics._solvedForm(q)
        formed = Quadratics._compress(form, 100 * ε(T))
        stored = Quadratics._compress(form, 100 * ε(T); rotate = false)
        @test Quadratics._hasStored(stored)
        A = exactSystem(q)[1]
        λ = hermitianEigen(JuliaBackend(), A)[1]
        # At shifts off the spectrum, and on an eigenvalue, where the core
        # cancels.
        for σ in (zero(RealT), RealT(0.37), RealT(λ[2])),
            forSolving in (true, false), runRows in (typemax(Int), 5)

            part = Quadratics._partition(stored, σ,
                                         sqrt(ε(T)) * stored.dMax)
            system = Quadratics._borderedSystem(stored, σ, part; forSolving,
                                                runRows)
            reference = Quadratics._borderedSystem(formed, σ, part;
                                                   forSolving, runRows)
            (; equilibration, formation) = system
            N = size(system.B, 1)
            exact = exactBordered(stored, σ, Array(system.S))
            # The matrix within the bound of its formation, which holds
            # the rotation's two products.
            bound(type) = big.(Quadratics._formationTimes(
                formation, type, Matrix{real(type)}(I, N, N)))
            unscaled = big.(system.B) ./ (equilibration .* equilibration')
            @test all(abs.(unscaled .- exact) .<= bound(T))
            # The same small set and the same count as with the factors
            # formed.
            @test Array(system.S) == Array(reference.S)
            @test system.negativeRest == reference.negativeRest
            forSolving && continue
            # The count: the formed factors' off the spectrum; on an
            # eigenvalue, where that one falls on either side, a range
            # that holds the exact counts beside it.
            count = Quadratics._inertiaCount(stored, system)
            if σ == RealT(λ[2])
                @test count.low <= 2 && count.high >= 1
            else
                @test count.value ==
                      Quadratics._inertiaCount(formed, reference).value
            end
            # Formed again in twice the precision, within that one's
            # bound, and its product with a block without the matrix.
            again = Quadratics._formedAgain(formation, equilibration,
                                            collect(1:N), TE)
            again = big.(again) ./ (equilibration .* equilibration')
            @test all(abs.(again .- exact) .<= bound(TE))
            V = rnd(rng, T, N, 2)
            KV = Quadratics._formedTimes(formation, equilibration, V, TE)
            scaled = exact .* equilibration .* equilibration'
            a, b = Quadratics._formationUnits(TE)
            terms = formation.terms + N
            within = Quadratics._formationBound(formation, equilibration,
                                                collect(1:N), TE, terms)
            @test all(abs.(big.(KV) .- scaled * big.(V)) .<=
                      big.(within(abs.(V))) .+
                      (a * terms + b) * eps(real(TE)) .*
                      (abs.(scaled) * abs.(big.(V))))
        end
    end
end

@testset "solves and checks on columns as stored: $(B.name), $T" for
        B in BACKENDS, T in precisionTypes(B)
    B.name == "CPU" || continue
    rng = Xoshiro(87)
    for (sizes, supports) in RUNS_LAYOUTS, hollow in (false, true)
        n = sum(sizes)
        q = storedQuadratic(rng, T, sizes, supports; hollow)
        A, rhs = exactSystem(q)
        λexact = hermitianEigen(JuliaBackend(), A)[1]
        condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))
        Wc = rnd(rng, T, n, 3)
        whole, wholeFields, check = solve(q), solve(q, Wc), definiteCheck(q)
        withRunRows(5) do
            # A solve's structure holds the columns as stored (but those
            # of a group with a column of zeros, which is formed).
            form = Quadratics._solvedForm(q)
            systems = Quadratics._ShiftedSystems(form, DirectSolve(T),
                                                 Quadratics.Workspace())
            @test Quadratics._hasStored(last(systems.fixed)) == !hollow
            # A check's holds formed factors, and a solve's structure
            # serves it only where it does: the systems of a check from a
            # solve's are those from the quadratic, to the bit.
            eigen = DirectEigen(real(T))
            fresh = last(Quadratics._ShiftedSystems(
                form, eigen, Quadratics.Workspace()).fixed)
            later = Quadratics._ShiftedSystems(systems, eigen,
                                               Quadratics.Workspace())
            @test !Quadratics._hasStored(fresh)
            @test hollow == (last(later.fixed) === last(systems.fixed))
            @test later.normA == systems.normA && later.dMax == systems.dMax
            @test last(later.fixed).Λhost == fresh.Λhost
            @test all(zip(last(later.fixed).groups, fresh.groups)) do (a, b)
                a.U == b.U && a.β == b.β && a.columns == b.columns
            end
            @test last(Quadratics._ShiftedSystems(
                systems, DirectSolve(T), Quadratics.Workspace()).fixed) ===
                  last(systems.fixed)
            result, fields = solve(q), solve(q, Wc)
            @test relativeError(result.x, A \ rhs) <= 1e3 * condition * ε(T)
            @test result.residual <= 100 * ε(T)
            @test result.status === whole.status
            @test result.negativeCount == whole.negativeCount
            @test relativeError(fields.x, A \ big.(Wc)) <=
                  1e3 * condition * ε(T)
            @test fields.residual <= 100 * ε(T)
            @test fields.negativeCount == wholeFields.negativeCount
            inRuns = definiteCheck(q)
            @test inRuns.status === check.status
            @test inRuns.negativeCount == check.negativeCount
            @test abs(inRuns.λ - check.λ) <= 1e3 * ε(T) * normBound(q)
            # The energy split, which a Lagrangian's products take, through
            # the same structure: A⁻¹C for given columns.
            workspace = Quadratics.Workspace()
            setup = Quadratics._directSetup(DirectSolve(T), form, workspace)
            @test Quadratics._hasStored(setup.compressed) == !hollow
            Z = Quadratics._splitSolve!(similar(Wc), setup, form, copy(Wc),
                                        workspace)
            @test relativeError(Z, A \ big.(Wc)) <= 1e3 * condition * ε(T)
        end
    end
end

# The eigenvalues below σ of a compressed structure, counted exactly, in
# rational arithmetic: of its diagonal, its core and its factors, which are
# a group's columns, or its columns as stored times its rotation,
# multiplied out. The rows with dᵢ ≠ σ leave the arrow
# [D − σ U₊; U₊ᴴ −Λ⁻¹] through the diagonal, the rest is eliminated
# exactly, and Λ's positive eigenvalues come off (Haynsworth's formula).
function exactCountBelow(compressed, σ)
    Q = Rational{BigInt}
    exact(x) = x isa Complex ? complex(Q(big(real(x))), Q(big(imag(x)))) :
                               Q(big(x))
    (; layout, d, groups, Λhost) = compressed
    δ = exact.(Array(d)) .- exact(σ)
    p = length(Λhost)
    E = eltype(compressed.prototype) <: Complex ? Complex{Q} : Q
    U = zeros(E, length(δ), p)
    for g in groups
        L = Quadratics._factorsOn(g)
        stored = exact.(Array(Quadratics._storedColumns(g)))
        U[Quadratics._globalRows(layout, g.support), g.columns] .=
            L === nothing ? stored : stored * exact.(L)
    end
    core = Matrix{E}(Diagonal(-1 .// exact.(Λhost)))
    kept = findall(iszero, δ)
    for i in setdiff(eachindex(δ), kept)
        core .-= (conj.(U[i, :]) * transpose(U[i, :])) ./ δ[i]
    end
    m₀ = length(kept)
    arrow = zeros(E, m₀ + p, m₀ + p)
    arrow[1:m₀, m₀+1:end] .= U[kept, :]
    arrow[m₀+1:end, 1:m₀] .= U[kept, :]'
    arrow[m₀+1:end, m₀+1:end] .= core
    return count(<(0), δ) + exactInertia(arrow)[2] - count(>(0), Λhost)
end

@testset "the count where the diagonal is flat, on columns as stored: \
          $(B.name), $T" for B in BACKENDS, T in precisionTypes(B)
    B.name == "CPU" || continue
    # D + UCUᴴ of 96 rows whose diagonal is flat, or a cluster, with three
    # columns and a dense core, which the compression rotates: with the run
    # length lowered the columns of a solve's systems stay as stored (a
    # check's are formed), and the rows of U₊ that the count with the small
    # set emptied reads (developer notes §6, "The count where the diagonal
    # is flat") are products with L. On the flat
    # value and beside it, on a cluster's entry, inside the cluster and
    # outside, the count is certain and the exact count of the structure
    # as compressed, taken alone and read off a system built for solving.
    rng = Xoshiro(89)
    n = 96
    @test n >= Quadratics._EMPTIED_FROM
    for width in (0.0, 1e-9, 1e-3)
        d = 0.2 .* (1 .+ width .* rand(rng, n))
        M = rnd(rng, T, 3, 3)
        q = Quadratic{T}(n; D = Diagonal(real(T).(d)),
                         lowRank = [LowRank(rnd(rng, T, n, 3), zeros(T, 3),
                                            M + M')])
        lo, hi = extrema(d)
        shifts = width == 0 ?
                 [lo + k * eps(lo) for k in (-4096, -1, 0, 1, 4096)] :
                 [lo; [lo + place * (hi - lo) for place in (-0.5, 0.3, 1.5)]]
        withRunRows(5) do
            systems = Quadratics._ShiftedSystems(q, DirectSolve(T),
                                                 Quadratics.Workspace())
            compressed = last(systems.fixed)
            @test Quadratics._hasStored(compressed)
            @test !Quadratics._hasStored(last(Quadratics._ShiftedSystems(
                q, InertiaCount(real(T)), Quadratics.Workspace()).fixed))
            for σ in shifts
                reference = exactCountBelow(compressed, σ)
                alone = Quadratics._countBelowAt(systems, σ)
                solving = Quadratics._inertiaCount(
                    Quadratics._structureAt(systems, σ))
                for found in (alone, solving)
                    @test found.low <= reference <= found.high
                    @test Quadratics._isCertain(found)
                    Quadratics._isCertain(found) &&
                        @test found.value == reference
                end
            end
            width == 0 || return
            # On the flat value the count is the rank's: every row is at
            # the shift, the rows of U₊ are stored·L as computed, within
            # the bound that the rank's certificate takes with them of the
            # product in BigFloat, and of full column rank within it.
            part = Quadratics._partition(compressed, lo, zero(real(T)))
            Δ = Quadratics._factorRowsBound(compressed, part.S)
            group = only(compressed.groups)
            product = big.(Array(Quadratics._storedColumns(group))) *
                      big.(Quadratics._factorsOn(group))
            @test length(part.S) == n && size(Δ) == size(part.US)
            @test all(abs.(big.(part.US) .- product[Array(part.S), :]) .<=
                      big.(Δ))
            @test Quadratics._fullColumnRank(part.US, Δ)
            @test Quadratics._emptiedCount(compressed, lo,
                                           Quadratics.Workspace()).value ==
                  exactCountBelow(compressed, lo)
        end
    end
    # The same count with the factors formed has no such bound to take.
    formed = Quadratics._compress(Quadratics._solvedForm(
        randomQuadratic(rng, T, 12)), 100 * ε(T))
    @test Quadratics._factorRowsBound(formed, 1:12) === nothing
    # The bound in the rank's certificate: a matrix whose least singular
    # value the working precision resolves is of full column rank as it
    # is, and within a bound far below that value; within one that reaches
    # it, not certainly.
    full = rnd(rng, T, 70, 2)
    near = hcat(full, full[:, 1] .+ full[:, 2] .+
                      T(1e-5) .* rnd(rng, T, 70))
    @test Quadratics._fullColumnRank(near)
    @test Quadratics._fullColumnRank(near, zeros(real(T), 70, 3))
    @test Quadratics._fullColumnRank(near, fill(real(T)(1e-13), 70, 3))
    @test !Quadratics._fullColumnRank(near, fill(real(T)(1e-4), 70, 3))
end

# The complex products of the rotation, on the host (the batteries above
# run complex arithmetic on a device, where the columns are rotated).
@testset "complex columns as stored, on the host" begin
    rng = Xoshiro(88)
    T = ComplexF64
    sizes, supports = RUNS_LAYOUTS[2]
    q = storedQuadratic(rng, T, sizes, supports)
    form = Quadratics._solvedForm(q)
    stored = Quadratics._compress(form, 100 * ε(T); rotate = false)
    @test Quadratics._hasStored(stored)
    for σ in (0.0, 0.37), runRows in (typemax(Int), 5)
        part = Quadratics._partition(stored, σ, sqrt(ε(T)) * stored.dMax)
        system = Quadratics._borderedSystem(stored, σ, part;
                                            forSolving = false, runRows)
        (; equilibration, formation) = system
        N = size(system.B, 1)
        exact = exactBordered(stored, σ, Array(system.S))
        unscaled = big.(system.B) ./ (equilibration .* equilibration')
        @test all(abs.(unscaled .- exact) .<=
                  big.(Quadratics._formationTimes(
                      formation, T, Matrix{Float64}(I, N, N))))
        TE = Quadratics._extendedType(T)
        again = big.(Quadratics._formedAgain(formation, equilibration,
                                             collect(1:N), TE)) ./
                (equilibration .* equilibration')
        @test all(abs.(again .- exact) .<=
                  big.(Quadratics._formationTimes(
                      formation, TE, Matrix{real(TE)}(I, N, N))))
    end
    A, rhs = exactSystem(q)
    λexact = hermitianEigen(JuliaBackend(), A)[1]
    condition = Float64(maximum(abs, λexact) / minimum(abs, λexact))
    result = withRunRows(() -> solve(q), 5)
    @test relativeError(result.x, A \ rhs) <= 1e3 * condition * ε(T)
    @test result.residual <= 100 * ε(T)
    @test result.negativeCount == solve(q).negativeCount
end
