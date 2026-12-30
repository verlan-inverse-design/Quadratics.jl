# The direct methods' passes over the rows in runs (src/solve/stages.jl;
# developer notes §6, "The passes over the rows in runs"): the bordered
# system, the bound of its formation and a solve's two halves, taken a run
# of rows at a time on Julia's threads, against the same by whole arrays and
# against the dense reference in BigFloat.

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
# The columns' basis: its remainders a run of rows at a time
# =============================================================================

# The columns `J` less the multiples `r` of the columns `K`, as the basis
# forms them (`_remainders`), on a basis that is the columns themselves.
function remaindersOf(U::AbstractMatrix{T}, J, K, r) where {T}
    count = size(U, 2)
    basis = Quadratics._ColumnBasis{T, typeof(U)}(
        collect(1:count), zeros(Int, count), nothing, zeros(T, count, count),
        Matrix{T}(I, count, count), zeros(T, count, count), zeros(T, count),
        zeros(T, count), Int[], zeros(T, 0, 0))
    high, low = Quadratics._remainders(U, basis, nothing, collect(J),
                                       collect(K), r)
    return Array(high), Array(low)
end

@testset "the basis's remainders in runs, to the bit: $(B.name), $T" for
        B in BACKENDS, T in precisionTypes(B)
    # Every entry of u_J − U_K r, and of what its rounding lost, is its own
    # row's and its own column's alone: taken a run of rows at a time, on
    # however many tasks, the two are the whole arrays' to the bit, and
    # together the difference to twice the working precision. On a device
    # the pass goes by whole arrays, whatever the run length. Then a group
    # on its basis, of columns of which a quarter are combinations of the
    # others and of pairs of multiples whose cores nearly cancel: the same
    # bits in runs (the solve's own passes sum a run at a time, and are held
    # to the exact references above).
    rng = Xoshiro(86)
    RealT = real(T)
    n, count = 61, 7
    hosts = B.name == "CPU" && T === Float64 ? (T, ComplexF64) : (T,)
    for S in hosts
        to = S === T ? B.to : identity
        U = rnd(rng, S, n, count)
        J, K = 6:7, 1:5
        r = rnd(rng, S, length(K), length(J))
        r[3, :] .= 0                       # a kept column that takes nothing
        whole = withRunRows(() -> remaindersOf(to(U), J, K, r), typemax(Int))
        for runRows in (1, 7, 16, 60)
            @test isequal(withRunRows(() -> remaindersOf(to(U), J, K, r),
                                      runRows), whole)
        end
        exact = big.(U[:, J]) .- big.(U[:, K]) * big.(r)
        terms = abs.(big.(U[:, J])) .+ abs.(big.(U[:, K])) * abs.(big.(r))
        @test all(abs.(big.(whole[1]) .+ big.(whole[2]) .- exact) .<=
                  64 * big(ε(S))^2 .* terms)
        # The step to the basis.
        free = 6
        V = rnd(rng, S, n, free)
        M = rnd(rng, S, free + 2, free + 2)
        dependent = Quadratic{S}(
            n; b = rnd(rng, S, n), D = Diagonal(RealT.(1 .+ rand(rng, n))),
            lowRank = [LowRank{S}(hcat(V, V * rnd(rng, S, free, 2)),
                                  zeros(S, free + 2), (M + M') / 2)])
        weights = RealT.(2.0 .^ rand(rng, 0:20, free))
        cancelling = Quadratic{S}(
            n; b = rnd(rng, S, n), D = Diagonal(RealT.(1 .+ rand(rng, n))),
            lowRank = [LowRank{S}(
                hcat(V, V .* RealT.(1 .+ 2.0 .^ rand(rng, -2:2, 1, free))),
                zeros(S, 2free),
                Matrix{S}(Diagonal(vcat(weights, -weights .*
                                        (1 .+ 8 .* ε(S) .* (1:free))))))])
        for q in (to(dependent), to(cancelling))
            onBasis() = [(Array(g.U), Array(g.β), Array(g.C))
                         for g in Quadratics._onColumnBasis(q).lowRank]
            whole = withRunRows(onBasis, typemax(Int))
            for runRows in (3, 16)
                @test isequal(withRunRows(onBasis, runRows), whole)
            end
        end
    end
    # The pieces: runs of the length asked, the last one shorter; none for
    # an array of one run, and none on a device.
    @test Quadratics._rowPieces(zeros(10, 2), 4) == [1:4, 5:8, 9:10]
    @test Quadratics._rowPieces(zeros(10), 5) == [1:5, 6:10]
    @test Quadratics._rowPieces(zeros(4, 2), 4) === nothing
    @test (Quadratics._rowPieces(B.to(zeros(T, 10, 2)), 4) === nothing) ==
          (B.name != "CPU")
end
