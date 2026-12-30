# The merged solve on devices: its tests, run by hand (CI does not run
# them). From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/devices.jl
#     QUADRATICS_CUDA=true julia --project=ENV experimental/mergedFactor/devices.jl
#
# The backends are those of the package's tests (test/helpers.jl's
# `BACKENDS`, through packageExamples.jl): JLArrays, GPUArrays' reference
# backend, which runs on the CPU with scalar indexing disallowed, so that a
# path that would be slow or illegal on a device throws; and with
# QUADRATICS_CUDA=true CuArrays (ENV then needs CUDA.jl).
#
# A quadratic is made on the host, moved to the device and solved there.
# The factored form's point is made on the device: the solution is the
# device's array, within the host tests' bounds of the exact one (errors
# are ‖x̂ − x‖/(ε‖x‖) against BigFloat solutions of the quadratic as stored,
# as in tests.jl), with the exact count. What takes the host's wide type
# over the rows (a wall's span, rule parts, the dense solve, the rounds) is
# done there and brought back.
using Test
include(joinpath(@__DIR__, "accuracy.jl"))
include(joinpath(@__DIR__, "packageExamples.jl"))
using .PackageExamples: BACKENDS, ruleQuadratic, RULE_SHAPES, heldReference,
    onS, rnd
const Q = Quadratics

# The exact solution of q (any quadratic without rule parts), and the count
# of A's negative eigenvalues on the equalities' subspace.
function exactOf(q::Quadratic)::Tuple
    held = any(g -> g.hard, something(q.lowRank, ()))
    x, A = exactAny(q)
    held || return x, exactInertia(A)[1]
    r = Q.isMixed(q) ? Q._realification(q; phases = false) : q
    return x, count(<(0), heldReference(r).values)
end

# q solved on the backend B: the factored form (or what `o` asks for)
# without rounds and with one, the counts, and where the arrays are.
function onDevice(B, q::Quadratic; bound::Real = 30, factor = nothing,
                  counted::Bool = true, certified::Bool = counted, o...)
    x, negatives = exactOf(q)
    T = real(eltype(Q.isMixed(q) ? Q._realification(q) : q))
    moved = B.to(q)
    found = mergedSolve(moved; o...)
    setprecision(BigFloat, BITS) do
        @test found.x isa B.array
        @test errorIn(Array(found.x), x, T) <= bound
        @test errorIn(Array(mergedSolve(moved; rounds = 1, o...).x), x, T) <= 2
        counted && @test found.negativeCount == negatives
        certified && @test mergedSolve(moved; count = :certified, o...
                                       ).negativeCount == negatives
        factor === nothing || @test found.done.factor === factor
    end
    return found
end

# A program of experimental/columnFactor's families in Float32: its numbers
# rounded, the quadratic then what is stored.
function single(q::Quadratic{Float64})::Quadratic{Float32}
    groups = [LowRank{Float32}(Float32.(g.U), Float32.(g.β), Float32.(g.C))
              for g in q.lowRank]
    return Quadratic{Float32}(q.n; b = Float32.(q.b),
                              D = Diagonal(Float32.(q.D.diag)),
                              lowRank = groups)
end

@testset "the merged solve on devices" begin
    for B in BACKENDS[2:end]
        @testset "$(B.name)" begin
            rng = Xoshiro(5)
            n, half = 40, 20
            d, b = 1 .+ rand(rng, n), randn(rng, n)
            g = LowRank{Float64}(randn(rng, n, 5), randn(rng, 5),
                                 Matrix(Diagonal([1e10, 1e6, 1e3, 1.0, -0.5])))
            across = LowRank{Float64}(Array(g.U), Array(g.β), Array(g.C);
                                      support = [1, 2])
            g₁ = LowRank{Float64}(randn(rng, half, 3), randn(rng, 3),
                                  Matrix(Diagonal([1e8, 1e3, 1.0]));
                                  support = [1])
            g₂ = LowRank{Float64}(randn(rng, half, 4), randn(rng, 4),
                                  Matrix(Diagonal([1e6, 1e2, 1.0, -0.3]));
                                  support = [2])
            e = Q.Equalities(randn(rng, n, 2), randn(rng, 2))
            blocks = (; blockSizes = [half, half])

            @testset "the factored form over the rows" begin
                # Flat diagonals, a spread down and up, and a few entries
                # zero, negative or tiny (rows raised), cores of both signs.
                for seed in 1:2
                    onDevice(B, spreadProgram(:flat, 64, 8, 0, seed);
                             dense = false, factor = :held)
                    onDevice(B, spreadProgram(:down, 64, 8, 8, seed);
                             dense = false, bound = 100)
                    onDevice(B, spreadProgram(:up, 64, 8, 8, seed);
                             dense = false, bound = 100)
                    few = onDevice(B, signsProgram(:diagonal, 64, 8, 4, seed);
                                   dense = false, bound = 100)
                    @test few.done.raised > 0
                    onDevice(B, signsProgram(:cores, 64, 8, 4, seed);
                             dense = false, bound = 100)
                end
                # Equalities, the diagonal in parts with centres, a complex
                # field.
                onDevice(B, Quadratic{Float64}(n; b, D = d, lowRank = [g, e]);
                         dense = false)
                onDevice(B, Quadratic{Float64}(
                    n; b, lowRank = [g],
                    D = Q.OffsetDiagonal(d, 1e4 .* randn(rng, n)));
                         dense = false)
                onDevice(B, Quadratic{ComplexF64}(
                    n; b = randn(rng, ComplexF64, n), D = d,
                    lowRank = [LowRank{ComplexF64}(
                        randn(rng, ComplexF64, n, 4),
                        randn(rng, ComplexF64, 4),
                        Matrix{ComplexF64}(Diagonal([1e10, 1e5, 1.0,
                                                     -0.5])))]);
                         dense = false)
            end

            @testset "couplings, blocks, sets and mixed fields" begin
                # The point in the basis of the pointwise factorization.
                onDevice(B, Quadratic{Float64}(
                    n; b, D = 2 .+ d, blocks..., lowRank = [across],
                    couplings = Q.PointwiseCoupling(
                        1, 2, 0.5 .* randn(rng, half))); dense = false)
                # Blocks that nothing joins, each solved on the device; the
                # same as one basis on every row; and sets that a coupling
                # joins, their columns scattered onto their rows.
                separate = Quadratic{Float64}(n; b, D = d, blocks...,
                                              lowRank = [g₁, g₂])
                onDevice(B, separate; dense = false, factor = :apart)
                onDevice(B, separate; dense = false, apart = false,
                         factor = :held)
                onDevice(B, Quadratic{Float64}(
                    n; b, D = 2 .+ d, blocks..., lowRank = [g₁, g₂],
                    couplings = Q.PointwiseCoupling(
                        1, 2, collect(1:5), collect(1:5),
                        0.5 .* randn(rng, 5))); dense = false)
                # Mixed fields, on the realification's rows.
                onDevice(B, Quadratic(
                    28; blockSizes = [12, 8], fields = [:real, :complex],
                    b = randn(rng, 28), D = 1 .+ rand(rng, 28),
                    lowRank = [LowRank(randn(rng, 12, 2), randn(rng, 2),
                                       Matrix(Diagonal([1e6, 1.0]));
                                       support = [1]),
                               LowRank(randn(rng, ComplexF64, 8, 3),
                                       randn(rng, ComplexF64, 3),
                                       Matrix{ComplexF64}(Diagonal(
                                           [1e8, 1e4, 1.0]));
                                       support = [2])]); dense = false)
            end

            @testset "held from point to point, columns of right-hand sides" begin
                held = MF.Held()
                program(k) = Quadratic{Float64}(n; b, D = k .* d,
                                                lowRank = [g, e])
                for k in 1:3
                    x, _ = exactOf(program(k))
                    found = mergedSolve(B.to(program(k)); held, dense = false,
                                        rounds = 1)
                    setprecision(BigFloat, BITS) do
                        @test errorIn(Array(found.x), x, Float64) <= 2
                    end
                end
                @test held.made == 1
                @test held.served == 2
                # (Rows raised at a point start raised at the next.)
                few = signsProgram(:diagonal, 64, 8, 4, 1)
                held = MF.Held()
                for k in 1:3
                    at = Quadratic{Float64}(64; b = few.b,
                                            D = Diagonal(k .* few.D.diag),
                                            lowRank = few.lowRank)
                    x, _ = exactOf(at)
                    found = mergedSolve(B.to(at); held, dense = false,
                                        rounds = 1)
                    setprecision(BigFloat, BITS) do
                        @test errorIn(Array(found.x), x, Float64) <= 2
                    end
                    @test found.done.raised > 0
                end
                @test held.made == 1
                q = Quadratic{Float64}(n; b, D = d, lowRank = [g])
                _, A = exactAny(q)
                moved = B.to(q)
                point = MF.pointOf(moved; dense = false)
                @test point isa MF.PointFactor
                @test point.setup.QE isa B.array
                w = randn(rng, n, 2)
                for columns in (w, B.to(w))
                    y, _ = MF.solveAt(point, moved, columns; rounds = 1)
                    @test y isa B.array
                    setprecision(BigFloat, BITS) do
                        @test errorIn(Array(y), A \ big.(w), Float64) <= 2
                    end
                end
            end

            @testset "what the host's wide type takes" begin
                # The dense solve where it suits, a wall's span, and rule
                # parts: made on the host, the solution brought back.
                small = Quadratic{Float64}(
                    12; b = randn(rng, 12), D = Diagonal(1 .+ rand(rng, 12)),
                    lowRank = [LowRank{Float64}(
                        randn(rng, 12, 14), randn(rng, 14),
                        Matrix(Diagonal(10 .^ (6 .* rand(rng, 14)))))])
                onDevice(B, small; bound = 2, factor = :dense)
                @test MF.pointOf(B.to(small)) isa MF.OnHost
                q = Quadratic{Float64}(n; b, D = d, lowRank = [g])
                x, A = exactAny(q)
                Z = eigen(Symmetric(Float64.(A))).vectors[:, 1:1]
                for wall in (Z, B.to(Z))
                    walled = mergedSolve(B.to(q); wall, dense = false,
                                         rounds = 1)
                    @test walled.x isa B.array
                    @test walled.done.span == 1
                    setprecision(BigFloat, BITS) do
                        @test errorIn(Array(walled.x), x, Float64) <= 2
                    end
                end
                stiff = sizes -> [LowRank(rnd(MersenneTwister(77), Float64,
                                              sum(sizes), 3),
                                          rnd(MersenneTwister(78), Float64, 3),
                                          Matrix(Diagonal([1e10, 1e5, 1.0])))]
                ruled = ruleQuadratic(MersenneTwister(104), Float64;
                                      RULE_SHAPES[4]..., shift = 3.0,
                                      extra = stiff)
                reference = heldReference(ruled)
                found = mergedSolve(B.to(ruled); rounds = 1)
                @test found.x isa B.array
                @test found.done.factor === :rules
                @test Float64(norm(big.(Array(found.x)) .- onS(reference)) /
                              norm(onS(reference))) <= 2 * eps()
                @test found.negativeCount == count(<(0), reference.values)
            end

            @testset "Float32" begin
                # The working precision Float32, the wide type Float64: the
                # host's and the device's.
                for seed in 1:2, where in (identity, B.to)
                    q = single(spreadProgram(:flat, 64, 8, 0, seed))
                    x, A = exactAny(q)
                    found = mergedSolve(where(q); dense = false)
                    setprecision(BigFloat, BITS) do
                        @test eltype(found.x) === Float32
                        @test errorIn(Array(found.x), x, Float32) <= 100
                        @test errorIn(Array(mergedSolve(
                                  where(q); dense = false, rounds = 1).x), x,
                                      Float32) <= 2
                        @test found.negativeCount == exactInertia(A)[1]
                    end
                end
            end
        end
    end
end
