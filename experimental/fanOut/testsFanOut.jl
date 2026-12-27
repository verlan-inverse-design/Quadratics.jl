# The tests of fanOut.jl, run by hand (CI does not run this folder). From
# the repository's root, from an environment with JLArrays (the tests'), or
# with CUDA.jl too for the last set:
#
#     julia --project=ENV --threads=4 experimental/fanOut/testsFanOut.jl
#     julia --project=ENV --threads=4 experimental/fanOut/testsFanOut.jl cuda
#
# A fanned-out point is held against `solveFast` on the same setup, which
# makes the same small systems from the same sums in another order, and
# against the exact solution in BigFloat where the quadratic is small.
using LinearAlgebra, Random, Test
using JLArrays
include(joinpath(@__DIR__, "..", "familyForms", "measureFast.jl"))
include(joinpath(@__DIR__, "fanOut.jl"))
using .FanOut: FanOut, fanOut, gather, loadPoint, solvePoint!

JLArrays.allowscalar(false)
const CUDA_TOO = "cuda" in ARGS
CUDA_TOO && @eval using CUDA

apartFrom(x, y)::Float64 = Float64(norm(big.(x) .- big.(y)) / norm(big.(y)))

# A fanned-out point of q on its setup, by the keywords of `fanOut` and of
# `solvePoint!`: the result, and x on the host.
function fanned(setup, q, B = nothing; rounds = 6, hostTasks = false,
                options...)::Tuple
    fan = fanOut(setup; options...)
    point = loadPoint(fan, q, B)
    result = solvePoint!(fan, point, q; rounds, hostTasks)
    x = gather(fan, point)
    return result, B === nothing ? vec(x) : x
end

const QUADRATICS = [
    "one block" => timed(1, 1000, 6),
    "four blocks" => timed(4, 500, 10),
    "pairs" => inPairs(8, 200, 4),
    "a chain" => inChain(8, 200)]

@testset "a fanned-out point is solveFast's" begin
    for (name, q) in QUADRATICS
        setup = formsSetup(q)
        fast = solveFast(setup, q; estimate = false)
        @testset "$name" begin
            result, x = fanned(setup, q)
            @test result.status == fast.status
            @test result.negativeCount == fast.negativeCount
            @test result.wide == fast.wide
            @test apartFrom(x, fast.x) <= 64 * eps()
            # In runs of rows, on three workers, and with the weighted
            # columns formed a panel at a time: other sums, the same point.
            for options in ((; chunk = 137), (; chunk = 137, workers = 3),
                            (; panel = 64), (; chunk = 300, panel = 100,
                                             workers = 2))
                again, y = fanned(setup, q; options...)
                @test again.status == fast.status
                @test again.negativeCount == fast.negativeCount
                @test apartFrom(y, fast.x) <= 64 * eps()
            end
            _, hosted = fanned(setup, q; hostTasks = true, workers = 2)
            @test apartFrom(hosted, fast.x) <= 64 * eps()
            # The fields of three columns.
            B = randn(Xoshiro(3), q.n, 3)
            fields = solveFast(setup, q, B; estimate = false)
            result, Y = fanned(setup, q, B; chunk = 211, workers = 2)
            @test result.status == fields.status
            @test apartFrom(Y, fields.x) <= 64 * eps()
        end
    end
end

@testset "what crosses is small" begin
    q = timed(1, 4000, 6)
    setup = formsSetup(q)
    fan = fanOut(setup; chunk = 1000)
    point = loadPoint(fan, q)
    result = solvePoint!(fan, point, q; rounds = 1)
    m = only(setup.parts).m
    # Four units of m columns: m(m + 1) numbers a unit for the Gram
    # matrix and h, 2m for the round's products, 2 for its sizes; and m
    # coefficients each way twice.
    @test result.crossed.toHost == 4 * 8 * (m * (m + 1) + 2m + 2)
    @test result.crossed.toDevice == 4 * 8 * 2m
    @test result.crossed.reads == 4 * 4
    @test result.crossed.sends == 4 * 2
    @test result.rounds == 1
    @test all(>=(0), values(result.seconds))
end

@testset "against the exact solution" begin
    # Eight families of three columns on 300 rows, two of them in another's
    # directions, at a weight of 10⁸: the terms cancel, and the cores are
    # formed in twice the precision.
    for seed in 1:5
        rng = Xoshiro(seed)
        made = [heavy(rng, randn(rng, 300, 3), 1e8) for _ in 1:6]
        push!(made, heavy(rng, made[1][1] * randn(rng, 3, 3), 1e8),
              heavy(rng, made[2][1] * randn(rng, 3, 3), 1e8))
        q = quadratic(rng, [300], made)
        x = exact(q)
        setup = formsSetup(q)
        result, y = fanned(setup, q; chunk = 77, workers = 2)
        @test result.status == :converged
        @test apartFrom(y, x) <= 64 * eps()
        @test apartFrom(solveFast(setup, q).x, x) <= 64 * eps()
    end
end

@testset "what the prototype refuses" begin
    q = timed(1, 100, 6)                         # 100 rows for 24 columns
    setup = formsSetup(q)
    @test_throws ArgumentError loadPoint(fanOut(setup), q)
    wide = timed(1, 1000, 6)
    light = Quadratic{Float64}(wide.n; b = wide.b,
                               D = Diagonal([1e-3; wide.D.diag[2:end]]),
                               lowRank = wide.lowRank)
    @test_throws ArgumentError loadPoint(fanOut(formsSetup(light)), light)
    @test_throws ArgumentError loadPoint(fanOut(formsSetup(wide)),
                                         timed(1, 1000, 5))
end

@testset "on a device's arrays: JLArray" begin
    for (name, q) in QUADRATICS
        setup = formsSetup(q)
        fast = solveFast(setup, q; estimate = false)
        result, x = fanned(setup, q; to = JLArray, chunk = 301, panel = 128)
        @test result.status == fast.status
        @test result.negativeCount == fast.negativeCount
        @test apartFrom(x, fast.x) <= 64 * eps()
    end
end

CUDA_TOO && @testset "on a device's arrays: CuArray" begin
    for (name, q) in QUADRATICS
        setup = formsSetup(q)
        fast = solveFast(setup, q; estimate = false)
        for options in ((;), (; chunk = 301, panel = 128, workers = 2))
            result, x = fanned(setup, q; to = CuArray,
                               synchronize = CUDA.synchronize, options...)
            @test result.status == fast.status
            @test result.negativeCount == fast.negativeCount
            @test apartFrom(x, fast.x) <= 64 * eps()
        end
    end
end
