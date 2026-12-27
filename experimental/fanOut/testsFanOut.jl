# The tests of fanOut.jl, run by hand (CI does not run this folder). From
# the repository's root, from an environment with JLArrays (the tests'), or
# with CUDA.jl too for the last set:
#
#     julia --project=ENV --threads=4 experimental/fanOut/testsFanOut.jl
#     julia --project=ENV --threads=4 experimental/fanOut/testsFanOut.jl cuda
#
# A fanned-out point is held against `solveFast` on the same setup, which
# makes the same small systems from the same sums in another order, and
# against the exact solution in BigFloat where the quadratic is small; a
# point on several workers, and one whose columns stay on the host, against
# the same point on one worker and with its columns there, bit for bit.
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
    result = solvePoint!(fan, point; rounds, hostTasks)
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

@testset "the same bits on any number of workers" begin
    # With the runs of rows fixed, which worker has a unit changes nothing
    # of what it computes, and the host adds the units' parts in the units'
    # order: the point is the same to the last bit on one worker and on
    # five, with the parts' small systems in tasks or not.
    for (name, q) in QUADRATICS
        setup = formsSetup(q)
        result, x = fanned(setup, q; chunk = 137)
        for options in ((; workers = 2), (; workers = 5),
                        (; workers = 3, hostTasks = true))
            again, y = fanned(setup, q; chunk = 137, options...)
            @test y == x
            @test again.uncertainty == result.uncertainty
            @test again.rounds == result.rounds
        end
        _, onJL = fanned(setup, q; chunk = 137, to = JLArray)
        _, onJL3 = fanned(setup, q; chunk = 137, to = JLArray, workers = 3)
        @test onJL3 == onJL
    end
end

@testset "where the columns live changes no bit" begin
    # Columns that stay on the host and pass through the worker a panel at
    # a time give the point of columns that live there, taken by the same
    # panels: every stage does the same operations on the same rows.
    for (name, q) in QUADRATICS
        setup = formsSetup(q)
        fast = solveFast(setup, q; estimate = false)
        for to in (identity, JLArray), more in ((;), (; chunk = 137,
                                                      workers = 3))
            result, x = fanned(setup, q; to, panel = 50, more...)
            again, y = fanned(setup, q; to, panel = 50, streamed = true,
                              more...)
            @test y == x
            @test again.uncertainty == result.uncertainty
            @test again.rounds == result.rounds
            @test apartFrom(y, fast.x) <= 64 * eps()
        end
        # Each stage takes each panel once: with one round the columns
        # cross three times, and what crosses beside them is as it was.
        fan = fanOut(setup; panel = 50, streamed = true)
        once = solvePoint!(fan, loadPoint(fan, q); rounds = 1)
        columns = sum(length(unit.rows) * length(unit.touching)
                      for unit in fan.units)
        @test once.crossed.streamed == 3 * 8 * columns
        @test once.crossed.panels == 3 * sum(length(unit.held)
                                             for unit in fan.units)
        resident = fanOut(setup; panel = 50)
        beside = solvePoint!(resident, loadPoint(resident, q); rounds = 1)
        @test beside.crossed.streamed == 0
        @test once.crossed.toHost == beside.crossed.toHost
        @test once.crossed.toDevice == beside.crossed.toDevice
    end
    @test_throws ArgumentError fanOut(formsSetup(timed(1, 1000, 6));
                                      streamed = true)
end

@testset "a budget decides, and changes no bit" begin
    # What a fan needs is known from the setup; with a budget its vectors
    # and buffers come first, then as many runs' columns as fit, and the
    # others are streamed. The point is the same to the last bit whatever
    # the budget, and with the next panel copied ahead.
    for (name, q) in QUADRATICS, to in (identity, JLArray)
        setup = formsSetup(q)
        options = (; to, chunk = 137, panel = 50)
        _, x = fanned(setup, q; options...)
        for ahead in (false, true)
            need = FanOut.footprint(setup; chunk = 137, panel = 50, ahead)
            fixed = need.vectors + need.buffers
            shares = map((1.0, 0.5, 0.0)) do share
                fan = fanOut(setup; options..., ahead,
                             budget = fixed + share * need.columns + 1)
                point = loadPoint(fan, q)
                result = solvePoint!(fan, point; rounds = 1)
                @test vec(gather(fan, point)) == x
                streamed = 8 * sum(length(unit.rows) * length(unit.touching)
                                   for unit in fan.units
                                   if FanOut.isStreamed(unit); init = 0)
                @test result.crossed.streamed == 3 * streamed
                FanOut.residentShare(fan)
            end
            @test shares[1] == 1 && shares[3] == 0
            @test 0.2 < shares[2] <= 0.5
            @test_throws ArgumentError fanOut(setup; options..., ahead,
                                              budget = fixed / 2)
        end
        @test_throws ArgumentError fanOut(setup; to, budget = 1e12)
        # The units that do not fit left to the host as its own: the same
        # point to rounding (their sums are the host's, not the worker's).
        fast = solveFast(setup, q; estimate = false)
        all_ = sum(FanOut.footprint(setup; chunk = 137, panel = 50))
        for share in (0.6, 0.0)
            fan = fanOut(setup; options..., budget = share * all_ + 1,
                         overflow = :host, hostWorkers = 2)
            point = loadPoint(fan, q)
            result = solvePoint!(fan, point)
            @test result.status == fast.status
            @test apartFrom(vec(gather(fan, point)), fast.x) <= 64 * eps()
            @test result.crossed.streamed == 0
            @test FanOut.hostShare(fan) >= 1 - share - 0.15
            to === identity || @test (share == 0) ==
                                     all(FanOut.onHost, fan.units)
        end
        # The host's own units in pieces of their own, the worker's whole
        # (no panel is asked for where nothing is streamed).
        whole = sum(FanOut.footprint(setup; chunk = 137))
        fan = fanOut(setup; to, chunk = 137, budget = whole / 2 + 1,
                     overflow = :host, hostWorkers = 2, hostPanel = 16)
        point = loadPoint(fan, q)
        result = solvePoint!(fan, point)
        @test result.status == fast.status
        @test apartFrom(vec(gather(fan, point)), fast.x) <= 64 * eps()
        @test any(FanOut.onHost, fan.units)
        @test FanOut.atATime(fan, first(filter(FanOut.onHost, fan.units))) ==
              16
        to === identity ||
            @test FanOut.atATime(fan, first(filter(!FanOut.onHost,
                                                   fan.units))) == 0
    end
end

@testset "the Gram matrix in Float32, the rounds in Float64" begin
    for (name, q) in QUADRATICS
        setup = formsSetup(q)
        fast = solveFast(setup, q; estimate = false)
        plain, _ = fanned(setup, q)
        for options in ((;), (; streamed = true, panel = 100, chunk = 301),
                        (; to = JLArray, panel = 128))
            result, x = fanned(setup, q; gram = Float32, options...)
            @test result.status == fast.status
            @test result.negativeCount == fast.negativeCount
            @test apartFrom(x, fast.x) <= 64 * eps()
            # (A Gram matrix to 1e-7 costs rounds, and no more than a few.)
            @test plain.rounds <= result.rounds <= 4
        end
        # With the last, confirming round predicted and not made.
        fan = fanOut(setup; gram = Float32)
        point = loadPoint(fan, q)
        sooner = solvePoint!(fan, point; predict = true)
        @test apartFrom(vec(gather(fan, point)), fast.x) <= 64 * eps()
        @test sooner.rounds == 2
        @test sooner.uncertainty <= 64 * eps()
    end
end

@testset "what crosses is small" begin
    q = timed(1, 4000, 6)
    setup = formsSetup(q)
    fan = fanOut(setup; chunk = 1000)
    point = loadPoint(fan, q)
    result = solvePoint!(fan, point; rounds = 1)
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
        # The columns on the host, page-locked, a panel at a time through
        # the device: the bits of columns that live there.
        there = (; to = CuArray, synchronize = CUDA.synchronize)
        _, resident = fanned(setup, q; panel = 128, chunk = 301, there...)
        _, streamed = fanned(setup, q; panel = 128, chunk = 301,
                             streamed = true, lock = CUDA.pin, there...)
        @test streamed == resident
        @test apartFrom(streamed, fast.x) <= 64 * eps()
        # A budget for half of the columns, the next panel copied ahead:
        # the same bits again. And with the other half left to the host as
        # its own units: the same point to rounding.
        need = FanOut.footprint(setup; chunk = 301, panel = 128, ahead = true)
        _, half = fanned(setup, q; panel = 128, chunk = 301, there...,
                         lock = CUDA.pin, ahead = true,
                         budget = need.vectors + need.buffers +
                                  need.columns / 2)
        @test half == resident
        _, mixed = fanned(setup, q; panel = 128, chunk = 301, there...,
                          budget = sum(need) / 2, overflow = :host,
                          hostWorkers = 2)
        @test apartFrom(mixed, fast.x) <= 64 * eps()
        # The Gram matrix in Float32 on the device, resident and streamed.
        for options in ((;), (; panel = 128, streamed = true,
                              lock = CUDA.pin))
            result, x = fanned(setup, q; gram = Float32, there...,
                               options...)
            @test result.status == fast.status
            @test apartFrom(x, fast.x) <= 64 * eps()
            @test result.rounds <= 4
        end
    end
end
