# The test of turnedRotations.jl: from the repository's root,
#
#     julia --project=ENV experimental/turnedRotations/tests.jl
#
# (a minute; ENV any environment with Quadratics). What is asserted, with
# n the order and ε the rounding of the matrix's own type:
#
# - on every family of matrices.jl (negative and zero eigenvalues, clusters
#   closer than Float64 resolves, graded over thirty orders of magnitude
#   falling and rising, complex Hermitian, BigFloat with entries past
#   Float64's range and graded past Double64's): each eigenvalue within
#   16nε of the rotations' in BigFloat of 2048 bits, by the largest's size,
#   and by its own on a graded matrix (whose small eigenvalues its entries
#   determine); the vectors' residual ‖Av − λv‖ ≤ 16nε‖A‖₁‖v‖ and
#   ‖VᴴV − I‖₁ ≤ 16nε; the values in ascending order;
#   `turnedEigenvalues`'s the decomposition's bit for bit;
# - a matrix that is turned takes no more sweeps than it takes as it is,
#   and at most four where it is as the wall's;
# - below `TURNED_FROM`, and for a type with none below it (Float64,
#   Float32, ComplexF64), the results are `hermitianEigen`'s and
#   `hermitianEigenvalues`'s bit for bit;
# - the lower triangle alone is read;
# - a zero matrix, an empty one and one with an entry that is not finite
#   end as the package's functions end on them;
# - with the package's recorded rotations (the restructuring's stage 2 on),
#   `turnedRecorded` and `turnedAccumulated` give `turnedEigen`'s values
#   and vectors bit for bit.
using LinearAlgebra, Random, Test
import Quadratics
include(joinpath(@__DIR__, "turnedRotations.jl"))
using .TurnedRotations: TURNED_FROM, Twice, turned, turnedEigen,
                        turnedEigenvalues
include(joinpath(@__DIR__, "matrices.jl"))

const BACKEND = Quadratics.JuliaBackend()
const TOLERANCE = 16                     # times nε, of every bound below

# The sweeps that the rotations take on H, the last one that turns nothing
# among them.
function sweepsOf(H::Matrix)::Int
    for sweeps in 1:100
        try
            Quadratics._jacobi!(copy(H), nothing, sweeps)
            return sweeps
        catch
        end
    end
    return 101
end

# How a call ends: its value, or the type of what it throws.
outcome(f) = try f() catch thrown; typeof(thrown) end

# The three measures of (values, vectors) on A, in units of nε: the worst
# eigenvalue beside the reference (by its own size where `isGraded`, by
# the largest's otherwise), the vectors' residual, and how far they are
# from orthonormal.
function inRoundings(A::Matrix, values::Vector, vectors::Matrix,
                     isGraded::Bool)::NTuple{3, Float64}
    n, ε = size(A, 1), Float64(eps(real(eltype(A))))
    return setprecision(BigFloat, 2048) do
        wide = eltype(A) <: Complex ? Complex{BigFloat} : BigFloat
        B, V, λ = wide.(A), wide.(vectors), BigFloat.(values)
        exact = Quadratics.hermitianEigenvalues(BACKEND, B)
        sizes = isGraded ? abs.(exact) : fill(maximum(abs, exact), n)
        one_(M) = maximum(sum(abs.(M); dims = 1))
        residuals = sqrt.(sum(abs2, B * V .- V .* transpose(λ); dims = 1)) ./
                    sqrt.(sum(abs2, V; dims = 1))
        Float64.((maximum(abs.(λ .- exact) ./ sizes),
                  maximum(residuals) / one_(B), one_(V' * V - I)) ./ (n * ε))
    end
end

@testset "the rotations started from the precision below" begin
    @testset "$name" for (name, A, isGraded) in families(Xoshiro(2))
        values, vectors = turnedEigen(A)
        @test issorted(values)
        @test turnedEigenvalues(A) == values
        @test all(inRoundings(A, values, vectors, isGraded) .<= TOLERANCE)
        H = Quadratics._hermitianFromLower(A)
        start = turned(H, 100)
        @test (start === nothing) == (size(A, 1) < TURNED_FROM)
        if start !== nothing
            @test sweepsOf(first(start)) <= sweepsOf(H)
            startswith(name, "as the wall's") &&
                @test sweepsOf(first(start)) <= 4
        end
    end

    @testset "not turned: the package's bits" begin
        rng = Xoshiro(3)
        small = [wallLike(rng, Twice, n) for n in 1:TURNED_FROM-1]
        untyped = [wallLike(rng, T, n) for n in (3, 12, 20)
                   for T in (Float64, Float32, ComplexF64)]
        for A in [small; untyped]
            @test turnedEigen(A) == Quadratics.hermitianEigen(BACKEND, A)
            @test turnedEigenvalues(A) ==
                  Quadratics.hermitianEigenvalues(BACKEND, A)
        end
    end

    @testset "the lower triangle alone is read" begin
        rng = Xoshiro(4)
        for T in (Twice, Complex{Twice}, BigFloat), n in (5, 12)
            A = wallLike(rng, T, n)
            other = copy(A)
            for j in 2:n, i in 1:j-1
                other[i, j] = T(NaN)
            end
            @test turnedEigen(other) == turnedEigen(A)
            @test turnedEigenvalues(other) == turnedEigenvalues(A)
        end
    end

    @testset "zero, empty, not finite: as the package ends" begin
        rng = Xoshiro(5)
        for T in (Twice, BigFloat), n in (0, 1, 12)
            A = zeros(T, n, n)
            @test turnedEigen(A) == Quadratics.hermitianEigen(BACKEND, A)
            @test turnedEigenvalues(A) ==
                  Quadratics.hermitianEigenvalues(BACKEND, A)
        end
        for bad in (NaN, Inf, -Inf), at in ((1, 1), (7, 3))
            A = wallLike(rng, Twice, 12)
            A[at...] = Twice(bad)
            @test isequal(outcome(() -> turnedEigenvalues(A; maxSweeps = 20)),
                          outcome(() -> Quadratics.hermitianEigenvalues(
                              BACKEND, A; maxSweeps = 20)))
        end
        @test_throws Exception turnedEigen(zeros(Twice, 3, 4))
    end

    if isdefined(Quadratics, :_JacobiRotations)
        @testset "with the recorded rotations" begin
            rng = Xoshiro(6)
            for T in (Twice, Complex{Twice}, BigFloat), n in (5, 12, 20)
                A = wallLike(rng, T, n)
                values, rotations, start = TurnedRotations.turnedRecorded(A)
                expected = turnedEigen(A)
                @test values == expected[1]
                @test TurnedRotations.turnedAccumulated(rotations, start) ==
                      expected[2]
                @test (start === nothing) == (n < TURNED_FROM)
            end
        end
    else
        @info "this Quadratics has no recorded rotations: not tested"
    end
end
