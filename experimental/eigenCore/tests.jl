# The test of leanRotations.jl: from the repository's root,
#
#     julia --project=ENV experimental/eigenCore/tests.jl
#
# - `LeanRotations.jacobi!` leaves the bits that `Quadratics._jacobi!`
#   leaves, of the matrix and of the vectors, on every family of
#   experimental/turnedRotations/matrices.jl (negative and zero
#   eigenvalues, clusters, graded matrices, complex ones, BigFloat with
#   entries past Float64's range), in Float64, Float32 and ComplexF64, on
#   matrices with entries near the least and the largest numbers of their
#   type, and with an entry that is not finite; and the rotations that the
#   two record are the same, where the package records them;
# - `vectorsOf` gives the columns of `_accumulatedVectors` to 16nε;
# - `spanProduct` is VᴴW to 4ε of |V|ᵀ|W| entry by entry, beside BigFloat.
using LinearAlgebra, Random, Test
import Quadratics
include(joinpath(@__DIR__, "leanRotations.jl"))
include(joinpath(@__DIR__, "..", "turnedRotations", "turnedRotations.jl"))
using .TurnedRotations: Twice
include(joinpath(@__DIR__, "..", "turnedRotations", "matrices.jl"))

# How a call of the sweeps ends on a copy of H: the matrix and the vectors
# it leaves, or the type of what it throws.
function ending(sweeps!, H::Matrix{T}, vectors::Bool) where {T}
    A, V = copy(H), vectors ? Matrix{T}(I, size(H)...) : nothing
    try
        sweeps!(A, V, 30)
    catch thrown
        return typeof(thrown)
    end
    return A, V
end
sameBits(H::Matrix, vectors::Bool)::Bool =
    isequal(ending(Quadratics._jacobi!, H, vectors),
            ending(LeanRotations.jacobi!, H, vectors))

@testset "the leaner kernels" begin
    @testset "the sweeps' bits: $name" for (name, A, _) in
                                           families(Xoshiro(2))
        H = Quadratics._hermitianFromLower(A)
        @test sameBits(H, false)
        @test sameBits(H, true)
    end

    @testset "the sweeps' bits: other types and ranges" begin
        rng = Xoshiro(7)
        for T in (Float64, Float32, ComplexF64, Twice, Complex{Twice}),
            n in (1, 2, 5, 13)
            H = Quadratics._hermitianFromLower(wallLike(rng, T, n))
            @test sameBits(H, true)
            R = real(T)
            for scale in (floatmin(R) * 64, sqrt(floatmin(R)),
                          sqrt(floatmax(R)) / 64, floatmax(R) / 2^16)
                top = maximum(abs, H)
                @test sameBits(H .* (R(scale) / top), true)
            end
            n > 1 || continue
            for bad in (NaN, Inf)
                other = copy(H)
                other[2, 1] = other[1, 2] = T(bad)
                @test sameBits(other, false)
            end
        end
        @test sameBits(zeros(Twice, 6, 6), true)
        @test sameBits(zeros(Twice, 0, 0), true)
    end

    if isdefined(Quadratics, :_JacobiRotations)
        @testset "the rotations recorded, and two vectors of them" begin
            rng = Xoshiro(8)
            for T in (Twice, Complex{Twice}, BigFloat), n in (3, 9, 20)
                H = Quadratics._hermitianFromLower(wallLike(rng, T, n))
                record() = Quadratics._JacobiRotations(
                    real(T)[], Tuple{Int, Int}[], NTuple{4, T}[])
                a, b = record(), record()
                Quadratics._jacobi!(copy(H), nothing, 100, a)
                LeanRotations.jacobi!(copy(H), nothing, 100, b)
                @test a.pairs == b.pairs && a.entries == b.entries
                values, rotations = Quadratics._recordedEigenvalues(H)
                wanted = (1, argmin(abs.(values)), n)
                all_ = Quadratics._accumulatedVectors(rotations)
                two = LeanRotations.vectorsOf(rotations, wanted)
                @test maximum(abs, all_[:, collect(wanted)] .- two) <=
                      16 * n * eps(real(T))
            end
        end
    else
        @info "this Quadratics has no recorded rotations: not tested"
    end

    @testset "the span's product" begin
        rng = Xoshiro(9)
        for (n, K) in ((1, 1), (7, 3), (81, 24), (300, 17))
            V, W = generic(rng, Twice, n, K), generic(rng, Twice, n, K)
            S = LeanRotations.spanProduct(V, W)
            off = setprecision(BigFloat, 512) do
                exact = big.(V)' * big.(W)
                terms = abs.(big.(V))' * abs.(big.(W))
                Float64(maximum(abs.(big.(S) .- exact) ./ terms))
            end
            @test off <= 4 * eps(Twice)
        end
        C = generic(rng, Complex{Twice}, 9, 4)
        @test LeanRotations.spanProduct(C, C) == C' * C
    end
end
