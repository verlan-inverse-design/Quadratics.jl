# What the rotations started from the precision below give, and where they
# hold: the table for turnedRotations.jl. From the repository's root, alone
# on the machine for the seconds:
#
#     julia --project=ENV experimental/turnedRotations/measure.jl [SET...]
#
# - `orders`: Double64 matrices of orders 1 to 25, as the wall's are (a
#   Gram matrix less a shift, both signs among its eigenvalues): the
#   milliseconds and the sweeps of the package's rotations from the matrix
#   as it is, of `turnedEigen` and `turnedEigenvalues` (turned from every
#   order here, to see where turning begins to pay), and of the same turned
#   by LAPACK's vectors instead of the rotations';
# - `families`: how far each of the three is from the same rotations in
#   BigFloat of 2048 bits, on the families that the turning could fail on:
#   negative and zero eigenvalues, clusters closer than Float64 resolves,
#   matrices graded over thirty orders of magnitude (definite and not,
#   falling and rising), complex Hermitian ones, BigFloat's own with
#   entries past Float64's range and graded past Double64's, and the orders
#   1 to 7 that are not turned.
#
# The measures of a decomposition (values λ, vectors V) of A: the worst
# eigenvalue by its own size, |λ − λ*| / |λ*|, among all those of a graded
# matrix, whose small eigenvalues its entries determine, and among those
# above nε of the largest otherwise (the entries' own rounding moves an
# eigenvalue by as much); the worst by the largest's size; the vectors'
# residual ‖AV − Vλ‖ column by column over ‖A‖‖v‖, the largest; and
# ‖VᴴV − I‖.
using LinearAlgebra, Printf, Random
import Quadratics
include(joinpath(@__DIR__, "turnedRotations.jl"))
using .TurnedRotations: Twice, powerFor, turnedEigen, turnedEigenvalues
include(joinpath(@__DIR__, "matrices.jl"))

const SETS = isempty(ARGS) ? ["orders", "families"] : ARGS
const BACKEND = Quadratics.JuliaBackend()

# =============================================================================
# The three ways, and the reference
# =============================================================================

plain(A::Matrix)::Tuple{Vector, Matrix} = Quadratics.hermitianEigen(BACKEND, A)
plainValues(A::Matrix)::Vector = Quadratics.hermitianEigenvalues(BACKEND, A)

# The rotations in A's type on A turned by LAPACK's eigenvectors of its
# rounding to Float64, made orthonormal as turnedRotations.jl makes them:
# what the study's first trial ran (dualSolveClocks, checkJacobi.jl).
function byLapack(A::Matrix{T})::Tuple{Vector, Matrix} where {T}
    working = T <: Complex ? ComplexF64 : Float64
    top = maximum(abs, A)
    rounded = working.(A .* powerFor(top))
    V = T.(eigen(Hermitian(rounded, :L)).vectors)
    for _ in 1:2
        V = V * ((3I - V' * V) / 2)
    end
    H = Quadratics._hermitianFromLower(V' * A * V)
    Quadratics._jacobi!(H, V, 100)
    values = real.(diag(H))
    order = sortperm(values)
    return values[order], V[:, order]
end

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
# Those on H as it is, and on H turned (by the module's own start, from
# whatever order).
sweepsPlain(A::Matrix)::Int = sweepsOf(Quadratics._hermitianFromLower(A))
function sweepsTurned(A::Matrix,
                      from::Integer = TurnedRotations.TURNED_FROM)::Int
    start = TurnedRotations.turned(Quadratics._hermitianFromLower(A), 100,
                                   from)
    return start === nothing ? sweepsPlain(A) : sweepsOf(first(start))
end

# A's eigenvalues by the rotations in BigFloat of the precision in force.
function reference(A::Matrix)::Vector{BigFloat}
    wide = eltype(A) <: Complex ? Complex{BigFloat} : BigFloat
    return Quadratics.hermitianEigenvalues(BACKEND, wide.(A))
end

# The four measures of (values, vectors) beside the reference, in BigFloat
# of the precision in force; `floor_` is the least size, in the largest's,
# of an eigenvalue that is measured by its own.
function measures(A::Matrix, values::Vector, vectors::Matrix,
                  exact::Vector{BigFloat}, floor_::Real)::NTuple{4, Float64}
    wide = eltype(A) <: Complex ? Complex{BigFloat} : BigFloat
    largest = maximum(abs, exact)
    off = abs.(BigFloat.(values) .- exact)
    above = abs.(exact) .> floor_ * largest
    own = maximum(off[above] ./ abs.(exact[above]); init = big(0.0))
    B, V = wide.(A), wide.(vectors)
    one_(M) = maximum(sum(abs.(M); dims = 1))
    residuals = sqrt.(sum(abs2, B * V .- V .* transpose(BigFloat.(values));
                          dims = 1)) ./ sqrt.(sum(abs2, V; dims = 1))
    return (Float64(own), Float64(maximum(off) / largest),
            Float64(maximum(residuals) / one_(B)),
            Float64(one_(V' * V - I)))
end

# =============================================================================
# The tables
# =============================================================================

least(f)::Float64 = minimum(@elapsed(f()) for _ in 1:5)

function orderLines()::Nothing
    rng = Xoshiro(1)
    println("\n#### by order: Double64 matrices as the wall's; ms, the least ",
            "of five")
    println("order | with vectors: as it is, sweeps | turned, sweeps | by ",
            "LAPACK's vectors | the eigenvalues alone: as it is | turned")
    for n in 1:25
        A = wallLike(rng, Twice, n)
        # Turned from every order, for this table.
        plain(A), byLapack(A), turnedEigen(A; from = 1)
        turnedEigenvalues(A; from = 1)
        @printf("  %3d | %8.4f %3d | %8.4f %3d | %8.4f | %8.4f | %8.4f\n", n,
                1e3 * least(() -> plain(A)), sweepsPlain(A),
                1e3 * least(() -> turnedEigen(A; from = 1)),
                sweepsTurned(A, 1), 1e3 * least(() -> byLapack(A)),
                1e3 * least(() -> plainValues(A)),
                1e3 * least(() -> turnedEigenvalues(A; from = 1)))
    end
    println("(turnedRotations.jl turns from order ",
            TurnedRotations.TURNED_FROM, ")")
    return nothing
end

# The ways' results at the precision in force outside (a BigFloat's own),
# their measures in BigFloat of 2048 bits.
function familyLines()::Nothing
    println("\n#### by family: how far from the rotations in BigFloat of ",
            "2048 bits; as it is | turned | by LAPACK's vectors (Double64's ",
            "only)")
    println("the worst eigenvalue by its own size | by the largest's | the ",
            "vectors' residual | from orthonormal | sweeps as it is, turned ",
            "| the values alone are the decomposition's bits")
    for (name, A, isGraded) in families(Xoshiro(2))
        ways = Any[plain(A), turnedEigen(A)]
        eltype(A) <: Union{BigFloat, Complex{BigFloat}} ||
            push!(ways, byLapack(A))
        same = turnedEigenvalues(A) == ways[2][1]
        sweeps = (sweepsPlain(A), sweepsTurned(A))
        floor_ = isGraded ? 0 :
                 size(A, 1) * Float64(eps(real(eltype(A))))
        m = setprecision(BigFloat, 2048) do
            exact = reference(A)
            [measures(A, values, vectors, exact, floor_)
             for (values, vectors) in ways]
        end
        column(i) = join([@sprintf("%.1e", x[i]) for x in m], " ")
        @printf("  %-46s %s | %s | %s | %s | %2d %2d | %s\n", name, column(1),
                column(2), column(3), column(4), sweeps..., same ? "yes" : "NO")
    end
    return nothing
end

println("# measure.jl: Quadratics at ",
        strip(read(`git -C $(pkgdir(Quadratics)) rev-parse --short HEAD`,
                   String)), "; ", Threads.nthreads(), " Julia threads; ",
        "Julia ", VERSION)
"orders" in SETS && orderLines()
"families" in SETS && familyLines()
