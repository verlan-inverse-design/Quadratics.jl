# What the leaner kernels of leanRotations.jl give beside the package's:
# the tables of this folder's README. From the repository's root, alone on
# the machine for the seconds:
#
#     julia --project=ENV experimental/eigenCore/measure.jl [SET...]
#
# - `rotations`: Hermitian matrices as the wall's, of orders 4 to 64, in
#   Double64, in its complex type and in BigFloat: the milliseconds of the
#   package's sweeps (`_jacobi!`) and of `LeanRotations.jacobi!`, for the
#   eigenvalues alone and with the vectors, whether the two leave the same
#   bits, and both again on the matrix turned by the eigenvectors of its
#   rounding (experimental/turnedRotations), which is what a count would
#   run with both changes;
# - `vectors`: where the package records its rotations, the milliseconds
#   of `_accumulatedVectors` and of `LeanRotations.vectorsOf` for two
#   eigenvectors, and how far the two are apart;
# - `product`: S̃'s product VᴴW for n rows and K columns in Double64 by
#   LinearAlgebra's generic method, as `_wallParts` forms it, and by
#   `LeanRotations.spanProduct`: the milliseconds, the nanoseconds a term
#   (nK² of them), and how far each is from the product in BigFloat, in ε
#   of |V|ᵀ|W|, entry by entry, the largest.
using LinearAlgebra, Printf, Random
import Quadratics
include(joinpath(@__DIR__, "leanRotations.jl"))
include(joinpath(@__DIR__, "..", "turnedRotations", "turnedRotations.jl"))
using .TurnedRotations: Twice
include(joinpath(@__DIR__, "..", "turnedRotations", "matrices.jl"))

const SETS = isempty(ARGS) ? ["rotations", "vectors", "product"] : ARGS
least(f)::Float64 = minimum(@elapsed(f()) for _ in 1:5)

# The sweeps `sweeps!` on a copy of H, with vectors from `start` (the
# identity for nothing) or without: the matrix and the vectors they leave.
function swept(sweeps!, H::Matrix{T}, vectors::Bool,
               start::Union{Nothing, Matrix{T}} = nothing)::Tuple where {T}
    A = copy(H)
    V = !vectors ? nothing :
        start === nothing ? Matrix{T}(I, size(H)...) : copy(start)
    sweeps!(A, V, 100)
    return A, V
end

function rotationLines()::Nothing
    rng = Xoshiro(11)
    println("\n#### the sweeps: ms, the least of five; as the package has ",
            "them | lean | times | the same bits")
    println("type | order | the eigenvalues alone | with the vectors | on ",
            "the matrix turned, with the vectors")
    package!, lean! = Quadratics._jacobi!, LeanRotations.jacobi!
    cases = [(Twice, n) for n in (4, 8, 12, 16, 20, 24, 32, 48, 64)]
    append!(cases, [(Complex{Twice}, n) for n in (8, 16, 24)])
    append!(cases, [(BigFloat, n) for n in (8, 16, 24)])
    for (T, n) in cases
        H = Quadratics._hermitianFromLower(wallLike(rng, T, n))
        cells = String[]
        for vectors in (false, true)
            a, b = swept(package!, H, vectors), swept(lean!, H, vectors)
            same = a[1] == b[1] && a[2] == b[2]
            old = least(() -> swept(package!, H, vectors))
            new = least(() -> swept(lean!, H, vectors))
            push!(cells, @sprintf("%8.4f %8.4f %5.2f %s", 1e3 * old,
                                  1e3 * new, old / new, same ? "yes" : "NO"))
        end
        start = TurnedRotations.turned(H, 100, 1)
        if start === nothing
            push!(cells, "–")
        else
            a = swept(package!, start[1], true, start[2])
            b = swept(lean!, start[1], true, start[2])
            old = least(() -> swept(package!, start[1], true, start[2]))
            new = least(() -> swept(lean!, start[1], true, start[2]))
            push!(cells, @sprintf("%8.4f %8.4f %5.2f %s", 1e3 * old,
                                  1e3 * new, old / new,
                                  a == b ? "yes" : "NO"))
        end
        @printf("  %-22s %3d | %s\n", string(T), n, join(cells, " | "))
    end
    return nothing
end

function vectorLines()::Nothing
    isdefined(Quadratics, :_recordedEigenvalues) ||
        return println("\n(this Quadratics does not record its rotations)")
    rng = Xoshiro(12)
    println("\n#### two eigenvectors from recorded rotations: order | ",
            "rotations | _accumulatedVectors, ms | vectorsOf for two, ms | ",
            "times | the two apart, in ε")
    for n in (4, 8, 12, 16, 20, 24, 32, 48, 64)
        A = wallLike(rng, Twice, n)
        values, rotations = Quadratics._recordedEigenvalues(A)
        wanted = (1, argmin(abs.(values)))
        all_ = Quadratics._accumulatedVectors(rotations)
        two = LeanRotations.vectorsOf(rotations, wanted)
        apart = maximum(abs, all_[:, collect(wanted)] .- two) / eps(Twice)
        old = least(() -> Quadratics._accumulatedVectors(rotations))
        new = least(() -> LeanRotations.vectorsOf(rotations, wanted))
        @printf("  %3d | %5d | %8.4f | %8.4f | %5.1f | %.1f\n", n,
                length(rotations.pairs), 1e3 * old, 1e3 * new, old / new,
                Float64(apart))
    end
    return nothing
end

function productLines()::Nothing
    rng = Xoshiro(13)
    println("\n#### VᴴW in Double64: rows | columns | the generic product, ",
            "ms | ns a term | spanProduct, ms | ns a term | times | off the ",
            "product in BigFloat, in ε of |V|ᵀ|W|: the generic | spanProduct")
    for (n, K) in ((21, 12), (81, 24), (129, 20), (257, 24), (10^4, 24),
                   (10^5, 24), (10^5, 96))
        V, W = generic(rng, Twice, n, K), generic(rng, Twice, n, K)
        plain = V' * W
        kernel = LeanRotations.spanProduct(V, W)
        off = n > 10^4 ? (NaN, NaN) : setprecision(BigFloat, 512) do
            exact = big.(V)' * big.(W)
            terms = abs.(big.(V))' * abs.(big.(W))
            Float64.((maximum(abs.(big.(plain) .- exact) ./ terms),
                      maximum(abs.(big.(kernel) .- exact) ./ terms)) ./
                     eps(Twice))
        end
        old = least(() -> V' * W)
        new = least(() -> LeanRotations.spanProduct(V, W))
        @printf("  %7d %3d | %10.4f %6.2f | %10.4f %6.2f | %5.1f | %.2f %.2f\n",
                n, K, 1e3 * old, 1e9 * old / (n * K^2), 1e3 * new,
                1e9 * new / (n * K^2), old / new, off...)
    end
    return nothing
end

println("# measure.jl: Quadratics at ",
        strip(read(`git -C $(pkgdir(Quadratics)) rev-parse --short HEAD`,
                   String)), "; ", Threads.nthreads(), " Julia threads, ",
        BLAS.get_num_threads(), " of BLAS; Julia ", VERSION)
"rotations" in SETS && rotationLines()
"vectors" in SETS && vectorLines()
"product" in SETS && productLines()
