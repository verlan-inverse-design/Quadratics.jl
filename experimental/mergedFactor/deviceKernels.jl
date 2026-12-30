# The ways a device has to the merged solve's passes over the rows, timed
# beside each other on a card: Q = U R⁻¹ (the factor off the basis), the
# point's Gram matrix QᴴD⁻¹Q, a solve's two products, the guard's passes
# over a vector on the host, which the device's replace, and a round's two
# products in the wide type. What
# `rightSolve` (experimental/columnFactor/columnSolve.jl) and `weightedGram`
# (mergedFactor.jl) do on a device was chosen by these. From the
# repository's root, from an environment with CUDA.jl:
#
#     julia --project=ENV experimental/mergedFactor/deviceKernels.jl [n:k[:T] ...]
#
# Times are the least of five synchronized calls, in ms. A solve's line has
# what it left: the largest entry of |U − QR| over |Q||R| on a sample of
# the rows, and ‖QᴴQ − I‖, in ε.
using LinearAlgebra, Random, Printf
using CUDA, Adapt
include(joinpath(@__DIR__, "mergedFactor.jl"))
using .MergedFactor: MergedFactor
const MF = MergedFactor
const CS = MF.CS
const Quad = MF.Quad

function least(f; reps = 5)
    CUDA.@sync f()
    GC.gc(false)
    return 1e3 * minimum(_ -> (@elapsed CUDA.@sync f()), 1:reps)
end

# --- the triangular solve over the rows -------------------------------------

# Column by column, each less a thin product with all the columns before it
# (`rightSolve` until 2026-12-30).
function byColumns(X::AbstractMatrix, R::Matrix)
    Q = similar(X)
    Rd = Quad._onDeviceOf(X, R)
    for j in axes(X, 2)
        column = view(Q, :, j)
        if j == 1
            column .= view(X, :, 1) ./ R[1, 1]
        else
            column .= (view(X, :, j) .- view(Q, :, 1:j-1) *
                       view(Rd, 1:j-1, j)) ./ R[j, j]
        end
    end
    return Q
end

# By blocks of `nb` columns: a block less the columns before it (one
# product), then column by column within it (`rightSolve` now).
function blockedSolve(X::AbstractMatrix{T}, R::Matrix{T}; nb::Int = 16) where {T}
    Q = copy(X)
    k = size(X, 2)
    Rd = Quad._onDeviceOf(X, R)
    for first_ in 1:nb:k
        J = first_:min(first_ + nb - 1, k)
        if first_ > 1
            before = 1:first_-1
            Quad.multiply!(view(Q, :, J), view(Q, :, before),
                           view(Rd, before, J), -1, true)
        end
        for j in J
            column = view(Q, :, j)
            if j > first(J)
                own = first(J):j-1
                Quad.multiply!(column, view(Q, :, own), view(Rd, own, j), -1,
                               true)
            end
            column ./= R[j, j]
        end
    end
    return Q
end

# The same with each block's own part by its inverse (a k × k product on the
# host in the wide type, rounded).
function invertedBlocks(X::AbstractMatrix{T}, R::Matrix{T}; nb::Int = 32) where {T}
    TW = CS.wideType(T)
    Q = copy(X)
    k = size(X, 2)
    Rd = Quad._onDeviceOf(X, R)
    for first_ in 1:nb:k
        J = first_:min(first_ + nb - 1, k)
        if first_ > 1
            before = 1:first_-1
            Quad.multiply!(view(Q, :, J), view(Q, :, before),
                           view(Rd, before, J), -1, true)
        end
        inverse = T.(inv(UpperTriangular(TW.(R[J, J]))))
        view(Q, :, J) .= Quad.multiply(Q[:, J], Quad._onDeviceOf(X, inverse))
    end
    return Q
end

# One product with the whole inverse.
function byInverse(X::AbstractMatrix{T}, R::Matrix{T}) where {T}
    TW = CS.wideType(T)
    inverse = T.(inv(UpperTriangular(TW.(R))))
    return Quad.multiply(X, Quad._onDeviceOf(X, inverse))
end

# Halves, recursively: the right half less the left's multiples, each half
# the same way.
function halves!(Q::AbstractMatrix{T}, Rd::AbstractMatrix{T}, R::Matrix{T},
                 J::UnitRange{Int}; leaf::Int = 1) where {T}
    if length(J) <= leaf
        for j in J
            column = view(Q, :, j)
            j > first(J) && Quad.multiply!(column, view(Q, :, first(J):j-1),
                                           view(Rd, first(J):j-1, j), -1, true)
            column ./= R[j, j]
        end
        return Q
    end
    middle = first(J) + length(J) ÷ 2 - 1
    left, right = first(J):middle, middle+1:last(J)
    halves!(Q, Rd, R, left; leaf)
    Quad.multiply!(view(Q, :, right), view(Q, :, left), view(Rd, left, right),
                   -1, true)
    halves!(Q, Rd, R, right; leaf)
    return Q
end
recursive(X, R; leaf = 1) =
    halves!(copy(X), Quad._onDeviceOf(X, R), R, 1:size(X, 2); leaf)

native(X::CuArray{T}, R::Matrix{T}) where {T} =
    rdiv!(copy(X), UpperTriangular(CuArray(R)))

# What a solve left: the largest row of |U − QR| over |Q||R| in ε, and
# ‖QᴴQ − I‖ in ε.
function left(U, Q, R::Matrix{T}) where {T}
    TW = CS.wideType(T)
    Uh, Qh = Array(U), Array(Q)
    rows = 1:max(1, size(Uh, 1) ÷ 2000):size(Uh, 1)
    residual = abs.(TW.(Uh[rows, :]) .- TW.(Qh[rows, :]) * TW.(R))
    scale = abs.(Qh[rows, :]) * abs.(R)
    backward = Float64(maximum(residual ./ max.(scale, floatmin(real(T))))) /
               eps(real(T))
    orthogonal = opnorm(Array(Quad.multiply(Q', copy(Q))) - I) / eps(real(T))
    return backward, orthogonal
end

function solveLines(n::Int, k::Int, ::Type{T}) where {T}
    rng = Xoshiro(7)
    # Columns as a basis leaves them: unit norms, each at least an eighth
    # apart from those before it and mostly far closer than orthogonal.
    M = randn(rng, k, k) ./ sqrt(k) + 2I
    U = CuArray{T}(randn(rng, T, n, k)) * CuArray{T}(T.(M))
    U ./= sqrt.(sum(abs2, U; dims = 1))
    G = Array(Quad.multiply(U', copy(U)))
    R = Matrix(cholesky(Hermitian(G)).U)
    @printf("\n%s, %d × %d (κ(R) = %.3g): Q = U R⁻¹\n", T, n, k, cond(Float64.(R)))
    ways = Pair{String, Any}[
        "column by column" => () -> byColumns(U, R),
        "rightSolve" => () -> CS.rightSolve(U, R),
        "blocks of 8, columns within" => () -> blockedSolve(U, R; nb = 8),
        "blocks of 16, columns within" => () -> blockedSolve(U, R; nb = 16),
        "blocks of 32, columns within" => () -> blockedSolve(U, R; nb = 32),
        "blocks of 32, their inverses" => () -> invertedBlocks(U, R; nb = 32),
        "blocks of 64, their inverses" => () -> invertedBlocks(U, R; nb = 64),
        "halves, to single columns" => () -> recursive(U, R; leaf = 1),
        "halves, to leaves of 8" => () -> recursive(U, R; leaf = 8),
        "one product with the inverse" => () -> byInverse(U, R),
        "cuBLAS trsm (rdiv!)" => () -> native(U, R)]
    for (name, f) in ways
        ms = least(f)
        backward, orthogonal = left(U, f(), R)
        @printf("  %-34s %9.3f ms   rows off by %6.2f ε   ‖QᴴQ − I‖ %8.1f ε\n",
                name, ms, backward, orthogonal)
        flush(stdout)
    end
    # The point's Gram matrix and a solve's products, on Q.
    Q = native(U, R)
    d = CuArray{T}(1 .+ rand(rng, T, n))
    b = CuArray{T}(randn(rng, T, n))
    z = CuArray{T}(randn(rng, T, k))
    work = similar(Q)
    out = similar(Q, k, k)
    @printf("%s, %d × %d: the point's Gram matrix QᴴD⁻¹Q and a solve's products\n", T, n, k)
    ways = Pair{String, Any}[
        "Gram matrix of D^(-1/2)Q, a copy" =>
            () -> (S = Q ./ sqrt.(d); Array(Quad.multiply(S', S))),
        "Qᴴ(D⁻¹Q) (weightedGram)" => () -> Array(Quad.multiply(Q', Q ./ d)),
        "the same into held arrays" =>
            () -> (work .= Q ./ d; Array(mul!(out, Q', work))),
        "scaled into a held array, syrk" =>
            () -> (work .= Q ./ sqrt.(d);
                   Array(CUDA.CUBLAS.syrk!('U', T <: Complex ? 'C' : 'T',
                                           one(real(T)), work, zero(real(T)),
                                           out))),
        "the scaled copy alone" => () -> (work .= Q ./ d; nothing),
        "the product alone (gemm)" => () -> (mul!(out, Q', work); nothing),
        "γ = Qᴴ(b ./ d), to the host" => () -> Array(Quad.multiply(Q', b ./ d)),
        "x = (b + Q z) ./ d" => () -> (b .+ Quad.multiply(Q, z)) ./ d,
        "leverages Σ|q|², to the host" => () -> Array(vec(sum(abs2, Q; dims = 2))),
        "the diagonal to the host" => () -> Array(d),
        "a vector to the device" => (h = Array(d); () -> CuArray(h))]
    for (name, f) in ways
        @printf("  %-34s %9.3f ms\n", name, least(f))
        flush(stdout)
    end
    # The guard's passes over the rows on the host (one thread), with
    # leverages of an orthonormal factor's size, k/n a row: no row is read,
    # as at most points.
    dh, lh = Array(d), real(T)(2k / n) .* rand(rng, real(T), n)
    host(f) = (f(); 1e3 * minimum(_ -> (@elapsed f()), 1:5))
    @printf("  %-34s %9.3f ms\n", "host: share, ρ, read (amplified)",
            host(() -> (share = lh .* real(T)(3) ./ dh;
                        ρ = 1 ./ (1 .- min.(share, real(T)(1) / 2));
                        read = share .> real(T)(1) / 2; left_ = ones(real(T), n);
                        findall(read))))
    @printf("  %-34s %9.3f ms\n", "host: drowning's weights and sums",
            host(() -> (w = [dh[i] > 0 ? lh[i] / dh[i] : zero(real(T))
                             for i in eachindex(dh)]; i = argmax(w); w[i] = 0;
                        sum(w))))
    @printf("  %-34s %9.3f ms\n", "host: copy, compare, maximum",
            host(() -> (c = copy(dh); c[dh .<= 0] .= maximum(dh);
                        findall(c .!= dh))))
    # The same passes where the rows are, as `pointFactor` takes them.
    ld, half = CuArray(lh), real(T)(1) / 2
    @printf("  %-34s %9.3f ms\n", "device: share, ρ, read",
            least(() -> (share = ld .* real(T)(3) ./ d;
                         ρ = 1 ./ (1 .- min.(share, half));
                         read = share .> half; left_ = fill!(similar(d), 1);
                         Array(findall(read)))))
    @printf("  %-34s %9.3f ms\n", "device: drowning's weights and sums",
            least(() -> (w = ifelse.(d .> 0, ld ./ d, zero(real(T)));
                         (_, i) = findmax(w); w[i:i] .= 0; sum(w))))
    @printf("  %-34s %9.3f ms\n", "device: copy, compare, maximum",
            least(() -> (c = ifelse.(d .<= 0, maximum(d), d);
                         Array(findall(c .!= d)))))
    CUDA.unsafe_free!(work)
    CUDA.unsafe_free!(Q)
    CUDA.unsafe_free!(U)
    GC.gc(); CUDA.reclaim()
    return nothing
end

# A round's two products in the wide type, as `timesWide` and `adjointWide`
# take them, with the columns' sums by the device's own reduction of the
# terms' broadcast (which `adjointWide` takes for a wide type that the
# device has), and the plain products for the scale.
function wideLines(n::Int, k::Int, ::Type{T}) where {T}
    TW = CS.wideType(T)
    rng = Xoshiro(2)
    U = CuArray(randn(rng, T, n, k))
    x, d = CuArray(randn(rng, T, n)), CuArray(1 .+ rand(rng, real(T), n))
    c = TW.(randn(rng, T, k)) .+ TW.(eps(real(T)) / 4 .* randn(rng, T, k))
    plain = CuArray(T.(c))
    @printf("%s, %d × %d: a round's products in the wide type, %s\n", T, n,
            k, TW)
    ways = Pair{String, Any}[
        "the plain products U c and Uᴴx" => () -> (U * plain; Array(U' * x)),
        "U c over the rows (timesWide)" => () -> MF.timesWide(U, c),
        "Uᴴx to the host (adjointWide)" =>
            () -> MF.adjointWide(U, nothing, x, TW),
        "Uᴴx by the device's reduction" =>
            () -> Array(Quad._columnSums(MF.WideTerm{TW}(), U, x)),
        "b − D x in the wide type, rounded" =>
            () -> T.(TW.(x) .- TW.(d) .* TW.(x))]
    for (name, f) in ways
        @printf("  %-34s %9.3f ms\n", name, least(f))
        flush(stdout)
    end
    CUDA.unsafe_free!(U)
    GC.gc(); CUDA.reclaim()
    return nothing
end

println("# ", CUDA.name(CUDA.device()), ", CUDA.jl ", pkgversion(CUDA), "; ",
        Sys.cpu_info()[1].model, ", ", BLAS.get_num_threads(),
        " BLAS threads; Julia ", VERSION)
for s in (isempty(ARGS) ? ["100000:100:Float64"] : ARGS)
    parts = split(s, ':')
    n, k = parse.(Int, parts[1:2])
    T = length(parts) > 2 && parts[3] == "Float32" ? Float32 : Float64
    solveLines(n, k, T)
    wideLines(n, k, T)
end
