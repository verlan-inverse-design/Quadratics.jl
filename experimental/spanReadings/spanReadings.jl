# The two readings of a count beside the wall from eigenvectors of the
# working precision: the question A3 of 2026-12-28 (the README beside this
# file has what it is asked for, and what was found).
#
# A count's readings (`_wallReadings`, src/solve/wall.jl) take two
# eigenpairs of S̃ = Ṽᴴ(A − μ)Ṽ, the least (θ₁, u₁) and the one nearest zero
# (θ₀, u₀), for
#
#     the quotient μ + θ₁/‖Ṽu₁‖²   and   the reach e/‖Ṽu₀‖²,
#
# and return both in the working precision. The package takes the pairs
# from the rotations in the extended type (`readingsByRotations`). Here
# (`readingsFromBelow`) each vector comes from the eigenvectors of S̃
# rounded to the working precision, by the CPU backend; its value is its
# Rayleigh quotient in the extended type, whose error is the square of the
# vector's; and `steps` steps of inverse iteration in the extended type, at
# that quotient, sharpen the two. `leastBound` bounds the least value's
# error by the inertia of S̃ less a shift.
#
#     julia --project=ENV experimental/spanReadings/spanReadings.jl \
#         [made] [timing]
#
# `made`: on matrices made with a grading, a cluster at the least
# eigenvalue or both, the readings by each way beside those of the
# eigenpairs in BigFloat of 256 bits, in units of the last place of the
# working precision. `timing`: a reading's microseconds by each way.
using LinearAlgebra, Random, Printf
import Quadratics as Quad

const JULIA = Quad.JuliaBackend()
const BITS = 256

# =============================================================================
# The readings
# =============================================================================

# What `_wallReadings` returns from the least eigenvalue θ₁, its rate
# ‖Ṽu₁‖² and the rate of the eigenvalue nearest zero, as it forms them.
function readings(θ₁::Real, rate₁::Real, rate₀::Real, parts::NamedTuple,
                  μ::RealT, δ::RealT)::Tuple{RealT, RealT} where {RealT}
    scale = Quad._WALL_REACH_SCALE * size(parts.S, 1) * rate₀
    bound = parts.ρ² / δ + parts.allowance
    return RealT(μ + θ₁ / rate₁),
           sum(abs2, parts.V) <= scale ?
           Quad._upperBound(RealT, bound / rate₀) : zero(RealT)
end

rate(V::Matrix, u::AbstractVector)::Real = sum(abs2, V * u) / sum(abs2, u)

# The package's: S̃'s eigenpairs by the rotations in its own type.
function pairsByRotations(parts::NamedTuple)::NamedTuple
    λ, rotations = Quad._recordedEigenvalues(parts.S)
    U = Quad._accumulatedVectors(rotations)
    k₀ = argmin(abs.(λ))
    return (θ₁ = λ[1], rate₁ = rate(parts.V, view(U, :, 1)),
            rate₀ = rate(parts.V, view(U, :, k₀)), u₁ = U[:, 1])
end
readingsByRotations(parts::NamedTuple, μ::Real, δ::Real)::Tuple =
    (p = pairsByRotations(parts); readings(p.θ₁, p.rate₁, p.rate₀, parts, μ, δ))

# The working type of an extended one.
workingType(::Type{TE}) where {TE<:Real} =
    TE === BigFloat ? Quad.Double64 :
    TE === Quad.Double64 ? Float64 : Float32
workingType(::Type{Complex{TE}}) where {TE} = Complex{workingType(TE)}

# A vector u of the working precision in S's type, with its Rayleigh
# quotient θ = uᴴSu/uᴴu there, after `steps` steps of inverse iteration at
# the quotient: (S − θ)y = u, u ← y/‖y‖. The quotient's error is the square
# of the vector's, so that S − θ can be singular to the last bit while u is
# right to the working precision only: the step is then taken at the
# quotient moved by a few roundings of ‖S‖, which is as near the eigenvalue
# for the iteration. A step that still breaks down leaves the pair as it
# was.
function sharpened(S::Matrix{TE}, u::AbstractVector,
                   steps::Integer)::Tuple{Real, Vector{TE}} where {TE}
    u = Vector{TE}(u)
    u ./= norm(u)
    θ = real(dot(u, S, u))
    nudge = 8 * eps(real(TE)) * opnorm(S, 1)
    for _ in 1:steps
        y = nothing
        for shift in (θ, θ + nudge, θ - nudge)
            F = lu(S - shift * I; check = false)
            issuccess(F) || continue
            y = F \ u
            all(isfinite, y) && !iszero(norm(y)) && break
            y = nothing
        end
        y === nothing && break
        u = y ./ norm(y)
        θ = real(dot(u, S, u))
    end
    return θ, u
end

# From below: the vectors of S̃ rounded to the working precision, sharpened.
function pairsFromBelow(parts::NamedTuple, steps::Integer;
                        backend = Quad.cpuBackend())::NamedTuple
    (; S, V) = parts
    Tw = workingType(eltype(S))
    λw, Uw = Quad.hermitianEigen(Tw <: Union{Float32, Float64, ComplexF32,
                                             ComplexF64} ? backend : JULIA,
                                 Tw.(S))
    k₁, k₀ = argmin(λw), argmin(abs.(λw))
    θ₁, u₁ = sharpened(S, view(Uw, :, k₁), steps)
    u₀ = k₀ == k₁ ? u₁ : sharpened(S, view(Uw, :, k₀), steps)[2]
    return (; θ₁, rate₁ = rate(V, u₁), rate₀ = rate(V, u₀), u₁)
end
readingsFromBelow(parts::NamedTuple, μ::Real, δ::Real; steps::Integer = 1
                  )::Tuple =
    (p = pairsFromBelow(parts, steps);
     readings(p.θ₁, p.rate₁, p.rate₀, parts, μ, δ))

# How far the least eigenvalue of S can lie below the quotient θ of u, by
# the inertia: none of S's eigenvalues lies below θ − η for the η returned
# (twice the pair's residual, and 64 roundings of ‖S‖ at least), or the
# count below it is not zero and nothing is returned. A Rayleigh quotient
# is not below the least eigenvalue, so that θ is then within η of it.
function leastBound(S::Matrix{TE}, θ::Real,
                    u::Vector{TE})::Union{Nothing, Real} where {TE}
    η = max(2 * norm(S * u .- θ .* u), 64 * eps(real(TE)) * opnorm(S, 1))
    return Quad.hermitianInertia(JULIA, S - (θ - η) * I)[2] == 0 ? η : nothing
end

# The eigenpairs in BigFloat of `BITS` bits, for the readings to compare
# with: the same numbers as `pairsByRotations` returns.
function pairsInBig(parts::NamedTuple)::NamedTuple
    return setprecision(BigFloat, BITS) do
        TB = eltype(parts.S) <: Complex ? Complex{BigFloat} : BigFloat
        S, V = TB.(parts.S), TB.(parts.V)
        λ, U = Quad.hermitianEigen(JULIA, S)
        k₀ = argmin(abs.(λ))
        (θ₁ = λ[1], rate₁ = rate(V, view(U, :, 1)),
         rate₀ = rate(V, view(U, :, k₀)), u₁ = U[:, 1],
         gap = length(λ) > 1 ? λ[2] - λ[1] : big(Inf),
         largest = maximum(abs, λ))
    end
end

# =============================================================================
# Made matrices
# =============================================================================

# Parts made of K directions: S̃ = G W Λ Wᴴ G and Ṽ = Q G in the extended
# type of the real type T, W unitary, Q of orthonormal columns over 2K
# rows, G = diag(10^(−g k/(K−1))) a grading of g orders of magnitude, and Λ
# with its least eigenvalue at −1, the next at −1 + 10^(−c) where a cluster
# c is asked, one at 10⁻³ and the others of size 0.1 to 2 with either sign.
function madeParts(rng::AbstractRNG, ::Type{T}, K::Integer; grading::Real = 0,
                   cluster::Union{Nothing, Real} = nothing,
                   field::Type = T)::NamedTuple where {T<:Real}
    RE = Quad._extendedType(T)
    TE = field <: Complex ? Complex{RE} : RE
    unitary(n, k) = Matrix(qr(randn(rng, field <: Complex ? ComplexF64 :
                                    Float64, n, k)).Q)[:, 1:k]
    Λ = [(rand(rng, Bool) ? 1 : -1) * (0.1 + 1.9 * rand(rng)) for _ in 1:K]
    Λ[1] = -1.0
    K > 1 && (Λ[2] = cluster === nothing ? 1e-3 : -1 + exp10(-cluster))
    K > 2 && cluster !== nothing && (Λ[3] = 1e-3)
    # The unitary factors rounded from Float64 are unitary to its rounding:
    # S̃ is then what it is, a Hermitian matrix of the extended type, and
    # its eigenpairs are taken from it as stored.
    W, Q = TE.(unitary(K, K)), TE.(unitary(2K, K))
    G = Diagonal(RE[exp10(-RE(grading) * (k - 1) / max(K - 1, 1))
                    for k in 1:K])
    S = Quad.hermitianPart(G * (W * Diagonal(RE.(Λ)) * W') * G)
    V = Matrix(Q * G)
    return (; S, V, ρ² = RE(1e-20), allowance = RE(1e-28) * sum(abs2, V))
end

# By how many last places of RealT x is off the reference y.
places(x::Real, y::Real)::Float64 =
    x == y ? 0.0 : Float64(abs(big(x) - big(y)) / eps(abs(y)))

const WAYS = ("rotations", "below, no step", "below, one step",
              "below, two steps")
function pairsBy(way::String, parts::NamedTuple)::NamedTuple
    way == "rotations" && return pairsByRotations(parts)
    return pairsFromBelow(parts, way == "below, no step" ? 0 :
                                 way == "below, one step" ? 1 : 2)
end

# The campaign on made matrices: for each kind and each way, over `count`
# matrices, in how many the quotient and the reach are the reference's to
# the last place, the most places either is off, the largest error of the
# least eigenvalue beside its own size, and in how many the inertia does
# not bound the least value.
function madeCampaign(; count::Integer = 200,
                      types = (Float64, Float32))::Nothing
    kinds = [(grading = 0, cluster = nothing), (grading = 5, cluster = nothing),
             (grading = 10, cluster = nothing), (grading = 20, cluster = nothing),
             (grading = 30, cluster = nothing), (grading = 0, cluster = 4),
             (grading = 0, cluster = 8), (grading = 0, cluster = 12),
             (grading = 0, cluster = 16), (grading = 0, cluster = 24),
             (grading = 10, cluster = 8)]
    for T in types, field in (T, Complex{T})
        println("\n== working type ", field, ", extended ",
                Quad._extendedType(T), "; ", count, " matrices a line, of ",
                "orders 2 to 24")
        println("grading, cluster | way | quotient the reference's, of ",
                count, " | most places off | reach the reference's | most ",
                "places off | θ₁ off by, of itself, at most | not bounded ",
                "by the inertia | the bound in places of the quotient, at most")
        for kind in kinds
            rng = Xoshiro(17)
            cases = [madeParts(rng, T, rand(rng, 2:24); kind..., field)
                     for _ in 1:count]
            # The shift is away from the least eigenvalue over its rate (−1
            # where nothing is graded), so that the quotient does not cancel.
            μ, δ = T(5 // 2), eps(T)
            truths = [pairsInBig(parts) for parts in cases]
            for way in WAYS
                same = [0, 0]
                worst = [0.0, 0.0]
                θworst, unbounded, boundWorst = 0.0, 0, 0.0
                for (parts, truth) in zip(cases, truths)
                    pairs = pairsBy(way, parts)
                    got = readings(pairs.θ₁, pairs.rate₁, pairs.rate₀, parts,
                                   μ, δ)
                    want = setprecision(BigFloat, BITS) do
                        readings(truth.θ₁, truth.rate₁, truth.rate₀, parts,
                                 μ, δ)
                    end
                    for i in 1:2
                        off = places(got[i], want[i])
                        same[i] += off == 0
                        worst[i] = max(worst[i], off)
                    end
                    θworst = max(θworst, Float64(abs(big(pairs.θ₁) - truth.θ₁) /
                                                 abs(truth.θ₁)))
                    η = leastBound(parts.S, pairs.θ₁, pairs.u₁)
                    if η === nothing
                        unbounded += 1
                    else
                        boundWorst = max(boundWorst,
                                         Float64(η / pairs.rate₁ / eps(want[1])))
                    end
                end
                @printf("  %2d, %-7s | %-16s | %4d | %9.2g | %4d | %9.2g | %8.1e | %4d | %8.1e\n",
                        kind.grading, something(kind.cluster, "none"), way,
                        same[1], worst[1], same[2], worst[2], θworst,
                        unbounded, boundWorst)
                flush(stdout)
            end
        end
    end
    return nothing
end

# =============================================================================
# A reading's time
# =============================================================================

function timing(; orders = (4, 6, 8, 12, 16, 20, 24), repeats = 30)::Nothing
    println("\n== a reading's microseconds (the least of ", repeats,
            "), Float64 with Double64: order | rotations | below, no step ",
            "| one step | two steps | one step and the inertia's bound | ",
            "one inertia of S̃")
    for K in orders
        parts = madeParts(Xoshiro(3), Float64, K)
        μ, δ = 1.0, eps()
        least(f) = 1e6 * minimum(@elapsed(f()) for _ in 1:repeats)
        bounded() = (p = pairsFromBelow(parts, 1);
                     leastBound(parts.S, p.θ₁, p.u₁);
                     readings(p.θ₁, p.rate₁, p.rate₀, parts, μ, δ))
        row = (least(() -> readingsByRotations(parts, μ, δ)),
               least(() -> readingsFromBelow(parts, μ, δ; steps = 0)),
               least(() -> readingsFromBelow(parts, μ, δ; steps = 1)),
               least(() -> readingsFromBelow(parts, μ, δ; steps = 2)),
               least(bounded),
               least(() -> Quad.hermitianInertia(JULIA, parts.S - 0.1 * I)))
        @printf("  %2d | %8.0f | %8.0f | %8.0f | %8.0f | %8.0f | %8.0f\n", K,
                row...)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    (isempty(ARGS) || "made" in ARGS) && madeCampaign()
    (isempty(ARGS) || "timing" in ARGS) && timing()
end
