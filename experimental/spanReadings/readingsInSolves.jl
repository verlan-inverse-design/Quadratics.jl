# The readings from below in the dual solves (the question A3 of
# 2026-12-28; the README beside this file): what a search's two readings
# are on the matrices S̃ that the solves read, by each way of
# spanReadings.jl, and what the solves do with them.
#
#     julia --project=ENV --threads=4 \
#         experimental/spanReadings/readingsInSolves.jl PLAYGROUND \
#         [compare] [solve] [CASE...]
#
# PLAYGROUND is a checkout of subSetSum-playground, whose
# experiments/dualSolveProfile.jl has the cases and how one is solved, and
# ENV an environment of its experiments with the Quadratics to measure.
# Nothing of Quadratics' source is changed: `_wallReadings` is defined
# again in the running session, to call the way that is set.
#
# - `compare`: each case solved once as the package solves it, every
#   reading's parts kept (S̃, Ṽ, ‖r‖², the allowance, μ and δ); then on
#   those parts the two readings by each way from below beside the
#   package's, by the rotations: in how many both are the same to the bit,
#   how far the others are off in last places of the working precision,
#   which of the two is right there by the eigenpairs in BigFloat of 256
#   bits, and in how many the inertia does not bound the least eigenvalue.
# - `solve`: each case solved by each way, once to compile and once for its
#   seconds, alone on the machine: its steps, its outer steps, how it ends,
#   the best certified dual, the bits of its multipliers, and the seconds
#   in the readings. With `asItIs`, by the package's way alone (for the
#   seconds of another version of the package).
const PLAYGROUND = ARGS[1]
include(joinpath(PLAYGROUND, "experiments", "dualSolveProfile.jl"))
include(joinpath(@__DIR__, "spanReadings.jl"))

const ASKED = filter(a -> !(a in ("compare", "solve", "asItIs")),
                     ARGS[2:end])
const SIX = ("sum21", "sum81", "sum129", "sum128", "cut32", "lifted5")

# The six cases: the profile's four and two larger sums, one of each
# parity (an even sum's half is a subset's sum: another regime).
function sixCases()::Vector{NamedTuple}
    stress(n) = subsetSumProblem(ones(n), n / 2; name = "sum$n",
                                 P = isodd(n) ? -0.25 : 0.0)
    larger = [(name = "sum$n", n = n,
               start = options -> dualStart(stress(n),
                                            DualSolve.DualPolicy(), 1;
                                            options...),
               options = (;)) for n in (129, 128)]
    cases = [profileCases(); larger]
    wanted = isempty(ASKED) ? SIX : ASKED
    return [only(filter(c -> c.name == name, cases)) for name in wanted]
end

# =============================================================================
# `_wallReadings` by the way that is set
# =============================================================================

# The way in force: (parts, μ, δ) -> the two readings; and the seconds
# spent in it, with its calls.
const WAY = Ref{Any}(nothing)
const CLOCK = Ref(0.0)
const CALLS = Ref(0)
function timedWay(parts::NamedTuple, μ::Real, δ::Real)::Tuple
    start = time_ns()
    result = WAY[](parts, μ, δ)
    CLOCK[] += 1e-9 * (time_ns() - start)
    CALLS[] += 1
    return result
end
Core.eval(Quad, quote
    const _READINGS_WAY = Ref{Any}($timedWay)
    function _wallReadings(schur::NamedTuple, μ::RealT,
                           δ::RealT)::Tuple{RealT, RealT} where {RealT<:Real}
        return _extended(RealT) do
            _READINGS_WAY[](schur, μ, δ)
        end
    end
end)

# The package's readings: the rotations of S̃ (those that its count
# recorded, where it did).
function asItIs(parts::NamedTuple, μ::Real, δ::Real)::Tuple
    hasproperty(parts, :λ) && parts.λ !== nothing ||
        return readingsByRotations(parts, μ, δ)
    λ, U = parts.λ, Quad._accumulatedVectors(parts.rotations)
    return readings(λ[1], rate(parts.V, view(U, :, 1)),
                    rate(parts.V, view(U, :, argmin(abs.(λ)))), parts, μ, δ)
end
below(steps::Integer) =
    (parts, μ, δ) -> readingsFromBelow(parts, μ, δ; steps)
# From below, with the rotations where the inertia does not bound the least
# eigenvalue within a hundredth of the quotient's last place.
const FELL_BACK = Ref(0)
function bounded(parts::NamedTuple, μ::RealT, δ::RealT)::Tuple where {RealT}
    p = pairsFromBelow(parts, 1)
    η = leastBound(parts.S, p.θ₁, p.u₁)
    quotient = RealT(μ + p.θ₁ / p.rate₁)
    if η === nothing || η / p.rate₁ > eps(abs(quotient)) / 100
        FELL_BACK[] += 1
        return readingsByRotations(parts, μ, δ)
    end
    return readings(p.θ₁, p.rate₁, p.rate₀, parts, μ, δ)
end
const SOLVE_WAYS = ["as it is" => asItIs, "below, no step" => below(0),
                    "below, one step" => below(1),
                    "below, two steps" => below(2),
                    "below, one step, bounded" => bounded]

# =============================================================================
# The readings of the solves' own matrices
# =============================================================================

const KEPT = NamedTuple[]
function keeping(parts::NamedTuple, μ::Real, δ::Real)::Tuple
    push!(KEPT, (S = copy(parts.S), V = copy(parts.V), ρ² = parts.ρ²,
                 allowance = parts.allowance, μ = μ, δ = δ))
    return asItIs(parts, μ, δ)
end

function compare(case::NamedTuple)::Nothing
    empty!(KEPT)
    WAY[] = keeping
    profiledSolve(case)
    orders = [size(k.S, 1) for k in KEPT]
    println("\n#### ", case.name, ": ", length(KEPT), " readings, orders ",
            minimum(orders), " to ", maximum(orders))
    # The package's readings, by the rotations, which the others are held
    # to; where one differs, the eigenpairs in BigFloat say which is right.
    asNow = [readingsByRotations(k, k.μ, k.δ) for k in KEPT]
    truth = Dict{Int, Tuple}()
    function reference(i::Int)::Tuple
        get!(truth, i) do
            k, t = KEPT[i], pairsInBig(KEPT[i])
            setprecision(BigFloat, BITS) do
                readings(t.θ₁, t.rate₁, t.rate₀, k, k.μ, k.δ)
            end
        end
    end
    println("way | both readings the rotations', to the bit | the quotient ",
            "differs | by at most, in its last places | where it differs: ",
            "this way is the reference's, the rotations are, neither | the ",
            "reach differs | by at most | not bounded by the inertia | ",
            "bounded within a hundredth of the quotient's last place")
    for way in WAYS[2:end]
        same, differs, worst = 0, [0, 0], [0.0, 0.0]
        right, unbounded, tight = [0, 0, 0], 0, 0
        for (i, k) in enumerate(KEPT)
            p = pairsBy(way, k)
            got = readings(p.θ₁, p.rate₁, p.rate₀, k, k.μ, k.δ)
            same += got == asNow[i]
            for j in 1:2
                got[j] == asNow[i][j] && continue
                differs[j] += 1
                worst[j] = max(worst[j], places(got[j], asNow[i][j]))
            end
            if got[1] != asNow[i][1]
                want = reference(i)[1]
                right[got[1] == want ? 1 : asNow[i][1] == want ? 2 : 3] += 1
            end
            η = leastBound(k.S, p.θ₁, p.u₁)
            η === nothing && (unbounded += 1)
            η === nothing ||
                (tight += η / p.rate₁ <= eps(abs(asNow[i][1])) / 100)
        end
        @printf("  %-17s | %6d | %6d | %9.2g | %d, %d, %d | %6d | %9.2g | %6d | %6d\n",
                way, same, differs[1], worst[1], right..., differs[2],
                worst[2], unbounded, tight)
        flush(stdout)
    end
    return nothing
end

# =============================================================================
# The solves by each way
# =============================================================================

function solved(case::NamedTuple)::Nothing
    println("\n#### ", case.name)
    println("way | steps | outer | ends | the best certified dual | bits of ",
            "the multipliers | seconds | of them in the readings | ",
            "readings | fell back")
    for (name, way) in SOLVE_WAYS
        "asItIs" in ARGS && name != "as it is" && continue
        WAY[] = way
        profiledSolve(case)
        CLOCK[], CALLS[], FELL_BACK[] = 0.0, 0, 0
        timed = @timed profiledSolve(case)
        (; state, out) = timed.value
        @printf("  %-25s | %5d | %4d | %s | %.17g | %016x | %7.3f | %7.3f | %6d | %5d\n",
                name, state.steps, out.outer, out.stop, state.best,
                hash(reinterpret(UInt64, Float64.(collect(state.λ)))),
                timed.time, CLOCK[], CALLS[], FELL_BACK[])
    end
    return nothing
end

for case in sixCases()
    "compare" in ARGS && compare(case)
    "solve" in ARGS && solved(case)
end
