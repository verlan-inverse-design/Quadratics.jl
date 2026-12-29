# The readings whose reach differs between the rotations and one step from
# below: what the bound over the rate is, in its two words, by each way.
#
#     julia --project=ENV --threads=4 reachCases.jl PLAYGROUND CASE...
include(joinpath(@__DIR__, "readingsInSolves.jl"))
for case in sixCases()
    case.name in ARGS || continue
    empty!(KEPT)
    WAY[] = keeping
    profiledSolve(case)
    println("#### ", case.name, ": ", length(KEPT), " readings")
    for k in KEPT
        a, b = pairsByRotations(k), pairsFromBelow(k, 1)
        ra = readings(a.θ₁, a.rate₁, a.rate₀, k, k.μ, k.δ)
        rb = readings(b.θ₁, b.rate₁, b.rate₀, k, k.μ, k.δ)
        ra[2] == rb[2] && continue
        bound = k.ρ² / k.δ + k.allowance
        xa, xb = bound / a.rate₀, bound / b.rate₀
        println("  order ", size(k.S, 1), ": reach ", ra[2], " and ", rb[2],
                "; the bound over the rate, its low word over its high: ",
                xa.lo / xa.hi, " and ", xb.lo / xb.hi, "; the rates differ by ",
                Float64(abs(a.rate₀ - b.rate₀) / a.rate₀), " of themselves; ",
                "ρ² = ", Float64(k.ρ²), ", ‖Ṽ‖² over the rate ",
                Float64(sum(abs2, k.V) / a.rate₀))
    end
end
