# The guard's readings beside exact ones, factorization by factorization:
# d̂ᵢ(Â⁻¹)ᵢᵢ of every row in BigFloat against what `amplified` reads, over a
# set of accuracy.jl's programs. One line a factorization to stdout: the
# rows read, those not told from zero (`lost`), the rows over the bound
# exactly and as read, those that a reading passed though they are
# amplified by more than twice the bound (`missed`), and the readings'
# errors. From the repository's root:
#
#     julia --project=ENV experimental/mergedFactor/guardReadings.jl SET SEEDS
#
# (results/guard-readings-exact.tsv: spread 1:8, lines 1:10, signs 1:10.)
include(joinpath(@__DIR__, "accuracy.jl"))
using Printf
function exactLeft(q, d̂)
    setprecision(BigFloat, 320) do
        _, A = exactDense(q; bits = 320)
        Â = A .+ Diagonal(big.(d̂) .- big.(Array(q.D.diag)))
        Float64.(big.(d̂) .* diag(inv(Â)))
    end
end
function check(name, q; amplification = 16, sweeps = 3)
    form, one = MF.formOf(q)
    setup = MF.setupOf(nothing, form, one)
    setup isa Symbol && return nothing
    W, f = MF.coreOf(form, setup, Float64)
    d = Vector(q.D.diag)
    any(>(0), d) || return nothing
    d̂ = copy(d)
    d̂[d .<= 0] .= maximum(d)
    d̂[MF.drowning(setup, d)] .= maximum(d)
    k = size(setup.QE, 2)
    swept = 0
    while true
        TD, κN, rung = MF.pointGram(setup, d̂; diagnose = true)
        small = MF.smallSystem(TD, setup, W)
        H, soft = MF.heldAgainst(small)
        ρ, read, left = MF.amplified(setup, small, soft, d̂, H)
        lost = MF.unread(setup, read, left)
        exact = exactLeft(q, d̂)
        rows = findall(read)
        errors = abs.(left[rows] .- exact[rows]) ./ (k * eps())
        relative = abs.(left[rows] .- exact[rows]) ./ abs.(exact[rows])
        over = count(>(amplification), abs.(1 ./ exact))
        # rows over the bound exactly that the reading passes (not lost, |ρ| ≤ bound)
        missed = count(i -> abs(1 / exact[i]) > 2 * amplification && !lost[i] && abs(ρ[i]) <= amplification, 1:q.n)
        worstRel = isempty(rows) ? 0.0 : maximum(relative[.!lost[rows]]; init = 0.0)
        # the own readings of the rows far below their holds: |error|/(kε)
        far = [i for i in rows if abs(1 / exact[i]) > 1e6]
        own = isempty(far) ? 0.0 : maximum(abs.(left[far] .- exact[far]) ./ (k * eps()))
        ownRel = isempty(far) ? 0.0 : maximum(abs.(left[far] .- exact[far]) ./ abs.(exact[far]))
        @printf("%s\tsweep %d\tk %d\tκN %.2g\tread %d\tlost %d\tover(exact) %d\tover(read) %d\tmissed %d\tmax err/(kε) %.3g\tmax rel err of rows not lost %.2g\tmax ρ exact %.3g\tdefinite %s\tfar %d\town err/(kε) %.3g\town rel %.2g\n",
                name, swept, k, κN, length(rows), count(lost), over, count(>(amplification), abs.(ρ)), missed,
                isempty(errors) ? 0.0 : maximum(errors), worstRel, maximum(abs, 1 ./ exact), small.definite, length(far), own, ownRel)
        ((!any(lost) && all(<=(amplification), abs.(ρ))) || swept == sweeps) && break
        d̂ = MF.sweptRaise(setup, small, soft, d̂, ρ, read, left, lost; amplification, final = swept == sweeps - 1)
        swept += 1
    end
    flush(stdout)
    return nothing
end
set = ARGS[1]
seeds = eval(Meta.parse(ARGS[2]))
for (key, make) in programs(set), seed in seeds
    check(join((set, key..., seed), " "), make(seed))
end
