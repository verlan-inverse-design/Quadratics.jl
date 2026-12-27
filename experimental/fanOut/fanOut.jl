# One point of the fast form (../familyForms/fastForms.jl) with its work
# over the rows fanned out: a prototype for the plan's W28 (§5.11). Nothing
# in the package loads this file; the README beside it says what it shows.
# It is included after familyForms.jl and fastForms.jl, whose setup and
# small algebra it uses as they are.
#
# What a point does over the rows is sums over the rows: the weighted Gram
# matrix G = RᴴD⁻¹R of the columns held, and products of those columns with
# a few vectors. A sum over rows splits anywhere, so the unit that is fanned
# out is a run of rows of one block of one part (`Unit`), with the columns
# of the part's basis that meet the block. A worker (a device, or a thread
# of the host) holds some units, and at a point it is asked three things:
#
# A. `gramStage!`: its part of G, of h = RᴴD⁻¹b and of D's count, from the
#    point's diagonal and right-hand side, which live on the device;
# B. `rowsStage!`: the rows of the solution from coefficients γ on the
#    columns, y = D⁻¹(b − Rγ), and with them the residual of the rows and
#    the two products that a refinement of the small system needs, Rᴴy and
#    RᴴD⁻¹r;
# C. `correctStage!`: a correction of y from coefficients δγ, the sizes of
#    the step and of y, and for a further round the products of B again.
#
# Between them the host has small matrices alone: each cluster's core and
# its factors, in twice the precision where their terms say so
# (`FastForms._factors`), and each part's small system. What crosses at a
# point is counted (`Tally`), and each stage is timed.
#
# Everything over the rows is a broadcast, a reduction or a product
# through the package's `multiply!`, so that a unit runs on any array that
# the package does: `Array`, `JLArray`, `CuArray`.
module FanOut

using LinearAlgebra
using Quadratics: Quadratics, Quadratic, multiply!
using ..FamilyForms: FamilyForms
using ..FastForms: FastForms, FormsSetup, KAPPA

# What crossed between the host and a unit's device, in bytes and in
# transfers, and the operations over the rows that the device was asked
# for.
mutable struct Tally
    toDevice::Int
    toHost::Int
    sends::Int
    reads::Int
    calls::Int
end
Tally() = Tally(0, 0, 0, 0, 0)

# A run of rows of one block of a part, on a worker: the rows among the
# quadratic's, the columns of the part's basis that meet the block
# (`touching`, among the part's `m`), and those columns on these rows, `R`,
# where the worker has them.
struct Unit{TM <: AbstractMatrix}
    part::Int
    worker::Int
    rows::Vector{Int}
    touching::Vector{Int}
    R::TM
    tally::Tally
end

"""
    Fan

A `FormsSetup` with its columns on workers: the `units`, by part
(`byPart`) and by worker (`byWorker`); `to`, which takes a host array to
where a worker's arrays live, and `synchronize`, which waits for the work
asked of a device (for a `CuArray`, `CUDA.synchronize`); `panel`, the rows
whose weighted columns are formed at a time (0: all of a unit's).
"""
struct Fan{T, TE, RT, TM <: AbstractMatrix}
    setup::FormsSetup{T, TE, RT}
    units::Vector{Unit{TM}}
    byPart::Vector{Vector{Int}}
    byWorker::Vector{Vector{Int}}
    to::Any
    synchronize::Any
    panel::Int
end

"""
    fanOut(setup; to = identity, synchronize = () -> nothing, workers = 1,
           chunk = typemax(Int), panel = 0) -> Fan

The columns that `formsSetup` holds, put on `workers` workers: each block
of each part in runs of at most `chunk` rows, the largest units first, each
to the worker with the least on it so far (by rows times columns).
"""
function fanOut(setup::FormsSetup{T, TE, RT}; to = identity,
                synchronize = () -> nothing, workers::Int = 1,
                chunk::Int = typemax(Int),
                panel::Int = 0)::Fan{T, TE, RT} where {T, TE, RT}
    pieces = NamedTuple[]
    for (p, part) in enumerate(setup.parts)
        for (rows, R, touching) in zip(part.rows, part.R, part.touching)
            isempty(touching) && continue
            for first_ in 1:chunk:length(rows)
                range = first_:min(first_ + chunk - 1, length(rows))
                push!(pieces, (; part = p, rows = rows[range], touching,
                               R = R[range, :]))
            end
        end
    end
    load, placed = zeros(Int, workers), Vector{Int}(undef, length(pieces))
    for i in sortperm([length(piece.R) for piece in pieces]; rev = true)
        placed[i] = argmin(load)
        load[placed[i]] += length(pieces[i].R)
    end
    moved = [to(piece.R) for piece in pieces]
    TM = isempty(moved) ? Matrix{T} : typeof(first(moved))
    units = Unit{TM}[Unit{TM}(piece.part, placed[i], piece.rows,
                              piece.touching, moved[i], Tally())
                     for (i, piece) in enumerate(pieces)]
    return Fan{T, TE, RT, TM}(
        setup, units,
        [findall(unit -> unit.part == p, units)
         for p in eachindex(setup.parts)],
        [findall(unit -> unit.worker == w, units) for w in 1:workers],
        to, synchronize, panel)
end

# A unit's arrays at a point, where the worker has them: the diagonal `d`
# and its inverse `w`, the right-hand sides `b`, and what the stages write:
# the solution's rows `y`, the product `t` = Rγ, the residual `r`, two
# buffers of that size (`s`, `e`), the weighted columns `S` (of `panel`
# rows, or all), and the small results before they cross: `out`, of
# m × (m + k), and `pair`, of m × 2k, and the coefficients `γ`, of m × k.
struct UnitPoint{TV <: AbstractVector, TM <: AbstractMatrix}
    d::TV
    w::TV
    b::TM
    y::TM
    t::TM
    r::TM
    s::TM
    e::TM
    S::TM
    out::TM
    pair::TM
    γ::TM
end

"""
    Point

The point's data: on the workers, unit by unit, the diagonal and `k`
right-hand sides (one, the linear part, for the stationary point); on the
host, the quadratic with its columns even (`q`: a point reads its groups'
cores and offsets, small matrices, and never its columns), and the diagonal
and the right-hand sides, for the rows that no group meets.
"""
struct Point{T, RT}
    k::Int
    offsets::Bool
    units::Vector{UnitPoint}
    q::Quadratic{T}
    d::Vector{RT}
    b::Matrix{T}
end

"""
    loadPoint(fan, q, B = nothing) -> Point

The diagonal of `q` and its linear part, or the columns `B`, on the
workers, with the arrays that the stages write. (In the package they would
be there already: a quadratic lives on its device. What this moves is not
counted among a point's crossings.) It also does here, once, what
`solveFast` does at every point over all of the columns' entries on the
host: bringing them to even lengths (`_evenColumns`) and holding them
against the setup's. With a setup that knows its columns' scales and by
what they are told apart, a point would need neither; the cores and the
offsets are all that it reads of the groups. Throws where the fast form
would put
rows of a part into its small system, which the prototype does not do:
rows that a coupling meets, rows whose diagonal is a hundredth of the
part's largest or less, and parts of at most eight rows a column.
"""
function loadPoint(fan::Fan{T, TE, RT}, q::Quadratic{T},
                   B = nothing)::Point{T, RT} where {T, TE, RT}
    q.couplings === nothing ||
        throw(ArgumentError("the prototype takes no couplings"))
    q = Quadratics._evenColumns(q)
    setup = fan.setup
    all(setup.given[i] == q.lowRank[g].U
        for (i, g) in enumerate(setup.groups)) ||
        throw(ArgumentError("the setup is of other columns"))
    d = Vector{RT}(FamilyForms._diagonal(q))
    b = B === nothing ?
        reshape(q.b === nothing ? zeros(T, setup.n) : Vector{T}(q.b), :, 1) :
        Matrix{T}(B)
    for part in setup.parts
        rows = reduce(vcat, part.rows)
        largest = maximum(abs, view(d, rows))
        (any(i -> 100 * abs(d[i]) <= largest, rows) ||
         length(rows) <= 8 * part.m) &&
            throw(ArgumentError("a part with rows for its small system"))
    end
    k = size(b, 2)
    units = map(fan.units) do unit
        n, m = size(unit.R)
        like(dims...) = similar(unit.R, T, dims...)
        du = fan.to(d[unit.rows])
        UnitPoint(du, similar(du), fan.to(b[unit.rows, :]), like(n, k),
                  like(n, k), like(n, k), like(n, k), like(n, k),
                  like(fan.panel > 0 ? min(fan.panel, n) : n, m + k),
                  like(m, m + k), like(m, 2k), like(m, k))
    end
    return Point{T, RT}(k, B === nothing, units, q, d, b)
end

# =============================================================================
# The stages on a unit
# =============================================================================

# Stage A. The unit's part of Rᴴ D⁻¹ [R b], into `at.out`, and the number
# of its rows with a negative diagonal: five operations for a unit taken
# whole and two transfers to the host (three with a negative row).
function gramStage!(fan::Fan{T}, unit::Unit, at::UnitPoint,
                    k::Int)::Tuple where {T}
    n, m = size(unit.R)
    at.w .= inv.(at.d)
    panel = size(at.S, 1)
    for first_ in 1:panel:n
        rows = first_:min(first_ + panel - 1, n)
        whole = length(rows) == n
        R = whole ? unit.R : view(unit.R, rows, :)
        S = length(rows) == panel ? at.S : view(at.S, 1:length(rows), :)
        w = whole ? at.w : view(at.w, rows)
        view(S, :, 1:m) .= R .* w
        view(S, :, m+1:m+k) .= (whole ? at.b : view(at.b, rows, :)) .* w
        multiply!(at.out, R', S, true, first_ > 1)
        unit.tally.calls += 3
    end
    negatives = count(<(0), at.d)
    unit.tally.calls += 2
    # What D holds along each column, Σ|r|²/|d|, is the Gram matrix's
    # diagonal where D is positive, and a sum of its own where it is not.
    along = negatives == 0 ? nothing :
            vec(received!(unit, fan,
                          sum(abs2.(unit.R) .* abs.(at.w); dims = 1)))
    return received!(unit, fan, at.out), negatives, along
end

# Stage B. The rows of the solution for the coefficients γ on the unit's
# columns, y = D⁻¹(b − Rγ), with t = Rγ kept; and with `refine` the
# residual r = b − D y − t and the products Rᴴy and RᴴD⁻¹r, side by side in
# `at.pair`.
function rowsStage!(fan::Fan{T}, unit::Unit, at::UnitPoint, γ::Matrix{T},
                    refine::Bool)::Union{Nothing, Matrix{T}} where {T}
    sent!(unit, at.γ, γ)
    multiply!(at.t, unit.R, at.γ)
    at.y .= at.w .* (at.b .- at.t)
    unit.tally.calls += 2
    refine || (fan.synchronize(); return nothing)
    return residualProducts!(fan, unit, at)
end

# The residual of the rows and its two products, for the next round.
function residualProducts!(fan::Fan{T}, unit::Unit,
                           at::UnitPoint)::Matrix{T} where {T}
    k = size(at.y, 2)
    at.r .= at.b .- at.d .* at.y .- at.t
    at.e .= at.w .* at.r
    multiply!(view(at.pair, :, 1:k), unit.R', at.y)
    multiply!(view(at.pair, :, k+1:2k), unit.R', at.e)
    unit.tally.calls += 4
    return received!(unit, fan, at.pair)
end

# Stage C. The correction of y for the coefficients δγ, Δy = D⁻¹(r − Rδγ),
# with t following; the squared lengths of Δy and of y, column by column;
# and with `refine` the next round's residual and products.
function correctStage!(fan::Fan{T}, unit::Unit, at::UnitPoint, δγ::Matrix{T},
                       refine::Bool)::NamedTuple where {T}
    sent!(unit, at.γ, δγ)
    multiply!(at.s, unit.R, at.γ)
    at.e .= at.w .* (at.r .- at.s)
    at.y .+= at.e
    at.t .+= at.s
    step = received!(unit, fan, sum(abs2, at.e; dims = 1))
    whole = received!(unit, fan, sum(abs2, at.y; dims = 1))
    unit.tally.calls += 6
    return (; step = vec(step), whole = vec(whole),
            products = refine ? residualProducts!(fan, unit, at) : nothing)
end

# A small array to the host, counted, after the device has finished.
function received!(unit::Unit, fan::Fan, small::AbstractArray)::Array
    fan.synchronize()
    host = Array(small)
    unit.tally.toHost += sizeof(host)
    unit.tally.reads += 1
    return host
end

# A small host array into its place on the device, counted.
function sent!(unit::Unit, place::AbstractArray, small::Array)::Nothing
    copyto!(place, small)
    unit.tally.toDevice += sizeof(small)
    unit.tally.sends += 1
    return nothing
end

# f(u) for every unit of `chosen` parts, the units of a worker one after
# another in a task of its own.
function onWorkers(f, fan::Fan, chosen::AbstractVector{Bool})::Nothing
    busy = [[u for u in units if chosen[fan.units[u].part]]
            for units in fan.byWorker]
    filter!(!isempty, busy)
    if length(busy) <= 1
        foreach(units -> foreach(f, units), busy)
        return nothing
    end
    @sync for units in busy
        Threads.@spawn foreach(f, units)
    end
    return nothing
end

# =============================================================================
# A point
# =============================================================================

# The stages whose seconds a point reports: the three over the rows, as the
# host waits for them, and the host's own, part by part and summed: the
# cores' factors, the small system's making and factoring, and its solves.
const STAGES = (:gram, :rows, :correct, :cores, :system, :solves)

"""
    solvePoint!(fan, point; κ, wide = :detect, rounds = 6,
                hostTasks = false)
        -> (; status, negativeCount, uncertainty, wide, rounds, seconds,
            crossed, systems)

One point of `solveFast` with the work over the rows on the workers: the
stationary point of the point's quadratic, or the fields of its right-hand
sides, left where the units are (`gather` brings them to the host).
`rounds` is the most refinements; a part stops at a step of at most 4ε of
its solution. The uncertainty is what the cores' terms may have lost and
the last step: the estimate of `solveFast` from random errors is not made
here. `seconds` has the stages' times and the whole call's (`:all`),
`crossed` what crossed during the call (a `Tally`, the units' summed),
`systems` the parts' small systems as they were formed, and `hostTasks`
solves them in tasks of their own.
"""
function solvePoint!(fan::Fan{T, TE, RT}, point::Point{T, RT};
                     κ::Real = KAPPA, wide::Symbol = :detect,
                     rounds::Int = 6,
                     hostTasks::Bool = false)::NamedTuple where {T, TE, RT}
    started = time_ns()
    q, setup, k = point.q, fan.setup, point.k
    parts = eachindex(setup.parts)
    seconds = Dict{Symbol, Float64}(stage => 0.0 for stage in STAGES)
    before = total(fan)
    onParts(f) = hostTasks && length(parts) > 1 ?
                 (@sync for p in parts; Threads.@spawn f(p); end) :
                 foreach(f, parts)
    # A. The Gram matrices.
    blocks = Vector{Matrix{T}}(undef, length(fan.units))
    negative = zeros(Int, length(fan.units))
    along = Vector{Any}(undef, length(fan.units))
    seconds[:gram] = @elapsed onWorkers(fan, trues(length(parts))) do u
        blocks[u], negative[u], along[u] =
            gramStage!(fan, fan.units[u], point.units[u], k)
    end
    # Each part's cores, its small system and the coefficients of its rows.
    states = Vector{Any}(undef, length(parts))
    clocks = [Dict{Symbol, Float64}(:cores => 0.0, :system => 0.0,
                                    :solves => 0.0) for _ in parts]
    onParts() do p
        states[p] = partSystem(fan, point, q, p, blocks, along, RT(κ),
                               wide, clocks[p])
    end
    live = [state.status === :converged for state in states]
    # B. The rows, and what the first round needs of them.
    products = Vector{Any}(undef, length(fan.units))
    seconds[:rows] = @elapsed onWorkers(fan, live) do u
        unit = fan.units[u]
        products[u] = rowsStage!(fan, unit, point.units[u],
                                 states[unit.part].γ[unit.touching, :],
                                 rounds > 0)
    end
    # C. The rounds: each a correction on the host and on the rows.
    done, moves = zeros(Int, length(parts)), fill(RT(Inf), length(parts))
    rounds == 0 && (moves .= 0)
    steps = Vector{Any}(undef, length(fan.units))
    for round in 1:rounds
        any(live) || break
        onParts() do p
            live[p] || return
            clocks[p][:solves] += @elapsed begin
                states[p] = corrected(fan, states[p], p, products, k)
            end
        end
        again = round < rounds
        seconds[:correct] += @elapsed onWorkers(fan, live) do u
            unit = fan.units[u]
            steps[u] = correctStage!(fan, unit, point.units[u],
                                     states[unit.part].δγ[unit.touching, :],
                                     again)
            products[u] = steps[u].products
        end
        for p in parts
            live[p] || continue
            mine = fan.byPart[p]
            step = sum(steps[u].step for u in mine)
            whole = sum(steps[u].whole for u in mine)
            moves[p] = sqrt(maximum(step ./ max.(whole, floatmin(RT))))
            done[p] = round
            moves[p] <= 4 * eps(RT) && (live[p] = false)
        end
    end
    for stage in (:cores, :system, :solves)
        seconds[stage] = sum(clock[stage] for clock in clocks)
    end
    # The point's status, count and uncertainty, as `solveFast` has them.
    free = setup.free
    negatives = count(<(0), view(point.d, free))
    status = any(iszero, view(point.d, free)) ? :singular : :converged
    uncertainty, widened = zero(RT), 0
    for p in parts
        state = states[p]
        widened += state.wide
        if state.status === :singular
            status, uncertainty = :singular, RT(Inf)
            continue
        end
        now = max(state.lost, moves[p])
        uncertainty = max(uncertainty, now)
        status === :converged && now > 1 / 1000 && (status = :unsettled)
        negatives += state.negatives + sum(negative[fan.byPart[p]])
    end
    status === :converged && negatives > 0 && (status = :notConcave)
    seconds[:all] = (time_ns() - started) / 1e9
    return (; status,
            negativeCount = status === :singular ? nothing : negatives,
            uncertainty, wide = widened, rounds = maximum(done; init = 0),
            seconds, crossed = total(fan) - before,
            systems = [state.K for state in states])
end

# A part's small algebra after stage A: G and h from its units' blocks,
# each cluster's factors, the small system and its factorization, and the
# coefficients γ on the basis of the first solve's rows. `clock` takes the
# seconds of the cores, of the system and of the solve.
function partSystem(fan::Fan{T, TE, RT}, point::Point{T, RT},
                    q::Quadratic{T}, p::Int, blocks::Vector, along::Vector,
                    κ::RT, wide::Symbol,
                    clock::Dict)::NamedTuple where {T, TE, RT}
    setup, k = fan.setup, point.k
    part = setup.parts[p]
    m = part.m
    G, h, gdiag = zeros(T, m, m), zeros(T, m, k), zeros(RT, m)
    for u in fan.byPart[p]
        I = fan.units[u].touching
        block = view(blocks[u], :, 1:length(I))
        view(G, I, I) .+= block
        view(h, I, :) .+= view(blocks[u], :, length(I)+1:length(I)+k)
        view(gdiag, I) .+= along[u] === nothing ? real.(diag(block)) :
                           along[u]
    end
    G = (G + G') / 2
    gdiag .= max.(gdiag, floatmin(RT))
    local forms
    clock[:cores] += @elapsed begin
        forms = map(part.clusters) do cluster
            I = cluster.columns
            scale = max(maximum(abs, view(h, I, :); init = zero(RT)),
                        FastForms._offsetScale(setup, q, cluster))
            FastForms._factors(setup, q, cluster, inv.(view(gdiag, I)),
                               scale, κ, wide)
        end
    end
    widened = count(form -> form.wide, forms)
    lost = maximum(form -> form.lost, forms; init = zero(RT))
    local K, M, scaling, factors, singular
    ρs = cumsum([0; [length(form.Δ) for form in forms]])
    ranges = [ρs[c]+1:ρs[c+1] for c in eachindex(forms)]
    ρ = ρs[end]
    g₀, Δ, β = zeros(T, m), zeros(RT, ρ), zeros(T, ρ)
    for (cluster, form, range) in zip(part.clusters, forms, ranges)
        g₀[cluster.columns] .= form.force
        Δ[range], β[range] = form.Δ, form.β
    end
    clock[:system] += @elapsed begin
        K = zeros(T, ρ, ρ)
        for (c, (cluster, form)) in enumerate(zip(part.clusters, forms))
            for c′ in cluster.meets
                block = form.L' * (view(G, cluster.columns,
                                        part.clusters[c′].columns) *
                                   forms[c′].L)
                view(K, ranges[c], ranges[c′]) .-= block
                c′ == c || (view(K, ranges[c′], ranges[c]) .-= block')
            end
        end
        for i in 1:ρ
            K[i, i] -= inv(Δ[i])
        end
        scaling = FamilyForms._equilibrating(K)
        M = Hermitian(scaling .* K .* scaling')
        factors = ρ == 0 ? nothing : bunchkaufman(M, true; check = false)
        singular = ρ > 0 && (!issuccess(factors) ||
                             FamilyForms._isSingular(M, factors))
    end
    onto(γ) = FastForms._spread(part.clusters, forms, ranges, γ, m)
    back(y) = FastForms._gathered(part.clusters, forms, ranges, y, ρ)
    # (A part none of whose factors holds anything has no small system.)
    solved(right) = ρ == 0 ? right :
                    scaling .* (factors \ (scaling .* right))
    singular && return (; status = :singular, wide = widened, lost, K)
    local f, γ
    βs = point.offsets ? reshape(β, :, 1) : zeros(T, ρ, k)
    clock[:solves] += @elapsed begin
        # (Rᴴ D⁻¹ (b − R g₀) is h − G g₀: no pass over the rows.)
        first_ = point.offsets ? h .- G * g₀ : h
        f = solved(.-βs .- back(first_))
        γ = onto(f)
        point.offsets && (γ .+= g₀)
    end
    return (; status = :converged, wide = widened, lost, K, Δ, βs, onto,
            back, solved, f, γ, δγ = zeros(T, m, k),
            negatives = (ρ == 0 ? 0 : FastForms._negatives(factors.D)) -
                        count(>(0), Δ))
end

# A round on the host: the residual of the small system from the units'
# products Rᴴy and RᴴD⁻¹r, the correction Δf of the forces, and its
# coefficients δγ on the basis.
function corrected(fan::Fan{T}, state::NamedTuple, p::Int, products::Vector,
                   k::Int)::NamedTuple where {T}
    m = fan.setup.parts[p].m
    rowsOf, residualOf = zeros(T, m, k), zeros(T, m, k)
    for u in fan.byPart[p]
        I = fan.units[u].touching
        view(rowsOf, I, :) .+= view(products[u], :, 1:k)
        view(residualOf, I, :) .+= view(products[u], :, k+1:2k)
    end
    (; Δ, βs, onto, back, solved, f) = state
    Δf = solved(.-(βs .+ back(rowsOf) .- f ./ Δ) .- back(residualOf))
    return merge(state, (; f = f .+ Δf, δγ = onto(Δf)))
end

"""
    gather(fan, point) -> Matrix

The point's solution on the host, the rows that no group meets among them.
"""
function gather(fan::Fan{T}, point::Point{T})::Matrix{T} where {T}
    x = zeros(T, fan.setup.n, point.k)
    for (unit, at) in zip(fan.units, point.units)
        x[unit.rows, :] .= Array(at.y)
    end
    free = fan.setup.free
    x[free, :] .= view(point.b, free, :) ./ view(point.d, free)
    return x
end

# The units' tallies summed, and the difference of two sums.
function total(fan::Fan)::Tally
    sum_ = Tally()
    for unit in fan.units, field in fieldnames(Tally)
        setfield!(sum_, field,
                  getfield(sum_, field) + getfield(unit.tally, field))
    end
    return sum_
end
Base.:-(a::Tally, b::Tally)::Tally =
    Tally((getfield(a, field) - getfield(b, field)
           for field in fieldnames(Tally))...)

end
