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
#
# Where the columns live. A unit's vectors (the diagonal, the right-hand
# sides, the solution's rows) are always where its worker is. Its columns
# are there too (`fanOut`'s default), or they stay on the host and pass
# through the worker a panel of rows at a time (`streamed = true`): every
# stage then takes each panel once, so a point with one round is three
# crossings of the columns, and nothing of the rows' size comes back. A
# stage does the same operations on the same runs of rows either way, so
# the two give the same bits. With a `budget` of bytes a worker, which the
# caller reads from the device, the choice is made unit by unit from what
# the setup says the fan needs (`footprint`): the vectors and the panels'
# buffers first, then as many units' columns as fit, and the others are
# streamed. With `ahead` the next panel is copied while the stage works on
# the one before it.
#
# What the host keeps. With `overflow = :host` the units that the budget
# does not hold are not streamed: they stay on the host with their vectors,
# as the units of workers that are tasks of the host, beside the device's.
# The host's own units take their rows `hostPanel` at a time: in pieces
# that stay in a core's cache a stage reads their columns from memory
# once, where a unit taken whole reads them for every pass.
#
# In which type. The Gram matrix is where the arithmetic is (2nm² flops on
# 8nm bytes); the other passes are bound by the memory they read. With
# `gram = Float32` stage A reads a copy of the columns in that type and
# returns G and h to its rounding, and the rounds, whose residuals are of
# the columns as they were given, in the working precision, bring the point
# back to that precision where the small system allows it.
module FanOut

using LinearAlgebra
using Quadratics: Quadratics, Quadratic, multiply!
using ..FamilyForms: FamilyForms
using ..FastForms: FastForms, FormsSetup, KAPPA

# What crossed between the host and a unit's device, in bytes and in
# transfers, and the operations over the rows that the device was asked
# for; and, of columns that the host holds, the bytes that passed through
# the device (`streamed`) and the panels they came in.
mutable struct Tally
    toDevice::Int
    toHost::Int
    sends::Int
    reads::Int
    calls::Int
    streamed::Int
    panels::Int
end
Tally() = Tally(0, 0, 0, 0, 0, 0, 0)

# A run of rows of one block of a part, on a worker: the rows among the
# quadratic's, the columns of the part's basis that meet the block
# (`touching`, among the part's `m`), and those columns on these rows: `R`,
# where the worker has them, and `Rg`, the same in the Gram matrix's type
# (`R` itself where that is the working type). Columns that are streamed
# stay on the host, in panels of rows (`held`, and `heldg` in the Gram
# matrix's type), and `R` and `Rg` have no rows.
struct Unit{TM <: AbstractMatrix, TG <: AbstractMatrix}
    part::Int
    worker::Int
    rows::Vector{Int}
    touching::Vector{Int}
    R::TM
    Rg::TG
    held::Vector
    heldg::Vector
    tally::Tally
end

"""
    Fan

A `FormsSetup` with its columns on workers: the `units`, by part
(`byPart`) and by worker (`byWorker`); `to`, which takes a host array to
where a worker's arrays live, and `synchronize`, which waits for the work
asked of a device (for a `CuArray`, `CUDA.synchronize`); `panel`, the rows
that a stage takes at a time (0: all of a unit's), and `hostPanel`, the
same for the units that the host holds as its own (a piece that stays in a
core's cache is read from memory once a stage); `ahead`, whether a
streamed panel is copied while the one before it is worked on; and `gram`,
the type of the Gram matrix's arithmetic. A unit's columns are streamed
where it holds them in panels on the host (`isStreamed`). The units need
not be of one kind: with `overflow = :host` those that the budget does not
hold are the host's own, arrays and work (`onHost`).
"""
struct Fan{T, TE, RT}
    setup::FormsSetup{T, TE, RT}
    units::Vector{Unit}
    byPart::Vector{Vector{Int}}
    byWorker::Vector{Vector{Int}}
    to::Any
    synchronize::Any
    panel::Int
    hostPanel::Int
    ahead::Bool
    gram::Type
end

isStreamed(unit::Unit)::Bool = !isempty(unit.held)
# (A unit whose columns stay on the host as its own, not as panels to send:
# an overflow unit under `overflow = :host` on a fan of a device.)
onHost(unit::Unit)::Bool = unit.R isa Array && isempty(unit.held)
# The rows that a stage takes of a unit at a time (0: all of them).
atATime(fan::Fan, unit::Unit)::Int =
    onHost(unit) ? fan.hostPanel : fan.panel

"""
    residentShare(fan) -> Float64

The share of the fan's columns, by their entries, that live where the
workers are (the host's own units among them: `hostShare` has theirs).
"""
function residentShare(fan::Fan)::Float64
    entries(unit) = length(unit.rows) * length(unit.touching)
    all_ = sum(entries, fan.units; init = 0)
    return all_ == 0 ? 1.0 :
           sum(entries, filter(!isStreamed, fan.units); init = 0) / all_
end
function hostShare(fan::Fan)::Float64
    entries(unit) = length(unit.rows) * length(unit.touching)
    all_ = sum(entries, fan.units; init = 0)
    return all_ == 0 ? 0.0 :
           sum(entries, filter(onHost, fan.units); init = 0) / all_
end

# The runs of rows that `fanOut` makes of a setup: each block of each part
# in runs of at most `chunk` rows.
function runsOf(setup::FormsSetup, chunk::Int)::Vector{NamedTuple}
    pieces = NamedTuple[]
    for (p, part) in enumerate(setup.parts)
        for (rows, R, touching) in zip(part.rows, part.R, part.touching)
            isempty(touching) && continue
            for first_ in 1:chunk:length(rows)
                range = first_:min(first_ + chunk - 1, length(rows))
                push!(pieces, (; part = p, rows = rows[range], touching, R,
                               range))
            end
        end
    end
    return pieces
end

# The bytes that a run of n rows and m columns asks of its worker: its
# vectors and small arrays; the buffers of its panels and of its weighted
# columns; and its columns, where they live there.
function needsOf(::Type{T}, n::Int, m::Int, panel::Int, sides::Int,
                 gram::Type, ahead::Bool)::NamedTuple where {T}
    narrow = gram !== T
    taken = 0 < panel < n ? panel : n
    vectors = sizeof(real(T)) * 2n + sizeof(T) * (6n * sides + 3m * sides) +
              sizeof(gram) * m * (m + sides)
    landing = 0 < panel ?
              (ahead ? 2 : 1) * (1 + (n > panel && n % panel > 0)) * taken *
              m * (sizeof(T) + (narrow ? sizeof(gram) : 0)) : 0
    buffers = landing + sizeof(gram) * taken * (m + sides)
    columns = n * m * (sizeof(T) + (narrow ? sizeof(gram) : 0))
    return (; vectors, buffers, columns)
end

"""
    footprint(setup; chunk = typemax(Int), panel = 0, sides = 1, gram = T,
              ahead = false) -> (; vectors, buffers, columns)

The bytes that a fan of `setup` asks of its workers, in all: the vectors
of its units for points of `sides` right-hand sides, which are always where
the workers are; the buffers of its panels; and its columns, where they
live there. It is of the setup alone, so that a caller can hold it against
what a device has free before anything is moved.
"""
function footprint(setup::FormsSetup{T}; chunk::Int = typemax(Int),
                   panel::Int = 0, sides::Int = 1, gram::Type = T,
                   ahead::Bool = false)::NamedTuple where {T}
    needs = [needsOf(T, length(piece.range), length(piece.touching), panel,
                     sides, gram, ahead) for piece in runsOf(setup, chunk)]
    return (; vectors = sum(need -> need.vectors, needs; init = 0),
            buffers = sum(need -> need.buffers, needs; init = 0),
            columns = sum(need -> need.columns, needs; init = 0))
end

"""
    fanOut(setup; to = identity, synchronize = () -> nothing, workers = 1,
           chunk = typemax(Int), panel = 0, streamed = false,
           budget = nothing, sides = 1, ahead = false, lock = identity,
           gram = T, overflow = :streamed, hostWorkers = 1,
           hostPanel = panel) -> Fan

The columns that `formsSetup` holds, put on `workers` workers: each block
of each part in runs of at most `chunk` rows, the largest units first, each
to the worker with the least on it so far (by rows times columns). With
`streamed` the columns stay on the host, in panels of `panel` rows that
`lock` has seen (for a `CuArray`, `CUDA.pin`, which page-locks them), and
only the vectors are moved. With `budget`, the bytes that a worker may
hold of this fan (for a device, what it has free, less a margin), every
unit's vectors and buffers are counted first, for points of `sides`
right-hand sides, then as many units' columns as fit stay on the worker,
the largest first, and the others are streamed; every unit is then taken
by panels, so that the point's bits do not depend on the budget. `ahead`
copies a streamed panel while the one before it is worked on. `gram` is
the type in which the Gram matrix is formed, from a copy of the columns in
that type where it is not the working one. With `overflow = :host` the
units that the budget does not hold are not streamed: they stay on the
host with their vectors, as the units of `hostWorkers` more workers, which
are tasks of the host. The host's own units, those and every unit of a fan
whose `to` leaves its arrays on the host, are taken `hostPanel` rows at a
time.
"""
function fanOut(setup::FormsSetup{T, TE, RT}; to = identity,
                synchronize = () -> nothing, workers::Int = 1,
                chunk::Int = typemax(Int), panel::Int = 0,
                streamed::Bool = false, budget::Union{Nothing, Real} = nothing,
                sides::Int = 1, ahead::Bool = false, lock = identity,
                gram::Type = T, overflow::Symbol = :streamed,
                hostWorkers::Int = 1,
                hostPanel::Int = panel)::Fan{T, TE, RT} where {T, TE, RT}
    overflow in (:streamed, :host) ||
        throw(ArgumentError("overflow is :streamed or :host"))
    (streamed || (budget !== nothing && overflow === :streamed)) &&
        panel <= 0 &&
        throw(ArgumentError("streamed columns come in panels: set `panel`"))
    pieces = runsOf(setup, chunk)
    sizes = [length(piece.range) * length(piece.touching)
             for piece in pieces]
    load, placed = zeros(Int, workers), Vector{Int}(undef, length(pieces))
    order = sortperm(sizes; rev = true)
    for i in order
        placed[i] = argmin(load)
        load[placed[i]] += sizes[i]
    end
    # Whose columns live on their worker.
    resident = fill(!streamed, length(pieces))
    if budget !== nothing
        needs = [needsOf(T, length(piece.range), length(piece.touching),
                         panel, sides, gram, ahead) for piece in pieces]
        left = fill(Float64(budget), workers)
        for (i, need) in enumerate(needs)
            left[placed[i]] -= need.vectors + need.buffers
        end
        if overflow === :host
            # (A unit that stays on the host takes nothing of the budget:
            # each is counted whole, vectors and buffers with its columns.)
            left .= Float64(budget)
            resident .= false
            for i in order
                all_ = needs[i].vectors + needs[i].buffers + needs[i].columns
                if all_ <= left[placed[i]]
                    resident[i] = true
                    left[placed[i]] -= all_
                end
            end
        else
            any(<(0), left) && throw(ArgumentError(
                "the budget does not hold the fan's vectors and buffers, " *
                "which the prototype keeps where the worker is"))
            resident .= false
            for i in order
                if needs[i].columns <= left[placed[i]]
                    resident[i] = true
                    left[placed[i]] -= needs[i].columns
                end
            end
        end
    end
    # The units that stay on the host as its own, each to the host's worker
    # with the least on it so far.
    hosted = budget !== nothing && overflow === :host ? .!resident :
             falses(length(pieces))
    if any(hosted)
        hostLoad = zeros(Int, hostWorkers)
        for i in order
            hosted[i] || continue
            placed[i] = workers + argmin(hostLoad)
            hostLoad[placed[i] - workers] += sizes[i]
        end
        workers += hostWorkers
    end
    narrow = gram !== T
    locked(panel_) = (lock(panel_); panel_)
    inPanels(R) = [locked(R[first_:min(first_ + panel - 1, size(R, 1)), :])
                   for first_ in 1:panel:size(R, 1)]
    columnsOf(piece) = piece.R[piece.range, :]
    # (Streamed columns leave an array without rows where the worker is,
    # which says of what kind its arrays are.)
    there(R, here) = to(here ? R : R[1:0, :])
    units = Unit[]
    for (i, piece) in enumerate(pieces)
        R = columnsOf(piece)
        if hosted[i]
            Rg = narrow ? gram.(R) : R
            push!(units, Unit{typeof(R), typeof(Rg)}(
                piece.part, placed[i], piece.rows, piece.touching, R, Rg,
                Matrix{T}[], Matrix{T}[], Tally()))
            continue
        end
        moved = there(R, resident[i])
        held = resident[i] ? Matrix{T}[] : inPanels(R)
        movedg = narrow ? there(gram.(R), resident[i]) : moved
        heldg = !narrow || resident[i] ? held : inPanels(gram.(R))
        push!(units, Unit{typeof(moved), typeof(movedg)}(
            piece.part, placed[i], piece.rows, piece.touching, moved, movedg,
            held, heldg, Tally()))
    end
    return Fan{T, TE, RT}(
        setup, units,
        [findall(unit -> unit.part == p, units)
         for p in eachindex(setup.parts)],
        [findall(unit -> unit.worker == w, units) for w in 1:workers],
        to, synchronize, panel, hostPanel, ahead, gram)
end

# A unit's arrays at a point, where the worker has them: the diagonal `d`
# and its inverse `w`, the right-hand sides `b`, and what the stages write:
# the solution's rows `y`, the product `t` = Rγ, the residual `r`, two
# buffers of that size (`s`, `e`), the weighted columns `S` (of `panel`
# rows, or all) and the small result `out`, of m × (m + k), both in the
# Gram matrix's type, `pair`, of m × 2k, and the coefficients `γ`, of
# m × k. `P` and `Pg` are where a panel of the columns lands, by its number
# of rows (the last panel may be shorter): one that the host sends, or a
# run of rows of columns that live here; two places a size where panels are
# copied ahead.
struct UnitPoint{TV <: AbstractVector, TM <: AbstractMatrix,
                 TG <: AbstractMatrix}
    d::TV
    w::TV
    b::TM
    y::TM
    t::TM
    r::TM
    s::TM
    e::TM
    S::TG
    out::TG
    pair::TM
    γ::TM
    P::Dict{Int, Vector{TM}}
    Pg::Dict{Int, Vector{TG}}
end

# A unit's arrays for a point with the diagonal `d` and the right-hand
# sides `b` on its rows (host arrays).
function unitPoint(fan::Fan{T}, unit::Unit{TM, TG}, d::AbstractVector,
                   b::AbstractMatrix)::UnitPoint where {T, TM, TG}
    n, m, k = length(unit.rows), length(unit.touching), size(b, 2)
    like(dims...) = similar(unit.R, T, dims...)
    likeG(dims...) = similar(unit.Rg, fan.gram, dims...)
    # (Where the unit's own arrays are, which need not be the fan's `to`.)
    here(x) = copyto!(similar(unit.R, eltype(x), size(x)...), x)
    du = here(d)
    # The sizes of the pieces that a stage takes, where they are not the
    # whole unit: full panels, and a shorter last one.
    rows_ = atATime(fan, unit)
    short = n % max(rows_, 1)
    sizes = !isStreamed(unit) && unit.R isa Array ? Int[] :
            0 < rows_ < n ? (short > 0 ? [rows_, short] : [rows_]) :
            isStreamed(unit) ? [n] : Int[]
    # (Two places a size where the next panel is copied ahead.)
    places = fan.ahead && isStreamed(unit) ? 2 : 1
    P = Dict{Int, Vector{TM}}(rows => [like(rows, m) for _ in 1:places]
                              for rows in sizes)
    Pg = fan.gram === T ? P :
         Dict{Int, Vector{TG}}(rows => [likeG(rows, m) for _ in 1:places]
                               for rows in sizes)
    return UnitPoint(du, similar(du), here(b), like(n, k), like(n, k),
                     like(n, k), like(n, k), like(n, k),
                     likeG(rows_ > 0 ? min(rows_, n) : n, m + k),
                     likeG(m, m + k), like(m, 2k), like(m, k), P, Pg)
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
    units = UnitPoint[unitPoint(fan, unit, d[unit.rows], b[unit.rows, :])
                      for unit in fan.units]
    return Point{T, RT}(size(b, 2), B === nothing, units, q, d, b)
end

# =============================================================================
# The stages on a unit
# =============================================================================

# f(R, rows) for each piece of a unit's rows, R being the columns on them
# where the worker is: all of them, or runs of `panel` rows; and for columns
# that the host holds, its panels, each copied into its place first and
# counted. `narrow` takes the columns in the Gram matrix's type.
function eachPiece(f, fan::Fan, unit::Unit, at::UnitPoint,
                   narrow::Bool)::Nothing
    n = length(unit.rows)
    places = narrow ? at.Pg : at.P
    if isStreamed(unit)
        held = narrow ? unit.heldg : unit.held
        fan.ahead && length(held) > 1 &&
            return piecesAhead(f, fan, unit, held, places)
        first_ = 1
        for host in held
            rows = first_:first_ + size(host, 1) - 1
            place = first(places[length(rows)])
            copyto!(place, host)
            unit.tally.streamed += sizeof(host)
            unit.tally.panels += 1
            f(place, rows)
            first_ = last(rows) + 1
        end
    else
        R = narrow ? unit.Rg : unit.R
        step = atATime(fan, unit) > 0 ? atATime(fan, unit) : n
        for first_ in 1:step:n
            rows = first_:min(first_ + step - 1, n)
            if length(rows) == n
                f(R, rows)
            elseif R isa Array
                f(view(R, rows, :), rows)
            else
                # (Into the place where a streamed panel lands: a device's
                # product of a run of rows inside a larger array need not
                # round as that of the same rows in an array of their own.
                # The host's does: the tests hold it to that.)
                place = first(places[length(rows)])
                place .= view(R, rows, :)
                f(place, rows)
            end
        end
    end
    return nothing
end

# The same for panels that the host holds, the next one copied by a task
# of its own while f works on the one before it. A place goes back to that
# task once the worker has finished with it.
function piecesAhead(f, fan::Fan, unit::Unit, held::Vector,
                     places::Dict)::Nothing
    free = Dict(rows => Channel{Any}(length(list))
                for (rows, list) in places)
    for (rows, list) in places, place in list
        put!(free[rows], place)
    end
    ready = Channel{Any}(1)
    sender = Threads.@spawn begin
        first_ = 1
        for host in held
            rows = first_:first_ + size(host, 1) - 1
            place = take!(free[length(rows)])
            copyto!(place, host)
            fan.synchronize()
            put!(ready, (place, rows, sizeof(host)))
            first_ = last(rows) + 1
        end
    end
    bind(ready, sender)
    try
        for (place, rows, bytes) in ready
            unit.tally.streamed += bytes
            unit.tally.panels += 1
            f(place, rows)
            fan.synchronize()
            put!(free[length(rows)], place)
        end
    finally
        close(ready)
        foreach(close, values(free))
    end
    return nothing
end

# x on the rows of a piece: x itself for all of a unit's rows.
onRows(x::AbstractVector, rows::UnitRange{Int}) =
    length(rows) == length(x) ? x : view(x, rows)
onRows(x::AbstractMatrix, rows::UnitRange{Int}) =
    length(rows) == size(x, 1) ? x : view(x, rows, :)

# Stage A. The unit's part of Rᴴ D⁻¹ [R b], into `at.out`, and the number
# of its rows with a negative diagonal: five operations for a unit taken
# whole and two transfers to the host (three with a negative row). In the
# Gram matrix's type where that is not the working one.
function gramStage!(fan::Fan{T}, unit::Unit, at::UnitPoint,
                    k::Int)::Tuple where {T}
    m = length(unit.touching)
    at.w .= inv.(at.d)
    negatives = count(<(0), at.d)
    unit.tally.calls += 2
    # What D holds along each column, Σ|r|²/|d|, is the Gram matrix's
    # diagonal where D is positive, and a sum of its own where it is not.
    along = Ref{Any}(nothing)
    eachPiece(fan, unit, at, true) do R, rows
        first_ = first(rows) == 1
        S = size(at.S, 1) == length(rows) ? at.S :
            view(at.S, 1:length(rows), :)
        w = onRows(at.w, rows)
        view(S, :, 1:m) .= R .* w
        view(S, :, m+1:m+k) .= onRows(at.b, rows) .* w
        multiply!(at.out, R', S, true, !first_)
        unit.tally.calls += 3
        if negatives > 0
            part = sum(abs2.(R) .* abs.(w); dims = 1)
            first_ ? (along[] = part) : (along[] .+= part)
        end
    end
    held = negatives == 0 ? nothing : vec(received!(unit, fan, along[]))
    return received!(unit, fan, at.out), negatives, held
end

# Stage B. The rows of the solution for the coefficients γ on the unit's
# columns, y = D⁻¹(b − Rγ), with t = Rγ kept; and with `refine` the
# residual r = b − D y − t and the products Rᴴy and RᴴD⁻¹r, side by side in
# `at.pair`. Each piece of the rows is taken once.
function rowsStage!(fan::Fan{T}, unit::Unit, at::UnitPoint, γ::Matrix{T},
                    refine::Bool)::Union{Nothing, Matrix{T}} where {T}
    sent!(unit, at.γ, γ)
    eachPiece(fan, unit, at, false) do R, rows
        t, y = onRows(at.t, rows), onRows(at.y, rows)
        multiply!(t, R, at.γ)
        y .= onRows(at.w, rows) .* (onRows(at.b, rows) .- t)
        unit.tally.calls += 2
        refine && residualProducts!(unit, at, R, rows)
    end
    refine || (fan.synchronize(); return nothing)
    return received!(unit, fan, at.pair)
end

# The residual of a piece's rows and its two products, added to those of
# the pieces before it, for the next round.
function residualProducts!(unit::Unit, at::UnitPoint, R::AbstractMatrix,
                           rows::UnitRange{Int})::Nothing
    k = size(at.y, 2)
    y, r, e = onRows(at.y, rows), onRows(at.r, rows), onRows(at.e, rows)
    r .= onRows(at.b, rows) .- onRows(at.d, rows) .* y .- onRows(at.t, rows)
    e .= onRows(at.w, rows) .* r
    multiply!(view(at.pair, :, 1:k), R', y, true, first(rows) > 1)
    multiply!(view(at.pair, :, k+1:2k), R', e, true, first(rows) > 1)
    unit.tally.calls += 4
    return nothing
end

# Stage C. The correction of y for the coefficients δγ, Δy = D⁻¹(r − Rδγ),
# with t following; the squared lengths of Δy and of y, column by column;
# and with `refine` the next round's residual and products.
function correctStage!(fan::Fan{T}, unit::Unit, at::UnitPoint, δγ::Matrix{T},
                       refine::Bool)::NamedTuple where {T}
    sent!(unit, at.γ, δγ)
    step, whole = Ref{Any}(nothing), Ref{Any}(nothing)
    eachPiece(fan, unit, at, false) do R, rows
        s, e, y = onRows(at.s, rows), onRows(at.e, rows), onRows(at.y, rows)
        t = onRows(at.t, rows)
        multiply!(s, R, at.γ)
        e .= onRows(at.w, rows) .* (onRows(at.r, rows) .- s)
        y .+= e
        t .+= s
        if first(rows) == 1
            step[], whole[] = sum(abs2, e; dims = 1), sum(abs2, y; dims = 1)
        else
            step[] .+= sum(abs2, e; dims = 1)
            whole[] .+= sum(abs2, y; dims = 1)
        end
        unit.tally.calls += 6
        refine && residualProducts!(unit, at, R, rows)
    end
    return (; step = vec(received!(unit, fan, step[])),
            whole = vec(received!(unit, fan, whole[])),
            products = refine ? received!(unit, fan, at.pair) : nothing)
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
solves them in tasks of their own. With `predict` a part also stops at a
step that, shrinking again as it did from the step before, would leave at
most 4ε (what a Gram matrix in a narrower type asks for: its rounds shrink
the error by a constant factor, and the last of them only confirms); the
uncertainty then has that prediction in the step's place.
"""
function solvePoint!(fan::Fan{T, TE, RT}, point::Point{T, RT};
                     κ::Real = KAPPA, wide::Symbol = :detect,
                     rounds::Int = 6, hostTasks::Bool = false,
                     predict::Bool = false)::NamedTuple where {T, TE, RT}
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
    earlier = fill(RT(Inf), length(parts))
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
            earlier[p] = moves[p]
            moves[p] = sqrt(maximum(step ./ max.(whole, floatmin(RT))))
            done[p] = round
            moves[p] <= 4 * eps(RT) && (live[p] = false)
            if predict && live[p] && isfinite(earlier[p]) &&
               moves[p] < earlier[p] &&
               moves[p]^2 / earlier[p] <= 4 * eps(RT)
                live[p], moves[p] = false, moves[p]^2 / earlier[p]
            end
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
