# The column factor inside the playground's dual solve: the sets of its
# experiments/dependentConstraints.jl (`own`, `joint`, `parts`) solved as
# shipped and with columnSolve.jl taking the slot solves it covers, the
# package's path running unchanged wherever it declines. From the
# repository's root, with the playground's experiments environment:
#
#     COLUMN_FACTOR_PLAYGROUND=<the playground's root> \
#         julia --project=ENV experimental/columnFactor/dualSolves.jl \
#         MODE OUT SET...
#
# MODE: `shipped` (the hooks note the quadratics and change nothing),
# `factor`, `guarded` (the factor where its rounds vouch for it, below),
# or `jitter` (the control below). SEEDS and WIDTHS (e.g.
# "(1e-5,)") narrow the sets as the script's SEEDS does. OUT: a TSV, one
# line a solve; beside it OUT.guard.tsv,
# one line a quadratic handed to a slot solve, and OUT.sample.jls, a sample
# of the quadratics in the guard's open range for exact errors
# (dualSolveErrors.jl).
#
# The hooks follow the playground's experiments (faceSources.jl's
# hookBlind!): the package's two slot solves, `solve!(L, slot)` and
# `solve!(Z, L, slot, G)`, are defined again from their own text under
# other names, and in their places ones that call them and then, with the
# factor on and a direct method, solve the slot's quadratic as given by the
# factor: x and the wall's fields Ŷ = A⁻¹Ŵ into the slot, Z = A⁻¹G into the
# caller's Z. The package's setup, counts, status and checks stay as the
# package made them; its certificates then read the factor's x.
const PLAYGROUND = get(ENV, "COLUMN_FACTOR_PLAYGROUND", "")
isempty(PLAYGROUND) && error("set COLUMN_FACTOR_PLAYGROUND")
# (dualSolveProfile.jl includes dependentConstraints.jl, and has the clocks'
# cases.)
include(joinpath(PLAYGROUND, "experiments", "dualSolveProfile.jl"))
include(joinpath(@__DIR__, "columnSolve.jl"))
using .ColumnSolve: ColumnSolve
using Serialization
# One BLAS thread (the script sets four): the programs have 12 coordinates,
# and several processes share the efficiency cores.
BLAS.set_num_threads(parse(Int, get(ENV, "BLAS_THREADS", "1")))

const FACTOR = Ref(false)
# MODE `guarded`: the factor declines a solve where its rounds' own
# estimate of x's error (the last correction, relative to ‖x‖) is above
# VOUCH, and the package's solution stands; where the slot's own x
# declines, its fields and columns are the package's too. VOUCH = 4ε: the
# most the dual solve's own x was off on the open range's samples (3.7 ε,
# dualSolveErrors.jl), against 4.5e4 ε at the one bad answer seen, where
# every round was refused. (A correction at most u/2 of x, the rounds'
# stop, is too strict: in a first try it declined over half the column
# solves, whose last corrections sit at the rounding of x.)
const GUARDED = Ref(false)
const VOUCH = 4 * eps(Float64)
# The control (MODE `jitter`): the package's solutions moved by a relative
# η·N(0, 1) in each entry, η = 1e-14, the size of the factor's own changes
# (the smoke run's largest: 1.4e-14), to tell an effect of the factor's
# accuracy from that of any change at the level of rounding on the path.
const JITTER = Ref(false)
const JITTER_SIZE = 1e-14
const JITTER_RNG = Xoshiro(2026)
jitter!(v::AbstractArray)::Nothing =
    (v .*= 1 .+ JITTER_SIZE .* randn(JITTER_RNG, size(v)); nothing)
# Per solve: what the factor took and declined (by reason), the seconds in
# the package's slot solves and in the factor, the largest relative change
# the factor made to a solution, and the slot solves made with a span.
const NOTE = Dict{Symbol, Float64}()
note!(key::Symbol, by::Real = 1)::Nothing =
    (NOTE[key] = get(NOTE, key, 0.0) + by; nothing)
# The factor's preparation at the slot's last solve: (L, slot, solves) =>
# the factor, for the solves of the Hessian's and Newton's columns there.
const KEPT = Ref{Any}(nothing)
const GUARD = IOBuffer()
const SAMPLE = Any[]
const SAMPLE_EVERY = 1     # (every open one: they are rare)
const CHANGE_SAMPLE = 1e-12
const COLUMN_SAMPLES = Ref(0)
const SEEN = Ref(0)
const OPEN = Ref(0)

# The guard on the quadratic a slot solve is handed: the diagonal's spread
# d_min/d_max over the entries the factor would divide by, the smallest
# pivot ratio |dᵢ|/aᵢ (aᵢ the magnitude of what the columns couple at row
# i, on the package's basis), and the cancellation max|bᵢ/dᵢ|/‖x‖∞ at the
# package's solution. Regimes by the spread: `safe` at 1e-4 or above (the
# measured s = 4 programs: within the package's errors), `open` between
# √ε and 1e-4 (the s = 8 programs: up to 4860 ε, not declined), `declined`
# at √ε and below.
function noteGuard!(q::Quad.Quadratic, x::AbstractVector,
                    label::String)::Symbol
    d = Array(q.D.diag)
    dmax = maximum(abs, d)
    spread = minimum(abs, d) / dmax
    floor = sqrt(eps(Float64))
    regime = spread >= 1e-4 ? :safe : spread > floor ? :open : :declined
    b = q.b === nothing ? zero(d) : Array(q.b)
    xs = Array(x)
    lost = maximum(abs.(b ./ d)) / max(maximum(abs, xs), floatmin())
    a = zeros(length(d))
    for g in q.lowRank
        rows = Quad._supportRows(collect(1:q.n), q.layout, g.support)
        U = Array(g.U)
        a[rows] .+= vec(sum((abs.(U) * abs.(Array(g.C))) .* abs.(U); dims = 2))
    end
    pivot = minimum(abs.(d) ./ max.(a, floatmin()))
    println(GUARD, join([label, @sprintf("%.3g", spread),
                         @sprintf("%.3g", pivot), @sprintf("%.3g", lost),
                         regime], '\t'))
    note!(Symbol("guard_", regime))
    SEEN[] += 1
    regime === :open && (OPEN[] += 1) % SAMPLE_EVERY == 0 &&
        length(SAMPLE) < 60 &&
        push!(SAMPLE, (; label, q = deepcopy(q), x = copy(xs)))
    return regime
end

# The factor for the slot's quadratic as given, or the reason it declines.
function slotFactor(L, evalSlot::Integer, s, method, wall)::NamedTuple
    method isa Quad.DirectSolve || return (; declined = :method)
    Quad._slotProjector(L, s) === nothing || return (; declined = :equalities)
    q = s.quadratic
    eltype(q) <: Real || return (; declined = :complex)
    return ColumnSolve.columnFactorOf(q)
end

# The rounds' estimate of x's error, counted by size for slot and column
# solves: at most u/2 (they stopped), at most VOUCH, at most 1e-12, above.
function noteRemaining!(kind::Symbol, remaining::Float64)::Nothing
    bin = remaining <= eps(Float64) / 4 ? "half" :
          remaining <= VOUCH ? "vouch" : remaining <= 1e-12 ? "e12" : "above"
    note!(Symbol(kind, "_remaining_", bin))
    return nothing
end

const CURRENT = Ref("")
const ERRORS = Ref(0)
# An error of the factor's (it then declines): the first few shown.
function noteError(err)::Nothing
    ERRORS[] += 1
    note!(:errors)
    ERRORS[] <= 3 && @warn "the factor failed" CURRENT[] err
    return nothing
end

function afterSlotSolve!(L, evalSlot::Integer, method, wall, results,
                         seconds::Float64)::Nothing
    note!(:package_s, seconds)
    note!(:slot_solves)
    s = Quad._evalSlot(L, evalSlot)
    wall === nothing || note!(:with_span)
    q = s.quadratic
    method isa Quad.DirectSolve && q.D !== nothing && q.lowRank !== nothing &&
        noteGuard!(q, s.x, CURRENT[])
    if JITTER[] && method isa Quad.DirectSolve
        jitter!(s.x)
        stationary, fields = results
        stationary.x === s.x || stationary.x isa AbstractVector &&
            length(stationary.x) == length(s.x) && copyto!(stationary.x, s.x)
        fields === nothing || jitter!(view(s.Ŷ, :, 1:length(L.μ)))
        note!(:taken)
        return nothing
    end
    FACTOR[] || return nothing
    t = time()
    fac = try
        slotFactor(L, evalSlot, s, method, wall)
    catch err
        noteError(err)
        (; declined = :error)
    end
    if fac.declined !== nothing
        note!(Symbol("declined_", fac.declined))
        note!(:factor_s, time() - t)
        return nothing
    end
    x, path, _, rounds, remaining = try
        ColumnSolve.columnSolveWith(fac, q)
    catch err
        noteError(err)
        nothing, :error, 0, 0, Inf
    end
    if x === nothing || !all(isfinite, x)
        note!(:declined_singular)
        note!(:factor_s, time() - t)
        return nothing
    end
    noteRemaining!(:slot, remaining)
    if GUARDED[] && !(remaining <= VOUCH)
        COLUMN_SAMPLES[] < 30 && length(SAMPLE) < 60 &&
            (COLUMN_SAMPLES[] += 1;
             push!(SAMPLE, (; label = "$(CURRENT[]) declined estimate " *
                                      "$remaining", q = deepcopy(q),
                            x = copy(Array(s.x)))))
        note!(:declined_unsettled)
        KEPT[] = (; L, evalSlot, solves = s.solves,
                  fac = (; declined = :unsettled))
        note!(:factor_s, time() - t)
        return nothing
    end
    change = norm(x .- s.x) / max(norm(s.x), floatmin())
    NOTE[:change] = max(get(NOTE, :change, 0.0), change)
    # The quadratics where the factor moved x by more than 1e-12 (the
    # largest changes seen; the median is 5e-15), with the package's x, for
    # exact errors of both (dualSolveErrors.jl).
    change > CHANGE_SAMPLE && length(SAMPLE) < 60 &&
        push!(SAMPLE, (; label = "$(CURRENT[]) change $change",
                       q = deepcopy(q), x = copy(Array(s.x))))
    copyto!(s.x, x)
    stationary, fields = results
    stationary.x === s.x || stationary.x isa AbstractVector &&
        length(stationary.x) == length(x) && copyto!(stationary.x, x)
    if fields !== nothing
        K = length(L.μ)
        for k in 1:K
            y, _, _, _, left = try
                ColumnSolve.columnSolveWith(fac, q, view(L.Ŵ, :, k))
            catch err
                noteError(err)
                nothing, :error, 0, 0, Inf
            end
            noteRemaining!(:column, left)
            GUARDED[] && !(left <= VOUCH) &&
                (note!(:columns_unsettled); continue)
            (y === nothing || !all(isfinite, y)) ||
                copyto!(view(s.Ŷ, :, k), y)
        end
    end
    KEPT[] = (; L, evalSlot, solves = s.solves, fac)
    note!(:taken)
    note!(:rounds, rounds)
    note!(Symbol("path_", path))
    note!(:factor_s, time() - t)
    return nothing
end

function afterColumnsSolve!(Z, L, evalSlot::Integer, G, method, wall,
                            seconds::Float64)::Nothing
    note!(:package_s, seconds)
    note!(:column_solves)
    if JITTER[] && method isa Quad.DirectSolve
        jitter!(Z)
        note!(:columns_taken)
        return nothing
    end
    FACTOR[] || return nothing
    t = time()
    s = Quad._evalSlot(L, evalSlot)
    kept = KEPT[]
    fac = try
        kept !== nothing && kept.L === L && kept.evalSlot == evalSlot &&
            kept.solves == s.solves ? kept.fac :
            slotFactor(L, evalSlot, s, method, wall)
    catch err
        noteError(err)
        (; declined = :error)
    end
    if fac.declined !== nothing
        note!(Symbol("columns_declined_", fac.declined))
        note!(:factor_s, time() - t)
        return nothing
    end
    q = s.quadratic
    for j in axes(G, 2)
        z, _, _, _, left = try
            ColumnSolve.columnSolveWith(fac, q, view(G, :, j))
        catch err
            noteError(err)
            nothing, :error, 0, 0, Inf
        end
        noteRemaining!(:column, left)
        # (the column solves whose rounds' estimate is above 1e-12, with
        # the package's solution, for exact errors of both)
        left > CHANGE_SAMPLE && COLUMN_SAMPLES[] < 30 &&
            length(SAMPLE) < 60 &&
            (COLUMN_SAMPLES[] += 1;
             push!(SAMPLE, (; label = "$(CURRENT[]) column $j estimate " *
                                      "$left", q = deepcopy(q),
                            x = copy(Array(view(Z, :, j))),
                            w = copy(Array(view(G, :, j))))))
        GUARDED[] && !(left <= VOUCH) &&
            (note!(:columns_unsettled); continue)
        (z === nothing || !all(isfinite, z)) && continue
        copyto!(view(Z, :, j), z)
    end
    note!(:columns_taken)
    note!(:factor_s, time() - t)
    return nothing
end

# The package's text of a function, from the line `head` to its `end`.
function packageText(file::String, head::String)::String
    source = read(joinpath(pkgdir(Quad), "src", file), String)
    count(head, source) == 1 || error("not as it was: ", head)
    start = first(findfirst(head, source))
    return source[start:last(findnext("\nend\n", source, start))]
end

function hookSlotSolves!()::Nothing
    text = packageText("qcqp/slots.jl",
                       "function solve!(L::Lagrangian, evalSlot::Integer;")
    Core.eval(Quad, Meta.parse(replace(text,
        "function solve!(L::Lagrangian, evalSlot::Integer;" =>
        "function _slotSolveAsShipped!(L::Lagrangian, evalSlot::Integer;")))
    text = packageText("qcqp/slots.jl",
                       "function solve!(Z::AbstractMatrix, L::Lagrangian{T}," *
                       " evalSlot::Integer,")
    Core.eval(Quad, Meta.parse(replace(text,
        "function solve!(Z::AbstractMatrix, L::Lagrangian{T}," =>
        "function _columnsSolveAsShipped!(Z::AbstractMatrix, " *
        "L::Lagrangian{T},")))
    Core.eval(Quad, quote
        function solve!(L::Lagrangian, evalSlot::Integer;
                        workspace::Integer = 1,
                        method::SolveMethod = L.solveMethod,
                        deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                        wall::Union{Nothing, AbstractVecOrMat} = nothing,
                        setup::Union{Nothing, SolveSetup} = nothing
                        )::Tuple{SolveResult, Union{Nothing, SolveResult}}
            t = time()
            results = _slotSolveAsShipped!(L, evalSlot; workspace, method,
                                           deflation, wall, setup)
            Main.afterSlotSolve!(L, evalSlot, method, wall, results,
                                 time() - t)
            return results
        end
        function solve!(Z::AbstractMatrix, L::Lagrangian{T},
                        evalSlot::Integer, G::AbstractMatrix;
                        workspace::Integer = 1,
                        method::SolveMethod = L.solveMethod,
                        deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                        setup::Union{Nothing, SolveSetup} = nothing,
                        wall::Union{Nothing, AbstractVecOrMat} =
                            _setupSpan(setup))::SolveResult where {T}
            t = time()
            result = _columnsSolveAsShipped!(Z, L, evalSlot, G; workspace,
                                             method, deflation, setup, wall)
            Main.afterColumnsSolve!(Z, L, evalSlot, G, method, wall,
                                    time() - t)
            return result
        end
    end)
    return nothing
end

const KEYS = (:slot_solves, :with_span, :taken, :declined_smallDiagonal,
              :declined_unsupported, :declined_equalities,
              :declined_couplings, :declined_rules, :declined_singular,
              :column_solves, :columns_taken, :rounds, :path_refined,
              :path_gmres, :path_wide, :guard_safe, :guard_open,
              :guard_declined, :errors, :change, :package_s, :factor_s,
              :declined_unsettled, :columns_declined_unsettled,
              :columns_unsettled, :slot_remaining_half, :slot_remaining_vouch,
              :slot_remaining_e12, :slot_remaining_above,
              :column_remaining_half, :column_remaining_vouch,
              :column_remaining_e12, :column_remaining_above)

# The runs of a set: (name, start, a function making the state). `clocks`:
# dualSolveProfile.jl's first six cases (sum21, sum81, cut32, knap12,
# lifted3, lifted5), each from its first start at the solver's defaults.
function setRuns(set::String)::Vector{Tuple}
    set == "clocks" &&
        return [(case.name, 1, () -> case.start(case.options))
                for case in profileCases()[1:6]]
    widths = eval(Meta.parse(get(ENV, "WIDTHS", "dependentWidths")))
    runs = Tuple[]
    for p in dependentPrograms(set), index in 1:2
        w = parse(Float64, match(r"w([0-9.e-]+)$", p.name)[1])
        any(≈(w), widths) && push!(runs, (p.name, index,
                                         () -> dependentStart(p, index)))
    end
    return runs
end

function dualSolves(io::IO, set::String)::Nothing
    for (name, index, start) in setRuns(set)
        empty!(NOTE)
        CURRENT[] = "$name/$index"
        state = start()
        seconds = @elapsed out = quietly() do
            DualSolve.solveDual!(state; maxOuter = 300)
        end
        work = DualSolve.workDone(state.ledger)
        rows = state.ledger.rows
        margin = count(r -> r.purpose === :margin, rows)
        counts = count(r -> r.kind === :check && r.purpose === :margin &&
                            r.method === :count, rows)
        refines = count(r -> r.kind === :solve && r.purpose === :refine,
                        rows)
        gap = out.locked === nothing ? NaN :
              (state.best - out.locked.primal) /
              (dependentPolicy.gap * DualSolve.dualScale(state))
        println(io, join(Any[set, name, index, out.stop, out.feasibility,
                             out.outer, state.steps, state.trace[end].K,
                             work.checks, margin, counts, refines,
                             @sprintf("%.16e", Float64(state.best)),
                             @sprintf("%.3g", gap),
                             @sprintf("%.3g", out.residual),
                             @sprintf("%.2f", seconds),
                             (string(get(NOTE, k, 0.0)) for k in KEYS)...],
                         '\t'))
        flush(io)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode, path = ARGS[1], ARGS[2]
    mode in ("shipped", "factor", "guarded", "jitter") ||
        error("MODE: shipped, factor, guarded or jitter")
    hookSlotSolves!()
    FACTOR[] = mode in ("factor", "guarded")
    GUARDED[] = mode == "guarded"
    JITTER[] = mode == "jitter"
    open(path, "w") do io
        println(io, join(["set", "program", "start", "stop", "moment",
                          "outer", "steps", "K", "checks", "margin",
                          "counts", "refines", "best", "gap", "residual",
                          "seconds", string.(KEYS)...], '\t'))
        for set in ARGS[3:end]
            Base.invokelatest(dualSolves, io, set)
        end
    end
    write(path * ".guard.tsv", take!(GUARD))
    serialize(path * ".sample.jls", SAMPLE)
end
