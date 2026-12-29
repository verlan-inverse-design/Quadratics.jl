# The direct methods' passes over the rows in runs (developer notes §6, "The
# passes over the rows in runs"): where the rows are long they are cut into
# runs of a fixed length, a pass computes what it needs of a run while the
# run's rows are at hand, on Julia's threads where there are several, and
# the runs' sums are added in an order that the runs alone fix. What a pass
# returns then depends on the run length and on nothing else: not on how
# many threads take the runs, nor on which of them takes which.
#
# Four passes are taken so: the weighted Gram matrix of a bordered system
# (`_weightedGramInRuns`), the bound of its formation
# (`_absWeightedGramTimesInRuns`), a solve's two halves (`_solveInRuns!`),
# and the errors of its solutions (`_solveErrorsInRuns!`).

# The length of a run of rows: a setting of the module, read where a
# bordered system is formed (`_borderedSystem`). A structure with no stretch
# of more rows keeps the passes over whole arrays that it had, to the bit.
const _RUN_ROWS = Ref(4096)

# =============================================================================
# The runs
# =============================================================================

# The rows of a compressed structure in runs of `runRows` rows: every
# stretch of consecutive blocks that the same groups meet
# (`_groupStretches`), cut from its first row on, and the rows that no
# group meets. Nothing where no stretch has more rows than one run, for a
# structure on a device, whose reductions sum in short runs of their own,
# for a complex group on coordinates (src/mixed.jl) and for groups of
# another element type than the structure's: the passes then go by the
# whole arrays, as they did.
_rowRuns(compressed::_Compressed, runRows::Integer = _RUN_ROWS[]
         )::Union{Nothing, _RowRuns} =
    _rowRuns(compressed.layout, compressed.groups, length(compressed.d),
             eltype(compressed.prototype), runRows)

# The same for any factor groups of element type T on a layout of n rows: a
# compressed structure's, or a quadratic's own (`_solveErrorsInRuns!`).
function _rowRuns(layout::BlockLayout, groups, n::Integer, ::Type{T},
                  runRows::Integer)::Union{Nothing, _RowRuns} where {T}
    (isempty(groups) || n <= runRows) && return nothing
    any(group -> _isOnDevice(_storedColumns(group)) ||
                 _onCoordinates(layout, group) ||
                 eltype(_storedColumns(group)) !== T, groups) && return nothing
    stretches = _groupStretches(layout, groups)
    any(stretch -> length(stretch.rows) > runRows, stretches) ||
        return nothing
    bare, next = UnitRange{Int}[], 1
    for stretch in stretches
        first(stretch.rows) > next &&
            push!(bare, next:first(stretch.rows)-1)
        next = last(stretch.rows) + 1
    end
    next <= n && push!(bare, next:n)
    return _RowRuns(stretches, bare, runRows,
                    maximum(stretch -> last(last(stretch.columns)),
                            stretches))
end

# The stretches of the flat x's rows that the same groups meet, in the
# rows' order: the blocks that some group's support holds, consecutive ones
# joined where the same groups meet both and each of them stacks the second
# right after the first. A block that no group meets is in none. A
# stretch's columns are the groups' columns as they are stored
# (`_storedColumns`), side by side.
function _groupStretches(layout::BlockLayout, groups)::Vector{_RowStretch}
    starts = [first(_stackingStarts(layout.sizes, group.support))
              for group in groups]
    stretches = _RowStretch[]
    for k in _allBlocks(layout)
        rows = blockRange(layout, k)
        meeting = [g for g in eachindex(groups) if haskey(starts[g], k)]
        (isempty(meeting) || isempty(rows)) && continue
        stacked = [starts[g][k]+1:starts[g][k]+length(rows) for g in meeting]
        if !isempty(stretches)
            previous = stretches[end]
            if previous.groups == meeting &&
               last(previous.rows) + 1 == first(rows) &&
               all(last(a) + 1 == first(b)
                   for (a, b) in zip(previous.stacked, stacked))
                stretches[end] =
                    _RowStretch(first(previous.rows):last(rows), meeting,
                                [first(a):last(b)
                                 for (a, b) in zip(previous.stacked, stacked)],
                                previous.columns)
                continue
            end
        end
        widths = [size(_storedColumns(groups[g]), 2) for g in meeting]
        ends = cumsum(widths)
        push!(stretches,
              _RowStretch(rows, meeting, stacked,
                          [e-w+1:e for (e, w) in zip(ends, widths)]))
    end
    return stretches
end

# How many runs a stretch is cut into, and the rows of its run k within it.
_runCount(stretch::_RowStretch, runs::_RowRuns)::Int =
    cld(length(stretch.rows), runs.runRows)
_runPiece(stretch::_RowStretch, runs::_RowRuns, k::Integer)::UnitRange{Int} =
    (k-1)*runs.runRows+1:min(k * runs.runRows, length(stretch.rows))

# The columns that meet a stretch, side by side.
_width(stretch::_RowStretch)::Int = last(last(stretch.columns))

# =============================================================================
# The runs on Julia's threads, and their sums in a fixed order
# =============================================================================

# How many tasks take `count` runs: a power of two, one on one thread, at
# most the runs and at most twice the threads. Each task has storage of
# its own, its slot's (`_slotBuffers`).
_runSlots(count::Integer)::Int =
    (Threads.nthreads() == 1 || count < 2) ? 1 :
    min(nextpow(2, Threads.nthreads()), prevpow(2, count))

# Σₖ part(k, slot) over the runs k of `range`, the arrays of type A that
# `part` returns added in pairs, in place: the sum over the first half of
# the runs and the sum over the rest, each made the same way. The pairs are
# the range's own, so the sum has the same bits however many tasks take it:
# with `slots` > 1 (a power of two, at most the runs) the two halves go to
# two tasks, down to one slot each, and a task's runs all get its slot.
function _sumOfRuns(part, ::Type{A}, range::UnitRange{Int}, slot::Integer = 1,
                    slots::Integer = 1)::A where {A}
    length(range) == 1 && return part(first(range), slot)
    middle = first(range) + (length(range) - 1) ÷ 2
    if slots > 1
        half = slots ÷ 2
        task = Threads.@spawn _sumOfRuns(part, A, first(range):middle, slot,
                                         half)
        rest = _sumOfRuns(part, A, middle+1:last(range), slot + half, half)
        sum = _fetched(task)::A
    else
        sum = _sumOfRuns(part, A, first(range):middle, slot, 1)
        rest = _sumOfRuns(part, A, middle+1:last(range), slot, 1)
    end
    sum .+= rest
    return sum
end

# work(k, slot) for every run k of `range`, the runs of a slot one after
# another, the slots in tasks as `_sumOfRuns` has them.
function _eachRun(work, range::UnitRange{Int}, slot::Integer = 1,
                  slots::Integer = 1)::Nothing
    if slots > 1 && length(range) > 1
        middle = first(range) + (length(range) - 1) ÷ 2
        half = slots ÷ 2
        task = Threads.@spawn _eachRun(work, first(range):middle, slot, half)
        _eachRun(work, middle+1:last(range), slot + half, half)
        _fetched(task)
    else
        foreach(k -> work(k, slot), range)
    end
    return nothing
end

# What a task returns; its exception is rethrown as itself, so that a
# caller's catch sees it as it would without tasks.
function _fetched(task::Task)::Any
    try
        return fetch(task)
    catch err
        throw(err isa TaskFailedException ? err.task.exception : err)
    end
end

# The workspace's storage for a run's rows, one array a slot: `rows` by
# `columns` of the element type T, like `like`. Taken before the tasks
# start: a workspace is not for concurrent use.
function _slotBuffers(workspace::Workspace, role::Symbol, like, ::Type{T},
                      slots::Integer, rows::Integer,
                      columns::Integer)::Vector where {T}
    return [_scratch(workspace, (role, slot), like, T, rows, columns)
            for slot in 1:slots]
end

# =============================================================================
# The weighted Gram matrix, and its magnitudes
# =============================================================================

# U₊ᴴ diag(w) U₊ over the stacked groups, on the host (p × p), as
# `_weightedGram` returns it, taken run by run: `weigh!(buffer, group,
# stacked, rows)` writes the weighted rows w .* U_g of a run into `buffer`,
# from the group's rows `stacked` and the flat x's `rows`, and the run's
# product with the groups' columns is taken while they are at hand
# (`_weightedGramOfRun`). The weighted rows of a group are never held
# whole: a run's are in the workspace, of a run's length.
function _weightedGramInRuns(weigh!, compressed::_Compressed, runs::_RowRuns,
                             workspace::Workspace)::Matrix
    (; groups, Λhost) = compressed
    T = eltype(compressed.prototype)
    # Over the columns as they are stored, and then onto the factors: the
    # same matrix where every group's factors are formed.
    stored = _storedRanges(groups)
    G = zeros(T, _storedCount(groups), _storedCount(groups))
    for stretch in runs.stretches
        count = _runCount(stretch, runs)
        slots = _runSlots(count)
        buffers = _slotBuffers(workspace, :weightedRun,
                               _storedColumns(first(groups)), T, slots,
                               runs.runRows, runs.widest)
        total = _sumOfRuns(Matrix{T}, 1:count, 1, slots) do k, slot
            _weightedGramOfRun(weigh!, groups, stretch,
                               _runPiece(stretch, runs, k), buffers[slot])
        end
        for (a, g) in enumerate(stretch.groups),
            (b, h) in enumerate(stretch.groups)

            view(G, stored[g], stored[h]) .+=
                view(total, stretch.columns[a], stretch.columns[b])
        end
    end
    return _ontoFactors(groups, G, length(Λhost); both = true)
end

# A run's part of the weighted Gram matrix, over the columns that meet its
# stretch, side by side: the rows `piece` of the stretch, weighted into
# `buffer`, and for each group one product of its own rows with the
# weighted rows of itself and of the groups after it, mirrored for the
# groups before.
function _weightedGramOfRun(weigh!, groups, stretch::_RowStretch,
                            piece::UnitRange{Int},
                            buffer::Matrix{T})::Matrix{T} where {T}
    rows = stretch.rows[piece]
    P = _width(stretch)
    weighted = view(buffer, 1:length(piece), 1:P)
    for (a, g) in enumerate(stretch.groups)
        weigh!(view(weighted, :, stretch.columns[a]), groups[g],
               stretch.stacked[a][piece], rows)
    end
    part = Matrix{T}(undef, P, P)
    for (a, g) in enumerate(stretch.groups)
        own = stretch.columns[a]
        block = multiply(view(_storedColumns(groups[g]),
                              stretch.stacked[a][piece], :)',
                         view(weighted, :, first(own):P))
        part[own, first(own):P] .= block
        after = last(own)+1:P
        part[after, own] .= view(block, :, after .- (first(own) - 1))'
    end
    return part
end

# Σᵢ |wᵢ||U₊ᵢₖ|² over the rows for the columns k of group g: the magnitudes
# of the terms of its diagonal entries of the weighted Gram matrix
# (`_coreMagnitudes`), run by run, with `weigh!` as `_weightedGramInRuns`
# takes it. For a group on its stored columns, from the sums aⱼ of its stored
# columns, the bound (Σⱼ |Lⱼₖ|√aⱼ)² of the terms that the congruence adds
# for the factor k (`_factorTerms`).
function _weightedSumsInRuns(weigh!, compressed::_Compressed, runs::_RowRuns,
                             workspace::Workspace, g::Integer)::Vector
    group = compressed.groups[g]
    U = _storedColumns(group)
    T = eltype(compressed.prototype)
    buffer = only(_slotBuffers(workspace, :weightedRun, U, T, 1,
                               runs.runRows, runs.widest))
    sums = zeros(real(T), size(U, 2))
    for stretch in runs.stretches
        a = findfirst(==(g), stretch.groups)
        a === nothing && continue
        for k in 1:_runCount(stretch, runs)
            piece = _runPiece(stretch, runs, k)
            weighted = view(buffer, 1:length(piece), 1:size(U, 2))
            weigh!(weighted, group, stretch.stacked[a][piece],
                   stretch.rows[piece])
            sums .+= vec(sum(abs.(weighted) .*
                             abs.(view(U, stretch.stacked[a][piece], :));
                             dims = 1))
        end
    end
    return _factorTerms(group, sums)
end

# =============================================================================
# The bound of the formation
# =============================================================================

# |U_rest|ᴴ diag(w)|U_rest| z as `_absWeightedGramTimes` returns it
# (src/solve/formation.jl), for a formation taken in runs: a run's |U|, its
# product with z, the weights and the product back, while its rows are at
# hand, and no |U| held whole.
function _absWeightedGramTimesInRuns(formation::_Formation,
                                     z::AbstractMatrix)::Matrix
    (; compressed, σ, small, runs, workspace) = formation
    (; d, groups) = compressed
    RealT = eltype(d)
    # Over the columns as they are stored, between |L|z and |L|ᴴ of the
    # result where a group is on its stored columns (`_ontoColumns`,
    # `_ontoFactorsAbs`).
    stored = _storedRanges(groups)
    zHost = _ontoColumns(groups, Matrix{RealT}(z); magnitudes = true)
    out = zeros(RealT, size(zHost))
    weights(rows)::AbstractVector =
        ifelse.(.!view(small, rows) .& isfinite.(view(d, rows)),
                inv.(abs.(view(d, rows) .- σ)), zero(RealT))
    for stretch in runs.stretches
        count = _runCount(stretch, runs)
        slots = _runSlots(count)
        magnitudes = _slotBuffers(workspace, :magnitudesRun, d, RealT, slots,
                                  runs.runRows, runs.widest)
        products = _slotBuffers(workspace, :productsRun, d, RealT, slots,
                                runs.runRows, size(z, 2))
        P = _width(stretch)
        zStretch = zeros(RealT, P, size(z, 2))
        for (a, g) in enumerate(stretch.groups)
            zStretch[stretch.columns[a], :] .= view(zHost, stored[g], :)
        end
        total = _sumOfRuns(Matrix{RealT}, 1:count, 1, slots) do k, slot
            piece = _runPiece(stretch, runs, k)
            A = view(magnitudes[slot], 1:length(piece), 1:P)
            for (a, g) in enumerate(stretch.groups)
                view(A, :, stretch.columns[a]) .=
                    abs.(view(_storedColumns(groups[g]),
                              stretch.stacked[a][piece], :))
            end
            y = view(products[slot], 1:length(piece), :)
            multiply!(y, A, zStretch)
            y .*= weights(stretch.rows[piece])
            Matrix{RealT}(multiply(A', y))
        end
        for (a, g) in enumerate(stretch.groups)
            view(out, stored[g], :) .+= view(total, stretch.columns[a], :)
        end
    end
    _hasStored(compressed) || return out
    onFactors = zeros(RealT, size(z))
    for (g, group) in enumerate(groups)
        onFactors[group.columns, :] .= _ontoFactorsAbs(group,
                                                       out[stored[g], :])
    end
    return onFactors
end

# =============================================================================
# A solve's two halves
# =============================================================================

# `_borderedSolve!` for a bordered system whose rows are taken in runs. The
# first half is one pass, which holds no array of the rows: a run's
# (D − σ)⁻¹rhs is measured by its columns while it is at hand
# (`_smallRightHandSideInRuns!`). The second is one more, and it takes the
# columns' forces off the right-hand side before the diagonal divides,
#
#     X = (D − σ)⁻¹(rhs − U₊η)   on S̄,
#
# so that where rhs lies along stiff columns what is left of the two terms
# is not lost to their rounding. With `again`, as there: the first
# solution's forces taken off the right-hand side, W = rhs − U₊η, in the
# workspace (`:lessForces`), in the pass that measures W, and the small
# system solved for what is left of them.
function _solveInRuns!(X::AbstractMatrix, compressed::_Compressed,
                       system::_BorderedSystem, runs::_RowRuns,
                       rhs::AbstractMatrix, offsets::Bool,
                       workspace::Workspace; again::Bool = false
                       )::AbstractMatrix
    m, p = length(system.S), length(compressed.Λhost)
    smallRhs = _smallRightHandSideInRuns!(nothing, compressed, system, runs,
                                          rhs, nothing, offsets, workspace)
    solution = isempty(smallRhs) ? smallRhs : _smallSolve(system, smallRhs)
    if again && p > 0
        forces = solution[m+1:m+p, :]
        W = _scratch(workspace, :lessForces, X, eltype(X), size(X)...)
        smallRhs = _smallRightHandSideInRuns!(
            W, compressed, system, runs, rhs, forces,
            .-forces ./ compressed.Λhost, workspace)
        solution = _smallSolve(system, smallRhs)
        rhs = W
    end
    return _fromSmallSolutionInRuns!(X, compressed, system, runs, rhs,
                                     solution, workspace)
end

# The right-hand side of the small system on [x_S; η], on the host, as
# `_smallRightHandSide` returns it, from one pass over the runs: rhs on S,
# and on the core's rows −U₊ᴴ(D − σ)⁻¹rhs off S, less the groups' offsets
# (`offsets` true) or given ones. With `forces` (p rows, on the host) the
# right-hand side is W = rhs − U₊·forces, written into `W` in the same
# pass.
function _smallRightHandSideInRuns!(W::Union{Nothing, AbstractMatrix},
                                    compressed::_Compressed,
                                    system::_BorderedSystem, runs::_RowRuns,
                                    rhs::AbstractMatrix,
                                    forces::Union{Nothing, Matrix},
                                    offsets::Union{Bool, AbstractMatrix},
                                    workspace::Workspace)::Matrix
    (; inverseDiagonal, S) = system
    (; groups, Λhost) = compressed
    m, p, columns = length(S), length(Λhost), size(rhs, 2)
    T = eltype(compressed.prototype)
    TR = forces === nothing ? eltype(rhs) :
         promote_type(eltype(rhs), T, eltype(forces))
    smallRhs = zeros(promote_type(TR, eltype(system.B)), m + p, columns)
    m + p == 0 && return smallRhs
    if W !== nothing
        for rows in runs.bare
            view(W, rows, :) .= view(rhs, rows, :)
        end
    end
    TM = promote_type(TR, T)
    # The measurements over the columns as they are stored, brought onto
    # the factors after the pass: the core's rows themselves where no group
    # is on its stored columns.
    stored = _storedRanges(groups)
    onStored = _hasStored(compressed)
    core = onStored ? zeros(TM, _storedCount(groups), columns) :
                      view(smallRhs, m+1:m+p, :)
    for stretch in runs.stretches
        count = _runCount(stretch, runs)
        slots = _runSlots(count)
        weighted = _slotBuffers(workspace, :solutionRun, rhs, TR, slots,
                                runs.runRows, columns)
        stretchForces = forces === nothing ? nothing :
                        _stretchRows(forces, groups, stretch)
        total = _sumOfRuns(Matrix{TM}, 1:count, 1, slots) do k, slot
            piece = _runPiece(stretch, runs, k)
            rows = stretch.rows[piece]
            x = view(weighted[slot], 1:length(piece), :)
            if forces === nothing
                x .= view(inverseDiagonal, rows) .* view(rhs, rows, :)
            else
                w = view(W, rows, :)
                _factorTimesRun!(x, groups, stretch, piece, stretchForces)
                w .= view(rhs, rows, :) .- x
                x .= view(inverseDiagonal, rows) .* w
            end
            _measuredRun(TM, groups, stretch, piece, x)
        end
        for (a, g) in enumerate(stretch.groups)
            view(core, stored[g], :) .+= view(total, stretch.columns[a], :)
        end
    end
    if onStored
        measured = core
        core = view(smallRhs, m+1:m+p, :)
        for (g, group) in enumerate(groups)
            view(core, group.columns, :) .= _ontoFactors(
                group, measured[stored[g], :])
        end
    end
    if offsets === true
        for group in groups
            view(core, group.columns, :) .+= group.β
        end
    elseif offsets isa AbstractMatrix
        core .+= offsets
    end
    core .= .-core
    m > 0 && (smallRhs[1:m, :] .= (W === nothing ? rhs : W)[S, :])
    return smallRhs
end

# X = (D − σ)⁻¹(rhs − U₊η) off S and x_S on S, from the small system's
# solution [x_S; η] (`_fromSmallSolution!`), in one pass over the runs.
function _fromSmallSolutionInRuns!(X::AbstractMatrix,
                                   compressed::_Compressed,
                                   system::_BorderedSystem, runs::_RowRuns,
                                   rhs::AbstractMatrix, solution::Matrix,
                                   workspace::Workspace)::AbstractMatrix
    (; inverseDiagonal, S) = system
    (; groups, Λhost) = compressed
    m, p = length(S), length(Λhost)
    for rows in runs.bare
        view(X, rows, :) .= view(inverseDiagonal, rows) .* view(rhs, rows, :)
    end
    forces = solution[m+1:m+p, :]
    TF = promote_type(eltype(compressed.prototype), eltype(forces))
    for stretch in runs.stretches
        count = _runCount(stretch, runs)
        slots = _runSlots(count)
        products = _slotBuffers(workspace, :forcesRun, X, TF, slots,
                                runs.runRows, size(X, 2))
        stretchForces = _stretchRows(forces, groups, stretch)
        _eachRun(1:count, 1, slots) do k, slot
            piece = _runPiece(stretch, runs, k)
            rows = stretch.rows[piece]
            t = view(products[slot], 1:length(piece), :)
            _factorTimesRun!(t, groups, stretch, piece, stretchForces)
            view(X, rows, :) .= view(inverseDiagonal, rows) .*
                                (view(rhs, rows, :) .- t)
        end
    end
    m > 0 && (view(X, S, :) .+= solution[1:m, :])
    return X
end

# The rows of a host matrix over the stacked core (p rows) that belong to
# the groups meeting a stretch, each group's as a matrix of its own over
# its columns as they are stored: L_g times its rows for a group that is on
# its stored columns (`_ontoColumns`).
_stretchRows(coefficients::Matrix, groups, stretch::_RowStretch)::Vector =
    [_ontoColumns(groups[g], coefficients[groups[g].columns, :])
     for g in stretch.groups]

# Σ_g U_g·coefficients_g on a run's rows, into `out` (a run's rows by the
# coefficients' columns): the groups that meet the stretch, each with its
# rows `piece` of it, U_g its columns as they are stored and the
# coefficients over those (`_stretchRows`).
function _factorTimesRun!(out::AbstractMatrix, groups, stretch::_RowStretch,
                          piece::UnitRange{Int},
                          coefficients::Vector)::AbstractMatrix
    for (a, g) in enumerate(stretch.groups)
        U = view(_storedColumns(groups[g]), stretch.stacked[a][piece], :)
        a == 1 ? multiply!(out, U, coefficients[a]) :
                 multiply!(out, U, coefficients[a], true, true)
    end
    return out
end

# U_gᴴx for the groups that meet a stretch, on a run's rows, U_g their
# columns as they are stored: their measurements one below another in the
# stretch's order of columns.
function _measuredRun(::Type{TM}, groups, stretch::_RowStretch,
                      piece::UnitRange{Int},
                      x::AbstractMatrix)::Matrix{TM} where {TM}
    measured = Matrix{TM}(undef, _width(stretch), size(x, 2))
    for (a, g) in enumerate(stretch.groups)
        measured[stretch.columns[a], :] .=
            multiply(view(_storedColumns(groups[g]),
                          stretch.stacked[a][piece], :)', x)
    end
    return measured
end

# =============================================================================
# The errors of solutions
# =============================================================================

# The runs in which the errors of q's solutions X are taken
# (`_solveErrorsInRuns!`), or nothing: for a quadratic of a diagonal and
# factor groups alone, on the host, with a stretch of its groups longer
# than a run, and solutions of its own precision (the errors of a solution
# in the extended type go by the kernel of that type's products).
function _errorRuns(q::Quadratic{T},
                    X::AbstractMatrix)::Union{Nothing, _RowRuns} where {T}
    (q.lowRank === nothing || q.rules !== nothing ||
     q.couplings !== nothing || q.offsets !== nothing || _isOnDevice(X) ||
     real(eltype(X)) !== real(T)) && return nothing
    return _rowRuns(q.layout, q.lowRank, q.n, T, _RUN_ROWS[])
end

# The errors E = rhs − A·X as `_solveErrors!` forms them
# (src/solve/certificates.jl), in two passes over the runs: the groups'
# measurements ζ_g = U_gᴴX, and then, with the coefficients C_g(ζ_g + β_g)
# on the host (β for solve(q), `W` nothing),
#
#     E = rhs − D X − Σ_g U_g C_g(ζ_g + β_g)
#
# a run at a time, with no product of the rows held whole.
function _solveErrorsInRuns!(E::AbstractMatrix, q::Quadratic{T},
                             X::AbstractMatrix, W, runs::_RowRuns,
                             workspace::Workspace)::AbstractMatrix where {T}
    groups = q.lowRank
    TM = promote_type(T, eltype(X))
    measured = [zeros(TM, size(group.U, 2), size(X, 2)) for group in groups]
    for stretch in runs.stretches
        count = _runCount(stretch, runs)
        total = _sumOfRuns(Matrix{TM}, 1:count, 1, _runSlots(count)) do k, slot
            piece = _runPiece(stretch, runs, k)
            _measuredRun(TM, groups, stretch, piece,
                         view(X, stretch.rows[piece], :))
        end
        for (a, g) in enumerate(stretch.groups)
            measured[g] .+= view(total, stretch.columns[a], :)
        end
    end
    coefficients = map(groups, measured) do group, ζ
        W === nothing && (ζ .+= Array(group.β))
        Matrix{TM}(multiply(group.C, ζ))
    end
    # rhs − D X on a run's rows: b or the columns of W, and zero for none.
    function pointwise!(e, rows)::AbstractMatrix
        q.D === nothing ? fill!(e, 0) :
                          (e .= .-view(q.D.diag, rows) .* view(X, rows, :))
        W === nothing ? (q.b === nothing || (e .+= view(q.b, rows))) :
                        (e .+= view(W, rows, :))
        return e
    end
    foreach(rows -> pointwise!(view(E, rows, :), rows), runs.bare)
    for stretch in runs.stretches
        count = _runCount(stretch, runs)
        slots = _runSlots(count)
        products = _slotBuffers(workspace, :errorsRun, X, TM, slots,
                                runs.runRows, size(X, 2))
        stretchCoefficients = [coefficients[g] for g in stretch.groups]
        _eachRun(1:count, 1, slots) do k, slot
            piece = _runPiece(stretch, runs, k)
            rows = stretch.rows[piece]
            t = view(products[slot], 1:length(piece), :)
            _factorTimesRun!(t, groups, stretch, piece, stretchCoefficients)
            pointwise!(view(E, rows, :), rows) .-= t
        end
    end
    return E
end
