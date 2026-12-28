# The border of a block plan (developer notes §6, "The border"): the border
# groups at a call, the border's system once the chunks are eliminated, and
# the solves through the composition. Its count is in borderCount.jl and its
# checks in borderCheck.jl.

# =============================================================================
# The border
# =============================================================================
#
# With the border groups set aside, A − σ = A₀ − σ + Ũ_bΛ_bŨ_bᴴ, the border
# compressed as every group is (§6) and A₀ block diagonal over the chunks and
# the loose coordinates (developer notes §6, "The border"). The bordered
# matrix [A₀ − σ, Ũ_b; Ũ_bᴴ, −Λ_b⁻¹] has A − σ for one Schur complement and,
# eliminating the chunks first, the border's system for the other: over the
# loose coordinates of the small set S_L and the border's columns,
#
#     [ D_S_L − σ   Ũ_b,S_L                                              ]
#     [ Ũ_b,S_Lᴴ    −Λ_b⁻¹ − Ũ_b,S̄_Lᴴ(D_S̄_L − σ)⁻¹Ũ_b,S̄_L − Σ_c Ũ_b,cᴴX_c ],
#
# X_c = (A_c − σ)⁻¹Ũ_b,c from each chunk's solve with the border's rows on it,
# the loose S̄_L eliminated through the diagonal as the whole quadratic's
# bordered system does. By Haynsworth's additivity the count of A's
# eigenvalues below σ is the chunks' counts, #{i ∈ S̄_L: dᵢ < σ}, i₋ of the
# border's system, less i₊(Λ_b); a solve is the block substitution through
# it. Each chunk's elimination comes first and pivots only within the chunk,
# so a chunk nearly singular at σ in a direction the border reaches would put
# its rounding, amplified, into the border's system: where a column of X_c
# grows past 1/(smallDiagonal·d_max) times its column of Ũ_b,c, which the
# whole quadratic's small set never divides by, or a chunk is singular, the
# shift is the whole quadratic's (`_borderedShift` returns nothing).

# The border at this call: the border groups compressed in x, where they
# cross the chunks (whose factor bases are their own), with the whole
# quadratic's scales; for each chunk the compressed border groups that reach
# it, their columns in Λ_b and their rows on its coordinates (on the device;
# a proper chunk's quadratic of `quadratics` at this call takes them as
# complex coordinates, `_onChunkSide`); and the mask of the loose
# coordinates. The groups' blocks are walked once, each to its chunk, so
# that a group over every block costs its blocks and not the blocks for
# every chunk.
function _borderParts(q::Quadratic{T}, plan::BlockPlan, method,
                      scales::NamedTuple, quadratics)::_Border where {T}
    RealT = real(T)
    layout = q.layout
    groups = q.lowRank[plan.border]
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) : q.D.diag
    pairs = _groupPairs(layout, [group.support for group in groups])
    compressed = _compress(layout, d, groups, zero(RealT),
                           method.coreTolerance,
                           _zerosLike(first(groups).U, T, q.n, 0);
                           normA = scales.normA, dMax = scales.dMax,
                           bracket = false, pairs)
    chunkOf = zeros(Int, blockCount(layout))
    for (c, chunk) in enumerate(plan.chunks)
        chunkOf[chunk.blocks] .= c
    end
    # Each chunk's (group, block, the group's rows before the block), in
    # increasing group and block.
    meetings = [NTuple{3, Int}[] for _ in plan.chunks]
    for (j, group) in enumerate(compressed.groups)
        row = 0
        for k in group.support
            chunkOf[k] > 0 && push!(meetings[chunkOf[k]], (j, k, row))
            row += layout.sizes[k]
        end
    end
    reaching, columns, rows = Vector{Int}[], Vector{Int}[], Any[]
    for (c, chunk) in enumerate(plan.chunks)
        reach = unique!([first(meeting) for meeting in meetings[c]])
        cols = reduce(vcat, (collect(compressed.groups[j].columns)
                             for j in reach); init = Int[])
        push!(reaching, reach)
        push!(columns, cols)
        push!(rows, isempty(reach) ? nothing :
                    _onChunkSide(_borderRows(layout, compressed, reach,
                                             meetings[c], chunk.blocks),
                                 chunk, quadratics[c]))
    end
    loose = fill!(similar(_prototype(q), Bool, q.n), false)
    for k in plan.loose
        view(loose, blockRange(layout, k)) .= true
    end
    return _Border(compressed, reaching, columns, rows, loose)
end

# The rows of the compressed border groups `reach` on a chunk's blocks, in
# the chunk's stacking (n_c × their columns, on the groups' device), from
# the chunk's `meetings` (`_borderParts`), copied in runs of consecutive
# blocks.
function _borderRows(layout::BlockLayout, compressed::_Compressed,
                     reach::Vector{Int}, meetings::Vector{NTuple{3, Int}},
                     blocks::Vector{Int})::AbstractMatrix
    groups = compressed.groups[reach]
    U = first(groups).U
    out = fill!(similar(U, promote_type(map(g -> eltype(g.U), groups)...),
                        _supportSize(layout, blocks),
                        sum(g -> size(g.U, 2), groups)), 0)
    # The chunk's rows before each of its blocks, and each group's first
    # column.
    chunkStart = cumsum([0; layout.sizes[blocks]])
    firstColumn = Dict(zip(reach,
                           cumsum([0; [size(g.U, 2) for g in groups]])))
    function copyRun(j, groupRows, chunkRows)::Nothing
        Uj = compressed.groups[j].U
        columns = firstColumn[j]+1:firstColumn[j]+size(Uj, 2)
        view(out, chunkRows, columns) .= view(Uj, groupRows, :)
        return nothing
    end
    run = nothing                            # (j, last block, rows, rows)
    for (j, k, row) in meetings
        place = searchsortedfirst(blocks, k)
        groupRows = row+1:row+layout.sizes[k]
        chunkRows = chunkStart[place]+1:chunkStart[place+1]
        if run !== nothing && run[1] == j && run[2] == k - 1
            run = (j, k, first(run[3]):last(groupRows),
                   first(run[4]):last(chunkRows))
        else
            run === nothing || copyRun(run[1], run[3], run[4])
            run = (j, k, groupRows, chunkRows)
        end
    end
    run === nothing || copyRun(run[1], run[3], run[4])
    return out
end

# The composition at the shift σ (`_BorderedShift`): each chunk's structure
# at σ, from its shifted systems `systemsOf(c)` in their workspace, or given
# by `at(c)` (a solve's setup at 0), with the border's columns on it
# (`_borderColumns!`), in tasks; the border's system in `workspace`; and the
# count (`_arrowCount`), taken again in the extended precision where the
# working precision leaves it open (`_arrowCountAgain`) and no bordered
# matrix that is formed again for it is above `_REFORMED_ORDER`: the
# border's own, and those of chunks the working precision did not certify.
# Nothing where a chunk is singular at σ, or nearly so in a direction the
# border reaches (above), or where the count stays open and the whole
# quadratic's bordered matrix is small enough to be formed again itself: the
# caller takes the whole quadratic's systems there.
function _borderedShift(border::_Border, quadratics, plan::BlockPlan, method,
                        scales::NamedTuple, σ::Real, systemsOf,
                        workspace::Workspace, workspaces = nothing;
                        at = nothing)::Union{Nothing, _BorderedShift}
    RealT = typeof(scales.normA)
    σ = RealT(σ)
    limit = RealT(method.smallDiagonal) * scales.dMax
    parts = _inRuns(plan) do c
        systems = systemsOf(c)
        structure = if at === nothing
            factor, compressed, σᵦ = _shifted(systems, σ)
            (factor, compressed,
             _solvingSystem(systems, factor, compressed, σᵦ, σ))
        else
            at(c)
        end
        rows = border.rows[c]
        rows === nothing &&
            return (; structure, X = nothing, columns = nothing,
                    count = _inertiaCount(structure[2:3]...), ok = true)
        ws = workspaces === nothing ? systems.workspace : workspaces[c]
        X = _scratch(ws, :borderSolution, rows,
                     _shiftedEltype(structure[1:2]..., rows), size(rows)...)
        columns = nothing
        ok = try
            columns = _borderColumns!(X, structure..., quadratics[c], rows,
                                      ws)
            norms, scale = _columnNorms(X), _columnNorms(rows)
            all(isfinite, norms) && all(norms .* limit .<= scale)
        catch err
            err isa SingularException || rethrow()
            false
        end
        (; structure, X, columns, count = nothing, ok)
    end
    all(part -> part.ok, parts) || return nothing
    # (A proper chunk's Ũ_b,cᴴX_c in complex coordinates, whose real part is
    # the realified one.)
    terms = [part.X === nothing ? nothing :
             _asBorder(plan.chunks[c], quadratics[c],
                       _onHost(multiply(border.rows[c]', part.X)))
             for (c, part) in enumerate(parts)]
    system, own = _borderSystem(border, σ, limit, terms, workspace;
                                pivot = method.smallPivot)
    arrow = _inRuns(c -> _arrowBlock(parts[c], border.columns[c], system),
                    plan)
    count = _arrowCount(border, system, own, arrow, quadratics, plan, false)
    if !_isCertain(count) && size(own.K, 1) <= _REFORMED_ORDER &&
       all(_goesAgain, arrow)
        # Compiled when a count first comes to it, as `_refineCancelled!`'s
        # refinement.
        again = Base.inferencebarrier(_arrowCountAgain)
        count = _extended(RealT) do
            again(border, system, own, arrow, quadratics, plan)
        end::_Count
    end
    if !_isCertain(count)
        whole = sum(part -> length(part.structure[2].Λhost), parts) +
                length(border.compressed.Λhost)
        whole <= _REFORMED_ORDER && return nothing
    end
    return _BorderedShift{RealT, typeof(system)}(
        σ, Any[part.structure for part in parts], Any[part.X for part in parts],
        system, count)
end

# The border's columns `rows` on a chunk at its structure's shift: the solve
# X = (A_c − σ)⁻¹·rows, into X (as `_shiftedSolve!`), and what the count takes
# of them (`_arrowBlock`): the columns Z in the chunk's factor basis, and
# with Y = (D − σ)⁻¹Z on the coordinates eliminated through the diagonal,
# zero on the others, the right-hand side G of the chunk's small system and
# P = ZᴴY.
function _borderColumns!(X::AbstractMatrix, factor, compressed::_Compressed,
                         system::_BorderedSystem, q::Quadratic,
                         rows::AbstractMatrix, workspace::Workspace
                         )::NamedTuple
    Z, Y = rows, X
    if factor !== nothing
        Z = _transform!(_scratch(workspace, :factorBasisRhs, rows,
                                 _transformEltype(factor, rows),
                                 size(rows)...),
                        factor, q.pointwise, rows, :inverse, workspace)
        Y = _scratch(workspace, :factorBasisSolution, Z,
                     _solveEltype(compressed, Z), size(Z)...)
    end
    Y .= system.inverseDiagonal .* Z
    G = _smallRightHandSide(Y, compressed, system.S, eltype(system.B), Z,
                            false)
    P = _onHost(multiply(Z', Y))
    _fromSmallSolution!(Y, compressed, system,
                        isempty(G) ? G : _smallSolve(system, G), workspace)
    factor === nothing ||
        _transform!(X, factor, q.pointwise, Y, :inverseAdjoint, workspace)
    return (; Z, G, P, workspace)
end

# A chunk's term as the border takes it: its real part from a proper chunk,
# whose complex coordinates stand for real ones (`_realDimension`).
_asBorder(chunk::_PlanChunk, Q::Quadratic, term::Matrix)::Matrix =
    _runsComplex(chunk, Q) ? real.(term) : term

# The border's bordered system at σ: over the loose coordinates of its small
# set S_L (|dᵢ − σ| ≤ threshold, or failing the pivot test at `pivot`:
# `_smallPivots`) and the border's columns, those of S̄_L
# eliminated through the diagonal, with each chunk's Schur complement
# `terms[c]` = Ũ_b,cᴴX_c (on the host, Hermitian to rounding, so taken as
# its Hermitian part) taken off the core block at the chunk's columns; its
# inverse diagonal is (dᵢ − σ)⁻¹ on S̄_L and zero elsewhere, so that the
# chunks' rows keep their own solutions (`_composedSolve!`). Equilibrated as
# every bordered system (`_equilibration`). It is what the solves go through;
# with it, equilibrated as it is, the border's own block of the arrow
# (`_arrowCount`), its matrix without the chunks' terms.
function _borderSystem(border::_Border, σ::Real, threshold::Real, terms,
                       workspace::Workspace; pivot::Real = 0
                       )::Tuple{_BorderedSystem, NamedTuple}
    compressed = border.compressed
    (; layout, d, groups, Λhost) = compressed
    RealT = eltype(d)
    T = eltype(compressed.prototype)
    σ = RealT(σ)
    loose = border.loose
    small = loose .& (abs.(d .- σ) .<= threshold)
    pivot > 0 && (small .|= loose .& _smallPivots(compressed, σ, pivot))
    inverseDiagonal = _scratch(workspace, :inverseDiagonal, d, RealT,
                               length(d))
    inverseDiagonal .= ifelse.(loose .& .!small, inv.(d .- σ), zero(RealT))
    S = findall(small)
    dS = Array(d[S])
    negativeRest = count(loose .& .!small .& (d .< σ))
    m, p = length(S), length(Λhost)
    TB = mapreduce(term -> term === nothing ? T : eltype(term), promote_type,
                   terms; init = T)
    B = zeros(TB, m + p, m + p)
    for i in 1:m
        B[i, i] = dS[i] - σ
    end
    if p > 0
        if m > 0
            US = _factorRows(compressed, S)
            B[1:m, m+1:m+p] .= US
            B[m+1:m+p, 1:m] .= US'
        end
        work = [_scratch(workspace, (:weightedGroup, g), group.U,
                         eltype(group.U), size(group.U)...)
                for (g, group) in enumerate(groups)]
        for (group, scratch) in zip(groups, work)
            scratch .= _supportRows(inverseDiagonal, layout, group.support) .*
                       group.U
        end
        _coreBlock!(view(B, m+1:m+p, m+1:m+p), compressed, work)
    end
    own = copy(B)
    for (columns, term) in zip(border.columns, terms)
        term === nothing && continue
        view(B, m .+ columns, m .+ columns) .-= (term .+ term') ./ 2
    end
    equilibration = _equilibration(B, m)
    B .= equilibration .* B .* transpose(equilibration)
    own .= equilibration .* own .* transpose(equilibration)
    formation = _formation(compressed, σ, small, S, dS, loose, workspace)
    return _BorderedSystem(inverseDiagonal, S, B, equilibration, negativeRest,
                           formation, _noFactorization()),
           (; K = own, formation, equilibration)
end

# (A − σ)X = rhs through the composition at σ, with the groups' offsets β
# when `offsets` (solve(q), σ = 0): each chunk's rows solved by the chunk
# (its own groups' offsets with them), the loose ones of S̄_L through the
# diagonal, then the border's system for η_b and the loose small set, and
# the block substitution X ← X − X_cη_b on each chunk's rows and
# −(D − σ)⁻¹Ũ_bη_b on S̄_L. `workspaces[c]` holds chunk c's solves. With
# `again` (without offsets) a second time, as `_borderedSolve!` has it: the
# border's forces taken off the right-hand side, and each chunk's solve
# with its own forces taken off.
function _composedSolve!(X::AbstractMatrix, shift::_BorderedShift,
                         border::_Border, quadratics, plan::BlockPlan,
                         q::Quadratic, rhs::AbstractMatrix, offsets::Bool,
                         workspaces, workspace::Workspace;
                         again::Bool = false)::AbstractMatrix
    compressed = border.compressed
    system = shift.system
    S = system.S
    m, p = length(S), length(compressed.Λhost)
    function small!(rhs::AbstractMatrix,
                    offsets::Union{Bool, AbstractMatrix})::Matrix
        # The loose rows through their diagonal first, zero on S_L and on the
        # chunks' rows, which the chunks' solves then write: no row of X is
        # read before it is written (a new X of BigFloat holds undefined
        # entries).
        X .= system.inverseDiagonal .* rhs
        _inRuns(plan) do c
            chunk, ws = plan.chunks[c], workspaces[c]
            factor, chunkCompressed, chunkSystem = shift.chunks[c]
            chunkRhs = _chunkIn(ws, :chunkRhs, rhs, chunk, quadratics[c])
            chunkX = _scratch(ws, :chunkSolution, chunkRhs,
                              _shiftedEltype(factor, chunkCompressed,
                                             chunkRhs), size(chunkRhs)...)
            _shiftedSolve!(chunkX, factor, chunkCompressed, chunkSystem,
                           quadratics[c], chunkRhs, offsets === true, ws;
                           again)
            _chunkOut!(X, chunk, quadratics[c], chunkX)
            nothing
        end
        smallRhs = _smallRightHandSide(
            X, compressed, S, promote_type(eltype(X), eltype(system.B)), rhs,
            offsets)
        return isempty(smallRhs) ? smallRhs : _smallSolve(system, smallRhs)
    end
    rhs = _lessRemainder(rhs, compressed, offsets, workspace)
    solution = small!(rhs, offsets)
    again && p > 0 && (solution = small!(
        _lessForces!(X, compressed, rhs, solution, workspace)...))
    if p > 0
        η = solution[m+1:m+p, :]
        correction = _scratch(workspace, :borderTimes, X,
                              promote_type(eltype(compressed.prototype),
                                           eltype(η)), size(X)...)
        X .= X .- system.inverseDiagonal .*
                  _factorTimes!(correction, compressed, η)
        for (c, chunk) in enumerate(plan.chunks)
            Xc = shift.X[c]
            Xc === nothing && continue
            ηc = η[border.columns[c], :]
            _runsComplex(chunk, quadratics[c]) ||
                (view(X, chunk.rows, :) .-= multiply(Xc, _onDeviceOf(Xc, ηc));
                 continue)
            _chunkOut!(X, chunk, quadratics[c],
                       multiply(Xc, _onDeviceOf(Xc, eltype(Xc).(ηc)));
                       subtract = true)
        end
    end
    m > 0 && (view(X, S, :) .+= _onDeviceOf(X, solution[1:m, :]))
    return X
end

# The border's part of the energy split of the columns C (developer notes
# §10, "By the Lagrangian's block plan"): A⁻¹C = A₀⁻¹C′ with C′ = C − Ũ_bη_b,
# η_b and the loose small set's x_S from the border's system at σ = 0, whose
# right-hand side reads each chunk's rows through X_cᴴC_c = Ũ_b,cᴴA_c⁻¹C_c
# (A_c Hermitian) and the loose ones of S̄_L through the diagonal, so that
# the chunks are solved once, with C′. C′ is formed in workspace storage
# with fused multiply-adds for each border group of one column, as the
# energy split's g′ is (`_subtractGroupProduct!`). Returns (C′, x_S), the
# second on the host.
function _composedSplit(setup::_ChunkedSetup, C::AbstractMatrix,
                        workspace::Workspace)::NamedTuple
    (; plan, border, shift) = setup
    compressed = border.compressed
    (; layout, groups, Λhost) = compressed
    system = shift.system
    S = system.S
    m, p = length(S), length(Λhost)
    T = promote_type(eltype(C), eltype(compressed.prototype))
    loosePart = _scratch(workspace, (:borderSplit, :loose), C, T, size(C)...)
    loosePart .= system.inverseDiagonal .* C
    rhs = zeros(promote_type(T, eltype(system.B)), m + p, size(C, 2))
    m > 0 && (rhs[1:m, :] .= Array(C[S, :]))
    for group in groups
        rhs[m .+ group.columns, :] .=
            .-Array(_measure(layout, group, loosePart))
    end
    for (c, chunk) in enumerate(plan.chunks)
        Xc = shift.X[c]
        Xc === nothing && continue
        # (A proper chunk's in complex coordinates, X_cᴴC_c's real part the
        # realified product.)
        _runsComplex(chunk, setup.quadratics[c]) ||
            (rhs[m .+ border.columns[c], :] .-=
                 _onHost(multiply(Xc', view(C, chunk.rows, :)));
             continue)
        Cc = _chunkIn(workspace, (:borderSplit, :chunkRows), C, chunk,
                      setup.quadratics[c])
        rhs[m .+ border.columns[c], :] .-= real.(_onHost(multiply(Xc', Cc)))
    end
    solution = m + p == 0 ? rhs : _smallSolve(system, rhs)
    xS, η = solution[1:m, :], solution[m+1:m+p, :]
    C′ = copyto!(_scratch(workspace, (:borderSplit, :rest), C, T, size(C)...),
                 C)
    for group in groups
        _subtractGroupProduct!(C′, layout, group, η[group.columns, :])
    end
    return (; C′, xS)
end

# A⁻¹C into Z through a bordered setup, for a Lagrangian's slot
# (`_splitSolve!`): the border's part of the split (`_composedSplit`), each
# chunk's split solve of its rows of C′, and on the loose coordinates
# (D_S̄_L)⁻¹C′ and the small set's x_S.
function _composedSplitSolve!(Z::AbstractMatrix, setup::_ChunkedSetup,
                              q::Quadratic, C::AbstractMatrix,
                              workspace::Workspace)::AbstractMatrix
    (; plan, quadratics, setups, border, shift) = setup
    (; C′, xS) = _composedSplit(setup, C, workspace)
    # The loose rows first, as in `_composedSolve!`.
    Z .= shift.system.inverseDiagonal .* C′
    runWorkspace = _runWorkspaces(plan, workspace)
    _inRuns(plan) do c
        chunk, chunkWorkspace = plan.chunks[c], runWorkspace[c]
        chunkC = _chunkIn(chunkWorkspace, :splitRows, C′, chunk, quadratics[c])
        chunkZ = _scratch(chunkWorkspace, :splitSolution, chunkC,
                          _chunkSide(chunk, quadratics[c], eltype(Z)),
                          size(chunkC)...)
        _splitSolve!(chunkZ, setups[c], quadratics[c], chunkC, chunkWorkspace;
                     overwrite = true)
        _chunkOut!(Z, chunk, quadratics[c], chunkZ)
        nothing
    end
    isempty(shift.system.S) ||
        (view(Z, shift.system.S, :) .= _onDeviceOf(Z, xS))
    return Z
end
