# The sparse multifrontal LBLᴴ of the pointwise part's larger components
# (developer notes §5; the path and its reasons are described at the head of
# src/pointwise.jl): the symbolic structure from the couplings' patterns
# (the ordering, the elimination tree, the fronts in chunks), and at a shift
# the fronts' eliminations with threshold pivoting and delayed pivots, the
# substitutions and products with the factor, and its backward error. On the
# host, in Julia, with faer or SuiteSparse for the ordering.

# The number of variables a chunk collects before it closes, at the end of a
# component: enough work per task for threads to pay off, and enough chunks
# for several threads at level one (10² chunks at 4 × 10⁵ coordinates). Speed
# only: the results depend neither on it nor on the number of threads. From
# 1024 to 16384 the factorization takes the same time within the drift on
# one thread and on eight (developer notes §9, "The review's loose ends in
# the core").
const _CHUNK_VARIABLES = 4096

# Supernodes merge into their parents while the merged front has at most this
# many columns: small components become one dense front each (full freedom to
# pivot), and large ones get fewer, larger fronts, at the cost of some
# explicit zeros. Between 8 and 16 on the measured components; more grows
# the fronts of long chains, fewer the count of fronts, and either moves the
# results within rounding (developer notes §9, as above).
const _RELAXED_COLUMNS = 16

# The sparse structure of the components of `coordinates` (ascending global
# coordinates, `root` naming their components): local variables, the
# elimination order, the elimination tree and the fronts.
function _sparseStructure(layout::BlockLayout, couplings, coordinates, root,
                          like;
                          chunkVariables::Integer = _CHUNK_VARIABLES,
                          relaxedColumns::Integer = _RELAXED_COLUMNS
                          )::_SparseStructure
    n = _dimension(layout)
    globalPairs(x)::Base.Iterators.Zip =
        zip(layout.offsets[x.k] .+ x.rows, layout.offsets[x.l] .+ x.cols)
    ns = length(coordinates)
    localOf = zeros(Int, n)
    localOf[coordinates] .= 1:ns

    # The pattern (symmetric, without the diagonal) and the entries of P.
    neighbors = [Int[] for _ in 1:ns]
    entries = NTuple{4, Int}[]
    for (x, coupling) in enumerate(couplings),
        (index, (r, c)) in enumerate(globalPairs(coupling))
        u, v = localOf[r], localOf[c]
        u == 0 && continue                       # a pair, or not here
        push!(neighbors[u], v)
        push!(neighbors[v], u)
        push!(entries, (u, v, x, index))
    end
    foreach(list -> unique!(sort!(list)), neighbors)

    # The elimination order (approximate minimum degree), then the
    # elimination tree and the structure of L, postordered. (reduce(vcat) has
    # no init: without one it is linear.)
    colPtr = cumsum(vcat(1, length.(neighbors)))
    order = _amdOrder(ns, colPtr, reduce(vcat, neighbors))
    rank = zeros(Int, ns)
    rank[order] .= 1:ns
    structures, treeParent =
        _symbolicFactorization([rank[neighbors[v]] for v in order])
    post = _postorder(treeParent)
    relabel = zeros(Int, ns)
    relabel[post] .= 1:ns
    structures = [sort!(relabel[structures[j]]) for j in post]
    treeParent = [treeParent[j] == 0 ? 0 : relabel[treeParent[j]]
                  for j in post]
    newOf = relabel[rank]                  # local variable → final number
    final = zeros(Int, ns)
    final[newOf] .= coordinates
    # Components numbered in the order of their roots (a root precedes its
    # component's other coordinates).
    componentOfRoot = zeros(Int, n)
    components = 0
    for i in coordinates
        root[i] == i && (componentOfRoot[i] = (components += 1))
    end

    fronts = _fronts(structures, treeParent; relaxedColumns)
    _attachEntries!(fronts,
                    [(newOf[u], newOf[v], x, index)
                     for (u, v, x, index) in entries], ns)
    TI = typeof(_onDeviceOf(like, Int[]))
    component = componentOfRoot[root[final]]
    chunks, chunkSizes = _chunks(fronts, component, chunkVariables)
    return _SparseStructure{TI}(final, _indexSet(like, final), component,
                                components, fronts, chunks, chunkSizes,
                                [(newOf[u], newOf[v], x, index)
                                 for (u, v, x, index) in entries])
end

# The fronts in runs of whole components with at least `size` variables each
# (the last may have fewer), and the number of variables in each run.
function _chunks(fronts, component,
                 size)::Tuple{Vector{UnitRange{Int}}, Vector{Int}}
    chunks, sizes = UnitRange{Int}[], Int[]
    first, variables = 1, 0
    for (f, front) in enumerate(fronts)
        variables += length(front.columns)
        ends = f == length(fronts) ||
               component[fronts[f+1].columns[1]] != component[front.columns[1]]
        if ends && (variables >= size || f == length(fronts))
            push!(chunks, first:f)
            push!(sizes, variables)
            first, variables = f + 1, 0
        end
    end
    return chunks, sizes
end

# The column structures of L (the rows below each column) and the
# elimination tree, for a symmetric pattern given by `neighbors` in
# elimination order.
function _symbolicFactorization(neighbors
                                )::Tuple{Vector{Vector{Int}}, Vector{Int}}
    n = length(neighbors)
    structures = Vector{Vector{Int}}(undef, n)
    parent = zeros(Int, n)
    children = [Int[] for _ in 1:n]
    mark = zeros(Int, n)
    for j in 1:n
        list = Int[]
        mark[j] = j
        for i in neighbors[j]
            i > j && mark[i] != j && (mark[i] = j; push!(list, i))
        end
        for c in children[j], i in structures[c]  # the children's rows below j
            mark[i] != j && (mark[i] = j; push!(list, i))
        end
        structures[j] = sort!(list)
        if !isempty(list)
            parent[j] = list[1]
            push!(children[list[1]], j)
        end
    end
    return structures, parent
end

# A postorder of the forest `parent` (0 at roots): every subtree contiguous
# and each node after its children.
function _postorder(parent)::Vector{Int}
    n = length(parent)
    children = [Int[] for _ in 1:n]
    roots = Int[]
    for j in 1:n
        parent[j] == 0 ? push!(roots, j) : push!(children[parent[j]], j)
    end
    order = Int[]
    sizehint!(order, n)
    stack = Tuple{Int, Int}[]
    for r in roots
        push!(stack, (r, 1))
        while !isempty(stack)
            node, next = stack[end]
            if next <= length(children[node])
                stack[end] = (node, next + 1)
                push!(stack, (children[node][next], 1))
            else
                pop!(stack)
                push!(order, node)
            end
        end
    end
    return order
end

# Fronts from the column structures and the (postordered) elimination tree:
# fundamental supernodes, merged into their parents up to `relaxedColumns`
# columns, listed children first.
function _fronts(structures, parent;
                 relaxedColumns::Integer = _RELAXED_COLUMNS)::Vector{_Front}
    n = length(parent)
    childCount = zeros(Int, n)
    for j in 1:n
        parent[j] == 0 || (childCount[parent[j]] += 1)
    end
    # Fundamental supernodes: j joins j − 1's when j − 1's only parent is j,
    # j has no other child, and their structures nest.
    supernodeOf = zeros(Int, n)
    columns = Vector{Int}[]
    for j in 1:n
        if j > 1 && parent[j-1] == j && childCount[j] == 1 &&
           length(structures[j-1]) == length(structures[j]) + 1
            supernodeOf[j] = supernodeOf[j-1]
            push!(columns[end], j)
        else
            push!(columns, [j])
            supernodeOf[j] = length(columns)
        end
    end
    S = length(columns)
    rows = [copy(structures[last(columns[s])]) for s in 1:S]
    superParent = [isempty(rows[s]) ? 0 : supernodeOf[rows[s][1]] for s in 1:S]

    # Relaxed amalgamation, children first (a supernode's parent comes later).
    into = collect(1:S)
    representative(s)::Int = (while into[s] != s; s = into[s]; end; s)
    for s in 1:S
        p = superParent[s]
        p == 0 && continue
        p = representative(p)
        length(columns[s]) + length(columns[p]) <= relaxedColumns ||
            continue
        append!(columns[p], columns[s])
        append!(rows[p], rows[s])
        into[s] = p
    end

    # The fronts, ordered by their last column (children before parents).
    kept = [s for s in 1:S if into[s] == s]
    frontColumns = [sort!(columns[s]) for s in kept]
    frontRows = [sort!(setdiff!(unique!(rows[s]), columns[s])) for s in kept]
    order = sortperm(last.(frontColumns))
    frontColumns, frontRows = frontColumns[order], frontRows[order]
    frontOf = zeros(Int, n)
    for (f, list) in enumerate(frontColumns)
        frontOf[list] .= f
    end
    F = length(frontColumns)
    frontParent = [isempty(frontRows[f]) ? 0 : frontOf[frontRows[f][1]]
                   for f in 1:F]
    children = [Int[] for _ in 1:F]
    for f in 1:F
        frontParent[f] == 0 || push!(children[frontParent[f]], f)
    end
    # Each child's rows lie in its parent's layout [columns; rows].
    position = zeros(Int, n)
    childPositions = Vector{Vector{Vector{Int}}}(undef, F)
    for f in 1:F
        layout = vcat(frontColumns[f], frontRows[f])
        position[layout] .= 1:length(layout)
        childPositions[f] = map(children[f]) do c
            found = position[frontRows[c]]
            all(>(0), found) || error(
                "internal error: a front's rows are not in its parent's " *
                "layout")
            found
        end
        position[layout] .= 0
    end
    return [_Front(frontColumns[f], frontRows[f], frontParent[f], children[f],
                   childPositions[f], NTuple{4, Int}[]) for f in 1:F]
end

# Attach each off-diagonal entry (u, v, x, index) to the front that
# eliminates the earlier of u and v, as positions in that front's static
# layout.
function _attachEntries!(fronts, entries, n)::Vector{_Front}
    frontOf = zeros(Int, n)
    for (f, front) in enumerate(fronts)
        frontOf[front.columns] .= f
    end
    position = zeros(Int, n)
    byFront = [NTuple{4, Int}[] for _ in fronts]
    for (u, v, x, index) in entries
        push!(byFront[frontOf[min(u, v)]], (u, v, x, index))
    end
    for (f, front) in enumerate(fronts)
        layout = vcat(front.columns, front.rows)
        position[layout] .= 1:length(layout)
        for (u, v, x, index) in byFront[f]
            (position[u] > 0 && position[v] > 0) || error(
                "internal error: an entry is not in its front's layout")
            push!(front.entries, (position[u], position[v], x, index))
        end
        position[layout] .= 0
    end
    return fronts
end

# f(c) for every chunk c, on Julia's threads when there are several of both.
function _forEachChunk(f, count::Integer)::Nothing
    if count > 1 && Threads.nthreads() > 1
        Threads.@threads :dynamic for c in 1:count
            f(c)
        end
    else
        for c in 1:count
            f(c)
        end
    end
    return nothing
end

# Factor the sparse part of P − σ: `d` is D on the local variables and `ξ`
# the couplings' values (host vectors), `u` the pivot threshold. Chunk by
# chunk, on Julia's threads; all of it in workspace storage, which the factor
# refers to.
function _sparseFactor(structure::_SparseStructure, d::AbstractVector{RealT},
                       ξ::AbstractVector, σ::Real, u::Real, ::Type{T},
                       workspace::Workspace = Workspace()
                       )::_SparseFactor{T, RealT} where {RealT, T}
    ns = length(structure.coordinates)
    dT = fill!(resize!(_scratchVector(workspace, :dT, RealT), ns), 0)
    Contribution = Union{Nothing, Tuple{Vector{Int}, Int, Matrix{T}}}
    contributions = fill!(resize!(_scratchVector(workspace, :contributions,
                                                 Contribution),
                                  length(structure.fronts)), nothing)
    (vector(role, ::Type{S})::Vector{S}) where {S} =
        _scratchVector(workspace, role, S)
    chunks = [_SparseChunk(vector((:pivots, c), Int), vector((:start, c), Int),
                           vector((:rows, c), Int), vector((:L, c), T),
                           empty!(vector((:rotations, c),
                                         Tuple{Int, Int, T, T, T, T})),
                           empty!(vector((:rootBlocks, c),
                                         Tuple{Vector{Int}, Matrix{T}})))
              for c in eachindex(structure.chunks)]
    _forEachChunk(length(chunks)) do c
        _factorFronts!(chunks[c], structure.fronts, structure.chunks[c],
                       structure.chunkSizes[c], d, ξ, σ, u, dT, contributions)
    end
    return _SparseFactor(chunks, dT)
end

# Factor the fronts `range` (whole components, nv variables) into `chunk`,
# writing D_T into dT. Each front is assembled in a reused matrix: its
# original entries, then its children's contribution blocks (their delayed
# variables join its fully summed ones).
function _factorFronts!(chunk::_SparseChunk{T}, fronts, range, nv, d, ξ, σ, u,
                        dT, contributions)::_SparseChunk{T} where {T}
    # L in flat storage, written by index (push! cost half the
    # factorization): at most a column per variable; the entries grow as
    # needed and are trimmed at the end. (nv comes from the structure:
    # counting it here, a look at every front's columns, cost 8% of the
    # factorization on chains.)
    (; pivots, start, rows, L, rotations, blocks) = chunk
    resize!(pivots, nv), resize!(start, nv + 1)
    resize!(rows, 4nv), resize!(L, 4nv)
    columns, stored = 0, 0
    start[1] = 1
    work = Matrix{T}(undef, 0, 0)
    variables, sizes = Int[], Int[]
    for f in range
        front = fronts[f]
        nc, nr = length(front.columns), length(front.rows)
        empty!(variables)
        append!(variables, front.columns)
        for c in front.children
            delayedVariables, ndc, _ = contributions[c]
            append!(variables, view(delayedVariables, 1:ndc))
        end
        nd = length(variables) - nc
        append!(variables, front.rows)
        nfs, nf = nc + nd, nc + nd + nr
        size(work, 1) < nf && (work = Matrix{T}(undef, 2nf, 2nf))
        M = view(work, 1:nf, 1:nf)
        fill!(M, zero(T))
        # The original entries; static positions past the columns move by
        # the delayed variables.
        for (i, v) in enumerate(front.columns)
            M[i, i] += d[v] - σ
        end
        for (a, b, x, index) in front.entries
            value = T(ξ[x][index])
            i, j = a <= nc ? a : a + nd, b <= nc ? b : b + nd
            M[i, j] += value
            M[j, i] += conj(value)
        end
        # The children's contributions: their delayed variables first, then
        # their rows.
        offset = nc
        for (k, c) in enumerate(front.children)
            _, ndc, C = contributions[c]
            positions = front.childPositions[k]
            for jj in axes(C, 2)
                j = _contributionPosition(jj, ndc, offset, positions, nc, nd)
                for ii in axes(C, 1)
                    i = _contributionPosition(ii, ndc, offset, positions, nc,
                                              nd)
                    M[i, j] += C[ii, jj]
                end
            end
            offset += ndc
            contributions[c] = nothing
        end

        ne = _eliminateFront!(M, variables, nfs, u, sizes)
        # D_T and the rotations of the pivots, and L with a unit diagonal.
        k = 1
        for s in sizes
            if s == 1
                dT[variables[k]] = real(M[k, k])
            else
                μ₁, μ₂, cs, sn, φ = _eigen2(real(M[k, k]), real(M[k+1, k+1]),
                                            conj(M[k+1, k]))
                dT[variables[k]], dT[variables[k+1]] = μ₁, μ₂
                push!(rotations, (variables[k], variables[k+1], T(cs),
                                  -conj(φ) * sn, T(sn), conj(φ) * cs))
                M[k+1, k] = 0                    # part of B, not of L
            end
            k += s
        end
        need = stored + ne * nf          # L's columns, without explicit zeros
        need > length(L) && (resize!(rows, 2need); resize!(L, 2need))
        for j in 1:ne
            pivots[columns += 1] = variables[j]
            for i in j+1:nf
                iszero(M[i, j]) && continue
                stored += 1
                rows[stored], L[stored] = variables[i], M[i, j]
            end
            start[columns + 1] = stored + 1
        end
        if front.parent == 0
            nr == 0 || error("internal error: a root front has rows below it")
            if ne < nfs                  # delayed to the end: diagonalize them
                rest = ne+1:nfs
                R = M[rest, rest]
                values, vectors = hermitianEigen(hermitianPart(R))
                dT[variables[rest]] .= values
                push!(blocks, (variables[rest], vectors))
            end
        else
            contributions[f] = (variables[ne+1:nf], nfs - ne,
                                M[ne+1:nf, ne+1:nf])
        end
    end
    resize!(pivots, columns), resize!(start, columns + 1)
    resize!(rows, stored), resize!(L, stored)
    return chunk
end

# Where entry t of a child's contribution goes in its parent's front: the
# child's ndc delayed variables follow the parent's own columns (from
# offset), its rows go to their static positions, moved past the parent's nd
# delayed variables.
@inline _contributionPosition(t, ndc, offset, positions, nc, nd)::Int =
    t <= ndc ? offset + t : (p = positions[t-ndc]; p <= nc ? p : p + nd)

# Threshold pivoting on the fully summed positions 1:nfs of the Hermitian
# front M (full storage), eliminating in place: after it, M[:, 1:ne] holds
# L's multipliers below B's pivots (B's 2 × 2 off-diagonal entries at
# (k + 1, k)), and M[ne+1:end, ne+1:end] the Schur complement. Swaps reorder
# `variables` with M. Returns ne, with the pivot sizes in `sizes`.
function _eliminateFront!(M::AbstractMatrix{T}, variables, nfs, u,
                          sizes)::Int where {T}
    nf = size(M, 1)
    empty!(sizes)
    k = 1
    while k <= nfs
        step = 0
        for c in k:nfs
            mcc = real(M[c, c])
            γ = _columnMax(M, c, k, nf, c, c)
            # A 1 × 1 pivot (a zero column passes, with γ = 0).
            if abs(mcc) >= u * γ
                _swapSymmetric!(M, variables, k, c)
                step = 1
                break
            end
            # A 2 × 2 pivot with the largest fully summed entry of column c.
            r = _partner(M, c, k, nfs)
            r == 0 && continue
            mrc, mrr = M[r, c], real(M[r, r])
            det = mcc * mrr - abs2(mrc)
            iszero(det) && continue
            γc = _columnMax(M, c, k, nf, c, r)
            γr = _columnMax(M, r, k, nf, c, r)
            limit = abs(det) / u
            if abs(mrr) * γc + abs(mrc) * γr <= limit &&
               abs(mrc) * γc + abs(mcc) * γr <= limit
                _swapSymmetric!(M, variables, k, c)
                _swapSymmetric!(M, variables, k + 1, r == k ? c : r)
                step = 2
                break
            end
        end
        step == 0 && break                       # the rest are delayed
        step == 1 ? _eliminate1!(M, k) : _eliminate2!(M, k)
        push!(sizes, step)
        k += step
    end
    return k - 1
end

# The largest |M[i, c]| over rows i in from:to other than a and b.
function _columnMax(M, c, from, to, a, b)::Real
    γ = zero(real(eltype(M)))
    for i in from:to
        (i == a || i == b) && continue
        γ = max(γ, abs(M[i, c]))
    end
    return γ
end

# The fully summed row r ≠ c (from k on) with the largest nonzero |M[r, c]|,
# or 0.
function _partner(M, c, k, nfs)::Int
    best, r = zero(real(eltype(M))), 0
    for i in k:nfs
        i == c && continue
        a = abs(M[i, c])
        a > best && ((best, r) = (a, i))
    end
    return r
end

# Swap positions i and j of a Hermitian matrix in full storage (rows and
# columns), and of `variables`.
function _swapSymmetric!(M, variables, i, j)::AbstractMatrix
    i == j && return M
    _swapRowsColumns!(M, i, j)
    variables[i], variables[j] = variables[j], variables[i]
    return M
end

# Eliminate a 1 × 1 pivot d = M[k, k]: multipliers lᵢ = M[i, k]/d below it and
# the update M[i, j] −= lᵢ·d·conj(lⱼ). A zero pivot comes with a zero column
# and changes nothing.
function _eliminate1!(M, k)::AbstractMatrix
    nf = size(M, 1)
    d = real(M[k, k])
    M[k, k] = d
    iszero(d) && return M
    for i in k+1:nf
        M[i, k] /= d
    end
    for j in k+1:nf
        cⱼ = d * conj(M[j, k])
        iszero(cⱼ) && continue
        for i in k+1:nf
            M[i, j] -= M[i, k] * cⱼ
        end
    end
    return M
end

# Eliminate a 2 × 2 pivot P = [a conj(b); b c] at (k, k + 1): multipliers
# [lᵢ₁ lᵢ₂] = [wᵢ₁ wᵢ₂]P⁻¹ for the rows wᵢ below it, and the update
# M[i, j] −= lᵢ₁·conj(wⱼ₁) + lᵢ₂·conj(wⱼ₂).
function _eliminate2!(M, k)::AbstractMatrix
    nf = size(M, 1)
    a, c, b = real(M[k, k]), real(M[k+1, k+1]), M[k+1, k]
    M[k, k], M[k+1, k+1], M[k, k+1] = a, c, conj(b)
    det = a * c - abs2(b)
    W₁, W₂ = M[k+2:nf, k], M[k+2:nf, k+1]
    for (i, row) in enumerate(k+2:nf)
        M[row, k] = (W₁[i] * c - W₂[i] * b) / det
        M[row, k+1] = (W₂[i] * a - W₁[i] * conj(b)) / det
    end
    for (j, col) in enumerate(k+2:nf)
        c₁, c₂ = conj(W₁[j]), conj(W₂[j])
        for row in k+2:nf
            M[row, col] -= M[row, k] * c₁ + M[row, k+1] * c₂
        end
    end
    return M
end

# The four maps on the sparse part, on host blocks Y whose rows are the local
# variables, chunk by chunk. In a chunk, L's columns go in elimination order
# for L⁻¹ and Lᴴ, in reverse for L⁻ᴴ and L; in L⁻¹ and L a column whose pivot
# entry in Y is zero changes nothing and is skipped. Every entry of Y sees the
# operations of the front-by-front elimination, in its order, whatever the
# chunks and the number of threads.

# Y ← T⁻¹Y = QᴴL⁻¹Y.
_sparseForward!(factor::_SparseFactor, Y::AbstractMatrix)::AbstractMatrix =
    _eachChunk(factor, Y) do chunk
        (; pivots, start, rows, L) = chunk
        @inbounds for col in axes(Y, 2), j in eachindex(pivots)
            yⱼ = Y[pivots[j], col]
            iszero(yⱼ) && continue
            for k in start[j]:start[j+1]-1
                Y[rows[k], col] -= L[k] * yⱼ
            end
        end
        _rotate!(chunk, Y, true)
    end

# Y ← T⁻ᴴY = L⁻ᴴQY.
_sparseBackward!(factor::_SparseFactor, Y::AbstractMatrix)::AbstractMatrix =
    _eachChunk(factor, Y) do chunk
        (; pivots, start, rows, L) = chunk
        _rotate!(chunk, Y, false)
        @inbounds for col in axes(Y, 2), j in reverse(eachindex(pivots))
            s = Y[pivots[j], col]
            for k in start[j]:start[j+1]-1
                s -= conj(L[k]) * Y[rows[k], col]
            end
            Y[pivots[j], col] = s
        end
    end

# Y ← TY = LQY.
_sparseMultiply!(factor::_SparseFactor, Y::AbstractMatrix)::AbstractMatrix =
    _eachChunk(factor, Y) do chunk
        (; pivots, start, rows, L) = chunk
        _rotate!(chunk, Y, false)
        @inbounds for col in axes(Y, 2), j in reverse(eachindex(pivots))
            yⱼ = Y[pivots[j], col]
            iszero(yⱼ) && continue
            for k in start[j]:start[j+1]-1
                Y[rows[k], col] += L[k] * yⱼ
            end
        end
    end

# Y ← TᴴY = QᴴLᴴY.
_sparseMultiplyAdjoint!(factor::_SparseFactor,
                        Y::AbstractMatrix)::AbstractMatrix =
    _eachChunk(factor, Y) do chunk
        (; pivots, start, rows, L) = chunk
        @inbounds for col in axes(Y, 2), j in eachindex(pivots)
            s = Y[pivots[j], col]
            for k in start[j]:start[j+1]-1
                s += conj(L[k]) * Y[rows[k], col]
            end
            Y[pivots[j], col] = s
        end
        _rotate!(chunk, Y, true)
    end

# apply(chunk) for every chunk of the factor, on Julia's threads; the chunks
# share no row of Y, so each row sees the operations of the whole factor, in
# its order. The kernels index without bounds checks: Y must have a row per
# variable.
function _eachChunk(apply, factor::_SparseFactor,
                    Y::AbstractMatrix)::AbstractMatrix
    size(Y, 1) == length(factor.d) || throw(DimensionMismatch(
        "the block has $(size(Y, 1)) rows; the sparse part has " *
        "$(length(factor.d)) variables"))
    _forEachChunk(c -> apply(factor.chunks[c]), length(factor.chunks))
    return Y
end

# Y[v, :] ← QᴴY[v, :] (adjoint) or QY[v, :] for every diagonalized pivot
# block of a chunk.
function _rotate!(factor::_SparseChunk, Y::AbstractMatrix,
                  adjoint::Bool)::AbstractMatrix
    for (v₁, v₂, q₁₁, q₂₁, q₁₂, q₂₂) in factor.rotations, col in axes(Y, 2)
        y₁, y₂ = Y[v₁, col], Y[v₂, col]
        if adjoint
            Y[v₁, col] = conj(q₁₁) * y₁ + conj(q₂₁) * y₂
            Y[v₂, col] = conj(q₁₂) * y₁ + conj(q₂₂) * y₂
        else
            Y[v₁, col] = q₁₁ * y₁ + q₁₂ * y₂
            Y[v₂, col] = q₂₁ * y₁ + q₂₂ * y₂
        end
    end
    for (variables, Q) in factor.blocks
        Y[variables, :] = multiply(adjoint ? Q' : Q, Y[variables, :])
    end
    return Y
end

# The backward error of the sparse factorization, ‖(P − σ)v − T D_T Tᴴv‖
# relative to ‖P − σ‖‖v‖ for one random v, ‖P − σ‖ bounded by row sums.
function _sparseBackwardError(structure::_SparseStructure,
                              factor::_SparseFactor, d, ξ, σ, ::Type{T},
                              workspace::Workspace = Workspace();
                              rng::AbstractRNG = Xoshiro(0))::Float64 where {T}
    ns = length(structure.coordinates)
    v = randn!(rng, _scratch(workspace, :probe, d, real(T), ns, 1))
    Pv = (_scratch(workspace, :probeP, d, T, ns, 1) .= T.((d .- σ) .* v))
    rowSums = (_scratch(workspace, :probeRowSums, d, real(T), ns) .=
                   abs.(d .- σ))
    for (a, b, x, index) in structure.entries
        value = T(ξ[x][index])
        Pv[a] += value * v[b]
        Pv[b] += conj(value) * v[a]
        rowSums[a] += abs(value)
        rowSums[b] += abs(value)
    end
    Tᴴv = _sparseMultiplyAdjoint!(factor,
                                  _scratch(workspace, :probeT, d, T, ns, 1) .=
                                      T.(v))
    TDTv = _sparseMultiply!(factor,
                            _scratch(workspace, :probeTDT, d, T, ns, 1) .=
                                factor.d .* Tᴴv)
    scale = maximum(rowSums) * sqrt(sum(abs2, v))
    error = sqrt(sum(abs2, Pv .= Pv .- TDTv))
    return Float64(iszero(scale) ? error : error / scale)
end
