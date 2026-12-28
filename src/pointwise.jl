# The pointwise part P = D + Ξ and its factorization at a shift σ,
#
#     P − σ = T D_T Tᴴ,   D_T real diagonal,   T nonsingular
#
# (developer notes §5). The types are in src/types.jl.
#
# Couplings join coordinates of different blocks into components; after a
# permutation P is block diagonal, one block per component, and uncoupled
# coordinates are 1 × 1 blocks. The factorization is Bunch–Kaufman's LBLᴴ,
# with every 2 × 2 pivot, and every block left over at a root, diagonalized by
# its eigendecomposition, so that D_T is diagonal. By Sylvester's law of
# inertia D_T has the inertia of P − σ, and in the coordinates z = Tᴴx the
# quadratic is diagonal plus factored again, D_T for D − σ and T⁻¹U for U:
# the factor basis, where the direct methods apply unchanged.
#
# Two paths, by the size of a component:
#
# - pairs (two coordinates, from one coupling between two blocks): one 2 × 2
#   pivot each, diagonalized in closed form, batched along the pairs on the
#   device. It holds for every σ, so the pairs are factored once per call.
#   In a mixed quadratic's realification a pair with a complex coordinate z
#   is made real pairs by a phase, z' = ωz, a step of T (`_Phases`);
# - larger components: a sparse multifrontal LBLᴴ on the host. An approximate
#   minimum degree ordering and the elimination tree give the fronts. Each
#   front eliminates its fully summed variables with threshold pivoting
#   (1 × 1 and 2 × 2 pivots, every multiplier at most 1/u) and passes those
#   that fail the test on to its parent (delayed pivots); variables still
#   delayed at a root form a small dense block, diagonalized by an
#   eigendecomposition.
#
# faer's own sparse LBLᵀ (0.24.4) pivots only within supernodes and runs an
# unpivoted LDLᵀ when its symbolic analysis picks the simplicial form, so it
# cannot certify the inertia of an indefinite P − σ; the elimination
# (src/linalg/sparseLBL.jl) is Julia, with faer (or SuiteSparse) for the
# ordering and the dense eigendecompositions. Nothing numerical is kept
# between calls: the structure depends only on the coupling patterns and is
# built with the quadratic, and the factorization is recomputed for each
# call (and, for the sparse part, each shift).

# -----------------------------------------------------------------------------
# The factorization method
# -----------------------------------------------------------------------------

"""
    PointwiseFactorization(; pivotThreshold = (1 + √17)/8)

How the solvers factor the pointwise part, P − σ = T D_T Tᴴ, of a quadratic
with couplings (see [`PointwiseStructure`](@ref)):

- `pivotThreshold` (u, in (0, 1]; by default Bunch–Kaufman's α ≈ 0.64): in
  the sparse factorization a 1 × 1 pivot p is accepted when |p| ≥ u·γ, with γ
  the largest other entry of its column in the front, and a 2 × 2 pivot P
  when |P⁻¹|·(γ₁, γ₂)ᵀ ≤ 1/u entrywise (Duff and Reid's test, γ₁ and γ₂ the
  largest entries of its columns outside it), so that every multiplier in L
  is at most 1/u. Pivots that fail are delayed to the parent front, and those
  left at a root are diagonalized by an eigendecomposition. Every error made
  in the factor basis is amplified by cond(T), which u controls: on random
  sparse components of about 100 coordinates, with shifts across the
  spectrum, cond(T) reached 10⁷ at the usual sparse u = 0.1 and stayed below
  160 for u ≥ 0.5, with almost no delayed pivots.

Pairs need no threshold: each is one 2 × 2 pivot, diagonalized in closed form
for every shift (T = Q unitary on the pair, D_T = μ − σ). Each factorization
carries its backward error, ‖(P − σ) − T D_T Tᴴ‖ relative to ‖P − σ‖, exact
for the pairs and estimated from a product with a random vector for the
sparse part; the solvers report the largest as `factorizationError`.
"""
PointwiseFactorization(; pivotThreshold = _bunchKaufmanα(Float64)
                       )::PointwiseFactorization =
    PointwiseFactorization(pivotThreshold)

# -----------------------------------------------------------------------------
# The structure (from the patterns, built with the quadratic)
# -----------------------------------------------------------------------------

function Base.show(io::IO, structure::PointwiseStructure)::Nothing
    larger = structure.sparse === nothing ? 0 : structure.sparse.components
    phases = structure.phases === nothing ? "" :
             " ($(length(structure.phases.re)) phase-normalized coordinates)"
    print(io, "PointwiseStructure(", _pairCount(structure.pairs), " pairs",
          phases, ", ", larger, " larger components; largest ",
          structure.largest, ")")
end

# The structure for the couplings (placed, with global indices) and factor
# groups of a quadratic on `layout`; `like` is a device array for the index
# arrays. Every coupled entry joins coordinates r < c (block k precedes block
# l); a component is named by its smallest coordinate, its root. `phases`
# describes the phase-normalized pairs of a mixed quadratic's realification
# (`_phasePairs`, src/mixed.jl): the couplings' entries that join them stay
# out of the components and of the pairs' entries, and the real pairs they
# become join the components in their place.
function _pointwiseStructure(layout::BlockLayout, couplings, groups, like;
                             phases::Union{Nothing, NamedTuple} = nothing,
                             chunkVariables::Integer = _CHUNK_VARIABLES,
                             relaxedColumns::Integer = _RELAXED_COLUMNS
                             )::PointwiseStructure
    n = _dimension(layout)
    TI = typeof(_onDeviceOf(like, Int[]))
    entryRows = [layout.offsets[x.k] .+ x.rows for x in couplings]
    entryCols = [layout.offsets[x.l] .+ x.cols for x in couplings]
    root = phases === nothing ? _componentRoots(n, entryRows, entryCols) :
           _componentRoots(n, _phasedEntries(entryRows, entryCols, phases)...)
    sizes = zeros(Int, n)                      # of each component, at its root
    for r in root
        r > 0 && (sizes[r] += 1)
    end

    # Pairs, in the order of their first coordinates (their roots), and the
    # entries of each coupling that join them.
    partner = zeros(Int, n)
    for (i, r) in enumerate(root)
        (r > 0 && r != i && sizes[r] == 2) && (partner[r] = i)
    end
    pairFirst = findall(>(0), partner)
    pairSecond = partner[pairFirst]
    pairOf = zeros(Int, n)
    pairOf[pairFirst] .= eachindex(pairFirst)
    pairOf[pairSecond] .= eachindex(pairFirst)
    entries = Tuple{TI, TI}[
        (joined = findall(>(0), view(pairOf, rows));
         phases === nothing || (joined = setdiff(joined, phases.excluded[t]));
         (_onDeviceOf(like, joined), _onDeviceOf(like, pairOf[rows[joined]])))
        for (t, rows) in enumerate(entryRows)]
    pairs = _Pairs{TI}(_indexSet(like, pairFirst), _indexSet(like, pairSecond),
                       entries)

    larger = [i for i in 1:n if root[i] > 0 && sizes[root[i]] >= 3]
    sparse = isempty(larger) ? nothing :
             _sparseStructure(layout, couplings, larger, root, like;
                              chunkVariables, relaxedColumns)

    blockOf = Vector{Int}(undef, n)         # the block of each coordinate
    foreach(k -> (blockOf[blockRange(layout, k)] .= k), _allBlocks(layout))
    sparseOf = zeros(Int, n)            # the local variable of a coordinate
    sparse === nothing ||
        (sparseOf[sparse.coordinates] .= eachindex(sparse.coordinates))
    # Each phase's rows and the pair of its row Re z', for the closures.
    phaseRows = phases === nothing ? nothing :
                (re = phases.re, im = phases.im, rePairs = pairOf[phases.re])
    closures = _GroupClosure{TI}[
        _groupClosure(layout, group.support, blockOf, pairFirst, pairSecond,
                      pairOf, sparse, sparseOf, like; phases = phaseRows)
        for group in something(groups, ())]
    return PointwiseStructure{TI}(maximum(sizes; init = 0), count(>(0), root),
                                  pairs, sparse, closures,
                                  phases === nothing ? nothing :
                                  _phaseStructure(phases, pairOf, like))
end

# The structure on the device of the array type `to`, for a quadratic moved
# there (its `adapt`, src/quadratic/construct.jl): the index sets move,
# ranges staying ranges, and what lives on the host is shared, as it holds
# no numbers. The same structure as one built there from the coupling
# patterns.
function Adapt.adapt_structure(to, structure::PointwiseStructure
                               )::PointwiseStructure
    TI = typeof(adapt(to, Int[]))
    (; pairs, sparse) = structure
    pairs = _Pairs{TI}(adapt(to, pairs.first), adapt(to, pairs.second),
                       Tuple{TI, TI}[(adapt(to, entries), adapt(to, joined))
                                     for (entries, joined) in pairs.entries])
    sparse = sparse === nothing ? nothing :
             _SparseStructure{TI}(sparse.coordinates,
                                  adapt(to, sparse.deviceCoordinates),
                                  sparse.component, sparse.components,
                                  sparse.fronts, sparse.chunks,
                                  sparse.chunkSizes, sparse.entries)
    closures = _GroupClosure{TI}[
        _GroupClosure{TI}(closure.support, closure.copies,
                          adapt(to, closure.pairColumns),
                          adapt(to, closure.pairFirstRows),
                          adapt(to, closure.pairSecondRows),
                          closure.sparseVariables,
                          adapt(to, closure.sparseRows), closure.trivial,
                          adapt(to, closure.phaseColumns),
                          adapt(to, closure.phaseReRows),
                          adapt(to, closure.phaseImRows))
        for closure in structure.closures]
    phases = structure.phases === nothing ? nothing :
             adapt(to, structure.phases)
    return PointwiseStructure{TI}(structure.largest, structure.coupled,
                                  pairs, sparse, closures, phases)
end

# The phases on the device of `to`, as the structure's other index sets
# move; the rows of the paired coordinates stay on the host.
function Adapt.adapt_structure(to, phases::_Phases)::_Phases
    TI = typeof(adapt(to, Int[]))
    moved(entries)::Vector{Tuple{TI, TI}} =
        Tuple{TI, TI}[(adapt(to, e), adapt(to, p)) for (e, p) in entries]
    return _Phases{TI}(adapt(to, phases.re), adapt(to, phases.im),
                       moved(phases.a), moved(phases.β),
                       adapt(to, phases.pairColumns),
                       adapt(to, phases.pairPhases),
                       adapt(to, phases.rePairs), adapt(to, phases.checkRe),
                       adapt(to, phases.checkIm), phases.paired)
end

# -----------------------------------------------------------------------------
# The factorization of P − σ
# -----------------------------------------------------------------------------

# Factor P − σ. `pairs` passes in what an earlier factorization of the call
# computed for every shift (`_pairEigen`: the pairs' eigendecompositions and
# the sparse part's inputs on the host, which do not depend on σ).
function _factorPointwise(q::Quadratic{T}, σ::Real,
                          method::PointwiseFactorization;
                          workspace::Workspace = Workspace(),
                          pairs::_PointwiseOnce = _pairEigen(q, workspace)
                          )::_PointwiseFactor where {T}
    structure = q.pointwise
    RealT = real(T)
    σ = RealT(σ)
    D = q.D === nothing ?
        fill!(_scratch(workspace, :zeroDiagonal, _prototype(q), RealT, q.n),
              0) : q.D.diag
    d = (_scratch(workspace, :factorD, D, RealT, q.n) .= D .- σ)
    backward = 0.0
    eigen = pairs.pairs
    if eigen !== nothing
        view(d, structure.pairs.first) .= eigen.μ₁ .- σ
        view(d, structure.pairs.second) .= eigen.μ₂ .- σ
        backward = eigen.backwardError
    end
    sparse = nothing
    if structure.sparse !== nothing
        s, dHost, ξHost = structure.sparse, pairs.sparseD, pairs.sparseξ
        sparse = _sparseFactor(s, dHost, ξHost, σ, method.pivotThreshold, T,
                               workspace)
        view(d, s.deviceCoordinates) .= _movedTo(d, sparse.d)
        backward = max(backward, _sparseBackwardError(s, sparse, dHost, ξHost,
                                                      σ, T, workspace))
    end
    return _PointwiseFactor(d, eigen, sparse, backward)
end

# Whether the factorization holds for every shift (D_T − σ): no sparse part,
# only pairs, whose factorization does not depend on σ.
_shiftInvariant(q::Quadratic)::Bool = q.pointwise.sparse === nothing

# The element type of T.
_eltype(factor::_PointwiseFactor)::Type =
    factor.sparse !== nothing ? _eltype(factor.sparse) :
    factor.pairs !== nothing ? eltype(factor.pairs.φ) : eltype(factor.d)
(_eltype(::_SparseFactor{T})::Type{T}) where {T} = T

# -----------------------------------------------------------------------------
# Pairs: one 2 × 2 pivot each, diagonalized in closed form
# -----------------------------------------------------------------------------
#
# A pair is factored as a single 2 × 2 pivot, diagonalized:
# P_p = Q_p diag(μ₁, μ₂) Q_pᴴ with Q_p unitary, so that
# P_p − σ = Q_p diag(μ₁ − σ, μ₂ − σ) Q_pᴴ for every σ. The pairs are factored
# once per call, whatever shifts the solvers need, T is unitary on them
# (cond(T) = 1), and the Lanczos congruence there is the spectral one. Each
# pair is diagonalized by `_eigen2` (src/linalg/twoByTwo.jl).

# What a call computes once for every shift it factors P − σ at
# (`_PointwiseOnce`, named for its first part): the pairs'
# eigendecompositions, and the sparse part's inputs on the host, D's rows
# and the values of the couplings that reach it (the others are never read),
# so that a device moves them once per call, not at every shift (developer
# notes §5). D's rows, read at every shift, are in contiguous storage on the
# host (`_denseRows`: a view of a range, scattered rows gathered), what is
# gathered or moved in an array of the call's own, not workspace storage,
# which other work may take between the call's shifts.
function _pairEigen(q::Quadratic{T}, workspace::Workspace = Workspace()
                    )::_PointwiseOnce where {T}
    eigen = _pairEigendecompositions(q, workspace)
    s = q.pointwise.sparse
    s === nothing && return _PointwiseOnce(eigen, nothing, nothing)
    D, rows = q.D, s.deviceCoordinates
    sparseD = D === nothing ? zeros(real(T), length(s.coordinates)) :
              _isOnDevice(D.diag) ? _hostRows(D.diag, rows) :
              _denseRows(D.diag, rows)
    reaches = falses(length(q.couplings))
    foreach(entry -> (reaches[entry[3]] = true), s.entries)
    sparseξ = [reaches[c] || !_isOnDevice(x.ξ) ? _onHost(x.ξ) :
                                               Vector{eltype(x.ξ)}()
               for (c, x) in enumerate(q.couplings)]
    return _PointwiseOnce(eigen, sparseD, sparseξ)
end

# The eigendecompositions of all pairs (`_PairEigen`), or nothing when there
# are none: one batched closed form on the device, with the largest backward
# error. A phase-normalized pair's coupling is its phase's |ξ|, and its
# phase ω comes with it (`_phaseValues`).
function _pairEigendecompositions(q::Quadratic{T},
                                  workspace::Workspace = Workspace()
                                  )::Union{Nothing, _PairEigen} where {T}
    pairs = q.pointwise.pairs
    N = _pairCount(pairs)
    N == 0 && return nothing
    RealT = real(T)
    D = q.D === nothing ?
        fill!(_scratch(workspace, :zeroDiagonal, _prototype(q), RealT, q.n),
              0) : q.D.diag
    # The eigendecompositions go into the workspace, where they serve the
    # whole call; the intermediates are temporaries, freed (and their memory
    # reused) as the call goes on.
    ξ = fill!(similar(D, T, N), 0)
    for (x, (entries, columns)) in zip(q.couplings, pairs.entries)
        view(ξ, columns) .+= view(x.ξ, entries)
    end
    phases = q.pointwise.phases
    phased = phases === nothing ? nothing :
             _phaseValues(q, phases, D, workspace)
    phased === nothing ||
        (view(ξ, phases.pairColumns) .= view(phased.h, phases.pairPhases))
    a, c = _denseRows(D, pairs.first), _denseRows(D, pairs.second)  # read twice
    values = _eigen2.(a, c, ξ)
    vector(role, S)::AbstractVector = _scratch(workspace, role, D, S, N)
    μ₁ = (vector(:pairμ₁, RealT) .= _part.(values, Val(1)))
    μ₂ = (vector(:pairμ₂, RealT) .= _part.(values, Val(2)))
    cs = (vector(:pairCs, RealT) .= _part.(values, Val(3)))
    sn = (vector(:pairSn, RealT) .= _part.(values, Val(4)))
    φ = (vector(:pairφ, T) .= _part.(values, Val(5)))
    backward = Float64(maximum(_lazy(_pairResidual, a, c, ξ, μ₁, μ₂, cs, sn,
                                     φ)))
    phased === nothing && return _PairEigen(μ₁, μ₂, cs, sn, φ, nothing,
                                            backward)
    backward = max(backward, _phaseBackwardError(q.pointwise, D, phased, μ₁,
                                                 μ₂, cs, sn))
    return _PairEigen(μ₁, μ₂, cs, sn, φ, phased.ω, backward)
end

# -----------------------------------------------------------------------------
# Applying T, Tᴴ, T⁻¹ and T⁻ᴴ
# -----------------------------------------------------------------------------

# One of T⁻¹X (:inverse), T⁻ᴴX (:inverseAdjoint), TX (:multiply) and TᴴX
# (:adjoint), for X over the flat x, into Y (which must not alias X; element
# type `_transformEltype`). Uncoupled rows are copied exactly; on the pairs
# T = Q is unitary (T⁻¹ = Tᴴ = Qᴴ, T⁻ᴴ = T = Q), and with phase-normalized
# pairs T = ΦᴴQ (`_transformPhased!`); the sparse part's rows go through the
# factorization on the host, in a block from the workspace.
_transform(factor::_PointwiseFactor, structure::PointwiseStructure,
           X::AbstractVecOrMat, which::Symbol)::AbstractVecOrMat =
    _transform!(similar(X, _transformEltype(factor, X)), factor, structure,
                X, which)

_transformEltype(factor::_PointwiseFactor, T::Type)::Type =
    promote_type(T, _eltype(factor))
_transformEltype(factor::_PointwiseFactor, X::AbstractArray)::Type =
    _transformEltype(factor, eltype(X))

function _transform!(Y::AbstractVecOrMat, factor::_PointwiseFactor,
                     structure::PointwiseStructure, X::AbstractVecOrMat,
                     which::Symbol, workspace::Workspace = Workspace();
                     capacity::Integer = size(X, 2))::AbstractVecOrMat
    T = eltype(Y)
    if structure.phases === nothing
        # Every row is written below otherwise.
        structure.coupled < size(X, 1) && (Y .= X)
        if factor.pairs !== nothing
            p = factor.pairs
            _rotatePairs!(Y, X, structure.pairs.first, structure.pairs.second,
                          p.cs, p.sn, p.φ, which in (:inverse, :adjoint))
        end
    else
        _transformPhased!(Y, factor.pairs, structure, X, which)
    end
    if factor.sparse !== nothing
        rows = structure.sparse.deviceCoordinates
        # `capacity` columns kept, of which X's are used: a caller whose
        # columns shrink keeps one array (conjugate gradients' active
        # columns).
        H = _scratch(workspace, :sparseRows, factor.sparse.d, T, length(rows),
                     max(capacity, size(X, 2)))
        size(H, 2) == size(X, 2) || (H = view(H, :, 1:size(X, 2)))
        H .= _hostRows(X, rows)
        which === :inverse ? _sparseForward!(factor.sparse, H) :
        which === :inverseAdjoint ? _sparseBackward!(factor.sparse, H) :
        which === :multiply ? _sparseMultiply!(factor.sparse, H) :
                              _sparseMultiplyAdjoint!(factor.sparse, H)
        _rowView(Y, rows) .= _movedTo(Y, X isa AbstractVector ? vec(H) : H)
    end
    return Y
end

# A factor group in the factor basis, T⁻¹E_gU_g on the rows of its closure,
# in two steps. `_groupOnPairs`, which does not depend on the shift: U_g's
# rows copied into place (exact, and all that is needed on uncoupled
# coordinates), rotated by the phases of the phase-normalized coordinates in
# the pairs it touches and then on those pairs (T⁻¹ = QᴴΦ there).
# `_groupInFactorBasis`, at each shift: T⁻¹ on the sparse components it
# touches, in a copy.
function _groupOnPairs(pairs, closure::_GroupClosure, group,
                       layout::BlockLayout, workspace::Workspace = Workspace(),
                       g = 1)::AbstractMatrix
    closure.trivial && return group.U
    U = group.U
    Z = fill!(_scratch(workspace, (:onPairs, g), U, eltype(U),
                       _supportSize(layout, closure.support), size(U, 2)), 0)
    for (from, to) in closure.copies
        view(Z, to, :) .= view(U, from, :)
    end
    length(closure.phaseColumns) > 0 &&
        _rotatePhases!(Z, Z, closure.phaseReRows, closure.phaseImRows,
                       view(pairs.ω, closure.phaseColumns), false)
    if length(closure.pairColumns) > 0
        columns = closure.pairColumns
        _rotatePairs!(Z, Z, closure.pairFirstRows, closure.pairSecondRows,
                      view(pairs.cs, columns), view(pairs.sn, columns),
                      view(pairs.φ, columns), true)
    end
    return Z
end

# Every group's rows rotated on the pairs (nothing without groups), given
# the pairs' eigendecompositions or what a call computed once (`_pairEigen`).
_groupsOnPairs(q::Quadratic, pairs, workspace::Workspace = Workspace()
               )::Union{Nothing, Vector} =
    q.lowRank === nothing ? nothing :
    [_groupOnPairs(pairs, closure, group, q.layout, workspace, g)
     for (g, (group, closure)) in enumerate(zip(q.lowRank,
                                                q.pointwise.closures))]
_groupsOnPairs(q::Quadratic, once::_PointwiseOnce,
               workspace::Workspace = Workspace())::Union{Nothing, Vector} =
    _groupsOnPairs(q, once.pairs, workspace)

function _groupInFactorBasis(factor::_PointwiseFactor, closure::_GroupClosure,
                             onPairs, workspace::Workspace = Workspace(),
                             g = 1)::AbstractMatrix
    isempty(closure.sparseVariables) && return onPairs
    Z = copyto!(_scratch(workspace, (:closure, g), onPairs, eltype(onPairs),
                         size(onPairs)...), onPairs)
    H = fill!(_scratch(workspace, (:closureHost, g), factor.sparse.d,
                       eltype(Z), length(factor.sparse.d), size(Z, 2)), 0)
    view(H, closure.sparseVariables, :) .= _hostRows(Z, closure.sparseRows)
    _sparseForward!(factor.sparse, H)
    _rowView(Z, closure.sparseRows) .=
        _movedTo(Z, view(H, closure.sparseVariables, :))
    return Z
end

# =============================================================================
# Helpers
# =============================================================================

# -----------------------------------------------------------------------------
# The structure: components, pairs, the sparse part's fronts, closures
# -----------------------------------------------------------------------------

_pairCount(pairs::_Pairs)::Int = length(pairs.first)

# The root of i in the union-find forest `parent`, halving the path to it.
function _findRoot!(parent::Vector{Int}, i::Integer)::Int
    while parent[i] != i
        parent[i] = parent[parent[i]]
        i = parent[i]
    end
    return i
end

# The root of every coordinate's component, its smallest coordinate (0 when
# it is uncoupled). When no coordinate is in two entries the entries are the
# components, all pairs; otherwise union-find merges them, keeping the
# smaller root.
function _componentRoots(n, entryRows, entryCols)::Vector{Int}
    root, degree = zeros(Int, n), zeros(Int, n)
    # (Indices do not repeat within a coupling.)
    for (rows, cols) in zip(entryRows, entryCols)
        view(degree, rows) .+= 1
        view(degree, cols) .+= 1
    end
    if all(<=(1), degree)
        for (rows, cols) in zip(entryRows, entryCols)
            view(root, rows) .= rows
            view(root, cols) .= rows
        end
        return root
    end
    parent = collect(1:n)
    for (rows, cols) in zip(entryRows, entryCols), (r, c) in zip(rows, cols)
        a, b = _findRoot!(parent, r), _findRoot!(parent, c)
        a == b || (parent[max(a, b)] = min(a, b))
    end
    for i in 1:n
        degree[i] > 0 && (root[i] = _findRoot!(parent, i))
    end
    return root
end

# A group's closure: the blocks that share a component with its support, and
# how to bring its rows into the factor basis there. `blockOf` and `sparseOf`
# give each coordinate's block and local sparse variable (0 if none),
# `pairOf` its pair (0 if none); `phases`, with phase-normalized pairs, the
# rows of each phase's coordinate and the pair of its row Re z', through
# which a group touches the phase.
function _groupClosure(layout::BlockLayout, support, blockOf, pairFirst,
                       pairSecond, pairOf, sparse, sparseOf, like;
                       phases::Union{Nothing, NamedTuple} = nothing
                       )::_GroupClosure
    coordinates = _globalRows(layout, support)
    touchedPairs = falses(length(pairFirst))
    for j in view(pairOf, coordinates)
        j > 0 && (touchedPairs[j] = true)
    end
    pairColumns = findall(touchedPairs)
    inClosure = falses(blockCount(layout))
    inClosure[support] .= true
    inClosure[blockOf[pairFirst[pairColumns]]] .= true
    inClosure[blockOf[pairSecond[pairColumns]]] .= true
    sparseCoordinates = Int[]
    sparseVariables = Int[]
    if sparse !== nothing
        touchedComponents = falses(sparse.components)
        for v in view(sparseOf, coordinates)
            v > 0 && (touchedComponents[sparse.component[v]] = true)
        end
        sparseVariables = findall(view(touchedComponents, sparse.component))
        sparseCoordinates = sparse.coordinates[sparseVariables]
        inClosure[blockOf[sparseCoordinates]] .= true
    end
    closure = findall(inClosure)
    # The rows of coordinates in the closure's stacking.
    start = zeros(Int, blockCount(layout))
    start[closure] .= cumsum(vcat(0, layout.sizes[closure]))[1:end-1]
    stacked(i)::Vector{Int} =
        (blocks = blockOf[i]; start[blocks] .+ i .- layout.offsets[blocks])
    # The phases of the coordinates in the pairs it touches: those whose row
    # Re z' is in such a pair (Im z' is in a pair with it, or free).
    phaseColumns = phases === nothing ? Int[] :
                   findall(view(touchedPairs, phases.rePairs))
    phaseRe, phaseIm = phases === nothing ? (Int[], Int[]) :
                       (phases.re[phaseColumns], phases.im[phaseColumns])
    TI = typeof(_onDeviceOf(like, Int[]))
    return _GroupClosure{TI}(closure, _sharedRuns(layout, support, closure),
                             _indexSet(like, pairColumns),
                             _indexSet(like, stacked(pairFirst[pairColumns])),
                             _indexSet(like, stacked(pairSecond[pairColumns])),
                             sparseVariables,
                             _indexSet(like, stacked(sparseCoordinates)),
                             isempty(pairColumns) && isempty(sparseVariables),
                             _indexSet(like, phaseColumns),
                             _indexSet(like, stacked(phaseRe)),
                             _indexSet(like, stacked(phaseIm)))
end

# The structure with the closure of one more factor group, on the blocks
# `support`, after the closures it holds: that of the same couplings and of
# its groups with the new one last, as `_pointwiseStructure` builds it, the
# maps that `_groupClosure` reads recovered from the stored pairs, sparse
# part and phases. For a quadratic that gains a group beside its couplings:
# the wall's, on every block (`_wallQuadratic`, src/solve/wall.jl). `like`
# is a device array for the index sets, on the structure's device.
function _withGroupClosure(structure::PointwiseStructure{TI},
                           layout::BlockLayout, support::Vector{Int},
                           like)::PointwiseStructure{TI} where {TI}
    closure = _closureOn(structure, layout, support,
                         _closureMaps(structure, layout), like)
    return PointwiseStructure{TI}(structure.largest, structure.coupled,
                                  structure.pairs, structure.sparse,
                                  [structure.closures; closure],
                                  structure.phases)
end

# The maps that `_groupClosure` reads, recovered from a structure's stored
# pairs, sparse part and phases: each coordinate's block, pair and local
# sparse variable, and the phases' rows.
function _closureMaps(structure::PointwiseStructure,
                      layout::BlockLayout)::NamedTuple
    n = _dimension(layout)
    (; pairs, sparse, phases) = structure
    host(indices)::Vector{Int} = Vector{Int}(_onHost(indices))
    pairFirst, pairSecond = host(pairs.first), host(pairs.second)
    pairOf = zeros(Int, n)
    pairOf[pairFirst] .= eachindex(pairFirst)
    pairOf[pairSecond] .= eachindex(pairFirst)
    blockOf = Vector{Int}(undef, n)
    foreach(k -> (blockOf[blockRange(layout, k)] .= k), _allBlocks(layout))
    sparseOf = zeros(Int, n)
    sparse === nothing ||
        (sparseOf[sparse.coordinates] .= eachindex(sparse.coordinates))
    phaseRows = phases === nothing ? nothing :
                (re = host(phases.re), im = host(phases.im),
                 rePairs = host(phases.rePairs))
    return (; blockOf, pairFirst, pairSecond, pairOf, sparseOf, phaseRows)
end

# The closure of a factor group on the blocks `support` in a structure,
# from its maps (`_closureMaps`).
_closureOn(structure::PointwiseStructure, layout::BlockLayout, support,
           maps::NamedTuple, like)::_GroupClosure =
    _groupClosure(layout, support, maps.blockOf, maps.pairFirst,
                  maps.pairSecond, maps.pairOf, structure.sparse,
                  maps.sparseOf, like; phases = maps.phaseRows)

# The structure of the same couplings for other factor groups (`groups`, a
# quadratic's own, resolved): the pairs, the sparse part and the phases as
# they are, and a closure for each group. A closure depends on its group's
# blocks alone, so a group on the blocks of one of the structure's own
# (`known`: their blocks, in the order of its closures) takes that one's,
# two new groups on the same blocks share one, and the others are formed
# from the stored parts, as `_withGroupClosure` forms one. What planning the
# couplings again would give (`_pointwiseStructure`) without its search
# over every coupled entry for the components: for the quadratics that a
# solve derives from one it holds, with that one's couplings
# (`_withCouplingsOf`, src/quadratic/construct.jl). Nothing where `known`
# is not the structure's closures' (planned otherwise).
function _regrouped(structure::PointwiseStructure{TI}, layout::BlockLayout,
                    known, groups, like
                    )::Union{Nothing, PointwiseStructure{TI}} where {TI}
    length(known) == length(structure.closures) || return nothing
    closures = _GroupClosure{TI}[]
    supports = Vector{Int}[]
    maps = nothing
    for group in something(groups, ())
        support = group.support
        i = findfirst(==(support), known)
        j = findfirst(==(support), supports)
        if i !== nothing
            push!(closures, structure.closures[i])
        elseif j !== nothing
            push!(closures, closures[j])
        else
            maps === nothing && (maps = _closureMaps(structure, layout))
            push!(closures, _closureOn(structure, layout, support, maps,
                                       like))
        end
        push!(supports, support)
    end
    return PointwiseStructure{TI}(structure.largest, structure.coupled,
                                  structure.pairs, structure.sparse, closures,
                                  structure.phases)
end

# The entries (rows, columns, a list per coupling) that form the components
# with phase-normalized pairs: each coupling's but those that join the pairs
# (`phases.excluded`), and a last list, the real pairs they become.
function _phasedEntries(entryRows, entryCols, phases::NamedTuple)::Tuple
    kept = [setdiff(eachindex(rows), excluded)
            for (rows, excluded) in zip(entryRows, phases.excluded)]
    rows = Vector{Int}[r[k] for (r, k) in zip(entryRows, kept)]
    cols = Vector{Int}[c[k] for (c, k) in zip(entryCols, kept)]
    push!(rows, first.(phases.pairs))
    push!(cols, last.(phases.pairs))
    return rows, cols
end

# The phases of a structure (`_Phases`) from their description (`phases`,
# `_phasePairs`, src/mixed.jl) and the pair of each row (`pairOf`): the
# pairs of their rows Re z' and, between complex coordinates, Im z' (free,
# in no pair, otherwise), whose coupling is the phase's |ξ|.
function _phaseStructure(phases::NamedTuple, pairOf::Vector{Int},
                         like)::_Phases
    TI = typeof(_onDeviceOf(like, Int[]))
    rePairs, imPairs = pairOf[phases.re], pairOf[phases.im]
    all(>(0), rePairs) ||
        error("internal error: a phase-normalized row Re z' is in no pair")
    complexPairs = findall(>(0), imPairs)
    onDevice(entries)::Vector{Tuple{TI, TI}} =
        Tuple{TI, TI}[(_onDeviceOf(like, e), _onDeviceOf(like, p))
                      for (e, p) in entries]
    return _Phases{TI}(_indexSet(like, phases.re), _indexSet(like, phases.im),
                       onDevice(phases.a), onDevice(phases.β),
                       _indexSet(like, vcat(rePairs, imPairs[complexPairs])),
                       _indexSet(like, vcat(eachindex(rePairs),
                                            complexPairs)),
                       _indexSet(like, rePairs),
                       _indexSet(like, phases.check),
                       _indexSet(like, phases.check .+ 1), phases.paired)
end

# -----------------------------------------------------------------------------
# Pairs: residuals and rotations
# -----------------------------------------------------------------------------

# The backward error of a pair's eigendecomposition: the largest entry of
# Q diag(μ₁, μ₂) Qᴴ − [a ξ; conj(ξ) c], relative to the largest of the block.
function _pairResidual(a, c, ξ, μ₁, μ₂, cs, sn, φ)::Real
    r₁₁ = μ₁ * cs^2 + μ₂ * sn^2 - a
    r₂₂ = μ₁ * sn^2 + μ₂ * cs^2 - c
    r₂₁ = conj(φ) * cs * sn * (μ₂ - μ₁) - conj(ξ)
    scale = max(abs(a), abs(c), abs(ξ))
    residual = max(abs(r₁₁), abs(r₂₁), abs(r₂₂))
    return iszero(scale) ? residual : residual / scale
end

# Y ← QᴴX (adjoint) or QX on the rows of every pair, with
# Q = [cs sn; −conj(φ)sn conj(φ)cs] per pair; `first` and `second` are the
# pairs' two rows (index sets). Y may be X: both rows are then copied before
# anything is written.
function _rotatePairs!(Y::AbstractVecOrMat, X::AbstractVecOrMat, first,
                       second, cs, sn, φ, adjoint::Bool)::AbstractVecOrMat
    x₁, x₂ = Y === X ? (_gather(X, first), _gather(X, second)) :
                       (_rowView(X, first), _rowView(X, second))
    if adjoint
        _rowView(Y, first) .= cs .* x₁ .- φ .* sn .* x₂
        _rowView(Y, second) .= sn .* x₁ .+ φ .* cs .* x₂
    else
        _rowView(Y, first) .= cs .* x₁ .+ sn .* x₂
        _rowView(Y, second) .= conj.(φ) .* (cs .* x₂ .- sn .* x₁)
    end
    return Y
end

# Field k of a tuple, with k a compile-time constant: the pairs' tuples mix
# real and complex entries, and a GPU kernel cannot index such a tuple at run
# time.
(_part(t::Tuple, ::Val{k})::Number) where {k} = t[k]

# -----------------------------------------------------------------------------
# Phase-normalized pairs: values, residuals and rotations
# -----------------------------------------------------------------------------
#
# In a mixed quadratic's realification, a pair with a complex coordinate z is
# made real by the phase z' = ωz (`_Phases`): T = ΦᴴQ, Φ rotating the rows
# (Re z, Im z) of each such coordinate by ω, as the multiplication of the
# complex value Re z + i Im z, and Q the real pairs' rotations, so that
# T⁻¹ = Tᴴ = QᴴΦ and T⁻ᴴ = T = ΦᴴQ.

# The phases' values at a call: a and β, the realified couplings' values on
# the rows (other coordinate's first row, Re z) and (…, Im z) of each phase
# (summed over the couplings that join its coordinates), |ξ| = |a − iβ| (h)
# and the phases ω (`_pairPhase`), in the workspace, which serves the call.
function _phaseValues(q::Quadratic, phases::_Phases, D::AbstractVector,
                      workspace::Workspace)::NamedTuple
    RealT = eltype(D)
    P = length(phases.re)
    a, β = fill!(similar(D, RealT, P), 0), fill!(similar(D, RealT, P), 0)
    for (values, sources) in ((a, phases.a), (β, phases.β)),
        (x, (entries, columns)) in zip(q.couplings, sources)
        isempty(columns) || (view(values, columns) .+= view(x.ξ, entries))
    end
    h = hypot.(a, β)
    ω = (_scratch(workspace, :pairω, D, Complex{RealT}, P) .=
             _pairPhase.(a, β, h))
    return (; a, β, h, ω)
end

# The phase ω = (a − iβ)/h, h = |a − iβ|, that makes a pair's coupling real:
# of unit modulus even where h is subnormal, as `_eigen2` takes its phase,
# and 1 for a zero coupling.
function _pairPhase(a::RealT, β::RealT,
                    h::RealT)::Complex{RealT} where {RealT<:Real}
    iszero(h) && return one(Complex{RealT})
    ξ = complex(a, -β)
    return h >= floatmin(RealT) ? ξ / h : _unitPhase(ξ)
end

# The backward error of the phases: the largest `_phaseResidual` over the
# phase-normalized coordinates, given the pairs' eigendecompositions and the
# phases' values (`_phaseValues`). The diagonal of Q diag(μ₁, μ₂) Qᴴ is
# formed on every row, D's own off the pairs, so that a free row Im z' reads
# its entry as a paired one does.
function _phaseBackwardError(structure::PointwiseStructure, D::AbstractVector,
                             phased::NamedTuple, μ₁, μ₂, cs, sn)::Float64
    (; pairs, phases) = structure
    m = copyto!(similar(D), D)
    view(m, pairs.first) .= μ₁ .* cs .^ 2 .+ μ₂ .* sn .^ 2
    view(m, pairs.second) .= μ₁ .* sn .^ 2 .+ μ₂ .* cs .^ 2
    j = phases.rePairs
    return Float64(maximum(_lazy(_phaseResidual, phased.ω, phased.a,
                                 phased.β, phased.h, view(m, phases.re),
                                 view(m, phases.im), view(μ₁, j),
                                 view(μ₂, j), view(cs, j), view(sn, j),
                                 view(D, phases.re), view(D, phases.im))))
end

# The backward error of T D_T Tᴴ on the entries that the phase ω of a
# coordinate z moves, relative to the largest of |dᵣ|, |dᵢ| and h = |ξ|:
# with R the rotation of (Re z, Im z) by ω and m₁, m₂ the diagonal of
# Q diag(μ₁, μ₂) Qᴴ on Re z' and Im z', the block Rᵀdiag(m₁, m₂)R against
# diag(dᵣ, dᵢ), D's entries; and from the other coordinate's first row,
# m(ωᵣ, −ωᵢ), m = cs·sn·(μ₂ − μ₁) the coupling of the pair of Re z', against
# the realified couplings' (a, β).
function _phaseResidual(ω, a, β, h, m₁, m₂, μ₁, μ₂, cs, sn, dᵣ, dᵢ)::Real
    ωᵣ, ωᵢ = real(ω), imag(ω)
    m = cs * sn * (μ₂ - μ₁)
    residual = max(abs(ωᵣ^2 * m₁ + ωᵢ^2 * m₂ - dᵣ),
                   abs(ωᵢ^2 * m₁ + ωᵣ^2 * m₂ - dᵢ),
                   abs(ωᵣ * ωᵢ * (m₂ - m₁)), abs(m * ωᵣ - a),
                   abs(m * ωᵢ + β))
    scale = max(abs(dᵣ), abs(dᵢ), h)
    return iszero(scale) ? residual : residual / scale
end

# Y ← ΦX (z ← ωz) or ΦᴴX (z ← conj(ω)z, adjoint) on the rows `re` and `im`
# of each phase-normalized coordinate, a real rotation of the two rows (so
# that it holds for any element type of X); other rows are not written. Y
# may be X: both rows are then copied before anything is written.
function _rotatePhases!(Y::AbstractVecOrMat, X::AbstractVecOrMat, re, im, ω,
                        adjoint::Bool)::AbstractVecOrMat
    x₁, x₂ = Y === X ? (_gather(X, re), _gather(X, im)) :
                       (_rowView(X, re), _rowView(X, im))
    if adjoint
        _rowView(Y, re) .= real.(ω) .* x₁ .+ imag.(ω) .* x₂
        _rowView(Y, im) .= real.(ω) .* x₂ .- imag.(ω) .* x₁
    else
        _rowView(Y, re) .= real.(ω) .* x₁ .- imag.(ω) .* x₂
        _rowView(Y, im) .= real.(ω) .* x₂ .+ imag.(ω) .* x₁
    end
    return Y
end

# `_transform!` on the pairs with phase-normalized ones, T = ΦᴴQ: for T⁻¹
# and Tᴴ the phases then Qᴴ, for T⁻ᴴ and T Q then the phases' Φᴴ. Every row
# is copied first, so that the steps that work in place find the pairs' rows
# and the free rows Im z' there (the sparse part's are written after).
function _transformPhased!(Y::AbstractVecOrMat, pairs::_PairEigen,
                           structure::PointwiseStructure, X::AbstractVecOrMat,
                           which::Symbol)::AbstractVecOrMat
    rows₁, rows₂ = structure.pairs.first, structure.pairs.second
    (; re, im) = structure.phases
    Y .= X
    if which in (:inverse, :adjoint)
        _rotatePhases!(Y, X, re, im, pairs.ω, false)
        _rotatePairs!(Y, Y, rows₁, rows₂, pairs.cs, pairs.sn, pairs.φ, true)
    else
        _rotatePairs!(Y, X, rows₁, rows₂, pairs.cs, pairs.sn, pairs.φ, false)
        _rotatePhases!(Y, Y, re, im, pairs.ω, true)
    end
    return Y
end

# -----------------------------------------------------------------------------
# Host rows
# -----------------------------------------------------------------------------

# Rows `rows` of X for reading on the host: a view of a host array, a copy of
# a device one.
_hostRows(X::AbstractVecOrMat, rows)::AbstractVecOrMat =
    _storage(X) isa AnyGPUArray ? _onHost(_gather(X, rows)) :
                                  _rowView(X, rows)
