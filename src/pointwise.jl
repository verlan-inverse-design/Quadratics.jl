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
# cannot certify the inertia of an indefinite P − σ; the elimination here is
# Julia, with faer (or SuiteSparse) for the ordering and the dense
# eigendecompositions. Nothing numerical is kept between calls: the structure
# depends only on the coupling patterns and is built with the quadratic, and
# the factorization is recomputed for each call (and, for the sparse part,
# each shift).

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
# there (its `adapt`, src/quadratic.jl): the index sets move, ranges staying
# ranges, and what lives on the host is shared, as it holds no numbers. The
# same structure as one built there from the coupling patterns.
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
# pair is diagonalized by `_eigen2` (src/linalg/backends.jl).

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
# (`_withCouplingsOf`, src/quadratic.jl). Nothing where `known` is not the
# structure's closures' (planned otherwise).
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
# The sparse part: multifrontal LBLᴴ with threshold pivoting and delays
# -----------------------------------------------------------------------------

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
                values, vectors = hermitianEigen((R + R') / 2)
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

# -----------------------------------------------------------------------------
# Host rows
# -----------------------------------------------------------------------------

# Rows `rows` of X for reading on the host: a view of a host array, a copy of
# a device one.
_hostRows(X::AbstractVecOrMat, rows)::AbstractVecOrMat =
    _storage(X) isa AnyGPUArray ? _onHost(_gather(X, rows)) :
                                  _rowView(X, rows)
