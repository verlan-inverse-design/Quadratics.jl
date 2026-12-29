# The shifted systems of the direct methods (developer notes §6): A − σ of
# one call, with what does not depend on the shift computed once, from which
# the counts, the brackets and the solves come.

# The shifted systems A − σ of one call of a direct method, from which its
# counts, brackets and solves come. What does not depend on the shift is
# computed once: the compression, the scales, and with couplings what the
# factorizations share (`_pairEigen`, a `_PointwiseOnce`: the pairs'
# eigendecompositions and the sparse part's inputs on the host) and the
# groups' rows rotated on the pairs. Three cases, by the pointwise part
# P = D + Ξ:
#
# - no couplings: q's compression holds at every shift, the bordered systems
#   take the shift σ, and T is the identity (no factorization);
# - pairs only: the factorization at 0 gives P − σ = T(D_T − σ)Tᴴ at every
#   shift, so q is compressed once, in its factor basis, and the bordered
#   systems take σ;
# - larger components: P − σ is factored at each shift and q compressed in
#   that factor basis, where the bordered systems take 0 (D_T is already
#   shifted).
#
# In the first two cases `fixed` holds the factorization (nothing without
# couplings) and the compression. `method` is a DirectSolve, DirectEigen or
# InertiaCount, for smallDiagonal, coreTolerance and pointwise; `workspace`
# holds the storage of the bordered systems and solves. `norms`, with rule
# parts, are their norms that no parameter changes from a caller that holds
# them (a Lagrangian's, `_keptNorms`), which spare their estimates; and
# `keptGram`, without couplings, the factor groups' stacked Gram matrix over
# `plan.pairs` and its factored term from a caller that keeps them (a
# `SolveSetup` of a Lagrangian's evaluation slot, `_keptGram!`), which spare
# forming them.
function _ShiftedSystems(q::Quadratic{T}, method, workspace::Workspace,
                         plan::BlockPlan = blockPlan(q; path = :whole);
                         scales::Union{Nothing, NamedTuple} = nothing,
                         norms = nothing, keptGram = nothing
                         )::_ShiftedSystems where {T}
    RealT = real(T)
    # With rule parts: the coupled systems (src/rules/coupled.jl).
    q.rules === nothing ||
        return _checkFinite(_ruleShiftedSystems(q, method, workspace, plan;
                                                norms))
    if q.pointwise === nothing
        # (A solve's groups keep their columns as they are stored where
        # the passes over the rows go in runs: developer notes §6,
        # "Factors not formed".)
        rotate = !_keepsStored(method) || _rotatesColumns(q)
        compressed = scales === nothing ?
                     _compress(q, method.coreTolerance; pairs = plan.pairs,
                               keptGram, rotate) :
                     _compress(q, method.coreTolerance; pairs = plan.pairs,
                               scales.normA, scales.dMax, rotate)
        _checkFinite(compressed.normA)
        return _ShiftedSystems(q, method, workspace, nothing, nothing,
                               (nothing, compressed), compressed.normA,
                               zero(RealT), compressed.dMax, Ref(0.0),
                               Ref(length(compressed.Λhost)), nothing, plan)
    end
    pairs = _pairEigen(q, workspace)
    onPairs = _groupsOnPairs(q, pairs, workspace)
    scale = scales === nothing ? _pointwiseNorm(q) : scales.scale
    normA = scales === nothing ? _normBound(q, scale; plan) : scales.normA
    _checkFinite(normA)
    factorizationError = Ref(0.0)
    fixed = nothing
    coreRank = Ref(-1)                     # known at the first compression
    if _shiftInvariant(q)
        factor = _factorPointwise(q, zero(RealT), method.pointwise; pairs,
                                  workspace)
        factorizationError[] = factor.backwardError
        fixed = (factor, _compress(q, method.coreTolerance, factor, normA,
                                   scale, onPairs, workspace;
                                   pairs = plan.pairs))
        coreRank[] = length(last(fixed).Λhost)
    end
    dMax = scales === nothing ? (scale > 0 ? scale : normA) : scales.dMax
    return _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA,
                           scale, dMax, factorizationError, coreRank, nothing,
                           plan)
end

# Shifted systems that have formed no bordered system again yet
# (`reformations`, which `_countBelow` adds to).
_ShiftedSystems(q, method, workspace::Workspace, pairs, onPairs, fixed, normA,
                scale, dMax, factorizationError, coreRank, rules,
                plan::BlockPlan)::_ShiftedSystems =
    _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA, scale,
                    dMax, factorizationError, coreRank, rules, plan, Ref(0))

# The shifted systems of a later direct call at the same quadratic, from those
# of an earlier one (a solve's, kept by a Lagrangian's evaluation slot): what
# depends on neither the shift nor the method's options is shared, read only
# (what the factorizations share, the groups' rows rotated on the pairs and
# the scales), and so is what `fixed` holds at every shift (the factorization
# at 0 and the compression) when the two methods compress with the same
# coreTolerance (`_sharesCompression`); the method, the workspace and the
# certificates are the later call's, the certificates starting as
# _ShiftedSystems(q, method, workspace) would start them. Its results are that
# call's, bit for bit. (A solve's compression that left columns as stored
# is not shared with a method that counts through many shifts,
# `_keepsStored`: its systems are made from the quadratic, with the scales
# that the solve found.)
function _ShiftedSystems(systems::_ShiftedSystems, method,
                         workspace::Workspace)::_ShiftedSystems
    _sharesCompression(systems, method) || throw(ArgumentError(
        "the shifted systems were compressed with another coreTolerance"))
    (; q, pairs, onPairs, fixed, normA, scale, dMax, rules, plan) = systems
    fixed !== nothing && !_keepsStored(method) &&
        _hasStored(last(fixed)) &&
        return _ShiftedSystems(q, method, workspace, plan;
                               scales = (; normA, scale, dMax))
    # A solve's systems hold a rule without a factorization by MINRES,
    # which counts nothing: refused as from the quadratic.
    rules === nothing || _checkCountable(q, method, rules)
    held = fixed !== nothing ? fixed :
           rules !== nothing ? rules.fixedPackage : nothing
    factorizationError, coreRank =
        held === nothing ? (0.0, -1) :
        (first(held) === nothing ? 0.0 : first(held).backwardError,
         length(last(held).Λhost))
    return _ShiftedSystems(q, method, workspace, pairs, onPairs, fixed, normA,
                           scale, dMax, Ref(factorizationError),
                           Ref(coreRank), rules, plan)
end

# Whether `method` compresses as `systems` did where the compression is shared
# (with a fixed one, at every shift; with rules, the package's).
_sharesCompression(systems::_ShiftedSystems, method)::Bool =
    (systems.fixed === nothing &&
     (systems.rules === nothing || systems.rules.fixedPackage === nothing)) ||
    systems.method.coreTolerance == method.coreTolerance

# Whether the systems of `method` may leave the groups' columns as they are
# stored (`_rotatesColumns`): a solve's, whose shifts are few. A check's
# counts go through many shifts, and the last ones of a search are certain
# in the working precision on formed factors alone: with the rotation in
# the bound of a matrix's formation, more of them are formed again in the
# extended precision, each at the price of many counts (developer notes §6,
# "Factors not formed").
_keepsStored(method)::Bool = method isa DirectSolve

# Coordinates with |dᵢ − σ| below this stay in the bordered systems (S).
_threshold(systems::_ShiftedSystems)::Real =
    systems.method.smallDiagonal * systems.dMax

# And those that fail the pivot test at this ratio (`_smallPivots`).
_pivot(systems::_ShiftedSystems)::Float64 = systems.method.smallPivot

# The structure at the shift σ: the factorization (nothing without
# couplings), the compression in its factor basis, and the shift its bordered
# systems take. Where P − σ is factored at every shift, both live in
# `workspace` until the next shift that uses it: the systems' own for the
# shifts that are solved with, a workspace of its own for the counts
# (`_countBelow`), which happen while such a shift is still in use.
function _shifted(systems::_ShiftedSystems, σ,
                  workspace::Workspace = systems.workspace
                  )::Tuple{Union{Nothing, _PointwiseFactor}, _Compressed, Real}
    systems.rules === nothing || return _shiftedRules(systems, σ, workspace)
    systems.fixed === nothing || return (systems.fixed..., σ)
    (; q, method) = systems
    factor = _factorPointwise(q, σ, method.pointwise; pairs = systems.pairs,
                              workspace)
    systems.factorizationError[] = max(systems.factorizationError[],
                                       factor.backwardError)
    compressed = _compress(q, method.coreTolerance, factor, systems.normA,
                           systems.scale, systems.onPairs, workspace;
                           bracket = false, pairs = systems.plan.pairs)
    systems.coreRank[] = length(compressed.Λhost)
    return factor, compressed, zero(σ)
end

# The number of eigenvalues of A below σ, certified where it can be
# (`_inertiaCount`). Compiled for the systems that arrive and never
# inferred for a caller's (as `Quadratic{T}`'s constructor, developer notes
# §9, "Compile time"): its factorizations and compressions, inferred again
# at every call site of a caller whose frames the compiler does not cache,
# took a direct solve's setup from 19 to 100 s to infer for a quadratic of
# a type not known (§6, "Certified counts").
function _countBelow(systems::_ShiftedSystems, σ)::_Count
    count = Base.inferencebarrier(_countBelowAt)
    return _tallied(systems, count(systems, σ)::_Count)
end

# A count of `systems`, its bordered matrices formed again added to theirs.
function _tallied(systems::_ShiftedSystems, c::_Count)::_Count
    systems.reformations[] += c.reformed
    return c
end

function _countBelowAt(systems::_ShiftedSystems, σ)::_Count
    systems.rules === nothing || return _ruleCountBelow(systems, σ)
    _, compressed, σᵦ = _shifted(systems, σ,
                                 _subWorkspace(systems.workspace, :count))
    return _inertiaCount(compressed, σᵦ, _threshold(systems),
                         systems.workspace; pivot = _pivot(systems))
end

# The bordered system of `compressed` (from the factorization `factor`) at
# the shift σᵦ, for solving at the shift σ; with rule parts, the coupled
# system (src/rules/coupled.jl).
function _solvingSystem(systems::_ShiftedSystems, factor, compressed, σᵦ,
                        σ)::Union{_BorderedSystem, _CoupledSystem}
    systems.rules === nothing ||
        return _coupledSystem(systems, factor, compressed, σᵦ, σ,
                              systems.workspace)
    return _borderedSystem(compressed, σᵦ, _threshold(systems),
                           systems.workspace; pivot = _pivot(systems))
end

# A's structure at the shift σ (`_Structure`), for a count and for solves
# there: the factorization and the compression (`_shifted`, in `workspace`)
# and the system for solving (`_solvingSystem`).
function _structureAt(systems::_ShiftedSystems, σ,
                      workspace::Workspace = systems.workspace)::_Structure
    factor, compressed, σᵦ = _shifted(systems, σ, workspace)
    return _Structure(factor, compressed,
                      _solvingSystem(systems, factor, compressed, σᵦ, σ))
end

# The structure at σ, or nothing where there is none: with rule parts,
# where a rule block is singular at σ and its factorization's solve throws
# a SingularException.
function _structureOrNothing(systems::_ShiftedSystems,
                             σ)::Union{Nothing, _Structure}
    factor, compressed, σᵦ = _shifted(systems, σ)
    system = try
        _solvingSystem(systems, factor, compressed, σᵦ, σ)
    catch err
        err isa SingularException || rethrow()
        return nothing
    end
    return _Structure(factor, compressed, system)
end

# The number of A's eigenvalues below a structure's shift, the solve
# (A − σ)X = rhs through it, and that solve's element type.
_inertiaCount(structure::_Structure)::_Count =
    _inertiaCount(structure.compressed, structure.system)
_shiftedSolve!(X, structure::_Structure, q, rhs, offsets::Bool,
               workspace::Workspace; again...)::AbstractMatrix =
    _shiftedSolve!(X, structure.factor, structure.compressed,
                   structure.system, q, rhs, offsets, workspace; again...)
_shiftedEltype(structure::_Structure, rhs)::Type =
    _shiftedEltype(structure.factor, structure.compressed, rhs)

# (A − σ)X = rhs into X (which must not alias rhs) through the bordered
# system of `compressed` at the shift, with the groups' offsets β when
# `offsets` (solve(q)): right-hand sides go into the factor basis by T⁻¹ and
# solutions come back by T⁻ᴴ, both in workspace storage. (`again`: see
# `_borderedSolve!`.)
function _shiftedSolve!(X, factor, compressed, system, q, rhs, offsets::Bool,
                        workspace::Workspace; again...)::AbstractMatrix
    factor === nothing &&
        return _borderedSolve!(X, compressed, system, rhs, offsets, workspace;
                               again...)
    Z = _transform!(_scratch(workspace, :factorBasisRhs, rhs,
                             _transformEltype(factor, rhs), size(rhs)...),
                    factor, q.pointwise, rhs, :inverse, workspace)
    Zsolution = _scratch(workspace, :factorBasisSolution, Z,
                         _solveEltype(compressed, Z), size(Z)...)
    return _transform!(X, factor, q.pointwise,
                       _borderedSolve!(Zsolution, compressed, system, Z,
                                       offsets, workspace; again...),
                       :inverseAdjoint, workspace)
end

# The element types of a bordered solve and of a shifted solve with the
# right-hand side `rhs`.
_solveEltype(compressed::_Compressed, T::Type)::Type =
    promote_type(T, eltype(compressed.prototype))
_solveEltype(compressed::_Compressed, rhs::AbstractArray)::Type =
    _solveEltype(compressed, eltype(rhs))
_shiftedEltype(factor, compressed, rhs)::Type =
    factor === nothing ? _solveEltype(compressed, rhs) :
    _transformEltype(factor,
                     _solveEltype(compressed, _transformEltype(factor, rhs)))

# The initial bracket of λ_min. Below: Weyl, min dᵢ − max(0, −min Λ)·‖U‖²
# (`_reachBelow`), with Gershgorin for D + Ξ in place of min dᵢ where P is
# factored at each shift. Above: the smallest Rayleigh quotient of a
# coordinate vector, dᵢ + (UΛUᴴ)ᵢᵢ (Ξ has no diagonal), and, where the
# compression holds at every shift, by interlacing the (1 + p₊)-th smallest
# dᵢ, p₊ the number of positive Λᵢ. With equalities the bracket is that of A
# on S's directions: the lower end stands (a restriction's least eigenvalue
# is no smaller), a coordinate vector is no direction of S, and the
# interlacing bound holds with the equalities' columns among the positive
# ones, as they are (Λ = ∞); where the compression does not hold at every
# shift, ‖A‖'s bound is the upper end.
function _bracket(systems::_ShiftedSystems)::Tuple{Real, Real}
    q = systems.q
    RealT = real(eltype(q))
    systems.rules === nothing || return _ruleBracket(systems)
    if systems.fixed !== nothing
        compressed = last(systems.fixed)
        (; d, Λhost) = compressed
        lo = minimum(d) - _reachBelow(compressed)
        hi = _hasHardColumns(compressed) ? systems.normA :
             minimum(d .+ _factorDiagonal(compressed))
        positiveCore = count(>(0), Λhost)
        positiveCore < q.n && (hi = min(hi, _kthSmallest(d, positiveCore + 1)))
        return lo, hi
    end
    raw = _compress(q, systems.method.coreTolerance)
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) : q.D.diag
    lo = minimum(d .- _couplingRadii(q)) - _reachBelow(raw)
    hi = _hasHardColumns(raw) ? systems.normA :
         minimum(d .+ _factorDiagonal(raw))
    return lo, hi
end

# How far a compression's factored part may reach below zero:
# max(0, −min Λ)·‖U‖² (zero, whatever ‖U‖, for a part that is not negative).
function _reachBelow(compressed::_Compressed{RealT})::RealT where {RealT}
    least = minimum(compressed.Λhost; init = zero(RealT))
    return iszero(least) ? least : -least * _normU²(compressed)
end
