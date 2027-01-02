# The direct methods with rule parts (developer notes §11): solves, counts
# and the minimum eigenvalue of a quadratic whose rule blocks are coupled to
# the package's parts, from the rules' own factorizations. The types
# (_RuleBase, _RuleBlockSystem, _CoupledSystem) are in src/types/.
#
# With the package side y split at the shift σ into the small set S and the
# rest S̄ as in §6, in the factor basis z = Tᴴy of its pointwise part, and a
# rule block x with R(ϑ) coupled to z through Ξ̃ = ΞT⁻ᴴ (on the rule's ports,
# R(ϑ) = ΦᴴϑΦ), eliminating z_S̄ and then x from §6's H gives
#
#     ϑ_eff = ϑ + D_x − Ξ̃_S̄ D_S̄⁻¹ Ξ̃_S̄ᴴ          (per pixel: the closure)
#     W = [Φᴴ Ξ̃_S,  U_x − Φᴴ Ξ̃_S̄ D_S̄⁻¹ Ũ_S̄]
#     B(σ) = B₀(σ) − Wᴴ (R(ϑ_eff) − σ)⁻¹ W,
#
# with B₀ the package's bordered system of §6, and by Haynsworth
#
#     #{eigenvalues of A below σ}
#         = #{i ∈ S̄: dᵢ < σ} + Σᵣ i₋(R(ϑ_eff) − σ) + i₋(B(σ)) − i₊(Λ).
#
# Each package component touches one pixel of one rule (the structure checks
# it), so Ξ̃ is computed with one vector per rule port, gⱼ = Σᵢ Ξ[(j,i), :]ᴴ
# mapped by T⁻¹, and the per-pixel sums over the coordinates of the touching
# components are gathers through each rule's index matrix (`touching`).
# Rule coordinates are kept out of the package's partition and bordered
# system by an infinite diagonal there: |dᵢ − σ| exceeds every threshold and
# 1/(dᵢ − σ) = 0.

# =============================================================================
# The shifted systems
# =============================================================================

# The shifted systems of a quadratic with rule parts (`_ShiftedSystems`): the
# package side's pairs and groups on them as without rules, the couplings to
# the rules as vectors, the scales, and the package's compression when it
# holds at every shift. `norms`, each rule term's norms that no parameter
# changes (`_RuleNorms`), from a caller that holds them; formed here
# otherwise. Throws when the parts do not compose or a rule has no
# factorization.
function _ruleShiftedSystems(q::Quadratic{T}, method, workspace::Workspace,
                             plan::BlockPlan; norms = nothing
                             )::_ShiftedSystems where {T}
    RealT = real(T)
    _checkComposable(q, "the direct methods")
    pairs = q.pointwise === nothing ? nothing : _pairEigen(q, workspace)
    onPairs = q.pointwise === nothing ? nothing :
              _groupsOnPairs(q, pairs, workspace)
    scale = _pointwiseNorm(q)
    # The rules' norms that no parameter changes, once for the call (or the
    # caller's, a Lagrangian's): for ‖A‖, the scale, and each shift's rule
    # solves (`_ruleSolveError`).
    norms === nothing && (norms = _keptRuleNorms(q))
    ruleNorms = _ruleNorms(q, norms)
    normA = _normBound(q, scale, ruleNorms; norms)
    ruleScale = maximum(ruleNorms)
    dMax = max(scale, ruleScale)
    dMax > 0 || (dMax = normA)
    factorizationError = Ref(0.0)
    coreRank = Ref(-1)
    base = _ruleBase(q, method, workspace, pairs, onPairs, normA, scale,
                     factorizationError, coreRank, norms, ruleNorms)
    _checkCountable(q, method, base)
    return _ShiftedSystems(q, method, workspace, pairs, onPairs, nothing,
                           normA, scale, dMax, factorizationError, coreRank,
                           base, plan)
end

# What does not depend on the shift: the rule rows and their mask, the
# coupling vectors, the rule blocks' rows of D, the package's compression
# when it holds at every shift, the rules' kept norms `norms`, the blocks'
# sizes from their bounds `ruleNorms`, and the rows that keep reduced
# parameters proper (`_forcedRows`).
function _ruleBase(q::Quadratic{T}, method, workspace::Workspace, pairs,
                   onPairs, normA, scale, factorizationError, coreRank,
                   norms::Vector{_RuleNorms},
                   ruleNorms::Vector)::_RuleBase where {T}
    RealT = real(T)
    structure = q.ruleStructure
    rows = [blockRange(q.layout, _termBlock(term, "the direct methods"))
            for term in q.rules]
    mask = fill!(similar(_prototype(q), Bool, q.n), false)
    foreach(range -> fill!(view(mask, range), true), rows)
    # One column per (rule, port) that receives couplings: gⱼ[k] = a, the
    # entry A[k, (j, pixel)] of each coupling at its package coordinate k
    # (per port row for a realified rule).
    columnOf = sort!(unique([(r, _portRealFic(q, position))
                             for (position, (_, r, _, _)) in
                             enumerate(structure.ruleCouplings)]))
    G = fill!(similar(_prototype(q), T, q.n, length(columnOf)), 0)
    for (position, (_, r, _, _)) in enumerate(structure.ruleCouplings)
        (packageSide, _), ξ, conjugated = _portEntries(q, position)
        column = findfirst(==((r, _portRealFic(q, position))), columnOf)
        if conjugated
            view(G, packageSide, column) .+= conj.(ξ)
        else
            view(G, packageSide, column) .+= ξ
        end
    end
    diagonals = q.D === nothing ? nothing :
                [q.D.diag[range] for range in rows]
    sizes = Float64.(ruleNorms)
    diagonals === nothing || (sizes .+= Float64.(_maxAbs.(diagonals)))
    fixedPackage = nothing
    if q.pointwise === nothing || _shiftInvariant(q)
        factor = q.pointwise === nothing ? nothing :
                 _factorPointwise(q, zero(RealT), method.pointwise; pairs,
                                  workspace)
        factor === nothing ||
            (factorizationError[] = max(factorizationError[],
                                        factor.backwardError))
        compressed = _ruleCompression(q, method, factor, mask, normA, scale,
                                      onPairs, workspace)
        coreRank[] = length(compressed.Λhost)
        fixedPackage = (factor, compressed)
    end
    return _RuleBase(rows, mask, G, columnOf, diagonals, fixedPackage, norms,
                     sizes, _forcedRows(q))
end

# The compression of q's factor groups beside the package's diagonal (in the
# factor basis of its pointwise part when there is one), with an infinite
# diagonal on the rule rows, which keeps them out of the package's partition
# and eliminations.
function _ruleCompression(q::Quadratic{T}, method, factor, mask, normA,
                          scale, onPairs,
                          workspace::Workspace)::_Compressed where {T}
    RealT = real(T)
    dMax = scale > 0 ? scale : normA
    if factor === nothing
        d = _scratch(workspace, :ruleDiagonal, _prototype(q), RealT, q.n)
        q.D === nothing ? fill!(d, 0) : copyto!(d, q.D.diag)
        d .= ifelse.(mask, RealT(Inf), d)
        like = q.lowRank === nothing ? _prototype(q) : first(q.lowRank).U
        return _compress(q.layout, d, q.lowRank, scale, method.coreTolerance,
                         _zerosLike(like, T, q.n, 0); normA, dMax)
    end
    factor.d .= ifelse.(mask, RealT(Inf), factor.d)
    return _compress(q, method.coreTolerance, factor, normA, scale, onPairs,
                     workspace)
end

# The structure at the shift σ (`_shifted`) with rule parts: the package's
# factorization and compression (shifted, so that its bordered systems take
# σᵦ = 0, unless they hold at every shift and take σ).
function _shiftedRules(systems::_ShiftedSystems, σ,
                       workspace::Workspace
                       )::Tuple{Union{Nothing, _PointwiseFactor}, _Compressed,
                                Real}
    base = systems.rules
    base.fixedPackage === nothing || return (base.fixedPackage..., σ)
    (; q, method) = systems
    factor = _factorPointwise(q, σ, method.pointwise; pairs = systems.pairs,
                              workspace)
    systems.factorizationError[] = max(systems.factorizationError[],
                                       factor.backwardError)
    compressed = _ruleCompression(q, method, factor, base.mask, systems.normA,
                                  systems.scale, systems.onPairs, workspace)
    systems.coreRank[] = length(compressed.Λhost)
    return factor, compressed, zero(σ)
end

# The number of eigenvalues of A below σ, with rule parts. Where a rule
# block is singular at σ, exactly, the elimination has no count there (its
# factorization's solve throws a SingularException), and the count is that of
# the nearest shift below σ at which it has one: `_shiftNudge` lower, then
# twice that, and so on (developer notes §11, "A rule block singular at the
# shift"). Throws the SingularException when ten such shifts have none.
# `search`: the count steers that search (`_steeringCount!`).
_ruleCountBelow(systems::_ShiftedSystems, σ;
                search::Union{Nothing, _RuleSearch} = nothing)::_Count =
    first(_ruleCountAt(systems, σ; search))

# That count with the shift at which it was taken.
function _ruleCountAt(systems::_ShiftedSystems, σ;
                      search::Union{Nothing, _RuleSearch} = nothing
                      )::Tuple{_Count, Real}
    atZero = iszero(σ)
    work = _subWorkspace(systems.workspace, :count)
    step = _shiftNudge(systems, σ)
    for attempt in 1:10
        factor, compressed, σᵦ = _shiftedRules(systems, σ, work)
        try
            system = _coupledSystem(systems, factor, compressed, σᵦ, σ, work)
            count = search === nothing ? _inertiaCount(compressed, system) :
                    _steeringCount!(search, compressed, system, σ; atZero)
            return count, σ
        catch err
            err isa SingularException || rethrow()
        end
        σ -= step
        step *= 2
    end
    throw(SingularException(0))
end

# The step by which a count leaves a shift σ where a rule block is singular:
# four units of rounding of the larger of |σ| and d_max, the least that
# moves σ whatever its size.
_shiftNudge(systems::_ShiftedSystems, σ)::Real =
    4 * eps(typeof(σ)) * max(abs(σ), oftype(σ, systems.dMax))

# The partition of the package's coordinates into S and S̄ at the shift σᵦ of
# its compression, with rule parts: by the package's threshold, the rows a
# realification forces into S among them (`_forcedAt`).
function _rulePartition(systems::_ShiftedSystems, compressed::_Compressed,
                        σᵦ)::_Partition
    forced = _forcedAt(systems)
    return _partition(compressed, σᵦ, _packageThreshold(systems);
                      forced = forced === nothing ? nothing : forced.rows,
                      pivot = _pivot(systems))
end

# The threshold of the package's small set: relative to the package's own
# scale, the row-sum bound on ‖D + Ξ‖ (d_max when it is zero), not to the
# rules', so that a large rule does not move package coordinates into S.
_packageThreshold(systems::_ShiftedSystems)::Real =
    systems.method.smallDiagonal *
    (systems.scale > 0 ? systems.scale : systems.dMax)

# =============================================================================
# The coupled bordered system
# =============================================================================

# The bordered system of A − σ with rule parts, at the package's structure
# (factor, compressed, σᵦ) for the shift σ, in `workspace` (see
# _CoupledSystem): the package's B₀, the rule blocks' reduced parameters and
# factorizations, their borders and solves, and B.
function _coupledSystem(systems::_ShiftedSystems, factor, compressed, σᵦ, σ,
                        workspace::Workspace)::_CoupledSystem
    (; q) = systems
    base = systems.rules
    T, RealT = eltype(q), real(eltype(q))
    forced = _forcedAt(systems)
    part = _rulePartition(systems, compressed, σᵦ)
    package = _borderedSystem(compressed, σᵦ, part, workspace)
    n = q.n
    s, p = length(part.S), length(compressed.Λhost)
    # The inverse diagonal (0 on S and the rule rows), the coupling vectors in
    # the factor basis and the stacked factor groups, padded with a zero row
    # for the sentinel n + 1 of the gathers.
    inverse = _padded(workspace, :ruleInverse, package.inverseDiagonal)
    V = base.couplingColumns
    if factor !== nothing && size(V, 2) > 0
        V = _transform!(_scratch(workspace, :ruleVectors, V,
                                 _transformEltype(factor, V), size(V)...),
                        factor, q.pointwise, V, :inverse, workspace)
    end
    Vpad = _padded(workspace, :ruleVectorsPadded, V)
    TU = eltype(compressed.prototype)
    Upad = fill!(_scratch(workspace, :ruleGroups, compressed.prototype, TU,
                          n + 1, p), 0)
    p > 0 && _factorTimes!(view(Upad, 1:n, :), compressed,
                           Matrix{TU}(I, p, p))
    Shost = Array(part.S)

    blocks = map(enumerate(q.rules)) do (r, term)
        rows = base.rows[r]
        realFic = _ruleRealFic(term.rule)
        columns, ports = _ruleColumns(base, r)
        K = q.ruleStructure.touching[r]
        ϑ = _reducedParameter(q, base, r, Vpad, inverse;
                              keptProper = forced !== nothing &&
                                           forced.rules[r])
        F = _factorsAt(term.rule, ϑ) ?
            ruleFactorization(term.rule, ϑ, σ) :
            _krylovRuleSolve(term.rule, ϑ, σ, systems.method,
                             _subWorkspace(workspace, (:ruleSolve, r)))
        # W = [Φᴴ Ξ̃_S, U_x − Φᴴ Ξ̃_S̄ D_S̄⁻¹ Ũ_S̄], port by port (the
        # columns of S, then of the groups: each a range of W of its own).
        TW = promote_type(T, TU, eltype(Vpad))
        W = fill!(_scratch(workspace, (:ruleBorder, r), _prototype(q), TW,
                           length(rows), s + p), 0)
        pixels = length(rows) ÷ realFic
        s > 0 && _addRealFicAdjoints!(view(W, :, 1:s), term.rule, columns,
                                      ports, 1) do c        # Ξ̃_S
            _smallSetPorts(q.ruleStructure.pixelOf[r], Vpad, c, Shost, pixels,
                           W)
        end
        p > 0 && _addRealFicAdjoints!(view(W, :, s+1:s+p), term.rule,
                                      columns, ports, -1) do c
            _pixelRowSums(K, view(Vpad, :, c), inverse, Upad)  # Ξ̃_S̄D_S̄⁻¹Ũ_S̄
        end
        p > 0 && (view(W, :, s+1:s+p) .+= view(Upad, rows, :))
        Z = _scratch(workspace, (:ruleBorderSolve, r), W, TW, size(W)...)
        s + p > 0 && ldiv!(Z, F, W)
        _RuleBlockSystem(r, rows, term.rule, ϑ, F, W, Z, columns, ports, K,
                         q.ruleStructure.pixelOf[r])
    end

    # B = B₀ − Σᵣ WᵣᴴZᵣ, from B₀ without its equilibration (powers of two:
    # exact), equilibrated again.
    B = package.B ./ (package.equilibration .* transpose(package.equilibration))
    B = Matrix{promote_type(eltype(B), mapreduce(block -> eltype(block.Z),
                                                 promote_type, blocks;
                                                 init = eltype(B)))}(B)
    for block in blocks
        s + p > 0 || break
        correction = _onHost(multiply(block.W', block.Z))
        B .-= (correction .+ correction') ./ 2
    end
    equilibration = _equilibration(B, s)
    B .= equilibration .* B .* transpose(equilibration)
    counted = !any(block -> block.factorization isa _KrylovRuleSolve,
                   blocks)
    negativeRules = !counted ? 0 :
        sum(block -> ruleInertia(block.factorization)[2], blocks; init = 0)
    perturbed = sum(block -> perturbedPivots(block.factorization), blocks;
                    init = 0)
    solveErrors = Float64[_ruleSolveError(q, block, σ,
                                          base.norms[block.index])
                          for block in blocks]
    systems.factorizationError[] = maximum(
        solveErrors; init = systems.factorizationError[])
    errors = !counted ? Float64[] :
             Float64[_ruleBlockError(q, base, block, Vpad, inverse, σ, β)
                     for (block, β) in zip(blocks, solveErrors)]
    return _CoupledSystem(package, part, blocks, Vpad, B, equilibration,
                          negativeRules, perturbed, counted, errors,
                          _noFactorization())
end

# The direct solve's setup with rule parts (`_directSetup`): the coupled
# system at σ = 0, its count of negative eigenvalues, and the status from the
# counts at ±window, as without rules. A rule factorization that perturbed
# pivots solves but does not count: the setup then has no count, and the
# status certifies nothing.
function _ruleDirectSetup(method::DirectSolve, systems::_ShiftedSystems,
                          factor, compressed::_Compressed)::_DirectSetup
    RealT = real(eltype(systems.q))
    system = try
        _coupledSystem(systems, factor, compressed, zero(RealT), zero(RealT),
                       systems.workspace)
    catch err
        err isa SingularException || rethrow()
        nothing
    end
    # A rule block singular at 0 after its eliminations: this elimination
    # has no system, so the setup has none, solves nothing and counts
    # nothing, and its solves report the breakdown (`:singular`).
    system === nothing &&
        return _DirectSetup(systems, factor, compressed,
                            _rulePartition(systems, compressed, zero(RealT)),
                            nothing, nothing, :singular)
    if !system.counted || system.perturbed > 0
        negativeCount, status = nothing, :converged
    else
        atZero = _tallied(systems, _inertiaCount(compressed, system))
        window = method.singularTolerance * systems.dMax
        negativeCount, status =
            method.statusCounts ?
            _solveStatus(atZero, σ -> _countBelow(systems, σ), window) :
            (_certainValue(atZero), :converged)
    end
    return _DirectSetup(systems, factor, compressed, system.partition, system,
                        negativeCount, status)
end

# The initial bracket of λ_min with rule parts: −‖A‖ below (normBound, an
# estimate where a rule gives no bounds; bisection widens a bound that a count
# refutes), and above the smallest Rayleigh quotient among the package's
# coordinate vectors, dᵢ + (UCUᴴ)ᵢᵢ (couplings and rules have no diagonal
# there), and that of one random vector (from a fixed seed: others moved the
# bisection by a twentieth of a step at most; developer notes §11).
function _ruleBracket(systems::_ShiftedSystems)::Tuple{Real, Real}
    q = systems.q
    T, RealT = eltype(q), real(eltype(q))
    lo = -systems.normA
    x = _randomBlock(Xoshiro(23), _prototype(q), T, q.n, 1)
    hi = _rayleighQuotient(x ./ norm(x), applyA(q, x ./ norm(x)))
    package = .!systems.rules.mask
    if any(package)
        compressed = _compress(q, systems.method.coreTolerance)
        diagonal = compressed.d .+ (isempty(compressed.Λhost) ?
                                    zero(RealT) : _factorDiagonal(compressed))
        hi = min(hi, minimum(ifelse.(package, diagonal, RealT(Inf))))
    end
    return RealT(lo), RealT(hi)
end

# The columns of the coupling vectors that are rule r's, and their ports.
function _ruleColumns(base::_RuleBase, r::Integer)::Tuple
    columns = [c for (c, (rr, _)) in enumerate(base.columnOf) if rr == r]
    ports = [port for (rr, port) in base.columnOf if rr == r]
    return columns, ports
end

# The reduced parameter ϑ_eff of rule r: its parameter with its block's rows
# of D and, for each pair of ports (j, l) the eliminations touch, the Schur
# update −Ξ̃ⱼ D_S̄⁻¹ Ξ̃ₗᴴ per pixel, from the padded coupling vectors in the
# factor basis and the padded inverse diagonal (0 on S and the rule rows).
# For a realified rule the updates are per pair of port rows, converted
# per pair of ports into ΔΘ and ΔK (`_absorbRealFicPairs!`), ΔK dropped at
# the proper pixels (developer notes §11, "Properness is structural"), and at
# every pixel where `keptProper`: the forced rows (`_forcedRows`) are in the
# small set, so every elimination left is proper.
function _reducedParameter(q::Quadratic, base::_RuleBase, r::Integer, Vpad,
                           inverse; keptProper::Bool = false)::Any
    term = q.rules[r]
    columns, ports = _ruleColumns(base, r)
    K = q.ruleStructure.touching[r]
    ϑ = copy(term.ϑ)
    base.diagonals === nothing ||
        _absorbDiagonal!(ϑ, term.rule, base.diagonals[r])
    update(j, l) = (cj = columns[findfirst(==(j), ports)];
                    cl = columns[findfirst(==(l), ports)];
                    _pixelSums(K, view(Vpad, :, cj), view(Vpad, :, cl),
                               inverse, -1))
    if _ruleRealFic(term.rule) == 1
        for (j, l) in q.ruleStructure.portPairs[r]
            absorb!(ϑ, j, l, update(j, l))
        end
        return ϑ
    end
    return _absorbRealFicPairs!(ϑ, term.rule, q.ruleStructure.portPairs[r],
                                update,
                                keptProper ? true :
                                q.ruleStructure.properPixels[r])
end

# The reduced parameters of every rule block at the shift σ, without the
# rules' factorizations or the border: what the two-path Davidson's
# reduced-operator preconditioner takes (src/rules/davidson.jl).
function _reducedParameters(systems::_ShiftedSystems, σ,
                            workspace::Workspace)::Vector
    (; q) = systems
    base = systems.rules
    RealT = real(eltype(q))
    factor, compressed, σᵦ = _shiftedRules(systems, σ, workspace)
    part = _partition(compressed, σᵦ, _packageThreshold(systems);
                      pivot = _pivot(systems))
    inverseDiagonal = ifelse.(part.small, zero(RealT),
                              inv.(compressed.d .- RealT(σᵦ)))
    inverse = _padded(workspace, :reducedInverse, inverseDiagonal)
    V = base.couplingColumns
    if factor !== nothing && size(V, 2) > 0
        V = _transform!(_scratch(workspace, :reducedVectors, V,
                                 _transformEltype(factor, V), size(V)...),
                        factor, q.pointwise, V, :inverse, workspace)
    end
    Vpad = _padded(workspace, :reducedVectorsPadded, V)
    return [_reducedParameter(q, base, r, Vpad, inverse)
            for r in eachindex(q.rules)]
end

# The number of eigenvalues of A below the shift of a coupled system, by
# Haynsworth: the package's negative pivots on S̄, the rules' negative
# eigenvalues at their reduced parameters, those of B, less i₊(Λ). A count
# from a factorization that perturbed pivots is that of a nearby matrix and
# certifies nothing: it throws.
#
# The count is certified for every error that the rules' factorizations may
# have made, ηᵣ on R(ϑ_eff) − σ (`errors`; developer notes §6, "A count
# beside rule parts"). A rule's own count holds where its block is farther
# from singular than that, ηᵣ‖(R(ϑ_eff) − σ)⁻¹‖ at most a half as in
# `_certified`; B's inertia is then certified as a bordered system's
# (`_negativeInertia`) for the matrix of its pieces, each rule block's WᴴZ
# among them, and for what the errors do to Z (`_coupledFormation`). Where a
# rule block is too near singular, the count is its value and nothing
# bounds it.
#   steering: the count that a search steers by, which takes the rules'
#     factorizations as exact: no more solves, and certain up to the
#     eigenvalue as the search needs it, but no certificate (`_RuleSearch`).
function _inertiaCount(compressed::_Compressed, system::_CoupledSystem;
                       steering::Bool = false)::_Count
    system.counted || throw(RuleUnsupportedError(
        "counts", "a rule block solved by MINRES (its rule has no " *
        "factorization) gives no count"))
    system.perturbed == 0 || throw(RuleUnsupportedError(
        "counts", "a rule's factorization perturbed $(system.perturbed) " *
        "pivots, so its inertia is that of a nearby matrix and certifies " *
        "nothing; the solves still hold"))
    offset = system.package.negativeRest + system.negativeRules -
             count(>(0), compressed.Λhost)
    relative = steering ? Float64[] :
               system.errors .* _ruleInverseNorm.(system.rules)
    if !all(<=(1 / 2), relative)
        value = isempty(system.B) ? 0 : _negativeInertia(system.B).value
        return _Count(value + offset, 0, length(compressed.d))
    end
    isempty(system.B) && return _Count(offset)
    return _offsetCount(_negativeInertia(system.B,
                                         _coupledFormation(system, relative),
                                         system.equilibration), offset)
end

# The pieces of a coupled system's B before its equilibration
# (`_Formation`): the package's B₀, and each rule block's (WᴴZ + ZᴴW)/2
# taken off it over all of B's rows; and what the error ηᵣ of its
# factorization does to that. Each column of Z solves with R(ϑ_eff) − σ + Δ,
# ‖Δ‖ ≤ ηᵣ, and so WᴴZ is off by Z*ᴴΔZ, Z* the exact solves, entry (i, j)
# by at most ηᵣ‖zᵢ‖‖zⱼ‖/(1 − ηᵣ‖(R(ϑ_eff) − σ)⁻¹‖): the lengths of Z's
# columns and that factor, `relative` the products ηᵣ‖(R(ϑ_eff) − σ)⁻¹‖;
# none of it where `relative` is empty (a count that steers).
function _coupledFormation(system::_CoupledSystem,
                           relative::Vector{Float64})::_Formation
    f = system.package.formation
    rows = 1:size(system.B, 1)
    products = Any[f.products;
                   [(block.W, block.Z, rows) for block in system.rules]]
    solveErrors = Any[(vec(_onHost(sqrt.(sum(abs2, block.Z; dims = 1)))),
                       η / (1 - ρ))
                      for (block, η, ρ) in zip(system.rules, system.errors,
                                               relative)]
    return _Formation(f.compressed, f.σ, f.small, f.loose, f.S, f.dS, f.terms,
                      products, f.workspace, f.runs, solveErrors)
end

# The two halves of a solve (A − σ)X = rhs (`_borderedSolve!`) through a
# coupled system, in the factor basis of the package's pointwise part:
# eliminate S̄, reduce each rule block's right-hand side and solve with its
# factorization, and solve the small system B for (z_S, η), which the first
# returns with the rule blocks' solves; then back-substitute x, and z_S̄
# pointwise.
function _smallSolution!(X::AbstractMatrix, compressed::_Compressed,
                         system::_CoupledSystem, rhs::AbstractMatrix,
                         offsets::Union{Bool, AbstractMatrix},
                         workspace::Workspace)::Tuple{Matrix, Any}
    (; package, vectors, B) = system
    (; inverseDiagonal, S) = package
    X .= inverseDiagonal .* rhs                 # D_S̄⁻¹ rhs_S̄, zero elsewhere
    Xpad = _padded(workspace, :ruleSolvePadded, X)
    smallRhs = _smallRightHandSide(X, compressed, S, eltype(B), rhs, offsets)
    # Each rule block's reduced right-hand side, rhs_x − Φᴴ Ξ̃_S̄ D_S̄⁻¹ rhs_S̄,
    # and its solve.
    solves = map(system.rules) do block
        g = copy(_rowView(rhs, block.rows))
        _addRealFicAdjoints!(g, block.rule, block.columns, block.ports,
                             -1) do c
            _pixelRowSums(block.touching, view(vectors, :, c), nothing, Xpad)
        end
        Y = similar(g, promote_type(eltype(g), eltype(block.Z)))
        ldiv!(Y, block.factorization, g)
        isempty(smallRhs) || (smallRhs .-= _onHost(multiply(block.W', Y)))
        Y
    end
    return isempty(smallRhs) ? smallRhs : _smallSolve(system, smallRhs), solves
end
function _fromSmallSolution!(X::AbstractMatrix, compressed::_Compressed,
                             system::_CoupledSystem, ω::Matrix, solves,
                             workspace::Workspace)::AbstractMatrix
    (; package, vectors) = system
    (; inverseDiagonal, S) = package
    s, p = length(S), length(compressed.Λhost)
    ωDevice = _onDeviceOf(X, ω)
    for (block, Y) in zip(system.rules, solves)
        s + p > 0 && multiply!(Y, block.Z, ωDevice, -1, true)  # x = Y − Zω
        _rowView(X, block.rows) .= Y
        # z_S̄ −= D_S̄⁻¹ Ξ̃_S̄ᴴ Φx: vⱼ[k] (Lⱼx)[pixel(k)] at each coordinate.
        _eachRealFicValues(block.rule, block.columns, block.ports,
                           Y) do c, Px
            X .-= inverseDiagonal .* view(vectors, 1:size(X, 1), c) .*
                  _rowView(Px, block.pixelOf)
        end
    end
    if p > 0
        correction = _scratch(workspace, :factorTimes, X,
                              promote_type(eltype(compressed.prototype),
                                           eltype(ω)), size(X)...)
        X .-= inverseDiagonal .*
              _factorTimes!(correction, compressed, ω[s+1:s+p, :])
    end
    s > 0 && (view(X, S, :) .+= _onDeviceOf(X, ω[1:s, :]))
    return X
end

# =============================================================================
# Helpers
# =============================================================================

# The counting methods (DirectEigen, InertiaCount) need every rule's
# factorization at its reduced parameter: throws for a rule without one,
# which the direct solve takes through MINRES instead
# (src/rules/iterative.jl), and for a complex rule that factors proper
# parameters only where its reduced parameter is improper and the forced
# rows (`_forcedRows`) cannot keep it proper, or would exceed the method's
# ruleSchurLimit. Called wherever shifted systems are built for a method,
# with their base, from the quadratic or from a solve's.
function _checkCountable(q::Quadratic, method, base::_RuleBase)::Nothing
    method isa Union{DirectEigen, InertiaCount} || return nothing
    forced = base.forced
    products = "check definiteness by products: SplitLanczos and " *
               "PreconditionedLanczos bound λ_min below, TwoPathDavidson " *
               "finds a negative eigenvalue"
    for (r, term) in enumerate(q.rules)
        hasRuleFactorization(term.rule) || throw(RuleUnsupportedError(
            nameof(typeof(method)) |> string,
            "the rule on $(_blocksName(term)) " *
            "($(_ruleName(term.rule))) provides no factorization; the " *
            "direct counts need one. Solve with DirectSolve (it then " *
            "eliminates the package side and solves the rule block by " *
            "preconditioned MINRES), and $products but certifies no " *
            "definiteness"))
        _factorsEverywhere(q, r) && continue
        kept = forced !== nothing && forced.rules[r]
        kept && forced.count <= method.ruleSchurLimit && continue
        throw(RuleUnsupportedError(
            nameof(typeof(method)) |> string,
            "the complex rule on $(_blocksName(term)) " *
            "($(_ruleName(term.rule))) factors proper parameters only " *
            "(hasImproperFactorization is false), and " *
            (kept ?
             "real coordinates, or complex ones whose eliminations are " *
             "improper, touch it: to keep its reduced parameter proper the " *
             "counts keep their rows in the dense bordered system, " *
             "$(forced.count) of them with those of any other such rule, " *
             "above ruleSchurLimit = $(method.ruleSchurLimit). Raise " *
             "ruleSchurLimit to count (a dense system of that order and " *
             "more), or $products" :
             "its own parameter or its block's diagonal is improper (an " *
             "improper part, or a diagonal that differs between a pixel's " *
             "two rows), so its reduced parameter is improper at every " *
             "shift; the counts need a factorization there. Solve with " *
             "DirectSolve (it solves the rule block by MINRES there), and " *
             products)))
    end
    return nothing
end

# The name of a rule's type for messages: the user's rule's, for a
# realified one.
_ruleName(rule::RulePart)::Symbol = nameof(typeof(rule))
_ruleName(rule::_RealifiedRule)::Symbol = nameof(typeof(rule.rule))

# A vector or matrix with a zero row appended, in workspace storage: the
# target of gathers through the sentinel index n + 1.
function _padded(workspace::Workspace, role, X::AbstractVecOrMat
                 )::AbstractVecOrMat
    n = size(X, 1)
    padded = X isa AbstractVector ?
             _scratch(workspace, role, X, eltype(X), n + 1) :
             _scratch(workspace, role, X, eltype(X), n + 1, size(X, 2))
    copyto!(_rowView(padded, 1:n), X)
    fill!(_rowView(padded, n+1:n+1), 0)
    return padded
end

# Per pixel i, α Σ_w conj(a[K[i, w]]) b[K[i, w]] w[K[i, w]] over the row i of
# the index matrix K (sentinel entries hit the zero row): the sum over the
# coordinates of the components that touch each pixel, as one broadcast per
# column of K that reads through views of the gathered entries (a gather per
# operand was an array and a launch each). `weights` is a padded vector, or
# nothing for ones.
function _pixelSums(K::AbstractMatrix, a::AbstractVector, b::AbstractVector,
                    weights, α::Real)::AbstractVector
    T = promote_type(eltype(a), eltype(b))
    total = fill!(similar(a, T, size(K, 1)), 0)
    for w in axes(K, 2)
        index = view(K, :, w)
        if weights === nothing
            total .+= conj.(view(a, index)) .* view(b, index)
        else
            total .+= conj.(view(a, index)) .* view(b, index) .*
                      view(weights, index)
        end
    end
    total .*= α
    return total
end

# Per pixel i, Σ_w conj(a[K[i, w]]) w[K[i, w]] M[K[i, w], :], the rows of the
# padded matrix M summed over the coordinates that touch each pixel (m × k),
# likewise through views.
function _pixelRowSums(K::AbstractMatrix, a::AbstractVector, weights,
                       M::AbstractMatrix)::AbstractMatrix
    T = promote_type(eltype(a), eltype(M))
    total = fill!(similar(M, T, size(K, 1), size(M, 2)), 0)
    for w in axes(K, 2)
        index = view(K, :, w)
        if weights === nothing
            total .+= conj.(view(a, index)) .* view(M, index, :)
        else
            total .+= conj.(view(a, index)) .* view(weights, index) .*
                      view(M, index, :)
        end
    end
    return total
end

# The couplings of the small set's coordinates on one port, as a port-space
# matrix (m × |S|): column t holds conj(vⱼ[S[t]]) at the pixel S[t]'s
# component touches (none for a coordinate that touches no pixel of this
# rule). Built on the host (|S| is small) and copied to the device of `like`.
function _smallSetPorts(pixelOf::AbstractVector, Vpad::AbstractMatrix,
                        column::Integer, S::Vector{Int}, m::Integer,
                        like)::AbstractMatrix
    pixels = Array(pixelOf[S])
    values = Array(view(Vpad, :, column)[S])
    P = zeros(eltype(values), m, length(S))
    for (t, (pixel, value)) in enumerate(zip(pixels, values))
        pixel <= m && (P[pixel, t] = conj(value))
    end
    return _onDeviceOf(like, P)
end

# Y += α LⱼᴴP for port j of a rule (L₁ = I).
function _addPortAdjoint!(Y::AbstractVecOrMat, rule::RulePart, j::Integer,
                          P::AbstractVecOrMat, α::Real)::AbstractVecOrMat
    if j == 1
        Y .+= α .* P
    else
        Y .+= α .* _applied(applyPortAdjoint!, similar(P), rule, j, P)
    end
    return Y
end

# The values LⱼX of port j (X itself for j = 1) with a zero row appended.
function _paddedPortValues(rule::RulePart, j::Integer,
                           X::AbstractMatrix)::AbstractMatrix
    values = j == 1 ? X : _applied(applyPort!, similar(X), rule, j, X)
    padded = similar(values, size(values, 1) + 1, size(values, 2))
    view(padded, 1:size(values, 1), :) .= values
    fill!(view(padded, size(values, 1)+1:size(values, 1)+1, :), 0)
    return padded
end

# W += α Σ_J L̂_Jᴴ f(c) over a rule's coupling columns c with their ports
# (port rows) J, f(c) the column's per-pixel values (m × k): for a rule
# that is not realified each column's port adjoint in turn, as
# `_addPortAdjoint!`; for a realified rule each port's two rows set into its
# rows (real parts on the odd rows, imaginary on the even ones) and one
# adjoint per port.
function _addRealFicAdjoints!(f, W::AbstractVecOrMat, rule::RulePart,
                              columns::Vector{Int}, ports::Vector{Int},
                              α::Real)::AbstractVecOrMat
    realFic = _ruleRealFic(rule)
    if realFic == 1
        for (c, j) in zip(columns, ports)
            _addPortAdjoint!(W, rule, j, f(c), α)
        end
        return W
    end
    for j in unique(_portOf.(ports, realFic))
        P = nothing
        for (c, J) in zip(columns, ports)
            _portOf(J, realFic) == j || continue
            values = f(c)
            P === nothing && (P = fill!(similar(values, size(W)...), 0))
            _rowView(P, _realFicOf(J, realFic):realFic:size(P, 1)) .+=
                values
        end
        _addPortAdjoint!(W, rule, j, P, α)
    end
    return W
end

# f(c, Px) for each coupling column c of a rule block, with Px the padded
# per-pixel values of its port (port row) at Y: port j's values LⱼY for a
# rule that is not realified, as `_paddedPortValues`; for a realified rule
# the rows of L̂ⱼY on its row of the realification, each port's product
# formed once.
function _eachRealFicValues(f, rule::RulePart, columns::Vector{Int},
                            ports::Vector{Int}, Y::AbstractMatrix)::Nothing
    realFic = _ruleRealFic(rule)
    if realFic == 1
        for (c, j) in zip(columns, ports)
            f(c, _paddedPortValues(rule, j, Y))
        end
        return nothing
    end
    for j in unique(_portOf.(ports, realFic))
        values = j == 1 ? Y : _applied(applyPort!, similar(Y), rule, j, Y)
        for (c, J) in zip(columns, ports)
            _portOf(J, realFic) == j || continue
            f(c, _paddedRows(_rowView(values, _realFicOf(J, realFic):
                                              realFic:size(values, 1))))
        end
    end
    return nothing
end

# A matrix with a zero row appended (a new array): the target of gathers
# through a sentinel.
function _paddedRows(X::AbstractMatrix)::AbstractMatrix
    padded = similar(X, size(X, 1) + 1, size(X, 2))
    view(padded, 1:size(X, 1), :) .= X
    fill!(view(padded, size(X, 1)+1:size(X, 1)+1, :), 0)
    return padded
end

# The port row of the rule coupling at `position` among a quadratic's rule
# couplings: c(j − 1) + i for port j on row i of a realification of c rows
# (the port j itself where the rule is not realified).
function _portRealFic(q::Quadratic, position::Integer)::Int
    (_, r, port, _) = q.ruleStructure.ruleCouplings[position]
    realFic = _ruleRealFic(q.rules[r].rule)
    return realFic * (port - 1) + q.ruleStructure.realFicOf[position]
end

# Whether the rule's factorization serves at the parameter ϑ: a rule with a
# factorization, and for a realified rule at an improper parameter one that
# factors improper parameters (developer notes §11, "The routes"). MINRES
# takes its place otherwise.
_factorsAt(rule::RulePart, ϑ)::Bool = hasRuleFactorization(rule)
_factorsAt(rule::_RealifiedRule, ϑ)::Bool =
    hasRuleFactorization(rule.rule) &&
    (hasImproperFactorization(rule.rule) || _isProper(ϑ))

# Whether rule term r factors at every reduced parameter the direct methods
# can give it: a rule with a factorization, and a realified one that factors
# improper parameters, or whose parameter is proper and whose every touched
# pixel is (`properPixels`, nothing for none: a call with improper data).
function _factorsEverywhere(q::Quadratic, r::Integer)::Bool
    term = q.rules[r]
    hasRuleFactorization(term.rule) || return false
    term.rule isa _RealifiedRule || return true
    hasImproperFactorization(term.rule) && return true
    proper = q.ruleStructure.properPixels[r]
    return proper !== nothing && _isProper(term.ϑ) && all(proper)
end

# The package rows that keep the reduced parameters of q's rules proper
# (developer notes §11, "Counts at an improper reduced parameter"). For each
# rule that factors proper parameters only and that the eliminations can
# make improper (`_keptProper`), the rows of the components that touch it
# and are not proper (`pairedRows`; every touching row where the structure
# pairs none): eliminated, they put an improper part into ϑ_eff; in the
# small set S they enter the dense system B instead, and every elimination
# left is proper. Nothing where no rule needs them; otherwise
# (; rows, count, rules), the rows as a device mask over the flat x, their
# number, and the rules they keep proper (a host Bool vector).
function _forcedRows(q::Quadratic)::Union{Nothing, NamedTuple}
    q.rules === nothing && return nothing
    structure = q.ruleStructure
    kept = [_keptProper(q, r) for r in eachindex(q.rules)]
    any(kept) || return nothing
    rows = fill!(similar(_prototype(q), Bool, q.n), false)
    for r in findall(kept)
        pixels = size(structure.touching[r], 1)
        if structure.pairedRows === nothing
            rows .|= structure.pixelOf[r] .<= pixels
        else
            rows .|= (structure.pixelOf[r] .<= pixels) .&
                     .!structure.pairedRows
        end
    end
    return (; rows, count = count(rows), rules = kept)
end

# Whether rule term r of a realification factors proper parameters only, its
# reduced parameter can be improper (`_factorsEverywhere`), and the forced
# rows can keep it proper: its own parameter is proper, and so is its
# block's diagonal (equal on each pixel's two rows), which the eliminations
# do not reach.
function _keptProper(q::Quadratic, r::Integer)::Bool
    term = q.rules[r]
    (term.rule isa _RealifiedRule && hasRuleFactorization(term.rule) &&
     !hasImproperFactorization(term.rule) && !_factorsEverywhere(q, r) &&
     _isProper(term.ϑ)) || return false
    q.D === nothing && return true
    d = _rowView(q.D.diag, blockRange(q.layout,
                                      _termBlock(term, "a mixed quadratic")))
    return all(_rowView(d, 1:2:length(d)) .== _rowView(d, 2:2:length(d)))
end

# The forced rows of a call (`_RuleBase.forced`) where its method's
# ruleSchurLimit admits them, nothing otherwise: the direct methods and
# ShiftInvertDavidson have the option, and the others (TwoPathDavidson's
# systems) force none.
function _forcedAt(systems::_ShiftedSystems)::Union{Nothing, NamedTuple}
    forced = systems.rules.forced
    (forced === nothing ||
     forced.count > _ruleSchurLimit(systems.method)) && return nothing
    return forced
end

# A method's ruleSchurLimit (see DirectSolve), 0 for a method without one.
_ruleSchurLimit(method)::Int = 0
_ruleSchurLimit(method::Union{DirectSolve, DirectEigen, InertiaCount,
                              ShiftInvertDavidson})::Int =
    method.ruleSchurLimit

# Whether the direct counts of q (plain, or a realification) serve every
# rule at the ruleSchurLimit `limit`: each rule factors at every reduced
# parameter the eliminations give it (`_factorsEverywhere`), or the forced
# rows `forced` (`_forcedRows`, formed here unless given) keep it proper
# within the limit.
function _countsServe(q::Quadratic, limit::Integer,
                      forced = _forcedRows(q))::Bool
    q.rules === nothing && return true
    return all(eachindex(q.rules)) do r
        hasRuleFactorization(q.rules[r].rule) || return false
        _factorsEverywhere(q, r) && return true
        return forced !== nothing && forced.rules[r] && forced.count <= limit
    end
end

# D's rows on a rule block absorbed into its parameter, on port 1: for a
# realified rule their mean on each coordinate's two rows into the rule's
# own parameter, and half their difference, where any, into the improper
# part (equal rows, a proper diagonal, leave it as it is).
_absorbDiagonal!(ϑ, rule::RulePart, d::AbstractVector)::Any =
    absorb!(ϑ, 1, 1, d)
function _absorbDiagonal!(ϑ::ImproperParameter, rule::_RealifiedRule,
                          d::AbstractVector)::ImproperParameter
    re, im = _rowView(d, 1:2:length(d)), _rowView(d, 2:2:length(d))
    absorb!(ϑ, 1, 1, (re .+ im) ./ 2)
    difference = (re .- im) ./ 2
    any(!iszero, difference) &&
        _absorbImproper!(ϑ, 1, 1, complex.(difference), portCount(rule))
    return ϑ
end

# The eliminations' updates on a realified rule's pairs of port rows
# (`update(J, L)`, per pixel), converted per pair of ports (j, l): with
# S_jl = [s_rr s_ri; s_ir s_ii] the block of the ports' real (r) and
# imaginary (i) rows,
#
#     ΔΘ = ((s_rr + s_ii) + i(s_ir − s_ri))/2   into the rule's parameter,
#     ΔK = ((s_rr − s_ii) − i(s_ri + s_ir))/2   into the improper part,
#
# ΔK dropped at the proper pixels (`proper`; nothing for none, true for
# all), where the eliminations are J-commuting and ΔK their rounding
# (developer notes §11, "The improper part" and "Properness is structural").
# Returns ϑ.
function _absorbRealFicPairs!(ϑ::ImproperParameter, rule::_RealifiedRule,
                              pairs::Vector{Tuple{Int, Int}}, update,
                              proper)::ImproperParameter
    r = portCount(rule)
    present = Set(pairs)
    entry(J, L) = (minmax(J, L) in present) ? update(minmax(J, L)...) :
                  nothing
    portPairs = sort!(unique([(_portOf(J, 2), _portOf(L, 2))
                              for (J, L) in pairs]))
    improper = nothing
    for (j, l) in portPairs
        rr, ii = entry(2j - 1, 2l - 1), entry(2j, 2l)
        ri, ir = entry(2j - 1, 2l), entry(2j, 2l - 1)
        known = something(rr, ii, ri, ir)
        zero₀ = fill!(similar(known), 0)
        rr, ii, ri, ir = something(rr, zero₀), something(ii, zero₀),
                         something(ri, zero₀), something(ir, zero₀)
        ΔΘ = complex.(rr .+ ii, ir .- ri) ./ 2
        absorb!(ϑ, j, l, j == l ? real.(ΔΘ) : ΔΘ)
        proper === true && continue
        if improper === nothing
            improper = fill!(similar(ΔΘ, length(ΔΘ), r, r), 0)
        end
        ΔK = complex.(rr .- ii, .-(ri .+ ir)) ./ 2
        view(improper, :, j, l) .+= ΔK
        j == l || (view(improper, :, l, j) .+= ΔK)
    end
    improper === nothing && return ϑ
    proper === nothing ||
        (improper .= ifelse.(proper, zero(eltype(improper)), improper))
    if isempty(ϑ.K)
        any(!iszero, improper) && (ϑ.K = _movedTo(ϑ.K, improper))
    else
        ϑ.K .+= improper
    end
    return ϑ
end

# The backward error of a rule block's solves: the factorization's own when
# it reports one, and otherwise the residual of one random combination of the
# border's solves, ‖(R(ϑ_eff) − σ)z − w‖/(‖R‖‖z‖ + ‖w‖), from one product
# (one random right-hand side when the border is empty), with ‖R‖ at ϑ_eff
# from the rule's kept norms `norms` (`_RuleNorms`: no product for the
# built-in kinds; for a parameter of one's own an estimate at ϑ_eff). Its
# seed is fixed: others gave estimates within a factor of two of its
# (developer notes §11).
function _ruleSolveError(q::Quadratic, block::_RuleBlockSystem, σ::Real,
                         norms::_RuleNorms)::Float64
    reported = backwardError(block.factorization)
    reported === nothing || return Float64(reported)
    term = q.rules[block.index]
    W, Z = block.W, block.Z
    rng = Xoshiro(29)
    if size(W, 2) == 0
        w = _randomBlock(rng, W, eltype(W), size(W, 1), 1)
        z = similar(w)
        ldiv!(z, block.factorization, w)
    else
        coefficients = _onDeviceOf(W, randn(rng, size(W, 2), 1))
        w, z = multiply(W, coefficients), multiply(Z, coefficients)
    end
    Rz = _applied(applyRule!, similar(z), term.rule, block.ϑ, z)
    residual = norm(Rz .- σ .* z .- w)
    scale = _ruleNormBound(term.rule, block.ϑ, _typedPrototype(q), norms) *
            norm(z) + norm(w)
    return scale > 0 ? Float64(residual / scale) : 0.0
end

# What a rule block's R(ϑ_eff) − σ may be off by, η, for the certificate of
# a count (developer notes §6, "A count beside rule parts"): its
# factorization's backward error β (`_ruleSolveError`) and the rounding of
# the reduced parameter, a sum per pixel over the coordinates that touch it
# with three operations a term, the parameter's own, D's and the shift's,
#
#     η = (β + (w + 4)u)(‖R(ϑ) + D_x‖ + |σ| + c),
#
# u what an operation of the working type rounds by (`_workingRoundoff`),
# w the most coordinates that touch a pixel and c the magnitudes of what the
# eliminations add, the largest sum over a pixel of (Σⱼ ‖Lⱼ‖|vⱼ[k]|)²/|dₖ − σ|
# over the coupling vectors vⱼ of the block's ports. `inverse`: the padded
# inverse diagonal. The coupling vectors and the diagonal are taken as the
# pointwise part's factorization gave them, as a count beside couplings
# takes its pieces.
function _ruleBlockError(q::Quadratic{T}, base::_RuleBase,
                         block::_RuleBlockSystem, Vpad, inverse, σ::Real,
                         β::Float64)::Float64 where {T}
    (; rule, touching) = block
    closure = 0.0
    if !isempty(block.columns)
        norms, like = base.norms[block.index], _typedPrototype(q)
        reach = fill!(similar(inverse), 0)
        for (c, J) in zip(block.columns, block.ports)
            j = _portOf(J, _ruleRealFic(rule))
            ν = j == 1 ? one(real(T)) :
                real(T)(_portNorm(rule, block.ϑ, j, like, norms))
            reach .+= ν .* abs.(view(Vpad, :, c))
        end
        closure = Float64(_maxAbs(_pixelSums(touching, reach, reach,
                                             abs.(inverse), 1)))
    end
    return (β + (size(touching, 2) + 4) * _workingRoundoff(T)) *
           (base.sizes[block.index] + abs(Float64(σ)) + closure)
end

# What one operation of the working type may round by, for a bound: the
# type's unit roundoff where its operations round correctly (IEEE's and
# BigFloat's; three times it for a complex type, `_boundRoundoff`), and
# where the working type is `Twice64`, whose sums, products and quotients
# are not rounded correctly, the double words' own: 20u² with u = 2^-53,
# which covers each of them (developer notes §8, "The extended type's
# arithmetic"), and three times it for a complex type as well.
function _workingRoundoff(::Type{T})::Float64 where {T}
    real(T) === Twice64 || return _boundRoundoff(T)
    parts = T <: Complex ? 3 : 1
    return parts * 20 * (eps(Float64) / 2)^2
end

# An estimate of ‖(R(ϑ_eff) − σ)⁻¹‖ for a rule block, from solves with its
# factorization (`_normEstimate`); Inf where that is singular.
function _ruleInverseNorm(block::_RuleBlockSystem)::Float64
    T = eltype(block.Z)
    return try
        Float64(_normEstimate(block.Z, length(block.rows), T <: Real) do X
            ldiv!(similar(X), block.factorization, X)
        end)
    catch err
        err isa SingularException || rethrow()
        Inf
    end
end
