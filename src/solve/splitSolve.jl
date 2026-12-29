# The energy split of the direct methods' bordered system: A⁻¹ read through
# given columns, with one step of refinement of the split (developer notes
# §10). It is the solve of a Lagrangian's evaluation slot for a caller's
# right-hand sides, `solve!(Z, L, k, G)` (src/qcqp/slots.jl), from which
# a dual program forms its Hessian with the columns of `hessianColumns!`:
# first the solve with its certificates, then the split of a whole
# quadratic's setup. On a block plan's chunks and with the wall's span the
# split is composed in src/solve/chunked.jl, src/solve/border.jl and
# src/solve/wall.jl.

# The solve of given columns through a direct method's setup, with its
# certificates: AZ = G by the split (`_splitSolve!`, of the setup's kind),
# those of its columns whose terms cancel refined as `_directSolve!`
# refines its own (`_refineCancelled!`), and a solve that breaks down taken
# again where the certified counts find A itself not singular
# (`_solveBrokenDown!`; src/solve/refinement.jl). `projector`: that of the
# equalities, onto whose directions the errors are projected; `given`: the
# quadratic whose solved form q is. For a refinement's `correction`, G the
# errors of solutions, a setup with the span solves the complement's part
# alone (`_setupCorrection!`, src/solve/wall.jl) and nothing is refined.
# The status is `:converged`, `:unsettled` where the refinement left a
# column short of the working precision, or `:singular` where the solution
# is not finite; the result counts a product a column and the refinement's,
# and states the backward error of the setup's factorization at 0. (The
# split refines itself by one step, so that no step of the working
# precision's refinement follows it as one follows `_directSolve!`'s solve;
# and a setup's counts, made for the slot's own solve, are not read again.)
function _splitSolveCertified!(Z::AbstractMatrix, setup, method::DirectSolve,
                               q::Quadratic, G::AbstractMatrix,
                               workspace::Workspace; projector,
                               given::Quadratic = q,
                               correction::Bool = false)::SolveResult
    # What the refinement in twice the working precision did (below).
    refined, brokenDown = nothing, false
    try
        setup isa _WallSetup ?
            _splitSolve!(Z, setup, q, G, workspace; correction) :
            _splitSolve!(Z, setup, q, G, workspace)
    catch err
        err isa SingularException || rethrow()
        # A is singular, and so is the solve's Z, but where the certified
        # counts find A itself not to be (as in `_directSolve!`).
        brokenDown = true
        correction || (refined = _solveBrokenDown!(Z, setup, method, q,
                                                   given, G, G))
        refined === nothing && fill!(Z, NaN)
    end
    # (With equalities, on S's directions: the error projected.)
    normA = _setupNormA(setup)
    certified()::Tuple = _solutionCertificates(q, Z, G, projector, normA,
                                               workspace, :splitErrors)
    residuals, residual, equalityError = certified()
    products = size(G, 2)
    if isfinite(residual) && !brokenDown && !correction &&
       method.refinementSteps > 0
        refined = _refineCancelled!(Z, setup, method, q, given, G, G,
                                    workspace, nothing, residuals)
        if refined !== nothing
            residuals, residual, equalityError = certified()
            products += refined.products + size(G, 2)
        end
    end
    details = refined === nothing ? (;) : refined.details
    status = !isfinite(residual) ? :singular :
             _leftUnsettled(details) ? :unsettled : :converged
    return SolveResult(Z, status, residual,
                       refined === nothing ? 0 : refined.rounds, products,
                       nothing, nothing, _setupZeroShiftError(setup), nothing,
                       equalityError, 0, details)
end

# =============================================================================
# The energy split: A⁻¹ read through given columns
# =============================================================================
#
# A dual program reads A⁻¹ through products gᴴA⁻¹c of given columns: its
# Hessian is 2 Re Σₖ GₖᴴA⁻¹Gₖ for the columns G of `hessianColumns!`
# (developer notes §10). For a column g, the bordered system of the direct
# solve gives x = A⁻¹g (at σ = 0; with couplings in the factor basis,
# g → T⁻¹g) as x_S, from its solution (x_S, η), and x_S̄ = Wg′, with
# g′ = g_S̄ − U_S̄η and W = (D_S̄)⁻¹: the elimination read before its division
# by D. Where g lies along a dominant factored direction Uη cancels g, and
# the solve's own form of x_S̄ leaves the rounding of the two in the small
# g′: a product gᴴx then loses ε times about ΛUᴴWU (for subset sum
# Σᵢsᵢ²/dᵢ, ‖s‖² over the multipliers), and stationarity puts the binary
# family's half-gradient exactly along s. The split forms g′ with fused
# multiply-adds (`_energySplit!`), and the solve of given columns refines it
# by one step (`_splitSolve!`). (The split is named for the energy of x,
# which it splits along the parts of A = D + UΛUᴴ into Gram matrices of its
# pieces, gᴴA⁻¹g = g′ᴴWg′ + x_SᴴD_S x_S + ηᴴΛ⁻¹η, with ζ = Uᴴx = Λ⁻¹η: the
# form of the Hessian that summed them was retired on 2026-12-21, and
# developer notes §10, "The Hessian", keep its record.)

# The pieces of the energy split of the columns of G (n × N, in x): g′ and
# Wg′ on the device (their rows on S are not read: W is zero there), and on
# the host the columns' rows on S in the factor basis, x_S and η. With
# couplings the columns go into the factor basis first, T⁻¹G, and nothing
# comes back. g′ is formed in place of the columns in the factor basis, in
# workspace storage under `role`, or in G itself when `overwrite` (G is then
# lost: a copy of the caller's), with fused multiply-adds for the groups of
# one column (`_subtractGroupProduct!`): where uη cancels g, a product
# rounded before the subtraction would leave ε|uη| in the small g′, which
# enters the columns' products at first order (developer notes §10). The
# measurements U_S̄ᴴWg_S̄ are (W ∘ U)ᴴg, so that no n × N array is weighted
# before the solve. Throws SingularException when the bordered system is
# singular.
function _energySplit!(setup::_DirectSetup, q::Quadratic, G::AbstractMatrix,
                       workspace::Workspace, role::Symbol;
                       overwrite::Bool = false)::NamedTuple
    (; factor, compressed, system) = setup
    (; layout, groups, Λhost) = compressed
    (; inverseDiagonal, S, B) = system
    T = _solveEltype(compressed, factor === nothing ? G :
                                 _transformEltype(factor, G))
    P = overwrite && factor === nothing && eltype(G) === T ? G :
        _scratch(workspace, (role, :split), G, T, size(G)...)
    if factor !== nothing
        _transform!(P, factor, q.pointwise, G, :inverse, workspace)
    else
        P === G || copyto!(P, G)
    end
    s, p = length(S), length(Λhost)
    # The right-hand side of the bordered system, [g_S; −U_S̄ᴴWg_S̄].
    rhs = zeros(promote_type(T, eltype(B)), s + p, size(P, 2))
    s > 0 && (rhs[1:s, :] .= Array(P[S, :]))
    # A group's columns as they are stored: one that keeps them with its
    # rotation beside them (developer notes §6, "Factors not formed")
    # measures by them and takes its coefficients through the rotation.
    for (g, group) in enumerate(groups)
        U = _storedColumns(group)
        weighted = _scratch(workspace, (role, :weightedGroup, g), U,
                            eltype(U), size(U)...)
        weighted .= _supportRows(inverseDiagonal, layout, group.support) .* U
        rhs[s .+ group.columns, :] .=
            .-_ontoFactors(group,
                           Array(_measure(layout, (; support = group.support,
                                                   U = weighted), P)))
    end
    solution = s + p == 0 ? rhs : _smallSolve(system, rhs)
    XS, xS, η = rhs[1:s, :], solution[1:s, :], solution[s+1:s+p, :]
    # g′ = g − Uη, before the division by D.
    for group in groups
        _subtractGroupProduct!(P, layout, _asColumns(group),
                               _ontoColumns(group, η[group.columns, :]))
    end
    WP = _scratch(workspace, (role, :weightedSplit), P, T, size(P)...)
    WP .= inverseDiagonal .* P
    return (; XS, P, WP, xS, η)
end

# A⁻¹C into Z, for columns C (n × N, in x) whose products with other columns
# gᴴA⁻¹c are wanted (the Hessian's columns, through a slot's
# `solve!(Z, L, k, G)`): the bordered system of the energy split, with one
# step of refinement of the split itself. Its two relations,
#
#     D_S x_S + U_S η = c_S,      U_S̄ᴴWg′ = Λ⁻¹η − U_Sᴴx_S,
#
# are checked with g′ as formed, and their residuals solved for with the same
# system, (δx_S, δη), so that g′ − U_S̄δη keeps no rounding along U_S̄. That
# rounding is what a column g along U would see in gᴴWg′ (as it does in the
# solve's x_S̄ = W(c − Uη)), and what it then sees is only g′'s own. Z is
# [x_S; Wg′] in the factor basis, brought back by T⁻ᴴ; Z itself is no more
# accurate than the solve's, only its products with columns are. C is lost
# when `overwrite`, as for `_energySplit!`.
function _splitSolve!(Z::AbstractMatrix, setup::_DirectSetup, q::Quadratic,
                      C::AbstractMatrix, workspace::Workspace;
                      overwrite::Bool = false)::AbstractMatrix
    (; factor, compressed, partition, system) = setup
    (; layout, groups, Λhost) = compressed
    (; inverseDiagonal, S) = system
    (; XS, P, WP, xS, η) = _energySplit!(setup, q, C, workspace, :splitSolve;
                                         overwrite)
    s, p = length(S), length(Λhost)
    if s + p > 0
        # The residuals of the two relations, [c_S − D_S x_S − U_S η;
        # Λ⁻¹η − U_Sᴴx_S − U_S̄ᴴWg′].
        residual = zeros(eltype(xS), s + p, size(C, 2))
        s > 0 && (residual[1:s, :] .= XS .- partition.dS .* xS)
        s > 0 && p > 0 && (residual[1:s, :] .-= multiply(partition.US, η))
        for group in groups
            residual[s .+ group.columns, :] .=
                view(η, group.columns, :) ./ view(Λhost, group.columns) .-
                _ontoFactors(group,
                             Array(_measure(layout, _asColumns(group), WP)))
        end
        s > 0 && p > 0 &&
            (residual[s+1:s+p, :] .-= multiply(partition.US', xS))
        correction = _smallSolve(system, residual)
        xS .+= correction[1:s, :]
        for group in groups
            _subtractGroupProduct!(
                P, layout, _asColumns(group),
                _ontoColumns(group, correction[s .+ group.columns, :]))
        end
    end
    inner = factor === nothing ? Z :
            _scratch(workspace, (:splitSolve, :solution), P, eltype(P),
                     size(P)...)
    inner .= inverseDiagonal .* P
    s > 0 && (view(inner, S, :) .= _onDeviceOf(inner, xS))
    factor === nothing && return Z
    return _transform!(Z, factor, q.pointwise, inner, :inverseAdjoint,
                       workspace)
end
