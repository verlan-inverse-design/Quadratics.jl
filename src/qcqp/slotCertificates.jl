# The bounds behind an evaluation slot's certificates (developer notes §1,
# "Rounding and residuals", and §10): what the residuals of its solves leave
# uncertain, the bounds refined in the extended type, the scale of the
# dual's terms, and the norm bound of the slot's quadratic with the rules'
# kept norms.

# What the residuals of the slot's solves leave uncertain (developer notes §1,
# "Rounding and residuals"), with λ_lower the lower end of the last definite
# check's bracket: the residuals r = b − Ax̃ and rₖ = ŵₖ − Aŷₖ computed in the
# factored form, the displacements ‖r‖/λ_lower ≥ ‖x⊛ − x̃‖ and
# μₖ‖rₖ‖/λ_lower ≥ ‖yₖ − ỹₖ‖, the correction ‖r‖²/λ_lower ≥ rᴴA⁻¹r of the
# dual (or the split's bound of it after a split certificate, `SplitLanczos`
# or `CarriedSplit`, where that is smaller), and the first-order bounds on
# the gradient and on R that follow. Each is Inf without a positive
# λ_lower, and 0 for a zero residual. The fields' residuals and the pass
# over the families' constraints, K products and a norm bound for each
# constraint, serve the fields' displacement and those two bounds alone,
# and are made with `errorBounds` (the three are `nothing` without).
#
# With equalities (`Equalities`) the bounds are those of the program on S,
# with λ_lower that of A on S's directions: the residuals are projected
# onto them, since their part along F is the multipliers' Fη and no error,
# and each bound takes what the point and the fields being off S leaves
# uncertain (`_offEqualities!`; developer notes §10, "Equalities"). `wall`:
# the wall's span for the refinement's direct solve (checked, `_slotWall`);
# `setup`: the caller's setup of the slot's solve, if any.
function _residualBounds(L::Lagrangian{T, RealT}, s::_EvalSlot,
                         Y::AbstractMatrix, workspace::Workspace,
                         refineMethod, refineRounds::Integer,
                         wall::Union{Nothing, AbstractMatrix} = nothing;
                         roundingUnits::Real = 32,
                         setup::Union{Nothing, SolveSetup} = nothing,
                         errorBounds::Bool = true
                         )::NamedTuple where {T, RealT}
    F, K = length(L.families), length(L.μ)
    lower = s.check === nothing ? RealT(NaN) : RealT(s.check.bracket[1])
    # e/λ_lower, an exact zero staying zero (no 0·Inf below).
    over(e) = iszero(e) ? zero(RealT) : lower > 0 ? e / lower : RealT(Inf)
    # The point's errors, and with `errorBounds` the fields'. Beside
    # equalities the fields' columns stand in E either way, zero without
    # `errorBounds`: the point's error cancels in its projection onto S's
    # directions, down to its rounding, and a product of another shape
    # rounds it otherwise, so that the bounds on request would move the
    # others.
    projector = L.projector
    columns = errorBounds || projector !== nothing ? 1 + K : 1
    E = workspaceArray(workspace, (:lagrangian, :certificateErrors), s.x, T,
                       L.objective.n, columns)
    _solveErrors!(view(E, :, 1:1), s.quadratic, reshape(s.x, :, 1), nothing)
    if K > 0 && columns > 1
        errorBounds ?
            _solveErrors!(view(E, :, 2:1+K), s.quadratic, view(s.Ŷ, :, 1:K),
                          view(L.Ŵ, :, 1:K)) :
            fill!(view(E, :, 2:1+K), 0)
    end
    off = projector === nothing ? nothing :
          _offEqualities!(E, L, s, projector, setup; fields = errorBounds)
    errorNorms = RealT.(_columnNorms(E))
    # (Off S by −Ne, the projected point's residual is at most that much
    # larger: ‖P(g + ANe)‖ ≤ ‖Pg‖ + ‖A‖‖Ne‖.)
    off === nothing || (errorNorms .+= off.normA .* off.distances)
    displacement = over(errorNorms[1])
    dualCorrection = errorNorms[1] * displacement
    if off !== nothing
        displacement += off.distances[1]
        dualCorrection += off.correction
    end
    refined = refineMethod !== nothing && lower > 0
    refinement = nothing
    if refined && !iszero(errorNorms[1])
        correction, distance, refinement =
            _refinedBounds(s.quadratic, s.x, lower, refineMethod,
                           refineRounds, wall;
                           normA = _slotNormBound(L, s, setup),
                           roundingUnits,
                           setup = _refinementSetup(s, refineMethod, wall,
                                                    setup))
        dualCorrection = min(dualCorrection, _upperBound(RealT, correction))
        displacement = min(displacement, _upperBound(RealT, distance))
    end
    # After a split certificate, rᴴA⁻¹r by the split (`_splitCorrection`):
    # the residual's part across the cluster is divided by the complement's
    # bound γ, not by λ_lower.
    split = s.check === nothing ? nothing : get(s.check.details, :split,
                                                nothing)
    if split !== nothing && !iszero(errorNorms[1])
        bySplit = RealT(only(_splitCorrection(split, view(E, :, 1:1))))
        # With equalities the split bounds the energy of the projected
        # residual at x̃; the one at x̃_S is within ‖A‖‖Ne‖ of it, which
        # the triangle inequality of that energy's norm adds, with what
        # the value at x̃ misses of the one at x̃_S.
        off === nothing ||
            (bySplit = lower > 0 ?
                       (sqrt(bySplit) +
                        off.normA * off.distances[1] / sqrt(lower))^2 +
                       off.correction : RealT(Inf))
        dualCorrection = min(dualCorrection, bySplit)
    end
    errorBounds ||
        return (; dualCorrection, displacement, refined, refinement,
                fieldDisplacement = nothing, gradientError = nothing,
                energyError = nothing)
    # A field's distance from the exact one (and with ‖ŵₖ‖ = 1 its
    # energy's first-order error): its residual's part, and its own
    # distance from S's directions.
    apart(k) = over(errorNorms[1 + k]) +
               (off === nothing ? zero(RealT) : off.distances[1 + k])
    fieldDisplacements = [L.μ[k] * apart(k) for k in 1:K]
    energyError = sum(k -> L.μ[k]^2 * apart(k), 1:K; init = zero(RealT))
    gradientError = zero(RealT)
    # Without a finite displacement the bound is Inf: no norms needed (the
    # common case of a trial point that no check has bounded).
    finite = isfinite(displacement) && all(isfinite, fieldDisplacements)
    finite || (gradientError = RealT(Inf))
    for f in (finite ? (1:F) : (1:0))
        x, Yf = _familyRows(L, f, s.x, Y, workspace)
        fieldNorms = K == 0 ? RealT[] : RealT.(_columnNorms(Yf))
        bound(q) = _pairErrorBound(q, _keptNormBound(L, q), RealT(norm(x)),
                                   displacement, fieldNorms,
                                   fieldDisplacements)
        for j in L.offsets[f]+1:L.offsets[f]+L.instances[f]
            L.written[j] && (gradientError = max(
                gradientError, bound(L.representatives[j])))
        end
        for k in L.storeOffsets[f]+1:L.storeOffsets[f]+L.stores[f]
            L.folded[k] && (gradientError = max(gradientError,
                                                bound(L.compressed[k])))
        end
    end
    return (; dualCorrection, displacement, refined, refinement,
            fieldDisplacement = maximum(fieldDisplacements;
                                        init = zero(RealT)),
            gradientError, energyError)
end

# What a slot's point and fields being off S leave uncertain, for a
# quadratic held to equalities, with the errors E = [b − Ax̃  Ŵ − AŶ]
# projected onto S's directions in place. With e = Fᴴx̃ + φ the equalities'
# error at the point, N = F G⁻¹ and x̃_S = x̃ − Ne the nearest point of S,
#
#     q(x̃_S) = q(x̃) − 2Re(η̂ᴴe) − (Ne)ᴴA(Ne),   η̂ = G⁻¹Fᴴ(b − Ax̃),
#
# η̂ the least-squares multipliers: the gradient's part along F is not small,
# so a point off S by e misses the value on S by about 2Re(η̂ᴴe). Returns
# the bound 2|Re(η̂ᴴe)| + ‖A‖‖Ne‖² on that difference (`correction`), the
# distances ‖Ne‖ of the point and of each field whose errors E holds (its
# columns after the first) from S and its directions (`distances`), and
# the bound on ‖A‖ used (`normA`). Without `fields` the fields' distances
# are not formed, and stand as zeros.
function _offEqualities!(E::AbstractMatrix, L::Lagrangian{T, RealT},
                         s::_EvalSlot, projector::EqualityProjector,
                         setup::Union{Nothing, SolveSetup} = nothing;
                         fields::Bool = true
                         )::NamedTuple where {T, RealT}
    K = size(E, 2) - 1
    normA = RealT(_slotNormBound(L, s, setup))
    multipliers = _gramSolve(projector, _equalityMeasure(projector, E))
    _subtractEqualities!(E, projector, multipliers)
    step, e = _stepsOntoEqualities(reshape(s.x, :, 1), projector, true)
    distances = RealT.(_columnNorms(step))
    if K > 0 && fields
        steps, _ = _stepsOntoEqualities(view(s.Ŷ, :, 1:K), projector, false)
        append!(distances, RealT.(_columnNorms(steps)))
    else
        append!(distances, zeros(RealT, K))
    end
    correction = 2 * abs(real(dot(view(multipliers, :, 1), view(e, :, 1)))) +
                 normA * distances[1]^2
    return (; correction = RealT(correction), distances, normA)
end

# The dual's correction and the point's displacement certified with the
# residual in twice the working precision and one more solve (developer notes
# §1, "Before reporting a dual value"): r = b − Ax̃ in the extended type,
# z̃ ≈ A⁻¹r by a solve in working precision with `method`, and r₂ = r − Az̃ in
# the extended type. Then a = ‖r‖_{A⁻¹} satisfies a² ≤ Re(rᴴz̃) + aβ with
# β = ‖r₂‖/√λ_lower, so a ≤ (β + √(β² + 4γ))/2, γ = max(Re(rᴴz̃), 0), and
# ‖x⊛ − x̃‖ = ‖A⁻¹r‖ ≤ ‖z̃‖ + ‖r₂‖/λ_lower. Where that solve's own residual
# sets the bound (β² above γ: a λ_lower far below the rounding of the
# solve's products, as at a wall's corner) and the method is conjugate
# gradients, the residual left is solved again with r₂ in the extended type,
# the iteration's vectors with it, so that the products round at that type,
# and z̃ takes the correction: at most `rounds` times, while the residual
# sets the bound and the bound falls. Where the method is direct and its
# residual sets a bound, the correction's or the displacement's, the
# cause is a direction of A that is stiff against the rest: a point of the
# working precision is off by ε‖x̃‖ along a stiff column, so that r holds
# ε‖A‖‖x̃‖ there, harmless in rᴴA⁻¹r, which has it over that column's
# weight, and all of a bound that has it over λ_lower; and the solve
# through the structure, whose right-hand side cancels along that
# direction, returns ε‖r‖/d of it, d the scale of the rest. So r's stiff
# parts are solved first, by a polish (conjugate residuals on Ay = r,
# `_conjugateResiduals`), the structure solves what the polish leaves, and
# a second polish takes out what that solve leaves along the stiff
# directions; where r has no such part, the first solve's residual is
# polished. The polish iterates in the working precision, a correction
# needing no more, and the residuals between the stages are the extended
# type's; a polish leaves ε of its own correction along the stiff
# directions, so the closing one is repeated, at most `rounds` times and
# while the residual left sets a bound (‖r₂‖²/λ_lower above γ, or
# ‖r₂‖/λ_lower above ‖z̃‖). Each candidate z̃ certifies, and each bound is
# the smallest found (developer notes §1, "A stiff residual, polished").
# Returns (a², that displacement), each no larger than the plain bound
# from the extended residual, ‖r‖²/λ_lower and ‖r‖/λ_lower, and the last
# solve's `SolveResult` with the iterations and products of all. On the
# host, for a quadratic without rule parts, whose products the extended
# type reaches exactly. `wall`, the wall's span (checked), goes to the
# solves, which a direct method then makes with the span eliminated
# (src/solve/wall.jl): at the wall its solve without the span has a residual
# that sets the bound. Conjugate gradients eliminate it too, by products,
# and through `setup` where the caller holds a setup with that span on the
# host (that of a slot's solve, `_refinementSetup`), which spares each
# solve the span's own, K columns.
#
# The extended residuals round too, r by about ε_E(‖A‖‖x̃‖ + ‖b‖) in the
# extended type's ε_E, which A⁻¹ amplifies by up to 1/λ_min: at a wall that
# is the order of a tight bound's slack, and the bound of the residual as
# computed can fall below the distance it bounds (developer notes §1, "The
# extended residual's own rounding"). The bounds therefore take the
# allowances ϱ = u ε_E(2‖A‖‖x̃‖ + ‖r‖) for r's rounding and
# ϱ₂ = u ε_E(‖A‖‖z̃‖ + ‖r‖) for r₂'s, u = `roundingUnits` (the certificates'
# allowance in units of rounding; 0: none) and ‖A‖ = `normA` (normBound(q)
# where the caller keeps none): a² ≤ γ + aβ with
# γ = max(Re(rᴴz̃), 0) + ϱ‖z̃‖ and β = (‖r₂‖ + ϱ + ϱ₂)/√λ_lower, the
# displacement ‖z̃‖ + (‖r₂‖ + ϱ + ϱ₂)/λ_lower, and the plain bounds from
# ‖r‖ + ϱ. A core block far heavier than the rest of A (`_heavyBlocks`: a
# stiff column) would set that allowance through ‖A‖ whatever cancels in
# its term: the residuals take such blocks' terms apart, in a wider type
# (`_refinedErrors`), and the allowances the norm of the rest with those
# terms' own scale, ‖A_rest‖‖x̃‖ + Σ_J ‖U_J‖_F‖c_J‖ in place of ‖A‖‖x̃‖
# (without equalities).
#
# With equalities the same on S, the projector formed in the extended type
# (`_projectorIn`): r is the projected residual at x̃_S, the nearest point of
# S to x̃, z̃ and r₂ are projected, and the bounds take what x̃ being off S
# adds, |q(x̃_S) − q(x̃)| for the dual (computed in that type from the step
# δ = x̃_S − x̃ as 2Re(gᴴδ) − δᴴAδ, g = b − Ax̃) and ‖δ‖ for the distance.
function _refinedBounds(q::Quadratic{T}, x::AbstractVector, lower::Real,
                        method::SolveMethod, rounds::Integer,
                        wall::Union{Nothing, AbstractMatrix} = nothing;
                        normA::Union{Nothing, Real} = nothing,
                        roundingUnits::Real = 32,
                        setup::Union{Nothing, _WallSetup} = nothing
                        )::Tuple where {T}
    host = adapt(Array, q)
    wall === nothing || (wall = Array(wall))
    TE = _extendedType(T)
    RE = real(TE)
    working = _rowsProjector(host)
    heavy = working === nothing ? _heavyBlocks(host, roundingUnits) : nothing
    normA = heavy !== nothing ? heavy.normA :
            normA === nothing ? normBound(host) : normA
    r, λ, ρ, projector, offValue, offDistance, ϱ, unit = _extended(T) do
        xE = reshape(TE.(Array(x)), :, 1)
        g, heavyScale = _refinedErrors(host, heavy, xE, nothing)
        unit = RE(roundingUnits) * eps(RE)
        ϱ = unit * (2 * (RE(normA) * norm(xE) + heavyScale[1]) + norm(g))
        working === nothing &&
            return g, RE(lower), norm(g), nothing, zero(RE), zero(RE), ϱ, unit
        projector = _projectorIn(TE, working)
        δ, _ = _stepsOntoEqualities(xE, projector, true)
        Aδ = applyA!(zeros(TE, q.n, 1), host, δ)
        offValue = abs(2 * real(dot(g, δ)) - real(dot(δ, Aδ)))
        r = _ontoEqualities!(g .- Aδ, projector, false)
        return r, RE(lower), norm(r), projector, offValue, norm(δ), ϱ, unit
    end
    # What a solution z of Az = r certifies: a², the displacement, whether
    # its own residual sets a², that residual, and whether it sets the
    # displacement.
    certified(z)::Tuple = _extended(T) do
        _ontoEqualities!(z, projector, false)
        r₂, heavyScale = _refinedErrors(host, heavy, z, r)
        _ontoEqualities!(r₂, projector, false)
        left = norm(r₂) + ϱ +
               unit * (RE(normA) * norm(z) + heavyScale[1] + ρ)
        β = left / sqrt(λ)
        γ = max(real(dot(r, z)), zero(RE)) + ϱ * norm(z)
        a = (β + sqrt(β^2 + 4γ)) / 2
        return a^2, norm(z) + left / λ, norm(r₂)^2 / λ > γ, r₂,
               norm(r₂) > λ * norm(z)
    end
    # The smaller of two bounds, the first where the second is not a number.
    smaller(a, b) = b < a ? b : a
    # A⁻¹R by the method, with the span: through the caller's setup where
    # there is one, and by a solve of its own otherwise.
    function solved(R::Matrix)::SolveResult
        setup === nothing && return solve(host, R; method, wall)
        X = similar(R, promote_type(T, eltype(R)), size(R))
        return _wallSolve!(X, setup, host, R, Workspace(); method)
    end
    result = solved(T.(r))
    z = reshape(TE.(Array(result.x)), :, 1)
    correction, distance, limited, r₂, far = certified(z)
    if (limited || far) && method isa DirectSolve
        # The stiff parts by the polish, the rest by the structure. The
        # polish iterates in the working precision, and the residuals
        # between the stages are the extended type's (`certified`). Every
        # candidate certifies, and each bound is the smallest found.
        function polish(ρ::Matrix)::Union{Nothing, Matrix}
            times(X::Matrix)::Matrix =
                _ontoEqualities!(applyA!(similar(X), host, X), working, false)
            return _conjugateResiduals(times, T.(ρ), _STIFF_POLISH_STEPS)
        end
        wide(y)::Matrix = reshape(TE.(Array(y)), :, 1)
        plus(a::Matrix, y)::Matrix = _extended(() -> a .+ wide(y), T)
        # A candidate's residual and whether it sets one of the candidate's
        # bounds; the bounds take the candidate's where they are smaller.
        function left!(candidate::Matrix)::Tuple
            found, apart, limits, residual, reaches = certified(candidate)
            correction = smaller(correction, found)
            distance = smaller(distance, apart)
            return residual, limits || reaches
        end
        y = polish(r)
        if y !== nothing
            z = wide(y)
            step = solved(T.(first(left!(z))))
            result = _withCounts(step, result.iterations, result.products)
            z = plus(z, step.x)
            r₂, _ = left!(z)
        end
        # The closing polish, of the last solve's residual (the first
        # solve's where r itself has no stiff part), and `rounds` more at
        # most, while the residual left sets a bound.
        sets = true
        for _ in 0:rounds
            y = sets ? polish(r₂) : nothing
            y === nothing && break
            z = plus(z, y)
            r₂, sets = left!(z)
        end
    end
    extended = method isa ConjugateGradient && TE !== T
    for _ in 1:(extended ? rounds : 0)
        limited || break
        step = solved(r₂)
        result = _withCounts(step, result.iterations, result.products)
        zNext = z .+ reshape(TE.(Array(step.x)), :, 1)
        correctionNext, distanceNext, limited, r₂Next = certified(zNext)
        correctionNext < correction || break
        z, r₂, correction = zNext, r₂Next, correctionNext
        distance = smaller(distance, distanceNext)
    end
    correction, distance = _extended(T) do
        return smaller((ρ + ϱ)^2 / λ, correction) + offValue,
               smaller((ρ + ϱ) / λ, distance) + offDistance
    end
    return correction, distance, result
end

# The energy in its second-order form, refined: R̂ = Σₖ μₖ² (2Re(ŵₖᴴŷₖ) −
# ŷₖᴴAŷₖ) = Σₖ μₖ² (Re(ŵₖᴴŷₖ) + Re(ŷₖᴴrₖ)), with the fields' residuals
# rₖ = ŵₖ − Aŷₖ and the sums in twice the working precision. Each term is
# the value at ŷₖ of the concave quadratic whose maximum is ŵₖᴴA⁻¹ŵₖ, so
# R − R̂ = Σₖ μₖ² rₖᴴA⁻¹rₖ ∈ [0, Σₖ μₖ²‖rₖ‖²/λ_lower], the bound returned
# with it. In working precision the form rounds where A is stiff, through
# the measurement of ŷₖ along the stiff directions, far beyond the first
# order form's error after a direct solve (developer notes §1, "Rounding and
# residuals"); from extended residuals it does not. On the host. With
# equalities the fields are projected onto S's directions in the extended
# type, and their residuals with them: the terms are then the values on S
# of the quadratics whose maxima there are the fields' energies. The
# residuals are the refined bounds' (`_refinedErrors`, heavy core blocks
# apart), and their own rounding, ϱₖ = u ε_E(‖A‖‖ŷₖ‖ + ‖ŵₖ‖) with
# u = `roundingUnits`, enters the bound as they do theirs: (‖rₖ‖ + ϱₖ)²/λ_lower
# and the form's own term ϱₖ‖ŷₖ‖ for the second order,
# (‖rₖ‖ + ϱₖ)/λ_lower for the first.
function _refinedEnergy(L::Lagrangian{T, RealT}, s::_EvalSlot, lower::Real;
                        roundingUnits::Real = 32,
                        setup::Union{Nothing, SolveSetup} = nothing
                        )::Tuple where {T, RealT}
    K = length(L.μ)
    host = adapt(Array, s.quadratic)
    TE = _extendedType(T)
    RE = real(TE)
    working = _rowsProjector(host)
    heavy = working === nothing ? _heavyBlocks(host, roundingUnits) : nothing
    normA = heavy === nothing ? _slotNormBound(L, s, setup) : heavy.normA
    energy, bound = _extended(T) do
        projector = working === nothing ? nothing : _projectorIn(TE, working)
        Ŷ = _ontoEqualities!(TE.(Array(view(s.Ŷ, :, 1:K))), projector, false)
        Ŵ = TE.(Array(view(L.Ŵ, :, 1:K)))
        R, heavyScales = _refinedErrors(host, heavy, Ŷ, Ŵ)
        _ontoEqualities!(R, projector, false)
        λ, unit = RE(lower), RE(roundingUnits) * eps(RE)
        energy, bound = zero(RE), zero(RE)
        for k in 1:K
            μ², ρ = RE(L.μ[k])^2, norm(view(R, :, k))
            yNorm = norm(view(Ŷ, :, k))
            ϱ = unit * (RE(normA) * yNorm + heavyScales[k] +
                        norm(view(Ŵ, :, k)))
            first = real(dot(view(Ŵ, :, k), view(Ŷ, :, k)))
            # The form whose bound is smaller: ‖rₖ‖²/λ_lower for the
            # second order, ‖ŵₖ‖‖rₖ‖/λ_lower = ‖rₖ‖/λ_lower for the first.
            if ρ < 1
                energy += μ² * (first +
                                real(dot(view(Ŷ, :, k), view(R, :, k))))
                bound += μ² * ((ρ + ϱ)^2 / λ + ϱ * yNorm)
            else
                energy += μ² * first
                bound += μ² * (ρ + ϱ) / λ
            end
        end
        return energy, bound
    end
    return RealT(energy), _upperBound(RealT, bound)
end

# A bound on |pair(q, x⊛, Y⊛) − pair(q, x̃, Ỹ)| from ‖x̃‖, the columns' norms
# ‖ỹₖ‖ and the displacements δ ≥ ‖x⊛ − x̃‖ and δₖ ≥ ‖yₖ − ỹₖ‖:
# 2(‖b_q‖ + ‖A_q‖‖x̃‖)δ + ‖A_q‖δ² + Σₖ (2‖A_q‖‖ỹₖ‖δₖ + ‖A_q‖δₖ²), with ‖b_q‖
# the linear term's norm, bounded part by part (`_linearTermBound`, which
# forms no vector), and ‖A_q‖ the norm bound `normA` (normBound(q), from the
# Lagrangian's kept norms, `_keptNormBound`). A zero factor keeps its term
# zero.
function _pairErrorBound(q::Quadratic, normA::Real, xNorm::Real, δ::Real,
                         fieldNorms::AbstractVector,
                         fieldDisplacements::AbstractVector)::Real
    times(a, b) = iszero(a) || iszero(b) ? zero(a * b) : a * b
    linear = _linearTermBound(q) + normA * xNorm
    bound = 2 * times(linear, δ) + times(normA, δ^2)
    for (y, δₖ) in zip(fieldNorms, fieldDisplacements)
        bound += 2 * times(normA * y, δₖ) + times(normA, δₖ^2)
    end
    return bound
end

# The scale of the dual's terms, from the Lagrangian's own parts:
# scale(q₀) + Σ_f (Σᵢ |λ_{f,i}| scale(R_{f,i}) + Σⱼ |ν_{f,j}| scale(Q_{f,j}))
# at x̃, each
# part's `_evaluationScale` on its rows. It bounds the rounding of evaluating
# q_λ(x̃) and of assembling q_λ from the parts, cancellation between them
# included, which the assembled quadratic's own scale would hide.
function _dualScale(L::Lagrangian{T, RealT}, s::_EvalSlot,
                    workspace::Workspace)::RealT where {T, RealT}
    F, M = length(L.families), length(L.representatives)
    partScale(q, x) = _evaluationScale(q, x, _keptRulesBound(L, q))
    scale = partScale(L.objective, s.x)
    for f in 1:F
        x = _familyRows(L, f, s.x, workspace, :familyX)
        for j in L.offsets[f]+1:L.offsets[f]+L.instances[f]
            L.written[j] || continue
            scale += abs(s.multipliers[j]) * partScale(L.representatives[j], x)
        end
        for k in L.storeOffsets[f]+1:L.storeOffsets[f]+L.stores[f]
            L.folded[k] && (scale += abs(s.multipliers[M + k]) *
                                     partScale(L.compressed[k], x))
        end
    end
    return RealT(scale)
end

# The norms that no parameter changes of every rule of the Lagrangian, by
# the rule object (`_RuleNorms`), formed once at its construction from its
# objective and its families' first representatives: the rules that every
# instance, compressed constraint and evaluation slot holds (copies and sums
# share their rules), and no update changes a rule, only its parameters.
# Every weight's ‖R₀‖ (the multipliers move the weights), and every port's
# norm that a bound or a coupling reads.
function _lagrangianRuleNorms(objective::Quadratic,
                              firsts::Vector{Quadratic}
                              )::IdDict{RulePart, _RuleNorms}
    # Each rule beside its first term, with the ports that carry couplings
    # in any of the quadratics.
    terms = IdDict{RulePart, Tuple{Any, AbstractArray, Vector{Int}}}()
    for q in Iterators.flatten(((objective,), firsts))
        q.rules === nothing && continue
        ports = _couplingPorts(q)
        for (r, term) in enumerate(q.rules)
            ϑ, like, coupled = get(terms, term.rule,
                                   (term.ϑ, _ruleLike(q, term), Int[]))
            terms[term.rule] = (ϑ, like, union(coupled, ports[r]))
        end
    end
    kept = IdDict{RulePart, _RuleNorms}()
    for (rule, (ϑ, like, ports)) in terms
        kept[rule] = _RuleNorms(rule, ϑ, like, ports; everyWeight = true)
    end
    return kept
end

# Each rule term's kept norms (`L.ruleNorms`), in term order: none for a rule
# the Lagrangian did not keep, whose norms are then formed as without them.
function _keptNorms(L::Lagrangian, q::Quadratic)::Vector{_RuleNorms}
    q.rules === nothing && return _RuleNorms[]
    return [get(() -> _RuleNorms(nothing, Union{Nothing, Real}[
                          nothing for _ in 2:portCount(term.rule)]),
                L.ruleNorms, _keptRule(term.rule)) for term in q.rules]
end

# The rule whose norms a term's rule reads: a realified rule's, the complex
# rule it wraps (a mixed slot's realification is made again after each
# assembly, its rules with it; the Lagrangian keeps the norms of the rules
# its quadratics hold).
_keptRule(rule::RulePart)::RulePart = rule
_keptRule(rule::_RealifiedRule)::RulePart = rule.rule

# normBound(q) of a quadratic of the Lagrangian (its objective, an instance,
# a compressed constraint or an evaluation slot's sum), its rules' norms read
# from the Lagrangian's kept ones: the same value bit for bit. A mixed one's
# through its realification, as normBound's.
_keptNormBound(L::Lagrangian, q::Quadratic;
               plan::Union{Nothing, BlockPlan} = nothing)::Real =
    isMixed(q) ? _keptNormBound(L, _realification(q);
                                plan = plan === nothing || _isChunked(plan) ?
                                       nothing : plan) :
                 _normBound(q, _pointwiseNorm(q); norms = _keptNorms(L, q),
                            plan)

# normBound of an evaluation slot's quadratic likewise, its factored term
# from the Gram matrix that the caller's setup keeps where it keeps one
# (`setup`; `_keptGram!`): the same value bit for bit, since without
# couplings, which `_keptGram!` requires, the plan's pairs are normBound's.
# On the block path, the ‖A‖ that the slot's direct methods take
# (`_chunkScales`, the largest of the chunks' factored terms in place of
# the whole's, equal up to rounding, and with a border plus the border's
# term, at most twice it): that of the caller's setup of the slot's solve,
# or formed from the chunks. Held to equalities, the quadratic that the
# methods run on may be the slot's on S alone (`_onColumnBasis`), and what is
# off S is bounded here too (`_offEqualities!`): the bound is then of the
# slot's quadratic itself, unless they are the same.
function _slotNormBound(L::Lagrangian, s::_EvalSlot,
                        setup::Union{Nothing, SolveSetup} = nothing)::Real
    q = _structural(L, s, setup)
    L.projector === nothing || q === s.quadratic ||
        return _keptNormBound(L, s.quadratic; plan = s.blockPlan)
    if _isChunked(s.blockPlan)
        # (A setup with the wall's span holds the same bound,
        # `_wallSpan`.)
        kept = _keptSetup(s, setup)
        kept isa Union{_ChunkedSetup, _WallSetup} && return _setupNormA(kept)
        return last(_chunkQuadratics(q, s.blockPlan)).normA
    end
    kept = _keptGram!(setup, s)
    kept === nothing && return _keptNormBound(L, q; plan = s.blockPlan)
    RealT = real(eltype(q))
    return RealT(_pointwiseNorm(q) + RealT(_factoredTerm!(kept)))
end

# The rule parts' bound of `_evaluationScale` likewise (nothing without
# rule parts, where it reads none).
function _keptRulesBound(L::Lagrangian, q::Quadratic)::Union{Nothing, Real}
    q.rules === nothing && return nothing
    return _rulesNormBound(q; norms = _keptNorms(L, q))
end
