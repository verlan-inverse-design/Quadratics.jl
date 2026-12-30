# The methods for rules without a factorization (developer notes §11):
# preconditioned MINRES on a rule block, which stands in for the rule's
# factorization in the elimination solve of src/rules/coupled.jl, and the
# rule rows of the preconditioners and congruences of the iterative methods.
# The types (_KrylovRuleSolve) are in src/types/.

# =============================================================================
# The rule block solved by preconditioned MINRES
# =============================================================================

# R(ϑ) − σ by MINRES preconditioned with the rule's preconditioner at (ϑ, σ),
# to the tolerance and iterations of a DirectSolve, or of the border of a
# ShiftInvertDavidson's coupled system (src/rules/shiftInvert.jl), with its
# buffers in `workspace`.
function _krylovRuleSolve(rule::RulePart, ϑ, σ::Real, method::DirectSolve,
                          workspace::Workspace)::_KrylovRuleSolve
    return _krylovRuleSolve(rule, ϑ, σ, rulePreconditioner(rule, ϑ, σ),
                            method.ruleTolerance, method.ruleIterations,
                            workspace)
end

function _krylovRuleSolve(rule::RulePart, ϑ, σ::Real, preconditioner,
                          tolerance::Real, maxIterations::Integer,
                          workspace::Workspace)::_KrylovRuleSolve
    return _KrylovRuleSolve(rule, ϑ, σ, preconditioner, Float64(tolerance),
                            Int(maxIterations), Ref(0), Ref(true), Ref(0),
                            Ref(0), workspace)
end

function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, F::_KrylovRuleSolve,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    # The rule's product, a port rule's with its temporaries in the workspace
    # where the package forms it (decided at the first product, by the
    # arrays' types).
    package = Ref{Union{Nothing, Bool}}(nothing)
    function apply!(out, Z)
        package[] === nothing &&
            (package[] = _packageProduct(out, F.rule, F.ϑ, Z))
        if package[]
            _portRuleProduct!(out, F.rule, F.ϑ, nothing, Z,
                              _scratchBuffer(F.workspace))
        else
            applyRule!(out, F.rule, F.ϑ, Z)
        end
        out .-= F.σ .* Z
        return out
    end
    iterations, converged = _minres!(_asMatrix(Y), apply!, F.preconditioner,
                                     _asMatrix(X); F.tolerance,
                                     F.maxIterations, F.workspace)
    F.iterations[] = max(F.iterations[], iterations)
    F.converged[] &= converged
    F.iterationSum[] += iterations
    F.products[] += iterations * size(_asMatrix(X), 2)
    return Y
end

ruleInertia(F::_KrylovRuleSolve)::NTuple{3, Int} = throw(RuleUnsupportedError(
    "counts", "a rule block solved by MINRES has no inertia"))
perturbedPivots(::_KrylovRuleSolve)::Int = 0

# Preconditioned MINRES (Paige and Saunders 1975, in the preconditioned form
# of Elman, Silvester and Wathen, Algorithm 2.4) on each column of B, for a
# Hermitian operator `apply!(Y, X)` (Y = AX, for blocks) and a Hermitian
# positive definite preconditioner M (`ldiv!(Y, M, X)`, Y = M⁻¹X), from X = 0,
# into X. Each column runs its own recurrence, one product for the whole
# block per iteration, and stops once its residual in the M⁻¹ norm, |η|, is
# at most `tolerance` times its first; a stopped column's coefficients are
# zero, so it stays as it is. A is any Hermitian matrix, definite or not.
# Returns the iterations and whether every column met the tolerance. The
# n × k buffers are kept in `workspace` when one is given. The coefficients
# reach the device in two uploads per iteration, as the rows of one array
# each: the Lanczos step's once δ is known, and the rotation's with the next
# step's scaling once γ is (they were seven, one per row). The recurrence's
# scalars are vectors over the columns, formed by broadcasts: a closure
# (a comprehension) over a variable that the loop reassigns boxes it, which
# made the loop's arithmetic dynamic (some 150 allocations per iteration).
function _minres!(X::AbstractMatrix, apply!, M, B::AbstractMatrix;
                  tolerance::Real, maxIterations::Integer,
                  workspace::Union{Nothing, Workspace} = nothing
                  )::Tuple{Int, Bool}
    T = promote_type(eltype(X), eltype(B))
    RealT = real(T)
    zeroR = zero(RealT)
    buffer(role) = workspace === nothing ? similar(B, T) :
                   _scratch(workspace, (:minres, role), B, T, size(B)...)
    fill!(X, 0)
    V, Vprevious = copyto!(buffer(:V), B), fill!(buffer(:Vprevious), 0)
    Z = buffer(:Z)
    ldiv!(Z, M, V)
    W, Wprevious = fill!(buffer(:W), 0), fill!(buffer(:Wprevious), 0)
    AZ, Vnext, Znext = buffer(:AZ), buffer(:Vnext), buffer(:Znext)
    γ = sqrt.(max.(real.(_columnDots(Z, V)), zeroR))
    initial, η = copy(γ), copy(γ)
    γprevious = ones(RealT, size(B, 2))
    s, sprevious = zeros(RealT, size(B, 2)), zeros(RealT, size(B, 2))
    c, cprevious = ones(RealT, size(B, 2)), ones(RealT, size(B, 2))
    active = isfinite.(γ) .& (γ .> 0)
    # 1/γ, the scaling of the next step's z (a row of the last rotation's
    # upload after the first).
    scaling = _deviceRow(Z, ifelse.(active, inv.(γ), zeroR))
    iterations = 0
    while any(active) && iterations < maxIterations
        iterations += 1
        Z .*= scaling
        apply!(AZ, Z)
        δ = real.(_columnDots(AZ, Z))
        step = _onDeviceOf(V, vcat(
            transpose(ifelse.(active, δ ./ γ, zeroR)),
            transpose(ifelse.(active, γ ./ γprevious, zeroR))))
        Vnext .= AZ .- V .* view(step, 1:1, :) .-
                 Vprevious .* view(step, 2:2, :)
        ldiv!(Znext, M, Vnext)
        γnext = sqrt.(max.(real.(_columnDots(Znext, Vnext)), zeroR))
        α₀ = c .* δ .- cprevious .* s .* γ
        α₁ = sqrt.(α₀ .^ 2 .+ γnext .^ 2)
        α₂ = s .* δ .+ cprevious .* c .* γ
        α₃ = sprevious .* γ
        live = active .& (α₁ .> 0) .& isfinite.(α₁)
        cnext = ifelse.(live, α₀ ./ α₁, zeroR)
        snext = ifelse.(live, γnext ./ α₁, zeroR)
        inverseα₁ = ifelse.(live, inv.(α₁), zeroR)
        ηnext = ifelse.(live, .-snext .* η, η)
        activeNext = live .& (abs.(ηnext) .> tolerance .* initial) .&
                     (γnext .> 0)
        # α₃, α₂, 1/α₁, the step of x and the next step's scaling.
        rotation = _onDeviceOf(Z, vcat(
            transpose(α₃), transpose(α₂), transpose(inverseα₁),
            transpose(ifelse.(live, cnext .* η, zeroR)),
            transpose(ifelse.(activeNext, inv.(γnext), zeroR))))
        # w⁽ʲ⁺¹⁾ = (z⁽ʲ⁾ − α₃w⁽ʲ⁻¹⁾ − α₂w⁽ʲ⁾)/α₁, into Wprevious, which is
        # then the newest.
        Wprevious .= (Z .- Wprevious .* view(rotation, 1:1, :) .-
                      W .* view(rotation, 2:2, :)) .* view(rotation, 3:3, :)
        W, Wprevious = Wprevious, W
        X .+= W .* view(rotation, 4:4, :)
        scaling = view(rotation, 5:5, :)
        η = ηnext
        V, Vprevious, Vnext = Vnext, V, Vprevious
        Z, Znext = Znext, Z
        γprevious, γ = γ, γnext
        sprevious, s = s, snext
        cprevious, c = c, cnext
        active = activeNext
    end
    # Met the tolerance (a breakdown at an invariant Krylov space leaves
    # η = 0; one by rounding does not). A zero right-hand side is solved
    # exactly; a non-finite one never is.
    converged = all((initial .== 0) .|
                    (isfinite.(initial) .& (abs.(η) .<= tolerance .* initial)))
    return iterations, converged
end

# =============================================================================
# The rule rows of the iterative methods' preconditioners and congruences
# =============================================================================

# The preconditioners of the rule blocks for conjugate gradients at σ = 0:
# each rule's at its parameter with its block's rows of D, as (rows, M); a
# rule over variable fields block-Jacobi over its fields, each field's the
# rule's at the parameter's diagonal block of that field (`_fieldParameter`).
function _rulePreconditioners(q::Quadratic)::Vector
    q.rules === nothing && return []
    σ = zero(real(eltype(q)))
    return reduce(vcat, map(q.rules) do term
        map(enumerate(term.blocks)) do (f, block)
            rows = blockRange(q.layout, block)
            ϑ = length(term.blocks) == 1 ? copy(term.ϑ) :
                _fieldParameter(term.ϑ, portCount(term.rule), f)
            q.D === nothing || _absorbDiagonal!(ϑ, term.rule, q.D.diag[rows])
            (rows, rulePreconditioner(term.rule, ϑ, σ))
        end
    end)
end

# Z[rows] = M⁻¹E[rows] for each rule block: the rule rows of a block-diagonal
# preconditioner, whose package rows the caller has formed.
function _preconditionRules!(Z::AbstractMatrix, E::AbstractMatrix,
                             preconditioners)::AbstractMatrix
    for (rows, M) in preconditioners
        block = similar(E, eltype(Z), length(rows), size(E, 2))
        ldiv!(block, M, copy(view(E, rows, :)))
        view(Z, rows, :) .= block
    end
    return Z
end

# The scaling of a Lanczos congruence on the rule rows: a constant,
# 1/√(the rules' scale), the largest of their norms (`_ruleNorms(q)`, formed
# once for every shift of a run), so that the rule block of N is
# R/‖R‖-sized; any positive scaling keeps the inertia (Sylvester), and only
# the speed depends on it (developer notes §11).
function _scaleRuleRows!(scaling::AbstractVector, q::Quadratic,
                         ruleNorms::AbstractVector)::AbstractVector
    q.rules === nothing && return scaling
    scale = maximum(real(eltype(scaling)).(ruleNorms))
    value = scale > 0 ? inv(sqrt(scale)) : one(real(eltype(scaling)))
    foreach(term -> fill!(view(scaling, _termRows(q.layout, term)), value),
            q.rules)
    return scaling
end
