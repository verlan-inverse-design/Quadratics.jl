# What the scripts of this folder share: the least eigenvalue's references,
# the tests' helpers and the tables (experimental/mergedEigen/), the
# instances of the Davidson methods' own tests, a trace of what the methods
# ask of the package side, and the references in BigFloat.
#
# (measure.jl of that folder runs the modes that the command line names:
# none here, for its tables alone, `Table`, `record!`, `summarize`. The
# tables go to `$MERGED_DAVIDSON_OUT`.)
ENV["MERGED_EIGEN_OUT"] = get(ENV, "MERGED_DAVIDSON_OUT", pwd())
let named = copy(ARGS)
    empty!(ARGS)
    redirect_stdout(devnull) do
        include(joinpath(@__DIR__, "..", "mergedEigen", "measure.jl"))
    end
    append!(ARGS, named)
end
include(joinpath(@__DIR__, "mergedDavidson.jl"))
using .MergedDavidson: onMergedPoints, _MergedPairs
takeFunctions("test_stress.jl", ("ruleStressCase",))
takeFunctions("test_ruleSolve.jl", ("deflatedInstance", "equalBlocksCase"))
using Quadratics: _FaerTypes, _ShiftedSystems, _Count

# =============================================================================
# The trace
# =============================================================================

# One question of a method to the package side at the shift σ. `systems`: the
# shifted systems it went to. `rhs`: the right-hand sides (nothing for a
# count alone). `asker`: the function of the methods that asked.
struct Asked
    asker::Symbol
    systems::Any
    σ::Float64
    rhs::Union{Nothing, Matrix}
    count::_Count
    solved::Bool
    ns::UInt64
end
const TRACE = Ref{Union{Nothing, Vector{Asked}}}(nothing)

# The functions of src/rules/davidson.jl that ask, the innermost first.
const ASKERS = (:_rayleighFunctionalRoot, :_deflatedRoot,
                :_couplingCorrection, :_clusterSize, :_twoPathCheck,
                :_closingCount, :_shiftSystems)
function asker()::Symbol
    for frame in stacktrace()
        # (A function with keywords has a body of another name, `#f#12`.)
        for name in ASKERS
            occursin(string(name), string(frame.func)) && return name
        end
    end
    return :other
end

# f() with the questions recorded, and the record.
function traced(f)::Tuple
    TRACE[] = Asked[]
    try
        result = f()
        return result, TRACE[]
    finally
        TRACE[] = nothing
    end
end

# The package's two functions through which the questions go, recorded and
# otherwise as they are.
function Quadratics._packageSolve(
        systems::_ShiftedSystems, Qy::Quadratic{T}, B::AbstractMatrix,
        σ::Real, workspace::Workspace; belowOnly::Bool = false
        )::Tuple where {T<:_FaerTypes}
    started = time_ns()
    count, Z = invoke(Quadratics._packageSolve,
                      Tuple{_ShiftedSystems, Quadratic, AbstractMatrix, Real,
                            Workspace}, systems, Qy, B, σ, workspace;
                      belowOnly)
    ns = time_ns() - started
    TRACE[] === nothing || push!(TRACE[], Asked(
        asker(), systems, σ, Matrix(B), count, Z !== nothing, ns))
    return count, Z
end
function Quadratics._countBelow(
        systems::_ShiftedSystems{<:Quadratic{<:_FaerTypes},
                                 <:TwoPathDavidson}, σ)::_Count
    started = time_ns()
    count = invoke(Quadratics._countBelow, Tuple{_ShiftedSystems, Any},
                   systems, σ)
    ns = time_ns() - started
    TRACE[] === nothing || systems.rules !== nothing || push!(
        TRACE[], Asked(asker(), systems, σ, nothing, count, false, ns))
    return count
end

# =============================================================================
# The instances
# =============================================================================

# (name, seed, element type, quadratic) of the Davidson methods' tests and
# of the stress campaign; every instance from a generator of its own seed.
function testInstances(; stress::Integer = 24)::Vector{NamedTuple}
    found = NamedTuple[]
    add!(name, seed, T, q) = push!(found, (; name, seed, T, q))
    seed = 34_000
    for T in TYPES
        for (s, shape) in enumerate(RULE_SHAPES), shift in (0.0, 8.0)
            seed += 1
            add!("shape", seed, T, ruleQuadratic(
                Xoshiro(seed), T; shape..., m = 10, factorization = false,
                preconditioner = :diagonal, shift))
        end
        for κ in (0.0, 1e-9), δ in (0.6, -0.6)
            seed += 1
            add!("own", seed, T, ownVectorCase(Xoshiro(seed), T; m = 8, κ,
                                               δ))
        end
        for _ in 1:2
            seed += 1
            add!("deflated", seed, T, deflatedInstance(Xoshiro(seed), T))
        end
        for (κ, δ, copies) in ((0.0, -0.6, 2), (1e-9, -0.6, 3),
                               (0.0, 0.6, 2))
            seed += 1
            add!("cluster", seed, T, equalBlocksCase(Xoshiro(seed), T; m = 8,
                                                     κ, δ, copies))
        end
        for s in 1:stress
            add!("stress", s, T, ruleStressCase(s, T))
        end
    end
    return found
end

# The same shapes with a package side of n₂ + n₃ rows, `rank` columns on
# every block and three more; `couplings` in pairs, or none.
function longInstance(seed::Integer, T, rows::Integer; rank = 4,
                      shift = 3.0, couplings = false, kind = :operator,
                      m = 10)::Quadratic
    n₃ = rows ÷ 3
    return ruleQuadratic(Xoshiro(seed), T; kind, m, n₂ = rows - n₃, n₃,
                         pairs = couplings, shift, rank,
                         factorization = false, preconditioner = :diagonal)
end

# =============================================================================
# The references
# =============================================================================

# The exact answers for a package side: A from the stored parts in
# BigFloat, its eigenvalues where it is small enough (Float64's otherwise,
# for the conditioning alone), and (A − σ)⁻¹B, nothing where σ is an
# eigenvalue exactly, and the count below σ there.
const EXACT_EIGEN_ROWS = 40
function packageReference(Qy::Quadratic)::NamedTuple
    A = exactSystem(Qy)[1]
    exact = size(A, 1) <= EXACT_EIGEN_ROWS
    values = exact ? hermitianEigen(JuliaBackend(), (A .+ A') ./ 2)[1] :
             big.(eigvals(Hermitian(eltype(Qy).(A))))
    shifted(σ) = A - big(σ) * I
    function solve(σ, B)::Union{Nothing, AbstractMatrix}
        F = lu(shifted(σ); check = false)
        return issuccess(F) ? F \ big.(B) : nothing
    end
    below(σ)::Int = exact ? count(<(big(σ)), values) :
                    hermitianInertia(JuliaBackend(), Matrix(shifted(σ)))[2]
    return (; A, values, solve, below)
end

# The largest error of a solution's columns, in ε times their norms.
function solveError(Z, reference::Union{Nothing, AbstractMatrix},
                    T)::Float64
    (Z === nothing || reference === nothing) && return NaN
    return maximum(axes(Z, 2)) do j
        x = view(reference, :, j)
        iszero(norm(x)) ? 0.0 :
        Float64(norm(big.(Array(view(Z, :, j))) .- x) / norm(x) / ε(T))
    end
end

# Whether a count is certain and right, certain and wrong, or open.
judged(count::_Count, exact::Integer)::Symbol =
    Quadratics._isCertain(count) ?
    (count.low == exact ? :right : :wrong) :
    count.low <= exact <= count.high ? :open : :wrong
